// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Manifest loading operations: fetching, caching, and walking manifest history.

use crate::core::cache::CacheExt;
use anyhow::Result;
use futures::StreamExt;
use object_store::path::Path;
use std::collections::HashMap;

use super::super::types::*;
use super::ManifestManager;
use object_store::ObjectStoreExt as _;

/// Convert an absolute data/delete-file URI (as Iceberg manifests store it) back
/// to a store-relative path. A path that is already relative, or that is not
/// under `root_uri`, is returned unchanged (minus a `file://` scheme).
pub(crate) fn relativize_file_path(root_uri: &str, file_path: &str) -> String {
    fn strip_scheme(s: &str) -> &str {
        s.strip_prefix("file://").unwrap_or(s)
    }
    // Materialized MOR file groups keep their absolute URI. They live under
    // the table's own root, but unlike an ordinary table-relative entry they
    // must stay distinguishable from an upstream bare path: the reader
    // serves the table store for that absolute form and the data store for a
    // relative one, which is what keeps a materialized group and a
    // Hadoop-style upstream path from resolving against each other's store.
    if file_path.contains("_hudi_materialized/") {
        return file_path.to_string();
    }
    let root_local = strip_scheme(root_uri).trim_end_matches('/');
    if root_local.is_empty() {
        return file_path.to_string();
    }
    let path_local = strip_scheme(file_path);
    if let Some(rest) = path_local.strip_prefix(root_local) {
        rest.trim_start_matches('/').to_string()
    } else {
        file_path.to_string()
    }
}

impl ManifestManager {
    /// Resolve the durable head version number directly from `_manifest/`
    /// storage, bypassing `LATEST_VERSION_CACHE` (preserving linearizability
    /// across concurrent writers/flushes).
    async fn resolve_latest_version_direct(&self) -> Result<u64> {
        if let Some(version) = self.pinned_version {
            return Ok(version);
        }
        let mut max_ver = 0;
        let mut stream = self.store.list(Some(&self.manifest_dir));
        while let Some(meta) = stream.next().await {
            let meta = meta?;
            let path = meta.location.as_ref();
            if path.ends_with(".json")
                && let Some(filename) = path.split('/').next_back()
                && filename.starts_with('v')
                && filename.ends_with(".json")
                && let Ok(ver) = filename[1..filename.len() - 5].parse::<u64>()
                && ver >= max_ver
            {
                max_ver = ver;
            }
        }
        Ok(max_ver)
    }

    /// Resolve the durable head version by probing forward from `base` with
    /// point lookups, and return that version's table epoch.
    ///
    /// Linearizable like [`Self::load_latest_direct`], but O(1) metadata
    /// requests on the common path where the head has not moved: one `head`
    /// on `v{base+1}.json` proves the head is still `base`. The write path
    /// uses this to stamp every buffered batch with the table's current epoch
    /// without paying a directory list per write.
    pub async fn head_epoch_from(&self, base: u64) -> Result<(u64, u64)> {
        let mut ver = base;
        loop {
            let path = self.manifest_dir.clone().join(format!("v{}.json", ver + 1));
            match self.store.head(&path).await {
                Ok(_) => ver += 1,
                Err(object_store::Error::NotFound { .. }) => break,
                Err(e) => return Err(e.into()),
            }
        }
        if ver == 0 {
            return Ok((0, 0));
        }
        let manifest = match self.load_version(ver).await {
            Ok(manifest) => manifest,
            Err(_) => {
                // The probed version can disappear under a concurrent vacuum
                // (retention deletes an old prefix of manifest files once the
                // head advances), and a vacuumed-away `base` makes the probe
                // stop short of the real head. Re-resolve the head the
                // linearizable way; the head itself is never vacuumed.
                let (manifest, head) = self.load_latest_direct_arc().await?;
                return Ok((head, super::table_epoch(&manifest)?));
            }
        };
        Ok((ver, super::table_epoch(&manifest)?))
    }

    /// Load the latest manifest bypassing `LATEST_VERSION_CACHE`, while still
    /// reusing the immutable `v{N}.json` content from `MANIFEST_CACHE`.
    pub async fn load_latest_direct(&self) -> Result<(Manifest, u64)> {
        let (manifest, ver) = self.load_latest_direct_arc().await?;
        Ok((manifest.as_ref().clone(), ver))
    }

    /// Zero-clone variant of [`Self::load_latest_direct`].
    pub async fn load_latest_direct_arc(&self) -> Result<(std::sync::Arc<Manifest>, u64)> {
        let max_ver = self.resolve_latest_version_direct().await?;
        if max_ver > 0 {
            let manifest = self.load_version_arc(max_ver).await?;
            Ok((manifest, max_ver))
        } else {
            Ok((std::sync::Arc::new(Manifest::default()), 0))
        }
    }

    /// Zero-clone durable head load: checks `_manifest/` directly for the
    /// latest version (bypassing `LATEST_VERSION_CACHE`), then returns cached
    /// immutable `(Arc<Manifest>, Arc<Vec<ManifestEntry>>, version)`.
    pub async fn load_latest_direct_full_arc(
        &self,
    ) -> Result<(
        std::sync::Arc<Manifest>,
        std::sync::Arc<Vec<ManifestEntry>>,
        u64,
    )> {
        let max_ver = self.resolve_latest_version_direct().await?;
        if max_ver > 0 {
            self.load_version_full_arc(max_ver).await
        } else {
            Ok((
                std::sync::Arc::new(Manifest::default()),
                std::sync::Arc::new(Vec::new()),
                0,
            ))
        }
    }

    /// Load the latest manifest. Returns (Manifest, version_number).
    /// If no manifest exists, returns an empty Manifest with version 0.
    pub async fn load_latest(&self) -> Result<(Manifest, u64)> {
        if let Some(version) = self.pinned_version {
            return Ok((self.load_version(version).await?, version));
        }
        let cache_key = self.get_dir_cache_key();

        // 1. Check Version Cache (Fast Path)
        if let Some(ver) = crate::core::cache::LATEST_VERSION_CACHE
            .get_with_metrics(&cache_key, "latest_version")
            .await
        {
            tracing::debug!(
                "ManifestManager::load_latest: Found version {} in LATEST_VERSION_CACHE",
                ver
            );
            if let Ok(manifest) = self.load_version(ver).await {
                tracing::debug!(
                    "ManifestManager::load_latest: Cache hit v{} (entries={})",
                    ver,
                    manifest.entries.len()
                );
                return Ok((manifest, ver));
            }
        }

        // 2. Slow Path: List files in _manifest/
        let mut stream = self.store.list(Some(&self.manifest_dir));
        let mut max_ver = 0;
        let mut latest_path = None;

        while let Some(meta) = stream.next().await {
            let meta = meta?;
            let path_str = meta.location.to_string();
            // Expected format: v{N}.json
            if let Some(filename) = path_str.split('/').next_back()
                && filename.starts_with('v')
                && filename.ends_with(".json")
            {
                let ver_str = &filename[1..filename.len() - 5]; // strip 'v' and '.json'
                if let Ok(ver) = ver_str.parse::<u64>()
                    && ver > max_ver
                {
                    max_ver = ver;
                    latest_path = Some(meta.location);
                }
            }
        }

        // Update Version Cache
        if max_ver > 0 {
            crate::core::cache::LATEST_VERSION_CACHE
                .insert(cache_key, max_ver)
                .await;
        }

        if let Some(path) = latest_path {
            tracing::debug!(
                "ManifestManager::load_latest: Found version {} on disk at {:?}",
                max_ver,
                path
            );
            return match self.load_version(max_ver).await {
                Ok(m) => {
                    tracing::debug!(
                        "ManifestManager::load_latest: Successfully loaded v{} (entries={})",
                        max_ver,
                        m.entries.len()
                    );
                    Ok((m, max_ver))
                }
                Err(e) => {
                    tracing::error!(
                        "ManifestManager::load_latest: Failed to load v{} via load_version: {}",
                        max_ver,
                        e
                    );
                    // Fallback if somehow listing said it exists but we can't read it
                    let bytes = self.store.get(&path).await?.bytes().await?;
                    let manifest: Manifest = serde_json::from_slice(&bytes)?;
                    Ok((manifest, max_ver))
                }
            };
        } else {
            // No manifest found, return empty genesis
            Ok((Manifest::new(0, Vec::new(), None), 0))
        }
    }

    /// Load the latest manifest and ALL its entries (including sharded ones)
    pub async fn load_latest_full(&self) -> Result<(Manifest, Vec<ManifestEntry>, u64)> {
        let (manifest, entries, ver) = self.load_latest_full_arc().await?;
        Ok((manifest.as_ref().clone(), entries.as_ref().clone(), ver))
    }

    /// Zero-clone variant of [`Self::load_latest_full`].
    pub async fn load_latest_full_arc(
        &self,
    ) -> Result<(
        std::sync::Arc<Manifest>,
        std::sync::Arc<Vec<ManifestEntry>>,
        u64,
    )> {
        if let Some(version) = self.pinned_version {
            return self.load_version_full_arc(version).await;
        }
        let cache_key = self.get_dir_cache_key();
        if let Some(ver) = crate::core::cache::LATEST_VERSION_CACHE
            .get_with_metrics(&cache_key, "latest_version")
            .await
            && let Ok(full) = self.load_version_full_arc(ver).await
        {
            return Ok(full);
        }
        let max_ver = self.resolve_latest_version_direct().await?;
        if max_ver > 0 {
            crate::core::cache::LATEST_VERSION_CACHE
                .insert(cache_key, max_ver)
                .await;
            self.load_version_full_arc(max_ver).await
        } else {
            Ok((
                std::sync::Arc::new(Manifest::new(0, Vec::new(), None)),
                std::sync::Arc::new(Vec::new()),
                0,
            ))
        }
    }

    /// Load a specific version with all of its entries, including sharded
    /// manifests. This is what a pinned read needs: the segment rows and the
    /// index artifacts of one version, not of the head.
    pub async fn load_version_full(
        &self,
        version: u64,
    ) -> Result<(Manifest, Vec<ManifestEntry>, u64)> {
        let (manifest, entries, ver) = self.load_version_full_arc(version).await?;
        Ok((manifest.as_ref().clone(), entries.as_ref().clone(), ver))
    }

    /// Zero-clone immutable `(Arc<Manifest>, Arc<Vec<ManifestEntry>>, version)`
    /// backed by `MANIFEST_FULL_CACHE` with per-key singleflight deduplication.
    pub async fn load_version_full_arc(
        &self,
        version: u64,
    ) -> Result<(
        std::sync::Arc<Manifest>,
        std::sync::Arc<Vec<ManifestEntry>>,
        u64,
    )> {
        let filename = format!("v{}.json", version);
        let path = self.manifest_dir.clone().join(filename);
        let cache_key = self.get_cache_key(&path);

        if let Some(cached) = crate::core::cache::MANIFEST_FULL_CACHE
            .get_with_metrics(&cache_key, "manifest_full")
            .await
        {
            return Ok((
                std::sync::Arc::clone(&cached.0),
                std::sync::Arc::clone(&cached.1),
                version,
            ));
        }

        let res = crate::core::cache::MANIFEST_FULL_CACHE
            .try_get_with(cache_key, async {
                let manifest = self.load_version_arc(version).await?;
                let entries = self.load_all_entries(&manifest).await?;
                Ok::<_, anyhow::Error>(std::sync::Arc::new((
                    manifest,
                    std::sync::Arc::new(entries),
                )))
            })
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        Ok((
            std::sync::Arc::clone(&res.0),
            std::sync::Arc::clone(&res.1),
            version,
        ))
    }

    /// Load a specific version of the manifest (owned clone).
    pub async fn load_version(&self, version: u64) -> Result<Manifest> {
        let manifest = self.load_version_arc(version).await?;
        Ok(manifest.as_ref().clone())
    }

    /// Zero-clone immutable manifest load backed by `MANIFEST_CACHE` with
    /// per-key singleflight deduplication (prevents concurrent threads from
    /// simultaneously re-parsing multi-megabyte JSON manifests on cold start).
    pub async fn load_version_arc(&self, version: u64) -> Result<std::sync::Arc<Manifest>> {
        let filename = format!("v{}.json", version);
        let path = self.manifest_dir.clone().join(filename);
        let cache_key = self.get_cache_key(&path);

        if let Some(manifest) = crate::core::cache::MANIFEST_CACHE
            .get_with_metrics(&cache_key, "manifest")
            .await
        {
            return Ok(manifest);
        }

        let store = self.store.clone();
        crate::core::cache::MANIFEST_CACHE
            .try_get_with(cache_key, async move {
                let bytes = store.get(&path).await?.bytes().await?;
                let manifest: Manifest = serde_json::from_slice(&bytes)?;
                Ok::<_, anyhow::Error>(std::sync::Arc::new(manifest))
            })
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Load a manifest list from a specific path
    pub async fn load_manifest_list(&self, path_str: &str) -> Result<ManifestList> {
        let filename = path_str.split('/').next_back().unwrap_or(path_str);
        let path = self.manifest_dir.clone().join(filename);
        let cache_key = format!("{}/{}", self.root_uri, path);

        if let Some(list) = crate::core::cache::MANIFEST_LIST_CACHE
            .get_with_metrics(&cache_key, "manifest_list")
            .await
        {
            return Ok(list.as_ref().clone());
        }

        let bytes = self.store.get(&path).await?.bytes().await?;

        if path_str.ends_with(".avro") {
            let iceberg_list = crate::core::iceberg::read_manifest_list(&bytes[..])?;
            let manifest_files = iceberg_list
                .into_iter()
                .map(|e| {
                    ManifestListEntry {
                        manifest_path: e.manifest_path,
                        manifest_length: e.manifest_length,
                        partition_spec_id: e.partition_spec_id,
                        content: e.content,
                        sequence_number: e.sequence_number,
                        min_sequence_number: e.min_sequence_number,
                        added_snapshot_id: e.added_snapshot_id,
                        added_files_count: e.added_files_count,
                        existing_files_count: e.existing_files_count,
                        deleted_files_count: e.deleted_files_count,
                        added_rows_count: e.added_rows_count,
                        existing_rows_count: e.existing_rows_count,
                        deleted_rows_count: e.deleted_rows_count,
                        partition_stats: HashMap::new(), // Stats not parsed yet
                    }
                })
                .collect();
            let list = ManifestList { manifest_files };
            crate::core::cache::MANIFEST_LIST_CACHE
                .insert(cache_key, std::sync::Arc::new(list.clone()))
                .await;
            return Ok(list);
        }

        let list: ManifestList = serde_json::from_slice(&bytes)?;

        crate::core::cache::MANIFEST_LIST_CACHE
            .insert(cache_key, std::sync::Arc::new(list.clone()))
            .await;
        Ok(list)
    }

    pub async fn load_all_entries(&self, manifest: &Manifest) -> Result<Vec<ManifestEntry>> {
        self.load_all_entries_with_expr(manifest, None).await
    }

    /// Like [`Self::load_all_entries`] but with **manifest-file-level
    /// pruning** (#157 follow-up): when the manifest list carries per-manifest
    /// partition summaries (Iceberg `partitions`) and `expr` is a predicate,
    /// manifest files whose partition summary cannot match are skipped before
    /// their entries are decoded. Entries of matching manifests are still
    /// returned unfiltered — the planner prunes at entry level as before.
    pub async fn load_all_entries_pruned(
        &self,
        manifest: &Manifest,
        expr: &crate::core::planner::FilterExpr,
    ) -> Result<Vec<ManifestEntry>> {
        self.load_all_entries_with_expr(manifest, Some(expr)).await
    }

    async fn load_all_entries_with_expr(
        &self,
        manifest: &Manifest,
        expr: Option<&crate::core::planner::FilterExpr>,
    ) -> Result<Vec<ManifestEntry>> {
        // Use a HashMap to deduplicate segments by file_path.
        // Entries directly in the Manifest (staged/small tables) should override
        // entries found in Manifest Lists (sharded segments).
        let mut entry_map: HashMap<String, ManifestEntry> = HashMap::new();

        // 1. Process manifest lists first (lower priority)
        if let Some(list_path) = &manifest.manifest_list_path {
            // Resolve schema for stats decoding
            let schema = manifest
                .schemas
                .iter()
                .find(|s| s.schema_id == manifest.current_schema_id)
                .or(manifest.schemas.last())
                .cloned();

            // With a predicate on a partitioned table, decode the manifest-list
            // partition summaries so non-matching manifest files can be skipped
            // before any of their entries is read (#157 follow-up).
            let list = match (expr, schema.as_ref()) {
                (Some(_), Some(s)) if !manifest.partition_spec.fields.is_empty() => {
                    self.load_manifest_list_decoded(list_path, &manifest.partition_spec, s)
                        .await?
                }
                _ => self.load_manifest_list(list_path).await?,
            };

            // Parallelize manifest loading using FuturesUnordered
            let mut futures = futures::stream::FuturesUnordered::new();

            for entry in list.manifest_files {
                if let Some(e) = expr
                    && !manifest_partition_summary_matches(&entry, e)
                {
                    continue;
                }
                let filename = entry
                    .manifest_path
                    .split('/')
                    .next_back()
                    .unwrap_or(&entry.manifest_path);
                let entry_path = self.manifest_dir.clone().join(filename).to_string();
                let table_spec = manifest.partition_spec.clone();
                let table_schema = schema.clone();
                let store = self.store.clone();
                let root_uri = self.root_uri.clone();

                futures.push(async move {
                    if entry_path.ends_with(".avro") {
                        if let Some(s) = table_schema {
                            Self::load_avro_manifest_static(
                                store, entry_path, s, table_spec, root_uri,
                            )
                            .await
                        } else {
                            Self::load_avro_manifest_static(
                                store,
                                entry_path,
                                Schema::default(),
                                table_spec,
                                root_uri,
                            )
                            .await
                        }
                    } else {
                        Self::load_manifest_static(store, entry_path, root_uri).await
                    }
                });
            }

            while let Some(res) = futures.next().await {
                let sub_manifest = res?;
                for e in sub_manifest.entries {
                    entry_map.insert(e.file_path.clone(), e);
                }
            }
        }

        // 2. Process manifest.entries last (higher priority - overrides manifest lists).
        // Iceberg stores absolute paths; normalize to store-relative so the rest
        // of the engine (reader, writer, vacuum) sees the form it writes. This
        // matters for inline entries (e.g. after a table relocate), which are
        // not run through the Avro relativization above.
        for e in &manifest.entries {
            let mut e = e.clone();
            e.file_path = relativize_file_path(&self.root_uri, &e.file_path);
            entry_map.insert(e.file_path.clone(), e);
        }

        // 3. Resolve the per-entry derived view from the authoritative global
        //    delete list. The JSON manifest's `delete_files` is the source of
        //    truth; the per-entry lists carried by Avro sub-manifests are only
        //    a partial view (the writer emits the global list once, in the last
        //    chunk), so always rebuild from the global list.
        if !manifest.delete_files.is_empty() {
            for e in entry_map.values_mut() {
                e.delete_files.clear();
                for df in &manifest.delete_files {
                    if Self::delete_file_applies_to_entry(&self.root_uri, e, df) {
                        e.delete_files.push(df.clone());
                    }
                }
            }
        }

        Ok(entry_map.into_values().collect())
    }

    /// Load a manifest list and decode each entry's Iceberg `partitions`
    /// summaries into typed `partition_stats` (min/max per partition field,
    /// decoded with the partition field's source-column type) (#157 follow-up).
    pub async fn load_manifest_list_decoded(
        &self,
        path_str: &str,
        spec: &PartitionSpec,
        schema: &Schema,
    ) -> Result<ManifestList> {
        let filename = path_str.split('/').next_back().unwrap_or(path_str);
        let path = self.manifest_dir.clone().join(filename);
        let bytes = self.store.get(&path).await?.bytes().await?;
        let iceberg_list = crate::core::iceberg::read_manifest_list(&bytes[..])?;

        let field_info: Vec<Option<(String, serde_json::Value)>> = spec
            .fields
            .iter()
            .map(|pf| {
                // Only identity partition fields hold untransformed source-column
                // values. Non-identity transforms (`day`, `year`, `bucket`,
                // `truncate`, ...) store transformed bounds that must not be
                // decoded as the source type or fed to source-column pruning.
                if !pf.transform.eq_ignore_ascii_case("identity") {
                    return None;
                }
                let src = pf.source_id.or_else(|| pf.source_ids.first().copied());
                src.and_then(|id| schema.fields.iter().find(|f| f.id == id))
                    .map(|f| {
                        (
                            f.name.clone(),
                            serde_json::Value::String(f.type_str.to_lowercase()),
                        )
                    })
            })
            .collect();

        let manifest_files = iceberg_list
            .into_iter()
            .map(|e| {
                let mut partition_stats: HashMap<String, ColumnStats> = HashMap::new();
                for (i, _pf) in spec.fields.iter().enumerate() {
                    let Some((ref col_name, ref ty)) = field_info[i] else {
                        continue;
                    };
                    let Some(summary) = e.partitions.get(i) else {
                        continue;
                    };
                    let mut cs = ColumnStats {
                        null_count: i64::from(summary.contains_null),
                        ..Default::default()
                    };
                    if let Some(b) = &summary.lower_bound {
                        cs.min = Some(crate::core::iceberg::decode_iceberg_value(ty, b));
                    }
                    if let Some(b) = &summary.upper_bound {
                        cs.max = Some(crate::core::iceberg::decode_iceberg_value(ty, b));
                    }
                    if cs.min.is_some() || cs.max.is_some() || summary.contains_null {
                        partition_stats.insert(col_name.clone(), cs);
                    }
                }
                crate::core::manifest::types::ManifestListEntry {
                    manifest_path: e.manifest_path,
                    manifest_length: e.manifest_length,
                    partition_spec_id: e.partition_spec_id,
                    content: e.content,
                    sequence_number: e.sequence_number,
                    min_sequence_number: e.min_sequence_number,
                    added_snapshot_id: e.added_snapshot_id,
                    added_files_count: e.added_files_count,
                    existing_files_count: e.existing_files_count,
                    deleted_files_count: e.deleted_files_count,
                    added_rows_count: e.added_rows_count,
                    existing_rows_count: e.existing_rows_count,
                    deleted_rows_count: e.deleted_rows_count,
                    partition_stats,
                }
            })
            .collect();
        Ok(ManifestList { manifest_files })
    }

    /// [`Self::load_latest_direct_full_arc`] with manifest-file-level pruning
    /// when `expr` is given (#157 follow-up).
    pub async fn load_latest_direct_full_arc_pruned(
        &self,
        expr: Option<&crate::core::planner::FilterExpr>,
    ) -> Result<(
        std::sync::Arc<Manifest>,
        std::sync::Arc<Vec<ManifestEntry>>,
        u64,
    )> {
        let Some(expr) = expr else {
            return self.load_latest_direct_full_arc().await;
        };
        let max_ver = self.resolve_latest_version_direct().await?;
        if max_ver == 0 {
            return Ok((
                std::sync::Arc::new(Manifest::default()),
                std::sync::Arc::new(Vec::new()),
                0,
            ));
        }
        let manifest = self.load_version_arc(max_ver).await?;
        if manifest.partition_spec.fields.is_empty() || manifest.manifest_list_path.is_none() {
            return self.load_version_full_arc(max_ver).await;
        }
        let entries = self.load_all_entries_pruned(&manifest, expr).await?;
        Ok((manifest, std::sync::Arc::new(entries), max_ver))
    }

    /// [`Self::load_latest_full_arc`] with manifest-file-level pruning when
    /// `expr` is given (#157 follow-up).
    pub async fn load_latest_full_arc_pruned(
        &self,
        expr: Option<&crate::core::planner::FilterExpr>,
    ) -> Result<(
        std::sync::Arc<Manifest>,
        std::sync::Arc<Vec<ManifestEntry>>,
        u64,
    )> {
        let Some(expr) = expr else {
            return self.load_latest_full_arc().await;
        };
        let (manifest, ver) = self.load_latest().await?;
        if manifest.partition_spec.fields.is_empty() || manifest.manifest_list_path.is_none() {
            return self.load_version_full_arc(ver).await;
        }
        let manifest = std::sync::Arc::new(manifest);
        let entries = self.load_all_entries_pruned(&manifest, expr).await?;
        Ok((manifest, std::sync::Arc::new(entries), ver))
    }

    /// Helper to load a manifest from an arbitrary path
    pub async fn load_manifest_from_path(&self, path_str: &str) -> Result<Manifest> {
        Self::load_manifest_static(
            self.store.clone(),
            path_str.to_string(),
            self.root_uri.clone(),
        )
        .await
    }

    pub async fn load_avro_manifest(
        &self,
        path_str: &str,
        schema: &Schema,
        spec: &PartitionSpec,
    ) -> Result<Manifest> {
        Self::load_avro_manifest_static(
            self.store.clone(),
            path_str.to_string(),
            schema.clone(),
            spec.clone(),
            self.root_uri.clone(),
        )
        .await
    }

    async fn load_avro_manifest_static(
        store: std::sync::Arc<dyn object_store::ObjectStore>,
        path_str: String,
        schema: Schema,
        spec: PartitionSpec,
        root_uri: String,
    ) -> Result<Manifest> {
        let path = Path::from(path_str);
        let cache_key = format!("{}/{}", root_uri, path);

        if let Some(manifest) = crate::core::cache::MANIFEST_CACHE
            .get_with_metrics(&cache_key, "manifest")
            .await
        {
            return Ok(manifest.as_ref().clone());
        }

        let bytes = store.get(&path).await?.bytes().await?;
        let iceberg_entries = crate::core::iceberg::read_manifest(&bytes[..])?;

        let mut data_entries = Vec::new();
        let mut delete_files = Vec::new();

        for ie in iceberg_entries {
            if ie.status == 0 || ie.status == 1 {
                // EXISTING or ADDED
                match crate::core::iceberg::convert_iceberg_to_object(&ie, &schema, &spec)? {
                    crate::core::iceberg::IcebergManifestObject::Data(mut me) => {
                        // The manifest stores absolute file URIs (Iceberg spec);
                        // normalize back to a store-relative path so the rest of
                        // the engine (vacuum, path resolution, dedup) sees the
                        // form it writes.
                        me.file_path = relativize_file_path(&root_uri, &me.file_path);
                        // Legacy manifests may carry per-entry delete files;
                        // fold them into the authoritative global list.
                        for df in me.delete_files.drain(..) {
                            delete_files.push(df);
                        }
                        data_entries.push(*me)
                    }
                    crate::core::iceberg::IcebergManifestObject::Delete(mut df) => {
                        df.file_path = relativize_file_path(&root_uri, &df.file_path);
                        delete_files.push(df)
                    }
                }
            }
        }

        // Deduplicate the authoritative, partition-scoped delete list by path.
        {
            let mut seen = std::collections::HashSet::new();
            delete_files.retain(|d| seen.insert(d.file_path.clone()));
        }

        // Resolve the per-entry derived view by partition & referenced data file.
        // This is NOT persisted: the commit writes `manifest.delete_files` once.
        for data in &mut data_entries {
            for delete in &delete_files {
                if Self::delete_file_applies_to_entry(&root_uri, data, delete) {
                    data.delete_files.push(delete.clone());
                }
            }
        }

        let mut manifest = Manifest::new(0, data_entries, None);
        manifest.delete_files = delete_files;
        crate::core::cache::MANIFEST_CACHE
            .insert(cache_key, std::sync::Arc::new(manifest.clone()))
            .await;
        Ok(manifest)
    }

    fn delete_file_applies_to_entry(
        root_uri: &str,
        entry: &ManifestEntry,
        df: &crate::core::manifest::DeleteFile,
    ) -> bool {
        if entry.partition_values != df.partition_values {
            return false;
        }
        // Iceberg V2 sequence-number rules: equality deletes only apply to
        // strictly older data files (`data_seq < del_seq`), while position
        // deletes / DVs apply to data files with `data_seq <= del_seq`.
        if let (Some(data_seq), Some(del_seq)) = (entry.sequence_number, df.sequence_number) {
            match &df.content {
                crate::core::manifest::DeleteContent::Equality { .. } if data_seq >= del_seq => {
                    return false;
                }
                crate::core::manifest::DeleteContent::Position
                | crate::core::manifest::DeleteContent::DeletionVector { .. }
                    if data_seq > del_seq =>
                {
                    return false;
                }
                _ => {}
            }
        }
        match &df.content {
            crate::core::manifest::DeleteContent::DeletionVector {
                referenced_data_file: Some(ref_file),
                ..
            } => {
                relativize_file_path(root_uri, ref_file)
                    == relativize_file_path(root_uri, &entry.file_path)
            }
            _ => true,
        }
    }

    async fn load_manifest_static(
        store: std::sync::Arc<dyn object_store::ObjectStore>,
        path_str: String,
        root_uri: String,
    ) -> Result<Manifest> {
        let path = Path::from(path_str);
        let cache_key = format!("{}/{}", root_uri, path);

        if let Some(manifest) = crate::core::cache::MANIFEST_CACHE
            .get_with_metrics(&cache_key, "manifest")
            .await
        {
            return Ok(manifest.as_ref().clone());
        }

        let bytes = store.get(&path).await?.bytes().await?;
        let manifest: Manifest = serde_json::from_slice(&bytes)?;

        crate::core::cache::MANIFEST_CACHE
            .insert(cache_key, std::sync::Arc::new(manifest.clone()))
            .await;
        Ok(manifest)
    }

    /// Walk back history starting from the latest version.
    /// Returns a list of Manifests [Latest, Latest-1, ... Genesis]
    pub async fn walk_history(&self) -> Result<Vec<Manifest>> {
        let (latest, _) = self.load_latest().await?;
        if latest.version == 0 {
            return Ok(vec![]);
        }

        let mut history = Vec::new();
        history.push(latest.clone());

        let mut current = latest;
        while let Some(prev) = current.prev_version {
            // Safety break for now, though u64 prevents inf loops
            if prev == 0 {
                break;
            }

            match self.load_version(prev).await {
                Ok(m) => {
                    history.push(m.clone());
                    current = m;
                }
                Err(e) => {
                    tracing::warn!("Broken manifest chain at v{}: {}", prev, e);
                    break;
                }
            }
        }

        Ok(history)
    }

    /// Resolve archived comma-separated property tokens from the chained archive
    /// objects referenced by `archive_prop_key`.
    pub(crate) async fn resolve_archived_tokens(
        &self,
        manifest: &Manifest,
        archive_prop_key: &str,
        needed: &std::collections::HashSet<String>,
    ) -> std::collections::HashSet<String> {
        let mut resolved = std::collections::HashSet::new();
        if needed.is_empty() {
            return resolved;
        }
        let Some(mut cursor) = manifest.properties.get(archive_prop_key).cloned() else {
            return resolved;
        };

        for _ in 0..super::MAX_WAL_TX_ARCHIVE_DEPTH {
            let path = if cursor.contains('/') {
                Path::from(cursor.as_str())
            } else {
                self.manifest_dir.clone().join(cursor.as_str())
            };
            let bytes = match self.store.get(&path).await {
                Ok(res) => match res.bytes().await {
                    Ok(b) => b,
                    Err(e) => {
                        tracing::warn!(
                            path = %path,
                            error = %e,
                            "Failed to read token archive bytes"
                        );
                        break;
                    }
                },
                Err(e) => {
                    tracing::warn!(
                        path = %path,
                        error = %e,
                        "Failed to load token archive"
                    );
                    break;
                }
            };
            let archive: super::WalTxArchive = match serde_json::from_slice(&bytes) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        path = %path,
                        error = %e,
                        "Failed to decode token archive JSON"
                    );
                    break;
                }
            };
            for token in &archive.tx_ids {
                let trimmed = token.trim();
                if needed.contains(trimmed) {
                    resolved.insert(trimmed.to_string());
                }
            }
            if resolved.len() == needed.len() {
                break;
            }
            match archive.prev {
                Some(prev) => cursor = prev,
                None => break,
            }
        }

        resolved
    }

    pub(crate) async fn resolve_archived_wal_txs(
        &self,
        manifest: &Manifest,
        needed: &std::collections::HashSet<uuid::Uuid>,
    ) -> std::collections::HashSet<uuid::Uuid> {
        if needed.is_empty() {
            return std::collections::HashSet::new();
        }
        let needed_strs: std::collections::HashSet<String> =
            needed.iter().map(|u| u.to_string()).collect();
        let resolved_strs = self
            .resolve_archived_tokens(manifest, super::WAL_TX_ARCHIVE_KEY, &needed_strs)
            .await;
        resolved_strs
            .into_iter()
            .filter_map(|s| uuid::Uuid::parse_str(&s).ok())
            .collect()
    }

    /// Return `true` if coordinated work unit `unit_id` is durably recorded in
    /// `manifest`'s inline `benodb.committed_work_units` or rolled archives.
    pub(crate) async fn is_work_unit_committed(&self, manifest: &Manifest, unit_id: &str) -> bool {
        let target = unit_id.trim();
        if target.is_empty() {
            return false;
        }
        if let Some(inline) = manifest.properties.get(super::COMMITTED_WORK_UNITS_KEY)
            && inline.split(',').any(|t| t.trim() == target)
        {
            return true;
        }
        let mut needed = std::collections::HashSet::new();
        needed.insert(target.to_string());
        self.resolve_archived_tokens(manifest, super::WORK_UNITS_ARCHIVE_KEY, &needed)
            .await
            .contains(target)
    }
}

/// Whether a manifest file's partition summary could match `expr` (#157).
///
/// A manifest without summaries (old / foreign manifests, unpartitioned
/// tables) always passes: pruning only ever uses what the spec summary proves.
fn manifest_partition_summary_matches(
    entry: &crate::core::manifest::types::ManifestListEntry,
    expr: &crate::core::planner::FilterExpr,
) -> bool {
    if entry.partition_stats.is_empty() {
        return true;
    }
    // Reuse the entry-level stats prune on a synthetic entry carrying the
    // manifest's partition summary as column stats. record_count stays at the
    // max so the "all values null" rule cannot fire without a real row count.
    let synthetic = ManifestEntry {
        column_stats: entry.partition_stats.clone(),
        record_count: i64::MAX,
        ..Default::default()
    };
    crate::core::planner::QueryPlanner::new().might_match_expr(&synthetic, expr)
}

#[cfg(test)]
mod delete_seq_tests {
    use super::*;
    use crate::core::manifest::{DeleteContent, DeleteFile};

    #[test]
    fn delete_file_applies_to_entry_enforces_v2_sequence_numbers() {
        let root = "memory:///seq_test";
        let make_entry = |seq: Option<i64>| ManifestEntry {
            file_path: format!("{root}/seg_1.parquet"),
            sequence_number: seq,
            ..Default::default()
        };
        let make_del = |content: DeleteContent, seq: Option<i64>| DeleteFile {
            file_path: format!("{root}/del.parquet"),
            content,
            file_size_bytes: 1,
            record_count: 1,
            partition_values: std::collections::HashMap::new(),
            sequence_number: seq,
        };
        let eq = DeleteContent::Equality {
            equality_ids: vec![1],
        };
        let dv = DeleteContent::DeletionVector {
            puffin_file_path: format!("{root}/dv.puffin"),
            referenced_data_file: Some(format!("{root}/seg_1.parquet")),
            content_offset: 0,
            content_size_in_bytes: 1,
        };

        assert!(ManifestManager::delete_file_applies_to_entry(
            root,
            &make_entry(Some(2)),
            &make_del(eq.clone(), Some(3))
        ));
        assert!(!ManifestManager::delete_file_applies_to_entry(
            root,
            &make_entry(Some(3)),
            &make_del(eq.clone(), Some(3))
        ));
        assert!(!ManifestManager::delete_file_applies_to_entry(
            root,
            &make_entry(Some(4)),
            &make_del(eq, Some(3))
        ));

        assert!(ManifestManager::delete_file_applies_to_entry(
            root,
            &make_entry(Some(3)),
            &make_del(DeleteContent::Position, Some(3))
        ));
        assert!(!ManifestManager::delete_file_applies_to_entry(
            root,
            &make_entry(Some(4)),
            &make_del(DeleteContent::Position, Some(3))
        ));
        assert!(ManifestManager::delete_file_applies_to_entry(
            root,
            &make_entry(Some(3)),
            &make_del(dv.clone(), Some(3))
        ));
        assert!(!ManifestManager::delete_file_applies_to_entry(
            root,
            &make_entry(Some(4)),
            &make_del(dv, Some(3))
        ));
    }
}
