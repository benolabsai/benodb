// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use crate::core::table_format::PollOutcome;
/// External catalog integrations and Iceberg table registration.
///
/// Contains methods on `Table` for:
/// - `from_nessie`, `from_glue`, `from_hive`
/// - `register_external`, `detect_iceberg_rest`, `new_from_rest`
/// - `spawn_iceberg_observer`, `check_and_import_new_snapshot`, `import_iceberg_snapshot`
use anyhow::{Context, Result};
use object_store::ObjectStore;
use std::sync::Arc;

use super::Table;
use crate::core::manifest::{Manifest, ManifestManager};
use crate::core::storage::create_object_store;
use crate::core::table::builder::TableBuilder;
use object_store::ObjectStoreExt as _;

impl Table {
    /// Load a table from Nessie Catalog at specific branch/tag/hash
    pub async fn from_nessie(
        nessie_config: crate::core::nessie::NessieConfig,
        namespace: &str,
        table: &str,
        _ref_hash: Option<String>,
    ) -> Result<Self> {
        use crate::core::catalog::Catalog;
        let client = crate::core::catalog::nessie::NessieClient::new(nessie_config.uri.clone());
        let metadata = client.load_table(namespace, table).await?;

        // We use a local path for the BenoDB artifacts for this external table
        let local_uri = format!("file:///tmp/benodb_nessie_{}_{}", namespace, table);

        tracing::info!(
            "Resolved Nessie table {} to metadata: {}",
            table,
            metadata.location
        );

        let mut table_obj = Self::register_external(local_uri, &metadata.location).await?;
        table_obj.catalog_state.catalog = Some(Arc::new(client));
        table_obj.catalog_state.namespace = Some(namespace.to_string());
        table_obj.catalog_state.table_name = Some(table.to_string());
        Ok(table_obj)
    }

    /// Load a table from AWS Glue Catalog
    pub async fn from_glue(
        catalog_id: Option<String>,
        namespace: &str,
        table: &str,
    ) -> Result<Self> {
        use crate::core::catalog::Catalog;
        let client = crate::core::catalog::glue::GlueCatalogClient::new(catalog_id).await?;
        let metadata = client.load_table(namespace, table).await?;

        // Use local path for artifacts
        let local_uri = format!("file:///tmp/benodb_glue_{}_{}", namespace, table);
        tracing::info!(
            "Resolved Glue table {}.{} to metadata: {}",
            namespace,
            table,
            metadata.location
        );

        let mut table_obj = Self::register_external(local_uri, &metadata.location).await?;
        table_obj.catalog_state.catalog = Some(Arc::new(client));
        table_obj.catalog_state.namespace = Some(namespace.to_string());
        table_obj.catalog_state.table_name = Some(table.to_string());
        Ok(table_obj)
    }

    /// Load a table from Hive Metastore
    /// address: "host:port" or "thrift://host:port"
    pub async fn from_hive(address: &str, namespace: &str, table: &str) -> Result<Self> {
        use crate::core::catalog::Catalog;
        let client = crate::core::catalog::hive::HiveMetastoreClient::new(address.to_string())?;
        let metadata = client.load_table(namespace, table).await?;

        let local_uri = format!("file:///tmp/benodb_hive_{}_{}", namespace, table);
        tracing::info!(
            "Resolved Hive table {}.{} to metadata: {}",
            namespace,
            table,
            metadata.location
        );

        let mut table_obj = Self::register_external(local_uri, &metadata.location).await?;
        table_obj.catalog_state.catalog = Some(Arc::new(client));
        table_obj.catalog_state.namespace = Some(namespace.to_string());
        table_obj.catalog_state.table_name = Some(table.to_string());
        Ok(table_obj)
    }

    /// Register an existing Iceberg table for Layered Indexing
    pub async fn register_external(uri: String, iceberg_metadata_uri: &str) -> Result<Self> {
        create_object_store(&uri)?;

        // Delta Lake tables carry their log under `<table>/_delta_log/` and
        // Hudi tables their timeline under `<table>/.hoodie/`; an Iceberg
        // metadata layout never does. Probe before assuming Iceberg.
        if Self::upstream_is_delta(iceberg_metadata_uri).await? {
            return Self::register_delta(uri, iceberg_metadata_uri, None).await;
        }
        if Self::upstream_is_hudi(iceberg_metadata_uri).await? {
            return Self::register_hudi(uri, iceberg_metadata_uri, None).await;
        }

        // Determine if iceberg_metadata_uri is a directory (table location) or a file (metadata file)
        let (meta_store_uri, filename) = {
            let meta_url =
                url::Url::parse(iceberg_metadata_uri).context("Invalid iceberg_metadata_uri")?;
            let meta_path_str = meta_url.path();
            let meta_path = std::path::Path::new(meta_path_str);

            let path_str = meta_path_str.to_string();
            if path_str.ends_with(".metadata.json")
                || path_str.ends_with(".json") && path_str.contains("metadata")
            {
                // It's a metadata file path
                let parent_dir = meta_path
                    .parent()
                    .context("No parent directory for metadata file")?;
                let fname = meta_path
                    .file_name()
                    .context("No filename for metadata file")?
                    .to_str()
                    .ok_or_else(|| anyhow::anyhow!("Non-UTF8 metadata filename"))?
                    .to_string();

                let store_uri = if iceberg_metadata_uri.starts_with("file://") {
                    format!("file://{}", parent_dir.display())
                } else {
                    let mut base_url = meta_url.clone();
                    if let Some(parent_str) = parent_dir.to_str() {
                        base_url.set_path(parent_str);
                    }
                    base_url.to_string()
                };
                (store_uri, fname)
            } else {
                // It's a table directory, look for metadata file inside metadata/ subdirectory
                let metadata_dir = if iceberg_metadata_uri.starts_with("file://") {
                    format!("file://{}/metadata", meta_path_str)
                } else {
                    format!("{}/metadata", iceberg_metadata_uri.trim_end_matches('/'))
                };

                tracing::debug!(
                    "Table location appears to be a directory. Looking for metadata in: {}",
                    metadata_dir
                );

                (metadata_dir, "v1.metadata.json".to_string())
            }
        };

        let iceberg_meta_store = create_object_store(&meta_store_uri)?;

        tracing::info!("Linking external Iceberg table: {}", iceberg_metadata_uri);

        // 1. Load Iceberg Metadata
        let path = object_store::path::Path::from(filename.as_str());
        let ret = iceberg_meta_store.get(&path).await?;
        let bytes = ret.bytes().await?;
        let iceberg_meta: crate::core::iceberg::IcebergTableMetadata =
            serde_json::from_slice(&bytes)?;

        // 2. Map Iceberg Schema to BenoDB Schema
        let current_schema_json = iceberg_meta
            .schemas
            .iter()
            .find(|s| {
                s.get("schema-id").and_then(|v| v.as_i64())
                    == Some(iceberg_meta.current_schema_id as i64)
            })
            .unwrap_or_else(|| {
                tracing::warn!(
                    "Could not find schema with ID {}, falling back to first schema",
                    iceberg_meta.current_schema_id
                );
                &iceberg_meta.schemas[0]
            });
        let schema_ref = crate::core::iceberg::iceberg_json_to_arrow_schema(current_schema_json)
            .context("Failed to map upstream Iceberg schema")?;

        // 3. Initialize BenoDB Table
        let mut table = Self::create_async(uri.clone(), schema_ref.clone()).await?;

        // Root data_store carefully: if file, root at / to support absolute paths in manifests.
        let data_store_uri = if iceberg_meta.location.starts_with("file://")
            || iceberg_meta.location.starts_with("file:/")
            || iceberg_meta.location.starts_with('/')
        {
            "file:///".to_string()
        } else if iceberg_meta.location.starts_with("s3://") {
            let url = url::Url::parse(&iceberg_meta.location)?;
            format!("s3://{}/", url.host_str().unwrap_or(""))
        } else {
            iceberg_meta.location.clone()
        };
        table.data_store = Some(create_object_store(&data_store_uri)?);

        // 4. Import Snapshot (Incremental Indexing Trigger)
        if let Some(snapshot_id) = iceberg_meta.current_snapshot_id {
            table
                .import_iceberg_snapshot(snapshot_id, &iceberg_meta, iceberg_meta_store)
                .await?;
        }

        Ok(table)
    }

    /// Manually poll the upstream Delta log and import new versions.
    ///
    /// This is the explicit poll call: one small `HEAD` for
    /// `_delta_log/{last_seen+1:020}.json` — no bucket listing. On a hit the
    /// new commit files are fetched directly and replayed on top of the
    /// overlay's current file set, indexes are built for the newly appended
    /// files only (the backfill skips entries that already carry the
    /// required index types), and the imported version is recorded on the
    /// overlay manifest so the next poll resumes without a full scan.
    ///
    /// Automatic polling (the scheduling loop, backoff cadence, and refresh
    /// wiring) lives in the benodb-enterprise repo; this method is the
    /// primitive it drives.
    pub async fn poll_external_table(&self, upstream_uri: &str) -> Result<PollOutcome> {
        let format = crate::core::table_format::DeltaFormat {
            table_uri: upstream_uri.to_string(),
            sidecar_store: None,
            sidecar_uri: None,
        };
        let store = create_object_store(upstream_uri)?;
        let manager = ManifestManager::new(self.store.clone(), "", &self.uri);

        // Seed `last_seen` and the base entry set from the overlay's latest
        // manifest so a poll resumes from where the last import stopped.
        let (manifest, _) = manager.load_latest().await?;
        let last_seen: u64 = manifest
            .properties
            .get("delta.version")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let base_entries = manager.load_all_entries(&manifest).await?;

        let Some((version, entries)) =
            crate::core::table_format::poll_upstream(&format, &store, last_seen, base_entries)
                .await?
        else {
            return Ok(PollOutcome::Quiet);
        };

        manager.commit_synced_snapshot(entries).await?;

        // Index the newly appended files only: the backfill is idempotent
        // and skips entries that already carry the required index types.
        // It runs as a background task so the poll returns while the build
        // catches up; until it finishes, queries search the existing
        // indexes for old data and scan the newly appended files (issue
        // #100's fallback window). `wait_for_background_tasks_async` joins
        // it.
        let cols = self.indexing.index_columns.read().clone();
        if !cols.is_empty() {
            let backfill_table = self.clone_for_background();
            let handle = tokio::spawn(async move {
                if let Err(e) = backfill_table.backfill_indexes_async(cols).await {
                    tracing::error!("external table poll: index build failed: {}", e);
                }
            });
            self.background_tasks.lock().await.push(handle);
        }

        // Record the imported version on the overlay manifest.
        let mut props = std::collections::HashMap::new();
        props.insert("delta.version".to_string(), version.to_string());
        manager.update_properties(props).await?;

        Ok(PollOutcome::Imported(version))
    }

    /// Probe whether an upstream table location is a Hudi table.
    ///
    /// Every Hudi table carries `.hoodie/hoodie.properties`. One cheap
    /// `HEAD`, no listing.
    pub(crate) async fn upstream_is_hudi(upstream_uri: &str) -> Result<bool> {
        let store = create_object_store(upstream_uri)?;
        store
            .head(&object_store::path::Path::from(".hoodie/hoodie.properties"))
            .await
            .is_ok()
            .then_some(true)
            .ok_or_else(|| anyhow::anyhow!("not a Hudi table"))
            .or(Ok(false))
    }

    /// Register an existing Hudi table for read-only overlay indexing.
    ///
    /// `version` pins a historical instant (time travel, the instant's
    /// `yyyyMMddHHmmss` value as an integer); `None` materializes the
    /// latest. The upstream table is never written. MOR file groups are
    /// merged at snapshot load and materialized as Parquet under this
    /// table's own (overlay) location; a build without the `hudi` feature
    /// rejects MOR tables fail-closed.
    pub async fn register_hudi(
        uri: String,
        upstream_uri: &str,
        version: Option<i64>,
    ) -> Result<Self> {
        use crate::core::table_format::TableFormat;

        let upstream_store = create_object_store(upstream_uri)?;
        let format = crate::core::table_format::HudiFormat {
            table_uri: upstream_uri.to_string(),
            // Materialized MOR file groups live under this table's own
            // (BenoDB-owned) location, never upstream.
            overlay: Some((create_object_store(&uri)?, uri.clone())),
        };
        let snapshot = match version {
            Some(v) => format.load_snapshot_at(upstream_store.clone(), v).await?,
            None => format.load_snapshot(upstream_store).await?,
        };
        let arrow_schema = snapshot
            .arrow_schema
            .clone()
            .context("Hudi snapshot carries no Arrow schema")?;

        tracing::info!(
            "Linking external Hudi table: {} (version {})",
            upstream_uri,
            snapshot.snapshot_id
        );

        let mut table = Self::create_async(uri.clone(), arrow_schema).await?;

        // Root data_store so the qualified absolute data-file paths resolve
        // (same convention as the Iceberg import path).
        let data_store_uri = if upstream_uri.starts_with("file://")
            || upstream_uri.starts_with("file:/")
            || upstream_uri.starts_with('/')
        {
            "file:///".to_string()
        } else if upstream_uri.starts_with("s3://") {
            let url = url::Url::parse(upstream_uri)?;
            format!("s3://{}/", url.host_str().unwrap_or(""))
        } else {
            upstream_uri.to_string()
        };
        table.data_store = Some(create_object_store(&data_store_uri)?);

        let manifest_manager = ManifestManager::new(table.store.clone(), "", &table.uri);
        manifest_manager
            .commit_synced_snapshot(snapshot.data_entries)
            .await?;
        // Record the imported instant so polls and the detached sync worker
        // resume from here.
        let mut props = std::collections::HashMap::new();
        props.insert("hudi.version".to_string(), snapshot.snapshot_id.to_string());
        manifest_manager.update_properties(props).await?;

        Ok(table)
    }

    /// Probe whether an upstream table location is a Delta Lake table.
    ///
    /// Every valid Delta table has a version-0 commit under `_delta_log/`,
    /// and `_last_checkpoint` exists once any checkpoint has been written.
    /// Two cheap `HEAD`s, no listing.
    pub(crate) async fn upstream_is_delta(upstream_uri: &str) -> Result<bool> {
        let store = create_object_store(upstream_uri)?;
        for marker in [
            "_delta_log/00000000000000000000.json",
            "_delta_log/_last_checkpoint",
        ] {
            if store
                .head(&object_store::path::Path::from(marker))
                .await
                .is_ok()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Register an existing Delta Lake table for read-only overlay indexing.
    ///
    /// `version` pins a historical Delta version (time travel); `None`
    /// materializes the latest. The upstream table is never written.
    pub async fn register_delta(
        uri: String,
        upstream_uri: &str,
        version: Option<i64>,
    ) -> Result<Self> {
        use crate::core::table_format::{DeltaFormat, TableFormat};

        let upstream_store = create_object_store(upstream_uri)?;
        let format = DeltaFormat {
            table_uri: upstream_uri.to_string(),
            sidecar_store: Some(create_object_store(&uri)?),
            sidecar_uri: Some(uri.clone()),
        };
        let snapshot = match version {
            Some(v) => format.load_snapshot_at(upstream_store.clone(), v).await?,
            None => format.load_snapshot(upstream_store).await?,
        };
        let arrow_schema = snapshot
            .arrow_schema
            .clone()
            .context("Delta snapshot carries no Arrow schema")?;

        tracing::info!(
            "Linking external Delta table: {} (version {})",
            upstream_uri,
            snapshot.snapshot_id
        );

        let mut table = Self::create_async(uri.clone(), arrow_schema).await?;

        // Root data_store so the qualified absolute data-file paths resolve
        // (same convention as the Iceberg import path).
        let data_store_uri = if upstream_uri.starts_with("file://")
            || upstream_uri.starts_with("file:/")
            || upstream_uri.starts_with('/')
        {
            "file:///".to_string()
        } else if upstream_uri.starts_with("s3://") {
            let url = url::Url::parse(upstream_uri)?;
            format!("s3://{}/", url.host_str().unwrap_or(""))
        } else {
            upstream_uri.to_string()
        };
        table.data_store = Some(create_object_store(&data_store_uri)?);

        let manifest_manager = ManifestManager::new(table.store.clone(), "", &table.uri);
        manifest_manager
            .commit_synced_snapshot(snapshot.data_entries)
            .await?;
        Ok(table)
    }

    /// Detect if a URI is an Iceberg REST Catalog endpoint
    pub(crate) fn detect_iceberg_rest(
        uri: &str,
    ) -> Option<(String, Option<String>, String, String)> {
        if !uri.starts_with("http") {
            return None;
        }

        let ns_marker = "/namespaces/";
        let t_marker = "/tables/";

        let ns_idx = uri.find(ns_marker)?;
        let t_idx = uri.find(t_marker)?;

        if ns_idx >= t_idx {
            return None;
        }

        // Find /v1/ which precedes namespaces
        let v1_idx = uri.find("/v1")?;
        if v1_idx >= ns_idx {
            return None;
        }

        let base_url = uri[..v1_idx].to_string();

        let prefix_start = v1_idx + 3;
        let prefix_end = ns_idx;
        let prefix = if prefix_end > prefix_start {
            let p = &uri[prefix_start..prefix_end];
            let trimmed = p.trim_matches('/');
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        } else {
            None
        };

        let namespace = uri[ns_idx + ns_marker.len()..t_idx].to_string();
        let table_name = uri[t_idx + t_marker.len()..].to_string();

        Some((base_url, prefix, namespace, table_name))
    }

    pub(crate) async fn new_from_rest(
        base_url: String,
        prefix: Option<String>,
        namespace: String,
        table_name: String,
        rest_uri: &str,
    ) -> Result<Self> {
        use crate::core::catalog::Catalog;
        use crate::core::catalog::rest::RestCatalogClient;

        let client = RestCatalogClient::new(base_url, prefix);
        let metadata = client.load_table(&namespace, &table_name).await?;

        // Derive local native URI (Cache location for layered index)
        let cache_dir = std::env::var("BDB_CACHE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("benodb_cache"));

        if !cache_dir.exists() {
            let _ = std::fs::create_dir_all(&cache_dir);
        }

        let safe_name = rest_uri
            .replace("://", "_")
            .replace("/", "_")
            .replace(":", "_");
        let native_uri_path = cache_dir.join(safe_name);
        let native_uri = format!("file://{}", native_uri_path.display());

        let store = create_object_store(&native_uri)?;

        // Check if already registered
        let manager = ManifestManager::new(store.clone(), "", &native_uri);
        let (_, version) = manager
            .load_latest()
            .await
            .unwrap_or((Manifest::default(), 0));

        if version > 0 {
            let mut table = TableBuilder::new(native_uri)
                .with_index_all(false)
                .build_async()
                .await?;
            table.catalog_state.catalog = Some(Arc::new(client));
            table.catalog_state.namespace = Some(namespace);
            table.catalog_state.table_name = Some(table_name);
            Ok(table)
        } else {
            tracing::debug!(
                "Checking if warehouse location is a BenoDB table: {}",
                metadata.location
            );

            match create_object_store(&metadata.location) {
                Ok(warehouse_store) => {
                    let warehouse_manager =
                        ManifestManager::new(warehouse_store, "", &metadata.location);

                    match warehouse_manager.load_latest().await {
                        Ok((_, warehouse_version)) => {
                            if warehouse_version > 0 {
                                tracing::info!(
                                    "✅ Opening existing BenoDB table from REST catalog: {}",
                                    metadata.location
                                );
                                let mut table = TableBuilder::new(metadata.location)
                                    .with_index_all(false)
                                    .build_async()
                                    .await?;
                                table.catalog_state.catalog = Some(Arc::new(client));
                                table.catalog_state.namespace = Some(namespace);
                                table.catalog_state.table_name = Some(table_name);
                                return Ok(table);
                            } else {
                                tracing::info!(
                                    "✅ Creating new BenoDB table at warehouse location: {}",
                                    metadata.location
                                );
                                let current_schema = metadata
                                    .schemas
                                    .iter()
                                    .find(|s| s.schema_id == metadata.current_schema_id)
                                    .or_else(|| metadata.schemas.last())
                                    .ok_or_else(|| {
                                        anyhow::anyhow!("No schema found in table metadata")
                                    })?;
                                let schema_ref = Arc::new(current_schema.to_arrow());
                                let table =
                                    Self::create_async(metadata.location.clone(), schema_ref)
                                        .await?;
                                return Ok(table);
                            }
                        }
                        _ => {
                            tracing::debug!(
                                "ℹ️  Warehouse location has no manifest, trying external Iceberg import or creating new table"
                            );
                        }
                    }
                }
                Err(e) => {
                    tracing::debug!(
                        "ℹ️  Could not access warehouse location: {}. Trying external Iceberg import.",
                        e
                    );
                }
            }

            tracing::info!(
                "Auto-registering Iceberg table from REST catalog: {}",
                rest_uri
            );
            let mut table = Self::register_external(native_uri, &metadata.location).await?;

            table.catalog_state.catalog = Some(Arc::new(client));
            table.catalog_state.namespace = Some(namespace);
            table.catalog_state.table_name = Some(table_name);
            Ok(table)
        }
    }

    /// Start a background observer to watch an external Iceberg table for changes
    pub async fn spawn_iceberg_observer(
        &self,
        iceberg_metadata_uri: String,
        interval: std::time::Duration,
    ) -> Result<()> {
        let table = self.clone_for_background();
        let mut shutdown_rx = self.subscribe_daemon_shutdown();

        self.spawn_daemon_loop(async move {
            let mut last_processed_snapshot = None;
            let mut ticker = tokio::time::interval(interval);

            loop {
                tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            tracing::debug!("Shutdown requested, stopping iceberg observer");
                            break;
                        }
                    }
                    _ = ticker.tick() => {
                        if *shutdown_rx.borrow() {
                            tracing::debug!("Shutdown requested, stopping iceberg observer");
                            break;
                        }
                        match table
                            .check_and_import_new_snapshot(
                                &iceberg_metadata_uri,
                                &mut last_processed_snapshot,
                            )
                            .await
                        {
                            Ok(true) => tracing::debug!("Snapshot Observer: New snapshot processed."),
                            Ok(false) => {}
                            Err(e) => tracing::error!("Snapshot Observer Error: {}", e),
                        }
                    }
                }
            }
        });

        Ok(())
    }

    async fn check_and_import_new_snapshot(
        &self,
        iceberg_metadata_uri: &str,
        last_snapshot_id: &mut Option<i64>,
    ) -> Result<bool> {
        let meta_url =
            url::Url::parse(iceberg_metadata_uri).context("Invalid iceberg_metadata_uri")?;
        let meta_path_str = meta_url.path();
        let meta_path_obj = std::path::Path::new(meta_path_str);
        let parent_dir = meta_path_obj.parent().context("No parent directory")?;
        let filename = meta_path_obj
            .file_name()
            .context("No filename")?
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("Non-UTF8 metadata filename"))?;

        let meta_store_uri = if iceberg_metadata_uri.starts_with("file://") {
            format!("file://{}", parent_dir.display())
        } else {
            let mut base_url = meta_url.clone();
            if let Some(parent_str) = parent_dir.to_str() {
                base_url.set_path(parent_str);
            }
            base_url.to_string()
        };

        let iceberg_meta_store = create_object_store(&meta_store_uri)?;
        let path = object_store::path::Path::from(filename);
        let ret = iceberg_meta_store.get(&path).await?;
        let bytes = ret.bytes().await?;
        let iceberg_meta: crate::core::iceberg::IcebergTableMetadata =
            serde_json::from_slice(&bytes)?;

        if let Some(current_id) = iceberg_meta.current_snapshot_id
            && Some(current_id) != *last_snapshot_id
        {
            self.import_iceberg_snapshot(current_id, &iceberg_meta, iceberg_meta_store)
                .await?;
            *last_snapshot_id = Some(current_id);
            return Ok(true);
        }

        Ok(false)
    }

    pub(crate) async fn import_iceberg_snapshot(
        &self,
        snapshot_id: i64,
        meta: &crate::core::iceberg::IcebergTableMetadata,
        iceberg_store: Arc<dyn ObjectStore>,
    ) -> Result<()> {
        // The read path lives behind the `TableFormat` trait: `IcebergFormat`
        // translates the upstream snapshot into `ManifestEntry`/`DeleteFile`
        // structures, and this overlay commits them like any native snapshot.
        use crate::core::table_format::TableFormat;
        let format = crate::core::table_format::IcebergFormat {
            metadata: meta.clone(),
            data_store: self.data_store.clone(),
        };
        let snapshot = format.load_snapshot(iceberg_store).await?;
        anyhow::ensure!(
            snapshot.snapshot_id == snapshot_id,
            "IcebergFormat loaded snapshot {} but {} was requested",
            snapshot.snapshot_id,
            snapshot_id
        );

        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        manifest_manager
            .commit_synced_snapshot(snapshot.data_entries)
            .await?;

        Ok(())
    }
}

#[cfg(test)]
mod delete_link_tests {
    use crate::core::manifest::types::{DeleteContent, DeleteFile, ManifestEntry};
    use crate::core::table_format::link_delete_files;
    use std::collections::HashMap;

    fn entry(path: &str, partition: Option<(&str, &str)>) -> ManifestEntry {
        let mut partition_values = HashMap::new();
        if let Some((k, v)) = partition {
            partition_values.insert(k.to_string(), serde_json::json!(v));
        }
        ManifestEntry {
            file_path: path.to_string(),
            file_size_bytes: 1,
            record_count: 1,
            file_checksum: None,
            index_files: Vec::new(),
            delete_files: Vec::new(),
            column_stats: HashMap::new(),
            partition_values,
            clustering_strategy: None,
            clustering_columns: None,
            min_clustering_score: None,
            max_clustering_score: None,
            normalization_mins: None,
            normalization_maxs: None,
            first_row_id: None,
            added_snapshot_id: None,
            sequence_number: None,
            file_sequence_number: None,
        }
    }

    fn position_delete(path: &str, partition: Option<(&str, &str)>) -> DeleteFile {
        let mut partition_values = HashMap::new();
        if let Some((k, v)) = partition {
            partition_values.insert(k.to_string(), serde_json::json!(v));
        }
        DeleteFile {
            file_path: path.to_string(),
            content: DeleteContent::Position,
            file_size_bytes: 1,
            record_count: 1,
            partition_values,
            sequence_number: None,
        }
    }

    /// Delete files must link across manifests: a position delete in one
    /// manifest applies to a data file listed by another when the partitions
    /// match.
    #[test]
    fn cross_manifest_partition_scope_links() {
        let mut data = vec![
            entry("s3://warehouse/t/data/a.parquet", Some(("region", "us"))),
            entry("s3://warehouse/t/data/b.parquet", Some(("region", "eu"))),
        ];
        let deletes = vec![position_delete(
            "s3://warehouse/t/data/del.parquet",
            Some(("region", "us")),
        )];
        link_delete_files(&mut data, &deletes);
        assert_eq!(data[0].delete_files.len(), 1);
        assert!(data[1].delete_files.is_empty());
    }

    /// A deletion vector naming its target data file must not leak to other
    /// files in the same partition.
    #[test]
    fn deletion_vector_targets_only_the_referenced_file() {
        let mut data = vec![
            entry("s3://warehouse/t/data/a.parquet", None),
            entry("s3://warehouse/t/data/b.parquet", None),
        ];
        let deletes = vec![DeleteFile {
            file_path: "s3://warehouse/t/data/dv.puffin".to_string(),
            content: DeleteContent::DeletionVector {
                puffin_file_path: "s3://warehouse/t/data/dv.puffin".to_string(),
                referenced_data_file: Some("s3a://warehouse/t/data/b.parquet".to_string()),
                content_offset: 0,
                content_size_in_bytes: 1,
            },
            file_size_bytes: 1,
            record_count: 1,
            partition_values: HashMap::new(),
            sequence_number: None,
        }];
        link_delete_files(&mut data, &deletes);
        assert!(data[0].delete_files.is_empty());
        assert_eq!(data[1].delete_files.len(), 1);
    }
}
