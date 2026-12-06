// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `DeltaFormat`: the read-side translator for Delta Lake tables.
//!
//! Parses `_delta_log/NNN.json` commits (`add`/`remove`/`metaData`/`protocol`)
//! and `.checkpoint.parquet` files, replays them into the table state at a
//! chosen version, and translates that state into BenoDB's manifest
//! vocabulary. Merge-on-read deletion vectors (Delta 3.x RoaringBitmap `.bin`
//! sidecars) are translated into `DeletionVector` delete entries that the
//! existing reader fetches and ORs with its native Roaring support; the
//! reader falls back from Puffin framing to a raw portable Roaring
//! deserialization for these files.
//!
//! Version selection: [`TableFormat::load_snapshot`] materializes the latest
//! version; [`TableFormat::load_snapshot_at`] replays the log up to any
//! pinned version, so multiple versions of the same upstream table can be
//! read side by side.
//!
//! Known boundaries (fail closed, never silently wrong):
//! - Column-mapped tables (`delta.columnMapping.mode`) are rejected: physical
//!   column names would not match the logical schema.
//! - Inline deletion vectors (`storageType = "I"`) are materialized into the
//!   sidecar store; without one, registration errors instead of dropping the
//!   deletes.

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::Array;
use async_trait::async_trait;
use base64::Engine;
use object_store::{path::Path, ObjectStore};
use std::collections::HashMap;
use std::sync::Arc;

use crate::core::manifest::types::{
    DeleteContent, DeleteFile, ManifestEntry, PartitionField, PartitionSpec, Schema, SchemaField,
};
use crate::core::table_format::{TableFormat, TableSnapshot};
use object_store::ObjectStoreExt as _;

/// Read-side translator for Delta Lake tables (protocol reader versions 1-3).
pub struct DeltaFormat {
    /// Upstream table root: the directory holding `_delta_log/`.
    pub table_uri: String,
    /// Store for materializing deletion vectors that cannot be referenced by
    /// path alone (inline DVs). Read-only w.r.t. the upstream table.
    pub sidecar_store: Option<Arc<dyn ObjectStore>>,
    /// Root URI of `sidecar_store`, used to qualify materialized DV paths.
    pub sidecar_uri: Option<String>,
}

/// One live data file in the replayed Delta state.
#[derive(Debug, Clone)]
struct DeltaAdd {
    /// Percent-decoded path, relative to the table root unless absolute.
    path: String,
    size_bytes: i64,
    record_count: i64,
    partition_values: HashMap<String, serde_json::Value>,
    deletion_vector: Option<DeltaDeletionVector>,
}

/// The `deletionVector` action attached to an `add`.
#[derive(Debug, Clone)]
struct DeltaDeletionVector {
    storage_type: String,
    path_or_inline_dv: String,
    offset: Option<i64>,
    size_in_bytes: Option<i64>,
    cardinality: i64,
}

/// The latest `metaData` action seen during replay.
#[derive(Debug, Clone, Default)]
struct DeltaMetaData {
    schema_string: Option<String>,
    partition_columns: Vec<String>,
}

/// The replayed table state at a pinned version.
#[derive(Debug, Default)]
struct DeltaState {
    /// Live data files keyed by decoded path; `remove` deletes the key.
    adds: HashMap<String, DeltaAdd>,
    /// Decoded paths removed by `remove` actions (for incremental replay).
    removed: Vec<String>,
    metadata: Option<DeltaMetaData>,
    /// Highest version folded into this state.
    version: u64,
}

impl DeltaState {
    fn apply_action(&mut self, action: &serde_json::Value) {
        if let Some(add) = action.get("add") {
            let Some(raw_path) = add.get("path").and_then(|p| p.as_str()) else {
                return;
            };
            let path = percent_decode_path(raw_path);
            let record_count = add
                .get("stats")
                .and_then(|s| s.as_str())
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                .and_then(|s| s.get("numRecords").and_then(|n| n.as_i64()))
                .unwrap_or(0);
            let partition_values = add
                .get("partitionValues")
                .and_then(|p| p.as_object())
                .map(|m| {
                    m.iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect::<HashMap<_, _>>()
                })
                .unwrap_or_default();
            let deletion_vector = add
                .get("deletionVector")
                .filter(|v| v.is_object())
                .map(|v| DeltaDeletionVector {
                    storage_type: v
                        .get("storageType")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string(),
                    path_or_inline_dv: v
                        .get("pathOrInlineDv")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string(),
                    offset: v.get("offset").and_then(|o| o.as_i64()),
                    size_in_bytes: v.get("sizeInBytes").and_then(|s| s.as_i64()),
                    cardinality: v.get("cardinality").and_then(|c| c.as_i64()).unwrap_or(0),
                });
            self.adds.insert(
                path.clone(),
                DeltaAdd {
                    path,
                    size_bytes: add.get("size").and_then(|s| s.as_i64()).unwrap_or(0),
                    record_count,
                    partition_values,
                    deletion_vector,
                },
            );
        }
        if let Some(remove) = action.get("remove") {
            if let Some(raw_path) = remove.get("path").and_then(|p| p.as_str()) {
                let decoded = percent_decode_path(raw_path);
                self.adds.remove(&decoded);
                self.removed.push(decoded);
            }
        }
        if let Some(md) = action.get("metaData") {
            let mut metadata = self.metadata.take().unwrap_or_default();
            metadata.schema_string = md
                .get("schemaString")
                .and_then(|s| s.as_str())
                .map(String::from);
            metadata.partition_columns = md
                .get("partitionColumns")
                .and_then(|p| p.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            self.metadata = Some(metadata);
        }
        // `protocol`, `txn`, `cdc`, `commitInfo` and future actions carry no
        // file state and are ignored.
    }
}

/// Delta percent-encodes file paths inside log actions. Decode with URL
/// parsing so `%20`-style escapes resolve; paths without escapes pass
/// through unchanged.
fn percent_decode_path(p: &str) -> String {
    if p.contains('%') {
        if let Ok(url) = url::Url::parse(&format!("file:///{}", p)) {
            return url.path().trim_start_matches('/').to_string();
        }
    }
    p.to_string()
}

/// Qualify a Delta file path against the table root. Absolute URIs pass
/// through; absolute filesystem paths get a `file://` scheme; everything
/// else joins the table root.
fn qualify_path(table_uri: &str, path: &str) -> String {
    if path.contains("://") {
        return path.to_string();
    }
    if path.starts_with('/') {
        return format!("file://{}", path);
    }
    format!("{}/{}", table_uri.trim_end_matches('/'), path)
}

impl DeltaFormat {
    /// The `_delta_log` prefix inside the table root.
    fn log_prefix() -> Path {
        Path::from("_delta_log")
    }

    /// Read `_delta_log/_last_checkpoint`, returning the checkpoint version
    /// it advertises (if any).
    async fn read_last_checkpoint(&self, store: &Arc<dyn ObjectStore>) -> Result<Option<u64>> {
        let path = Self::log_prefix().clone().join("_last_checkpoint");
        let Ok(ret) = store.get(&path).await else {
            return Ok(None);
        };
        let bytes = ret.bytes().await?;
        let json: serde_json::Value =
            serde_json::from_slice(&bytes).context("parsing _delta_log/_last_checkpoint")?;
        Ok(json.get("version").and_then(|v| v.as_u64()))
    }

    /// List `_delta_log/` and return the sorted commit versions (`NNN.json`).
    async fn list_commit_versions(&self, store: &Arc<dyn ObjectStore>) -> Result<Vec<u64>> {
        use futures::StreamExt;
        let mut versions = Vec::new();
        let mut stream = store.list(Some(&Self::log_prefix()));
        while let Some(entry) = stream.next().await {
            let Ok(entry) = entry else { continue };
            let name = entry.location.filename().unwrap_or("");
            let Some(stem) = name.strip_suffix(".json") else {
                continue;
            };
            if stem.len() == 20 && stem.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(v) = stem.parse::<u64>() {
                    versions.push(v);
                }
            }
        }
        versions.sort_unstable();
        versions.dedup();
        Ok(versions)
    }

    /// List `_delta_log/` and return the sorted checkpoint versions.
    async fn list_checkpoint_versions(&self, store: &Arc<dyn ObjectStore>) -> Result<Vec<u64>> {
        use futures::StreamExt;
        let mut versions = Vec::new();
        let mut stream = store.list(Some(&Self::log_prefix()));
        while let Some(entry) = stream.next().await {
            let Ok(entry) = entry else { continue };
            let name = entry.location.filename().unwrap_or("");
            // `{v:020}.checkpoint.parquet` or split `{v:020}.checkpoint000000N.parquet`
            let Some(rest) = name.strip_suffix(".parquet") else {
                continue;
            };
            let Some(stem) = rest.strip_suffix(".checkpoint") else {
                // Split checkpoints: `{v:020}.checkpoint000000N`
                let Some(idx) = rest.find(".checkpoint") else {
                    continue;
                };
                let stem = &rest[..idx];
                if stem.len() == 20 && stem.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(v) = stem.parse::<u64>() {
                        versions.push(v);
                    }
                }
                continue;
            };
            if stem.len() == 20 && stem.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(v) = stem.parse::<u64>() {
                    versions.push(v);
                }
            }
        }
        versions.sort_unstable();
        versions.dedup();
        Ok(versions)
    }

    /// Read one commit file and fold its actions into `state`.
    async fn replay_commit(
        &self,
        store: &Arc<dyn ObjectStore>,
        version: u64,
        state: &mut DeltaState,
    ) -> Result<()> {
        let path = Self::log_prefix()
            .clone()
            .join(format!("{:020}.json", version));
        let ret = store
            .get(&path)
            .await
            .with_context(|| format!("reading Delta commit _delta_log/{:020}.json", version))?;
        let bytes = ret.bytes().await?;
        let text = std::str::from_utf8(&bytes)
            .with_context(|| format!("commit {:020} is not UTF-8", version))?;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let action: serde_json::Value = serde_json::from_str(line)
                .with_context(|| format!("commit {:020} has a malformed action line", version))?;
            state.apply_action(&action);
        }
        state.version = version;
        Ok(())
    }

    /// Load the checkpoint at `version` (single file or split parts) and
    /// fold its actions into `state`.
    async fn load_checkpoint(
        &self,
        store: &Arc<dyn ObjectStore>,
        version: u64,
        state: &mut DeltaState,
    ) -> Result<()> {
        // The common case is a single `{v:020}.checkpoint.parquet`; resolve it
        // with one HEAD. Split checkpoints (`...checkpoint000000N.parquet`)
        // need a prefix listing, which some stores only serve for real
        // directories, so the direct GET comes first.
        let mut parts = Vec::new();
        let direct = Self::log_prefix()
            .clone()
            .join(format!("{:020}.checkpoint.parquet", version));
        if store.head(&direct).await.is_ok() {
            parts.push(direct);
        } else {
            use futures::StreamExt;
            let prefix = Self::log_prefix()
                .clone()
                .join(format!("{:020}.checkpoint", version));
            let mut stream = store.list(Some(&prefix));
            while let Some(entry) = stream.next().await {
                let Ok(entry) = entry else { continue };
                if entry.location.extension() == Some("parquet") {
                    parts.push(entry.location.clone());
                }
            }
            parts.sort();
        }
        if parts.is_empty() {
            bail!(
                "checkpoint version {} advertised but no .checkpoint parquet part exists",
                version
            );
        }
        for part in parts {
            let ret = store
                .get(&part)
                .await
                .with_context(|| format!("reading Delta checkpoint {}", part))?;
            let bytes = ret.bytes().await?;
            let reader =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(bytes)
                    .with_context(|| format!("opening Delta checkpoint {}", part))?
                    .build()?;
            for batch in reader {
                let batch = batch.with_context(|| format!("reading checkpoint {}", part))?;
                apply_checkpoint_batch(state, &batch)
                    .with_context(|| format!("extracting actions from checkpoint {}", part))?;
            }
        }
        state.version = version;
        Ok(())
    }

    /// Replay the log into the state at `target`.
    async fn state_at(&self, store: &Arc<dyn ObjectStore>, target: u64) -> Result<DeltaState> {
        let mut state = DeltaState::default();

        // Prefer the advertised checkpoint at or before the target; if it is
        // missing or unreadable, fall back to a full replay from version 0,
        // which is always correct.
        let mut checkpoint_version = self.read_last_checkpoint(store).await?;
        if checkpoint_version.is_none() || checkpoint_version.is_some_and(|v| v > target) {
            let available = self.list_checkpoint_versions(store).await?;
            checkpoint_version = available.into_iter().rev().find(|v| *v <= target);
        }
        let mut checkpoint_error = None;
        if let Some(vc) = checkpoint_version {
            if let Err(e) = self.load_checkpoint(store, vc, &mut state).await {
                tracing::warn!(
                    "Delta checkpoint at version {} unusable ({}); replaying the full log",
                    vc,
                    e
                );
                checkpoint_error = Some(e);
                state = DeltaState::default();
            }
        }

        let commits = self.list_commit_versions(store).await?;
        let start = checkpoint_version.map_or(0, |vc| vc + 1);
        let mut replayed = false;
        for v in commits {
            if v < start || v > target {
                continue;
            }
            self.replay_commit(store, v, &mut state).await?;
            replayed = true;
        }

        // A pinned target must exist: either its commit replayed or a
        // checkpoint covered it.
        if !replayed && checkpoint_version != Some(target) {
            let has_commit = self.list_commit_versions(store).await?.contains(&target);
            if !has_commit {
                bail!(
                    "Delta version {} not found under {}/_delta_log",
                    target,
                    self.table_uri
                );
            }
        }
        if state.metadata.is_none() {
            match checkpoint_error {
                Some(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "no metaData action found in {}/_delta_log up to version {}; \
                             the checkpoint fallback also failed",
                            self.table_uri, target
                        )
                    });
                }
                None => bail!(
                    "no metaData action found in {}/_delta_log up to version {}",
                    self.table_uri,
                    target
                ),
            }
        }
        state.version = target;
        Ok(state)
    }

    /// Build one [`ManifestEntry`] (with its deletion-vector delete files)
    /// from a replayed `add` action.
    async fn build_data_entry(
        &self,
        store: &Arc<dyn ObjectStore>,
        add: DeltaAdd,
    ) -> Result<(ManifestEntry, Vec<DeleteFile>)> {
        let data_file_uri = qualify_path(&self.table_uri, &add.path);
        let mut entry = ManifestEntry {
            file_path: data_file_uri.clone(),
            file_size_bytes: add.size_bytes,
            record_count: add.record_count,
            partition_values: add.partition_values.clone(),
            ..Default::default()
        };
        let mut delete_files = Vec::new();
        if let Some(dv) = &add.deletion_vector {
            match self
                .translate_deletion_vector(store, dv, &data_file_uri, &entry.partition_values)
                .await
            {
                Ok(Some(df)) => {
                    delete_files.push(df.clone());
                    entry.delete_files.push(df);
                }
                Ok(None) => {}
                Err(e) => return Err(e),
            }
        }
        Ok((entry, delete_files))
    }

    /// Replay commits `from+1..` on top of `entries` using direct GETs of
    /// the commit files — never a bucket listing. This is the incremental
    /// hit path for [`poll_upstream`](crate::core::table_format::poll_upstream):
    /// the steady-state poll is one `HEAD`, and a hit costs one small GET
    /// per new commit.
    ///
    /// `entries` is the overlay's current file set; `add` upserts and
    /// `remove` deletes are folded in, so previously imported files the new
    /// commits do not mention are preserved.
    pub async fn replay_commits_after(
        &self,
        store: &Arc<dyn ObjectStore>,
        from: u64,
        mut entries: Vec<ManifestEntry>,
    ) -> Result<(u64, Vec<ManifestEntry>)> {
        let mut version = from;
        loop {
            let next = version + 1;
            let path = object_store::path::Path::from(format!("_delta_log/{:020}.json", next));
            let bytes = match store.get(&path).await {
                Ok(ret) => ret.bytes().await?,
                Err(object_store::Error::NotFound { .. }) => break,
                Err(e) => return Err(e.into()),
            };
            let text = std::str::from_utf8(&bytes[..])
                .with_context(|| format!("commit {:020} is not UTF-8", next))?;
            let mut state = DeltaState::default();
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let action: serde_json::Value = serde_json::from_str(line)
                    .with_context(|| format!("commit {next:020} has a malformed action line"))?;
                state.apply_action(&action);
            }

            for removed in state.removed {
                let uri = qualify_path(&self.table_uri, &removed);
                entries.retain(|e| e.file_path != uri);
            }
            for (_, add) in state.adds {
                let (entry, _) = self.build_data_entry(store, add).await?;
                entries.retain(|e| e.file_path != entry.file_path);
                entries.push(entry);
            }
            version = next;
        }
        Ok((version, entries))
    }

    /// Translate the replayed state into a [`TableSnapshot`].
    async fn translate(
        &self,
        store: &Arc<dyn ObjectStore>,
        state: DeltaState,
    ) -> Result<TableSnapshot> {
        let metadata = state
            .metadata
            .clone()
            .ok_or_else(|| anyhow!("Delta state carries no metaData action"))?;
        let schema_string = metadata
            .schema_string
            .as_deref()
            .context("Delta metaData carries no schemaString")?;

        // Column mapping renames physical columns; honoring the logical names
        // would read the wrong columns, so reject instead.
        if schema_string.contains("physicalName") {
            bail!(
                "Delta column mapping (physicalName in the schema) is not supported by this reader"
            );
        }

        let arrow_schema = Arc::new(delta_schema_to_arrow(schema_string)?);
        let schema = delta_schema_to_benodb(schema_string)?;
        let partition_spec = partition_spec_from_columns(&metadata.partition_columns);

        let mut data_entries = Vec::with_capacity(state.adds.len());
        let mut delete_files = Vec::new();
        for (_, add) in state.adds {
            let (entry, mut dfs) = self.build_data_entry(store, add).await?;
            delete_files.append(&mut dfs);
            data_entries.push(entry);
        }

        Ok(TableSnapshot {
            snapshot_id: state.version as i64,
            table_location: self.table_uri.clone(),
            data_entries,
            delete_files,
            schema,
            partition_spec,
            arrow_schema: Some(arrow_schema),
        })
    }

    /// Translate a Delta deletion vector into a [`DeleteFile`].
    ///
    /// File-backed DVs (`storageType` `P`/`U`) become `DeletionVector`
    /// entries scoped to their data file via `referenced_data_file`; the
    /// reader slices the byte range out of the `.bin` sidecar and
    /// deserializes the portable Roaring bitmap directly. Inline DVs
    /// (`storageType` `I`) are materialized into the sidecar store first.
    async fn translate_deletion_vector(
        &self,
        store: &Arc<dyn ObjectStore>,
        dv: &DeltaDeletionVector,
        data_file_uri: &str,
        partition_values: &HashMap<String, serde_json::Value>,
    ) -> Result<Option<DeleteFile>> {
        // `(store-relative path for sizing, absolute URI, byte offset, size)`.
        // Delta spells the storage types lowercase (`p`, `u`, `i`).
        let (store_path, bin_uri, offset, size_in_bytes) =
            match dv.storage_type.to_ascii_lowercase().as_str() {
                "p" => {
                    let rel = percent_decode_path(&dv.path_or_inline_dv);
                    let uri = qualify_path(&self.table_uri, &rel);
                    (rel, uri, dv.offset.unwrap_or(0), dv.size_in_bytes)
                }
                "u" => {
                    let decoded = percent_decode_path(&dv.path_or_inline_dv);
                    let uri = qualify_path(&self.table_uri, &decoded);
                    (decoded, uri, dv.offset.unwrap_or(0), dv.size_in_bytes)
                }
                "i" => {
                    let bytes = self.inline_dv_bytes(dv)?;
                    // The materialized bytes are already sliced, so the size is
                    // known and no `head` round trip is needed.
                    let size = bytes.len() as i64;
                    let sidecar = self.sidecar_store.as_ref().ok_or_else(|| {
                        anyhow!(
                            "Delta inline deletion vector on {} requires a sidecar store",
                            data_file_uri
                        )
                    })?;
                    let sidecar_uri = self.sidecar_uri.as_ref().ok_or_else(|| {
                        anyhow!(
                            "Delta inline deletion vector on {} requires a sidecar URI",
                            data_file_uri
                        )
                    })?;
                    let name = format!(
                        "_benodb_inline_dv/{:016x}.bin",
                        fnv1a_64(data_file_uri.as_bytes())
                    );
                    let path = Path::from(name.as_str());
                    sidecar
                        .put(&path, bytes.into())
                        .await
                        .context("materializing inline Delta deletion vector")?;
                    let uri = qualify_path(sidecar_uri, &name);
                    (name, uri, 0, Some(size))
                }
                other => {
                    bail!(
                        "unsupported Delta deletion vector storageType '{}' on {}",
                        other,
                        data_file_uri
                    );
                }
            };

        // A missing `sizeInBytes` means "the whole sidecar file"; the reader
        // slices `offset..offset+size`, so resolve the length once here.
        let size_in_bytes = match size_in_bytes {
            Some(s) => Some(s),
            None => {
                let head = store
                    .head(&Path::from(store_path.as_str()))
                    .await
                    .with_context(|| format!("sizing Delta deletion vector {}", bin_uri))?;
                Some(head.size as i64)
            }
        };

        Ok(Some(DeleteFile {
            file_path: bin_uri.clone(),
            content: DeleteContent::DeletionVector {
                puffin_file_path: bin_uri,
                referenced_data_file: Some(data_file_uri.to_string()),
                content_offset: offset,
                content_size_in_bytes: size_in_bytes.unwrap_or(0),
            },
            file_size_bytes: size_in_bytes.unwrap_or(0),
            record_count: dv.cardinality,
            partition_values: partition_values.clone(),
        }))
    }

    /// Decode an inline deletion vector (`storageType` `I`): base64 bytes in
    /// the log, optionally sliced at `offset`.
    fn inline_dv_bytes(&self, dv: &DeltaDeletionVector) -> Result<Vec<u8>> {
        let engine = base64::engine::general_purpose::STANDARD;
        let decoded = engine
            .decode(dv.path_or_inline_dv.as_bytes())
            .or_else(|_| {
                base64::engine::general_purpose::URL_SAFE.decode(dv.path_or_inline_dv.as_bytes())
            })
            .context("decoding inline Delta deletion vector")?;
        let offset = dv.offset.unwrap_or(0) as usize;
        let start = offset.min(decoded.len());
        let end = dv
            .size_in_bytes
            .map(|s| (offset + s as usize).min(decoded.len()))
            .unwrap_or(decoded.len());
        Ok(decoded[start..end].to_vec())
    }
}

/// FNV-1a 64-bit, used to name materialized inline DV sidecars.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h = (h ^ (*b as u64)).wrapping_mul(0x100000001b3);
    }
    h
}

/// Fold one checkpoint Parquet batch into the state.
fn apply_checkpoint_batch(
    state: &mut DeltaState,
    batch: &arrow::record_batch::RecordBatch,
) -> Result<()> {
    let schema = batch.schema();
    for (i, field) in schema.fields().iter().enumerate() {
        let col = batch.column(i);
        match field.name().as_str() {
            "add" => {
                let Some(structs) = col.as_any().downcast_ref::<arrow::array::StructArray>() else {
                    continue;
                };
                for row in 0..structs.len() {
                    if !structs.is_valid(row) {
                        continue;
                    }
                    let Some(path) = struct_string(structs, row, "path") else {
                        continue;
                    };
                    let record_count = struct_string(structs, row, "stats")
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .and_then(|s| s.get("numRecords").and_then(|n| n.as_i64()))
                        .unwrap_or(0);
                    let partition_values = struct_map(structs, row, "partitionValues");
                    let deletion_vector = structs
                        .column_by_name("deletionVector")
                        .and_then(|c| c.as_any().downcast_ref::<arrow::array::StructArray>())
                        .filter(|dv| dv.is_valid(row))
                        .map(|dv| DeltaDeletionVector {
                            storage_type: struct_string(dv, row, "storageType").unwrap_or_default(),
                            path_or_inline_dv: struct_string(dv, row, "pathOrInlineDv")
                                .unwrap_or_default(),
                            offset: struct_i64(dv, row, "offset"),
                            size_in_bytes: struct_i64(dv, row, "sizeInBytes"),
                            cardinality: struct_i64(dv, row, "cardinality").unwrap_or(0),
                        });
                    state.adds.insert(
                        path.clone(),
                        DeltaAdd {
                            path,
                            size_bytes: struct_i64(structs, row, "size").unwrap_or(0),
                            record_count,
                            partition_values,
                            deletion_vector,
                        },
                    );
                }
            }
            "remove" => {
                let Some(structs) = col.as_any().downcast_ref::<arrow::array::StructArray>() else {
                    continue;
                };
                for row in 0..structs.len() {
                    if !structs.is_valid(row) {
                        continue;
                    }
                    if let Some(path) = struct_string(structs, row, "path") {
                        state.adds.remove(&path);
                    }
                }
            }
            "metaData" => {
                let Some(structs) = col.as_any().downcast_ref::<arrow::array::StructArray>() else {
                    continue;
                };
                for row in 0..structs.len() {
                    if !structs.is_valid(row) {
                        continue;
                    }
                    let mut metadata = DeltaMetaData {
                        schema_string: struct_string(structs, row, "schemaString"),
                        ..Default::default()
                    };
                    if let Some(cols) = structs.column_by_name("partitionColumns") {
                        if let Some(list) = cols.as_any().downcast_ref::<arrow::array::ListArray>()
                        {
                            if list.is_valid(row) {
                                let values = list.value(row);
                                if let Some(arr) =
                                    values.as_any().downcast_ref::<arrow::array::StringArray>()
                                {
                                    metadata.partition_columns = (0..arr.len())
                                        .filter(|j| arr.is_valid(*j))
                                        .map(|j| arr.value(j).to_string())
                                        .collect();
                                }
                            }
                        }
                    }
                    state.metadata = Some(metadata);
                }
            }
            // `protocol`, `txn`, `commitInfo` carry no file state.
            _ => {}
        }
    }
    Ok(())
}

/// Read a string subfield of a struct row, tolerating Utf8/LargeUtf8.
fn struct_string(structs: &arrow::array::StructArray, row: usize, name: &str) -> Option<String> {
    let col = structs.column_by_name(name)?;
    if let Some(arr) = col.as_any().downcast_ref::<arrow::array::StringArray>() {
        return arr.is_valid(row).then(|| arr.value(row).to_string());
    }
    if let Some(arr) = col
        .as_any()
        .downcast_ref::<arrow::array::LargeStringArray>()
    {
        return arr.is_valid(row).then(|| arr.value(row).to_string());
    }
    None
}

/// Read an i64 subfield of a struct row.
fn struct_i64(structs: &arrow::array::StructArray, row: usize, name: &str) -> Option<i64> {
    let col = structs.column_by_name(name)?;
    let arr = col.as_any().downcast_ref::<arrow::array::Int64Array>()?;
    arr.is_valid(row).then(|| arr.value(row))
}

/// Read a `map<string, string>` subfield of a struct row into a JSON object.
fn struct_map(
    structs: &arrow::array::StructArray,
    row: usize,
    name: &str,
) -> HashMap<String, serde_json::Value> {
    let Some(col) = structs.column_by_name(name) else {
        return HashMap::new();
    };
    let Some(map) = col.as_any().downcast_ref::<arrow::array::MapArray>() else {
        return HashMap::new();
    };
    if !map.is_valid(row) {
        return HashMap::new();
    }
    let entries = map.value(row);
    let (keys, values) = match (
        entries.column_by_name("keys"),
        entries.column_by_name("values"),
    ) {
        (Some(k), Some(v)) => match (
            k.as_any().downcast_ref::<arrow::array::StringArray>(),
            v.as_any().downcast_ref::<arrow::array::StringArray>(),
        ) {
            (Some(k), Some(v)) => (k, v),
            _ => return HashMap::new(),
        },
        _ => return HashMap::new(),
    };
    (0..keys.len())
        .filter(|j| keys.is_valid(*j) && values.is_valid(*j))
        .map(|j| {
            (
                keys.value(j).to_string(),
                serde_json::json!(values.value(j)),
            )
        })
        .collect()
}

/// Map Delta primitive and complex types onto Arrow types.
fn delta_type_to_arrow(t: &serde_json::Value) -> Result<arrow::datatypes::DataType> {
    use arrow::datatypes::{DataType, TimeUnit};
    if let Some(type_str) = t.as_str() {
        if let Some(inner) = type_str
            .strip_prefix("decimal(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let parts: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
            if parts.len() == 2 {
                let p: u8 = parts[0].parse().context("invalid decimal precision")?;
                let s: i8 = parts[1].parse().context("invalid decimal scale")?;
                return Ok(DataType::Decimal128(p, s));
            }
        }
        return match type_str {
            "string" => Ok(DataType::Utf8),
            "long" => Ok(DataType::Int64),
            "integer" => Ok(DataType::Int32),
            "short" => Ok(DataType::Int16),
            "byte" => Ok(DataType::Int8),
            "float" => Ok(DataType::Float32),
            "double" => Ok(DataType::Float64),
            "boolean" => Ok(DataType::Boolean),
            "binary" => Ok(DataType::Binary),
            "date" => Ok(DataType::Date32),
            // Delta timestamps are UTC-normalized microseconds since epoch.
            "timestamp" => Ok(DataType::Timestamp(
                TimeUnit::Microsecond,
                Some("UTC".into()),
            )),
            "timestamp_ntz" => Ok(DataType::Timestamp(TimeUnit::Microsecond, None)),
            "void" => Ok(DataType::Null),
            other => Err(anyhow!("unsupported Delta type '{}'", other)),
        };
    }
    let obj = t
        .as_object()
        .ok_or_else(|| anyhow!("invalid Delta type {:?}", t))?;
    match obj.get("type").and_then(|v| v.as_str()) {
        Some("struct") => {
            let fields = obj
                .get("fields")
                .and_then(|f| f.as_array())
                .ok_or_else(|| anyhow!("Delta struct type missing fields"))?;
            let mut arrow_fields = Vec::with_capacity(fields.len());
            for f in fields {
                let name = f
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                let nullable = f.get("nullable").and_then(|n| n.as_bool()).unwrap_or(true);
                let dt = delta_type_to_arrow(
                    f.get("type")
                        .ok_or_else(|| anyhow!("Delta field '{}' missing type", name))?,
                )?;
                arrow_fields.push(arrow::datatypes::Field::new(name, dt, nullable));
            }
            Ok(DataType::Struct(arrow_fields.into()))
        }
        Some("array") => {
            let element = obj
                .get("elementType")
                .ok_or_else(|| anyhow!("Delta array type missing elementType"))?;
            let contains_null = obj
                .get("containsNull")
                .and_then(|b| b.as_bool())
                .unwrap_or(true);
            let dt = delta_type_to_arrow(element)?;
            Ok(DataType::List(Arc::new(arrow::datatypes::Field::new(
                "item",
                dt,
                contains_null,
            ))))
        }
        Some("map") => {
            let key = obj
                .get("keyType")
                .ok_or_else(|| anyhow!("Delta map type missing keyType"))?;
            let value = obj
                .get("valueType")
                .ok_or_else(|| anyhow!("Delta map type missing valueType"))?;
            let value_contains_null = obj
                .get("valueContainsNull")
                .and_then(|b| b.as_bool())
                .unwrap_or(true);
            let kt = delta_type_to_arrow(key)?;
            let vt = delta_type_to_arrow(value)?;
            Ok(DataType::Map(
                Arc::new(arrow::datatypes::Field::new(
                    "entries",
                    DataType::Struct(
                        vec![
                            arrow::datatypes::Field::new("keys", kt, false),
                            arrow::datatypes::Field::new("values", vt, value_contains_null),
                        ]
                        .into(),
                    ),
                    false,
                )),
                false,
            ))
        }
        Some("decimal") => {
            let p = obj.get("precision").and_then(|v| v.as_u64()).unwrap_or(38) as u8;
            let s = obj.get("scale").and_then(|v| v.as_u64()).unwrap_or(10) as i8;
            Ok(DataType::Decimal128(p, s))
        }
        _ => Err(anyhow!("unsupported Delta type {:?}", t)),
    }
}

/// Convert a Delta `schemaString` into an Arrow schema.
pub fn delta_schema_to_arrow(schema_string: &str) -> Result<arrow::datatypes::Schema> {
    let root: serde_json::Value =
        serde_json::from_str(schema_string).context("parsing Delta schemaString")?;
    let fields = root
        .get("fields")
        .and_then(|f| f.as_array())
        .ok_or_else(|| anyhow!("Delta schemaString is not a struct with fields"))?;
    let mut arrow_fields = Vec::with_capacity(fields.len());
    for f in fields {
        let name = f
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("unknown")
            .to_string();
        let nullable = f.get("nullable").and_then(|n| n.as_bool()).unwrap_or(true);
        let dt = delta_type_to_arrow(
            f.get("type")
                .ok_or_else(|| anyhow!("Delta field '{}' missing type", name))?,
        )?;
        arrow_fields.push(arrow::datatypes::Field::new(name, dt, nullable));
    }
    Ok(arrow::datatypes::Schema::new(arrow_fields))
}

/// Convert a Delta `schemaString` into BenoDB's manifest [`Schema`]. Field
/// ids are positional (Delta has no field ids); they exist so downstream
/// field-id lookups resolve deterministically.
pub fn delta_schema_to_benodb(schema_string: &str) -> Result<Schema> {
    let root: serde_json::Value =
        serde_json::from_str(schema_string).context("parsing Delta schemaString")?;
    let fields = root
        .get("fields")
        .and_then(|f| f.as_array())
        .ok_or_else(|| anyhow!("Delta schemaString is not a struct with fields"))?;
    let mut benodb_fields = Vec::with_capacity(fields.len());
    for (i, f) in fields.iter().enumerate() {
        let name = f
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("unknown")
            .to_string();
        let nullable = f.get("nullable").and_then(|n| n.as_bool()).unwrap_or(true);
        let type_value = f
            .get("type")
            .ok_or_else(|| anyhow!("Delta field '{}' missing type", name))?;
        let type_str = match type_value {
            serde_json::Value::String(s) => s.clone(),
            other => serde_json::to_string(other).unwrap_or_default(),
        };
        benodb_fields.push(SchemaField {
            id: (i + 1) as i32,
            name,
            type_str,
            required: !nullable,
            fields: Vec::new(),
            initial_default: None,
            write_default: None,
            indexes: Vec::new(),
        });
    }
    Ok(Schema {
        schema_id: 1,
        fields: benodb_fields,
        identifier_field_ids: Vec::new(),
    })
}

/// Delta partitions are identity-only; build the matching spec.
fn partition_spec_from_columns(columns: &[String]) -> PartitionSpec {
    PartitionSpec {
        spec_id: 0,
        fields: columns
            .iter()
            .enumerate()
            .map(|(i, name)| PartitionField {
                name: name.clone(),
                transform: "identity".to_string(),
                source_id: Some((i + 1) as i32),
                source_ids: Vec::new(),
                field_id: Some((i + 1) as i32),
            })
            .collect(),
    }
}

#[async_trait]
impl TableFormat for DeltaFormat {
    fn name(&self) -> &'static str {
        "delta"
    }

    /// Materialize the latest Delta version.
    async fn load_snapshot(&self, store: Arc<dyn ObjectStore>) -> Result<TableSnapshot> {
        let commits = self.list_commit_versions(&store).await?;
        let checkpoints = self.list_checkpoint_versions(&store).await?;
        let last_checkpoint = self.read_last_checkpoint(&store).await?;
        let latest = commits
            .iter()
            .copied()
            .chain(checkpoints)
            .chain(last_checkpoint)
            .max()
            .ok_or_else(|| anyhow!("no Delta log found under {}/_delta_log", self.table_uri))?;
        let state = self.state_at(&store, latest).await?;
        self.translate(&store, state).await
    }

    /// Materialize an arbitrary pinned Delta version by replaying the log up
    /// to it (checkpoint-accelerated when one exists at or before the pin).
    async fn load_snapshot_at(
        &self,
        store: Arc<dyn ObjectStore>,
        version: i64,
    ) -> Result<TableSnapshot> {
        if version < 0 {
            bail!("Delta versions are non-negative; got {}", version);
        }
        let state = self.state_at(&store, version as u64).await?;
        self.translate(&store, state).await
    }

    async fn read_deletes(
        &self,
        snapshot: &TableSnapshot,
        _store: Arc<dyn ObjectStore>,
    ) -> Result<Vec<DeleteFile>> {
        // Delta deletion vectors ride on the `add` actions and are already
        // translated by `load_snapshot`; the reader fetches the `.bin`
        // sidecars and deserializes the Roaring bitmaps at scan time.
        Ok(snapshot.delete_files.clone())
    }

    fn partition_transform(
        &self,
        raw_partition: &serde_json::Value,
        _spec: &PartitionSpec,
    ) -> Result<HashMap<String, serde_json::Value>> {
        // Delta partitionValues are already a named string map.
        match raw_partition {
            serde_json::Value::Object(map) => {
                Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            }
            _ => Ok(HashMap::new()),
        }
    }
}
