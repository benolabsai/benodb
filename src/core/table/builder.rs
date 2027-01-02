// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use crate::core::catalog::Catalog;
use crate::core::index::memory::InMemoryVectorIndex;
use crate::core::manifest::ManifestManager;
use crate::core::query::QueryConfig;
use crate::core::storage::create_object_store;
use crate::core::wal::WriteAheadLog;
use anyhow::Result;
use arrow::array::{Array, ArrayRef};
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use object_store::ObjectStore;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::runtime::Runtime;
use tokio::sync::Mutex;
use tracing;

use super::Table;

/// Remove internal WAL tracking metadata from schema
fn clean_wal_metadata(schema: &Schema) -> Schema {
    let mut meta = schema.metadata().clone();
    meta.remove("benodb:tx_id");
    meta.remove("benodb:seq");
    schema.clone().with_metadata(meta)
}

/// Merge two Arrow `DataType`s, preserving `base`'s nested child field names
/// and metadata (such as `iceberg.id`) while relaxing nullability and accepting
/// newly evolved `Struct` fields from `incoming`.
fn merge_data_types(base: &DataType, incoming: &DataType) -> DataType {
    if base == incoming {
        return base.clone();
    }
    match (base, incoming) {
        (DataType::List(a), DataType::List(b)) => DataType::List(Arc::new(merge_field(a, b))),
        (DataType::LargeList(a), DataType::LargeList(b)) => {
            DataType::LargeList(Arc::new(merge_field(a, b)))
        }
        (DataType::FixedSizeList(a, len_a), DataType::FixedSizeList(b, len_b))
            if len_a == len_b =>
        {
            DataType::FixedSizeList(Arc::new(merge_field(a, b)), *len_a)
        }
        (DataType::Struct(a_fields), DataType::Struct(b_fields)) => {
            let mut merged: Vec<arrow::datatypes::Field> =
                a_fields.iter().map(|f| (**f).clone()).collect();
            for b_field in b_fields {
                if let Some(idx) = merged.iter().position(|f| f.name() == b_field.name()) {
                    merged[idx] = merge_field(&merged[idx], b_field);
                } else {
                    merged.push((**b_field).clone());
                }
            }
            DataType::Struct(arrow::datatypes::Fields::from(merged))
        }
        (DataType::Map(a_entries, a_sorted), DataType::Map(b_entries, b_sorted))
            if a_sorted == b_sorted =>
        {
            DataType::Map(Arc::new(merge_field(a_entries, b_entries)), *a_sorted)
        }
        _ => {
            let tmp_a = Schema::new(vec![arrow::datatypes::Field::new("c", base.clone(), true)]);
            let tmp_b = Schema::new(vec![arrow::datatypes::Field::new(
                "c",
                incoming.clone(),
                true,
            )]);
            Schema::try_merge(vec![tmp_a, tmp_b])
                .ok()
                .and_then(|s| s.fields().first().map(|f| f.data_type().clone()))
                .unwrap_or_else(|| incoming.clone())
        }
    }
}

/// Merge two Arrow `Field`s, keeping `base`'s name and metadata (e.g.
/// `iceberg.id`) while pulling in any new metadata keys from `incoming` and
/// relaxing nullability.
fn merge_field(
    base: &arrow::datatypes::Field,
    incoming: &arrow::datatypes::Field,
) -> arrow::datatypes::Field {
    let mut meta = base.metadata().clone();
    for (k, v) in incoming.metadata() {
        meta.entry(k.clone()).or_insert_with(|| v.clone());
    }
    arrow::datatypes::Field::new(
        base.name(),
        merge_data_types(base.data_type(), incoming.data_type()),
        base.is_nullable() || incoming.is_nullable(),
    )
    .with_metadata(meta)
}

/// Robust schema merge that handles column additions, nullability relaxation,
/// and metadata reconciliation without failing on transaction tags or losing
/// nested `iceberg.id` metadata from the authoritative table schema.
fn merge_arrow_schemas(base: &Schema, incoming: &Schema) -> Schema {
    let base_clean = clean_wal_metadata(base);
    let incoming_clean = clean_wal_metadata(incoming);

    let mut fields: Vec<arrow::datatypes::Field> =
        base_clean.fields().iter().map(|f| (**f).clone()).collect();
    for field in incoming_clean.fields() {
        if let Some(idx) = fields.iter().position(|f| f.name() == field.name()) {
            fields[idx] = merge_field(&fields[idx], field);
        } else {
            fields.push((**field).clone());
        }
    }

    let mut merged_meta = base_clean.metadata().clone();
    for (k, v) in incoming_clean.metadata() {
        merged_meta.entry(k.clone()).or_insert_with(|| v.clone());
    }

    Schema::new_with_metadata(fields, merged_meta)
}

/// Recursively conform `array` to `target_dt`, relabeling nested `List`,
/// `LargeList`, `FixedSizeList`, `Struct`, and `Map` child fields (e.g.
/// `iceberg.id` metadata or `element` vs `item` names lost across Arrow IPC
/// WAL replay) without copying buffers when element representations match.
fn conform_array_to_type(array: &ArrayRef, target_dt: &DataType) -> Result<ArrayRef> {
    if array.data_type() == target_dt {
        return Ok(array.clone());
    }
    match (array.data_type(), target_dt) {
        (DataType::List(_), DataType::List(dst_field))
        | (DataType::LargeList(_), DataType::LargeList(dst_field)) => {
            let data = array.to_data();
            let Some(child) = data.child_data().first() else {
                return Ok(arrow::compute::cast(array.as_ref(), target_dt)?);
            };
            let child_arr = arrow::array::make_array(child.clone());
            let conformed_child = conform_array_to_type(&child_arr, dst_field.data_type())?;
            let rebuilt = data
                .into_builder()
                .data_type(target_dt.clone())
                .child_data(vec![conformed_child.into_data()])
                .build()?;
            Ok(arrow::array::make_array(rebuilt))
        }
        (DataType::FixedSizeList(_, src_len), DataType::FixedSizeList(dst_field, dst_len))
            if src_len == dst_len =>
        {
            let data = array.to_data();
            let Some(child) = data.child_data().first() else {
                return Ok(arrow::compute::cast(array.as_ref(), target_dt)?);
            };
            let child_arr = arrow::array::make_array(child.clone());
            let conformed_child = conform_array_to_type(&child_arr, dst_field.data_type())?;
            let rebuilt = data
                .into_builder()
                .data_type(target_dt.clone())
                .child_data(vec![conformed_child.into_data()])
                .build()?;
            Ok(arrow::array::make_array(rebuilt))
        }
        (DataType::Struct(_), DataType::Struct(dst_fields)) => {
            let Some(struct_arr) = array.as_any().downcast_ref::<arrow::array::StructArray>()
            else {
                return Ok(arrow::compute::cast(array.as_ref(), target_dt)?);
            };
            let mut cols = Vec::with_capacity(dst_fields.len());
            for dst_field in dst_fields {
                let col = match struct_arr.column_by_name(dst_field.name()) {
                    Some(c) => conform_array_to_type(c, dst_field.data_type())?,
                    None => arrow::array::new_null_array(dst_field.data_type(), struct_arr.len()),
                };
                cols.push(col);
            }
            let rebuilt = arrow::array::StructArray::try_new(
                dst_fields.clone(),
                cols,
                struct_arr.nulls().cloned(),
            )?;
            Ok(Arc::new(rebuilt))
        }
        (DataType::Map(_, src_sorted), DataType::Map(dst_entries, dst_sorted))
            if src_sorted == dst_sorted =>
        {
            let data = array.to_data();
            let Some(child) = data.child_data().first() else {
                return Ok(arrow::compute::cast(array.as_ref(), target_dt)?);
            };
            let child_arr = arrow::array::make_array(child.clone());
            let conformed_child = conform_array_to_type(&child_arr, dst_entries.data_type())?;
            let rebuilt = data
                .into_builder()
                .data_type(target_dt.clone())
                .child_data(vec![conformed_child.into_data()])
                .build()?;
            Ok(arrow::array::make_array(rebuilt))
        }
        _ => Ok(arrow::compute::cast(array.as_ref(), target_dt)?),
    }
}

/// Shared WAL recovery logic used by both sync and async Table constructors.
/// Promotes schema to the widest version, aligns all recovered batches, and
/// rebuilds the in-memory vector index from recovered data.
/// Returns (aligned_buffer, optional_memory_index, promoted_schema).
pub(crate) fn recover_wal_state(
    recovered_stream: Box<dyn Iterator<Item = Result<RecordBatch>>>,
    schema_val: SchemaRef,
) -> (Vec<RecordBatch>, Option<InMemoryVectorIndex>, SchemaRef) {
    let mut aligned_buffer = Vec::new();
    let mut total_rows = 0;

    // 1. Collect batches from stream
    let mut batches = Vec::new();
    for batch_res in recovered_stream {
        match batch_res {
            Ok(batch) => batches.push(batch),
            Err(e) => tracing::error!("WAL Replay Error: {}", e),
        }
    }

    if batches.is_empty() {
        return (Vec::new(), None, schema_val);
    }

    tracing::info!("Recovering {} batches from WAL...", batches.len());

    // 2. Compute widest merged schema across all recovered batches
    let mut merged = clean_wal_metadata(&schema_val);
    if merged.fields().is_empty()
        && let Some(first) = batches.first()
    {
        merged = clean_wal_metadata(first.schema().as_ref());
    }

    for batch in &batches {
        merged = merge_arrow_schemas(&merged, batch.schema().as_ref());
    }
    let schema_val = std::sync::Arc::new(merged);

    // 3. Align all recovered batches to the widest schema
    for b in batches {
        let aligned = if b.schema().fields() != schema_val.fields() {
            let mut cols = Vec::with_capacity(schema_val.fields().len());
            for field in schema_val.fields() {
                let col = if let Some(c) = b.column_by_name(field.name()) {
                    match conform_array_to_type(c, field.data_type()) {
                        Ok(conformed) => conformed,
                        Err(e) => {
                            tracing::warn!(
                                "WAL recovery: failed to conform column '{}' from {} to {}: {}",
                                field.name(),
                                c.data_type(),
                                field.data_type(),
                                e
                            );
                            c.clone()
                        }
                    }
                } else {
                    arrow::array::new_null_array(field.data_type(), b.num_rows())
                };
                cols.push(col);
            }
            match RecordBatch::try_new(schema_val.clone(), cols) {
                Ok(rb) => rb,
                Err(e) => {
                    tracing::error!(
                        "WAL recovery: failed to align recovered batch to table schema: {}",
                        e
                    );
                    b
                }
            }
        } else if b.schema().as_ref() != schema_val.as_ref() {
            match RecordBatch::try_new(schema_val.clone(), b.columns().to_vec()) {
                Ok(rb) => rb,
                Err(e) => {
                    tracing::error!(
                        "WAL recovery: failed to relabel recovered batch schema metadata: {}",
                        e
                    );
                    b
                }
            }
        } else {
            b
        };
        aligned_buffer.push(aligned);
    }

    // Rebuild in-memory vector index from recovered data.
    // Look for an "embedding" column (the most common convention), supporting
    // both FixedSizeList and variable-length List arrays.
    let col_name = aligned_buffer.first().and_then(|b| {
        b.schema()
            .fields()
            .iter()
            .find(|f| f.name() == "embedding")
            .map(|f| f.name().clone())
    });

    let mut mem_index = None;
    if let Some(ref col_name) = col_name
        && let Some(first) = aligned_buffer.first()
        && let Some(col) = first.column_by_name(col_name)
    {
        let dim = if let Some(fsl) = col
            .as_any()
            .downcast_ref::<arrow::array::FixedSizeListArray>()
        {
            Some(fsl.value_length() as usize)
        } else if let Some(list) = col.as_any().downcast_ref::<arrow::array::ListArray>() {
            (0..list.len()).find_map(|i| {
                if list.is_null(i) {
                    None
                } else {
                    list.value(i)
                        .as_any()
                        .downcast_ref::<arrow::array::Float32Array>()
                        .map(|v| v.len())
                }
            })
        } else {
            None
        };

        if let Some(d) = dim {
            let mut idx = InMemoryVectorIndex::new(d);
            for batch in &aligned_buffer {
                let _ = idx.insert_batch(batch, col_name, total_rows);
                total_rows += batch.num_rows();
            }
            mem_index = Some(idx);
        }
    }

    (aligned_buffer, mem_index, schema_val)
}

// ============================================================================
// Table Builder
// ============================================================================

pub struct TableBuilder {
    uri: String,
    catalog: Option<Arc<dyn Catalog>>,
    catalog_namespace: Option<String>,
    catalog_table_name: Option<String>,
    runtime: Option<Arc<Runtime>>,
    index_all: bool,
    default_device: Option<String>,
    query_config: QueryConfig,
    /// Override for the manifest/metadata object store. When `None`, the store
    /// is derived from the URI. Set via [`TableBuilder::with_store`] to share a
    /// store across tables (e.g. an in-memory or fault-injecting store) — the
    /// WS3 concurrency harness relies on this.
    store: Option<Arc<dyn ObjectStore>>,
    data_store: Option<Arc<dyn ObjectStore>>,
    label_pattern: crate::core::table::LabelPattern,
    wal_dir: Option<std::path::PathBuf>,
    durability: crate::core::table::WalDurability,
    streaming_flush_interval: Option<std::time::Duration>,
    max_ingest_ram_gb: Option<f64>,
    pub auto_warmup: bool,
}

impl TableBuilder {
    pub fn new(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            catalog: None,
            catalog_namespace: None,
            catalog_table_name: None,
            runtime: None,
            index_all: false,
            default_device: None,
            query_config: QueryConfig::default(),
            store: None,
            data_store: None,
            label_pattern: crate::core::table::LabelPattern::default(),
            wal_dir: None,
            durability: std::env::var("BDB_WAL_DURABILITY")
                .ok()
                .as_deref()
                .map(|v| match v.to_ascii_lowercase().as_str() {
                    "async" => crate::core::table::WalDurability::Async,
                    _ => crate::core::table::WalDurability::Sync,
                })
                .unwrap_or_default(),
            streaming_flush_interval: None,
            // Always active: an explicit `BDB_MAX_INGEST_RAM_GB` wins, otherwise
            // the high-water mark is 80% of the memory actually available to the
            // process (the container's cgroup limit when set, else host RAM).
            max_ingest_ram_gb: Some(
                std::env::var("BDB_MAX_INGEST_RAM_GB")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|gb| *gb > 0.0)
                    .unwrap_or_else(crate::core::resources::default_max_ingest_ram_gb),
            ),
            auto_warmup: false,
        }
    }

    pub fn with_wal_dir<P: Into<std::path::PathBuf>>(mut self, path: P) -> Self {
        self.wal_dir = Some(path.into());
        self
    }

    pub fn with_durability(mut self, durability: crate::core::table::WalDurability) -> Self {
        self.durability = durability;
        self
    }

    pub fn with_auto_warmup(mut self, auto_warmup: bool) -> Self {
        self.auto_warmup = auto_warmup;
        self
    }

    pub fn with_catalog(
        mut self,
        catalog: Arc<dyn Catalog>,
        namespace: &str,
        table_name: &str,
    ) -> Self {
        self.catalog = Some(catalog);
        self.catalog_namespace = Some(namespace.to_string());
        self.catalog_table_name = Some(table_name.to_string());
        self
    }

    pub fn with_runtime(mut self, rt: Arc<Runtime>) -> Self {
        self.runtime = Some(rt);
        self
    }

    pub fn with_index_all(mut self, index_all: bool) -> Self {
        self.index_all = index_all;
        self
    }

    pub fn with_default_device(mut self, device: &str) -> Self {
        self.default_device = Some(device.to_string());
        self
    }

    pub fn with_max_ingest_ram_gb(mut self, gb: f64) -> Self {
        self.max_ingest_ram_gb = Some(gb);
        self
    }

    pub fn with_query_config(mut self, config: QueryConfig) -> Self {
        self.query_config = config;
        self
    }

    pub fn with_data_store(mut self, store: Arc<dyn ObjectStore>) -> Self {
        self.data_store = Some(store);
        self
    }

    /// Override the manifest/metadata object store instead of deriving it from
    /// the URI. Enables sharing one store across multiple `Table` handles (the
    /// multi-writer concurrency harness) and injecting a fault-injecting store.
    pub fn with_store(mut self, store: Arc<dyn ObjectStore>) -> Self {
        self.store = Some(store);
        self
    }

    pub fn with_auto_label_columns(mut self, pattern: crate::core::table::LabelPattern) -> Self {
        self.label_pattern = pattern;
        self
    }

    pub fn with_streaming_flush_interval(mut self, interval: std::time::Duration) -> Self {
        self.streaming_flush_interval = Some(interval);
        self
    }

    pub async fn build_async(self) -> Result<Table> {
        crate::core::memory::init_jemalloc();
        // Embedded readiness gap 3: reclaim scratch staging directories an
        // interrupted build or compaction left in the temp dir. Runs once per
        // process, never blocks, and never touches the durable WAL staging.
        crate::core::staging_sweep::sweep_stale_staging_dirs();

        // Normalize URI to absolute path if it is local
        let uri = if !self.uri.contains("://") || self.uri.starts_with("file://") {
            let path = self.uri.strip_prefix("file://").unwrap_or(&self.uri);
            let abs_path = std::fs::canonicalize(path).unwrap_or_else(|_| {
                if let Ok(current) = std::env::current_dir() {
                    current.join(path)
                } else {
                    std::path::PathBuf::from(path)
                }
            });
            format!("file://{}", abs_path.display())
        } else {
            self.uri.clone()
        };

        if let Some((base, prefix, ns, table)) = Table::detect_iceberg_rest(&uri) {
            return Box::pin(Table::new_from_rest(base, prefix, ns, table, &uri)).await;
        }

        let store = match self.store {
            Some(s) => s,
            None => create_object_store(&uri)?,
        };

        let manifest_manager = ManifestManager::new(store.clone(), "", &uri);
        manifest_manager.invalidate_latest_version_cache().await;
        let (manifest, version) = manifest_manager
            .load_latest_direct()
            .await
            .unwrap_or_default();
        manifest_manager
            .update_version_cache_monotonic(&manifest, version)
            .await;
        let schema_val = if version > 0 {
            if let Some(latest) = manifest
                .schemas
                .iter()
                .find(|s| s.schema_id == manifest.current_schema_id)
                .or_else(|| manifest.schemas.last())
            {
                Arc::new(latest.to_arrow())
            } else {
                Table::load_initial_schema(store.clone(), &uri).await
            }
        } else {
            Arc::new(Schema::new(Vec::<arrow::datatypes::Field>::new()))
        };
        let partition_spec = Arc::new(manifest.partition_spec.clone());

        // Initialize the WAL.
        //
        // A local directory is the durable log for a local table. For a table in
        // an object store it can only be staging: staging survives a process
        // crash and not a host loss, so an acknowledged write also has to exist
        // in the bucket. `with_object_store_mirror` makes the sync barrier upload
        // before it acknowledges, and startup restores any segment the bucket has
        // that staging does not.
        let local_table = uri.starts_with("file://");
        let wal_dir = resolve_wal_dir(&uri, self.wal_dir, std::env::var("BDB_WAL_DIR").ok());

        if !wal_dir.exists() {
            std::fs::create_dir_all(&wal_dir).unwrap_or_default();
        }

        let mut wal = WriteAheadLog::new(wal_dir);
        if !local_table {
            wal =
                wal.with_object_store_mirror(store.clone(), object_store::path::Path::from("_wal"));
        }
        // Adopt the published generation before any upload can target the wrong
        // one. Recovery reads `_wal/CURRENT`; an upload that ignored it would be
        // written into a generation recovery never looks at, losing acknowledged
        // writes across a restart.
        wal.adopt_published_generation().await.map_err(|e| {
            anyhow::anyhow!(
                "WAL mirror initialization failed; refusing startup rather than \
                 accepting writes a restart could not see: {e}"
            )
        })?;
        let _ = wal.spawn_worker();

        // Restore segments the bucket has and staging does not, which is the
        // host-loss case. A same-host restart restores nothing.
        //
        // This fails closed. "The mirror is empty" and "the mirror could not be
        // read" are indistinguishable without inspecting it, and treating an
        // inspection failure as nothing-to-recover would start the table without
        // the writes it acknowledged — the exact guarantee the mirror exists to
        // provide. Local tables have no mirror, so this is a no-op for them.
        let restored = wal.restore_from_mirror().await.map_err(|e| {
            anyhow::anyhow!(
                "Remote WAL recovery failed; refusing startup rather than serving a table without its \
                 acknowledged writes: {e}"
            )
        })?;
        if restored > 0 {
            tracing::info!(
                restored,
                "Restored WAL segments from the object store after a staging miss"
            );
        }

        // Recover the acknowledged writes of abandoned writer namespaces: a
        // replacement host stages under a fresh path and therefore a fresh
        // instance identity, so the previous writer's namespace is reachable
        // only through lease expiry. This fails closed like the restore above.
        let recovered_abandoned = wal.recover_abandoned_writers().await.map_err(|e| {
            anyhow::anyhow!(
                "Abandoned-writer WAL recovery failed; refusing startup rather than serving a table \
                 without its acknowledged writes: {e}"
            )
        })?;
        if recovered_abandoned.segments > 0 {
            tracing::info!(
                segments = recovered_abandoned.segments,
                "Recovered WAL segments from abandoned writer namespaces"
            );
        }

        // Publish the fencing epochs of the namespaces claimed during
        // recovery into the manifest. This is what fences the previous owner
        // at the publication boundary: its next commit validates its lease
        // epoch against this map inside the OCC loop and refuses to publish
        // if the takeover was recorded. A metadata-only commit; if it races
        // with a data commit, the OCC retry merges the fences monotonically.
        // The claimant's own fencing identity rides along: a process that
        // lost its own lease during startup must not publish recovery fences.
        if !recovered_abandoned.claims.is_empty() {
            let (wal_fence, publication_fence) = (wal.fence_identity(), wal.publication_fence());
            manifest_manager
                .commit(
                    &[],
                    &[],
                    crate::core::manifest::CommitMetadata {
                        advance_wal_fences: recovered_abandoned.claims,
                        wal_fence,
                        publication_fence,
                        ..Default::default()
                    },
                )
                .await?;
        }

        // Replay WAL (Recovery) - single pass to avoid double reads while preserving
        // segment membership for safe watermark pruning after commit.
        let (_, recovered_segments) = wal.replay_with_segments().map_err(|e| {
            anyhow::anyhow!("WAL Recovery Error: {}. The WAL is corrupted. Manual intervention required to prevent silent data loss.", e)
        })?;

        // Idempotent recovery: skip WAL records whose transaction was already
        // committed to the manifest. This is the "manifest-before-WAL-truncation"
        // crash case (review case E): the commit succeeded but the process died
        // before the WAL was truncated, so replaying the record would duplicate
        // the committed rows. The committed tx ids are recorded in the manifest
        // property `benodb.committed_wal_tx` at commit time.
        let mut committed_tx: std::collections::HashSet<uuid::Uuid> = manifest
            .properties
            .get("benodb.committed_wal_tx")
            .map(|s| {
                s.split(',')
                    .filter_map(|t| uuid::Uuid::parse_str(t.trim()).ok())
                    .collect()
            })
            .unwrap_or_default();

        let unmatched_wal_txs: std::collections::HashSet<uuid::Uuid> = recovered_segments
            .iter()
            .flat_map(|seg| seg.batches.iter())
            .filter_map(|b| crate::core::wal::extract_wal_tx(b).map(|h| h.tx_id))
            .filter(|tx_id| !committed_tx.contains(tx_id))
            .collect();
        if !unmatched_wal_txs.is_empty() {
            committed_tx.extend(
                manifest_manager
                    .resolve_archived_wal_txs(&manifest, &unmatched_wal_txs)
                    .await,
            );
        }

        // Assign or extract tx_ids per recovered segment so already-committed
        // and legacy untagged WAL files can be pruned safely by watermark after
        // commit without touching concurrent writes.
        let mut recovered_batches = Vec::new();
        let mut recovered_tx_ids = Vec::new();
        let mut recovered_paths = Vec::new();
        let mut skipped_committed = 0usize;

        // Epoch fencing on replay: a truncate by any writer advanced the table
        // epoch in the manifest. Batches stamped before that advance belong to
        // a truncated table and are never re-buffered, or a restart would
        // resurrect truncated rows the same way an unfenced flush would.
        let head_epoch = crate::core::manifest::table_epoch(&manifest)?;
        let mut skipped_fenced = 0usize;
        for seg in recovered_segments {
            if let Some(p) = seg.path.to_str() {
                recovered_paths.push(p.to_string());
            }
            let mut seg_txs = std::collections::HashSet::new();
            for b in seg.batches {
                let batch_epoch = crate::core::wal::extract_wal_epoch(&b).unwrap_or(0);
                if batch_epoch < head_epoch {
                    skipped_fenced += 1;
                    continue;
                }
                let tx_id = crate::core::wal::extract_wal_tx(&b)
                    .map(|h| h.tx_id)
                    .unwrap_or_else(uuid::Uuid::new_v4);
                seg_txs.insert(tx_id);
                if committed_tx.contains(&tx_id) {
                    skipped_committed += 1;
                } else {
                    recovered_batches.push(b);
                    recovered_tx_ids.push(tx_id);
                }
            }
            wal.register_recovered_segment(seg.path, seg_txs);
        }

        if skipped_fenced > 0 {
            tracing::info!(
                head_epoch,
                skipped_fenced,
                "WAL recovery: skipped {} record(s) stamped before the current table epoch (table was truncated)",
                skipped_fenced
            );
        }

        if skipped_committed > 0 {
            tracing::info!(
                "WAL recovery: skipped {} already-committed record(s) (idempotent replay)",
                skipped_committed
            );
        }

        let recovered_stream = Box::new(recovered_batches.into_iter().map(Ok));

        let (initial_buffer, initial_mem_index, schema_val) =
            recover_wal_state(recovered_stream, schema_val);

        // Restore the persisted index configuration from the manifest schema so
        // an opened table inherits the indexes its segments were built with
        // (previously the config was in-memory only and lost on reopen).
        let (restored_index_columns, restored_index_configs) = {
            let mut cols: Vec<String> = Vec::new();
            let mut cfgs: HashMap<String, crate::core::table::state::ColumnIndexConfig> =
                HashMap::new();
            if let Some(schema) = manifest.schemas.last() {
                for f in &schema.fields {
                    if !f.indexes.is_empty() {
                        cols.push(f.name.clone());
                        cfgs.insert(
                            f.name.clone(),
                            crate::core::table::state::ColumnIndexConfig {
                                device: None,
                                tokenizer: None,
                                enabled: true,
                                algorithms: f.indexes.clone(),
                            },
                        );
                    }
                }
            }
            if !cols.is_empty() {
                tracing::info!(
                    "Restored index configuration for {} column(s) from manifest: {:?}",
                    cols.len(),
                    cols
                );
            }
            (cols, cfgs)
        };

        let table = Table {
            uri: uri.clone(),
            store,
            data_store: self.data_store,
            rt: self.runtime,
            query_config: self.query_config,
            pinned_version: Arc::new(parking_lot::RwLock::new(None)),

            indexing: crate::core::table::TableIndexState {
                index_all: self.index_all,
                index_columns: Arc::new(parking_lot::RwLock::new(restored_index_columns)),
                index_configs: Arc::new(parking_lot::RwLock::new(restored_index_configs)),
                default_device: Arc::new(parking_lot::RwLock::new(self.default_device)),
                memory_index: Arc::new(parking_lot::RwLock::new(initial_mem_index)),
                vector_routers: Arc::new(
                    parking_lot::RwLock::new(std::collections::HashMap::new()),
                ),
                cluster_indexes: Arc::new(parking_lot::RwLock::new(
                    std::collections::HashMap::new(),
                )),
                global_centroids: Arc::new(parking_lot::RwLock::new(
                    std::collections::HashMap::new(),
                )),
                indexed_through_version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                defer_indexes: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                auto_cluster_index: Arc::new(std::sync::atomic::AtomicU8::new(0)),
                auto_cluster_min_rows: Arc::new(std::sync::atomic::AtomicU64::new(
                    crate::core::config::DEFAULT_AUTO_CLUSTER_MIN_ROWS,
                )),
                parquet_page_bytes: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                parquet_row_group_rows: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                cluster_cache_kib: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                cluster_search_options: Arc::new(std::sync::atomic::AtomicU8::new(
                    crate::core::index::cluster_index::ClusterSearchOptions::default().to_bits(),
                )),
            },

            catalog_state: crate::core::table::TableCatalogState {
                catalog: self.catalog,
                namespace: self.catalog_namespace,
                table_name: self.catalog_table_name,
            },

            schema_state: crate::core::table::SchemaState {
                schema: Arc::new(parking_lot::RwLock::new(schema_val)),
                sort_order: Arc::new(parking_lot::RwLock::new(None)),
                sort_order_columns: Arc::new(parking_lot::RwLock::new(None)),
                primary_key: Arc::new(parking_lot::RwLock::new(Vec::new())),
                partition_spec,
                format_version: Arc::new(std::sync::atomic::AtomicI32::new(
                    manifest.format_version,
                )),
            },
            commit_buffer: crate::core::table::CommitBufferState {
                pending_writes: Arc::new(parking_lot::RwLock::new(
                    initial_buffer
                        .into_iter()
                        .zip(recovered_tx_ids)
                        .map(|(batch, tx_id)| {
                            let epoch = crate::core::wal::extract_wal_epoch(&batch).unwrap_or(0);
                            crate::core::table::PendingWrite {
                                batch,
                                tx_id,
                                epoch,
                            }
                        })
                        .collect(),
                )),
                pending_commit: Arc::new(parking_lot::Mutex::new(None)),
                committed_wal_txs: Arc::new(parking_lot::Mutex::new(committed_tx)),
                buffer_epoch: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            },
            locks: crate::core::table::LockSet {
                maintenance_lock: Arc::new(tokio::sync::RwLock::new(())),
                commit_lock: Arc::new(Mutex::new(())),
                pk_validation_lock: Arc::new(tokio::sync::Mutex::new(())),
            },
            wal_state: crate::core::table::WalState {
                wal: Arc::new(Mutex::new(wal)),
                durability: self.durability,
                recovered_wal_paths: Arc::new(parking_lot::Mutex::new(recovered_paths)),
                last_seen_head: Arc::new(std::sync::atomic::AtomicU64::new(version)),
            },
            background_tasks: Arc::new(Mutex::new(Vec::new())),
            daemon_tasks: Arc::new(parking_lot::Mutex::new(Vec::new())),
            daemon_shutdown_tx: {
                let (tx, _rx) = tokio::sync::watch::channel(false);
                Arc::new(tx)
            },
            daemon_shutdown_guard: None,
            resource_limits: crate::core::table::ResourceLimits {
                max_ingest_ram_gb: self.max_ingest_ram_gb,
                memory_reclaimed: Arc::new(tokio::sync::Notify::new()),
                caller_reserved_bytes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                index_build_gate: super::new_index_build_gate(&uri),
            },
            autocommit: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            write_buffer_max_bytes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            read_only: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            label_pattern: self.label_pattern,
            subscribers: crate::core::table::subscribe::new_subscriber_channel(),
        };

        let mut table = table;
        table.daemon_shutdown_guard = Some(Arc::new(crate::core::table::DaemonShutdownGuard {
            tx: table.daemon_shutdown_tx.clone(),
        }));
        crate::core::table::register_background_tasks(&table.background_tasks);
        crate::core::table::register_daemon_tasks(&table.daemon_shutdown_tx, &table.daemon_tasks);
        table.sync_primary_key_from_schema_async().await.ok();
        let _ = table.infer_index_metadata_from_physical_async().await;

        // Reopening a detached overlay rebuilds the handle from storage, which
        // drops the upstream data store, the read-only marker, and the
        // manifest's sort order. Restore all three so queries keep reading the
        // external table and every write path stays blocked.
        if let Ok(Some(catalog)) =
            crate::core::table::detached::DetachedOverlayCatalog::load(&table.store).await
        {
            if let Ok(root) =
                crate::core::table::detached::upstream_data_store_uri(&catalog.upstream_table_uri)
                && let Ok(data_store) = crate::core::storage::create_object_store(&root)
            {
                table.data_store = Some(data_store);
            }
            table
                .read_only
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }

        if let Some(order) = manifest
            .sort_orders
            .iter()
            .find(|o| o.order_id == manifest.default_sort_order_id)
        {
            let names: Vec<String> = order
                .fields
                .iter()
                .filter_map(|field| {
                    manifest
                        .schemas
                        .iter()
                        .find(|schema| schema.schema_id == manifest.current_schema_id)
                        .and_then(|schema| {
                            schema
                                .fields
                                .iter()
                                .find(|schema_field| schema_field.id == field.source_id)
                        })
                        .map(|schema_field| schema_field.name.clone())
                })
                .collect();
            *table.schema_state.sort_order.write() = Some(order.clone());
            if !names.is_empty() {
                *table.schema_state.sort_order_columns.write() = Some(names);
            }
        }

        if let Some(interval) = self.streaming_flush_interval {
            table.start_streaming_flush_task(interval);
        }

        if self.auto_warmup {
            let bg_table = table.clone_for_background();
            let handle = if let Some(rt) = &table.rt {
                rt.spawn(async move {
                    let _ = bg_table.warmup_from_centroids_async(100, None).await;
                })
            } else {
                tokio::spawn(async move {
                    let _ = bg_table.warmup_from_centroids_async(100, None).await;
                })
            };
            table.background_tasks.lock().await.push(handle);
        }

        Ok(table)
    }

    pub fn build(mut self) -> Result<Table> {
        let rt = match self.runtime {
            Some(ref r) => r.clone(),
            None => {
                let r = Arc::new(Runtime::new()?);
                self.runtime = Some(r.clone());
                r
            }
        };
        rt.block_on(self.build_async())
    }
}

/// Resolve the local WAL directory for a table.
///
/// A shared `BDB_WAL_DIR` is namespaced per table (same `safe_uri` scheme as
/// the default staging dir): the WAL segment filenames carry no table identity,
/// so a shared directory let segments written by one table replay into another
/// (#159). An explicit `with_wal_dir` stays verbatim (caller's choice).
fn resolve_wal_dir(
    uri: &str,
    explicit: Option<std::path::PathBuf>,
    env_dir: Option<String>,
) -> std::path::PathBuf {
    let local_table = uri.starts_with("file://");
    let safe_uri = uri.replace("://", "_").replace('/', "_");
    if let Some(dir) = explicit {
        dir
    } else if let Some(env_dir) = env_dir {
        std::path::PathBuf::from(env_dir).join(&safe_uri)
    } else if local_table {
        let path = uri.strip_prefix("file://").unwrap_or(uri);
        std::path::PathBuf::from(path).join("_wal")
    } else {
        std::env::temp_dir()
            .join("benodb_wal_staging")
            .join(safe_uri)
    }
}

#[cfg(test)]
mod wal_dir_tests {
    use super::resolve_wal_dir;
    use std::path::PathBuf;

    #[test]
    fn env_wal_dir_is_namespaced_per_table() {
        let a = resolve_wal_dir("s3://bkt/lake/a", None, Some("/var/wal".to_string()));
        let b = resolve_wal_dir("s3://bkt/lake/b", None, Some("/var/wal".to_string()));
        assert_ne!(a, b, "two tables must not share a WAL directory");
        assert!(
            a.starts_with("/var/wal"),
            "still under BDB_WAL_DIR: {}",
            a.display()
        );
        assert!(a.to_string_lossy().contains("s3_bkt_lake_a"));
    }

    #[test]
    fn explicit_wal_dir_stays_verbatim() {
        let d = resolve_wal_dir(
            "s3://bkt/lake/a",
            Some(PathBuf::from("/explicit")),
            Some("/var/wal".to_string()),
        );
        assert_eq!(d, PathBuf::from("/explicit"));
    }

    #[test]
    fn local_table_defaults_to_wal_under_the_table() {
        let d = resolve_wal_dir("file:///tmp/tbl", None, None);
        assert_eq!(d, PathBuf::from("/tmp/tbl/_wal"));
    }

    #[test]
    fn recover_wal_state_conforms_nested_iceberg_metadata() {
        use super::recover_wal_state;
        use arrow::array::{
            Array, ArrayRef, Float32Array, Int64Array, ListArray, MapArray, StringArray,
            StructArray,
        };
        use arrow::buffer::OffsetBuffer;
        use arrow::datatypes::{DataType, Field, Fields, Schema};
        use arrow::record_batch::RecordBatch;
        use std::collections::HashMap;
        use std::sync::Arc;

        let mut list_elem_meta = HashMap::new();
        list_elem_meta.insert("iceberg.id".to_string(), "201".to_string());
        let mut struct_x_meta = HashMap::new();
        struct_x_meta.insert("iceberg.id".to_string(), "301".to_string());
        let mut struct_y_meta = HashMap::new();
        struct_y_meta.insert("iceberg.id".to_string(), "302".to_string());
        let mut map_key_meta = HashMap::new();
        map_key_meta.insert("iceberg.id".to_string(), "401".to_string());
        let mut map_val_meta = HashMap::new();
        map_val_meta.insert("iceberg.id".to_string(), "402".to_string());

        let target_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "vec",
                DataType::List(Arc::new(
                    Field::new("element", DataType::Float32, true).with_metadata(list_elem_meta),
                )),
                true,
            ),
            Field::new(
                "nested",
                DataType::Struct(Fields::from(vec![
                    Field::new("x", DataType::Int64, true).with_metadata(struct_x_meta),
                    Field::new("y", DataType::Utf8, true).with_metadata(struct_y_meta),
                ])),
                true,
            ),
            Field::new(
                "attrs",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("key", DataType::Utf8, false).with_metadata(map_key_meta),
                            Field::new("value", DataType::Int64, true).with_metadata(map_val_meta),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]));

        // WAL-replayed batch lacks `iceberg.id` metadata and uses Arrow's default `item` field name.
        let wal_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "vec",
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                true,
            ),
            Field::new(
                "nested",
                DataType::Struct(Fields::from(vec![
                    Field::new("x", DataType::Int64, true),
                    Field::new("y", DataType::Utf8, true),
                ])),
                true,
            ),
            Field::new(
                "attrs",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("key", DataType::Utf8, false),
                            Field::new("value", DataType::Int64, true),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]));

        let list_arr = ListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            OffsetBuffer::new(vec![0i32, 2, 4].into()),
            Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0, 4.0])),
            None,
        );
        let struct_arr = StructArray::try_new(
            Fields::from(vec![
                Field::new("x", DataType::Int64, true),
                Field::new("y", DataType::Utf8, true),
            ]),
            vec![
                Arc::new(Int64Array::from(vec![10, 20])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
            ],
            None,
        )
        .unwrap();
        let entries_arr = StructArray::try_new(
            Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Int64, true),
            ]),
            vec![
                Arc::new(StringArray::from(vec!["k1", "k2"])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
            ],
            None,
        )
        .unwrap();
        let map_arr = MapArray::new(
            Arc::new(Field::new(
                "entries",
                entries_arr.data_type().clone(),
                false,
            )),
            OffsetBuffer::new(vec![0i32, 1, 2].into()),
            entries_arr,
            None,
            false,
        );
        let wal_batch = RecordBatch::try_new(
            wal_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(list_arr) as ArrayRef,
                Arc::new(struct_arr) as ArrayRef,
                Arc::new(map_arr) as ArrayRef,
            ],
        )
        .unwrap();

        let (buf, _, promoted) = recover_wal_state(
            Box::new(vec![Ok(wal_batch)].into_iter()),
            target_schema.clone(),
        );
        assert_eq!(buf.len(), 1);
        assert_eq!(buf[0].num_rows(), 2);
        assert_eq!(buf[0].schema(), promoted);
        assert_eq!(promoted.fields(), target_schema.fields());
        for (col, field) in buf[0].columns().iter().zip(promoted.fields().iter()) {
            assert_eq!(col.data_type(), field.data_type());
        }
    }
}
