use anyhow::Result;
use arrow::array::{Array, BooleanBuilder, UInt32Builder};
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};
use futures::StreamExt;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use uuid::Uuid;

use crate::SegmentConfig;
use crate::core::manifest::ManifestEntry;
use crate::core::table::merge::MergeMode;

pub enum MergeCommitAction {
    /// Overwrite an entire data file (CoW)
    ReplaceData {
        old_segment_path: String,
        new_entry: ManifestEntry,
    },
    /// Add a delete file to an existing data file (MoR)
    AddDelete {
        old_segment_path: String,
        updated_entry: ManifestEntry,
    },
    /// Add entirely new data (Inserts)
    AddData { new_entry: ManifestEntry },
}

pub fn align_batch_to_schema(
    batch: &RecordBatch,
    target_schema: &arrow::datatypes::SchemaRef,
) -> Result<RecordBatch> {
    if batch.schema() == *target_schema {
        return Ok(batch.clone());
    }
    let mut cols = Vec::with_capacity(target_schema.fields().len());
    for field in target_schema.fields() {
        if let Some(col) = batch.column_by_name(field.name()) {
            if col.data_type() == field.data_type() {
                cols.push(col.clone());
            } else {
                cols.push(arrow::compute::cast(col.as_ref(), field.data_type())?);
            }
        } else {
            cols.push(arrow::array::new_null_array(
                field.data_type(),
                batch.num_rows(),
            ));
        }
    }
    Ok(RecordBatch::try_new(target_schema.clone(), cols)?)
}

pub struct MergePlanner {
    /// Single current-thread runtime reused for every async turn driven by
    /// this planner. Building a runtime per operation was the dominant cost
    /// for merges touching many segments.
    runtime: OnceLock<tokio::runtime::Runtime>,
    store: Option<Arc<dyn object_store::ObjectStore>>,
    data_store: Option<Arc<dyn object_store::ObjectStore>>,
    partition_spec: crate::core::manifest::PartitionSpec,
    iceberg_schema: Option<crate::core::manifest::Schema>,
    table_schema: Option<arrow::datatypes::SchemaRef>,
    primary_key: Vec<String>,
    index_all: bool,
    index_columns: Vec<String>,
    index_configs: HashMap<String, crate::core::table::ColumnIndexConfig>,
    default_device: Option<String>,
    global_centroids: HashMap<String, Vec<Vec<f32>>>,
    format_version: i32,
    v3_row_id_base: i64,
    v3_sequence_number: i64,
    /// Bulk-load mode (#167): skip building index artifacts for segments the
    /// merge creates/rewrites (built once by `build_deferred_indexes_async`).
    defer_indexes: bool,
}

fn strip_v3_columns(schema: &arrow::datatypes::SchemaRef) -> arrow::datatypes::SchemaRef {
    let fields: Vec<arrow::datatypes::FieldRef> = schema
        .fields()
        .iter()
        .filter(|f| f.name() != "_row_id" && f.name() != "_last_updated_sequence_number")
        .cloned()
        .collect();
    if fields.len() == schema.fields().len() {
        schema.clone()
    } else {
        Arc::new(arrow::datatypes::Schema::new(fields))
    }
}

fn attach_v3_columns(
    batch: &RecordBatch,
    row_ids: Arc<dyn Array>,
    seqs: Arc<dyn Array>,
) -> Result<RecordBatch> {
    use arrow::datatypes::{DataType, Field};

    let mut fields: Vec<arrow::datatypes::FieldRef> =
        batch.schema().fields().iter().cloned().collect();
    fields.push(Arc::new(Field::new("_row_id", DataType::Int64, false)));
    fields.push(Arc::new(Field::new(
        "_last_updated_sequence_number",
        DataType::Int64,
        false,
    )));
    let schema = Arc::new(arrow::datatypes::Schema::new(fields));
    let mut cols = batch.columns().to_vec();
    cols.push(row_ids);
    cols.push(seqs);
    Ok(RecordBatch::try_new(schema, cols)?)
}

fn extract_kept_v3_columns(
    original_batches: &[RecordBatch],
    keep_mask: &arrow::array::BooleanArray,
    original_entry: &ManifestEntry,
    default_seq: i64,
    next_row_id: &mut i64,
) -> Result<(Arc<dyn Array>, Arc<dyn Array>)> {
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};

    let non_empty: Vec<&RecordBatch> = original_batches
        .iter()
        .filter(|b| b.num_rows() > 0)
        .collect();
    let all_have_v3 = !non_empty.is_empty()
        && non_empty.iter().all(|b| {
            b.column_by_name("_row_id").is_some()
                && b.column_by_name("_last_updated_sequence_number").is_some()
        });

    if all_have_v3 {
        let v3_schema = Arc::new(Schema::new(vec![
            Field::new("_row_id", DataType::Int64, true),
            Field::new("_last_updated_sequence_number", DataType::Int64, true),
        ]));
        let mut projected = Vec::with_capacity(non_empty.len());
        for b in non_empty {
            let rid = match b.column_by_name("_row_id") {
                Some(c) if *c.data_type() == DataType::Int64 => c.clone(),
                Some(c) => arrow::compute::cast(c.as_ref(), &DataType::Int64)?,
                None => anyhow::bail!("missing _row_id column in V3 batch"),
            };
            let seq = match b.column_by_name("_last_updated_sequence_number") {
                Some(c) if *c.data_type() == DataType::Int64 => c.clone(),
                Some(c) => arrow::compute::cast(c.as_ref(), &DataType::Int64)?,
                None => anyhow::bail!("missing _last_updated_sequence_number column in V3 batch"),
            };
            projected.push(RecordBatch::try_new(v3_schema.clone(), vec![rid, seq])?);
        }
        let combined = arrow::compute::concat_batches(&v3_schema, &projected)?;
        let filtered = arrow::compute::filter_record_batch(&combined, keep_mask)?;
        let rid_arr = filtered
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| anyhow::anyhow!("_row_id column is not Int64"))?;
        let seq_arr = filtered
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| anyhow::anyhow!("_last_updated_sequence_number column is not Int64"))?;

        let mut out_ids = Vec::with_capacity(filtered.num_rows());
        let mut out_seqs = Vec::with_capacity(filtered.num_rows());
        for i in 0..filtered.num_rows() {
            let id = if rid_arr.is_valid(i) {
                rid_arr.value(i)
            } else {
                let fresh = *next_row_id;
                *next_row_id += 1;
                fresh
            };
            let seq = if seq_arr.is_valid(i) {
                seq_arr.value(i)
            } else {
                default_seq
            };
            out_ids.push(id);
            out_seqs.push(seq);
        }
        return Ok((
            Arc::new(Int64Array::from(out_ids)),
            Arc::new(Int64Array::from(out_seqs)),
        ));
    }

    let mut out_ids = Vec::new();
    let mut out_seqs = Vec::new();
    for i in 0..keep_mask.len() {
        if keep_mask.is_valid(i) && keep_mask.value(i) {
            let id = if let Some(orig_base) = original_entry.first_row_id {
                orig_base + i as i64
            } else {
                let fresh = *next_row_id;
                *next_row_id += 1;
                fresh
            };
            out_ids.push(id);
            out_seqs.push(default_seq);
        }
    }
    Ok((
        Arc::new(Int64Array::from(out_ids)),
        Arc::new(Int64Array::from(out_seqs)),
    ))
}

impl Default for MergePlanner {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of scanning one candidate segment for the merge source keys.
struct MergeSegmentScan {
    seg_id: String,
    deleted: Option<roaring::RoaringBitmap>,
    matches: Vec<(usize, usize)>,
}

/// Scan one candidate segment's key columns for the merge's source keys.
///
/// Runs as its own task so segments are scanned concurrently: a table with
/// hundreds of small segments (the normal shape after continuous ingest) made
/// the serial key-column scan the dominant merge cost. Only the key columns
/// are projected and each streamed row is probed against the source key set,
/// instead of building a key map for the whole segment.
#[allow(clippy::too_many_arguments)]
async fn scan_merge_segment(
    entry: ManifestEntry,
    base_path: std::sync::Arc<str>,
    store: std::sync::Arc<dyn object_store::ObjectStore>,
    data_store: Option<std::sync::Arc<dyn object_store::ObjectStore>>,
    iceberg_schema: Option<crate::core::manifest::Schema>,
    table_schema: Option<arrow::datatypes::SchemaRef>,
    key_schema: arrow::datatypes::SchemaRef,
    source_schema: arrow::datatypes::SchemaRef,
    key_columns: std::sync::Arc<Vec<String>>,
    source_key_to_indices: std::sync::Arc<HashMap<Vec<u8>, Vec<usize>>>,
) -> Result<MergeSegmentScan> {
    let base_path_ref: &str = base_path.as_ref();
    let rel_parquet = crate::core::segment::relativize_against(base_path_ref, &entry.file_path);
    let seg_id = crate::core::segment::segment_id_from_path(&rel_parquet).to_string();
    tracing::info!("Checking Segment {} for merge overlaps", seg_id);

    let del_reader = if !entry.delete_files.is_empty() {
        let mut del_config = SegmentConfig::new("", &seg_id)
            .with_parquet_path(rel_parquet.clone())
            .with_delete_files(entry.delete_files.clone())
            .with_record_count(entry.record_count as u64);
        if let Some(ds) = data_store.clone() {
            del_config = del_config.with_data_store(ds);
        }
        let mut r =
            crate::core::reader::HybridReader::new(del_config, store.clone(), base_path_ref);
        if let Some(ref ischema) = iceberg_schema {
            r = r.with_iceberg_schema(ischema.clone());
        }
        Some(r)
    } else {
        None
    };

    let mut read_config = SegmentConfig::new("", &seg_id)
        .with_parquet_path(rel_parquet.clone())
        .with_index_files(entry.index_files.clone())
        .with_record_count(entry.record_count as u64)
        .with_file_checksum(entry.file_checksum.clone());
    if let Some(ds) = data_store.clone() {
        read_config = read_config.with_data_store(ds);
    }
    let mut reader = crate::core::reader::HybridReader::new(read_config, store, base_path_ref);
    if let Some(ref ischema) = iceberg_schema {
        reader = reader.with_iceberg_schema(ischema.clone());
    }

    let (mut del_bm, eq_deletes) = match del_reader {
        Some(dr) => (
            dr.load_merged_deletes().await?,
            dr.load_equality_deletes().await?,
        ),
        None => (roaring::RoaringBitmap::new(), Vec::new()),
    };
    let scan_schema = if eq_deletes.is_empty() {
        key_schema.clone()
    } else {
        let mut scan_fields = key_schema.fields().to_vec();
        for eq_del in &eq_deletes {
            for column in &eq_del.columns {
                if scan_fields.iter().any(|f| f.name() == column) {
                    continue;
                }
                match source_schema.field_with_name(column) {
                    Ok(f) => {
                        scan_fields.push(Arc::new(f.clone()));
                    }
                    _ => {
                        if let Some(ref ts) = table_schema
                            && let Ok(f) = ts.field_with_name(column)
                        {
                            scan_fields.push(Arc::new(f.clone()));
                        }
                    }
                }
            }
        }
        Arc::new(arrow::datatypes::Schema::new(scan_fields))
    };
    let eq_cols: Vec<String> = eq_deletes
        .iter()
        .flat_map(|d| d.columns.iter().cloned())
        .collect();

    // Same field order as `source_keys_encoded` (the merge's key columns).
    let mut fields = Vec::with_capacity(key_columns.len());
    let mut key_order = Vec::with_capacity(key_columns.len());
    for col_name in key_columns.iter() {
        let idx = key_schema.index_of(col_name)?;
        key_order.push(idx);
        fields.push(SortField::new(key_schema.field(idx).data_type().clone()));
    }
    let converter = RowConverter::new(fields)?;

    let mut stream = reader
        .stream_raw_row_groups(None, Some(scan_schema))
        .await?;
    let mut matches: Vec<(usize, usize)> = Vec::new();
    let mut matched_keys: HashSet<Vec<u8>> = HashSet::new();
    let mut current_row_offset = 0usize;
    let mut any_rows = false;
    while let Some(batch_res) = stream.next().await {
        let b = batch_res?;
        let num_rows = b.num_rows();
        if num_rows == 0 {
            continue;
        }
        any_rows = true;
        if !eq_deletes.is_empty() {
            let eq_batch = if eq_cols.iter().any(|c| b.column_by_name(c).is_none()) {
                reader
                    .pad_missing_schema_columns(b.clone(), &eq_cols)
                    .await?
            } else {
                b.clone()
            };
            let eq_keep = crate::core::reader::HybridReader::apply_eq_deletes_keep_mask(
                &eq_batch,
                &eq_deletes,
            )?;
            for r in 0..num_rows {
                if !eq_keep.is_valid(r) || !eq_keep.value(r) {
                    del_bm.insert((current_row_offset + r) as u32);
                }
            }
        }

        if !source_key_to_indices.is_empty() {
            let aligned = align_batch_to_schema(&b, &key_schema)?;
            let key_arrays: Vec<Arc<dyn Array>> = key_order
                .iter()
                .map(|&i| aligned.column(i).clone())
                .collect();
            let seg_rows = converter.convert_columns(&key_arrays)?;
            for r in 0..num_rows {
                let row_idx = current_row_offset + r;
                if del_bm.contains(row_idx as u32) {
                    continue;
                }
                let key = seg_rows.row(r).as_ref().to_vec();
                if let Some(src_indices) = source_key_to_indices.get(&key) {
                    // First occurrence of a key inside a segment wins.
                    if matched_keys.insert(key) {
                        for &src_idx in src_indices {
                            matches.push((src_idx, row_idx));
                        }
                    }
                }
            }
        }
        current_row_offset += num_rows;
    }

    if !any_rows {
        return Ok(MergeSegmentScan {
            seg_id,
            deleted: None,
            matches: Vec::new(),
        });
    }
    let deleted = if del_bm.is_empty() {
        None
    } else {
        Some(del_bm)
    };
    Ok(MergeSegmentScan {
        seg_id,
        deleted,
        matches,
    })
}

/// Bloom-prune test for one candidate segment (one metadata + Bloom fetch,
/// then in-memory checks for the whole key set). A missing Bloom filter cannot
/// rule the segment out, so the caller keeps it.
#[allow(clippy::too_many_arguments)]
async fn bloom_segment_may_match(
    entry: ManifestEntry,
    base_path: std::sync::Arc<str>,
    store: std::sync::Arc<dyn object_store::ObjectStore>,
    key_column: std::sync::Arc<str>,
    test_values: std::sync::Arc<Vec<serde_json::Value>>,
    iceberg_schema: Option<crate::core::manifest::Schema>,
    data_store: Option<std::sync::Arc<dyn object_store::ObjectStore>>,
) -> Result<bool> {
    let base_path_ref: &str = base_path.as_ref();
    let rel_parquet = crate::core::segment::relativize_against(base_path_ref, &entry.file_path);
    let seg_id = crate::core::segment::segment_id_from_path(&rel_parquet).to_string();
    let mut read_config = SegmentConfig::new("", &seg_id)
        .with_parquet_path(rel_parquet)
        .with_index_files(entry.index_files.clone())
        .with_delete_files(entry.delete_files.clone())
        .with_record_count(entry.record_count as u64)
        .with_file_size(entry.file_size_bytes as u64)
        .with_file_checksum(entry.file_checksum.clone());
    if let Some(ds) = data_store {
        read_config = read_config.with_data_store(ds);
    }
    let mut reader = crate::core::reader::HybridReader::new(read_config, store, base_path_ref);
    if let Some(ref ischema) = iceberg_schema {
        reader = reader.with_iceberg_schema(ischema.clone());
    }
    Ok(reader
        .bloom_may_contain_any(&key_column, test_values.as_slice())
        .await
        .unwrap_or(true))
}

impl MergePlanner {
    pub fn new() -> Self {
        Self {
            runtime: OnceLock::new(),
            store: None,
            data_store: None,
            partition_spec: crate::core::manifest::PartitionSpec::default(),
            iceberg_schema: None,
            table_schema: None,
            primary_key: Vec::new(),
            index_all: false,
            index_columns: Vec::new(),
            index_configs: HashMap::new(),
            default_device: None,
            global_centroids: HashMap::new(),
            format_version: 3,
            v3_row_id_base: 0,
            v3_sequence_number: 1,
            defer_indexes: false,
        }
    }

    /// Bulk-load mode (#167): skip building index artifacts for the segments
    /// this merge creates or rewrites. `Table::build_deferred_indexes_async`
    /// builds them once at the end of the load.
    pub fn with_defer_indexes(mut self, defer: bool) -> Self {
        self.defer_indexes = defer;
        self
    }

    pub fn with_v3_lineage(mut self, row_id_base: i64, sequence_number: i64) -> Self {
        self.v3_row_id_base = row_id_base;
        self.v3_sequence_number = sequence_number;
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_table_context(
        mut self,
        store: Arc<dyn object_store::ObjectStore>,
        data_store: Option<Arc<dyn object_store::ObjectStore>>,
        partition_spec: crate::core::manifest::PartitionSpec,
        iceberg_schema: Option<crate::core::manifest::Schema>,
        table_schema: Option<arrow::datatypes::SchemaRef>,
        primary_key: Vec<String>,
        index_all: bool,
        index_columns: Vec<String>,
        index_configs: HashMap<String, crate::core::table::ColumnIndexConfig>,
        default_device: Option<String>,
        global_centroids: HashMap<String, Vec<Vec<f32>>>,
        format_version: i32,
    ) -> Self {
        self.store = Some(store);
        self.data_store = data_store;
        self.partition_spec = partition_spec;
        self.iceberg_schema = iceberg_schema;
        self.table_schema = table_schema;
        self.primary_key = primary_key;
        self.index_all = index_all;
        self.index_columns = index_columns;
        self.index_configs = index_configs;
        self.default_device = default_device;
        self.global_centroids = global_centroids;
        self.format_version = format_version;
        self
    }

    fn resolve_store(&self, base_path: &str) -> Result<Arc<dyn object_store::ObjectStore>> {
        match &self.store {
            Some(s) => Ok(s.clone()),
            None => crate::core::storage::create_object_store(base_path),
        }
    }

    fn should_build_indexes(&self, batch: &RecordBatch) -> bool {
        if self.defer_indexes {
            return false;
        }
        self.index_all
            || !self.index_columns.is_empty()
            || !self.index_configs.is_empty()
            || !self.primary_key.is_empty()
            || batch.schema().fields().iter().any(|f| {
                matches!(
                    f.data_type(),
                    arrow::datatypes::DataType::FixedSizeList(_, _)
                        | arrow::datatypes::DataType::List(_)
                )
            })
    }

    /// Prune segments using Bloom Filters to quickly discard segments that cannot possibly match the source keys.
    pub fn prune_segments(
        &self,
        base_path: &str,
        candidate_entries: &[ManifestEntry],
        key_columns: &[&str],
        source_batch: &RecordBatch,
    ) -> Result<Vec<ManifestEntry>> {
        let mut pruned = Vec::new();

        // Optimization: For multiple key columns, we could check all, but checking the primary one (first) is often enough for Bloom.
        let key_col_name = if let Some(k) = key_columns.first() {
            k
        } else {
            return Ok(candidate_entries.to_vec());
        };

        let col = match source_batch.column_by_name(key_col_name) {
            Some(c) => c,
            None => return Ok(candidate_entries.to_vec()), // column not found, fallback
        };

        // Pre-convert unique keys to serde_json::Value for Bloom testing.
        let mut test_values = Vec::new();
        let mut unique_keys = std::collections::HashSet::new();
        for i in 0..source_batch.num_rows() {
            let val = crate::core::manifest::ManifestValue::from_array(col, i);
            let json_val = match val {
                crate::core::manifest::ManifestValue::String(s) => serde_json::Value::String(s),
                crate::core::manifest::ManifestValue::Int32(i) => serde_json::json!(i),
                crate::core::manifest::ManifestValue::Int64(i) => serde_json::json!(i),
                crate::core::manifest::ManifestValue::Float32(f) => serde_json::json!(f),
                crate::core::manifest::ManifestValue::Float64(f) => serde_json::json!(f),
                crate::core::manifest::ManifestValue::Boolean(b) => serde_json::Value::Bool(b),
                crate::core::manifest::ManifestValue::Null => serde_json::Value::Null,
            };
            if !json_val.is_null() && unique_keys.insert(json_val.to_string()) {
                test_values.push(json_val);
            }
        }

        if candidate_entries.is_empty() {
            return Ok(pruned);
        }

        let store = self.resolve_store(base_path)?;
        let base_path_owned: Arc<str> = Arc::from(base_path);
        let key_col_owned: Arc<str> = Arc::from(*key_col_name);
        let test_values = Arc::new(test_values);
        let iceberg_schema = self.iceberg_schema.clone();
        let data_store = self.data_store.clone();

        // One metadata + Bloom fetch per segment, in-memory checks for the
        // whole key set, 16 segments in flight (the serial loop over hundreds
        // of segments was the dominant cost of a batch merge).
        let keep: Vec<bool> = self.runtime_block_on(async move {
            const CONCURRENCY: usize = 16;
            let mut out: Vec<bool> = Vec::with_capacity(candidate_entries.len());
            for chunk_start in (0..candidate_entries.len()).step_by(CONCURRENCY) {
                let mut handles = Vec::new();
                for entry in candidate_entries.iter().skip(chunk_start).take(CONCURRENCY) {
                    let entry = entry.clone();
                    let base_path = Arc::clone(&base_path_owned);
                    let store = store.clone();
                    let key_column = Arc::clone(&key_col_owned);
                    let test_values = Arc::clone(&test_values);
                    let iceberg_schema = iceberg_schema.clone();
                    let data_store = data_store.clone();
                    handles.push(tokio::spawn(bloom_segment_may_match(
                        entry,
                        base_path,
                        store,
                        key_column,
                        test_values,
                        iceberg_schema,
                        data_store,
                    )));
                }
                for handle in handles {
                    match handle.await {
                        Ok(res) => out.push(res?),
                        Err(e) => anyhow::bail!("merge segment prune task failed: {e}"),
                    }
                }
            }
            Ok::<Vec<bool>, anyhow::Error>(out)
        })?;

        for (entry, keep) in candidate_entries.iter().zip(keep) {
            if keep {
                pruned.push(entry.clone());
            } else {
                let rel_parquet =
                    crate::core::segment::relativize_against(base_path, &entry.file_path);
                let seg_id = crate::core::segment::segment_id_from_path(&rel_parquet);
                tracing::info!(
                    "Bloom Filter pruned segment: {} for column: {}",
                    seg_id,
                    key_col_name
                );
            }
        }

        Ok(pruned)
    }

    /// Execute the merge according to MergeMode
    pub fn execute_merge(
        &self,
        base_path: &str,
        mode: MergeMode,
        key_columns: &[&str],
        source_keys_encoded: &[Vec<u8>],
        _source_key_set: &HashSet<Vec<u8>>,
        source_batch: &RecordBatch,
        candidate_entries: &[ManifestEntry],
    ) -> Result<Vec<MergeCommitAction>> {
        // maps seg_id -> Vec<(source_row_idx, segment_row_idx)>
        let mut updates_by_segment: std::collections::BTreeMap<String, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();
        let mut unmatched_rows: HashSet<usize> = (0..source_batch.num_rows()).collect();

        // Prepare projected schema for reading ONLY key columns
        let schema = source_batch.schema();
        let mut key_fields = Vec::new();
        for &k in key_columns {
            key_fields.push(schema.field_with_name(k)?.clone());
        }
        let key_schema = Arc::new(arrow::datatypes::Schema::new(key_fields));

        let store = self.resolve_store(base_path)?;
        let is_local_uri = !base_path.contains("://") || base_path.starts_with("file://");
        let base_for_writer = base_path
            .strip_prefix("file://")
            .unwrap_or(base_path)
            .trim_end_matches('/');

        // 1. Identify which rows in source match which segments
        //
        // Segments are scanned concurrently (16 in flight): a table with hundreds
        // of small segments made the serial key-column scan the dominant merge
        // cost. Each task probes the streamed rows against the source key set.
        // Results are applied in `candidate_entries` order so "first segment
        // wins" is preserved.
        let mut deleted_by_segment: HashMap<String, roaring::RoaringBitmap> = HashMap::new();

        // source key -> source row indices (a batch may repeat a key; both rows
        // match the same segment row, as before).
        let mut source_key_to_indices: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
        for (row_idx, key) in source_keys_encoded.iter().enumerate() {
            source_key_to_indices
                .entry(key.clone())
                .or_default()
                .push(row_idx);
        }
        let source_key_to_indices = Arc::new(source_key_to_indices);
        let key_columns_owned: Arc<Vec<String>> = Arc::new(
            key_columns
                .iter()
                .map(|c| (*c).to_string())
                .collect::<Vec<String>>(),
        );
        let base_path_arc: Arc<str> = Arc::from(base_path);
        let store_for_scans = Arc::clone(&store);
        let data_store_for_scans = self.data_store.clone();
        let iceberg_schema_for_scans = self.iceberg_schema.clone();
        let table_schema_for_scans = self.table_schema.clone();
        let source_schema_for_scans = schema.clone();

        let scans: Vec<MergeSegmentScan> = self.runtime_block_on(async move {
            const CONCURRENCY: usize = 16;
            let mut out: Vec<MergeSegmentScan> = Vec::with_capacity(candidate_entries.len());
            for chunk_start in (0..candidate_entries.len()).step_by(CONCURRENCY) {
                let mut handles = Vec::new();
                for entry in candidate_entries.iter().skip(chunk_start).take(CONCURRENCY) {
                    let entry = entry.clone();
                    let base_path = Arc::clone(&base_path_arc);
                    let store = Arc::clone(&store_for_scans);
                    let data_store = data_store_for_scans.clone();
                    let iceberg_schema = iceberg_schema_for_scans.clone();
                    let table_schema = table_schema_for_scans.clone();
                    let key_schema = key_schema.clone();
                    let source_schema = source_schema_for_scans.clone();
                    let key_columns = Arc::clone(&key_columns_owned);
                    let source_key_to_indices = Arc::clone(&source_key_to_indices);
                    handles.push(tokio::spawn(scan_merge_segment(
                        entry,
                        base_path,
                        store,
                        data_store,
                        iceberg_schema,
                        table_schema,
                        key_schema,
                        source_schema,
                        key_columns,
                        source_key_to_indices,
                    )));
                }
                for handle in handles {
                    match handle.await {
                        Ok(res) => out.push(res?),
                        Err(e) => anyhow::bail!("merge segment scan task failed: {e}"),
                    }
                }
            }
            Ok::<Vec<MergeSegmentScan>, anyhow::Error>(out)
        })?;

        // Apply results in candidate order (first segment wins).
        for scan in scans {
            if let Some(deleted) = scan.deleted {
                deleted_by_segment.insert(scan.seg_id.clone(), deleted);
            }
            for (src_idx, seg_idx) in scan.matches {
                if unmatched_rows.remove(&src_idx) {
                    updates_by_segment
                        .entry(scan.seg_id.clone())
                        .or_default()
                        .push((src_idx, seg_idx));
                }
            }
        }

        let mut commit_actions = Vec::new();
        let format_version = self.format_version.max(2);
        let mut next_row_id = self.v3_row_id_base;

        let delete_writer = crate::core::iceberg::iceberg_delete::IcebergDeleteWriter::new(
            base_path.to_string(),
            format_version,
            store.clone(),
        );

        let cow_target_schema = strip_v3_columns(
            &self
                .table_schema
                .clone()
                .unwrap_or_else(|| source_batch.schema()),
        );

        // 2. Process matched updates
        for (seg_id, matched_rows) in updates_by_segment {
            tracing::info!(
                "Updating Segment {} with {} rows (Mode: {:?})",
                seg_id,
                matched_rows.len(),
                mode
            );

            // Find the original ManifestEntry using normalized relative path / segment_id
            let mut original_entry = None;
            for e in candidate_entries {
                let rel = crate::core::segment::relativize_against(base_path, &e.file_path);
                let cand_id = crate::core::segment::segment_id_from_path(&rel);
                if cand_id == seg_id || e.file_path == seg_id {
                    original_entry = Some(e.clone());
                    break;
                }
            }
            let Some(original_entry) = original_entry else {
                tracing::warn!(
                    "No manifest entry found for segment {}; skipping its update",
                    seg_id
                );
                continue;
            };
            let old_path = original_entry.file_path.clone();

            if mode == MergeMode::CopyOnWrite {
                // CoW: We MUST read the entire segment to rewrite it without the deleted/updated rows.
                let rel_parquet =
                    crate::core::segment::relativize_against(base_path, &original_entry.file_path);
                let mut read_config = SegmentConfig::new("", &seg_id)
                    .with_parquet_path(rel_parquet.clone())
                    .with_record_count(original_entry.record_count as u64)
                    .with_file_checksum(original_entry.file_checksum.clone());
                if let Some(ds) = self.data_store.clone() {
                    read_config = read_config.with_data_store(ds);
                }
                let mut reader =
                    crate::core::reader::HybridReader::new(read_config, store.clone(), base_path);
                if let Some(ref ischema) = self.iceberg_schema {
                    reader = reader.with_iceberg_schema(ischema.clone());
                }

                let original_batches = self.runtime_block_on(async {
                    let mut stream = reader.stream_raw_row_groups(None, None).await?;
                    let mut batches = Vec::new();
                    while let Some(b) = stream.next().await {
                        batches.push(b?);
                    }
                    Ok::<Vec<RecordBatch>, anyhow::Error>(batches)
                })?;
                let aligned_original_batches: Vec<RecordBatch> = original_batches
                    .iter()
                    .map(|b| align_batch_to_schema(b, &cow_target_schema))
                    .collect::<Result<Vec<_>>>()?;
                let original_batch =
                    arrow::compute::concat_batches(&cow_target_schema, &aligned_original_batches)?;

                let mut deleted_segment_rows = HashSet::new();
                let mut source_row_indices = Vec::new();
                for &(src_idx, seg_idx) in &matched_rows {
                    deleted_segment_rows.insert(seg_idx);
                    source_row_indices.push(src_idx);
                }
                let already_deleted = deleted_by_segment.get(&seg_id);

                let mut keep_indices_builder = BooleanBuilder::new();
                for i in 0..original_batch.num_rows() {
                    let was_deleted = already_deleted.is_some_and(|bm| bm.contains(i as u32));
                    keep_indices_builder
                        .append_value(!was_deleted && !deleted_segment_rows.contains(&i));
                }
                let keep_mask = keep_indices_builder.finish();
                let filtered_batch =
                    arrow::compute::filter_record_batch(&original_batch, &keep_mask)?;

                let mut indices_builder = UInt32Builder::new();
                for &idx in &source_row_indices {
                    indices_builder.append_value(idx as u32);
                }
                let indices_arr = indices_builder.finish();
                let raw_updates_batch =
                    arrow::compute::take_record_batch(source_batch, &indices_arr)?;
                let updates_user_batch =
                    align_batch_to_schema(&raw_updates_batch, &cow_target_schema)?;

                let (new_batch, cow_first_row_id) = if format_version >= 3 {
                    let (kept_row_ids, kept_seqs) = extract_kept_v3_columns(
                        &original_batches,
                        &keep_mask,
                        &original_entry,
                        self.v3_sequence_number,
                        &mut next_row_id,
                    )?;
                    let filtered_v3 = attach_v3_columns(&filtered_batch, kept_row_ids, kept_seqs)?;
                    let update_first_row_id = next_row_id;
                    let updates_v3 = crate::core::table::Table::add_v3_metadata_columns_to_batch(
                        &updates_user_batch,
                        self.v3_sequence_number,
                        update_first_row_id,
                    )?;
                    next_row_id += updates_v3.num_rows() as i64;
                    let combined = arrow::compute::concat_batches(
                        &filtered_v3.schema(),
                        &[filtered_v3, updates_v3],
                    )?;
                    (combined, Some(update_first_row_id))
                } else {
                    let combined = arrow::compute::concat_batches(
                        &cow_target_schema,
                        &[filtered_batch, updates_user_batch],
                    )?;
                    (combined, None)
                };

                let rel_dir = rel_parquet
                    .rfind('/')
                    .map(|pos| rel_parquet[..pos].trim_matches('/'))
                    .unwrap_or("");
                let hive_dir = if !original_entry.partition_values.is_empty()
                    && !self.partition_spec.fields.is_empty()
                {
                    let derived = self
                        .partition_spec
                        .partition_to_path(&original_entry.partition_values);
                    if derived.is_empty() {
                        rel_dir.to_string()
                    } else {
                        derived
                    }
                } else {
                    rel_dir.to_string()
                };

                let new_seg_id = format!("seg_{}", Uuid::new_v4());
                let rel_new_parquet = crate::core::segment::ensure_prefix(
                    &hive_dir,
                    &format!("{new_seg_id}.parquet"),
                );
                let full_base = if hive_dir.is_empty() {
                    base_for_writer.to_string()
                } else {
                    format!("{}/{}", base_for_writer, hive_dir)
                };
                if is_local_uri && !full_base.is_empty() {
                    std::fs::create_dir_all(&full_base)?;
                }
                let new_config = SegmentConfig::new(&full_base, &new_seg_id)
                    .with_index_all(self.index_all)
                    .with_columns_to_index(self.index_columns.clone())
                    .with_default_device(self.default_device.clone())
                    .with_parquet_path(rel_new_parquet)
                    .with_partition_values(
                        original_entry
                            .partition_values
                            .iter()
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect(),
                    );
                let mut writer = crate::core::segment::HybridSegmentWriter::new(new_config)
                    .with_index_configs(self.index_configs.clone())
                    .with_global_centroids(self.global_centroids.clone());
                writer.primary_key = self.primary_key.clone();
                writer.set_store(store.clone());
                writer.write_batch(&new_batch)?;
                if self.should_build_indexes(&new_batch) {
                    writer.build_indexes(&new_batch, 0)?;
                    self.runtime_block_on(writer.finish_indexing())?;
                }
                let mut new_entry = writer.to_manifest_entry();
                new_entry.first_row_id = cow_first_row_id;
                self.runtime_block_on(writer.upload_to_store())?;
                new_entry.file_path =
                    crate::core::segment::ensure_prefix(&hive_dir, &new_entry.file_path);
                for idx in &mut new_entry.index_files {
                    idx.file_path = crate::core::segment::ensure_prefix(&hive_dir, &idx.file_path);
                }

                commit_actions.push(MergeCommitAction::ReplaceData {
                    old_segment_path: old_path,
                    new_entry,
                });
            } else {
                // MoR: We DO NOT need to read the old segment! We already have the deleted row positions from Step 1.
                let mut deleted_positions = Vec::new();
                let mut deleted_file_paths = Vec::new();

                for &(src_idx, seg_idx) in &matched_rows {
                    deleted_positions.push(seg_idx as i64);
                    deleted_file_paths.push(old_path.clone());
                    // For MoR, we STILL need to insert the updated rows as new data!
                    // Add them to unmatched_rows so they are inserted at the end.
                    unmatched_rows.insert(src_idx);
                }

                if !deleted_positions.is_empty() {
                    // V3 tables express merge-on-read deletes as a single
                    // coalesced `deletion-vector-v1` Puffin blob per data file
                    // per snapshot. V2 tables keep Parquet position-delete
                    // files, which every V2 reader can decode.
                    let delete_file = if format_version >= 3 {
                        let rel = crate::core::segment::relativize_against(
                            base_path,
                            &original_entry.file_path,
                        );
                        let rel_parent = rel
                            .rfind('/')
                            .map(|pos| rel[..pos].to_string())
                            .unwrap_or_default();
                        self.runtime_block_on(
                            crate::core::iceberg::delete::write_coalesced_deletion_vector_puffin(
                                &store,
                                base_path,
                                &original_entry.file_path,
                                &rel_parent,
                                &original_entry.delete_files,
                                &deleted_positions,
                                &original_entry.partition_values,
                            ),
                        )?
                    } else {
                        let file_path_col = arrow::array::StringArray::from(deleted_file_paths);
                        let pos_col = arrow::array::Int64Array::from(deleted_positions);

                        let partition_data = if !original_entry.partition_values.is_empty() {
                            let rel = crate::core::segment::relativize_against(
                                base_path,
                                &original_entry.file_path,
                            );
                            let rel_path = rel
                                .rfind('/')
                                .map(|pos| rel[..pos].to_string())
                                .unwrap_or_default();
                            Some((rel_path, original_entry.partition_values.clone()))
                        } else {
                            None
                        };

                        self.runtime_block_on(delete_writer.write_position_delete(
                            partition_data,
                            &file_path_col,
                            &pos_col,
                        ))?
                    };

                    let mut updated_entry = original_entry.clone();
                    if matches!(
                        delete_file.content,
                        crate::core::manifest::DeleteContent::DeletionVector { .. }
                    ) {
                        let target_rel = crate::core::segment::relativize_against(
                            base_path,
                            &original_entry.file_path,
                        );
                        updated_entry.delete_files.retain(|df| match &df.content {
                            crate::core::manifest::DeleteContent::DeletionVector {
                                referenced_data_file: Some(ref_file),
                                ..
                            } => {
                                crate::core::segment::relativize_against(base_path, ref_file)
                                    != target_rel
                            }
                            _ => true,
                        });
                    }
                    updated_entry.delete_files.push(delete_file);

                    commit_actions.push(MergeCommitAction::AddDelete {
                        old_segment_path: old_path,
                        updated_entry,
                    });
                }
            }
        }

        // 3. Insert unmatched rows (or updated rows in MoR), honoring partition_spec and index settings
        if !unmatched_rows.is_empty() {
            tracing::info!("Inserting {} new rows", unmatched_rows.len());
            let mut unmatched_vec: Vec<usize> = unmatched_rows.into_iter().collect();
            unmatched_vec.sort_unstable(); // preserve order

            let mut indices_builder = UInt32Builder::new();
            for &idx in &unmatched_vec {
                indices_builder.append_value(idx as u32);
            }
            let indices_arr = indices_builder.finish();
            let raw_inserts = arrow::compute::take_record_batch(source_batch, &indices_arr)?;
            let aligned_inserts = if let Some(ref ts) = self.table_schema {
                align_batch_to_schema(&raw_inserts, &strip_v3_columns(ts))?
            } else {
                align_batch_to_schema(&raw_inserts, &strip_v3_columns(&raw_inserts.schema()))?
            };

            let partitioned = self.partition_spec.partition_batch(&aligned_inserts)?;
            for (partition_values, part_batch) in partitioned {
                if part_batch.num_rows() == 0 {
                    continue;
                }
                let (write_batch, entry_first_row_id) = if format_version >= 3 {
                    let first_row_id = next_row_id;
                    let with_v3 = crate::core::table::Table::add_v3_metadata_columns_to_batch(
                        &part_batch,
                        self.v3_sequence_number,
                        first_row_id,
                    )?;
                    next_row_id += with_v3.num_rows() as i64;
                    (with_v3, Some(first_row_id))
                } else {
                    (part_batch, None)
                };

                let hive_dir = self.partition_spec.partition_to_path(&partition_values);
                let new_seg_id = format!("seg_{}", Uuid::new_v4());
                let rel_new_parquet = crate::core::segment::ensure_prefix(
                    &hive_dir,
                    &format!("{new_seg_id}.parquet"),
                );
                let full_base = if hive_dir.is_empty() {
                    base_for_writer.to_string()
                } else {
                    format!("{}/{}", base_for_writer, hive_dir)
                };
                if is_local_uri && !full_base.is_empty() {
                    std::fs::create_dir_all(&full_base)?;
                }

                let new_config = SegmentConfig::new(&full_base, &new_seg_id)
                    .with_index_all(self.index_all)
                    .with_columns_to_index(self.index_columns.clone())
                    .with_default_device(self.default_device.clone())
                    .with_parquet_path(rel_new_parquet)
                    .with_partition_values(partition_values);
                let mut writer = crate::core::segment::HybridSegmentWriter::new(new_config)
                    .with_index_configs(self.index_configs.clone())
                    .with_global_centroids(self.global_centroids.clone());
                writer.primary_key = self.primary_key.clone();
                writer.set_store(store.clone());
                writer.write_batch(&write_batch)?;
                if self.should_build_indexes(&write_batch) {
                    writer.build_indexes(&write_batch, 0)?;
                    self.runtime_block_on(writer.finish_indexing())?;
                }
                let mut new_entry = writer.to_manifest_entry();
                new_entry.first_row_id = entry_first_row_id;
                self.runtime_block_on(writer.upload_to_store())?;
                new_entry.file_path =
                    crate::core::segment::ensure_prefix(&hive_dir, &new_entry.file_path);
                for idx in &mut new_entry.index_files {
                    idx.file_path = crate::core::segment::ensure_prefix(&hive_dir, &idx.file_path);
                }

                commit_actions.push(MergeCommitAction::AddData { new_entry });
            }
        }

        Ok(commit_actions)
    }

    // `Runtime::build()` has no infallible form (it fails only if the OS cannot
    // give us a reactor), and `join()` on a thread that panicked has no way to
    // produce a `T` other than re-panicking. Both are intentional, documented
    // invariants; see NO_PANIC_POLICY.md.
    #[allow(clippy::expect_used)]
    fn runtime_block_on<T: Send, F: std::future::Future<Output = T> + Send>(&self, future: F) -> T {
        // A nested `block_on` on a freshly built runtime panics with
        // "Cannot start a runtime from within a runtime" when the current
        // thread is already driving an async context.
        match tokio::runtime::Handle::try_current() {
            // Fast path: reuse the ambient multi-threaded runtime in place.
            // `block_in_place` parks this worker so the rest of the pool keeps
            // running; no runtime or thread is created per call.
            Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(|| handle.block_on(future))
            }
            // A current-thread runtime would panic on `block_in_place`; offload
            // the future to a dedicated thread with its own runtime.
            Ok(_) => std::thread::scope(|s| {
                s.spawn(|| {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("Failed to create Tokio runtime for merge operation")
                        .block_on(future)
                })
                .join()
                .expect("Merge runtime thread panicked")
            }),
            // No ambient runtime: reuse one current-thread runtime for the
            // whole planner lifetime.
            Err(_) => self
                .runtime
                .get_or_init(|| {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("Failed to create Tokio runtime for merge operation")
                })
                .block_on(future),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test for the "Cannot start a runtime from within a runtime"
    /// panic (see tests/python/test_compound_pk.py CI failure): the sync merge
    /// entry points must not panic even when invoked from inside a running
    /// tokio runtime.
    #[test]
    fn runtime_block_on_inside_runtime_does_not_panic() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let planner = MergePlanner::new();
            let value = planner.runtime_block_on(async { 42u8 });
            assert_eq!(value, 42);
        });
    }

    #[test]
    fn runtime_block_on_outside_runtime_works() {
        let planner = MergePlanner::new();
        let value = planner.runtime_block_on(async { "ok" });
        assert_eq!(value, "ok");
    }
}
