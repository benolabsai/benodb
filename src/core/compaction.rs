// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use crate::SegmentConfig;
use crate::core::manifest::ManifestManager;
use crate::core::reader::HybridReader;
use crate::core::segment::HybridSegmentWriter;
use crate::core::storage::create_object_store;
use crate::telemetry::metrics::COMPACTION_DURATION_SECONDS;
use anyhow::{Context, Result};
use futures::StreamExt;
use object_store::ObjectStore;
use object_store::ObjectStoreExt as _;
use object_store::path::Path;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::fs;
use tracing;

/// Retry policy for transient object-store errors when uploading compaction
/// artifacts (e.g. multi-hundred-MB segments or sidecars stalling on slow
/// object storage).
const COMPACTION_PUT_MAX_ATTEMPTS: usize = 5;
const COMPACTION_PUT_RETRY_BASE_MS: u64 = 500;
const COMPACTION_PUT_RETRY_MAX_MS: u64 = 10_000;
const COMPACTION_READ_MAX_ATTEMPTS: usize = 4;
const COMPACTION_READ_RETRY_BASE_MS: u64 = 500;
const COMPACTION_READ_RETRY_MAX_MS: u64 = 10_000;

fn is_transient_read_error(err: &anyhow::Error) -> bool {
    for cause in err.chain() {
        if let Some(os_err) = cause.downcast_ref::<object_store::Error>() {
            return !is_definitive_put_error(os_err);
        }
    }
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("request or response body error")
        || msg.contains("error sending request")
        || msg.contains("connection reset")
        || msg.contains("broken pipe")
        || msg.contains("unexpected eof")
        || msg.contains("timed out")
        || msg.contains("service unavailable")
        || msg.contains("slowdown")
}

fn is_definitive_put_error(err: &object_store::Error) -> bool {
    crate::core::storage::is_already_exists(err)
        || matches!(
            err,
            object_store::Error::NotFound { .. }
                | object_store::Error::InvalidPath { .. }
                | object_store::Error::NotSupported { .. }
                | object_store::Error::NotImplemented { .. }
                | object_store::Error::PermissionDenied { .. }
                | object_store::Error::Unauthenticated { .. }
        )
}

async fn put_with_retry(
    store: &Arc<dyn ObjectStore>,
    path: &Path,
    payload: bytes::Bytes,
) -> Result<()> {
    let mut last_err = None;
    for attempt in 0..COMPACTION_PUT_MAX_ATTEMPTS {
        match store.put(path, payload.clone().into()).await {
            Ok(_) => return Ok(()),
            Err(err) => {
                if is_definitive_put_error(&err) || attempt + 1 >= COMPACTION_PUT_MAX_ATTEMPTS {
                    return Err(err.into());
                }
                let base_ms = COMPACTION_PUT_RETRY_BASE_MS
                    .saturating_mul(1u64 << attempt.min(4))
                    .min(COMPACTION_PUT_RETRY_MAX_MS);
                let jitter_ms = rand::random::<u64>() % (base_ms / 4).max(1);
                let delay_ms = base_ms
                    .saturating_add(jitter_ms)
                    .min(COMPACTION_PUT_RETRY_MAX_MS);
                tracing::warn!(
                    "Transient error uploading compaction artifact '{}' (attempt {}/{}): {}. Retrying in {} ms.",
                    path,
                    attempt + 1,
                    COMPACTION_PUT_MAX_ATTEMPTS,
                    err,
                    delay_ms
                );
                last_err = Some(err);
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
            }
        }
    }
    match last_err {
        Some(err) => Err(err.into()),
        None => Err(anyhow::anyhow!(
            "compaction upload failed without error for '{}'",
            path
        )),
    }
}

/// Removes its directory when dropped, on every return path.
///
/// Compaction stages rewritten segments under `<temp>/benodb_compact_<uuid>`.
/// The success path used to delete the directory explicitly, but an injected
/// crash, an error, or a panic unwinding out of the job skipped the cleanup and
/// leaked the staging tree. The guard makes removal unconditional; a `SIGKILL`
/// still bypasses `Drop`, which is what the startup sweep
/// (`crate::core::staging_sweep`) exists for.
struct TempDirGuard {
    path: std::path::PathBuf,
}

impl TempDirGuard {
    fn new(path: &std::path::Path) -> Self {
        Self {
            path: path.to_path_buf(),
        }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod temp_dir_guard_tests {
    use super::*;

    #[test]
    fn guard_removes_the_directory_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "benodb_compact_guard_test_{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("staged.parquet"), b"x").unwrap();
        {
            let _guard = TempDirGuard::new(&dir);
        }
        assert!(!dir.exists(), "drop must remove the staging directory");
    }
}

#[derive(Clone, Debug)]
pub struct ClusteringOptions {
    pub columns: Vec<String>,
    pub strategy: String, // "zorder" | "hilbert"
}

/// Default minimum number of attached delete files that qualifies a segment
/// for compaction even when its data file size already exceeds
/// `min_file_size_bytes`.
pub const DEFAULT_MIN_DELETE_FILES: usize = 16;

#[derive(Clone, Debug)]
pub struct CompactionOptions {
    pub target_file_size_bytes: i64,
    pub min_file_size_bytes: i64,
    /// Compact a segment once it accumulates at least this many delete files,
    /// even if `file_size_bytes >= min_file_size_bytes`. Set to `0` to ignore
    /// delete-file count and select candidates only by file size.
    pub min_delete_files: usize,
    pub strategy: String,
    pub max_concurrent_bins: usize,
    pub clustering: Option<ClusteringOptions>,
    /// Allow a single bin to span multiple partitions. The merged batch is
    /// re-partitioned via `PartitionSpec::partition_batch`, which applies the
    /// declared transforms, so this is safe for identity/bucket/truncate/
    /// time transforms. Set to `false` to keep each bin within one partition.
    pub allow_cross_partition: bool,
}

impl Default for CompactionOptions {
    fn default() -> Self {
        Self {
            target_file_size_bytes: 512 * 1024 * 1024, // 512MB
            min_file_size_bytes: 384 * 1024 * 1024,    // ~384MB
            min_delete_files: DEFAULT_MIN_DELETE_FILES,
            strategy: "binpack".to_string(),
            max_concurrent_bins: 4,
            clustering: None,
            allow_cross_partition: true,
        }
    }
}

fn is_compaction_candidate(
    entry: &crate::core::manifest::ManifestEntry,
    options: &CompactionOptions,
) -> bool {
    let too_small = entry.file_size_bytes < options.min_file_size_bytes;
    let too_many_deletes =
        options.min_delete_files > 0 && entry.delete_files.len() >= options.min_delete_files;
    too_small || too_many_deletes
}

/// Greedy bin-packing of candidate entries into target-sized bins.
fn binpack(
    candidates: Vec<crate::core::manifest::ManifestEntry>,
    target_file_size_bytes: i64,
) -> Vec<Vec<crate::core::manifest::ManifestEntry>> {
    let mut bins: Vec<Vec<crate::core::manifest::ManifestEntry>> = Vec::new();
    let mut current_bin = Vec::new();
    let mut current_size = 0_i64;

    for candidate in candidates {
        if current_size + candidate.file_size_bytes > target_file_size_bytes
            && !current_bin.is_empty()
        {
            bins.push(current_bin);
            current_bin = Vec::new();
            current_size = 0;
        }
        current_size += candidate.file_size_bytes;
        current_bin.push(candidate);
    }
    if !current_bin.is_empty() {
        bins.push(current_bin);
    }
    bins
}

#[derive(Clone)]
pub struct Compactor {
    store: Arc<dyn ObjectStore>,
    data_store: Option<Arc<dyn ObjectStore>>,
    manifest: ManifestManager,
    options: CompactionOptions,
    base_path: String,
    root_uri: String,
    /// Index configuration carried from the table so compacted segments are
    /// re-indexed. Without this, compaction silently produced unindexed
    /// segments and every query fell back to a full scan.
    index_all: bool,
    index_columns: Vec<String>,
    index_configs: HashMap<String, crate::core::table::state::ColumnIndexConfig>,
}

impl Compactor {
    /// Attach the table's external data store (for external / zero-copy tables)
    /// so compaction reads data files from `data_store` and writes compacted
    /// segments/indexes to the table `store`.
    pub fn with_data_store(mut self, data_store: Option<Arc<dyn ObjectStore>>) -> Self {
        self.data_store = data_store;
        self
    }

    /// Attach the table's index configuration so rewritten segments rebuild
    /// their vector/inverted indexes (compaction must not drop indexes).
    pub fn with_index_configs(
        mut self,
        index_all: bool,
        index_columns: Vec<String>,
        index_configs: HashMap<String, crate::core::table::state::ColumnIndexConfig>,
    ) -> Self {
        self.index_all = index_all;
        self.index_columns = index_columns;
        self.index_configs = index_configs;
        self
    }

    pub fn new(uri: &str, options: CompactionOptions) -> Result<Self> {
        let _url = url::Url::parse(uri).context("Invalid URI")?;
        let store = create_object_store(uri)?;

        // `create_object_store` already wraps remote prefixes and local roots
        // with `PrefixStore` / `LocalFileSystem::new_with_prefix`, so all object
        // keys on `store` are table-relative (`base_path = ""`).
        let base_path = String::new();
        let manifest = ManifestManager::new(store.clone(), &base_path, uri);

        Ok(Self {
            store,
            data_store: None,
            manifest,
            root_uri: uri.to_string(),
            options,
            base_path,
            index_all: false,
            index_columns: Vec::new(),
            index_configs: HashMap::new(),
        })
    }

    /// Rewrite small data files. Returns the final committed manifest (if any
    /// bin was compacted) so the caller can publish it as a table snapshot.
    pub async fn rewrite_data_files(&self) -> Result<Option<crate::core::manifest::Manifest>> {
        let _timer = COMPACTION_DURATION_SECONDS.start_timer();
        tracing::info!(
            "Starting compaction with strategy: {}",
            self.options.strategy
        );

        // 1. Discovery: ONLY consider segments active in the latest manifest
        let (manifest, all_entries, _) = self.manifest.load_latest_full().await?;
        let format_version = manifest.format_version;
        let partition_spec = manifest.partition_spec.clone();
        let latest_iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();
        if all_entries.is_empty() {
            tracing::info!("Manifest is empty. Nothing to compact.");
            return Ok(None);
        }

        let mut candidates = Vec::new();
        for entry in &all_entries {
            if is_compaction_candidate(entry, &self.options) {
                tracing::debug!(
                    "Found candidate: {} ({} bytes, {} delete files)",
                    entry.file_path,
                    entry.file_size_bytes,
                    entry.delete_files.len()
                );
                candidates.push(entry.clone());
            }
        }

        if candidates.is_empty() {
            tracing::info!("No segments require compaction.");
            return Ok(None);
        }

        // WS2 crash boundary: compaction has selected candidates but has not
        // written any replacement file yet.
        crate::core::fault_injection::check(
            crate::core::fault_injection::CrashPoint::CompactionStart,
        )?;

        // 2. BinPack
        //
        // Cross-partition compaction merges small files from *different*
        // partitions into one bin and re-partitions the merged batch. This is
        // only correct when every partition transform is a deterministic
        // function of the row data (see `PartitionSpec::partition_batch`), so
        // merged rows land back in the right partitions. Set
        // `allow_cross_partition = false` to keep each bin within a single
        // partition (the conservative behaviour).
        let bins: Vec<Vec<crate::core::manifest::ManifestEntry>> =
            if self.options.allow_cross_partition {
                binpack(candidates, self.options.target_file_size_bytes)
            } else {
                let mut groups: HashMap<
                    Vec<(String, String)>,
                    Vec<crate::core::manifest::ManifestEntry>,
                > = HashMap::new();
                for candidate in candidates {
                    let mut key: Vec<(String, String)> = candidate
                        .partition_values
                        .iter()
                        .map(|(k, v)| (k.clone(), v.to_string()))
                        .collect();
                    key.sort();
                    groups.entry(key).or_default().push(candidate);
                }
                let mut grouped_bins = Vec::new();
                for (_, group) in groups {
                    grouped_bins.extend(binpack(group, self.options.target_file_size_bytes));
                }
                grouped_bins
            };

        tracing::info!(
            "Plan: Identified {} bins (cross_partition={}) to compact.",
            bins.len(),
            self.options.allow_cross_partition
        );

        // 3. Parallel Wave Execution & Incremental Commit
        // Execute up to `max_concurrent_bins` bins per wave and commit each wave
        // atomically once it finishes. That way a late transient failure cannot
        // discard hours of already-compacted bins; a subsequent `compact()`
        // resumes from the remaining uncompacted segments.
        let wave_size = self.options.max_concurrent_bins.max(1);
        let total_bins = bins.len();
        tracing::info!(
            "Executing {} bin(s) in waves of {} (parallelism={})",
            total_bins,
            wave_size,
            wave_size
        );

        let mut remaining_bins = bins;
        let mut last_commit = None;
        let mut wave_idx = 0usize;

        while !remaining_bins.is_empty() {
            wave_idx += 1;
            let take_n = wave_size.min(remaining_bins.len());
            let wave: Vec<_> = remaining_bins.drain(..take_n).collect();

            let results: Vec<Result<(Vec<crate::core::manifest::ManifestEntry>, Vec<String>)>> =
                futures::stream::iter(wave)
                    .map(|bin| {
                        let compactor = self.clone();
                        let pspec = partition_spec.clone();
                        let schema = latest_iceberg_schema.clone();
                        async move {
                            compactor
                                .compact_bin(bin, &pspec, schema.as_ref(), format_version)
                                .await
                        }
                    })
                    .buffer_unordered(wave_size)
                    .collect()
                    .await;

            let mut all_new_entries = Vec::new();
            let mut all_old_paths = Vec::new();

            for res in results {
                match res {
                    Ok((new_entries, old_paths)) => {
                        all_new_entries.extend(new_entries);
                        all_old_paths.extend(old_paths);
                    }
                    Err(e) => {
                        tracing::error!("Error during parallel compaction wave {wave_idx}: {e}");
                        return Err(e);
                    }
                }
            }

            if !all_new_entries.is_empty() || !all_old_paths.is_empty() {
                tracing::info!(
                    "Committing compaction wave {wave_idx}: +{} entries, -{} paths",
                    all_new_entries.len(),
                    all_old_paths.len()
                );
                let commit_meta = crate::core::manifest::CommitMetadata {
                    require_remove_paths_exist: true,
                    // MVCC: if a concurrent writer already removed one of our
                    // candidates, rebase onto the newer snapshot and skip it
                    // instead of aborting the whole compaction.
                    skip_missing_remove_paths: true,
                    // But if an input is already gone, a concurrent compaction has
                    // already written a replacement containing those rows. Adding
                    // ours too would duplicate the data, so discard this compaction
                    // wave entirely (a no-op commit).
                    discard_add_on_missing_remove: true,
                    ..Default::default()
                };
                // WS2 crash boundary: replacement files are written but the manifest
                // swap has not happened — the old files must still be the live set.
                crate::core::fault_injection::check(
                    crate::core::fault_injection::CrashPoint::CompactionManifestSwap,
                )?;
                last_commit = Some(
                    self.manifest
                        .commit(&all_new_entries, &all_old_paths, commit_meta)
                        .await?,
                );
                metrics::counter!("bdb_data_files_compacted").increment(all_old_paths.len() as u64);

                for old_path in &all_old_paths {
                    crate::core::cache::invalidate_file_caches(&self.root_uri, old_path).await;
                }
                crate::core::memory::trim_heap();
            }
        }

        Ok(last_commit)
    }

    /// Compacts a single bin and returns the (NewEntries, OldPaths) without committing.
    async fn read_entry_batches_with_retry(
        &self,
        entry: &crate::core::manifest::ManifestEntry,
        rel_parent: &str,
        segment_id: &str,
        rel_parquet: &str,
        iceberg_schema: Option<&crate::core::manifest::Schema>,
        target_arrow_schema: Option<arrow::datatypes::SchemaRef>,
    ) -> Result<Vec<arrow::record_batch::RecordBatch>> {
        for attempt in 0..COMPACTION_READ_MAX_ATTEMPTS {
            // Carry the segment's delete files and external data_store / Iceberg
            // schema into the reader so compaction physically removes deleted
            // rows (including equality deletes) and evolves schemas cleanly.
            let mut config = SegmentConfig::new(rel_parent, segment_id)
                .with_parquet_path(rel_parquet.to_string())
                .with_delete_files(entry.delete_files.clone());
            if let Some(ds) = &self.data_store {
                config = config.with_data_store(ds.clone());
            }
            let mut reader = HybridReader::new(config, self.store.clone(), &self.root_uri);
            if let Some(schema) = iceberg_schema {
                reader = reader.with_iceberg_schema(schema.clone());
            }

            let read_res: Result<Vec<arrow::record_batch::RecordBatch>> = async {
                let mut stream = reader.stream_all(target_arrow_schema.clone()).await?;
                let mut entry_batches = Vec::new();
                while let Some(batch_res) = stream.next().await {
                    let batch = batch_res?;
                    if batch.num_rows() > 0 {
                        entry_batches.push(batch);
                    }
                }
                Ok(entry_batches)
            }
            .await;

            match read_res {
                Ok(batches) => return Ok(batches),
                Err(err) => {
                    if !is_transient_read_error(&err) || attempt + 1 >= COMPACTION_READ_MAX_ATTEMPTS
                    {
                        return Err(err);
                    }
                    let base_ms = COMPACTION_READ_RETRY_BASE_MS
                        .saturating_mul(1u64 << attempt.min(4))
                        .min(COMPACTION_READ_RETRY_MAX_MS);
                    let jitter_ms = rand::random::<u64>() % (base_ms / 4).max(1);
                    let delay_ms = base_ms
                        .saturating_add(jitter_ms)
                        .min(COMPACTION_READ_RETRY_MAX_MS);
                    tracing::warn!(
                        "Transient error reading compaction input '{}' (attempt {}/{}): {}. Retrying in {} ms.",
                        entry.file_path,
                        attempt + 1,
                        COMPACTION_READ_MAX_ATTEMPTS,
                        err,
                        delay_ms
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                }
            }
        }
        Err(anyhow::anyhow!(
            "compaction read exhausted retries for '{}'",
            entry.file_path
        ))
    }

    async fn compact_bin(
        &self,
        bin: Vec<crate::core::manifest::ManifestEntry>,
        partition_spec: &crate::core::manifest::PartitionSpec,
        iceberg_schema: Option<&crate::core::manifest::Schema>,
        format_version: i32,
    ) -> Result<(Vec<crate::core::manifest::ManifestEntry>, Vec<String>)> {
        if bin.is_empty() {
            return Err(anyhow::anyhow!("Empty bin"));
        }

        // A. Setup Local Temp Environment
        let temp_id = uuid::Uuid::new_v4();
        let temp_dir_path = std::env::temp_dir().join(format!("benodb_compact_{}", temp_id));
        fs::create_dir_all(&temp_dir_path).await?;
        // Embedded readiness gap 3: the staging directory must disappear on
        // every return path, including an injected crash, an error, or a panic
        // unwinding out of this job. A SIGKILL bypasses Drop; the startup
        // sweep (`staging_sweep`) reclaims the directory on the next open.
        let _temp_dir_guard = TempDirGuard::new(&temp_dir_path);
        let temp_dir_str = temp_dir_path
            .to_str()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Temp directory path is not valid UTF-8: {:?}",
                    temp_dir_path
                )
            })?
            .to_string();

        // B. Stream and Accumulate All Batches
        let target_arrow_schema: Option<arrow::datatypes::SchemaRef> =
            iceberg_schema.map(|s| Arc::new(s.to_arrow()));
        let mut all_batches: Vec<arrow::record_batch::RecordBatch> = Vec::new();

        for entry in &bin {
            let rel_parquet =
                crate::core::segment::relativize_against(&self.root_uri, &entry.file_path);
            let segment_id = crate::core::segment::segment_id_from_path(&rel_parquet);
            let rel_parent = match rel_parquet.rfind('/') {
                Some(pos) => &rel_parquet[..pos],
                None => "",
            };

            // Compaction reads all live columns to preserve full data. On
            // Iceberg V3 tables, pass `None` as the projection schema so
            // physical `_row_id` and `_last_updated_sequence_number` columns
            // survive compaction rather than being stripped. Buffer each entry
            // locally and retry transient S3/body errors from scratch so a
            // mid-stream drop never duplicates rows or kills the entire wave.
            let read_schema = if format_version >= 3 {
                None
            } else {
                target_arrow_schema.clone()
            };
            let entry_batches = self
                .read_entry_batches_with_retry(
                    entry,
                    rel_parent,
                    segment_id,
                    &rel_parquet,
                    iceberg_schema,
                    read_schema,
                )
                .await?;
            all_batches.extend(entry_batches);
        }

        // If every row in every segment of this bin was deleted, remove the
        // dead segments without writing empty replacement files.
        let total_rows: usize = all_batches.iter().map(|b| b.num_rows()).sum();
        if all_batches.is_empty() || total_rows == 0 {
            let old_paths: Vec<String> = bin.iter().map(|e| e.file_path.clone()).collect();
            tracing::info!(
                "Compacted bin of {} files had 0 surviving rows; retiring inputs",
                old_paths.len()
            );
            return Ok((Vec::new(), old_paths));
        }

        let preserve_v3_lineage = format_version >= 3
            && all_batches.iter().all(|b| {
                b.schema().index_of("_row_id").is_ok()
                    && b.schema().index_of("_last_updated_sequence_number").is_ok()
            });
        let schema = if preserve_v3_lineage {
            let base_schema = target_arrow_schema.unwrap_or_else(|| all_batches[0].schema());
            let mut fields: Vec<arrow::datatypes::FieldRef> =
                base_schema.fields().iter().cloned().collect();
            if base_schema.index_of("_row_id").is_err() {
                fields.push(Arc::new(arrow::datatypes::Field::new(
                    "_row_id",
                    arrow::datatypes::DataType::Int64,
                    false,
                )));
            }
            if base_schema
                .index_of("_last_updated_sequence_number")
                .is_err()
            {
                fields.push(Arc::new(arrow::datatypes::Field::new(
                    "_last_updated_sequence_number",
                    arrow::datatypes::DataType::Int64,
                    false,
                )));
            }
            let effective_schema = Arc::new(arrow::datatypes::Schema::new(fields));
            let mut aligned = Vec::with_capacity(all_batches.len());
            for b in all_batches {
                let mut cols = Vec::with_capacity(effective_schema.fields().len());
                for f in effective_schema.fields() {
                    if let Ok(idx) = b.schema().index_of(f.name()) {
                        let col = b.column(idx);
                        if col.data_type() == f.data_type() {
                            cols.push(col.clone());
                        } else {
                            cols.push(arrow::compute::cast(col, f.data_type())?);
                        }
                    } else {
                        cols.push(arrow::array::new_null_array(f.data_type(), b.num_rows()));
                    }
                }
                aligned.push(arrow::record_batch::RecordBatch::try_new(
                    effective_schema.clone(),
                    cols,
                )?);
            }
            all_batches = aligned;
            effective_schema
        } else {
            if format_version >= 3 {
                tracing::warn!(
                    "compaction: bin of {} V3 file(s) lacks physical `_row_id`/`_last_updated_sequence_number` on one or more inputs; row lineage will remain metadata-only",
                    bin.len()
                );
            }
            target_arrow_schema.unwrap_or_else(|| all_batches[0].schema())
        };
        let merged_batch = arrow::compute::concat_batches(&schema, &all_batches)?;

        let chunks = partition_spec.partition_batch(&merged_batch)?;
        let mut new_entries = Vec::new();

        for (part_vals, mut chunk_batch) in chunks {
            // APPLY CLUSTERING
            let mut min_clustering_score = None;
            let mut max_clustering_score = None;
            let mut clustering_strategy = None;
            let mut clustering_columns = None;
            let mut normalization_mins = None;
            let mut normalization_maxs = None;

            if let Some(clustering) = &self.options.clustering {
                clustering_strategy = Some(clustering.strategy.clone());
                clustering_columns = Some(clustering.columns.clone());

                if clustering.strategy == "zorder" {
                    tracing::info!(
                        "Applying Z-Order clustering on columns: {:?}",
                        clustering.columns
                    );
                    let (scores, mins, maxs) = crate::core::clustering::compute_zorder_scores(
                        &chunk_batch,
                        &clustering.columns,
                    )?;
                    if !scores.is_empty() {
                        min_clustering_score = Some(scores.value(0));
                        max_clustering_score = Some(scores.value(scores.len() - 1));
                        normalization_mins = Some(mins);
                        normalization_maxs = Some(maxs);
                    }
                    chunk_batch =
                        crate::core::clustering::apply_zorder(&chunk_batch, &clustering.columns)?;
                } else if clustering.strategy == "hilbert" {
                    tracing::info!(
                        "Applying Hilbert clustering on columns: {:?}",
                        clustering.columns
                    );
                    let (scores, mins, maxs) = crate::core::clustering::compute_hilbert_scores(
                        &chunk_batch,
                        &clustering.columns,
                    )?;
                    if !scores.is_empty() {
                        min_clustering_score = Some(scores.value(0));
                        max_clustering_score = Some(scores.value(scores.len() - 1));
                        normalization_mins = Some(mins);
                        normalization_maxs = Some(maxs);
                    }
                    chunk_batch =
                        crate::core::clustering::apply_hilbert(&chunk_batch, &clustering.columns)?;
                }
            }

            let new_segment_id = format!(
                "compacted_{}_{}_{}",
                chrono::Utc::now().format("%Y%m%d%H%M%S"),
                temp_id,
                // `simple()` yields 32 hex chars, so `[..8]` is always in bounds.
                &uuid::Uuid::new_v4().simple().to_string()[..8]
            );

            // Preserve the Hive partition directory. Compaction re-partitions
            // the merged batch, so the output must land under the same
            // `col=value/` prefix the write path uses — otherwise the physical
            // layout silently loses its partitioning.
            let hive_path = partition_spec.partition_to_path(&part_vals);
            let remote_prefix = if hive_path.is_empty() {
                self.base_path.clone()
            } else if self.base_path.is_empty() {
                hive_path.clone()
            } else {
                format!("{}/{}", self.base_path, hive_path)
            };

            // Rebuild indexes for the merged segment: carry the table's index
            // configuration into the writer (compaction must preserve indexes).
            let mut cols_to_index = self.index_columns.clone();
            if self.index_all {
                for f in chunk_batch.schema().fields() {
                    if !cols_to_index.contains(f.name()) {
                        cols_to_index.push(f.name().clone());
                    }
                }
            }
            let remote_parquet_path = if remote_prefix.is_empty() {
                format!("{}.parquet", new_segment_id)
            } else {
                format!(
                    "{}/{}.parquet",
                    remote_prefix.trim_matches('/'),
                    new_segment_id
                )
            };
            let writer_config = SegmentConfig::new(&temp_dir_str, &new_segment_id)
                .with_index_all(self.index_all)
                .with_columns_to_index(cols_to_index.clone())
                .with_partition_values(part_vals.clone())
                // index finishing re-reads the segment parquet by this name
                .with_parquet_path(remote_parquet_path);
            let mut writer = HybridSegmentWriter::new(writer_config)
                .with_index_configs(self.index_configs.clone());
            writer.set_store(self.store.clone());

            writer.write_batch(&chunk_batch)?;

            let mut main_parquet_path = String::new();
            let mut main_parquet_size = 0u64;
            let mut file_checksum = None;

            // Upload the data parquet ONCE, FIRST: index finishing re-reads the
            // segment from the store (the table's flush path likewise uploads
            // data before building indexes). Recording checksum/size/path here
            // avoids uploading the full data parquet a second time below.
            let data_parquet_name = format!("{}.parquet", new_segment_id);
            {
                let local = writer
                    .get_generated_files()
                    .into_iter()
                    .find(|f| f.ends_with(&data_parquet_name));
                if let Some(local) = local {
                    let remote = if remote_prefix.is_empty() {
                        Path::from(data_parquet_name.clone())
                    } else {
                        Path::from(format!("{}/{}", remote_prefix, data_parquet_name))
                    };
                    let content = fs::read(&local).await?;
                    let file_size = content.len() as u64;
                    use sha2::{Digest, Sha256};
                    let mut hasher = Sha256::new();
                    hasher.update(&content);
                    file_checksum = Some(format!("{:x}", hasher.finalize()));

                    put_with_retry(&self.store, &remote, bytes::Bytes::from(content)).await?;
                    main_parquet_path = remote.to_string();
                    main_parquet_size = file_size;
                    metrics::counter!("bdb_compaction_bytes_written").increment(file_size);
                }
            }

            // write_batch writes DATA only: mirror the table's flush path by
            // explicitly building and finishing indexes, otherwise compacted
            // segments silently lose their vector/inverted indexes.
            //
            // Compaction takes the table's shared process-wide build gate so it
            // cannot run more multi-GB builds than the memory budget allows
            // alongside concurrent flushes (see `Table::index_build_gate`).
            if self.index_all || !cols_to_index.is_empty() {
                let _queue_guard = crate::core::table::IndexBuildQueueGuard::new();
                let gate = crate::core::table::new_index_build_gate(&self.root_uri);
                let _permit = gate
                    .acquire_owned()
                    .await
                    .map_err(|e| anyhow::anyhow!("index build gate closed: {e}"))?;
                writer.build_indexes(&chunk_batch, 0)?;
                writer.finish_indexing().await?;
            }

            // C. Upload Remaining Sidecar Artifacts to Object Store
            let generated_files = writer.get_generated_files();

            for local_path in generated_files {
                let file_name = std::path::Path::new(&local_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .ok_or_else(|| {
                        anyhow::anyhow!("Invalid generated file path: {}", local_path)
                    })?;

                // `finish_indexing` already streams `.puffin` directly to `self.store`
                // using `parquet_path`'s partition prefix; only upload files that
                // actually live in this job's `temp_dir`.
                if file_name.ends_with(".puffin") || !local_path.starts_with(&temp_dir_str) {
                    continue;
                }

                let is_data_parquet = file_name == data_parquet_name;
                if is_data_parquet && !main_parquet_path.is_empty() {
                    continue;
                }

                // finish_indexing uploads some artifacts itself (e.g. the BM25
                // inverted sidecars) and removes their local staging copies, so
                // a listed path may already be gone — skip rather than fail.
                let file_size = match fs::metadata(&local_path).await {
                    Ok(m) => m.len(),
                    Err(_) => {
                        tracing::debug!(
                            "compaction: staging file already consumed/uploaded, skipping {}",
                            local_path
                        );
                        continue;
                    }
                };

                let remote_path = if remote_prefix.is_empty() {
                    Path::from(file_name)
                } else {
                    Path::from(format!("{}/{}", remote_prefix, file_name))
                };

                let content = fs::read(&local_path).await?;

                if is_data_parquet {
                    use sha2::{Digest, Sha256};
                    let mut hasher = Sha256::new();
                    hasher.update(&content);
                    file_checksum = Some(format!("{:x}", hasher.finalize()));
                }

                put_with_retry(&self.store, &remote_path, bytes::Bytes::from(content)).await?;

                if is_data_parquet {
                    main_parquet_path = remote_path.to_string();
                    main_parquet_size = file_size;
                    metrics::counter!("bdb_compaction_bytes_written").increment(file_size);
                }
            }

            // Index files: use the segment writer's own classification — it knows
            // the algorithm/blob_type and the base-path convention the reader
            // expects — then map the staging paths to the remote prefix. The
            // previous ad-hoc name parsing mislabelled vector indexes (e.g.
            // `column_name = "hnsw"`, the full `.hnsw.graph` filename, no
            // blob_type), so the reader could not find them and recall collapsed.
            let mut index_files = Vec::new();
            for mut idx in writer.to_manifest_entry().index_files {
                idx.file_path = crate::core::segment::ensure_prefix(
                    remote_prefix.trim_matches('/'),
                    &idx.file_path,
                );
                index_files.push(idx);
            }

            let column_stats = writer.get_stats();
            let first_row_id = if preserve_v3_lineage {
                chunk_batch
                    .column_by_name("_row_id")
                    .and_then(|c| c.as_any().downcast_ref::<arrow::array::Int64Array>())
                    .and_then(arrow::compute::min)
            } else {
                None
            };

            let entry = crate::core::manifest::ManifestEntry {
                file_path: main_parquet_path,
                file_size_bytes: main_parquet_size as i64,
                record_count: chunk_batch.num_rows() as i64,
                partition_values: part_vals.into_iter().collect(),
                index_files,
                file_checksum,
                column_stats,
                clustering_strategy,
                clustering_columns,
                min_clustering_score,
                max_clustering_score,
                normalization_mins,
                normalization_maxs,
                first_row_id,
                ..Default::default()
            };

            new_entries.push(entry);
        }

        // e. Cleanup Local happens when `_temp_dir_guard` drops.

        let mut old_paths = Vec::new();
        for entry in &bin {
            old_paths.push(entry.file_path.clone());
        }

        tracing::info!(
            "Compacted bin of {} files into {} new partitioned segments",
            old_paths.len(),
            new_entries.len()
        );

        Ok((new_entries, old_paths))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    #[tokio::test]
    async fn test_compaction_local_fs() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let uri = format!("file://{}", temp_dir.path().to_str().unwrap());

        let table = crate::Table::new_async(uri.clone()).await?;

        // 1. Write 3 small segments
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

        for i in 0..3 {
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![i]))])?;
            table.write_async(vec![batch]).await?;
            table.commit_async().await?;
        }

        // 2. Setup Compactor options
        let options = CompactionOptions {
            min_file_size_bytes: 1024 * 1024, // catch all
            target_file_size_bytes: 1024 * 1024,
            ..Default::default()
        };

        // 3. Compact
        table.rewrite_data_files_async(Some(options)).await?;

        // 4. Verify Manifest
        let entries = table.get_snapshot_segments().await?;
        assert_eq!(entries.len(), 1, "Should have 1 compacted segment");
        assert_eq!(entries[0].record_count, 3);

        // Cleanup cache
        let cache_key = format!("{}/{}", uri, "");
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&cache_key)
            .await;

        Ok(())
    }

    #[tokio::test]
    async fn test_concurrent_compaction() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let uri = format!("file://{}", temp_dir.path().to_str().unwrap());

        let table = crate::Table::new_async(uri.clone()).await?;

        // 1. Write many segments
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

        let num_segments = 10;
        for i in 0..num_segments {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![i; 10]))],
            )?;
            table.write_async(vec![batch]).await?;
            table.commit_async().await?;
        }

        // 2. Configure Compactor (small target to ensure multiple bins)
        let options = CompactionOptions {
            target_file_size_bytes: 100, // VERY small target
            min_file_size_bytes: 1024 * 1024,
            max_concurrent_bins: 4,
            ..Default::default()
        };

        // 3. Execution
        table.rewrite_data_files_async(Some(options)).await?;

        // 4. Verify
        let entries = table.get_snapshot_segments().await?;
        assert!(entries.len() > 1, "Should have created multiple segments");
        let total_count: i64 = entries.iter().map(|e| e.record_count).sum();
        assert_eq!(total_count, (num_segments * 10) as i64);

        // Cleanup cache
        let cache_key = format!("{}/{}", uri, "");
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&cache_key)
            .await;

        Ok(())
    }

    #[tokio::test]
    async fn test_vacuum_old_versions() -> Result<()> {
        // This test asserts that vacuum reaps unreferenced data files. The
        // GC-vs-writer grace period (default 60s) would protect the just-written
        // files, so disable it for the test. This is the only vacuum test in the
        // lib, so the process-global env var is safe here.
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("BDB_VACUUM_MIN_FILE_AGE_SECS", "0") };

        let temp_dir = tempfile::tempdir()?;
        let uri = format!("file://{}", temp_dir.path().to_str().unwrap());
        let table = crate::Table::new_async(uri.clone()).await?;

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

        // 1. Write and commit 3 times (Creating v1, v2, v3)
        for i in 0..3 {
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![i]))])?;
            table.write_async(vec![batch]).await?;
            table.commit_async().await?;
        }

        let (_, v3) = table.get_snapshot_segments_with_version().await?;
        assert_eq!(v3, 3);

        // 2. Compact (Creates v4)
        // Ensure compaction happens by setting small target
        let options = CompactionOptions {
            target_file_size_bytes: 1024 * 1024,
            min_file_size_bytes: 1024 * 1024,
            ..Default::default()
        };
        table.rewrite_data_files_async(Some(options)).await?;

        let (_, v4) = table.get_snapshot_segments_with_version().await?;
        assert_eq!(v4, 4);

        // Check entries using get_snapshot_segments which loads from manifest lists
        let entries_v4 = table.get_snapshot_segments().await?;
        assert_eq!(entries_v4.len(), 1, "Should have 1 compacted segment");

        // 3. Vacuum keeping only the last version (v4)
        // This should delete:
        // - Manifests v1, v2, v3
        // - The 3 original data files (since they are ONLY in v1-v3)
        let deleted = table.vacuum_async(1).await?;
        tracing::info!("Vacuum deleted {} files", deleted);

        // We expect at least 3 data files + 3 manifest files = 6 files deleted
        assert!(deleted >= 6);

        // 4. Verify we can still read the table (v4)
        let entries = table.get_snapshot_segments().await?;
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].record_count, 3);

        // Cleanup cache
        let cache_key = format!("{}/{}", uri, "");
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&cache_key)
            .await;

        Ok(())
    }

    #[tokio::test]
    async fn test_zorder_clustering() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let uri = format!("file://{}", temp_dir.path().to_str().unwrap());
        let table = crate::Table::new_async(uri.clone()).await?;

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, false),
        ]));

        // Write data that is NOT in Z-order
        let x = Int32Array::from(vec![1, 0, 1, 0]);
        let y = Int32Array::from(vec![1, 1, 0, 0]);
        // Z-Order (x,y) coordinates:
        // (0,0): x=0, y=0. Normalized to bits.
        // Interleave bit 0 of x, then bit 0 of y (assuming 1 bit for simplicity in mental model)
        // (0,0) -> 00 (0)
        // (0,1) -> 01 (1)
        // (1,0) -> 10 (2)
        // (1,1) -> 11 (3)
        // Sorted: (0,0), (0,1), (1,0), (1,1)
        // x: [0, 0, 1, 1], y: [0, 1, 0, 1]

        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(x), Arc::new(y)])?;
        table.write_async(vec![batch]).await?;
        table.commit_async().await?;

        let options = CompactionOptions {
            target_file_size_bytes: 1024 * 1024,
            min_file_size_bytes: 1024 * 1024,
            clustering: Some(ClusteringOptions {
                columns: vec!["x".to_string(), "y".to_string()],
                strategy: "zorder".to_string(),
            }),
            ..Default::default()
        };

        table.rewrite_data_files_async(Some(options)).await?;

        // Read back and verify order
        let results = table.read_async(None, None, None).await?;
        for batch in results {
            let rx = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let ry = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();

            assert_eq!(rx.value(0), 0);
            assert_eq!(ry.value(0), 0);
            assert_eq!(rx.value(1), 0);
            assert_eq!(ry.value(1), 1);
            assert_eq!(rx.value(2), 1);
            assert_eq!(ry.value(2), 0);
            assert_eq!(rx.value(3), 1);
            assert_eq!(ry.value(3), 1);
        }

        // Cleanup cache
        let cache_key = format!("{}/{}", uri, "");
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&cache_key)
            .await;

        Ok(())
    }

    #[tokio::test]
    async fn test_hilbert_clustering() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let uri = format!("file://{}", temp_dir.path().to_str().unwrap());
        let table = crate::Table::new_async(uri.clone()).await?;

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, false),
        ]));

        // Write data in a way that Hilbert should reorganize
        // Let's use 4 points in a square
        let x = Int32Array::from(vec![1, 0, 1, 0]);
        let y = Int32Array::from(vec![1, 1, 0, 0]);

        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(x), Arc::new(y)])?;
        table.write_async(vec![batch]).await?;
        table.commit_async().await?;

        let options = CompactionOptions {
            target_file_size_bytes: 1024 * 1024,
            min_file_size_bytes: 1024 * 1024,
            clustering: Some(ClusteringOptions {
                columns: vec!["x".to_string(), "y".to_string()],
                strategy: "hilbert".to_string(),
            }),
            ..Default::default()
        };

        table.rewrite_data_files_async(Some(options)).await?;

        // Read back and verify order
        let results = table.read_async(None, None, None).await?;
        for batch in results {
            let rx = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let ry = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();

            // For our implementation of Hilbert (Gray-code interleaving), the order for 2x2 is:
            // (0,0) -> 0
            // (1,0) -> 1
            // (1,1) -> 2
            // (0,1) -> 3
            assert_eq!(rx.value(0), 0);
            assert_eq!(ry.value(0), 0);
            assert_eq!(rx.value(1), 1);
            assert_eq!(ry.value(1), 0);
            assert_eq!(rx.value(2), 1);
            assert_eq!(ry.value(2), 1);
            assert_eq!(rx.value(3), 0);
            assert_eq!(ry.value(3), 1);
        }

        // Cleanup cache
        let cache_key = format!("{}/{}", uri, "");
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&cache_key)
            .await;

        Ok(())
    }

    #[test]
    fn compaction_candidate_respects_min_delete_files_threshold() {
        let make_entry = |size: i64, n_deletes: usize| {
            let delete_files = (0..n_deletes)
                .map(|i| crate::core::manifest::DeleteFile {
                    file_path: format!("del-pos-{i}-2.parquet"),
                    content: crate::core::manifest::DeleteContent::Position,
                    record_count: 1,
                    file_size_bytes: 64,
                    partition_values: std::collections::HashMap::new(),
                    sequence_number: None,
                })
                .collect();
            crate::core::manifest::ManifestEntry {
                file_path: "seg.parquet".to_string(),
                file_size_bytes: size,
                delete_files,
                ..Default::default()
            }
        };

        let opts = CompactionOptions {
            min_file_size_bytes: 1000,
            min_delete_files: 4,
            ..Default::default()
        };
        assert!(!is_compaction_candidate(&make_entry(2000, 3), &opts));
        assert!(is_compaction_candidate(&make_entry(2000, 4), &opts));
        assert!(is_compaction_candidate(&make_entry(500, 0), &opts));

        let size_only = CompactionOptions {
            min_file_size_bytes: 1000,
            min_delete_files: 0,
            ..Default::default()
        };
        assert!(!is_compaction_candidate(&make_entry(2000, 100), &size_only));
    }

    #[tokio::test]
    async fn compacts_segment_exceeding_min_delete_files_even_when_large() -> Result<()> {
        use arrow::array::Int32Array;
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let uri = format!("file://{}", dir.path().to_str().unwrap());

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("val", DataType::Int32, false),
        ]));
        // Explicitly create a V2 table so two separate delete commits emit
        // two uncoalesced Parquet position-delete files (V3 coalesces to 1 DV).
        let store = crate::core::storage::create_object_store(&uri)?;
        let mm = crate::core::manifest::ManifestManager::new(store.clone(), "", &uri);
        let manifest_schema = crate::core::manifest::Schema::from_arrow(&schema, 1);
        let mut genesis = crate::core::manifest::Manifest::new_with_schema(
            1,
            vec![],
            None,
            vec![manifest_schema.clone()],
            1,
        );
        genesis.format_version = 2;
        mm.commit_manifest(genesis).await?;
        let mut meta = crate::core::metadata::TableMetadata::new(
            2,
            uuid::Uuid::new_v4().to_string(),
            uri.clone(),
            manifest_schema,
            crate::core::manifest::PartitionSpec::default(),
            crate::core::manifest::SortOrder::default(),
        );
        meta.save_to_store(store.as_ref(), 1).await?;
        let table = crate::core::table::TableBuilder::new(uri.clone())
            .with_index_all(false)
            .build_async()
            .await?;

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
            ],
        )?;
        table.write_async(vec![batch]).await?;
        table.commit_async().await?;

        // Produce 2 separate MoR position-delete files on the single segment.
        table.delete_async("id = 1").await?;
        table.delete_async("id = 2").await?;

        let before = table.get_snapshot_segments().await?;
        assert_eq!(before.len(), 1);
        assert!(
            before[0].delete_files.len() >= 2,
            "expected at least 2 delete files before compaction, got {}",
            before[0].delete_files.len()
        );

        // min_file_size_bytes = 0 disables size-based selection, so only
        // min_delete_files can trigger compaction here.
        let options = CompactionOptions {
            target_file_size_bytes: 1024 * 1024,
            min_file_size_bytes: 0,
            min_delete_files: 2,
            ..Default::default()
        };
        table.rewrite_data_files_async(Some(options)).await?;

        let after = table.get_snapshot_segments().await?;
        assert_eq!(after.len(), 1);
        assert!(
            after[0].delete_files.is_empty(),
            "compaction must fold attached delete files into the replacement segment"
        );

        let rows = table.read_async(None, None, None).await?;
        let mut ids = Vec::new();
        for b in rows {
            let col = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            for i in 0..col.len() {
                ids.push(col.value(i));
            }
        }
        ids.sort();
        assert_eq!(ids, vec![3, 4]);

        let cache_key = format!("{}/{}", uri, "");
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&cache_key)
            .await;

        Ok(())
    }

    #[tokio::test]
    async fn prunes_retired_position_delete_and_keeps_shared_position_delete() -> Result<()> {
        use arrow::array::{Int64Array, StringArray};
        use std::sync::Arc;
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let uri = format!("file://{}", dir.path().to_str().unwrap());
        let store = crate::core::storage::create_object_store(&uri)?;
        let manager = ManifestManager::new(store.clone(), "", &uri);
        let del_writer = crate::core::iceberg::iceberg_delete::IcebergDeleteWriter::new(
            uri.clone(),
            2,
            store.clone(),
        );

        let only_a = del_writer
            .write_position_delete(
                None,
                &StringArray::from(vec![format!("{uri}/seg_a.parquet")]),
                &Int64Array::from(vec![0]),
            )
            .await?;
        let shared_ab = del_writer
            .write_position_delete(
                None,
                &StringArray::from(vec![
                    format!("{uri}/seg_a.parquet"),
                    format!("{uri}/seg_b.parquet"),
                ]),
                &Int64Array::from(vec![1, 2]),
            )
            .await?;

        let mut seg_a = crate::core::manifest::ManifestEntry {
            file_path: "seg_a.parquet".to_string(),
            record_count: 10,
            file_size_bytes: 1024,
            ..Default::default()
        };
        seg_a.delete_files.push(only_a.clone());
        seg_a.delete_files.push(shared_ab.clone());
        let seg_b = crate::core::manifest::ManifestEntry {
            file_path: "seg_b.parquet".to_string(),
            record_count: 10,
            file_size_bytes: 1024,
            ..Default::default()
        };
        manager
            .commit(
                &[seg_a, seg_b],
                &[],
                crate::core::manifest::CommitMetadata::default(),
            )
            .await?;

        // Retire seg_a only: only_a must be pruned, shared_ab must remain.
        let seg_a_new = crate::core::manifest::ManifestEntry {
            file_path: "compacted_a.parquet".to_string(),
            record_count: 8,
            file_size_bytes: 1024,
            ..Default::default()
        };
        manager
            .commit(
                &[seg_a_new],
                &["seg_a.parquet".to_string()],
                crate::core::manifest::CommitMetadata::default(),
            )
            .await?;

        let (m1, _, _) = manager.load_latest_full().await?;
        let paths1: Vec<&str> = m1
            .delete_files
            .iter()
            .map(|d| d.file_path.as_str())
            .collect();
        assert_eq!(paths1.len(), 1, "expected only shared_ab, got {paths1:?}");
        assert!(paths1[0].ends_with(shared_ab.file_path.rsplit('/').next().unwrap_or("")));

        // Retire seg_b as well: shared_ab must now be pruned too.
        let seg_b_new = crate::core::manifest::ManifestEntry {
            file_path: "compacted_b.parquet".to_string(),
            record_count: 9,
            file_size_bytes: 1024,
            ..Default::default()
        };
        manager
            .commit(
                &[seg_b_new],
                &["seg_b.parquet".to_string()],
                crate::core::manifest::CommitMetadata::default(),
            )
            .await?;

        let (m2, _, _) = manager.load_latest_full().await?;
        assert!(
            m2.delete_files.is_empty(),
            "expected all obsolete position-delete files pruned, got {:?}",
            m2.delete_files
        );

        let _ = Arc::strong_count(&store);
        Ok(())
    }

    #[derive(Debug, Default)]
    struct ScriptedPutStore {
        inner: object_store::memory::InMemory,
        failures: parking_lot::Mutex<std::collections::VecDeque<object_store::Error>>,
        put_counts: parking_lot::Mutex<HashMap<String, usize>>,
    }

    impl std::fmt::Display for ScriptedPutStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ScriptedPutStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ScriptedPutStore {
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            *self
                .put_counts
                .lock()
                .entry(location.to_string())
                .or_insert(0) += 1;
            if let Some(err) = self.failures.lock().pop_front() {
                return Err(err);
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
    }

    #[tokio::test]
    async fn put_with_retry_recovers_from_transient_errors() -> Result<()> {
        let store = Arc::new(ScriptedPutStore::default());
        store
            .failures
            .lock()
            .push_back(object_store::Error::Generic {
                store: "ScriptedPutStore",
                source: Box::new(std::io::Error::other("HTTP error: error sending request")),
            });
        store
            .failures
            .lock()
            .push_back(object_store::Error::Generic {
                store: "ScriptedPutStore",
                source: Box::new(std::io::Error::other("503 Service Unavailable")),
            });
        let dyn_store: Arc<dyn ObjectStore> = store.clone();
        let path = Path::from("compacted_retry.parquet");

        put_with_retry(
            &dyn_store,
            &path,
            bytes::Bytes::from_static(b"parquet-data"),
        )
        .await?;

        assert_eq!(store.put_counts.lock().get(path.as_ref()).copied(), Some(3));
        let got = dyn_store.get(&path).await?.bytes().await?;
        assert_eq!(&got[..], b"parquet-data");
        Ok(())
    }

    #[tokio::test]
    async fn put_with_retry_fails_immediately_on_definitive_error() {
        let store = Arc::new(ScriptedPutStore::default());
        store
            .failures
            .lock()
            .push_back(object_store::Error::Precondition {
                path: "compacted_precond.parquet".to_string(),
                source: Box::new(std::io::Error::other("precondition failed")),
            });
        let dyn_store: Arc<dyn ObjectStore> = store.clone();
        let path = Path::from("compacted_precond.parquet");

        let res = put_with_retry(&dyn_store, &path, bytes::Bytes::from_static(b"x")).await;
        assert!(res.is_err());
        assert_eq!(store.put_counts.lock().get(path.as_ref()).copied(), Some(1));
    }

    #[tokio::test]
    async fn compact_bin_uploads_data_parquet_only_once() -> Result<()> {
        let store = Arc::new(ScriptedPutStore::default());
        let dyn_store: Arc<dyn ObjectStore> = store.clone();
        let uri = "memory:///compact_single_upload";
        let manager = ManifestManager::new(dyn_store.clone(), "", uri);
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let manifest_schema = crate::core::manifest::Schema::from_arrow(&schema, 1);

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )?;
        let dir = tempfile::tempdir()?;
        let seg_cfg = SegmentConfig::new(dir.path().to_str().unwrap(), "seg_src")
            .with_parquet_path("seg_src.parquet".to_string());
        let mut writer = HybridSegmentWriter::new(seg_cfg);
        writer.set_store(dyn_store.clone());
        writer.write_batch(&batch)?;
        let src_entry = writer.to_manifest_entry();
        let local_src = dir.path().join("seg_src.parquet");
        dyn_store
            .put(
                &Path::from("seg_src.parquet"),
                fs::read(&local_src).await?.into(),
            )
            .await?;
        store.put_counts.lock().clear();

        let compactor = Compactor {
            store: dyn_store.clone(),
            data_store: None,
            manifest: manager,
            options: CompactionOptions::default(),
            base_path: String::new(),
            root_uri: uri.to_string(),
            index_all: false,
            index_columns: Vec::new(),
            index_configs: HashMap::new(),
        };
        let (new_entries, _) = compactor
            .compact_bin(
                vec![src_entry],
                &crate::core::manifest::PartitionSpec::default(),
                Some(&manifest_schema),
                3,
            )
            .await?;
        assert_eq!(new_entries.len(), 1);
        let out_path = &new_entries[0].file_path;
        assert_eq!(
            store.put_counts.lock().get(out_path).copied(),
            Some(1),
            "compacted data parquet should be uploaded exactly once, counts={:?}",
            *store.put_counts.lock()
        );
        Ok(())
    }

    #[tokio::test]
    async fn rewrite_data_files_commits_waves_incrementally() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let uri = format!("file://{}", dir.path().to_str().unwrap());
        let table = crate::Table::new_async(uri.clone()).await?;
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

        for i in 0..3 {
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![i]))])?;
            table.write_async(vec![batch]).await?;
            table.commit_async().await?;
        }
        let (_, v_before) = table.get_snapshot_segments_with_version().await?;
        assert_eq!(v_before, 3);

        // target_file_size_bytes=1 forces 3 single-file bins; max_concurrent_bins=1
        // forces 3 sequential waves -> 3 incremental manifest commits (v3 -> v6).
        let options = CompactionOptions {
            target_file_size_bytes: 1,
            min_file_size_bytes: 1024 * 1024,
            max_concurrent_bins: 1,
            ..Default::default()
        };
        table.rewrite_data_files_async(Some(options)).await?;

        let (_, v_after) = table.get_snapshot_segments_with_version().await?;
        assert_eq!(
            v_after,
            v_before + 3,
            "expected one incremental commit per compaction wave"
        );
        let entries = table.get_snapshot_segments().await?;
        assert_eq!(entries.len(), 3);
        let total_rows: i64 = entries.iter().map(|e| e.record_count).sum();
        assert_eq!(total_rows, 3);

        let cache_key = format!("{}/{}", uri, "");
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&cache_key)
            .await;
        Ok(())
    }

    #[test]
    fn is_transient_read_error_classifies_transport_vs_definitive() {
        let transient_os = anyhow::Error::new(object_store::Error::Generic {
            store: "S3",
            source: Box::new(std::io::Error::other(
                "HTTP error: request or response body error",
            )),
        });
        assert!(is_transient_read_error(&transient_os));

        let transient_msg = anyhow::anyhow!("External: Generic S3 error: connection reset");
        assert!(is_transient_read_error(&transient_msg));

        let not_found = anyhow::Error::new(object_store::Error::NotFound {
            path: "seg.parquet".to_string(),
            source: Box::new(std::io::Error::other("missing")),
        });
        assert!(!is_transient_read_error(&not_found));

        let precond = anyhow::Error::new(object_store::Error::Precondition {
            path: "seg.parquet".to_string(),
            source: Box::new(std::io::Error::other("etag mismatch")),
        });
        assert!(!is_transient_read_error(&precond));

        let schema_err = anyhow::anyhow!("Invalid Parquet file: corrupted footer");
        assert!(!is_transient_read_error(&schema_err));
    }

    #[derive(Debug, Default)]
    struct FlakyGetStore {
        inner: object_store::memory::InMemory,
        get_failures: parking_lot::Mutex<std::collections::VecDeque<object_store::Error>>,
        get_calls: std::sync::atomic::AtomicUsize,
    }

    impl std::fmt::Display for FlakyGetStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FlakyGetStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for FlakyGetStore {
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.get_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Some(err) = self.get_failures.lock().pop_front() {
                return Err(err);
            }
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
    }

    #[tokio::test]
    async fn read_entry_batches_retries_transient_error_without_duplicating_rows() -> Result<()> {
        let store = Arc::new(FlakyGetStore::default());
        let dyn_store: Arc<dyn ObjectStore> = store.clone();
        let uri = "memory:///compact_read_retry";
        let manager = ManifestManager::new(dyn_store.clone(), "", uri);
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let manifest_schema = crate::core::manifest::Schema::from_arrow(&schema, 1);

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![10, 20, 30]))],
        )?;
        let dir = tempfile::tempdir()?;
        let seg_cfg = SegmentConfig::new(dir.path().to_str().unwrap(), "seg_flaky")
            .with_parquet_path("seg_flaky.parquet".to_string());
        let mut writer = HybridSegmentWriter::new(seg_cfg);
        writer.set_store(dyn_store.clone());
        writer.write_batch(&batch)?;
        let entry = writer.to_manifest_entry();
        let local_src = dir.path().join("seg_flaky.parquet");
        dyn_store
            .put(
                &Path::from("seg_flaky.parquet"),
                fs::read(&local_src).await?.into(),
            )
            .await?;

        store
            .get_failures
            .lock()
            .push_back(object_store::Error::Generic {
                store: "FlakyGetStore",
                source: Box::new(std::io::Error::other(
                    "HTTP error: request or response body error",
                )),
            });

        let compactor = Compactor {
            store: dyn_store,
            data_store: None,
            manifest: manager,
            options: CompactionOptions::default(),
            base_path: String::new(),
            root_uri: uri.to_string(),
            index_all: false,
            index_columns: Vec::new(),
            index_configs: HashMap::new(),
        };
        let batches = compactor
            .read_entry_batches_with_retry(
                &entry,
                "",
                "seg_flaky",
                "seg_flaky.parquet",
                Some(&manifest_schema),
                Some(schema),
            )
            .await?;

        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 3, "retry must not duplicate or drop rows");
        assert!(
            store.get_calls.load(std::sync::atomic::Ordering::SeqCst) >= 2,
            "expected at least one retry after transient get failure"
        );
        Ok(())
    }
}
