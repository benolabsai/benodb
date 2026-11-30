// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Native ingest orchestrator (A4): plan → bounded parallel execute → OCC commit.
//!
//! Cluster-free bulk ingest that runs entirely inside the engine. A parquet
//! input set is planned into row-range work units; a bounded pool of workers
//! streams each unit into a *private* segment builder (segments are already
//! independent), builds its indexes, and the coordinator commits completed
//! segments through the existing OCC manifest CAS. Completed units are recorded
//! in a sidecar so an interrupted multi-TB load resumes at the unit boundary.

use anyhow::{Context, Result};
use arrow::record_batch::RecordBatch;
use futures::stream::{self, StreamExt};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use crate::core::manifest::{CommitMetadata, ManifestEntry, ManifestManager};
use crate::core::segment::HybridSegmentWriter;
use crate::core::table::coordinator::{
    ClaimOutcome, ObjectStoreCoordinator, WorkCoordinator, WorkUnit,
};
use crate::core::table::state::ColumnIndexConfig;
use crate::core::table::Table;
use crate::SegmentConfig;

/// Sidecar (relative to the table root) recording completed work units.
const INGEST_STATE_PATH: &str = "_ingest_state.json";

/// Options for [`Table::ingest_async`].
#[derive(Debug, Clone)]
pub struct IngestOptions {
    /// Rows per work unit (one segment). Size from a memory budget: the demo
    /// measured ~4.5 GB per million 384-d vectors including allocator churn.
    pub chunk_rows: usize,
    /// Maximum work units in flight (bounded worker pool).
    pub parallelism: usize,
    /// Build indexes for every column (otherwise only configured columns).
    pub index_all: bool,
    /// Skip work units already recorded as complete in the resume sidecar.
    pub resume: bool,
    /// Run `rewrite_data_files` after the ingest so segment/manifest counts stay
    /// bounded at TB scale (chunked loads create many small segments by design).
    pub compact_after: bool,
    /// Return freed heap pages to the OS after a committed unit once RSS exceeds
    /// this budget. `None` falls back to `BDB_INGEST_MEMORY_BUDGET_GB`, then to
    /// the memory-derived default. See [`crate::core::memory`].
    pub memory_budget_bytes: Option<u64>,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            chunk_rows: 1_000_000,
            parallelism: 4,
            index_all: false,
            resume: true,
            compact_after: false,
            memory_budget_bytes: None,
        }
    }
}

/// Result of an ingest run.
#[derive(Debug, Clone, Default)]
pub struct IngestReport {
    /// Total work units planned.
    pub units_total: usize,
    /// Units skipped because the resume sidecar already recorded them.
    pub units_skipped: usize,
    /// Units committed in this run.
    pub units_committed: usize,
    /// Rows committed in this run.
    pub rows_ingested: usize,
    /// Committed segment file paths.
    pub segments: Vec<String>,
}

/// Row count of a parquet file (from its footer metadata).
fn parquet_row_count(path: &str) -> Result<usize> {
    let file = std::fs::File::open(path).with_context(|| format!("open parquet {}", path))?;
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)?;
    Ok(builder.metadata().file_metadata().num_rows() as usize)
}

/// Read rows `[start, end)` from a parquet file into a single `RecordBatch`.
fn read_parquet_range(path: &str, start: usize, end: usize) -> Result<RecordBatch> {
    let file = std::fs::File::open(path).with_context(|| format!("open parquet {}", path))?;
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)?
        .with_offset(start)
        .with_limit(end.saturating_sub(start));
    let schema = builder.schema().clone();
    let reader = builder.build()?;
    let mut batches = Vec::new();
    for b in reader {
        batches.push(b?);
    }
    if batches.is_empty() {
        return Ok(RecordBatch::new_empty(schema));
    }
    Ok(arrow::compute::concat_batches(&schema, &batches)?)
}

/// Input file format, detected from the path extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestFormat {
    Parquet,
    Csv,
    Json,
    Ipc,
}

impl IngestFormat {
    /// Detect the format from a path's extension (case-insensitive).
    pub fn from_path(path: &str) -> Option<Self> {
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".parquet") {
            Some(Self::Parquet)
        } else if lower.ends_with(".csv") {
            Some(Self::Csv)
        } else if lower.ends_with(".json")
            || lower.ends_with(".ndjson")
            || lower.ends_with(".jsonl")
        {
            Some(Self::Json)
        } else if lower.ends_with(".arrow")
            || lower.ends_with(".ipc")
            || lower.ends_with(".feather")
        {
            Some(Self::Ipc)
        } else {
            None
        }
    }

    /// Only parquet supports random-access row ranges; the others are streamed
    /// whole-file (one work unit per file).
    pub fn is_random_access(&self) -> bool {
        matches!(self, Self::Parquet)
    }
}

/// Read a whole CSV file into a single `RecordBatch` (schema inferred from the
/// header + a sample of rows).
fn read_csv(path: &str) -> Result<RecordBatch> {
    use arrow::csv::reader::Format;
    let file = std::fs::File::open(path).with_context(|| format!("open csv {}", path))?;
    let (schema, _) = Format::default()
        .with_header(true)
        .infer_schema(file, Some(100))?;
    let schema = std::sync::Arc::new(schema);
    let file = std::fs::File::open(path)?;
    let reader = arrow::csv::ReaderBuilder::new(schema.clone())
        .with_header(true)
        .build(file)?;
    let mut batches = Vec::new();
    for b in reader {
        batches.push(b?);
    }
    if batches.is_empty() {
        return Ok(RecordBatch::new_empty(schema));
    }
    Ok(arrow::compute::concat_batches(&schema, &batches)?)
}

/// Read a whole NDJSON / JSON-array file into a single `RecordBatch`.
fn read_json(path: &str) -> Result<RecordBatch> {
    use std::io::BufReader;
    let file = std::fs::File::open(path).with_context(|| format!("open json {}", path))?;
    let (schema, _) = arrow::json::reader::infer_json_schema(BufReader::new(file), Some(100))?;
    let schema = std::sync::Arc::new(schema);
    let file = std::fs::File::open(path)?;
    let reader = arrow::json::ReaderBuilder::new(schema.clone()).build(BufReader::new(file))?;
    let mut batches = Vec::new();
    for b in reader {
        batches.push(b?);
    }
    if batches.is_empty() {
        return Ok(RecordBatch::new_empty(schema));
    }
    Ok(arrow::compute::concat_batches(&schema, &batches)?)
}

/// Read a whole Arrow IPC / Feather file into a single `RecordBatch`.
fn read_ipc(path: &str) -> Result<RecordBatch> {
    let file = std::fs::File::open(path).with_context(|| format!("open ipc {}", path))?;
    let reader = arrow::ipc::reader::FileReader::try_new(file, None)?;
    let schema = reader.schema();
    let mut batches = Vec::new();
    for b in reader {
        batches.push(b?);
    }
    if batches.is_empty() {
        return Ok(RecordBatch::new_empty(schema));
    }
    Ok(arrow::compute::concat_batches(&schema, &batches)?)
}

/// Read a work unit's rows, dispatching on the detected format.
/// Read a row range on the blocking pool.
///
/// `read_range` parses Parquet/CSV/JSON/IPC synchronously; a large range can
/// hold a Tokio worker for hundreds of milliseconds, starving query tasks on a
/// small runtime. Dispatch it to `spawn_blocking` with owned inputs so the
/// async worker is released immediately.
async fn read_range_async(path: String, start: usize, end: usize) -> Result<RecordBatch> {
    tokio::task::spawn_blocking(move || read_range(&path, start, end))
        .await
        .map_err(|e| anyhow::anyhow!("ingest read task failed: {e}"))?
}

fn read_range(path: &str, start: usize, end: usize) -> Result<RecordBatch> {
    match IngestFormat::from_path(path) {
        Some(IngestFormat::Parquet) => read_parquet_range(path, start, end),
        Some(IngestFormat::Csv) => read_csv(path),
        Some(IngestFormat::Json) => read_json(path),
        Some(IngestFormat::Ipc) => read_ipc(path),
        None => anyhow::bail!(
            "Unsupported input format for '{}' (expected .parquet/.csv/.json/.ndjson/.arrow/.ipc)",
            path
        ),
    }
}

impl Table {
    /// Plan a bulk ingest of parquet `paths` into `(path, row_start, row_end)`
    /// work units of at most `chunk_rows` rows each.
    pub fn plan_ingest(
        &self,
        paths: &[String],
        chunk_rows: usize,
    ) -> Result<Vec<(String, usize, usize)>> {
        let chunk = chunk_rows.max(1);
        let mut units = Vec::new();
        for p in paths {
            let fmt = IngestFormat::from_path(p).ok_or_else(|| {
                anyhow::anyhow!(
                    "Unsupported input format for '{}' (expected .parquet/.csv/.json/.ndjson/.arrow/.ipc)",
                    p
                )
            })?;
            if fmt.is_random_access() {
                // Parquet: split into row-range units (parallel-friendly).
                let n = parquet_row_count(p)?;
                let mut s = 0usize;
                while s < n {
                    let e = (s + chunk).min(n);
                    units.push((p.clone(), s, e));
                    s = e;
                }
            } else {
                // Streaming formats (CSV/JSON/IPC): one unit per file.
                units.push((p.clone(), 0, 0));
            }
        }
        Ok(units)
    }

    /// Native bulk ingest: plan → bounded parallel execute → OCC commit.
    ///
    /// Each work unit is read, written to a private segment (with its indexes
    /// built), and committed independently via the manifest CAS. Completed units
    /// are recorded in a sidecar so a re-run resumes at the unit boundary.
    pub async fn ingest_async(
        &self,
        paths: &[String],
        options: IngestOptions,
    ) -> Result<IngestReport> {
        let planned = self.plan_ingest(paths, options.chunk_rows)?;
        let report = self.ingest_units_async(planned, &options).await?;
        if options.compact_after {
            self.compact_after_ingest_async().await?;
        }
        Ok(report)
    }

    /// Post-ingest compaction pass when `compact_after` is set.
    ///
    /// 1. Rewrites and bin-packs data files to target size (512 MiB).
    /// 2. Compacts index sidecars across all vector columns.
    /// 3. If a table-level cluster index exists on a vector column, rebuilds it
    ///    so that newly ingested delta rows are reorganized into the Voronoi base tier.
    pub async fn compact_after_ingest_async(&self) -> Result<()> {
        // 1. Check existing cluster indexes and their cluster counts prior to data file rewrite
        let manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let existing_cluster_indexes: Vec<(String, usize)> =
            match manager.load_latest_direct().await {
                Ok((manifest, _)) => manifest
                    .table_indexes
                    .into_iter()
                    .filter(|idx| idx.index_category == "vector")
                    .map(|idx| {
                        (
                            idx.column_name,
                            if idx.cluster_count > 0 {
                                idx.cluster_count
                            } else {
                                1024
                            },
                        )
                    })
                    .collect(),
                Err(_) => Vec::new(),
            };

        // 2. Binpack data files
        self.rewrite_data_files_async(None).await?;

        // 3. Consolidate per segment sidecars into a table level artifact for
        //    every vector column that did not already carry one. A column that
        //    had an artifact is rebuilt in step 4 with its own cluster count, so
        //    skipping it here avoids building the same column twice.
        for col in self.vector_columns() {
            if existing_cluster_indexes.iter().any(|(c, _)| c == &col) {
                continue;
            }
            let _ = self.compact_indexes_async(&col, None).await;
        }

        // 4. Rebuild table-level cluster index for vector columns that had one,
        //    reorganizing base + delta into refreshed Voronoi clusters.
        for (col, k) in existing_cluster_indexes {
            let _ = self.rebuild_cluster_index(col, k, 16, 100).await;
        }

        Ok(())
    }

    /// Ingest a single explicit row range — the serverless thin-runner entry
    /// point (`bdb ingest --range …`). Each runner commits independently via CAS.
    pub async fn ingest_range_async(
        &self,
        path: &str,
        row_start: usize,
        row_end: usize,
        options: IngestOptions,
    ) -> Result<IngestReport> {
        let report = self
            .ingest_units_async(vec![(path.to_string(), row_start, row_end)], &options)
            .await?;
        if options.compact_after {
            self.compact_after_ingest_async().await?;
        }
        Ok(report)
    }

    /// Build the default (object-store lease) coordinator for `paths`.
    ///
    /// Multi-machine mode: run this on N machines with the same `paths`; each
    /// claims a disjoint share of the units through the shared lease store.
    pub fn object_store_coordinator(
        &self,
        paths: &[String],
        chunk_rows: usize,
        ttl: Duration,
    ) -> Result<Arc<dyn WorkCoordinator>> {
        let units: Vec<WorkUnit> = self
            .plan_ingest(paths, chunk_rows)?
            .into_iter()
            .map(|(p, s, e)| WorkUnit::new(p, s, e))
            .collect();
        Ok(Arc::new(ObjectStoreCoordinator::new(
            self.store.clone(),
            units,
            ttl,
        )))
    }

    /// Multi-machine ingest: claim units from a shared [`WorkCoordinator`].
    ///
    /// Unlike [`Table::ingest_async`], the unit list is not fixed up front — each
    /// round claims up to `parallelism` unleased units, builds them in parallel,
    /// and commits them serially through the OCC CAS. A unit whose build fails is
    /// released (not completed) so another node can retry it.
    pub async fn ingest_coordinated_async(
        &self,
        options: IngestOptions,
        coordinator: Arc<dyn WorkCoordinator>,
    ) -> Result<IngestReport> {
        let report = self
            .ingest_coordinated_units_async(&options, coordinator)
            .await?;
        if options.compact_after {
            self.compact_after_ingest_async().await?;
        }
        Ok(report)
    }

    async fn ingest_coordinated_units_async(
        &self,
        options: &IngestOptions,
        coordinator: Arc<dyn WorkCoordinator>,
    ) -> Result<IngestReport> {
        self.ensure_writable()?;
        let mut report = IngestReport {
            units_total: coordinator.total_units(),
            ..Default::default()
        };
        let mut completed = coordinator.completed().await?;

        let parallelism = options.parallelism.max(1);
        let index_all = options.index_all || self.indexing.index_all;
        let index_cols = self.indexing.index_columns.read().clone();
        let index_configs: HashMap<String, ColumnIndexConfig> =
            self.indexing.index_configs.read().clone();
        let default_device = self.indexing.default_device.read().clone();
        let pk = self.schema_state.primary_key.read().clone();
        let base_path = self
            .uri
            .strip_prefix("file://")
            .unwrap_or(&self.uri)
            .to_string();
        if !base_path.contains("://") && !base_path.is_empty() {
            std::fs::create_dir_all(&base_path)?;
        }

        let mut trim_policy =
            crate::core::memory::HeapTrimPolicy::from_budget_or_env(options.memory_budget_bytes);
        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let idle_timeout_secs = std::env::var("BDB_COORDINATOR_IDLE_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(300);
        let mut backoff_ms = 50u64;
        let mut last_progress_count = completed.len();
        let mut last_progress_at = std::time::Instant::now();

        loop {
            // Claim up to `parallelism` unleased units.
            let mut leases = Vec::new();
            let mut all_completed = false;
            for _ in 0..parallelism {
                match coordinator.try_claim(&completed).await? {
                    ClaimOutcome::Claimed(lease) => leases.push(lease),
                    ClaimOutcome::Busy => break,
                    ClaimOutcome::AllCompleted => {
                        all_completed = true;
                        break;
                    }
                }
            }
            if leases.is_empty() {
                if all_completed {
                    break;
                }
                completed = coordinator.completed().await?;
                if completed.len() >= coordinator.total_units() {
                    break;
                }
                if completed.len() > last_progress_count {
                    last_progress_count = completed.len();
                    last_progress_at = std::time::Instant::now();
                    backoff_ms = 50;
                } else if last_progress_at.elapsed().as_secs() >= idle_timeout_secs {
                    anyhow::bail!(
                        "Coordinated ingest stalled for {}s with {}/{} units completed",
                        idle_timeout_secs,
                        completed.len(),
                        coordinator.total_units()
                    );
                }
                tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
                backoff_ms = (backoff_ms * 2).min(500);
                continue;
            }
            backoff_ms = 50;
            last_progress_at = std::time::Instant::now();

            // Filter out units whose manifest commit already succeeded before a
            // previous worker crashed prior to writing the `.done` marker.
            let (head_manifest, head_ver) = manifest_manager.load_latest_direct().await?;
            let mut pending_leases = Vec::with_capacity(leases.len());
            for lease in leases {
                if head_ver > 0
                    && manifest_manager
                        .is_work_unit_committed(&head_manifest, &lease.unit.slug())
                        .await
                {
                    tracing::info!(
                        unit = %lease.unit.key(),
                        "Unit already committed in manifest v{}; marking coordinator complete without duplicate build",
                        head_ver
                    );
                    let (head_m, head_ver) = manifest_manager.load_latest_direct().await?;
                    if head_ver > 0 {
                        self.sync_empty_schema_from_manifest(&head_m).await;
                    }
                    completed.insert(lease.unit.key());
                    coordinator.complete(lease).await?;
                    last_progress_count = last_progress_count.max(completed.len());
                } else {
                    pending_leases.push(lease);
                }
            }
            if pending_leases.is_empty() {
                continue;
            }

            // Build the claimed units in parallel.
            let builds = futures::future::join_all(pending_leases.iter().map(|lease| {
                let table = self.clone_for_background();
                let unit = lease.unit.clone();
                let attempt_slug = format!("{}_{}", unit.slug(), lease.attempt_id);
                let base_path = base_path.clone();
                let index_cols = index_cols.clone();
                let index_configs = index_configs.clone();
                let default_device = default_device.clone();
                let pk = pk.clone();
                async move {
                    let batch = read_range_async(
                        unit.path.clone(),
                        unit.row_start,
                        unit.row_end,
                    )
                    .await?;
                    table.ensure_in_memory_schema_from_batch(&batch);
                    let rows = batch.num_rows();
                    let entries = table
                        .build_ingest_segment(
                            &base_path,
                            &batch,
                            index_all,
                            &index_cols,
                            &index_configs,
                            default_device.as_deref(),
                            &pk,
                            Some(&attempt_slug),
                        )
                        .await?;
                    Ok::<_, anyhow::Error>((unit, entries, rows))
                }
            }))
            .await;

            // Commit serially so manifest versions stay ordered. A failed build
            // returns early, dropping its lease (released, not completed) so the
            // unit is retryable by another node.
            for (lease, build) in pending_leases.into_iter().zip(builds) {
                let (unit, entries, rows) = build?;
                let paths: Vec<String> = entries.iter().map(|e| e.file_path.clone()).collect();
                let mut committed_by_us = false;
                if !entries.is_empty() {
                    let _maintenance_guard = self.locks.maintenance_lock.read().await;
                    let _commit_guard = self.locks.commit_lock.lock().await;

                    // Check lease fencing: verify that our lease is still validly held
                    // and has not expired or been stolen by another worker.
                    coordinator.verify_lease(&lease).await?;

                    // Check if another worker completed this unit while we were building
                    if coordinator.is_completed(&unit).await? {
                        tracing::warn!(
                            "Unit {} was completed by another worker; skipping redundant manifest commit.",
                            unit.key()
                        );
                        completed.insert(unit.key());
                        coordinator.complete(lease).await?;
                        last_progress_count = last_progress_count.max(completed.len());
                        continue;
                    }

                    let (pre_manifest, pre_ver) = manifest_manager.load_latest_direct().await?;
                    let unit_slug = unit.slug();
                    if pre_ver > 0
                        && manifest_manager
                            .is_work_unit_committed(&pre_manifest, &unit_slug)
                            .await
                    {
                        tracing::info!(
                            "Unit {} already committed in manifest v{}; skipping duplicate commit.",
                            unit.key(),
                            pre_ver
                        );
                        self.sync_empty_schema_from_manifest(&pre_manifest).await;
                    } else {
                        let commit_meta = self.build_ingest_commit_metadata(
                            &pre_manifest,
                            Some(unit_slug.clone()),
                            Some(lease.fencing_verifier()),
                        );
                        let new_manifest = manifest_manager
                            .commit(&entries, &[], commit_meta)
                            .await?;
                        // Only advance Iceberg snapshot & report if our entries were actually
                        // committed rather than converging idempotently on a racer's commit.
                        let committed_entries = manifest_manager.load_all_entries(&new_manifest).await?;
                        let our_entries_landed = paths
                            .first()
                            .is_some_and(|p| committed_entries.iter().any(|e| e.file_path == *p));
                        if our_entries_landed {
                            self.publish_snapshot_async(&new_manifest, "append").await?;
                            committed_by_us = true;
                        }
                        self.sync_empty_schema_from_manifest(&new_manifest).await;
                    }
                } else {
                    committed_by_us = true;
                }
                completed.insert(unit.key());
                coordinator.complete(lease).await?;
                last_progress_count = last_progress_count.max(completed.len());
                if committed_by_us {
                    report.units_committed += 1;
                    report.rows_ingested += rows;
                    report.segments.extend(paths);
                }

                if trim_policy.maybe_trim() {
                    tracing::info!(
                        rss_mb = crate::core::memory::rss_bytes().map(|b| b / (1024 * 1024)),
                        budget_mb = trim_policy.budget_bytes() / (1024 * 1024),
                        trims = trim_policy.trims(),
                        released_mb = trim_policy.released_bytes() / (1024 * 1024),
                        "ingest: trimmed heap after unit (RSS over budget)"
                    );
                    // A writer may be blocked on the ingest RAM high-water
                    // mark; let it re-check RSS now.
                    self.notify_memory_reclaimed();
                }
            }
        }

        report.units_skipped = report.units_total.saturating_sub(report.units_committed);
        Ok(report)
    }

    /// Core: execute a pre-planned list of work units.
    async fn ingest_units_async(
        &self,
        planned: Vec<(String, usize, usize)>,
        options: &IngestOptions,
    ) -> Result<IngestReport> {
        self.ensure_writable()?;
        let mut report = IngestReport {
            units_total: planned.len(),
            ..Default::default()
        };

        // Resume: skip units already recorded as complete.
        let mut completed = if options.resume {
            self.load_ingest_state().await?
        } else {
            HashSet::new()
        };
        let pending: Vec<WorkUnit> = planned
            .into_iter()
            .map(|(path, row_start, row_end)| WorkUnit {
                path,
                row_start,
                row_end,
            })
            .filter(|u| !completed.contains(&u.key()))
            .collect();
        report.units_skipped = report.units_total - pending.len();

        if pending.is_empty() {
            return Ok(report);
        }

        let parallelism = options.parallelism.max(1);
        let index_all = options.index_all || self.indexing.index_all;
        let index_cols = self.indexing.index_columns.read().clone();
        let index_configs: HashMap<String, ColumnIndexConfig> =
            self.indexing.index_configs.read().clone();
        let default_device = self.indexing.default_device.read().clone();
        let pk = self.schema_state.primary_key.read().clone();
        let base_path = self
            .uri
            .strip_prefix("file://")
            .unwrap_or(&self.uri)
            .to_string();
        if !base_path.contains("://") && !base_path.is_empty() {
            std::fs::create_dir_all(&base_path)?;
        }

        // Bounded worker pool: read + build private partitioned segments per unit.
        let results: Vec<Result<(WorkUnit, Vec<ManifestEntry>, usize)>> = stream::iter(pending)
            .map(|unit| {
                let table = self.clone();
                let base_path = base_path.clone();
                let index_cols = index_cols.clone();
                let index_configs = index_configs.clone();
                let default_device = default_device.clone();
                let pk = pk.clone();
                async move {
                    let batch = read_range_async(
                        unit.path.clone(),
                        unit.row_start,
                        unit.row_end,
                    )
                    .await?;
                    table.ensure_in_memory_schema_from_batch(&batch);
                    let rows = batch.num_rows();
                    let entries = table
                        .build_ingest_segment(
                            &base_path,
                            &batch,
                            index_all,
                            &index_cols,
                            &index_configs,
                            default_device.as_deref(),
                            &pk,
                            Some(&unit.slug()),
                        )
                        .await?;
                    Ok((unit, entries, rows))
                }
            })
            .buffer_unordered(parallelism)
            .collect()
            .await;

        // Coordinator: commit each completed segment via the OCC CAS and record
        // resume state. Commits are serialized here so manifest versions stay
        // ordered and the sidecar is written consistently.
        //
        // Heap discipline: the per-unit index builds churn millions of small
        // allocations, and glibc keeps the freed pages in per-thread arenas
        // (RSS ratchets toward the sum of every arena's high-water mark). Trim
        // at unit boundaries once RSS exceeds the budget so the pages go back to
        // the kernel. See `crate::core::memory`.
        let mut trim_policy =
            crate::core::memory::HeapTrimPolicy::from_budget_or_env(options.memory_budget_bytes);
        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        for res in results {
            let (unit, entries, rows) = res?;
            let paths: Vec<String> = entries.iter().map(|e| e.file_path.clone()).collect();
            if !entries.is_empty() {
                let _maintenance_guard = self.locks.maintenance_lock.read().await;
                let _commit_guard = self.locks.commit_lock.lock().await;
                let (pre_manifest, _) = manifest_manager.load_latest_direct().await?;
                let commit_meta = self.build_ingest_commit_metadata(&pre_manifest, None, None);
                let new_manifest = manifest_manager
                    .commit(&entries, &[], commit_meta)
                    .await?;
                self.publish_snapshot_async(&new_manifest, "append").await?;
                self.sync_empty_schema_from_manifest(&new_manifest).await;
            }
            completed.insert(unit.key());
            self.save_ingest_state(&completed).await?;
            report.units_committed += 1;
            report.rows_ingested += rows;
            report.segments.extend(paths);

            if trim_policy.maybe_trim() {
                tracing::info!(
                    rss_mb = crate::core::memory::rss_bytes().map(|b| b / (1024 * 1024)),
                    budget_mb = trim_policy.budget_bytes() / (1024 * 1024),
                    trims = trim_policy.trims(),
                    released_mb = trim_policy.released_bytes() / (1024 * 1024),
                    "ingest: trimmed heap after unit (RSS over budget)"
                );
                // A writer may be blocked on the ingest RAM high-water mark.
                self.notify_memory_reclaimed();
            }
        }

        Ok(report)
    }

    fn ensure_in_memory_schema_from_batch(&self, batch: &RecordBatch) {
        let mut lock = self.schema_state.schema.write();
        if lock.fields().is_empty() && !batch.schema().fields().is_empty() {
            *lock = batch.schema();
        }
    }

    async fn sync_empty_schema_from_manifest(&self, manifest: &crate::core::manifest::Manifest) {
        if !self.arrow_schema().fields().is_empty() {
            return;
        }
        if let Some(s) = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
        {
            let mut lock = self.schema_state.schema.write();
            if lock.fields().is_empty() {
                *lock = Arc::new(s.to_arrow());
            }
            return;
        }
        let inferred = Self::load_initial_schema(self.store.clone(), &self.uri).await;
        if !inferred.fields().is_empty() {
            let mut lock = self.schema_state.schema.write();
            if lock.fields().is_empty() {
                *lock = inferred;
            }
        }
    }

    fn build_ingest_commit_metadata(
        &self,
        pre_manifest: &crate::core::manifest::Manifest,
        work_unit_id: Option<String>,
        publication_fence: Option<
            Arc<dyn Fn() -> futures::future::BoxFuture<'static, Result<()>> + Send + Sync>,
        >,
    ) -> CommitMetadata {
        let mut meta = CommitMetadata {
            skip_missing_remove_paths: true,
            work_unit_id,
            publication_fence,
            ..Default::default()
        };
        if pre_manifest.schemas.is_empty() {
            let arrow_schema = self.arrow_schema();
            if !arrow_schema.fields().is_empty() {
                let iceberg_schema = crate::core::manifest::Schema::from_arrow(&arrow_schema, 1);
                let max_id = iceberg_schema
                    .fields
                    .iter()
                    .map(|f| f.id)
                    .max()
                    .unwrap_or(0);
                meta.updated_schemas = Some(vec![iceberg_schema]);
                meta.updated_schema_id = Some(1);
                meta.updated_last_column_id = Some(max_id);
            }
        }
        meta
    }

    /// Build private partitioned segments (data + indexes) from `batch` and
    /// return their manifest entries. Does not commit.
    #[allow(clippy::too_many_arguments)]
    async fn build_ingest_segment(
        &self,
        base_path: &str,
        batch: &RecordBatch,
        index_all: bool,
        index_cols: &[String],
        index_configs: &HashMap<String, ColumnIndexConfig>,
        default_device: Option<&str>,
        pk: &[String],
        unit_slug: Option<&str>,
    ) -> Result<Vec<ManifestEntry>> {
        // Align to the table's evolved schema so every segment carries every
        // column (NULLs where absent), matching the flush path.
        let table_schema = self.arrow_schema();
        let batch = if table_schema.fields().is_empty() || batch.schema() == table_schema {
            batch.clone()
        } else {
            let mut cols = Vec::with_capacity(table_schema.fields().len());
            for field in table_schema.fields() {
                let col = if let Some(c) = batch.column_by_name(field.name()) {
                    c.clone()
                } else {
                    arrow::array::new_null_array(field.data_type(), batch.num_rows())
                };
                cols.push(col);
            }
            RecordBatch::try_new(table_schema.clone(), cols).unwrap_or_else(|_| batch.clone())
        };

        // Bulk ingest is another connector entry point: apply the same
        // dimension guard as the regular write path. Non-vector units skip the
        // property read entirely.
        let unit = std::slice::from_ref(&batch);
        if crate::core::table::properties::batches_have_vector_columns(unit) {
            let embedding_properties = self.properties_async().await?;
            crate::core::table::properties::validate_embedding_batches(
                &self.uri,
                &embedding_properties,
                unit,
            )?;
        }

        let spec = self.schema_state.partition_spec.clone();
        let global_centroids = self.indexing.global_centroids.read().clone();
        let sorted_batch = self.apply_sort_order(&batch)?;
        let partitioned = spec.partition_batch(&sorted_batch)?;

        let mut entries = Vec::with_capacity(partitioned.len());
        for (part_idx, (partition_values, part_batch)) in partitioned.into_iter().enumerate() {
            if part_batch.num_rows() == 0 {
                continue;
            }
            let hive_path = spec.partition_to_path(&partition_values);
            let segment_id = match unit_slug {
                Some(slug) => format!("seg_{}_{:04x}", slug, part_idx),
                None => format!("seg_{}", uuid::Uuid::new_v4()),
            };
            let full_base_path = if hive_path.is_empty() {
                base_path.trim_end_matches('/').to_string()
            } else {
                format!("{}/{}", base_path.trim_end_matches('/'), hive_path)
            };
            if !full_base_path.contains("://") && !full_base_path.is_empty() {
                std::fs::create_dir_all(&full_base_path)?;
            }
            let parquet_path_rel =
                crate::core::segment::ensure_prefix(&hive_path, &format!("{segment_id}.parquet"));

            let config = SegmentConfig::new(&full_base_path, &segment_id)
                .with_index_all(index_all)
                .with_columns_to_index(index_cols.to_vec())
                .with_default_device(default_device.map(|s| s.to_string()))
                .with_partition_values(partition_values)
                .with_parquet_path(parquet_path_rel);
            let mut writer = HybridSegmentWriter::new(config)
                .with_index_configs(index_configs.clone())
                .with_global_centroids(global_centroids.clone());
            writer.primary_key = pk.to_vec();
            writer.set_store(self.store.clone());

            writer.write_batch(&part_batch)?;
            writer.build_indexes(&part_batch, 0)?;
            writer.finish_indexing().await?;

            // Capture manifest entry before `upload_to_store()` removes temporary
            // remote staging files so `file_size_bytes` is always populated.
            let mut entry = writer.to_manifest_entry();
            writer.upload_to_store().await?;

            entry.file_path = crate::core::segment::ensure_prefix(&hive_path, &entry.file_path);
            for idx in &mut entry.index_files {
                idx.file_path = crate::core::segment::ensure_prefix(&hive_path, &idx.file_path);
            }
            entries.push(entry);
        }

        Ok(entries)
    }

    /// Load the set of completed work-unit keys from the resume sidecar.
    async fn load_ingest_state(&self) -> Result<HashSet<String>> {
        let p = object_store::path::Path::from(INGEST_STATE_PATH);
        match self.store.get(&p).await {
            Ok(r) => {
                let bytes = r.bytes().await?;
                let keys: Vec<String> = serde_json::from_slice(&bytes).unwrap_or_default();
                Ok(keys.into_iter().collect())
            }
            Err(_) => Ok(HashSet::new()),
        }
    }

    /// Persist the completed work-unit keys to the resume sidecar.
    async fn save_ingest_state(&self, completed: &HashSet<String>) -> Result<()> {
        let mut keys: Vec<&String> = completed.iter().collect();
        keys.sort();
        let bytes = serde_json::to_vec(&keys)?;
        self.store
            .put(
                &object_store::path::Path::from(INGEST_STATE_PATH),
                bytes.into(),
            )
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    fn write_parquet(path: &std::path::Path, n: i32) {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from((0..n).collect::<Vec<_>>()))],
        )
        .unwrap();
        let file = std::fs::File::create(path).unwrap();
        let mut w = parquet::arrow::ArrowWriter::try_new(file, schema, None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }

    #[tokio::test]
    async fn ingest_plans_and_commits_all_units() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("src.parquet");
        write_parquet(&src, 2500);

        let table_uri = format!("file://{}", dir.path().join("tbl").to_string_lossy());
        let table = Table::new_async(table_uri).await?;

        let paths = vec![src.to_string_lossy().to_string()];
        let report = table
            .ingest_async(
                &paths,
                IngestOptions {
                    chunk_rows: 1000,
                    parallelism: 2,
                    ..Default::default()
                },
            )
            .await?;

        assert_eq!(report.units_total, 3, "2500 rows / 1000 = 3 units");
        assert_eq!(report.units_committed, 3);
        assert_eq!(report.rows_ingested, 2500);

        // Re-running with resume must skip everything.
        let report2 = table
            .ingest_async(
                &paths,
                IngestOptions {
                    chunk_rows: 1000,
                    parallelism: 2,
                    ..Default::default()
                },
            )
            .await?;
        assert_eq!(report2.units_committed, 0);
        assert_eq!(report2.units_skipped, 3);

        // And the rows are actually readable.
        let batches = table.read_async(None, None, None).await?;
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 2500);
        Ok(())
    }

    #[tokio::test]
    async fn ingest_trims_heap_when_over_budget() -> Result<()> {
        // A zero budget means "always over" -> the trim path runs after every
        // committed unit. This exercises the wiring end-to-end; the trim itself
        // is a no-op on non-glibc platforms.
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("src.parquet");
        write_parquet(&src, 1500);

        let table_uri = format!("file://{}", dir.path().join("tbl_mem").to_string_lossy());
        let table = Table::new_async(table_uri).await?;

        let paths = vec![src.to_string_lossy().to_string()];
        let report = table
            .ingest_async(
                &paths,
                IngestOptions {
                    chunk_rows: 1000,
                    parallelism: 1,
                    memory_budget_bytes: Some(0),
                    ..Default::default()
                },
            )
            .await?;

        assert_eq!(report.units_committed, 2, "1500 rows / 1000 = 2 units");
        assert_eq!(report.rows_ingested, 1500);
        Ok(())
    }

    #[tokio::test]
    async fn ingest_coordinated_commits_all_units() -> Result<()> {
        // Multi-machine path: units are claimed from a shared object-store lease
        // coordinator rather than a fixed list.
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("src.parquet");
        write_parquet(&src, 2500);

        let table_uri = format!("file://{}", dir.path().join("tbl_coord").to_string_lossy());
        let table = Table::new_async(table_uri).await?;

        let paths = vec![src.to_string_lossy().to_string()];
        let coordinator = table.object_store_coordinator(&paths, 1000, Duration::from_secs(60))?;
        let report = table
            .ingest_coordinated_async(
                IngestOptions {
                    chunk_rows: 1000,
                    parallelism: 2,
                    ..Default::default()
                },
                coordinator,
            )
            .await?;

        assert_eq!(report.units_total, 3, "2500 rows / 1000 = 3 units");
        assert_eq!(report.units_committed, 3);
        assert_eq!(report.rows_ingested, 2500);

        let batches = table.read_async(None, None, None).await?;
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 2500);
        Ok(())
    }

    #[tokio::test]
    async fn ingest_csv_and_json() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let csv = dir.path().join("src.csv");
        std::fs::write(&csv, "id,name\n1,a\n2,b\n3,c\n")?;
        let json = dir.path().join("src.ndjson");
        std::fs::write(
            &json,
            "{\"id\":4,\"name\":\"d\"}\n{\"id\":5,\"name\":\"e\"}\n",
        )?;

        let table_uri = format!("file://{}", dir.path().join("tbl2").to_string_lossy());
        let table = Table::new_async(table_uri).await?;

        let paths = vec![
            csv.to_string_lossy().to_string(),
            json.to_string_lossy().to_string(),
        ];
        let report = table.ingest_async(&paths, IngestOptions::default()).await?;
        assert_eq!(report.units_total, 2, "one unit per streaming file");
        assert_eq!(report.units_committed, 2);
        assert_eq!(report.rows_ingested, 5);

        let batches = table.read_async(None, None, None).await?;
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 5);
        Ok(())
    }
}
