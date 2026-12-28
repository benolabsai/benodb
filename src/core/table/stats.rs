// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use crate::SegmentConfig;
use crate::core::manifest::{Manifest, ManifestEntry, ManifestManager};
use crate::core::planner::{FilterExpr, QueryFilter, QueryPlanner};
use crate::core::reader::HybridReader;
use crate::core::storage::create_object_store;
/// Statistics and connector APIs: data file enumeration, split generation,
/// table-level statistics, and index coverage reporting.
///
/// Contains:
/// - `DataFileInfo`, `Split`, `TableStatistics`, `IndexCoverage` structs
/// - `list_data_files`, `get_splits` (sync)
/// - `list_data_files_async`, `get_splits_async` (async)
/// - `read_file_async`, `read_split_async`
/// - `get_table_statistics`, `get_table_statistics_async`
/// - `get_snapshot_segments`, `get_snapshot_segments_with_version`
/// - `read_write_buffer`
use anyhow::Result;
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::Table;

// ---------------------------------------------------------------------------
// Connector data structures
// ---------------------------------------------------------------------------

/// Information about a data file (for Spark/Trino file-level parallelism)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataFileInfo {
    pub file_path: String,
    pub row_count: u64,
    pub file_size_bytes: u64,
    pub min_values: std::collections::HashMap<String, String>,
    pub max_values: std::collections::HashMap<String, String>,

    // Index metadata
    pub has_scalar_indexes: bool,
    pub has_vector_indexes: bool,
    pub indexed_columns: Vec<String>,
    pub index_files: Vec<crate::core::manifest::IndexFile>,
}

/// Split information (for Trino split-level parallelism)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Split {
    pub file_path: String,
    pub start_offset: u64,
    pub length: u64,
    pub row_group_ids: Vec<usize>,

    // Index metadata
    pub index_file_path: Option<String>,
    pub can_use_indexes: bool,
    /// The file has merge-on-read delete files. A raw per-file read would
    /// resurrect deleted rows, so connectors must not fan out such tables.
    #[serde(default)]
    pub has_deletes: bool,
}

/// Table-level statistics (for query planning)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableStatistics {
    /// Logical row count: rows in the current snapshot after position and
    /// equality deletes are applied. A merge-on-read table's physical Parquet
    /// row total can be higher.
    pub row_count: u64,
    pub file_count: usize,
    pub total_size_bytes: u64,

    // Index coverage
    pub index_coverage: IndexCoverage,
}

/// Index coverage information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexCoverage {
    pub scalar_indexed_columns: Vec<String>,
    pub vector_indexed_columns: Vec<String>,
    pub inverted_indexed_columns: Vec<String>,
    pub total_index_size_bytes: u64,
}

/// Per-partition summary (top N by rows) — issue #169.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionStats {
    /// Hive-style partition key (e.g. `year=2024`); empty when unpartitioned.
    pub partition: String,
    pub row_count: u64,
    pub file_count: usize,
    pub total_size_bytes: u64,
}

/// One snapshot (manifest version) in the table history — issue #169.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotInfo {
    pub version: u64,
    pub timestamp_ms: i64,
    pub parent_version: Option<u64>,
}

/// Resolved hardware profile and derived planning knobs.
///
/// Reported by `Table::stats()` so a result artifact states the machine class
/// its defaults were derived on (plans/hardware_profile_auto_scaling.md R7).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareStats {
    /// Effective memory budget (cgroup-aware), bytes.
    pub memory_bytes: u64,
    /// Logical CPUs visible to the process (cgroup `cpu.max` aware).
    pub cpus: usize,
    /// Streaming memory bandwidth used for planning, GB/s.
    pub memory_stream_gbs: f32,
    /// PCIe generation of the local NVMe (3/4/5), or 0 when unknown/absent.
    pub storage_gen: u8,
    /// Resolved `BDB_CACHE_GB` (memory-derived unless overridden).
    pub cache_gb: u64,
    /// Per-query latency budget used to derive `n_probe`, milliseconds.
    pub search_p50_budget_ms: f32,
}

/// Observability summary from [`Table::stats_async`] — issue #169.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableStats {
    /// Logical rows (after position/equality deletes).
    pub row_count: u64,
    /// Physical Parquet rows in the data files (includes deleted rows).
    pub physical_row_count: u64,
    pub data_file_count: usize,
    pub delete_file_count: usize,
    pub manifest_file_count: usize,
    /// Data + index + delete file bytes.
    pub total_size_bytes: u64,
    pub index_coverage: IndexCoverage,
    pub partition_count: usize,
    /// Top partitions by row count (up to 20).
    pub partitions: Vec<PartitionStats>,
    pub current_snapshot: SnapshotInfo,
    /// Snapshots found walking the parent chain from the current one.
    pub snapshot_count: usize,
    /// Hint: more than one data file and the average file is below the
    /// compaction minimum size (`CompactionOptions::min_file_size_bytes`).
    pub needs_compaction: bool,
    /// Hardware profile the retrieval defaults were derived from.
    pub hardware: HardwareStats,
}

// ---------------------------------------------------------------------------
// impl Table — statistics / connector methods
// ---------------------------------------------------------------------------

impl Table {
    // -----------------------------------------------------------------------
    // Data file listing
    // -----------------------------------------------------------------------

    /// List all data files in the table (with index metadata)
    pub fn list_data_files(&self) -> Result<Vec<DataFileInfo>> {
        self.runtime().block_on(self.list_data_files_async())
    }

    /// Physical scan splits for connector-side parallelism.
    ///
    /// One split per data file. A file is the smallest unit the connectors can
    /// read independently today (`openFileSession` / `read_segment`), so
    /// sub-dividing a large file would need the footer-only metadata path;
    /// `row_group_ids` is left empty (meaning "all row groups") and reserved for
    /// that. `has_deletes` is set per file so a connector never fans out a table
    /// whose deletes would be bypassed by a raw per-file read.
    pub async fn list_scan_splits(&self) -> Result<Vec<Split>> {
        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let (_manifest, entries, _) = manifest_manager.load_latest_full().await?;

        // A file can be reachable through more than one manifest entry
        // (carried-over `EXISTING` entries). Emitting it twice would duplicate
        // its rows for a connector that reads each split raw, so collapse by
        // path and keep the strongest signals (any index metadata, any delete
        // file).
        let mut by_path: std::collections::BTreeMap<String, Split> =
            std::collections::BTreeMap::new();
        for entry in entries {
            // Same absolute-path rule as `list_data_files`.
            let file_path = if entry.file_path.contains("://") {
                entry.file_path.clone()
            } else {
                let base = self.uri.trim_end_matches('/');
                let relative = entry.file_path.trim_start_matches('/');
                format!("{}/{}", base, relative)
            };
            let index_file_path = entry
                .index_files
                .first()
                .map(|index| index.file_path.clone());
            let has_index_files = !entry.index_files.is_empty();
            let has_deletes = !entry.delete_files.is_empty();

            match by_path.get_mut(&file_path) {
                Some(existing) => {
                    existing.has_deletes |= has_deletes;
                    existing.can_use_indexes |= has_index_files;
                    if existing.index_file_path.is_none() {
                        existing.index_file_path = index_file_path;
                    }
                }
                None => {
                    by_path.insert(
                        file_path.clone(),
                        Split {
                            file_path,
                            start_offset: 0,
                            length: entry.file_size_bytes.max(0) as u64,
                            row_group_ids: Vec::new(),
                            index_file_path,
                            can_use_indexes: has_index_files,
                            has_deletes,
                        },
                    );
                }
            }
        }
        Ok(by_path.into_values().collect())
    }

    /// List all data files in the table (Async)
    pub async fn list_data_files_async(&self) -> Result<Vec<DataFileInfo>> {
        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let (_manifest, all_entries, _) = manifest_manager.load_latest_full().await?;

        let mut results = Vec::new();
        for entry in all_entries {
            let mut min_values = std::collections::HashMap::new();
            let mut max_values = std::collections::HashMap::new();

            for (col, stats) in &entry.column_stats {
                if let Some(min) = &stats.min {
                    min_values.insert(col.clone(), min.to_string());
                }
                if let Some(max) = &stats.max {
                    max_values.insert(col.clone(), max.to_string());
                }
            }

            let has_scalar_indexes = entry
                .index_files
                .iter()
                .any(|f| f.index_category == "scalar" || f.is_lexical());
            let has_vector_indexes = entry
                .index_files
                .iter()
                .any(|f| f.index_category == "vector" || f.index_category == "hnsw");

            let indexed_columns = entry
                .index_files
                .iter()
                .map(|f| f.column_name.clone())
                .collect();

            let file_path = if entry.file_path.contains("://") {
                entry.file_path.clone()
            } else {
                let base = self.uri.trim_end_matches('/');
                let relative = entry.file_path.trim_start_matches('/');
                format!("{}/{}", base, relative)
            };

            results.push(DataFileInfo {
                file_path,
                row_count: entry.record_count as u64,
                file_size_bytes: entry.file_size_bytes as u64,
                min_values,
                max_values,
                has_scalar_indexes,
                has_vector_indexes,
                indexed_columns,
                index_files: entry.index_files.clone(),
            });
        }
        Ok(results)
    }

    // -----------------------------------------------------------------------
    // Split enumeration
    // -----------------------------------------------------------------------

    /// Get splits for parallel reading (index-aware)
    pub fn get_splits(&self, max_split_size: usize, filter: Option<&str>) -> Result<Vec<Split>> {
        let files = self.list_data_files()?;

        let qf = filter.and_then(QueryFilter::parse);
        let qf_ref = qf.as_ref();

        let mut splits = Vec::new();

        let filtered_files = self.runtime().block_on(async {
            let mut valid_files = Vec::new();
            for file in files {
                let mut skip_file = false;

                if let Some(query_filter) = qf_ref {
                    // Sidecar Index Pushdown (Bitmap/Inverted)
                    if file.indexed_columns.contains(&query_filter.column)
                        && file.has_scalar_indexes
                    {
                        let rel_parquet =
                            crate::core::segment::relativize_against(&self.uri, &file.file_path);
                        let segment_id = crate::core::segment::segment_id_from_path(&rel_parquet);

                        let config = SegmentConfig::new("", segment_id)
                            .with_parquet_path(rel_parquet)
                            .with_data_store(
                                self.data_store
                                    .clone()
                                    .unwrap_or_else(|| self.store.clone()),
                            )
                            .with_index_files(file.index_files.clone())
                            .with_file_size(file.file_size_bytes);

                        let reader = HybridReader::new(config, self.store.clone(), &self.uri);

                        // Check bitmap
                        if let Ok(Some(bitmap)) =
                            reader.get_scalar_filter_bitmap(query_filter).await
                            && bitmap.is_empty()
                        {
                            skip_file = true;
                        }
                    }
                }

                if !skip_file {
                    valid_files.push(file);
                }
            }
            valid_files
        });

        for file in filtered_files {
            if file.file_size_bytes > max_split_size as u64 {
                let num_splits = (file.file_size_bytes / max_split_size as u64) + 1;
                for i in 0..num_splits {
                    splits.push(Split {
                        file_path: file.file_path.clone(),
                        start_offset: i * max_split_size as u64,
                        length: max_split_size as u64,
                        row_group_ids: vec![i as usize],
                        index_file_path: file
                            .indexed_columns
                            .first()
                            .map(|_| file.file_path.replace(".parquet", "")),
                        can_use_indexes: file.has_scalar_indexes || file.has_vector_indexes,
                        // Legacy byte-range splitter: it cannot see delete files,
                        // so callers must not fan out from here.
                        has_deletes: true,
                    });
                }
            } else {
                splits.push(Split {
                    file_path: file.file_path.clone(),
                    start_offset: 0,
                    length: file.file_size_bytes,
                    row_group_ids: vec![0],
                    index_file_path: file
                        .indexed_columns
                        .first()
                        .map(|_| file.file_path.replace(".parquet", "")),
                    can_use_indexes: file.has_scalar_indexes || file.has_vector_indexes,
                    // Legacy byte-range splitter: it cannot see delete files,
                    // so callers must not fan out from here.
                    has_deletes: true,
                });
            }
        }
        Ok(splits)
    }

    /// Get splits for parallel reading (Index-aware, Async)
    pub async fn get_splits_async(
        &self,
        max_split_size: usize,
        filter: Option<&str>,
    ) -> Result<Vec<Split>> {
        let files = self.list_data_files_async().await?;

        let qf = filter.and_then(QueryFilter::parse);
        let qf_ref = qf.as_ref();

        let mut splits = Vec::new();

        let mut valid_files = Vec::new();
        for file in files {
            let mut skip_file = false;

            if let Some(query_filter) = qf_ref {
                // Sidecar Index Pushdown (Bitmap/Inverted)
                if file.indexed_columns.contains(&query_filter.column) && file.has_scalar_indexes {
                    let rel_parquet =
                        crate::core::segment::relativize_against(&self.uri, &file.file_path);
                    let segment_id = crate::core::segment::segment_id_from_path(&rel_parquet);

                    let config = SegmentConfig::new("", segment_id)
                        .with_parquet_path(rel_parquet)
                        .with_data_store(
                            self.data_store
                                .clone()
                                .unwrap_or_else(|| self.store.clone()),
                        )
                        .with_index_files(file.index_files.clone())
                        .with_file_size(file.file_size_bytes);

                    let reader = HybridReader::new(config, self.store.clone(), &self.uri);

                    // Check bitmap
                    if let Ok(Some(bitmap)) = reader.get_scalar_filter_bitmap(query_filter).await
                        && bitmap.is_empty()
                    {
                        skip_file = true;
                    }
                }
            }

            if !skip_file {
                valid_files.push(file);
            }
        }

        for file in valid_files {
            if file.file_size_bytes > max_split_size as u64 {
                let num_splits = (file.file_size_bytes / max_split_size as u64) + 1;
                for i in 0..num_splits {
                    splits.push(Split {
                        file_path: file.file_path.clone(),
                        start_offset: i * max_split_size as u64,
                        length: max_split_size as u64,
                        row_group_ids: vec![i as usize],
                        index_file_path: file
                            .indexed_columns
                            .first()
                            .map(|_| file.file_path.replace(".parquet", "")),
                        can_use_indexes: file.has_scalar_indexes || file.has_vector_indexes,
                        // Legacy byte-range splitter: it cannot see delete files,
                        // so callers must not fan out from here.
                        has_deletes: true,
                    });
                }
            } else {
                splits.push(Split {
                    file_path: file.file_path.clone(),
                    start_offset: 0,
                    length: file.file_size_bytes,
                    row_group_ids: vec![0],
                    index_file_path: file
                        .indexed_columns
                        .first()
                        .map(|_| file.file_path.replace(".parquet", "")),
                    can_use_indexes: file.has_scalar_indexes || file.has_vector_indexes,
                    // Legacy byte-range splitter: it cannot see delete files,
                    // so callers must not fan out from here.
                    has_deletes: true,
                });
            }
        }
        Ok(splits)
    }

    // -----------------------------------------------------------------------
    // File / split reading
    // -----------------------------------------------------------------------

    /// Read a specific data file (with index acceleration)
    pub async fn read_file_async(
        &self,
        file_path: &str,
        columns: Option<Vec<String>>,
        filter: Option<&str>,
    ) -> Result<futures::stream::BoxStream<'static, Result<RecordBatch>>> {
        let manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let (manifest, all_entries, _) = manager.load_latest_full().await.unwrap_or_default();
        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();
        let target_rel = crate::core::segment::relativize_against(&self.uri, file_path);
        let target_id = crate::core::segment::segment_id_from_path(&target_rel);

        let reader = if let Some(entry) = all_entries.iter().find(|e| {
            let e_rel = crate::core::segment::relativize_against(&self.uri, &e.file_path);
            e.file_path == file_path
                || e_rel == target_rel
                || crate::core::segment::segment_id_from_path(&e_rel) == target_id
        }) {
            let mut r = self.segment_reader(entry)?;
            if let Some(ref s) = iceberg_schema {
                r = r.with_iceberg_schema(s.clone());
            }
            r
        } else {
            let (store, config) = if file_path.contains("://") {
                match url::Url::parse(file_path) {
                    Ok(url) => {
                        let scheme = url.scheme();
                        let store = if scheme == "file" {
                            let path_str = url.path();
                            let path = std::path::Path::new(path_str);
                            let parent = path.parent().unwrap_or(std::path::Path::new("/"));
                            let parent_uri = format!("file://{}", parent.to_string_lossy());
                            create_object_store(&parent_uri)?
                        } else {
                            create_object_store(file_path)?
                        };

                        let relative_path = if scheme == "file" {
                            let path = std::path::Path::new(url.path());
                            path.file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("wrapper")
                                .to_string()
                        } else {
                            let p = url.path();
                            p.trim_start_matches('/').to_string()
                        };

                        let seg_id = crate::core::segment::segment_id_from_path(&relative_path);
                        let config =
                            SegmentConfig::new("", seg_id).with_parquet_path(relative_path);
                        (store, config)
                    }
                    Err(_) => {
                        let s = create_object_store(file_path)?;
                        let seg_id = crate::core::segment::segment_id_from_path(file_path);
                        let config = SegmentConfig::new("", seg_id);
                        (s, config)
                    }
                }
            } else {
                let seg_id = crate::core::segment::segment_id_from_path(file_path);
                let config = SegmentConfig::new("", seg_id)
                    .with_parquet_path(file_path.to_string())
                    .with_data_store(
                        self.data_store
                            .clone()
                            .unwrap_or_else(|| self.store.clone()),
                    );
                (self.store.clone(), config)
            };

            let mut r = HybridReader::new(config, store, &self.uri);
            if let Some(ref s) = iceberg_schema {
                r = r.with_iceberg_schema(s.clone());
            }
            r
        };

        use futures::StreamExt;

        let full_schema = if let Some(ref s) = iceberg_schema {
            Arc::new(s.to_arrow())
        } else {
            let s = self.arrow_schema();
            if s.fields().is_empty() {
                reader.get_arrow_schema().await.unwrap_or(s)
            } else {
                s
            }
        };

        // Resolve Target Schema (Projection)
        let target_schema = columns.as_ref().map(|cols| {
            let fields: Vec<arrow::datatypes::Field> = cols
                .iter()
                .filter_map(|name| full_schema.field_with_name(name).ok().cloned())
                .collect();
            Arc::new(Schema::new(fields))
        });

        let filter_expr_opt = if let Some(filter_str) = filter {
            let parsed = FilterExpr::parse_sql(filter_str, full_schema.clone()).await?;
            Some(Arc::new(parsed.coerce_literals(&full_schema)))
        } else {
            None
        };

        // Read all columns needed for filtering AND final projection so we
        // never project away predicate columns prior to evaluation.
        let read_schema = if let (Some(cols), Some(fe)) =
            (columns.as_ref(), filter_expr_opt.as_ref())
        {
            let mut read_cols: std::collections::HashSet<String> = cols.iter().cloned().collect();
            for ref_col in fe.get_referenced_columns() {
                read_cols.insert(ref_col);
            }
            let fields: Vec<arrow::datatypes::Field> = read_cols
                .iter()
                .filter_map(|name| full_schema.field_with_name(name).ok().cloned())
                .collect();
            Some(Arc::new(Schema::new(fields)))
        } else {
            target_schema.clone()
        };

        // 1. Try Index Read if filter is present
        let mut batches = Vec::new();
        let mut index_used = false;
        if let Some(ref fe) = filter_expr_opt {
            let and_filters = reader.rewrite_composite_filters(fe.extract_and_conditions());
            for qf in &and_filters {
                if let Ok(indexed_batches) = reader.query_index_first(qf, read_schema.clone()).await
                {
                    batches = indexed_batches;
                    index_used = true;
                    break;
                }
            }
        }

        // 2. Fallback to Full Scan when no index applied
        if !index_used {
            let stream = reader.stream_all(read_schema).await?;

            if let Some(filter_expr_owned) = filter_expr_opt {
                let target_schema_cloned = target_schema.clone();
                let filtered_stream = stream.filter_map(move |batch_res| {
                    let filter_expr_cloned = filter_expr_owned.clone();
                    let target_schema_inner = target_schema_cloned.clone();
                    async move {
                        let planner = QueryPlanner::new();
                        match batch_res {
                            Ok(b) => match planner.filter_expr(&b, &filter_expr_cloned) {
                                Ok(filtered) => {
                                    if filtered.num_rows() > 0 {
                                        Some(project_to_target_schema(
                                            &filtered,
                                            target_schema_inner.as_ref(),
                                        ))
                                    } else {
                                        None
                                    }
                                }
                                Err(e) => Some(Err(e)),
                            },
                            Err(e) => Some(Err(e)),
                        }
                    }
                });
                return Ok(filtered_stream.boxed());
            }
            return Ok(stream.boxed());
        }

        // 3. Apply post-filtering and final projection on indexed batches
        if let Some(filter_expr_owned) = filter_expr_opt {
            let target_schema_cloned = target_schema.clone();
            let stream = futures::stream::iter(batches.into_iter().map(Ok)).filter_map(
                move |batch_res: Result<RecordBatch>| {
                    let filter_expr_cloned = filter_expr_owned.clone();
                    let target_schema_inner = target_schema_cloned.clone();
                    async move {
                        let planner = QueryPlanner::new();
                        match batch_res {
                            Ok(b) => match planner.filter_expr(&b, &filter_expr_cloned) {
                                Ok(filtered) => {
                                    if filtered.num_rows() > 0 {
                                        Some(project_to_target_schema(
                                            &filtered,
                                            target_schema_inner.as_ref(),
                                        ))
                                    } else {
                                        None
                                    }
                                }
                                Err(e) => Some(Err(e)),
                            },
                            Err(e) => Some(Err(e)),
                        }
                    }
                },
            );
            Ok(stream.boxed())
        } else {
            let projected_batches: Vec<Result<RecordBatch>> = batches
                .into_iter()
                .map(|b| project_to_target_schema(&b, target_schema.as_ref()))
                .collect();
            Ok(futures::stream::iter(projected_batches).boxed())
        }
    }

    /// Read a specific split (with index acceleration)
    pub async fn read_split_async(
        &self,
        split: &Split,
        columns: Vec<String>,
        filter: Option<&str>,
    ) -> Result<futures::stream::BoxStream<'static, Result<RecordBatch>>> {
        let file_path = &split.file_path;
        let manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let (manifest, all_entries, _) = manager.load_latest_full().await.unwrap_or_default();
        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();
        let target_rel = crate::core::segment::relativize_against(&self.uri, file_path);
        let target_id = crate::core::segment::segment_id_from_path(&target_rel);

        let reader = if let Some(entry) = all_entries.iter().find(|e| {
            let e_rel = crate::core::segment::relativize_against(&self.uri, &e.file_path);
            e.file_path == *file_path
                || e_rel == target_rel
                || crate::core::segment::segment_id_from_path(&e_rel) == target_id
        }) {
            let mut r = self.segment_reader(entry)?;
            if let Some(ref s) = iceberg_schema {
                r = r.with_iceberg_schema(s.clone());
            }
            r
        } else {
            let (store, config) = if file_path.contains("://") {
                match url::Url::parse(file_path) {
                    Ok(url) => {
                        let scheme = url.scheme();
                        let store = if scheme == "file" {
                            let path_str = url.path();
                            let path = std::path::Path::new(path_str);
                            let parent = path.parent().unwrap_or(std::path::Path::new("/"));
                            let parent_uri = format!("file://{}", parent.to_string_lossy());
                            create_object_store(&parent_uri)?
                        } else {
                            create_object_store(file_path)?
                        };

                        let relative_path = if scheme == "file" {
                            let path = std::path::Path::new(url.path());
                            path.file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("wrapper")
                                .to_string()
                        } else {
                            let p = url.path();
                            p.trim_start_matches('/').to_string()
                        };
                        let seg_id = crate::core::segment::segment_id_from_path(&relative_path);
                        let config =
                            SegmentConfig::new("", seg_id).with_parquet_path(relative_path);
                        (store, config)
                    }
                    Err(_) => {
                        let s = create_object_store(file_path)?;
                        let seg_id = crate::core::segment::segment_id_from_path(file_path);
                        let config = SegmentConfig::new("", seg_id);
                        (s, config)
                    }
                }
            } else {
                let seg_id = crate::core::segment::segment_id_from_path(file_path);
                let config = SegmentConfig::new("", seg_id)
                    .with_parquet_path(file_path.clone())
                    .with_data_store(
                        self.data_store
                            .clone()
                            .unwrap_or_else(|| self.store.clone()),
                    );
                (self.store.clone(), config)
            };

            let mut r = HybridReader::new(config, store, &self.uri);
            if let Some(ref s) = iceberg_schema {
                r = r.with_iceberg_schema(s.clone());
            }
            r
        };

        use futures::StreamExt;

        let full_schema = if let Some(ref s) = iceberg_schema {
            Arc::new(s.to_arrow())
        } else {
            let s = self.arrow_schema();
            if s.fields().is_empty() {
                reader.get_arrow_schema().await.unwrap_or(s)
            } else {
                s
            }
        };

        // Resolve Target Schema (Projection)
        let target_schema = if columns.is_empty() {
            None
        } else {
            let fields: Vec<arrow::datatypes::Field> = columns
                .iter()
                .filter_map(|name| full_schema.field_with_name(name).ok().cloned())
                .collect();
            Some(Arc::new(Schema::new(fields)))
        };

        let filter_expr_opt = if let Some(filter_str) = filter {
            let parsed = FilterExpr::parse_sql(filter_str, full_schema.clone()).await?;
            Some(Arc::new(parsed.coerce_literals(&full_schema)))
        } else {
            None
        };

        let read_schema =
            if let (Some(_), Some(fe)) = (target_schema.as_ref(), filter_expr_opt.as_ref()) {
                let mut read_cols: std::collections::HashSet<String> =
                    columns.iter().cloned().collect();
                for ref_col in fe.get_referenced_columns() {
                    read_cols.insert(ref_col);
                }
                let fields: Vec<arrow::datatypes::Field> = read_cols
                    .iter()
                    .filter_map(|name| full_schema.field_with_name(name).ok().cloned())
                    .collect();
                Some(Arc::new(Schema::new(fields)))
            } else {
                target_schema.clone()
            };

        // Index acceleration path:
        // When a filter resolves cleanly through an index (even to 0 rows),
        // return the post-filtered indexed result directly rather than falling
        // through to an unfiltered row-group scan.
        let mut index_used = false;
        let mut indexed_batches = Vec::new();
        if let Some(ref fe) = filter_expr_opt {
            let and_filters = reader.rewrite_composite_filters(fe.extract_and_conditions());
            for qf in &and_filters {
                if let Ok(batches) = reader.query_index_first(qf, read_schema.clone()).await {
                    indexed_batches = batches;
                    index_used = true;
                    break;
                }
            }
        }

        if index_used {
            if let Some(fe) = filter_expr_opt {
                let planner = QueryPlanner::new();
                let mut owned_batches = Vec::new();
                for b in indexed_batches {
                    match planner.filter_expr(&b, &fe) {
                        Ok(filtered) if filtered.num_rows() > 0 => {
                            owned_batches
                                .push(project_to_target_schema(&filtered, target_schema.as_ref()));
                        }
                        Ok(_) => {}
                        Err(e) => owned_batches.push(Err(e)),
                    }
                }
                return Ok(futures::stream::iter(owned_batches).boxed());
            }
            let owned_batches: Vec<Result<RecordBatch>> = indexed_batches
                .into_iter()
                .map(|b| project_to_target_schema(&b, target_schema.as_ref()))
                .collect();
            return Ok(futures::stream::iter(owned_batches).boxed());
        }

        let stream = reader
            .stream_row_groups(Some(&split.row_group_ids), read_schema)
            .await?;

        if let Some(filter_expr_owned) = filter_expr_opt {
            let target_schema_cloned = target_schema.clone();
            let filtered_stream = stream.filter_map(move |batch_res| {
                let filter_expr_cloned = filter_expr_owned.clone();
                let target_schema_inner = target_schema_cloned.clone();
                async move {
                    let planner = QueryPlanner::new();
                    match batch_res {
                        Ok(b) => match planner.filter_expr(&b, &filter_expr_cloned) {
                            Ok(filtered) => {
                                if filtered.num_rows() > 0 {
                                    Some(project_to_target_schema(
                                        &filtered,
                                        target_schema_inner.as_ref(),
                                    ))
                                } else {
                                    None
                                }
                            }
                            Err(e) => Some(Err(e)),
                        },
                        Err(e) => Some(Err(e)),
                    }
                }
            });
            return Ok(filtered_stream.boxed());
        }

        Ok(stream.boxed())
    }

    fn build_table_statistics(
        manifest: &Manifest,
        all_entries: &[ManifestEntry],
        row_count: u64,
    ) -> TableStatistics {
        let total_size = all_entries.iter().map(|e| e.file_size_bytes).sum::<i64>() as u64;

        let mut scalar_idx = std::collections::HashSet::new();
        let mut vector_idx = std::collections::HashSet::new();

        for entry in all_entries {
            for idx in &entry.index_files {
                let col = &idx.column_name;
                if idx.index_category == "scalar" || idx.is_lexical() {
                    scalar_idx.insert(col.clone());
                } else if idx.index_category == "vector" || idx.index_category == "hnsw" {
                    vector_idx.insert(col.clone());
                }
            }
        }

        let current_segments = super::preload::bare_segment_ids(all_entries);
        for tidx in &manifest.table_indexes {
            if tidx.is_valid_base_for(&current_segments) && tidx.index_category == "vector" {
                vector_idx.insert(tidx.column_name.clone());
            }
        }

        let index_coverage = IndexCoverage {
            scalar_indexed_columns: scalar_idx.clone().into_iter().collect(),
            vector_indexed_columns: vector_idx.into_iter().collect(),
            inverted_indexed_columns: scalar_idx.into_iter().collect(),
            total_index_size_bytes: 0,
        };

        TableStatistics {
            row_count,
            file_count: all_entries.len(),
            total_size_bytes: total_size,
            index_coverage,
        }
    }

    // -----------------------------------------------------------------------
    // Table statistics
    // -----------------------------------------------------------------------

    /// Compute the logical row count of the current snapshot.
    ///
    /// The manifest's `record_count` is the physical row count of each Parquet
    /// data file, which is what merge-on-read leaves behind after updates and
    /// deletes. Position deletes / deletion vectors remove row IDs directly;
    /// Iceberg equality deletes remove rows whose key columns appear in the
    /// delete file, so those entries are counted by streaming the equality
    /// delete key columns (the same deletes `HybridReader` applies on read).
    async fn logical_row_count(
        &self,
        manifest: &Manifest,
        all_entries: &[ManifestEntry],
    ) -> Result<u64> {
        use futures::StreamExt;

        let physical_total: u64 = all_entries
            .iter()
            .map(|e| e.record_count.max(0) as u64)
            .sum();
        let has_deletes = !manifest.delete_files.is_empty()
            || all_entries.iter().any(|e| !e.delete_files.is_empty());
        if !has_deletes {
            return Ok(physical_total);
        }

        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();

        let mut logical_total = 0u64;
        for entry in all_entries {
            let physical = entry.record_count.max(0) as u64;
            if entry.delete_files.is_empty() {
                logical_total += physical;
                continue;
            }

            let mut reader = self.segment_reader(entry)?;
            if let Some(schema) = &iceberg_schema {
                reader = reader.with_iceberg_schema(schema.clone());
            }

            let equality_deletes = reader.load_equality_deletes().await?;
            if equality_deletes.is_empty() {
                let deleted = reader.load_merged_deletes().await?;
                let deleted_in_file = deleted
                    .iter()
                    .filter(|&pos| (pos as i64) < entry.record_count.max(0))
                    .count() as u64;
                logical_total += physical.saturating_sub(deleted_in_file);
            } else {
                // Equality deletes are keyed by column values, so row counts can
                // only be exact by applying them to the segment's key columns.
                // `stream_row_groups` applies both position and equality deletes;
                // an empty target schema projects only the equality key columns.
                let mut stream = reader
                    .stream_row_groups(
                        None,
                        Some(Arc::new(Schema::new(Vec::<arrow::datatypes::Field>::new()))),
                    )
                    .await?;
                while let Some(batch) = stream.next().await {
                    logical_total += batch?.num_rows() as u64;
                }
            }
        }
        Ok(logical_total)
    }

    /// Observability summary of the table (#169): logical + physical rows,
    /// file and byte counts, the partition distribution (top 20), index
    /// coverage, the current snapshot and a compaction hint.
    pub fn stats(&self) -> Result<TableStats> {
        self.runtime().block_on(self.stats_async())
    }

    /// Async [`Table::stats`].
    pub async fn stats_async(&self) -> Result<TableStats> {
        let manifest_manager = self.manifest_manager();
        let (manifest, all_entries, _) = manifest_manager.load_latest_full().await?;
        let row_count = self.logical_row_count(&manifest, &all_entries).await?;
        let base = Self::build_table_statistics(&manifest, &all_entries, row_count);

        let physical_row_count: u64 = all_entries
            .iter()
            .map(|e| e.record_count.max(0) as u64)
            .sum();

        // Unique data files (one file may be reachable through >1 entry).
        let data_file_count = all_entries
            .iter()
            .map(|e| e.file_path.as_str())
            .collect::<std::collections::HashSet<_>>()
            .len();

        // Delete files: the authoritative manifest list + any per-entry view.
        let delete_files: std::collections::HashSet<&str> = manifest
            .delete_files
            .iter()
            .map(|d| d.file_path.as_str())
            .chain(
                all_entries
                    .iter()
                    .flat_map(|e| e.delete_files.iter().map(|d| d.file_path.as_str())),
            )
            .collect();
        let delete_file_count = delete_files.len();

        // Manifests referenced by the latest manifest list (1 when direct).
        let manifest_file_count = match &manifest.manifest_list_path {
            Some(p) => manifest_manager
                .load_manifest_list(p)
                .await
                .map(|l| l.manifest_files.len())
                .unwrap_or(1),
            None => 1,
        };

        // Partition distribution.
        let mut part_map: std::collections::HashMap<String, (u64, usize, u64)> =
            std::collections::HashMap::new();
        for e in &all_entries {
            let key = if e.partition_values.is_empty() {
                String::new()
            } else {
                let mut kvs: Vec<String> = e
                    .partition_values
                    .iter()
                    .map(|(k, v)| format!("{}={}", k, v))
                    .collect();
                kvs.sort();
                kvs.join("/")
            };
            let agg = part_map.entry(key).or_default();
            agg.0 += e.record_count.max(0) as u64;
            agg.1 += 1;
            agg.2 += e.file_size_bytes.max(0) as u64;
        }
        let mut partitions: Vec<PartitionStats> = part_map
            .into_iter()
            .map(
                |(partition, (row_count, file_count, total_size_bytes))| PartitionStats {
                    partition,
                    row_count,
                    file_count,
                    total_size_bytes,
                },
            )
            .collect();
        partitions.sort_by_key(|p| std::cmp::Reverse(p.row_count));
        let partition_count = partitions.len();
        partitions.truncate(20);

        let data_bytes: u64 = all_entries
            .iter()
            .map(|e| e.file_size_bytes.max(0) as u64)
            .sum();
        let delete_bytes: u64 = manifest
            .delete_files
            .iter()
            .map(|d| d.file_size_bytes.max(0) as u64)
            .sum();
        let index_bytes = base.index_coverage.total_index_size_bytes;
        let total_size_bytes = data_bytes + index_bytes + delete_bytes;

        let current_snapshot = SnapshotInfo {
            version: manifest.version,
            timestamp_ms: manifest.timestamp_ms,
            parent_version: manifest.prev_version,
        };
        let snapshot_count = self
            .snapshots_async(None)
            .await
            .map(|v| v.len())
            .unwrap_or(1);

        let min_file = crate::core::compaction::CompactionOptions::default()
            .min_file_size_bytes
            .max(1) as u64;
        let avg_file = if data_file_count > 0 {
            data_bytes / data_file_count as u64
        } else {
            0
        };
        let needs_compaction = data_file_count > 1 && avg_file < min_file;

        Ok(TableStats {
            row_count,
            physical_row_count,
            data_file_count,
            delete_file_count,
            manifest_file_count,
            total_size_bytes,
            index_coverage: base.index_coverage,
            partition_count,
            partitions,
            current_snapshot,
            snapshot_count,
            needs_compaction,
            hardware: {
                let profile = crate::core::resources::HardwareProfile::global();
                HardwareStats {
                    memory_bytes: profile.memory_bytes,
                    cpus: profile.cpus,
                    memory_stream_gbs: profile.memory_stream_gbs,
                    storage_gen: profile.storage_gen,
                    cache_gb: crate::core::resources::cache_gb_from_env(),
                    search_p50_budget_ms: crate::core::resources::search_p50_budget_ms(),
                }
            },
        })
    }

    /// Snapshot (manifest version) history, newest first (#169).
    ///
    /// Walks the manifest parent chain from the version this handle reads (the
    /// head, or the pinned version) and returns up to `limit` snapshots.
    pub fn snapshots(&self, limit: Option<usize>) -> Result<Vec<SnapshotInfo>> {
        self.runtime().block_on(self.snapshots_async(limit))
    }

    /// Async [`Table::snapshots`].
    pub async fn snapshots_async(&self, limit: Option<usize>) -> Result<Vec<SnapshotInfo>> {
        let manager = self.manifest_manager();
        let (mut manifest, _v) = manager.load_latest().await?;
        let cap = limit.unwrap_or(usize::MAX);
        let mut out = Vec::new();
        loop {
            out.push(SnapshotInfo {
                version: manifest.version,
                timestamp_ms: manifest.timestamp_ms,
                parent_version: manifest.prev_version,
            });
            if out.len() >= cap {
                break;
            }
            let Some(parent) = manifest.prev_version else {
                break;
            };
            if parent == 0 || parent >= manifest.version {
                break;
            }
            match manager.load_version_skipping_missing(parent).await? {
                Some(m) => manifest = m,
                None => break,
            }
        }
        Ok(out)
    }

    /// Get table-level statistics (with index info)
    pub fn get_table_statistics(&self) -> Result<TableStatistics> {
        self.runtime().block_on(self.get_table_statistics_async())
    }

    /// Get table-level statistics (Asynchronous)
    pub async fn get_table_statistics_async(&self) -> Result<TableStatistics> {
        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let (manifest, all_entries, _) = manifest_manager.load_latest_full().await?;
        let row_count = self.logical_row_count(&manifest, &all_entries).await?;
        Ok(Self::build_table_statistics(
            &manifest,
            &all_entries,
            row_count,
        ))
    }

    // -----------------------------------------------------------------------
    // Snapshot segments
    // -----------------------------------------------------------------------

    /// Segment entries of the snapshot this handle reads.
    ///
    /// Resolved through `Table::manifest_manager` so a pinned handle reports
    /// the pinned version's segment set, the same one its queries read.
    pub async fn get_snapshot_segments(&self) -> Result<Vec<ManifestEntry>> {
        let (_, all_entries, _) = self.manifest_manager().load_latest_full().await?;
        Ok(all_entries)
    }

    /// The manifest and version this handle reads.
    ///
    /// `Table::manifest()` returns the manifest alone; the Python `manifest()`
    /// and `compaction` use this for the version as well. Building the manager
    /// here rather than through `ManifestManager::new` is what makes a pinned
    /// handle report the pinned version instead of the head.
    pub async fn get_snapshot_segments_with_version(&self) -> Result<(Manifest, u64)> {
        self.manifest_manager().load_latest().await
    }

    // -----------------------------------------------------------------------
    // Write buffer read
    // -----------------------------------------------------------------------

    /// Read from the in-memory write buffer with optional filter and projection.
    /// Used by `BenoDbExec` to include uncommitted data in SQL queries.
    pub fn read_write_buffer(
        &self,
        filter: Option<&QueryFilter>,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let expr = filter.map(|f| FilterExpr::DataFusion(f.to_expr()));
        self.read_write_buffer_expr(expr.as_ref(), columns)
    }

    /// Read from the in-memory write buffer using a full [`FilterExpr`],
    /// evaluating predicates before projecting requested `columns`.
    pub fn read_write_buffer_expr(
        &self,
        expr: Option<&FilterExpr>,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let batches = self.capture_write_buffer_batches();
        self.filter_write_buffer_batches(&batches, expr, columns)
    }

    /// Snapshot the not-yet-committed batches.
    ///
    /// Lock order matches every reader: `pending_commit` then `pending_writes`.
    /// Each batch appears here exactly once, because the flush moves batches out
    /// of `pending_writes` and into `PendingCommit::batches` in one critical
    /// section. A caller that *also* reads the manifest must pair the two reads
    /// (see [`Table::consistent_scan_view`]): otherwise a batch flushed between
    /// the manifest read and this call is visible twice — once from the new
    /// manifest and once from the still-`Staging` pending commit.
    fn capture_write_buffer_batches(&self) -> Vec<RecordBatch> {
        let pc_guard = self.commit_buffer.pending_commit.lock();
        let pending = self.commit_buffer.pending_writes.read();
        let mut combined = Vec::new();
        if let Some(pc) = pc_guard.as_ref()
            && pc.phase == super::CommitPhase::Staging
        {
            combined.extend(pc.batches.iter().cloned());
        }
        combined.extend(pending.iter().map(|p| p.batch.clone()));
        combined
    }

    /// Atomically capture the committed segments and the uncommitted write
    /// buffer for one query.
    ///
    /// This is the same protocol [`Table::read_expr_stream_async`] uses: read
    /// `buffer_epoch`, load the manifest, snapshot the pending state, read
    /// `buffer_epoch` again, and retry if it moved. A stable epoch across both
    /// reads proves no flush transitioned `Staging → ManifestCommitted` in
    /// between, so a row cannot appear in both halves of the result.
    ///
    /// Returns `(segments, write_buffer_batches, manifest_version)`.
    pub(crate) async fn consistent_scan_view(
        &self,
    ) -> Result<(
        Vec<crate::core::manifest::ManifestEntry>,
        Vec<RecordBatch>,
        u64,
    )> {
        use std::sync::atomic::Ordering;

        // A pinned handle (time-travel, #153: SQL `AS OF` / `at_version`) reads
        // that manifest version only — never the head and never the uncommitted
        // write buffer.
        if let Some(pinned) = self.pinned_version() {
            let manager = self.manifest_manager();
            let (_manifest, entries, version) = manager.load_latest_full().await?;
            tracing::debug!(
                "consistent_scan_view: pinned at version {pinned} (resolved {version})"
            );
            return Ok((entries, Vec::new(), version));
        }

        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        // Always read the durable head here, never `load_latest`'s cached version.
        //
        // The epoch pair only proves that no `Staging → ManifestCommitted`
        // transition happened *between* the two loads. It says nothing about the
        // manifest read itself: `LATEST_VERSION_CACHE` is process-wide, so after a
        // flush publishes v(N+1) and bumps the epoch, a reader that starts
        // afterwards can sample a stable epoch and still be served cached v(N),
        // while the write buffer has already been drained. The row exists in
        // neither half of the result and silently vanishes
        // (`pillar9_concurrent_reader_vs_flush_linearizability_stress`:
        // "committed id=113 vanished mid-flush"). A plan-time manifest read is
        // once per scan, so the LIST it costs is not worth a stale read.
        let mut force_direct = true;

        for attempt in 0..8usize {
            let epoch1 = self.commit_buffer.buffer_epoch.load(Ordering::SeqCst);

            let (version, segments) = if force_direct {
                match manifest_manager.load_latest_direct().await {
                    Ok((m, v)) => (v, manifest_manager.load_all_entries(&m).await?),
                    Err(_) => (0, self.list_segments_from_store().await.unwrap_or_default()),
                }
            } else {
                match manifest_manager.load_latest_full().await {
                    Ok((_, entries, v)) => (v, entries),
                    Err(_) => (0, self.list_segments_from_store().await.unwrap_or_default()),
                }
            };

            let (buffer, committed_ver) = {
                let pc_guard = self.commit_buffer.pending_commit.lock();
                let pending = self.commit_buffer.pending_writes.read();
                let mut combined = Vec::new();
                let mut committed_ver = None;
                if let Some(pc) = pc_guard.as_ref() {
                    if pc.phase == super::CommitPhase::Staging {
                        combined.extend(pc.batches.iter().cloned());
                    } else if let Some(cm) = pc.committed_manifest.as_ref() {
                        committed_ver = Some(cm.version);
                    }
                }
                combined.extend(pending.iter().map(|p| p.batch.clone()));
                (combined, committed_ver)
            };

            let epoch2 = self.commit_buffer.buffer_epoch.load(Ordering::SeqCst);
            let stale_manifest = committed_ver.is_some_and(|cv| version < cv);
            if (epoch1 != epoch2 || stale_manifest) && attempt < 7 {
                force_direct = true;
                continue;
            }
            return Ok((segments, buffer, version));
        }

        anyhow::bail!("Failed to obtain a linearizable scan snapshot during concurrent commit")
    }

    /// Filter and project an already-captured write-buffer batch set,
    /// evaluating predicates before projecting requested `columns`.
    pub fn filter_write_buffer_batches(
        &self,
        batches: &[RecordBatch],
        expr: Option<&FilterExpr>,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let mut result = Vec::new();
        if batches.is_empty() {
            return Ok(result);
        }

        let planner = QueryPlanner::new();
        let table_schema = self.arrow_schema();

        for batch in batches {
            let target_schema = if table_schema.fields().is_empty() {
                batch.schema()
            } else {
                table_schema.clone()
            };
            let aligned = if batch.schema() == target_schema {
                batch.clone()
            } else {
                let mut cols = Vec::with_capacity(target_schema.fields().len());
                for field in target_schema.fields() {
                    let col = if let Some(c) = batch.column_by_name(field.name()) {
                        c.clone()
                    } else {
                        arrow::array::new_null_array(field.data_type(), batch.num_rows())
                    };
                    cols.push(col);
                }
                RecordBatch::try_new(target_schema.clone(), cols)?
            };

            let coerced_expr = expr.map(|e| e.coerce_literals(&target_schema));

            // Evaluate filter BEFORE projecting columns so predicates on
            // non-projected columns work accurately.
            let filtered = if let Some(ref e) = coerced_expr {
                let out = planner.filter_expr(&aligned, e)?;
                if out.num_rows() == 0 {
                    continue;
                }
                out
            } else {
                aligned
            };

            let projected = if let Some(cols) = columns {
                let mut proj_fields = Vec::new();
                let mut proj_cols = Vec::new();
                for &name in cols {
                    if let Ok(idx) = filtered.schema().index_of(name) {
                        proj_fields.push(filtered.schema().field(idx).clone());
                        proj_cols.push(filtered.column(idx).clone());
                    }
                }
                let proj_schema = Arc::new(Schema::new(proj_fields));
                let mut opts = arrow::record_batch::RecordBatchOptions::default();
                opts.row_count = Some(filtered.num_rows());
                RecordBatch::try_new_with_options(proj_schema, proj_cols, &opts)?
            } else {
                filtered
            };

            if projected.num_rows() > 0 {
                result.push(projected);
            }
        }
        Ok(result)
    }
}

fn project_to_target_schema(
    batch: &RecordBatch,
    target_schema: Option<&Arc<Schema>>,
) -> Result<RecordBatch> {
    let Some(ts) = target_schema else {
        return Ok(batch.clone());
    };
    let mut fields = Vec::new();
    let mut cols = Vec::new();
    for field in ts.fields() {
        if let Ok(idx) = batch.schema().index_of(field.name()) {
            fields.push(batch.schema().field(idx).clone());
            cols.push(batch.column(idx).clone());
        }
    }
    let proj_schema = Arc::new(Schema::new(fields));
    let mut opts = arrow::record_batch::RecordBatchOptions::default();
    opts.row_count = Some(batch.num_rows());
    Ok(RecordBatch::try_new_with_options(proj_schema, cols, &opts)?)
}
