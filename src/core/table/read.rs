// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use anyhow::Result;
use arrow::array::{Array, Float32Array};
use arrow::record_batch::RecordBatch;
use futures::StreamExt;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::fluent::TableQuery;
use crate::core::index::VectorValue;
use crate::core::index::gpu::get_thread_gpu_context;
use crate::core::manifest::{IndexAlgorithm, IndexFile, Manifest, ManifestEntry};
use crate::core::planner::{FilterExpr, QueryFilter, QueryPlanner, VectorSearchParams};
use crate::core::query::{QueryConfig, VectorSearchRequest};
use arrow::datatypes::Schema;
use roaring::RoaringBitmap;

use super::Table;
use super::primary_key::PrimaryKeyFilter;
use crate::core::search::{
    FusedResult, HybridSearchConfig, HybridSearchCoordinator, HybridSearchOutcome,
    HybridSearchRows, KeywordSearchParams, ScoredResult,
};
use futures::stream::BoxStream;
use object_store::ObjectStoreExt as _;

/// Marker wrapper for Stage-2 `ClusterIndex` rescoring failures on live
/// manifest segments. Prevents the outer `cluster_index` fallback arm from
/// swallowing storage/path errors and silently returning `recall = 0.0` (#200).
#[derive(Debug)]
struct ClusterRescoreError(anyhow::Error);

impl std::fmt::Display for ClusterRescoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ClusterRescoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}

/// Coalesce a `RecordBatch` stream into batches of at least `batch_size` rows.
///
/// Scanner chunk sizes are chosen for I/O, not for downstream consumers: a
/// stream may deliver many small batches (e.g. one per row group / segment).
/// This re-chunks it: batches are concatenated until the accumulated row count
/// reaches `batch_size`; the remainder is flushed when the stream ends.
/// `batch_size` of 0 or 1 leaves the stream untouched.
pub fn coalesce_record_batch_stream(
    stream: BoxStream<'static, Result<RecordBatch>>,
    batch_size: usize,
) -> BoxStream<'static, Result<RecordBatch>> {
    if batch_size <= 1 {
        return stream;
    }
    let state = (stream, Vec::<RecordBatch>::new(), 0usize, false);
    Box::pin(futures::stream::unfold(
        state,
        move |(mut stream, mut buf, mut rows, mut eof)| async move {
            loop {
                if eof || rows >= batch_size {
                    if buf.is_empty() {
                        return None;
                    }
                    let schema = buf[0].schema();
                    let merged = if buf.len() == 1 {
                        let Some(single) = buf.pop() else {
                            return None;
                        };
                        single
                    } else {
                        match arrow::compute::concat_batches(&schema, &buf) {
                            Ok(m) => m,
                            Err(e) => return Some((Err(e.into()), (stream, Vec::new(), 0, true))),
                        }
                    };
                    return Some((Ok(merged), (stream, Vec::new(), 0, eof)));
                }
                match stream.next().await {
                    Some(Ok(b)) => {
                        rows += b.num_rows();
                        buf.push(b);
                    }
                    Some(Err(e)) => return Some((Err(e), (stream, Vec::new(), 0, true))),
                    None => eof = true,
                }
            }
        },
    ))
}

/// Restore hydrated rows to the rank order of the search that produced them.
///
/// `read_rows_by_id` addresses Parquet by row group and bitmap, so it returns
/// rows in physical row-id order. A kNN or RRF result set hydrated through it
/// would therefore come back sorted by file position rather than by relevance.
/// `rank_for_row` is aligned with the returned batch rows and carries the
/// caller's requested rank for each surviving row id; rows that were dropped
/// (deleted or filtered out) simply have no entry. The sort is stable, so
/// equal ranks retain batch order.
fn reorder_by_ranks(batch: RecordBatch, rank_for_row: &[usize]) -> Result<RecordBatch> {
    if rank_for_row.len() != batch.num_rows() {
        anyhow::bail!(
            "hydrated row rank map has {} entries for a {}-row batch",
            rank_for_row.len(),
            batch.num_rows()
        );
    }
    let mut order: Vec<usize> = (0..batch.num_rows()).collect();
    order.sort_by_key(|&i| rank_for_row[i]);
    if order.iter().enumerate().all(|(i, &j)| i == j) {
        return Ok(batch);
    }
    let indices =
        arrow::array::UInt32Array::from(order.into_iter().map(|i| i as u32).collect::<Vec<_>>());
    Ok(arrow::compute::take_record_batch(&batch, &indices)?)
}

fn validate_manifest_column(manifest: &Manifest, column: &str) -> Result<()> {
    let schema = manifest
        .schemas
        .iter()
        .find(|s| s.schema_id == manifest.current_schema_id)
        .or_else(|| manifest.schemas.last());
    if let Some(schema) = schema
        && !schema.fields.iter().any(|f| f.name == column)
    {
        anyhow::bail!("Column '{column}' not found in table schema");
    }
    Ok(())
}

/// Default IVF probe count for a table-level vector index.
///
/// Scales with the cluster count so small indexes probe most clusters (recall
/// parity with a flat HNSW graph) while large indexes stay bounded:
/// `sqrt(n_lists) * 5`, clamped to `[16, n_lists]`. The old fixed default of
/// 16 probed only ~36% of a 44-cluster index and capped `lastfm-64-dot` recall
/// at 0.90; probing 33 recovers 0.987.
enum ClusterDeleteResolution {
    None,
    PositionDeletes(Arc<crate::core::index::cluster_index::ClusterDeleteSet>),
    UnsupportedFallback,
}

enum ClusterRowFilterResolution {
    None,
    Empty,
    Filter(Arc<crate::core::index::cluster_index::ClusterRowFilter>),
    UnsupportedFallback,
}

/// Returns `true` when all manifest and per-entry delete files are position
/// deletes or deletion vectors attached to at least one manifest entry.
/// Equality deletes and unlinked manifest delete files bypass `ClusterIndex`.
fn cluster_index_deletes_supported(
    manifest: &crate::core::manifest::Manifest,
    all_entries: &[ManifestEntry],
) -> bool {
    if manifest.delete_files.is_empty() && all_entries.iter().all(|e| e.delete_files.is_empty()) {
        return true;
    }
    let mut attached_paths: HashSet<&str> = HashSet::new();
    for entry in all_entries {
        for df in &entry.delete_files {
            if matches!(
                df.content,
                crate::core::manifest::DeleteContent::Equality { .. }
            ) {
                return false;
            }
            attached_paths.insert(df.file_path.as_str());
        }
    }
    for df in &manifest.delete_files {
        if matches!(
            df.content,
            crate::core::manifest::DeleteContent::Equality { .. }
        ) {
            return false;
        }
        if !attached_paths.contains(df.file_path.as_str()) {
            return false;
        }
    }
    true
}

fn default_probes(n_lists: usize) -> usize {
    if n_lists == 0 {
        return 16;
    }
    (((n_lists as f64).sqrt() as usize) * 5)
        .max(16)
        .min(n_lists)
}

/// Derive the global probe budget for [`TableVectorRouter`] on the per-segment
/// HNSW-IVF fallback path using the hardware profile and latency budget.
///
/// Only centroids and rows belonging to `allowed_seg_ids` are counted so
/// partition- or stats-pruned queries stay accurate. Filtered queries apply the
/// same `max(20).min(n_lists)` floor as `scan/mod.rs`.
fn router_allowed_list_count(
    router: &crate::core::index::vector_router::TableVectorRouter,
    allowed_seg_ids: &HashSet<String>,
) -> usize {
    router
        .segment_indices
        .iter()
        .filter(|(seg, _)| allowed_seg_ids.contains(seg))
        .map(|(_, indices)| indices.len())
        .sum()
}

fn derived_router_probes(
    entries: &[ManifestEntry],
    column: &str,
    router: &crate::core::index::vector_router::TableVectorRouter,
    allowed_seg_ids: &HashSet<String>,
    filtered: bool,
) -> usize {
    let n_lists = router_allowed_list_count(router, allowed_seg_ids);
    if n_lists == 0 {
        return 0;
    }
    let routed_segs: HashSet<&str> = router
        .segment_indices
        .iter()
        .filter(|(seg, _)| allowed_seg_ids.contains(seg))
        .map(|(seg, _)| seg.as_str())
        .collect();
    let rows: usize = entries
        .iter()
        .filter(|e| routed_segs.contains(crate::core::segment::segment_id_from_path(&e.file_path)))
        .map(|e| e.record_count.max(0) as usize)
        .sum();
    let algorithm = entries
        .iter()
        .flat_map(|e| &e.index_files)
        .find(|idx| idx.index_category == "vector" && idx.column_name == column)
        .map(|idx| idx.algorithm.as_str())
        .unwrap_or("hnsw_f32");
    let derived = crate::core::resources::derived_probes_for_index(
        n_lists, rows, algorithm, router.dim,
        1, // router allocates one global probe budget across all routed segments
    );
    if filtered {
        derived.max(20).min(n_lists)
    } else {
        derived
    }
}

fn merge_cluster_and_buffer_batches(
    batches: Vec<RecordBatch>,
    columns: Option<&[&str]>,
    table_schema: &arrow::datatypes::SchemaRef,
    k: usize,
) -> Result<RecordBatch> {
    let mut expected_fields: Vec<std::sync::Arc<arrow::datatypes::Field>> =
        if let Some(cols) = columns {
            cols.iter()
                .filter_map(|name| {
                    table_schema
                        .column_with_name(name)
                        .map(|(_, f)| std::sync::Arc::new(f.clone()))
                })
                .collect()
        } else {
            table_schema
                .fields()
                .iter()
                .map(|f| std::sync::Arc::new(f.as_ref().clone()))
                .collect()
        };
    if !expected_fields.iter().any(|f| f.name() == "distance") {
        expected_fields.push(std::sync::Arc::new(arrow::datatypes::Field::new(
            "distance",
            arrow::datatypes::DataType::Float32,
            false,
        )));
    }
    let expected_schema = std::sync::Arc::new(arrow::datatypes::Schema::new(expected_fields));

    let mut conformed = Vec::with_capacity(batches.len());
    for batch in batches {
        if batch.num_rows() == 0 {
            continue;
        }
        if batch.schema() == expected_schema {
            conformed.push(batch);
            continue;
        }
        let mut new_columns = Vec::with_capacity(expected_schema.fields().len());
        for field in expected_schema.fields() {
            if let Some(col) = batch.column_by_name(field.name()) {
                if col.data_type() != field.data_type() {
                    new_columns.push(arrow::compute::cast(col, field.data_type())?);
                } else {
                    new_columns.push(col.clone());
                }
            } else {
                new_columns.push(arrow::array::new_null_array(
                    field.data_type(),
                    batch.num_rows(),
                ));
            }
        }
        conformed.push(RecordBatch::try_new(expected_schema.clone(), new_columns)?);
    }

    let combined = arrow::compute::concat_batches(&expected_schema, &conformed)?;
    if combined.num_rows() <= 1 && combined.num_rows() <= k {
        return Ok(combined);
    }
    let dist_col = combined
        .column_by_name("distance")
        .and_then(|c| c.as_any().downcast_ref::<arrow::array::Float32Array>())
        .ok_or_else(|| anyhow::anyhow!("distance column missing or not Float32"))?;
    let mut order: Vec<u32> = (0..combined.num_rows() as u32).collect();
    order.sort_by(|&a, &b| {
        let da = if dist_col.is_null(a as usize) {
            f32::INFINITY
        } else {
            dist_col.value(a as usize)
        };
        let db = if dist_col.is_null(b as usize) {
            f32::INFINITY
        } else {
            dist_col.value(b as usize)
        };
        da.total_cmp(&db)
    });
    order.truncate(k);
    let idx_arr = arrow::array::UInt32Array::from(order);
    let taken_cols = combined
        .columns()
        .iter()
        .map(|c| arrow::compute::take(c.as_ref(), &idx_arr, None))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new(expected_schema, taken_cols)?)
}

fn search_memory_buffer_batches(
    batches: &[RecordBatch],
    mem_idx: &crate::core::index::memory::InMemoryVectorIndex,
    vs_params_list: &[VectorSearchParams],
    expr: Option<&FilterExpr>,
    columns: Option<&[&str]>,
    table_schema: &arrow::datatypes::SchemaRef,
) -> Result<Option<RecordBatch>> {
    search_memory_buffer_batches_inner(
        batches,
        mem_idx,
        vs_params_list,
        expr,
        columns,
        table_schema,
        None,
    )
}

fn search_memory_buffer_batches_with_metric(
    batches: &[RecordBatch],
    mem_idx: &crate::core::index::memory::InMemoryVectorIndex,
    vs_params_list: &[VectorSearchParams],
    metric: crate::core::index::VectorMetric,
    expr: Option<&FilterExpr>,
    columns: Option<&[&str]>,
    table_schema: &arrow::datatypes::SchemaRef,
) -> Result<Option<RecordBatch>> {
    search_memory_buffer_batches_inner(
        batches,
        mem_idx,
        vs_params_list,
        expr,
        columns,
        table_schema,
        Some(metric),
    )
}

fn search_memory_buffer_batches_inner(
    batches: &[RecordBatch],
    mem_idx: &crate::core::index::memory::InMemoryVectorIndex,
    vs_params_list: &[VectorSearchParams],
    expr: Option<&FilterExpr>,
    columns: Option<&[&str]>,
    table_schema: &arrow::datatypes::SchemaRef,
    metric: Option<crate::core::index::VectorMetric>,
) -> Result<Option<RecordBatch>> {
    if batches.is_empty() {
        return Ok(None);
    }

    let filter_bitmap = if let Some(e) = expr {
        let mut bitmap = RoaringBitmap::new();
        let mut offset = 0usize;
        let planner = QueryPlanner::new();
        for batch in batches {
            let aligned = if batch.schema() == *table_schema {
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
            if let Ok(mask) = planner.evaluate_expr(&aligned, e) {
                for i in 0..aligned.num_rows() {
                    if mask.value(i) {
                        bitmap.insert((offset + i) as u32);
                    }
                }
            }
            offset += aligned.num_rows();
        }
        Some(bitmap)
    } else {
        None
    };

    let mut memory_hits = Vec::new();
    for vs_params in vs_params_list {
        let hits = match metric {
            Some(m) => {
                mem_idx.search_with_metric(&vs_params.query, vs_params.k, m, filter_bitmap.as_ref())
            }
            None => mem_idx.search(&vs_params.query, vs_params.k, filter_bitmap.as_ref()),
        };
        memory_hits.extend(hits);
    }

    if memory_hits.is_empty() {
        return Ok(None);
    }

    let batch_offsets: Vec<usize> = batches
        .iter()
        .scan(0, |state, b| {
            let start = *state;
            *state += b.num_rows();
            Some(start)
        })
        .collect();

    let first_schema = batches[0].schema();
    let schemas_differ = batches.iter().any(|b| b.schema() != first_schema);
    let target_concat_schema = if schemas_differ {
        table_schema.clone()
    } else {
        first_schema
    };

    let mut result_rows = Vec::new();
    let mut kept_distances = Vec::with_capacity(memory_hits.len());
    for (id, dist) in &memory_hits {
        for (i, offset) in batch_offsets.iter().enumerate().rev() {
            if *id >= *offset {
                let row_idx = *id - offset;
                if i < batches.len() && row_idx < batches[i].num_rows() {
                    let slice = batches[i].slice(row_idx, 1);
                    let aligned_slice = if slice.schema() == target_concat_schema {
                        slice
                    } else {
                        let mut cols = Vec::with_capacity(target_concat_schema.fields().len());
                        for field in target_concat_schema.fields() {
                            let col = if let Some(c) = slice.column_by_name(field.name()) {
                                c.clone()
                            } else {
                                arrow::array::new_null_array(field.data_type(), slice.num_rows())
                            };
                            cols.push(col);
                        }
                        RecordBatch::try_new(target_concat_schema.clone(), cols)
                            .unwrap_or_else(|_| slice.clone())
                    };
                    result_rows.push(aligned_slice);
                    kept_distances.push(*dist);
                }
                break;
            }
        }
    }

    if result_rows.is_empty() {
        return Ok(None);
    }

    let mem_batch = arrow::compute::concat_batches(
        &target_concat_schema,
        result_rows.iter().collect::<Vec<&RecordBatch>>(),
    )?;

    let projected_batch = if let Some(cols) = columns {
        let indices: Vec<usize> = cols
            .iter()
            .filter_map(|name| mem_batch.schema().index_of(name).ok())
            .collect();
        mem_batch.project(&indices).unwrap_or(mem_batch.clone())
    } else {
        mem_batch
    };

    let projected_schema = projected_batch.schema();
    let mut new_fields = projected_schema.fields().to_vec();
    new_fields.push(std::sync::Arc::new(arrow::datatypes::Field::new(
        "distance",
        arrow::datatypes::DataType::Float32,
        false,
    )));
    let new_schema = std::sync::Arc::new(arrow::datatypes::Schema::new(new_fields));

    let mut new_columns = projected_batch.columns().to_vec();
    let distance_array = arrow::array::Float32Array::from(kept_distances);
    new_columns.push(std::sync::Arc::new(distance_array));

    Ok(RecordBatch::try_new(new_schema, new_columns).ok())
}

impl Table {
    pub fn read(
        &self,
        filter: Option<&str>,
        vector_filters: Option<Vec<VectorSearchParams>>,
    ) -> Result<Vec<RecordBatch>> {
        self.runtime()
            .block_on(self.read_async(filter, vector_filters, None))
    }

    pub fn read_with_columns(
        &self,
        filter: Option<&str>,
        vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Vec<String>,
    ) -> Result<Vec<RecordBatch>> {
        let columns_refs: Vec<&str> = columns.iter().map(|s| s.as_str()).collect();
        self.runtime()
            .block_on(self.read_async(filter, vector_filters, Some(&columns_refs)))
    }

    #[tracing::instrument(skip(self))]
    pub async fn sql(&self, query: &str) -> Result<Vec<RecordBatch>> {
        use crate::core::sql::BenoDbTableProvider;
        use crate::core::sql::optimizer::VectorSearchConfig;
        use datafusion::prelude::{SessionConfig, SessionContext};

        // Apply any `/*+ ... */` optimizer hints to the session configuration
        // so the vector-search optimizer rule can pick them up.
        let mut session_config = SessionConfig::new();
        if let Some(hints) = VectorSearchConfig::extract_sql_hints(query) {
            let vs_config = VectorSearchConfig::from_sql_hints(&hints)?;
            session_config.options_mut().extensions.insert(vs_config);
        }

        let mut ctx = SessionContext::new_with_config(session_config);
        // Register the full custom function surface (vector scalar UDFs, vector
        // aggregates, JSON UDFs, and graph UDAFs). Without this, connector
        // pass-through queries (`option("query", "SELECT vector_sum(...) ...")`)
        // fail with "Invalid function" because this ad-hoc context is separate
        // from the engine's primary `BenoDbSession`.
        crate::core::sql::udf::register_all_custom_udfs(&mut ctx);
        // Graph traversal table functions (`FROM graph_neighbors(...)`).
        crate::core::sql::graph_udf::register_graph_table_functions(&mut ctx);
        crate::core::sql::subscribe_table_function::register_subscribe_table_functions(&mut ctx);
        crate::core::sql::metadata_table_functions::register_metadata_table_functions(&mut ctx);
        let _ = crate::core::sql::vector_operators::register_vector_operators(&mut ctx);
        let provider = Arc::new(BenoDbTableProvider::new(Arc::new(self.clone())));
        ctx.register_table("t", provider)?;
        let df = ctx.sql(query).await?;
        Ok(df.collect().await?)
    }

    /// Runs `query` with several tables registered under explicit aliases.
    ///
    /// <p>This is the multi-table counterpart of [`Table::sql`], which registers
    /// exactly one table as `t`. Functions that need a document table and an
    /// edge table in the same statement (for example a graph-expanded RAG
    /// lookup) pass `[("t", docs_uri), ("e", edges_uri)]` and then reference
    /// `t` and `'e'` in the query.</p>
    #[tracing::instrument(skip(self, tables))]
    pub async fn sql_multi(
        &self,
        tables: Vec<(String, String)>,
        query: &str,
    ) -> Result<Vec<RecordBatch>> {
        use crate::core::sql::BenoDbTableProvider;
        use crate::core::sql::optimizer::VectorSearchConfig;
        use datafusion::prelude::{SessionConfig, SessionContext};

        if tables.is_empty() {
            anyhow::bail!("sql_multi requires at least one table alias");
        }

        let mut session_config = SessionConfig::new();
        if let Some(hints) = VectorSearchConfig::extract_sql_hints(query) {
            let vs_config = VectorSearchConfig::from_sql_hints(&hints)?;
            session_config.options_mut().extensions.insert(vs_config);
        }

        let mut ctx = SessionContext::new_with_config(session_config);
        // Same function surface as `sql()`: without it, `graph_neighbors(...)`,
        // the distance UDFs, and the vector operators are all unresolved.
        crate::core::sql::udf::register_all_custom_udfs(&mut ctx);
        crate::core::sql::graph_udf::register_graph_table_functions(&mut ctx);
        crate::core::sql::subscribe_table_function::register_subscribe_table_functions(&mut ctx);
        crate::core::sql::metadata_table_functions::register_metadata_table_functions(&mut ctx);
        let _ = crate::core::sql::vector_operators::register_vector_operators(&mut ctx);

        for (alias, uri) in tables {
            let referenced = Table::new_async(uri).await?;
            let provider = Arc::new(BenoDbTableProvider::new(Arc::new(referenced)));
            ctx.register_table(alias.as_str(), provider)?;
        }

        let df = ctx.sql(query).await?;
        Ok(df.collect().await?)
    }

    #[tracing::instrument(skip(self, filter_str, vector_filters, columns))]
    pub async fn read_async(
        &self,
        filter_str: Option<&str>,
        vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        self.read_with_config_async(
            filter_str,
            vector_filters,
            columns,
            self.query_config.clone(),
        )
        .await
    }

    pub async fn read_stream_async(
        &self,
        filter_str: Option<&str>,
        vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Option<&[&str]>,
    ) -> Result<BoxStream<'static, Result<RecordBatch>>> {
        self.read_with_config_stream_async(
            filter_str,
            vector_filters,
            columns,
            self.query_config.clone(),
        )
        .await
    }

    pub async fn read_with_config_stream_async(
        &self,
        filter_str: Option<&str>,
        vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Option<&[&str]>,
        config: QueryConfig,
    ) -> Result<BoxStream<'static, Result<RecordBatch>>> {
        let expr = match filter_str {
            Some(f) => {
                let schema = self.arrow_schema();
                Some(FilterExpr::parse_sql(f, schema).await?)
            }
            _ => None,
        };
        self.read_expr_stream_async(expr, vector_filters, columns, config, filter_str)
            .await
    }

    pub fn query(&self) -> TableQuery<'_> {
        TableQuery::new(self)
    }

    /// Generate a detailed execution plan with hit counts and pruning stats
    pub async fn explain(
        &self,
        filter_str: Option<&str>,
        vector_params: Option<Vec<VectorSearchParams>>,
    ) -> String {
        let manifest_manager = self.manifest_manager();
        let (manifest, all_entries, version) = manifest_manager
            .load_latest_full()
            .await
            .unwrap_or((crate::core::manifest::Manifest::default(), Vec::new(), 0));
        let total_rows_table: usize = all_entries.iter().map(|e| e.record_count as usize).sum();
        let total_segments_table = all_entries.len();

        let mut plan = Vec::new();
        let divider = "-".repeat(60);
        plan.push(divider.clone());
        plan.push(format!("BENOSTREAM QUERY PLAN [Table: {}]", self.uri));

        // 1. Initial Pruning (Partition & Stats)
        let expr = if let Some(f) = filter_str {
            FilterExpr::parse_sql(f, self.arrow_schema()).await.ok()
        } else {
            None
        };

        let planner = QueryPlanner::new();
        let pruned_entries: Vec<(ManifestEntry, Option<IndexFile>)> = if version > 0 {
            planner.prune_entries(&all_entries, expr.as_ref(), vector_params.as_ref())
        } else {
            all_entries.iter().map(|e| (e.clone(), None)).collect()
        };

        let scanned_segments = pruned_entries.len();
        let scanned_rows: usize = pruned_entries
            .iter()
            .map(|(e, _)| e.record_count as usize)
            .sum();

        plan.push("Context Selection:".to_string());
        plan.push(format!(
            "  -> Total Table Scope: {} rows in {} segments",
            total_rows_table, total_segments_table
        ));
        if scanned_segments < total_segments_table {
            plan.push(format!(
                "  -> Pruning Activity: {} segments pruned via Partition/Stats mapping",
                total_segments_table - scanned_segments
            ));

            // Reason breakdown: which rule ruled each pruned segment out. An
            // entry is pruned as soon as any sub-filter rules it out, so we
            // report the first matching reason — the same precedence the scan
            // itself uses. Metrics are suppressed here: EXPLAIN must not
            // inflate the operational pruning counters.
            if let Some(ref e) = expr {
                let sub_filters = e.extract_and_conditions();
                let mut reasons: std::collections::HashMap<&'static str, usize> =
                    std::collections::HashMap::new();
                for entry in &all_entries {
                    if let Some(reason) = sub_filters
                        .iter()
                        .find_map(|f| planner.classify_condition(entry, f, false))
                    {
                        *reasons.entry(reason.label()).or_insert(0) += 1;
                    }
                }
                let mut pairs: Vec<(&'static str, usize)> = reasons.into_iter().collect();
                pairs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
                for (label, count) in pairs {
                    plan.push(format!("       - {} segment(s): {}", count, label));
                }
            }
        }
        plan.push(format!(
            "  -> Execution Scope: {} rows in {} segments",
            scanned_rows, scanned_segments
        ));
        plan.push("".to_string());

        // 2. Index Dry-run of Filters
        let mut scalar_hits = scanned_rows;
        let mut access_paths = Vec::new();
        let mut index_pruned_segments = 0usize;

        if let Some(ref e) = expr {
            let sub_filters = e.extract_and_conditions();
            let mut total_hits = 0;

            // Logical index configuration records whether a lexical Puffin blob
            // is a scalar bitmap rather than a full-text inverted index.
            let explain_schema = manifest
                .schemas
                .iter()
                .find(|s| s.schema_id == manifest.current_schema_id)
                .or_else(|| manifest.schemas.last());
            let column_is_bitmap = |col: &str| {
                explain_schema
                    .and_then(|s| s.fields.iter().find(|f| f.name == col))
                    .map(|f| {
                        f.indexes.iter().any(|a| {
                            matches!(
                                a,
                                IndexAlgorithm::Bitmap | IndexAlgorithm::CompositeBitmap { .. }
                            )
                        })
                    })
                    .unwrap_or(false)
            };
            let column_is_bm25 = |col: &str| {
                explain_schema
                    .and_then(|s| s.fields.iter().find(|f| f.name == col))
                    .map(|f| {
                        f.indexes
                            .iter()
                            .any(|a| matches!(a, IndexAlgorithm::Bm25 { .. }))
                    })
                    .unwrap_or(false)
            };

            // Map to track which index type was used for each sub-filter
            let mut filter_index_types: HashMap<String, HashSet<&'static str>> = HashMap::new();

            for (entry, _) in &pruned_entries {
                let Ok(mut reader) = self.segment_reader(entry) else {
                    total_hits += entry.record_count as usize;
                    continue;
                };
                if let Some(schema) = explain_schema {
                    reader = reader.with_iceberg_schema(schema.clone());
                }

                let mut seg_bm: Option<roaring::RoaringBitmap> = None;
                for sub_f in &sub_filters {
                    // Report the access path from the manifest's `index_files` —
                    // the same source of truth the reader uses
                    // (`HybridReader::get_scalar_filter_bitmap`). Do NOT glob the
                    // filesystem: the writer's naming convention is the manifest's
                    // `file_path`, and a glob can silently miss it.
                    let path = entry
                        .index_files
                        .iter()
                        .find(|f| {
                            (f.is_lexical()
                                || f.index_category == "bitmap"
                                || f.index_category == "scalar")
                                && f.column_name == sub_f.column.as_str()
                        })
                        .map(|f| {
                            if column_is_bm25(&sub_f.column) {
                                "BM25 Inverted Index"
                            } else if column_is_bitmap(&sub_f.column)
                                || f.index_category == "bitmap"
                                || f.index_category == "scalar"
                            {
                                "Bitmap Index (Puffin)"
                            } else {
                                match f.index_category.as_str() {
                                    "bm25" => "BM25 Inverted Index",
                                    "lexical" | "inverted" => "Inverted Index (Parquet)",
                                    _ => "Full Scan",
                                }
                            }
                        })
                        .unwrap_or("Full Scan");
                    filter_index_types
                        .entry(sub_f.column.clone())
                        .or_default()
                        .insert(path);
                }

                let rewritten_filters = reader.rewrite_composite_filters(sub_filters.clone());
                for sub_f in &rewritten_filters {
                    if let Ok(Some(bm)) = reader.get_scalar_filter_bitmap(sub_f).await {
                        match seg_bm {
                            Some(ref mut existing) => *existing &= bm,
                            None => seg_bm = Some(bm),
                        }
                    }
                }

                if let Some(bm) = seg_bm {
                    if bm.is_empty() {
                        index_pruned_segments += 1;
                    }
                    total_hits += bm.len() as usize;
                } else {
                    total_hits += entry.record_count as usize;
                }
            }
            scalar_hits = total_hits;

            for sub_f in &sub_filters {
                let paths: Vec<&'static str> = filter_index_types
                    .get(&sub_f.column)
                    .map(|s: &HashSet<&'static str>| s.iter().cloned().collect())
                    .unwrap_or_else(|| vec!["Scan"]);
                access_paths.push(format!(
                    "  -> Filter (col: {}, op: {}, access: {})",
                    sub_f.column,
                    sub_f.op_to_string(),
                    paths.join(", ")
                ));
            }
        }

        // 3. Scalar Plan (First: Pre-filter the dataset)
        if !access_paths.is_empty() {
            plan.push("Scalar Execution:".to_string());
            for path in access_paths {
                plan.push(path);
            }
            let pct = if scanned_rows > 0 {
                (scalar_hits as f32 / scanned_rows as f32) * 100.0
            } else {
                0.0
            };
            plan.push(format!(
                "     [Selectivity: {} / {} rows ({:.2}%)]",
                scalar_hits, scanned_rows, pct
            ));
            if index_pruned_segments > 0 {
                plan.push(format!(
                    "     [Index Prune: {} of {} segment(s) have zero matching rows and are skipped]",
                    index_pruned_segments, scanned_segments
                ));
            }
            plan.push("".to_string());
        }

        // 4. Vector Plan (Second: Vector search on pre-filtered rows)
        if let Some(ref vss) = vector_params {
            plan.push("Vector Execution:".to_string());
            for vs in vss {
                plan.push(format!(
                    "  -> VectorSearch (col: {}, k: {}, metric: {:?})",
                    vs.column, vs.k, vs.metric
                ));
            }

            // Report the access path from the manifest's `index_files` — the
            // same source of truth the search path uses (see
            // `reader/scan.rs::vector_search`). Do NOT glob the filesystem:
            // quantized indexes are written as
            // `{seg}.{col}.tq8.cluster_*.hnsw.graph`, so a `{seg}.{col}.cluster_*`
            // glob silently misses them and misreports a full scan.
            let mut access_mode = "Brute Force Scan (No Index)";
            let cluster_deletes_ok = cluster_index_deletes_supported(&manifest, &all_entries);
            let current_segments = super::preload::bare_segment_ids(&all_entries);
            let algo_label = |alg: &str| match alg.strip_prefix("cluster_").unwrap_or(alg) {
                "tq8" | "hnsw_tq8" => "HNSW-TQ8 Cluster Index",
                "tq4" | "hnsw_tq4" => "HNSW-TQ4 Cluster Index",
                "sq8" | "hnsw_sq8" => "HNSW-SQ8 Cluster Index",
                "pq" | "hnsw_pq" => "HNSW-PQ Cluster Index",
                _ => "HNSW-IVF Cluster Index",
            };
            for vs in vss {
                if expr.is_none()
                    && cluster_deletes_ok
                    && let Some(tidx) = manifest.table_indexes.iter().find(|t| {
                        t.index_category == "vector"
                            && t.column_name == vs.column.as_str()
                            && t.is_valid_base_for(&current_segments)
                    })
                {
                    access_mode = algo_label(&tidx.algorithm);
                    break;
                }
                if let Some(f) = pruned_entries
                    .iter()
                    .flat_map(|(e, _)| e.index_files.iter())
                    .find(|f| f.index_category == "vector" && f.column_name == vs.column.as_str())
                {
                    access_mode = algo_label(&f.algorithm);
                    break;
                }
            }
            plan.push(format!(
                "     [Access: {}] [Eligibility: {} rows]",
                access_mode, scalar_hits
            ));
            plan.push("".to_string());
        }

        plan.push("Final Retrieval:".to_string());
        plan.push(format!(
            "  -> ParallelRead (threads: {}, format: Parquet)",
            self.query_config.max_parallel_readers.unwrap_or(16)
        ));
        plan.push(divider);

        plan.join("\n")
    }

    pub fn filter(&self, expr: &str) -> TableQuery<'_> {
        TableQuery::new(self).filter(expr)
    }

    #[tracing::instrument(skip(self))]
    pub async fn read_with_config_async(
        &self,
        filter_str: Option<&str>,
        vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Option<&[&str]>,
        config: QueryConfig,
    ) -> Result<Vec<RecordBatch>> {
        let expr = match filter_str {
            Some(f) => {
                let schema = self.arrow_schema();
                Some(FilterExpr::parse_sql(f, schema).await?)
            }
            _ => None,
        };
        self.read_expr_with_config_async(expr, vector_filters, columns, config, filter_str)
            .await
    }

    pub async fn read_expr_with_config_async(
        &self,
        expr: Option<FilterExpr>,
        vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Option<&[&str]>,
        config: QueryConfig,
        filter_str: Option<&str>,
    ) -> Result<Vec<RecordBatch>> {
        let stream = self
            .read_expr_stream_async(expr, vector_filters, columns, config, filter_str)
            .await?;
        let results: Vec<Result<RecordBatch>> = stream.collect().await;
        results.into_iter().collect()
    }

    pub async fn read_expr_stream_async(
        &self,
        expr: Option<FilterExpr>,
        mut vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Option<&[&str]>,
        config: QueryConfig,
        filter_str: Option<&str>,
    ) -> Result<BoxStream<'static, Result<RecordBatch>>> {
        use futures::StreamExt;

        let manifest_manager = self.manifest_manager();
        let need_mem_index = vector_filters.is_some();
        // Read the durable head, not `load_latest`'s cached version. The epoch pair
        // below only detects a `Staging → ManifestCommitted` transition that happens
        // *between* the two loads; it cannot detect that the manifest read itself was
        // served from the process-wide `LATEST_VERSION_CACHE`. Once a flush has
        // published v(N+1), bumped the epoch and drained the write buffer, a reader
        // starting afterwards samples a stable epoch, is handed cached v(N), and
        // finds the committed row in neither half of the result — it vanishes
        // (`pillar9_concurrent_reader_vs_flush_linearizability_stress`).
        let mut force_direct = true;
        let (manifest, all_entries, version, staging_snap, active_snap) = {
            let mut resolved = None;
            for attempt in 0..8usize {
                let epoch1 = self
                    .commit_buffer
                    .buffer_epoch
                    .load(std::sync::atomic::Ordering::SeqCst);
                let (m, e, v) = if force_direct {
                    match manifest_manager
                        .load_latest_direct_full_arc_pruned(expr.as_ref())
                        .await
                    {
                        Ok(full) => full,
                        Err(_) => {
                            if manifest_manager.exists().await.unwrap_or(false) {
                                (
                                    Arc::new(crate::core::manifest::Manifest::default()),
                                    Arc::new(Vec::new()),
                                    0,
                                )
                            } else {
                                let segments =
                                    self.list_segments_from_store().await.unwrap_or_default();
                                (
                                    Arc::new(crate::core::manifest::Manifest::default()),
                                    Arc::new(segments),
                                    0,
                                )
                            }
                        }
                    }
                } else {
                    match manifest_manager
                        .load_latest_full_arc_pruned(expr.as_ref())
                        .await
                    {
                        Ok(full) => full,
                        Err(_) => {
                            if manifest_manager.exists().await.unwrap_or(false) {
                                (
                                    Arc::new(crate::core::manifest::Manifest::default()),
                                    Arc::new(Vec::new()),
                                    0,
                                )
                            } else {
                                let segments =
                                    self.list_segments_from_store().await.unwrap_or_default();
                                (
                                    Arc::new(crate::core::manifest::Manifest::default()),
                                    Arc::new(segments),
                                    0,
                                )
                            }
                        }
                    }
                };

                // Canonical lock order: pending_commit -> pending_writes -> indexing.memory_index.
                let (staging, active, committed_ver) = {
                    let pc_guard = self.commit_buffer.pending_commit.lock();
                    let pw_guard = self.commit_buffer.pending_writes.read();
                    let idx_guard = self.indexing.memory_index.read();

                    let committed_ver = pc_guard
                        .as_ref()
                        .filter(|pc| pc.phase != super::CommitPhase::Staging)
                        .and_then(|pc| pc.committed_manifest.as_ref().map(|cm| cm.version));

                    let staging = pc_guard.as_ref().and_then(|pc| {
                        if pc.phase == super::CommitPhase::Staging && !pc.batches.is_empty() {
                            Some((
                                pc.batches.clone(),
                                if need_mem_index {
                                    pc.frozen_memory_index.clone()
                                } else {
                                    None
                                },
                            ))
                        } else {
                            None
                        }
                    });

                    let active = if !pw_guard.is_empty() {
                        let batches: Vec<RecordBatch> =
                            pw_guard.iter().map(|p| p.batch.clone()).collect();
                        let idx = if need_mem_index {
                            idx_guard.clone()
                        } else {
                            None
                        };
                        (batches, idx)
                    } else {
                        (Vec::new(), None)
                    };

                    (staging, active, committed_ver)
                };

                let epoch2 = self
                    .commit_buffer
                    .buffer_epoch
                    .load(std::sync::atomic::Ordering::SeqCst);
                let stale_manifest = committed_ver.is_some_and(|cv| v < cv);
                if (epoch2 != epoch1 || stale_manifest) && attempt < 7 {
                    force_direct = true;
                    continue;
                }
                resolved = Some((m, e, v, staging, active));
                break;
            }
            resolved.ok_or_else(|| {
                anyhow::anyhow!("Failed to obtain linearizable snapshot during concurrent commit")
            })?
        };

        // Extract Iceberg schema from the already-loaded manifest for both
        // vector search requests and per-segment readers.
        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();

        // Table-level cluster index fast path.
        //
        // When the manifest carries a cluster-keyed artifact for the queried
        // column, one index call replaces the whole per-segment fan-out: the
        // artifact already holds every cluster whole, and its nodes carry
        // `(segment_id, row_id)`, so `fetch_results_by_id` hydrates the winners
        // unchanged. Position deletes, deletion vectors, and exact index-backed
        // scalar predicates are filtered inside `ClusterIndex` before top-`k`
        // selection, and uncommitted staging/active write-buffer batches are
        // searched in the index's metric space and merged cleanly into top-`k`.
        // Equality deletes, unlinked manifest deletes, non-exact predicates,
        // and buffers lacking a matching-dimension memory index fall through to
        // the per-segment path.
        if cluster_index_deletes_supported(&manifest, &all_entries)
            && let Some(ref vps) = vector_filters
            && vps.len() == 1
        {
            let vp = &vps[0];
            if let crate::core::index::VectorValue::Float32(q) = &vp.query
                && let Ok(Some(index)) = self
                    .ensure_cluster_index_for(&vp.column, &manifest, &all_entries, version)
                    .await
            {
                let has_staging = staging_snap.is_some();
                let has_active = !active_snap.0.is_empty();
                let has_buffer = has_staging || has_active;
                let staging_ok = match &staging_snap {
                    None => true,
                    Some((_, Some(idx))) => idx.dim() == index.dim,
                    Some((_, None)) => false,
                };
                let active_ok = !has_active
                    || active_snap
                        .1
                        .as_ref()
                        .is_some_and(|idx| idx.dim() == index.dim);

                if staging_ok && active_ok {
                    let row_filter_opt = match self
                        .resolve_cluster_row_filter(
                            &index,
                            &manifest,
                            &all_entries,
                            expr.as_ref(),
                            iceberg_schema.as_ref(),
                        )
                        .await
                    {
                        Ok(ClusterRowFilterResolution::None) => Some((false, None)),
                        Ok(ClusterRowFilterResolution::Empty) => Some((true, None)),
                        Ok(ClusterRowFilterResolution::Filter(rf)) => Some((false, Some(rf))),
                        Ok(ClusterRowFilterResolution::UnsupportedFallback) => None,
                        Err(e) => {
                            tracing::warn!(
                                column = %vp.column,
                                error = %e,
                                "cluster_index: failed to resolve row filter; falling back to per-segment scan"
                            );
                            None
                        }
                    };
                    if let Some((base_empty, row_filter)) = row_filter_opt {
                        if base_empty && !has_buffer {
                            return Ok(futures::stream::empty().boxed());
                        }
                        let probes = vp
                            .probes
                            .unwrap_or_else(|| default_probes(index.centroids.len()));
                        let base_res = if base_empty {
                            Ok(Vec::new())
                        } else {
                            self.search_cluster_index_with_rerank(
                                &index,
                                &vp.column,
                                q,
                                vp.k,
                                probes,
                                vp.ef_search,
                                vp.refine_factor,
                                vp.use_mmap,
                                expr.as_ref(),
                                row_filter.as_deref(),
                                &all_entries,
                                iceberg_schema.clone(),
                                config.clone(),
                            )
                            .await
                        };
                        match base_res {
                            Ok(scored) => {
                                let effective_refine = vp.refine_factor.unwrap_or_else(|| {
                                    index
                                        .quantizer
                                        .as_ref()
                                        .map_or(1, |q| q.default_refine_factor())
                                });
                                let mut base_batches = if scored.is_empty() {
                                    Vec::new()
                                } else {
                                    self.fetch_results_by_id_with_entries(
                                        scored,
                                        columns,
                                        &manifest,
                                        &all_entries,
                                    )
                                    .await?
                                };
                                if !has_buffer {
                                    tracing::info!(
                                        column = %vp.column,
                                        probes = probes,
                                        refine_factor = effective_refine,
                                        filtered = expr.is_some(),
                                        hits = base_batches.iter().map(|b| b.num_rows()).sum::<usize>(),
                                        "cluster_index: served query from the table-level artifact"
                                    );
                                    return Ok(futures::stream::iter(
                                        base_batches.into_iter().map(Ok),
                                    )
                                    .boxed());
                                }

                                let table_schema = self.arrow_schema();
                                let mut mem_batches = Vec::new();
                                if let Some((ref staging_batches, Some(ref staging_idx))) =
                                    staging_snap
                                    && let Some(dist_batch) =
                                        search_memory_buffer_batches_with_metric(
                                            staging_batches,
                                            staging_idx,
                                            vps,
                                            index.metric,
                                            expr.as_ref(),
                                            columns,
                                            &table_schema,
                                        )?
                                {
                                    mem_batches.push(dist_batch);
                                }
                                if let (ref active_batches, Some(ref active_idx)) = active_snap
                                    && let Some(dist_batch) =
                                        search_memory_buffer_batches_with_metric(
                                            active_batches,
                                            active_idx,
                                            vps,
                                            index.metric,
                                            expr.as_ref(),
                                            columns,
                                            &table_schema,
                                        )?
                                {
                                    mem_batches.push(dist_batch);
                                }

                                if mem_batches.is_empty() {
                                    tracing::info!(
                                        column = %vp.column,
                                        probes = probes,
                                        refine_factor = effective_refine,
                                        filtered = expr.is_some(),
                                        hits = base_batches.iter().map(|b| b.num_rows()).sum::<usize>(),
                                        "cluster_index: served query from the table-level artifact"
                                    );
                                    return Ok(futures::stream::iter(
                                        base_batches.into_iter().map(Ok),
                                    )
                                    .boxed());
                                }

                                base_batches.extend(mem_batches);
                                let merged = merge_cluster_and_buffer_batches(
                                    base_batches,
                                    columns,
                                    &table_schema,
                                    vp.k,
                                )?;
                                tracing::info!(
                                    column = %vp.column,
                                    probes = probes,
                                    refine_factor = effective_refine,
                                    filtered = expr.is_some(),
                                    buffered = true,
                                    hits = merged.num_rows(),
                                    "cluster_index: served query from the table-level artifact + write buffer"
                                );
                                return Ok(
                                    futures::stream::iter(std::iter::once(Ok(merged))).boxed()
                                );
                            }
                            Err(e) if e.downcast_ref::<ClusterRescoreError>().is_some() => {
                                return Err(e);
                            }
                            Err(e) => {
                                tracing::warn!(
                                    column = %vp.column,
                                    error = %e,
                                    "cluster_index: query failed; falling back to per-segment scan"
                                );
                            }
                        }
                    }
                }
            }
        }

        // First prune by partition metadata & column statistics (`expr`) BEFORE
        // consulting `TableVectorRouter` so centroids in pruned partitions
        // never consume global probe budget or skew adaptive thresholds.
        let planner = QueryPlanner::new();
        let entries_after_filter =
            if version == 0 && manifest_manager.exists().await.unwrap_or(false) {
                Vec::new() // Strictly follow the empty manifest
            } else if expr.is_some() {
                planner
                    .prune_entries(&all_entries, expr.as_ref(), None)
                    .into_iter()
                    .map(|(e, _)| e)
                    .collect()
            } else {
                all_entries.as_ref().clone()
            };

        // If vector filters are present, evaluate table-level vector routing
        // constrained to the surviving post-filter segments.
        if !entries_after_filter.is_empty()
            && let Some(ref mut vps) = vector_filters
        {
            let allowed_seg_ids: HashSet<String> = entries_after_filter
                .iter()
                .map(|e| crate::core::segment::segment_id_from_path(&e.file_path).to_string())
                .collect();

            for vp in vps.iter_mut() {
                if vp.candidate_segments.is_none()
                    && let Ok(Some(router)) = self.ensure_vector_router(&vp.column).await
                {
                    let probes = vp.probes.unwrap_or_else(|| {
                        derived_router_probes(
                            &entries_after_filter,
                            &vp.column,
                            &router,
                            &allowed_seg_ids,
                            expr.is_some(),
                        )
                    });
                    if probes == 0 {
                        continue;
                    }
                    let plan = match &vp.query {
                        crate::core::index::VectorValue::Float32(q_f32) => {
                            if vp.probes.is_some() {
                                Some(router.route_allowed(q_f32, probes, Some(&allowed_seg_ids)))
                            } else {
                                let n_lists = router_allowed_list_count(&router, &allowed_seg_ids);
                                let min_probes =
                                    crate::core::resources::adaptive_min_probes(probes, n_lists);
                                let max_probes = crate::core::resources::adaptive_max_probes(
                                    n_lists, min_probes,
                                );
                                if max_probes <= min_probes {
                                    Some(router.route_allowed(
                                        q_f32,
                                        min_probes,
                                        Some(&allowed_seg_ids),
                                    ))
                                } else {
                                    let factor =
                                        crate::core::resources::adaptive_probe_factor_for_dim(
                                            router.dim,
                                        );
                                    Some(router.route_allowed_adaptive(
                                        q_f32,
                                        min_probes,
                                        max_probes,
                                        factor,
                                        Some(&allowed_seg_ids),
                                    ))
                                }
                            }
                        }
                        _ => None,
                    };
                    if let Some(plan) = plan
                        && !plan.candidate_segments.is_empty()
                    {
                        tracing::info!(
                            column = %vp.column,
                            probes = probes,
                            candidates = plan.candidate_segments.len(),
                            "vector_router: routed query across allowed partition centroids"
                        );
                        let routed: std::collections::HashSet<String> = router
                            .segment_indices
                            .iter()
                            .map(|(seg, _)| seg.clone())
                            .filter(|seg| allowed_seg_ids.contains(seg))
                            .collect();
                        vp.candidate_segments = Some(std::sync::Arc::new(plan.candidate_segments));
                        vp.routed_segments = Some(std::sync::Arc::new(routed));
                        vp.targeted_clusters = Some(std::sync::Arc::new(plan.segment_clusters));
                    }
                }
            }
        }

        let entries_to_read = if entries_after_filter.is_empty() {
            Vec::new()
        } else if vector_filters.is_some() {
            planner
                .prune_entries(&entries_after_filter, None, vector_filters.as_ref())
                .into_iter()
                .map(|(e, _)| e)
                .collect()
        } else {
            entries_after_filter
        };

        // --- SMART HYBRID TRIGGER ---
        // If we have both a vector filter AND a single text filter targeting a BM25/Inverted indexed column,
        // we switch to the Hybrid Coordinator path. If there are multiple filter columns or non-BM25 conditions,
        // we must stay on the standard SQL pushdown + vector search path.
        if let (Some(vs_params_list), Some(e)) = (&vector_filters, &expr) {
            let manifest = self.manifest().await?;
            let filtered_cols = e.get_referenced_columns();

            let current_schema = manifest
                .schemas
                .iter()
                .find(|s| s.schema_id == manifest.current_schema_id);

            let single_bm25_col = if filtered_cols.len() == 1 {
                filtered_cols.iter().next().cloned().and_then(|col| {
                    current_schema
                        .and_then(|s| {
                            s.fields.iter().find(|f| {
                                f.name == col
                                    && f.indexes
                                        .iter()
                                        .any(|idx| matches!(idx, IndexAlgorithm::Bm25 { .. }))
                            })
                        })
                        .map(|f| f.name.clone())
                })
            } else {
                None
            };

            if let Some(target_col) = single_bm25_col {
                tracing::info!(
                    "Smart Trigger: Executing Hybrid Search (RRF) for column '{}'",
                    target_col
                );
                let coordinator = HybridSearchCoordinator::new();

                // Extract search terms from FilterExpr for the BM25 engine
                let extracted_query = {
                    let conditions = e.extract_and_conditions();
                    let mut terms = Vec::new();
                    for f in conditions {
                        if f.column == target_col {
                            if let Some(v) = &f.min
                                && let Some(s) = v.as_str()
                            {
                                terms.push(s.to_string());
                            }
                            if let Some(vals) = &f.values {
                                for v in vals {
                                    if let Some(s) = v.as_str() {
                                        terms.push(s.to_string());
                                    }
                                }
                            }
                        }
                    }
                    if terms.is_empty() {
                        filter_str.unwrap_or("").to_string()
                    } else {
                        terms.join(" ")
                    }
                };

                let keyword_params = KeywordSearchParams::new(target_col, extracted_query);

                let first_vs_param = vs_params_list.first().cloned();
                let k = first_vs_param.as_ref().map(|p| p.k).unwrap_or(10);

                let hybrid_config = HybridSearchConfig {
                    rrf_k: config.rrf_k,
                    dense_k: None,
                    bm25_k: None,
                };
                let outcome = coordinator
                    .execute_hybrid(
                        self,
                        Some(e),
                        first_vs_param,
                        Some(keyword_params),
                        k,
                        &hybrid_config,
                    )
                    .await?;

                // Hydrate against the same snapshot the arms searched.
                // Legacy shape: this smart-trigger path still goes through
                // `fetch_results_by_id_with_entries` with the old score-only
                // columns (no per-arm metadata), unlike
                // `hybrid_search_outcome_filtered`.
                let scored_results: Vec<ScoredResult> = outcome
                    .results
                    .iter()
                    .map(|r| ScoredResult {
                        segment_id: r.segment_id.clone(),
                        row_id: r.row_id,
                        score: r.rrf_score,
                    })
                    .collect();
                let results = self
                    .fetch_results_by_id_with_entries(
                        scored_results,
                        columns,
                        &outcome.manifest,
                        &outcome.all_entries,
                    )
                    .await?;
                return Ok(futures::stream::iter(results.into_iter().map(Ok)).boxed());
            }
        }

        // Handle standard vector search
        if let Some(ref vs_params_list) = vector_filters {
            // 1. Search Disk
            let mut requests = Vec::new();
            for vs_params in vs_params_list {
                requests.push(
                    VectorSearchRequest::new(
                        vs_params.column.clone(),
                        vs_params.query.clone(),
                        vs_params.k,
                        vs_params.metric,
                        vs_params.use_mmap,
                    )
                    .with_filter(expr.clone())
                    .with_config(config.clone())
                    .with_ef_search(vs_params.ef_search)
                    .with_targeted_clusters(vs_params.targeted_clusters.clone())
                    .with_columns(columns.map(|c| c.iter().map(|s| s.to_string()).collect()))
                    .with_refine_factor(vs_params.refine_factor)
                    .with_probes(vs_params.probes)
                    .with_iceberg_schema(iceberg_schema.clone()),
                );
            }

            let mut results = crate::core::query::execute_multi_vector_search_with_config(
                entries_to_read.clone(),
                self.store.clone(),
                self.data_store.clone(),
                &self.uri,
                requests,
            )
            .await?;

            // 2. Search Memory (linearizable snapshot of Staging PendingCommit + Active pending_writes)
            let table_schema = self.arrow_schema();
            if let Some((ref staging_batches, Some(ref staging_idx))) = staging_snap
                && let Some(dist_batch) = search_memory_buffer_batches(
                    staging_batches,
                    staging_idx,
                    vs_params_list,
                    expr.as_ref(),
                    columns,
                    &table_schema,
                )?
            {
                results.push(("write_buffer_staging".to_string(), dist_batch));
            }
            if let (ref active_batches, Some(ref active_idx)) = active_snap
                && let Some(dist_batch) = search_memory_buffer_batches(
                    active_batches,
                    active_idx,
                    vs_params_list,
                    expr.as_ref(),
                    columns,
                    &table_schema,
                )?
            {
                results.push(("write_buffer".to_string(), dist_batch));
            }

            let mut expected_fields: Vec<std::sync::Arc<arrow::datatypes::Field>> =
                if let Some(cols) = columns {
                    cols.iter()
                        .filter_map(|name| {
                            table_schema
                                .column_with_name(name)
                                .map(|(_, f)| std::sync::Arc::new(f.clone()))
                        })
                        .collect()
                } else {
                    table_schema
                        .fields()
                        .iter()
                        .map(|f| std::sync::Arc::new(f.as_ref().clone()))
                        .collect()
                };
            if !expected_fields.iter().any(|f| f.name() == "distance") {
                expected_fields.push(std::sync::Arc::new(arrow::datatypes::Field::new(
                    "distance",
                    arrow::datatypes::DataType::Float32,
                    false,
                )));
            }
            let expected_schema =
                std::sync::Arc::new(arrow::datatypes::Schema::new(expected_fields));

            let conformed_results = results.into_iter().map(move |(_, batch)| {
                if batch.schema() == expected_schema {
                    Ok(batch)
                } else {
                    let mut new_columns = Vec::with_capacity(expected_schema.fields().len());
                    for field in expected_schema.fields() {
                        if let Ok(col) = batch.column_by_name(field.name()).ok_or(()) {
                            if col.data_type() != field.data_type() {
                                let casted = arrow::compute::cast(col, field.data_type())?;
                                new_columns.push(casted);
                            } else {
                                new_columns.push(col.clone());
                            }
                        } else {
                            let null_arr =
                                arrow::array::new_null_array(field.data_type(), batch.num_rows());
                            new_columns.push(null_arr);
                        }
                    }
                    arrow::record_batch::RecordBatch::try_new(expected_schema.clone(), new_columns)
                        .map_err(anyhow::Error::from)
                }
            });

            return Ok(futures::stream::iter(conformed_results).boxed());
        }

        let iceberg_schema_arc = iceberg_schema.map(Arc::new);

        // Capture current GPU context so it can be propagated into each async
        // worker closure (thread_local is per-thread, not per-future).
        let current_gpu_context = get_thread_gpu_context();

        let expr_arc = expr.map(Arc::new);
        let concurrency = config
            .max_parallel_readers
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            })
            .min(64); // Cap to prevent resource exhaustion

        struct ReadCtx {
            table: Table,
            expr: Option<Arc<FilterExpr>>,
            schema: Option<Arc<crate::core::manifest::Schema>>,
            gpu: Option<crate::core::index::gpu::ComputeContext>,
            columns: Option<Vec<String>>,
            version: u64,
        }
        let read_ctx = Arc::new(ReadCtx {
            table: self.clone(),
            expr: expr_arc.clone(),
            schema: iceberg_schema_arc,
            gpu: current_gpu_context,
            columns: columns.map(|c| c.iter().map(|s| s.to_string()).collect()),
            version,
        });

        let stream = futures::stream::iter(entries_to_read)
            .map({
                let read_ctx = read_ctx.clone();
                move |entry| {
                    let ctx = read_ctx.clone();
                    async move {
                        if let Some(c) = ctx.gpu.clone() {
                            crate::core::index::gpu::set_thread_gpu_context(Some(c));
                        }
                        let cols_refs: Option<Vec<&str>> = ctx
                            .columns
                            .as_ref()
                            .map(|v| v.iter().map(|s| s.as_str()).collect());
                        ctx.table
                            .read_segment_expr(
                                &entry,
                                ctx.expr.as_deref(),
                                ctx.version,
                                cols_refs.as_deref(),
                                ctx.schema.as_deref(),
                            )
                            .await
                    }
                }
            })
            .buffer_unordered(concurrency);

        let results_stream = stream.flat_map(|res| match res {
            Ok(b_vec) => futures::stream::iter(b_vec.into_iter().map(Ok)).boxed(),
            Err(e) => futures::stream::once(async move { Err(e) }).boxed(),
        });

        // --- Read from In-Memory Write Buffer (Staging PendingCommit + Active pending_writes snapshot) ---
        let mut mem_batches = Vec::new();
        {
            let mut combined = Vec::new();
            if let Some((staging_batches, _)) = staging_snap {
                combined.extend(staging_batches);
            }
            combined.extend(active_snap.0);

            if !combined.is_empty() {
                let table_schema = self.arrow_schema();
                // Align batches to the full evolved schema first
                let mut aligned_buffer = Vec::with_capacity(combined.len());
                for b in &combined {
                    let aligned = if b.schema() != table_schema {
                        let mut cols = Vec::with_capacity(table_schema.fields().len());
                        for field in table_schema.fields() {
                            let col = if let Some(c) = b.column_by_name(field.name()) {
                                c.clone()
                            } else {
                                arrow::array::new_null_array(field.data_type(), b.num_rows())
                            };
                            cols.push(col);
                        }
                        RecordBatch::try_new(table_schema.clone(), cols)
                            .unwrap_or_else(|_| b.clone())
                    } else {
                        b.clone()
                    };
                    aligned_buffer.push(aligned);
                }

                if let Some(ref e) = expr_arc {
                    let planner = QueryPlanner::new();
                    for batch in aligned_buffer.iter() {
                        if let Ok(filtered) = planner.filter_expr(batch, e)
                            && filtered.num_rows() > 0
                        {
                            let out_batch = if let Some(cols) = columns {
                                let indices: Vec<usize> = cols
                                    .iter()
                                    .filter_map(|name| filtered.schema().index_of(name).ok())
                                    .collect();
                                filtered.project(&indices).unwrap_or(filtered)
                            } else {
                                filtered
                            };
                            mem_batches.push(Ok(out_batch));
                        }
                    }
                } else {
                    for batch in aligned_buffer.iter() {
                        if let Some(cols) = columns {
                            let indices: Vec<usize> = cols
                                .iter()
                                .filter_map(|name| batch.schema().index_of(name).ok())
                                .collect();
                            if let Ok(projected) = batch.project(&indices) {
                                mem_batches.push(Ok(projected));
                            }
                        } else {
                            mem_batches.push(Ok(batch.clone()));
                        }
                    }
                }
            }
        }

        let mem_stream = futures::stream::iter(mem_batches);

        Ok(results_stream.chain(mem_stream).boxed())
    }

    pub async fn read_filter_async(
        &self,
        filters: Vec<QueryFilter>,
        vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        self.read_filter_with_config_async(
            filters,
            vector_filters,
            columns,
            self.query_config.clone(),
        )
        .await
    }

    /// Read the rows matching a row-value `IN` list over the primary key
    /// columns, e.g. `(id, region) IN ((1, 'US'), (2, 'CA'))`.
    ///
    /// This is the read-side counterpart of the write-path PK enforcement. It
    /// pushes the whole tuple set down as a single DataFusion expression (so
    /// the predicate is evaluated inside the parquet scan instead of after it),
    /// and additionally consults the per-column inverted indexes to skip whole
    /// segments that contain no matching row — which is where the win comes
    /// from on a wide table.
    pub async fn read_pk_filter_async(
        &self,
        pk_filter: &PrimaryKeyFilter,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        if pk_filter.is_empty() {
            return Ok(Vec::new());
        }

        let manifest_manager = self.manifest_manager();
        let (manifest, all_entries, version) = manifest_manager.load_latest_full().await?;

        // Single-column PK: a plain IN list is already index-accelerated.
        if pk_filter.columns.len() == 1
            && let Some(qf) = pk_filter.to_query_filter()
        {
            return self
                .read_filter_with_config_async(vec![qf], None, columns, self.query_config.clone())
                .await;
        }

        let expr = FilterExpr::DataFusion(pk_filter.to_expr());
        let planner = QueryPlanner::new();
        let candidates = planner.prune_entries(&all_entries, Some(&expr), None);
        let cached_schema = manifest.schemas.last().cloned();

        let mut out = Vec::new();
        for (entry, _) in candidates {
            // Index-assisted segment skip: when the PK columns carry inverted
            // indexes and no row matches, don't read the segment at all.
            if let Ok(reader) = self.segment_reader(&entry)
                && let Ok(Some(bm)) = Self::pk_match_bitmap(&reader, pk_filter).await
            {
                let deleted = reader.load_merged_deletes().await.unwrap_or_default();
                if (bm - deleted).is_empty() {
                    continue;
                }
            }

            let batches = self
                .read_segment_expr(
                    &entry,
                    Some(&expr),
                    version,
                    columns,
                    cached_schema.as_ref(),
                )
                .await?;
            out.extend(batches);
        }

        Ok(out)
    }

    pub async fn read_filter_with_config_async(
        &self,
        filters: Vec<QueryFilter>,
        vector_filters: Option<Vec<VectorSearchParams>>,
        columns: Option<&[&str]>,
        config: QueryConfig,
    ) -> Result<Vec<RecordBatch>> {
        let expr = FilterExpr::from_filters(filters);
        self.read_expr_with_config_async(expr, vector_filters, columns, config, None)
            .await
    }

    pub async fn read_segment_expr(
        &self,
        entry: &ManifestEntry,
        expr: Option<&FilterExpr>,
        manifest_version: u64,
        columns: Option<&[&str]>,
        cached_iceberg_schema: Option<&crate::core::manifest::Schema>,
    ) -> Result<Vec<RecordBatch>> {
        tracing::debug!(
            "read_segment_expr entry={} manifest_version={} columns={:?} expr={:?}",
            entry.file_path,
            manifest_version,
            columns,
            expr
        );
        let segment_id = crate::core::segment::segment_id_from_path(&entry.file_path);

        // Use cached schema if provided by caller; otherwise fall back to manifest load.
        let iceberg_schema = if let Some(schema) = cached_iceberg_schema {
            Some(schema.clone())
        } else {
            let manifest_manager = self.manifest_manager();
            let (manifest, _, _) = manifest_manager
                .load_latest_full()
                .await
                .unwrap_or_default();
            manifest
                .schemas
                .iter()
                .find(|s| s.schema_id == manifest.current_schema_id)
                .or_else(|| manifest.schemas.last())
                .cloned()
        };

        let mut reader = self.segment_reader(entry)?;
        if let Some(s) = &iceberg_schema {
            reader = reader.with_iceberg_schema(s.clone());
        }

        let full_schema = if let Some(schema) = &iceberg_schema {
            Arc::new(schema.to_arrow())
        } else {
            self.arrow_schema()
        };

        let target_schema = if let Some(cols) = columns {
            let fields: Vec<arrow::datatypes::Field> = cols
                .iter()
                .filter_map(|name| full_schema.field_with_name(name).ok().cloned())
                .collect();
            Some(Arc::new(Schema::new(fields)))
        } else {
            Some(full_schema.clone())
        };

        let read_schema = if let (Some(cols), Some(e)) = (columns, expr) {
            let mut read_cols: std::collections::HashSet<String> =
                cols.iter().map(|s| s.to_string()).collect();
            for ref_col in e.get_referenced_columns() {
                read_cols.insert(ref_col.clone());
            }
            let fields: Vec<arrow::datatypes::Field> = read_cols
                .iter()
                .filter_map(|name| full_schema.field_with_name(name).ok().cloned())
                .collect();
            Some(Arc::new(Schema::new(fields)))
        } else {
            target_schema.clone()
        };

        // A pushed predicate must be applied even on a version-0 handle (a
        // freshly opened or pinned table has no manifest-level metadata yet).
        // Returning `stream_all(target_schema)` here skipped the filter and
        // surfaced rows the predicate excludes.
        if expr.is_none() {
            let t_setup = std::time::Instant::now();
            let mut stream = reader.stream_all(target_schema).await?;
            crate::telemetry::metrics::READ_PHASE_SECONDS
                .with_label_values(&["setup"])
                .observe(t_setup.elapsed().as_secs_f64());
            let t_decode = std::time::Instant::now();
            let mut batches = Vec::new();
            while let Some(batch_result) = stream.next().await {
                batches.push(batch_result?);
            }
            crate::telemetry::metrics::READ_PHASE_SECONDS
                .with_label_values(&["decode"])
                .observe(t_decode.elapsed().as_secs_f64());
            return Ok(batches);
        }

        // `expr.is_none()` returned above, so this is `Some`; the `None` arm is
        // defensive only.
        let expr = match expr {
            Some(e) => e,
            None => return Ok(Vec::new()),
        };
        // Coerce literals to the column types (e.g. an Int64 literal compared
        // against an Int32 column) so the comparison is valid in Arrow.
        let coerced_expr = expr.coerce_literals(&full_schema);
        let expr = &coerced_expr;
        let and_filters = reader.rewrite_composite_filters(expr.extract_and_conditions());

        // Try to use index for the FIRST filter that has one
        let mut batches = Vec::new();
        let mut index_used = false;

        for filter in &and_filters {
            if let Ok(indexed_batches) = reader.query_index_first(filter, read_schema.clone()).await
            {
                batches = indexed_batches;
                index_used = true;
                break;
            }
        }

        // JSON-path overlay: answer `json_*` predicates from the index when the
        // segment carries one. The result is a superset of the true matches;
        // the filter is re-applied below.
        if !index_used {
            let json_preds = expr.json_path_predicates();
            if !json_preds.is_empty()
                && let Ok(Some(indexed_batches)) = reader
                    .query_json_path_first(&json_preds, read_schema.clone())
                    .await
            {
                batches = indexed_batches;
                index_used = true;
            }
        }

        if !index_used {
            // Point Selection Optimization: Check Bloom Filters before scanning
            for filter in &and_filters {
                if filter.is_null_predicate().is_some() {
                    continue;
                }
                if let Some(vals) = &filter.values {
                    if vals.len() == 1
                        && !reader
                            .check_bloom_filter(&filter.column, &vals[0])
                            .await
                            .unwrap_or(true)
                    {
                        tracing::debug!(
                            "Bloom Filter Pruned segment: {} for col: {}",
                            segment_id,
                            filter.column
                        );
                        return Ok(vec![]);
                    }
                } else if let (Some(min), Some(max)) = (&filter.min, &filter.max)
                    && min == max
                    && !reader
                        .check_bloom_filter(&filter.column, min)
                        .await
                        .unwrap_or(true)
                {
                    tracing::debug!(
                        "Bloom Filter Pruned segment: {} for col: {}",
                        segment_id,
                        filter.column
                    );
                    return Ok(vec![]);
                }
            }

            let t_setup = std::time::Instant::now();
            let mut stream = reader.stream_all(read_schema).await?;
            crate::telemetry::metrics::READ_PHASE_SECONDS
                .with_label_values(&["setup"])
                .observe(t_setup.elapsed().as_secs_f64());
            let t_decode = std::time::Instant::now();
            while let Some(batch_result) = stream.next().await {
                batches.push(batch_result?);
            }
            crate::telemetry::metrics::READ_PHASE_SECONDS
                .with_label_values(&["decode"])
                .observe(t_decode.elapsed().as_secs_f64());
        }

        let planner = QueryPlanner::new();
        let t_filter = std::time::Instant::now();
        let mut filtered_batches = Vec::new();
        for batch in batches {
            match planner.filter_expr(&batch, expr) {
                Ok(filtered) => {
                    if filtered.num_rows() > 0 {
                        let projected = if let Some(ts) = &target_schema {
                            let indices: Vec<usize> = ts
                                .fields()
                                .iter()
                                .filter_map(|f| filtered.schema().index_of(f.name()).ok())
                                .collect();
                            filtered.project(&indices).unwrap_or(filtered.clone())
                        } else {
                            filtered
                        };
                        filtered_batches.push(projected);
                    }
                }
                Err(e) => {
                    // The pushed-down filter could not be evaluated — e.g. an
                    // Int32 column compared against an Int64 literal
                    // (`Invalid comparison operation: Int32 >= Int64`). The
                    // filter is `Inexact`, so DataFusion re-applies it above the
                    // scan; keep the batch unfiltered rather than dropping rows.
                    tracing::warn!(
                        "Failed to evaluate pushed-down filter on batch: {e}; keeping batch unfiltered"
                    );
                    let projected = if let Some(ts) = &target_schema {
                        let indices: Vec<usize> = ts
                            .fields()
                            .iter()
                            .filter_map(|f| batch.schema().index_of(f.name()).ok())
                            .collect();
                        batch.project(&indices).unwrap_or_else(|_| batch.clone())
                    } else {
                        batch.clone()
                    };
                    filtered_batches.push(projected);
                }
            }
        }
        crate::telemetry::metrics::READ_PHASE_SECONDS
            .with_label_values(&["filter"])
            .observe(t_filter.elapsed().as_secs_f64());
        Ok(filtered_batches)
    }

    pub async fn read_segment_multi(
        &self,
        entry: &ManifestEntry,
        filters: &[QueryFilter],
        manifest_version: u64,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let expr = FilterExpr::from_filters(filters.to_vec());
        self.read_segment_expr(entry, expr.as_ref(), manifest_version, columns, None)
            .await
    }

    pub async fn read_segment(
        &self,
        entry: &ManifestEntry,
        query_filter_opt: Option<&QueryFilter>,
        manifest_version: u64,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let filters = match query_filter_opt {
            Some(f) => vec![f.clone()],
            None => vec![],
        };
        self.read_segment_multi(entry, &filters, manifest_version, columns)
            .await
    }

    pub async fn stream_segment_multi(
        &self,
        entry: &ManifestEntry,
        filters: &[QueryFilter],
        manifest_version: u64,
        columns: Option<&[&str]>,
    ) -> Result<futures::stream::BoxStream<'static, Result<RecordBatch>>> {
        let batches = self
            .read_segment_multi(entry, filters, manifest_version, columns)
            .await?;
        Ok(futures::stream::iter(batches.into_iter().map(Ok)).boxed())
    }

    pub async fn stream_segment(
        &self,
        entry: &ManifestEntry,
        query_filter_opt: Option<&QueryFilter>,
        manifest_version: u64,
        columns: Option<&[&str]>,
    ) -> Result<futures::stream::BoxStream<'static, Result<RecordBatch>>> {
        let filters = match query_filter_opt {
            Some(f) => vec![f.clone()],
            None => vec![],
        };
        self.stream_segment_multi(entry, &filters, manifest_version, columns)
            .await
    }

    pub async fn stream_all(
        &self,
        columns: Option<&[&str]>,
    ) -> Result<futures::stream::BoxStream<'static, Result<RecordBatch>>> {
        use futures::StreamExt;
        let manifest = self.manifest().await.unwrap_or_default();
        let all_entries = self.get_snapshot_segments().await?;

        let mut streams = Vec::new();
        for entry in all_entries {
            let stream = self
                .stream_segment(&entry, None, manifest.version, columns)
                .await?;
            streams.push(stream);
        }

        // Chain all streams
        let combined_stream = futures::stream::iter(streams).flatten();
        Ok(combined_stream.boxed())
    }

    pub(crate) async fn list_segments_from_store(&self) -> Result<Vec<ManifestEntry>> {
        use futures::StreamExt;
        let mut entries = Vec::new();
        let mut stream = self.store.list(None);
        while let Some(res) = stream.next().await {
            if let Ok(meta) = res {
                let path = meta.location.to_string();
                if crate::core::segment::is_data_parquet_path(&path) {
                    entries.push(ManifestEntry {
                        file_path: path,
                        file_size_bytes: meta.size as i64,
                        ..Default::default()
                    });
                }
            }
        }
        Ok(entries)
    }

    #[tracing::instrument(skip(self))]
    pub async fn execute_vector_search_as_scored(
        &self,
        params: VectorSearchParams,
    ) -> Result<Vec<ScoredResult>> {
        self.execute_vector_search_as_scored_filtered(params, None)
            .await
    }

    /// Stage 2 exact Float32 rescoring for [`ClusterIndex`] candidates via
    /// sparse row-selected Parquet vector column reads.
    async fn rescore_cluster_candidates(
        &self,
        column: &str,
        candidates: Vec<ScoredResult>,
        query: &[f32],
        metric: crate::core::index::VectorMetric,
        all_entries: &[ManifestEntry],
        iceberg_schema: Option<&crate::core::manifest::Schema>,
    ) -> Result<Vec<ScoredResult>> {
        let mut by_segment: HashMap<String, Vec<(usize, f32)>> = HashMap::new();
        for c in candidates {
            crate::core::reader::stats::EXACT_DISTANCE_EVALS
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            by_segment
                .entry(c.segment_id)
                .or_default()
                .push((c.row_id as usize, c.score));
        }

        let query_val = VectorValue::Float32(query.to_vec());
        let mut futures = Vec::with_capacity(by_segment.len());
        for (seg_id, rows) in by_segment {
            let entry = all_entries
                .iter()
                .find(|e| {
                    crate::core::segment::segment_id_from_path(&e.file_path) == seg_id
                        || e.file_path == seg_id
                })
                .ok_or_else(|| anyhow::anyhow!("Segment {} not found in manifest", seg_id))?;
            let mut reader = self.segment_reader(entry)?;
            if let Some(s) = iceberg_schema {
                reader = reader.with_iceberg_schema(s.clone());
            }
            let q_ref = &query_val;
            futures.push(async move {
                let rescored = reader
                    .rescore_candidates_in_metric(column, rows, q_ref, metric)
                    .await?;
                Ok::<Vec<ScoredResult>, anyhow::Error>(
                    rescored
                        .into_iter()
                        .map(|(row_id, score)| ScoredResult {
                            segment_id: seg_id.clone(),
                            row_id: row_id as u32,
                            score,
                        })
                        .collect(),
                )
            });
        }

        let per_seg = futures::future::try_join_all(futures).await?;
        let mut rescored: Vec<ScoredResult> = per_seg.into_iter().flatten().collect();
        rescored.sort_by(|a, b| a.score.total_cmp(&b.score));
        Ok(rescored)
    }

    /// Run Stage 1 retrieval over the table-level [`ClusterIndex`] (and any
    /// Resolve position deletes and deletion vectors mapped into `index.segment_table`.
    async fn resolve_cluster_delete_set(
        &self,
        index: &crate::core::index::cluster_index::ClusterIndex,
        manifest: &crate::core::manifest::Manifest,
        all_entries: &[ManifestEntry],
        iceberg_schema: Option<&crate::core::manifest::Schema>,
    ) -> Result<ClusterDeleteResolution> {
        if manifest.delete_files.is_empty() && all_entries.iter().all(|e| e.delete_files.is_empty())
        {
            return Ok(ClusterDeleteResolution::None);
        }
        if !cluster_index_deletes_supported(manifest, all_entries) {
            return Ok(ClusterDeleteResolution::UnsupportedFallback);
        }

        let (targets, fingerprint) = {
            let seg_idx_by_id: HashMap<&str, u32> = index
                .segment_table
                .iter()
                .enumerate()
                .filter_map(|(i, s)| u32::try_from(i).ok().map(|idx| (s.as_str(), idx)))
                .collect();

            let mut targets: Vec<(u32, ManifestEntry)> = Vec::new();
            for entry in all_entries {
                if entry.delete_files.is_empty() {
                    continue;
                }
                let seg_id = crate::core::segment::segment_id_from_path(&entry.file_path);
                if let Some(&seg_idx) = seg_idx_by_id.get(seg_id) {
                    targets.push((seg_idx, entry.clone()));
                }
            }
            if targets.is_empty() {
                return Ok(ClusterDeleteResolution::None);
            }
            targets.sort_unstable_by_key(|(seg_idx, _)| *seg_idx);

            // Build a deterministic 128-bit FNV-1a fingerprint over sorted
            // `(segment_idx, unique delete file descriptors)` so `ClusterIndex` can
            // reuse its compiled per-cluster `local_id` delete bitmaps across queries.
            let mut h1: u64 = 0xcbf29ce484222325;
            let mut h2: u64 = 0x84222325cbf29ce4;
            let fold = |h1: &mut u64, h2: &mut u64, bytes: &[u8]| {
                for &b in bytes {
                    *h1 = (*h1 ^ (b as u64)).wrapping_mul(0x100000001b3);
                    *h2 = (*h2 ^ (b as u64)).wrapping_mul(0x100000001b3);
                }
            };
            for (seg_idx, entry) in &targets {
                fold(&mut h1, &mut h2, &seg_idx.to_le_bytes());
                let mut descriptors: Vec<(&str, &str, Option<i64>, Option<i64>)> = entry
                    .delete_files
                    .iter()
                    .map(|df| match &df.content {
                        crate::core::manifest::DeleteContent::DeletionVector {
                            puffin_file_path,
                            content_offset,
                            content_size_in_bytes,
                            ..
                        } => (
                            df.file_path.as_str(),
                            puffin_file_path.as_str(),
                            Some(*content_offset),
                            Some(*content_size_in_bytes),
                        ),
                        _ => (df.file_path.as_str(), "", None, None),
                    })
                    .collect();
                descriptors.sort_unstable();
                descriptors.dedup();
                for (fp, dv_path, off, sz) in descriptors {
                    fold(&mut h1, &mut h2, fp.as_bytes());
                    fold(&mut h1, &mut h2, &[0xff]);
                    fold(&mut h1, &mut h2, dv_path.as_bytes());
                    fold(&mut h1, &mut h2, &off.unwrap_or(-1).to_le_bytes());
                    fold(&mut h1, &mut h2, &sz.unwrap_or(-1).to_le_bytes());
                    fold(&mut h1, &mut h2, &[0xfe]);
                }
            }
            let fingerprint = ((h1 as u128) << 64) | (h2 as u128);
            (targets, fingerprint)
        };

        let store = self.store.clone();
        let data_store = self.data_store.clone();
        let base_uri = self.uri.clone();
        let schema_cloned = iceberg_schema.cloned();

        let loaded = futures::stream::iter(targets.into_iter().map(|(seg_idx, entry)| {
            let store = store.clone();
            let data_store = data_store.clone();
            let base_uri = base_uri.clone();
            let schema_cloned = schema_cloned.clone();
            async move {
                let seg_id =
                    crate::core::segment::segment_id_from_path(&entry.file_path).to_string();
                let rel_parquet =
                    crate::core::segment::relativize_against(&base_uri, &entry.file_path);
                let rel_parent = rel_parquet
                    .rfind('/')
                    .map(|pos| &rel_parquet[..pos])
                    .unwrap_or("");
                let full_base_uri = if rel_parent.is_empty() {
                    base_uri.clone()
                } else {
                    format!("{}/{}", base_uri.trim_end_matches('/'), rel_parent)
                };
                let cfg = crate::SegmentConfig::new(&full_base_uri, &seg_id)
                    .with_parquet_path(rel_parquet)
                    .with_data_store(data_store.unwrap_or_else(|| store.clone()))
                    .with_delete_files(entry.delete_files)
                    .with_index_files(entry.index_files)
                    .with_record_count(entry.record_count as u64)
                    .with_file_checksum(entry.file_checksum);
                let mut reader = crate::core::reader::HybridReader::new(cfg, store, &base_uri);
                if let Some(schema) = schema_cloned {
                    reader = reader.with_iceberg_schema(schema);
                }
                let bm = reader.load_merged_deletes().await?;
                Ok::<(u32, RoaringBitmap), anyhow::Error>((seg_idx, bm))
            }
        }))
        .buffer_unordered(8)
        .collect::<Vec<_>>()
        .await;

        let mut by_segment: HashMap<u32, RoaringBitmap> = HashMap::new();
        for item in loaded {
            let (seg_idx, bm) = item?;
            if !bm.is_empty() {
                by_segment
                    .entry(seg_idx)
                    .and_modify(|existing| *existing |= &bm)
                    .or_insert(bm);
            }
        }
        if by_segment.is_empty() {
            Ok(ClusterDeleteResolution::None)
        } else {
            Ok(ClusterDeleteResolution::PositionDeletes(Arc::new(
                crate::core::index::cluster_index::ClusterDeleteSet::from_segment_bitmaps(
                    by_segment,
                    fingerprint,
                ),
            )))
        }
    }

    /// Resolve position deletes, deletion vectors, and optional exact scalar
    /// prefilter bitmaps mapped into `index.segment_table`.
    async fn resolve_cluster_row_filter(
        &self,
        index: &crate::core::index::cluster_index::ClusterIndex,
        manifest: &crate::core::manifest::Manifest,
        all_entries: &[ManifestEntry],
        expr: Option<&FilterExpr>,
        iceberg_schema: Option<&crate::core::manifest::Schema>,
    ) -> Result<ClusterRowFilterResolution> {
        if !cluster_index_deletes_supported(manifest, all_entries) {
            return Ok(ClusterRowFilterResolution::UnsupportedFallback);
        }

        let Some(filter_expr) = expr else {
            return match self
                .resolve_cluster_delete_set(index, manifest, all_entries, iceberg_schema)
                .await?
            {
                ClusterDeleteResolution::None => Ok(ClusterRowFilterResolution::None),
                ClusterDeleteResolution::PositionDeletes(set) => {
                    Ok(ClusterRowFilterResolution::Filter(Arc::new(
                        crate::core::index::cluster_index::ClusterRowFilter::Exclude(
                            set.as_ref().clone(),
                        ),
                    )))
                }
                ClusterDeleteResolution::UnsupportedFallback => {
                    Ok(ClusterRowFilterResolution::UnsupportedFallback)
                }
            };
        };

        let (targets, fingerprint) = {
            let surviving = QueryPlanner::new().prune_entries(all_entries, Some(filter_expr), None);
            if surviving.is_empty() {
                return Ok(ClusterRowFilterResolution::Empty);
            }
            let seg_idx_by_id: HashMap<&str, u32> = index
                .segment_table
                .iter()
                .enumerate()
                .filter_map(|(i, s)| u32::try_from(i).ok().map(|idx| (s.as_str(), idx)))
                .collect();

            let mut targets: Vec<(u32, ManifestEntry)> = Vec::new();
            for (entry, _) in surviving {
                let seg_id = crate::core::segment::segment_id_from_path(&entry.file_path);
                if let Some(&seg_idx) = seg_idx_by_id.get(seg_id) {
                    targets.push((seg_idx, entry));
                }
            }
            if targets.is_empty() {
                // Every base segment in the cluster index was pruned; only delta
                // segments can satisfy the predicate.
                return Ok(ClusterRowFilterResolution::Filter(Arc::new(
                    crate::core::index::cluster_index::ClusterRowFilter::Allow(
                        crate::core::index::cluster_index::ClusterDeleteSet::from_segment_bitmaps(
                            HashMap::new(),
                            0,
                        ),
                    ),
                )));
            }
            targets.sort_unstable_by_key(|(seg_idx, _)| *seg_idx);

            let mut h1: u64 = 0xcbf29ce484222325;
            let mut h2: u64 = 0x84222325cbf29ce4;
            let fold = |h1: &mut u64, h2: &mut u64, bytes: &[u8]| {
                for &b in bytes {
                    *h1 = (*h1 ^ (b as u64)).wrapping_mul(0x100000001b3);
                    *h2 = (*h2 ^ (b as u64)).wrapping_mul(0x100000001b3);
                }
            };
            let expr_key = format!("{filter_expr:?}");
            fold(&mut h1, &mut h2, expr_key.as_bytes());
            fold(&mut h1, &mut h2, &[0xfd]);
            for (seg_idx, entry) in &targets {
                fold(&mut h1, &mut h2, &seg_idx.to_le_bytes());
                fold(&mut h1, &mut h2, entry.file_path.as_bytes());
                if let Some(ref c) = entry.file_checksum {
                    fold(&mut h1, &mut h2, c.as_bytes());
                }
                let mut idx_paths: Vec<&str> = entry
                    .index_files
                    .iter()
                    .map(|f| f.file_path.as_str())
                    .collect();
                idx_paths.sort_unstable();
                idx_paths.dedup();
                for p in idx_paths {
                    fold(&mut h1, &mut h2, &[0xfc]);
                    fold(&mut h1, &mut h2, p.as_bytes());
                }
                let mut del_paths: Vec<(&str, Option<i64>, Option<i64>)> = entry
                    .delete_files
                    .iter()
                    .map(|df| match &df.content {
                        crate::core::manifest::DeleteContent::DeletionVector {
                            content_offset,
                            content_size_in_bytes,
                            ..
                        } => (
                            df.file_path.as_str(),
                            Some(*content_offset),
                            Some(*content_size_in_bytes),
                        ),
                        _ => (df.file_path.as_str(), None, None),
                    })
                    .collect();
                del_paths.sort_unstable();
                del_paths.dedup();
                for (fp, off, sz) in del_paths {
                    fold(&mut h1, &mut h2, &[0xfb]);
                    fold(&mut h1, &mut h2, fp.as_bytes());
                    fold(&mut h1, &mut h2, &off.unwrap_or(-1).to_le_bytes());
                    fold(&mut h1, &mut h2, &sz.unwrap_or(-1).to_le_bytes());
                }
                fold(&mut h1, &mut h2, &[0xfe]);
            }
            let fingerprint = ((h1 as u128) << 64) | (h2 as u128);
            (targets, fingerprint)
        };

        let store = self.store.clone();
        let data_store = self.data_store.clone();
        let base_uri = self.uri.clone();
        let schema_cloned = iceberg_schema.cloned();
        let expr_owned = filter_expr.clone();

        let loaded = futures::stream::iter(targets.into_iter().map(|(seg_idx, entry)| {
            let store = store.clone();
            let data_store = data_store.clone();
            let base_uri = base_uri.clone();
            let schema_cloned = schema_cloned.clone();
            let expr_owned = expr_owned.clone();
            async move {
                let seg_id =
                    crate::core::segment::segment_id_from_path(&entry.file_path).to_string();
                let rel_parquet =
                    crate::core::segment::relativize_against(&base_uri, &entry.file_path);
                let rel_parent = rel_parquet
                    .rfind('/')
                    .map(|pos| &rel_parquet[..pos])
                    .unwrap_or("");
                let full_base_uri = if rel_parent.is_empty() {
                    base_uri.clone()
                } else {
                    format!("{}/{}", base_uri.trim_end_matches('/'), rel_parent)
                };
                let has_deletes = !entry.delete_files.is_empty();
                let cfg = crate::SegmentConfig::new(&full_base_uri, &seg_id)
                    .with_parquet_path(rel_parquet)
                    .with_data_store(data_store.unwrap_or_else(|| store.clone()))
                    .with_delete_files(entry.delete_files)
                    .with_index_files(entry.index_files)
                    .with_record_count(entry.record_count as u64)
                    .with_file_checksum(entry.file_checksum);
                let mut reader = crate::core::reader::HybridReader::new(cfg, store, &base_uri);
                if let Some(schema) = schema_cloned {
                    reader = reader.with_iceberg_schema(schema);
                }
                let (bm_opt, exact) = reader
                    .resolve_scalar_filter_bitmap_with_exactness(Some(&expr_owned))
                    .await;
                if !exact {
                    return Ok::<Option<(u32, RoaringBitmap)>, anyhow::Error>(None);
                }
                let Some(mut bm) = bm_opt else {
                    return Ok(None);
                };
                if has_deletes && !bm.is_empty() {
                    let deleted = reader.load_merged_deletes().await?;
                    bm -= &deleted;
                }
                Ok(Some((seg_idx, bm)))
            }
        }))
        .buffer_unordered(8)
        .collect::<Vec<_>>()
        .await;

        let mut by_segment: HashMap<u32, RoaringBitmap> = HashMap::new();
        for item in loaded {
            let Some((seg_idx, bm)) = item? else {
                return Ok(ClusterRowFilterResolution::UnsupportedFallback);
            };
            if !bm.is_empty() {
                by_segment
                    .entry(seg_idx)
                    .and_modify(|existing| *existing |= &bm)
                    .or_insert(bm);
            }
        }
        Ok(ClusterRowFilterResolution::Filter(Arc::new(
            crate::core::index::cluster_index::ClusterRowFilter::Allow(
                crate::core::index::cluster_index::ClusterDeleteSet::from_segment_bitmaps(
                    by_segment,
                    fingerprint,
                ),
            ),
        )))
    }

    /// uncompacted delta segments) followed by Stage 2 sparse Float32 Parquet
    /// rescoring when `refine_factor > 1`.
    #[allow(clippy::too_many_arguments)]
    async fn search_cluster_index_with_rerank(
        &self,
        index: &Arc<crate::core::index::cluster_index::ClusterIndex>,
        column: &str,
        query: &[f32],
        k: usize,
        probes: usize,
        ef_search: Option<usize>,
        refine_factor: Option<usize>,
        use_mmap: bool,
        filter: Option<&FilterExpr>,
        row_filter: Option<&crate::core::index::cluster_index::ClusterRowFilter>,
        all_entries: &[ManifestEntry],
        iceberg_schema: Option<crate::core::manifest::Schema>,
        config: QueryConfig,
    ) -> Result<Vec<ScoredResult>> {
        let default_refine = index
            .quantizer
            .as_ref()
            .map_or(1, |q| q.default_refine_factor());
        let refine = refine_factor.unwrap_or(default_refine).max(1);
        let k_fetch = if refine > 1 {
            k.saturating_mul(refine)
        } else {
            k
        };

        // Stage 1: coarse scan over the table-level ClusterIndex (excluding
        // position-deleted rows or applying exact scalar prefilters before
        // top-`k` selection when `row_filter` is set).
        let search_opts = self.get_cluster_search_options();
        let mut base_scored = index
            .search_async_with_search_options(
                &self.store,
                query,
                k_fetch,
                probes,
                ef_search,
                search_opts,
                row_filter,
            )
            .await?;

        // Stage 2: sparse scatter-gather Float32 rescoring over Parquet pages.
        // Wrap errors in `ClusterRescoreError` so live-segment read failures
        // propagate instead of falling back to a path that can silently return
        // empty/zero-recall results (#200).
        if refine > 1 && !base_scored.is_empty() {
            base_scored = self
                .rescore_cluster_candidates(
                    column,
                    base_scored,
                    query,
                    index.metric,
                    all_entries,
                    iceberg_schema.as_ref(),
                )
                .await
                .map_err(ClusterRescoreError)?;
            base_scored.truncate(k);
        }

        // Check for uncompacted delta segments (LSM two-tier retrieval).
        let base_seg_set: HashSet<&str> = index.segment_table.iter().map(|s| s.as_str()).collect();
        let raw_delta_entries: Vec<ManifestEntry> = all_entries
            .iter()
            .filter(|e| {
                let name = e.file_path.rsplit('/').next().unwrap_or(&e.file_path);
                let name = name.strip_suffix(".puffin").unwrap_or(name);
                let seg_id = name.strip_suffix(".parquet").unwrap_or(name);
                !base_seg_set.contains(seg_id)
            })
            .cloned()
            .collect();
        let delta_entries: Vec<ManifestEntry> = if filter.is_some() {
            QueryPlanner::new()
                .prune_entries(&raw_delta_entries, filter, None)
                .into_iter()
                .map(|(e, _)| e)
                .collect()
        } else {
            raw_delta_entries
        };

        if delta_entries.is_empty() {
            return Ok(base_scored);
        }

        // Score the delta segments in the cluster index's metric, not each
        // segment's own. The scores below are merged into one top-k heap with
        // `base_scored`, so every distance in that heap has to be measured in
        // the same space; resolving per segment put L2 and cosine distances
        // side by side and made the merge meaningless.
        let delta_request = VectorSearchRequest::new(
            column.to_string(),
            VectorValue::Float32(query.to_vec()),
            k,
            index.metric,
            use_mmap,
        )
        .with_filter(filter.cloned())
        .with_ef_search(ef_search)
        .with_probes(Some(probes))
        .with_refine_factor(refine_factor)
        .with_iceberg_schema(iceberg_schema)
        .with_config(config)
        .with_segment_metric_resolution(false);

        let delta_scored = crate::core::query::execute_vector_search_raw_with_config(
            delta_entries,
            self.store.clone(),
            self.data_store.clone(),
            &self.uri,
            delta_request,
        )
        .await?;

        let mut combined = base_scored;
        combined.extend(delta_scored);
        combined.sort_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        combined.dedup_by(|a, b| a.segment_id == b.segment_id && a.row_id == b.row_id);
        combined.truncate(k);
        Ok(combined)
    }

    /// Vector retrieval with an optional scalar pre-filter.
    ///
    /// The predicate is pushed into the reader, which resolves it to a row-id
    /// bitmap and intersects it with the KNN candidates.
    /// Batched vector search over a contiguous row-major `(B, d)` query
    /// matrix (issue #138).
    ///
    /// `queries` holds `batch` rows of `d` floats each, back to back; `d` is
    /// derived as `queries.len() / batch`. Results are returned in query
    /// order: element `i` is the top-`k` for row `i`, in ascending score
    /// order.
    ///
    /// The batch shape amortizes the orchestration a caller would pay by
    /// looping `execute_vector_search_as_scored_filtered` itself:
    ///
    /// - The manifest snapshot and the table-level cluster index are resolved
    ///   once per batch, not once per row. The single-query path re-loads the
    ///   (cached) manifest and re-validates the index artifact on every call.
    /// - A row that qualifies for the cluster-index fast path (no filter, no
    ///   delete state, index available) is searched through a borrowed
    ///   `&[f32]` slice: no per-row `Vec<f32>` clone and no
    ///   `VectorSearchParams` construction. The borrow lives only inside this
    ///   call, so the search engine's `VectorValue` ownership is untouched.
    /// - A row that does not qualify (filtered, delete state present, or no
    ///   cluster index) falls back to the ordinary single-query path, which
    ///   copies the row into an owned `VectorValue` because the fallback
    ///   pipeline requires `'static` query ownership for its spawned segment
    ///   readers.
    ///
    /// Per-query search semantics (metric resolution, delete awareness,
    /// delta-segment merge) are identical to the single-query path.
    pub async fn vector_search_batch_async(
        &self,
        column: &str,
        queries: &[f32],
        batch: usize,
        k: usize,
        filter: Option<FilterExpr>,
        max_concurrent: usize,
    ) -> Result<Vec<Vec<crate::core::search::rrf::ScoredResult>>> {
        use futures::StreamExt;

        if batch == 0 {
            return Ok(Vec::new());
        }
        if queries.is_empty() || !queries.len().is_multiple_of(batch) {
            anyhow::bail!(
                "query matrix of {} floats does not tile {} rows evenly",
                queries.len(),
                batch
            );
        }
        let dim = queries.len() / batch;
        let max_concurrent = max_concurrent.max(1);

        // Resolve the shared fast-path context once for the whole batch. The
        // eligibility conditions mirror the single-query fast path: no filter
        // and no delete state anywhere in the manifest.
        struct BatchFastPath {
            index: Arc<crate::core::index::ClusterIndex>,
            entries: Arc<Vec<ManifestEntry>>,
            iceberg_schema: Option<crate::core::manifest::Schema>,
            row_filter: Option<Arc<crate::core::index::cluster_index::ClusterRowFilter>>,
        }
        let mut fast: Option<BatchFastPath> = None;
        {
            let (manifest, all_entries, version) =
                self.manifest_manager().load_latest_full_arc().await?;
            if cluster_index_deletes_supported(&manifest, &all_entries)
                && let Ok(Some(index)) = self
                    .ensure_cluster_index_for(column, &manifest, &all_entries, version)
                    .await
            {
                let iceberg_schema = manifest
                    .schemas
                    .iter()
                    .find(|s| s.schema_id == manifest.current_schema_id)
                    .or_else(|| manifest.schemas.last())
                    .cloned();
                let resolved = match self
                    .resolve_cluster_row_filter(
                        &index,
                        &manifest,
                        &all_entries,
                        filter.as_ref(),
                        iceberg_schema.as_ref(),
                    )
                    .await
                {
                    Ok(ClusterRowFilterResolution::None) => Some(None),
                    Ok(ClusterRowFilterResolution::Empty) => {
                        return Ok(vec![Vec::new(); batch]);
                    }
                    Ok(ClusterRowFilterResolution::Filter(rf)) => Some(Some(rf)),
                    Ok(ClusterRowFilterResolution::UnsupportedFallback) => None,
                    Err(e) => {
                        tracing::warn!(
                            column = %column,
                            error = %e,
                            "cluster_index: failed to resolve row filter for batch search; falling back"
                        );
                        None
                    }
                };
                if let Some(row_filter) = resolved {
                    fast = Some(BatchFastPath {
                        index,
                        entries: all_entries,
                        iceberg_schema,
                        row_filter,
                    });
                }
            }
        }
        let fast = &fast;
        let filter = &filter;

        // Drive the rows concurrently without `tokio::spawn`: the fast path
        // borrows the row slice, so the futures stay scoped to this call.
        let mut results: Vec<Option<Vec<crate::core::search::rrf::ScoredResult>>> =
            (0..batch).map(|_| None).collect();
        let mut stream = futures::stream::iter((0..batch).map(|b| async move {
            let row = &queries[b * dim..(b + 1) * dim];
            let res = if let Some(fast) = fast.as_ref() {
                let probes = default_probes(fast.index.centroids.len());
                match self
                    .search_cluster_index_with_rerank(
                        &fast.index,
                        column,
                        row,
                        k,
                        probes,
                        None,
                        None,
                        true,
                        filter.as_ref(),
                        fast.row_filter.as_deref(),
                        &fast.entries,
                        fast.iceberg_schema.clone(),
                        self.query_config.clone(),
                    )
                    .await
                {
                    Ok(scored) => Ok(scored),
                    Err(e) => {
                        tracing::warn!(
                            column = %column,
                            error = %e,
                            "cluster_index: batch row failed; falling back to single-query scan"
                        );
                        let params = crate::core::planner::VectorSearchParams::new(
                            column,
                            crate::core::index::VectorValue::Float32(row.to_vec()),
                            k,
                        );
                        self.execute_vector_search_as_scored_filtered(params, filter.clone())
                            .await
                    }
                }
            } else {
                let params = crate::core::planner::VectorSearchParams::new(
                    column,
                    crate::core::index::VectorValue::Float32(row.to_vec()),
                    k,
                );
                self.execute_vector_search_as_scored_filtered(params, filter.clone())
                    .await
            };
            (b, res)
        }))
        .buffer_unordered(max_concurrent);
        while let Some((b, res)) = stream.next().await {
            results[b] = Some(res?);
        }

        let mut out = Vec::with_capacity(batch);
        for r in results {
            let mut results = r.ok_or_else(|| {
                anyhow::anyhow!("batch streaming completed without a result for a query row")
            })?;
            // Present each query's top-k in deterministic ascending-score
            // order (distance for L2/HNSW). The single-query path inherits
            // whatever order the index traversal produced, which is not
            // stable under concurrent segment reads; a batch API that
            // returned traversal order would look broken against its own
            // single-query twin.
            results.sort_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            out.push(results);
        }
        Ok(out)
    }

    pub async fn execute_vector_search_as_scored_filtered(
        &self,
        params: VectorSearchParams,
        filter: Option<FilterExpr>,
    ) -> Result<Vec<ScoredResult>> {
        let manifest_manager = self.manifest_manager();
        let (manifest, all_entries, version) = manifest_manager
            .load_latest_full_arc_pruned(filter.as_ref())
            .await?;
        self.execute_vector_search_as_scored_pinned(params, filter, manifest, all_entries, version)
            .await
    }

    /// Dense retrieval against an already-loaded `(manifest, entries, version)`
    /// snapshot. Hybrid search loads one snapshot and hands it to every arm so
    /// a concurrent commit cannot make the arms read different versions.
    pub(crate) async fn execute_vector_search_as_scored_pinned(
        &self,
        mut params: VectorSearchParams,
        filter: Option<FilterExpr>,
        manifest: Arc<Manifest>,
        all_entries: Arc<Vec<ManifestEntry>>,
        version: u64,
    ) -> Result<Vec<ScoredResult>> {
        validate_manifest_column(&manifest, &params.column)?;
        let start_time = std::time::Instant::now();

        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();

        // Table-level cluster index fast path (see `read_expr_stream_async`).
        //
        // Position deletes, deletion vectors, and exact index-backed scalar
        // predicates are filtered inside `ClusterIndex` before top-`k`
        // selection; equality deletes, unlinked manifest deletes, and non-exact
        // predicates still step aside to the per-segment path.
        //
        // This path reads committed manifest entries only, so it has no
        // staging or write-buffer rows that a fast path could omit; the
        // staging clause in `read_expr_stream_async` has no counterpart here.
        if cluster_index_deletes_supported(&manifest, &all_entries)
            && let crate::core::index::VectorValue::Float32(q) = &params.query
            && let Ok(Some(index)) = self
                .ensure_cluster_index_for(&params.column, &manifest, &all_entries, version)
                .await
        {
            let resolved = match self
                .resolve_cluster_row_filter(
                    &index,
                    &manifest,
                    &all_entries,
                    filter.as_ref(),
                    iceberg_schema.as_ref(),
                )
                .await
            {
                Ok(ClusterRowFilterResolution::None) => Some(None),
                Ok(ClusterRowFilterResolution::Empty) => {
                    crate::telemetry::metrics::SEARCH_LATENCY_SECONDS
                        .observe(start_time.elapsed().as_secs_f64());
                    return Ok(Vec::new());
                }
                Ok(ClusterRowFilterResolution::Filter(rf)) => Some(Some(rf)),
                Ok(ClusterRowFilterResolution::UnsupportedFallback) => None,
                Err(e) => {
                    tracing::warn!(
                        column = %params.column,
                        error = %e,
                        "cluster_index: failed to resolve row filter; falling back to per-segment scan"
                    );
                    None
                }
            };
            if let Some(row_filter) = resolved {
                let probes = params
                    .probes
                    .unwrap_or_else(|| default_probes(index.centroids.len()));
                match self
                    .search_cluster_index_with_rerank(
                        &index,
                        &params.column,
                        q,
                        params.k,
                        probes,
                        params.ef_search,
                        params.refine_factor,
                        params.use_mmap,
                        filter.as_ref(),
                        row_filter.as_deref(),
                        &all_entries,
                        iceberg_schema.clone(),
                        self.query_config.clone(),
                    )
                    .await
                {
                    Ok(scored) => {
                        crate::telemetry::metrics::SEARCH_LATENCY_SECONDS
                            .observe(start_time.elapsed().as_secs_f64());
                        return Ok(scored);
                    }
                    Err(e) => {
                        tracing::warn!(
                            column = %params.column,
                            error = %e,
                            "cluster_index: query failed; falling back to per-segment scan"
                        );
                    }
                }
            }
        }

        let planner = QueryPlanner::new();
        let entries_after_filter: Vec<ManifestEntry> = if filter.is_some() {
            planner
                .prune_entries(&all_entries, filter.as_ref(), None)
                .into_iter()
                .map(|(e, _)| e)
                .collect()
        } else {
            all_entries.as_ref().clone()
        };

        if entries_after_filter.is_empty() {
            return Ok(Vec::new());
        }

        let allowed_seg_ids: HashSet<String> = entries_after_filter
            .iter()
            .map(|e| crate::core::segment::segment_id_from_path(&e.file_path).to_string())
            .collect();

        if params.candidate_segments.is_none()
            && let Ok(Some(router)) = self.ensure_vector_router(&params.column).await
        {
            let probes = params.probes.unwrap_or_else(|| {
                derived_router_probes(
                    &entries_after_filter,
                    &params.column,
                    &router,
                    &allowed_seg_ids,
                    filter.is_some(),
                )
            });
            if probes > 0
                && let crate::core::index::VectorValue::Float32(q_f32) = &params.query
            {
                let plan = if params.probes.is_some() {
                    router.route_allowed(q_f32, probes, Some(&allowed_seg_ids))
                } else {
                    let n_lists = router_allowed_list_count(&router, &allowed_seg_ids);
                    let min_probes = crate::core::resources::adaptive_min_probes(probes, n_lists);
                    let max_probes =
                        crate::core::resources::adaptive_max_probes(n_lists, min_probes);
                    if max_probes <= min_probes {
                        router.route_allowed(q_f32, min_probes, Some(&allowed_seg_ids))
                    } else {
                        let factor =
                            crate::core::resources::adaptive_probe_factor_for_dim(router.dim);
                        router.route_allowed_adaptive(
                            q_f32,
                            min_probes,
                            max_probes,
                            factor,
                            Some(&allowed_seg_ids),
                        )
                    }
                };
                if !plan.candidate_segments.is_empty() {
                    let routed: HashSet<String> = router
                        .segment_indices
                        .iter()
                        .map(|(seg, _)| seg.clone())
                        .filter(|seg| allowed_seg_ids.contains(seg))
                        .collect();
                    params.candidate_segments = Some(Arc::new(plan.candidate_segments));
                    params.routed_segments = Some(Arc::new(routed));
                    params.targeted_clusters = Some(Arc::new(plan.segment_clusters));
                }
            }
        }

        let vector_list = vec![params];
        let candidates: Vec<ManifestEntry> = planner
            .prune_entries(&entries_after_filter, None, Some(&vector_list))
            .into_iter()
            .map(|(e, _)| e)
            .collect();

        let p = &vector_list[0];
        let request =
            VectorSearchRequest::new(p.column.clone(), p.query.clone(), p.k, p.metric, p.use_mmap)
                .with_filter(filter)
                .with_ef_search(p.ef_search)
                .with_probes(p.probes)
                .with_refine_factor(p.refine_factor)
                .with_targeted_clusters(p.targeted_clusters.clone())
                .with_iceberg_schema(iceberg_schema)
                .with_config(self.query_config.clone());

        let scored_results = crate::core::query::execute_vector_search_raw_with_config(
            candidates,
            self.store.clone(),
            self.data_store.clone(),
            &self.uri,
            request,
        )
        .await?;

        crate::telemetry::metrics::SEARCH_LATENCY_SECONDS
            .observe(start_time.elapsed().as_secs_f64());
        Ok(scored_results)
    }

    #[tracing::instrument(skip(self))]
    pub async fn execute_keyword_search_as_scored(
        &self,
        params: KeywordSearchParams,
    ) -> Result<Vec<ScoredResult>> {
        self.execute_keyword_search_as_scored_filtered(params, None)
            .await
    }

    /// BM25 retrieval with an optional scalar pre-filter.
    ///
    /// The reader turns the predicate into a row-id bitmap and drops excluded
    /// documents before the per-segment top-k is truncated.
    pub async fn execute_keyword_search_as_scored_filtered(
        &self,
        params: KeywordSearchParams,
        filter: Option<FilterExpr>,
    ) -> Result<Vec<ScoredResult>> {
        let manifest_manager = self.manifest_manager();
        let (manifest, all_entries, _) = manifest_manager.load_latest_full_arc().await?;
        self.execute_keyword_search_as_scored_pinned(params, filter, manifest, all_entries)
            .await
    }

    /// BM25 retrieval against an already-loaded `(manifest, entries)` snapshot.
    pub(crate) async fn execute_keyword_search_as_scored_pinned(
        &self,
        params: KeywordSearchParams,
        filter: Option<FilterExpr>,
        manifest: Arc<Manifest>,
        all_entries: Arc<Vec<ManifestEntry>>,
    ) -> Result<Vec<ScoredResult>> {
        validate_manifest_column(&manifest, &params.column)?;
        let start_time = std::time::Instant::now();
        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();

        let candidates: Vec<ManifestEntry> = if filter.is_some() {
            QueryPlanner::new()
                .prune_entries(&all_entries, filter.as_ref(), None)
                .into_iter()
                .map(|(e, _)| e)
                .collect()
        } else {
            all_entries.as_ref().clone()
        };

        let mut all_scored = Vec::new();
        for entry in candidates {
            let segment_id =
                crate::core::segment::segment_id_from_path(&entry.file_path).to_string();
            let mut reader = self.segment_reader(&entry)?;
            if let Some(ref s) = iceberg_schema {
                reader = reader.with_iceberg_schema(s.clone());
            }
            let matches = match reader
                .keyword_search_index(
                    &params.column,
                    &params.query,
                    1000,
                    &params.params(),
                    params.analyzer.as_deref(),
                    filter.as_ref(),
                )
                .await
            {
                Ok(m) => m,
                Err(e) => {
                    // Issue #100: a segment without the index — a newly
                    // appended file before the background build catches up —
                    // must still contribute matches. Fall back to a Parquet
                    // scan of the column: a row matches when its tokenized
                    // text contains any query token, scored uniformly so it
                    // surfaces in the fused ranking.
                    if !e.to_string().contains("No keyword/inverted index found") {
                        return Err(e);
                    }
                    reader
                        .keyword_scan_fallback(&params.column, &params.query, filter.as_ref())
                        .await?
                }
            };

            for (row_id, score) in matches {
                all_scored.push(ScoredResult {
                    segment_id: segment_id.clone(),
                    row_id: row_id as u32,
                    score,
                });
            }
        }
        // Global best-first order: per-segment results were concatenated above,
        // and RRF rank fusion requires each input list sorted by score desc.
        all_scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        crate::telemetry::metrics::SEARCH_LATENCY_SECONDS
            .observe(start_time.elapsed().as_secs_f64());
        Ok(all_scored)
    }

    #[tracing::instrument(skip(self))]
    pub async fn execute_phrase_search_as_scored(
        &self,
        column: &str,
        phrase: &str,
        slop: usize,
        analyzer: Option<&str>,
    ) -> Result<Vec<ScoredResult>> {
        self.execute_phrase_search_as_scored_filtered(column, phrase, slop, analyzer, None)
            .await
    }

    /// Position-aware phrase search with an optional scalar pre-filter and
    /// partition pruning.
    #[tracing::instrument(skip(self))]
    pub async fn execute_phrase_search_as_scored_filtered(
        &self,
        column: &str,
        phrase: &str,
        slop: usize,
        analyzer: Option<&str>,
        filter: Option<FilterExpr>,
    ) -> Result<Vec<ScoredResult>> {
        let start_time = std::time::Instant::now();
        let manifest_manager = self.manifest_manager();
        let (manifest, all_entries, _) = manifest_manager.load_latest_full().await?;
        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();

        let candidates: Vec<ManifestEntry> = if filter.is_some() {
            QueryPlanner::new()
                .prune_entries(&all_entries, filter.as_ref(), None)
                .into_iter()
                .map(|(e, _)| e)
                .collect()
        } else {
            all_entries
        };

        let mut all_scored = Vec::new();
        for entry in candidates {
            let segment_id =
                crate::core::segment::segment_id_from_path(&entry.file_path).to_string();
            let mut reader = self.segment_reader(&entry)?;
            if let Some(ref s) = iceberg_schema {
                reader = reader.with_iceberg_schema(s.clone());
            }
            let matches = reader
                .phrase_search_index_filtered(column, phrase, 1000, slop, analyzer, filter.as_ref())
                .await?;

            for (row_id, score) in matches {
                all_scored.push(ScoredResult {
                    segment_id: segment_id.clone(),
                    row_id: row_id as u32,
                    score,
                });
            }
        }
        all_scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        crate::telemetry::metrics::SEARCH_LATENCY_SECONDS
            .observe(start_time.elapsed().as_secs_f64());
        Ok(all_scored)
    }

    /// Helper to fetch full RecordBatches for a set of fused IDs
    pub async fn fetch_results_by_id(
        &self,
        results: Vec<ScoredResult>,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        if results.is_empty() {
            return Ok(vec![]);
        }
        let manifest_manager = self.manifest_manager();
        let (manifest, all_entries, _) = manifest_manager.load_latest_full_arc().await?;
        self.fetch_results_by_id_with_entries(results, columns, &manifest, &all_entries)
            .await
    }

    /// Fetch full RecordBatches for `results` using an already-loaded
    /// `(manifest, all_entries)` snapshot, avoiding redundant manifest lookups
    /// and deep clones on the hot query path.
    pub(crate) async fn fetch_results_by_id_with_entries(
        &self,
        results: Vec<ScoredResult>,
        columns: Option<&[&str]>,
        manifest: &crate::core::manifest::Manifest,
        all_entries: &[crate::core::manifest::ManifestEntry],
    ) -> Result<Vec<RecordBatch>> {
        if results.is_empty() {
            return Ok(vec![]);
        }

        // Score-only short-circuit (vector-search I/O optimisation).
        //
        // The score is already in hand from the HNSW/BM25 index search, and the
        // engine synthesises the distance column *after* reading Parquet. So a
        // query that projects nothing but the score was reading every column of
        // every matched row for a value it already had. Emit it directly.
        if let Some(cols) = columns.filter(|c| !c.is_empty()) {
            let score_like = |c: &str| c == "distance" || c == "_distance" || c == "score";
            if cols.iter().all(|c| score_like(c)) {
                let scores: Vec<f32> = results.iter().map(|r| r.score).collect();
                let fields: Vec<arrow::datatypes::Field> = cols
                    .iter()
                    .map(|c| {
                        arrow::datatypes::Field::new(*c, arrow::datatypes::DataType::Float32, false)
                    })
                    .collect();
                let schema = Arc::new(arrow::datatypes::Schema::new(fields));
                let arrays: Vec<Arc<dyn arrow::array::Array>> = cols
                    .iter()
                    .map(|_| {
                        Arc::new(arrow::array::Float32Array::from(scores.clone()))
                            as Arc<dyn arrow::array::Array>
                    })
                    .collect();
                return Ok(vec![RecordBatch::try_new(schema, arrays)?]);
            }
        }

        // Group by segment to minimize I/O. The grouping keeps the order in
        // which each segment first appears in `results`, so the walks below
        // follow rank order instead of `HashMap` iteration order.
        let mut by_segment: Vec<(String, Vec<(u32, f32)>)> = Vec::new();
        let mut segment_slots: HashMap<String, usize> = HashMap::new();
        // Join rank back to the row by identity: `(segment_id, row_id)` maps to
        // the first rank that requested that row. Hydration returns the
        // surviving row ids, so tied scores cannot collide and dropped rows do
        // not shift ranks.
        let mut rank_by_row: HashMap<String, HashMap<u32, usize>> = HashMap::new();
        for (rank, r) in results.iter().enumerate() {
            rank_by_row
                .entry(r.segment_id.clone())
                .or_default()
                .entry(r.row_id)
                .or_insert(rank);
            let slot = *segment_slots
                .entry(r.segment_id.clone())
                .or_insert_with(|| {
                    by_segment.push((r.segment_id.clone(), Vec::new()));
                    by_segment.len() - 1
                });
            by_segment[slot].1.push((r.row_id, r.score));
        }

        let mut final_batches = Vec::new();
        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();

        // Hydrate the winning segments concurrently. Each segment read is
        // independent I/O over its covering row groups, and a top-k that
        // scatters one or two rows across N segments otherwise pays N
        // sequential round trips. Measured on the 100M sq8 arm: 8 segments at
        // about 22 ms each, 176 ms of a 188 ms query, while the codes scan
        // itself costs 3 ms. `try_join_all` preserves the first-appearance
        // segment order, so the result stream stays deterministic.
        let mut hydrate_futures = Vec::with_capacity(by_segment.len());
        for (seg_id, rows) in by_segment {
            if seg_id == "vector_path" {
                continue;
            }
            let rank_by_row = std::sync::Arc::new(rank_by_row.remove(&seg_id).unwrap_or_default());

            // Find segment in all entries by exact segment id or path equality
            let entry = all_entries
                .iter()
                .find(|e| {
                    crate::core::segment::segment_id_from_path(&e.file_path) == seg_id
                        || e.file_path == seg_id
                })
                .ok_or_else(|| anyhow::anyhow!("Segment {} not found in manifest", seg_id))?;

            let mut reader = self.segment_reader(entry)?;
            if let Some(ref s) = iceberg_schema {
                reader = reader.with_iceberg_schema(s.clone());
            }

            // Hydrate rows and restore the requested rank order by surviving
            // physical row id. A segment whose rows were all deleted/filtered
            // returns no batch and does not shift later ranks.
            hydrate_futures.push(async move {
                let Some((returned_ids, batch)) =
                    reader.read_rows_by_id_with_row_ids(rows, columns).await?
                else {
                    return Ok::<Option<RecordBatch>, anyhow::Error>(None);
                };
                let mut rank_for_row = Vec::with_capacity(returned_ids.len());
                for row_id in returned_ids {
                    let rank = rank_by_row.get(&row_id).copied().ok_or_else(|| {
                        anyhow::anyhow!(
                            "hydration returned row {row_id} outside the requested result set"
                        )
                    })?;
                    rank_for_row.push(rank);
                }
                let batch = reorder_by_ranks(batch, &rank_for_row)?;
                Ok(Some(batch))
            });
        }
        let hydrated: Vec<Option<RecordBatch>> =
            futures::future::try_join_all(hydrate_futures).await?;
        final_batches.extend(hydrated.into_iter().flatten());

        Ok(final_batches)
    }

    /// Run dense-vector and BM25 retrieval, fuse them with RRF, and return the
    /// hydrated rows with the fused score in an `rrf_score` column.
    ///
    /// This is the shared core path behind the Python `hybrid_search` helper and
    /// the SQL/connector surfaces. Ranking is delegated to
    /// [`HybridSearchCoordinator`] so every surface uses the same RRF formula.
    pub async fn hybrid_search_batches(
        &self,
        text_column: &str,
        query_text: &str,
        vector_column: &str,
        query_vector: Vec<f32>,
        k: usize,
        rrf_k: f32,
    ) -> Result<Vec<RecordBatch>> {
        self.hybrid_search_batches_filtered(
            text_column,
            query_text,
            vector_column,
            query_vector,
            k,
            rrf_k,
            None,
        )
        .await
    }

    /// Hybrid retrieval with an optional scalar predicate.
    ///
    /// The predicate is parsed once and applied as a residual filter to the
    /// hydrated fused rows, while `outcome.results` keeps the pre-filter fused
    /// candidate list. This is what makes `filter` work on the Trino/Spark
    /// `hybrid_search` surfaces instead of being rejected or silently ignored.
    #[allow(clippy::too_many_arguments)]
    pub async fn hybrid_search_batches_filtered(
        &self,
        text_column: &str,
        query_text: &str,
        vector_column: &str,
        query_vector: Vec<f32>,
        k: usize,
        rrf_k: f32,
        filter: Option<&str>,
    ) -> Result<Vec<RecordBatch>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let per_arm = k.saturating_mul(2);
        let vector_params =
            VectorSearchParams::new(vector_column, VectorValue::Float32(query_vector), per_arm);
        let keyword_params = KeywordSearchParams::new(text_column, query_text);
        let config = HybridSearchConfig {
            rrf_k: Some(rrf_k),
            dense_k: None,
            bm25_k: Some(per_arm),
        };
        let rows = self
            .hybrid_search_outcome_filtered(
                Some(vector_params),
                Some(keyword_params),
                k,
                &config,
                filter,
            )
            .await?;
        Ok(rows.batches)
    }

    /// Hybrid retrieval returning both hydrated row batches and the arm outcome
    /// metadata (status, latency, candidate counts, snapshot version).
    ///
    /// The batches carry these reserved trailing columns in this order after
    /// the table's own columns: `rrf_score` (Float32, higher-better),
    /// `dense_score` (Float32, nullable, native distance, lower-better),
    /// `dense_rank` (UInt32, nullable, 1-indexed), `bm25_score` (Float32,
    /// nullable, higher-better), `bm25_rank` (UInt32, nullable, 1-indexed),
    /// and `provenance` (Utf8, `"dense+bm25" | "dense" | "bm25"`). Rows are
    /// returned in fused rank order, with ties broken by
    /// `(segment_id, row_id)`.
    ///
    /// `outcome.results` is the pre-filter fused candidate list (truncated to
    /// `limit` before hydration); `batches` is hydrated from that list and then
    /// has the optional residual SQL filter applied. A residual filter can
    /// therefore drop rows after the fused limit was chosen, so `batches` may
    /// contain fewer than `limit` rows even when more matching rows exist.
    /// Callers that need a full page under a residual filter must over-fetch
    /// or page over filtered results.
    ///
    /// When one arm fails the surviving arm's rows are still returned, scored
    /// through the same RRF formula; only when every requested arm fails does
    /// this return an error combining both failures. Both arms and row
    /// hydration read from one pinned manifest snapshot. Snapshot pinning is
    /// deterministic for a single query; segment ids and row ids can change
    /// after compaction.
    pub async fn hybrid_search_outcome_filtered(
        &self,
        vector_params: Option<VectorSearchParams>,
        keyword_params: Option<KeywordSearchParams>,
        limit: usize,
        config: &HybridSearchConfig,
        filter: Option<&str>,
    ) -> Result<HybridSearchRows> {
        if limit == 0 {
            return Ok(HybridSearchRows {
                batches: Vec::new(),
                outcome: HybridSearchOutcome::empty(),
            });
        }
        let filter_expr = match filter.map(str::trim).filter(|sql| !sql.is_empty()) {
            Some(sql) => Some(FilterExpr::parse_sql(sql, self.arrow_schema()).await?),
            None => None,
        };
        let coordinator = HybridSearchCoordinator::new();
        let outcome = coordinator
            .execute_hybrid(self, None, vector_params, keyword_params, limit, config)
            .await?;
        if outcome.results.is_empty() {
            return Ok(HybridSearchRows {
                batches: Vec::new(),
                outcome,
            });
        }

        let mut batches = self
            .hydrate_hybrid_results(&outcome.results, &outcome.manifest, &outcome.all_entries)
            .await?;
        // Residual predicate.
        //
        // Candidate generation already intersects an indexed column's row-id
        // bitmap, but a column without a scalar/inverted index yields no bitmap
        // at all — the predicate would then be a silent no-op. Evaluate it
        // against the hydrated rows so `filter` is always honoured.
        if let Some(expr) = filter_expr.as_ref() {
            let planner = QueryPlanner::new();
            let mut filtered = Vec::with_capacity(batches.len());
            for batch in batches {
                let kept = planner.filter_expr(&batch, expr)?;
                if kept.num_rows() > 0 {
                    filtered.push(kept);
                }
            }
            batches = filtered;
        }
        Ok(HybridSearchRows { batches, outcome })
    }

    /// Hydrate fused results from one pinned snapshot and append the RRF
    /// metadata columns in fused rank order.
    pub(crate) async fn hydrate_hybrid_results(
        &self,
        results: &[FusedResult],
        manifest: &Manifest,
        all_entries: &[ManifestEntry],
    ) -> Result<Vec<RecordBatch>> {
        use std::collections::BTreeMap;

        if results.is_empty() {
            return Ok(Vec::new());
        }

        // Group by segment id (BTreeMap gives ascending segment ids, matching
        // the fused tie-breaker). Within a segment, sort requested rows by
        // row-id ascending; hydration returns surviving physical row ids, which
        // map each hydrated row back to its fused entry by identity rather than
        // by score bits or positional queues.
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, result) in results.iter().enumerate() {
            groups
                .entry(result.segment_id.clone())
                .or_default()
                .push(idx);
        }
        let iceberg_schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned();

        let mut hydrate_futures = Vec::with_capacity(groups.len());
        for (seg_id, mut indices) in groups {
            if seg_id == "vector_path" {
                continue;
            }
            indices.sort_by_key(|&i| results[i].row_id);
            let entry = all_entries
                .iter()
                .find(|e| {
                    crate::core::segment::segment_id_from_path(&e.file_path) == seg_id
                        || e.file_path == seg_id
                })
                .ok_or_else(|| anyhow::anyhow!("Segment {} not found in manifest", seg_id))?;
            let mut reader = self.segment_reader(entry)?;
            if let Some(ref s) = iceberg_schema {
                reader = reader.with_iceberg_schema(s.clone());
            }
            let rows: Vec<(u32, f32)> = indices
                .iter()
                .map(|&i| (results[i].row_id, results[i].rrf_score))
                .collect();
            let mut fused_index_by_row: HashMap<u32, usize> = HashMap::new();
            for &i in &indices {
                if fused_index_by_row.insert(results[i].row_id, i).is_some() {
                    anyhow::bail!(
                        "hybrid hydration: duplicate fused row id {} in segment {}",
                        results[i].row_id,
                        seg_id
                    );
                }
            }
            hydrate_futures.push(async move {
                let Some((returned_ids, batch)) =
                    reader.read_rows_by_id_with_row_ids(rows, None).await?
                else {
                    return Ok::<Option<(Vec<usize>, RecordBatch)>, anyhow::Error>(None);
                };
                let mut aligned = Vec::with_capacity(returned_ids.len());
                for row_id in returned_ids {
                    let idx = fused_index_by_row.get(&row_id).copied().ok_or_else(|| {
                        anyhow::anyhow!(
                            "hybrid hydration: returned row {row_id} not among fused candidates"
                        )
                    })?;
                    aligned.push(idx);
                }
                Ok(Some((aligned, batch)))
            });
        }

        let hydrated = futures::future::try_join_all(hydrate_futures).await?;
        let mut aligned_all: Vec<usize> = Vec::new();
        let mut batches: Vec<RecordBatch> = Vec::with_capacity(hydrated.len());
        for (aligned, batch) in hydrated.into_iter().flatten() {
            aligned_all.extend(aligned);
            batches.push(batch);
        }
        if batches.is_empty() {
            return Ok(Vec::new());
        }
        let concat = if batches.len() == 1 {
            batches.remove(0)
        } else {
            let schema = batches[0].schema();
            arrow::compute::concat_batches(&schema, &batches)?
        };

        // Sort rows into fused rank order. `results` is already in fused rank
        // order, so the global fused index is the rank.
        let mut order: Vec<usize> = (0..concat.num_rows()).collect();
        order.sort_by_key(|&pos| aligned_all.get(pos).copied().unwrap_or(usize::MAX));
        let take_indices =
            arrow::array::UInt32Array::from(order.iter().map(|&p| p as u32).collect::<Vec<_>>());
        let ordered = arrow::compute::take_record_batch(&concat, &take_indices)?;

        // Rename the appended `distance` column to `rrf_score`, then append the
        // per-arm metadata columns.
        let mut fields: Vec<Arc<arrow::datatypes::Field>> = Vec::new();
        for field in ordered.schema().fields() {
            if field.name() == "distance" {
                fields.push(Arc::new(arrow::datatypes::Field::new(
                    "rrf_score",
                    arrow::datatypes::DataType::Float32,
                    false,
                )));
            } else {
                fields.push(field.clone());
            }
        }
        let mut columns: Vec<Arc<dyn Array>> = ordered.columns().to_vec();

        let mut dense_scores: Vec<Option<f32>> = Vec::with_capacity(order.len());
        let mut dense_ranks: Vec<Option<u32>> = Vec::with_capacity(order.len());
        let mut bm25_scores: Vec<Option<f32>> = Vec::with_capacity(order.len());
        let mut bm25_ranks: Vec<Option<u32>> = Vec::with_capacity(order.len());
        let mut provenances: Vec<&'static str> = Vec::with_capacity(order.len());
        for &pos in &order {
            let fused = aligned_all
                .get(pos)
                .and_then(|&idx| results.get(idx))
                .ok_or_else(|| anyhow::anyhow!("hybrid hydration: fused row index out of range"))?;
            dense_scores.push(fused.dense_score);
            dense_ranks.push(fused.dense_rank);
            bm25_scores.push(fused.bm25_score);
            bm25_ranks.push(fused.bm25_rank);
            provenances.push(fused.provenance.as_str());
        }

        fields.push(Arc::new(arrow::datatypes::Field::new(
            "dense_score",
            arrow::datatypes::DataType::Float32,
            true,
        )));
        columns.push(Arc::new(Float32Array::from(dense_scores)));
        fields.push(Arc::new(arrow::datatypes::Field::new(
            "dense_rank",
            arrow::datatypes::DataType::UInt32,
            true,
        )));
        columns.push(Arc::new(arrow::array::UInt32Array::from(dense_ranks)));
        fields.push(Arc::new(arrow::datatypes::Field::new(
            "bm25_score",
            arrow::datatypes::DataType::Float32,
            true,
        )));
        columns.push(Arc::new(Float32Array::from(bm25_scores)));
        fields.push(Arc::new(arrow::datatypes::Field::new(
            "bm25_rank",
            arrow::datatypes::DataType::UInt32,
            true,
        )));
        columns.push(Arc::new(arrow::array::UInt32Array::from(bm25_ranks)));
        fields.push(Arc::new(arrow::datatypes::Field::new(
            "provenance",
            arrow::datatypes::DataType::Utf8,
            false,
        )));
        columns.push(Arc::new(arrow::array::StringArray::from(provenances)));

        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema, columns)?;
        Ok(vec![batch])
    }

    /// Verifies the data integrity of all segments in the table by comparing
    /// their actual file checksums against the ones stored in the manifest.
    pub async fn verify_integrity_async(&self) -> Result<()> {
        let manifest_manager = self.manifest_manager();
        let (_manifest, all_entries, _version) = manifest_manager.load_latest_full().await?;

        for entry in all_entries {
            if let Some(expected_checksum) = &entry.file_checksum {
                let file_path = &entry.file_path;
                let is_remote = file_path.contains("://")
                    && !file_path.starts_with("file://")
                    && !file_path.starts_with("file:/");

                let mut hasher = sha2::Sha256::new();
                use futures::StreamExt;
                use sha2::Digest;

                if is_remote {
                    let path_str = if file_path.starts_with("s3://")
                        || file_path.starts_with("gcs://")
                        || file_path.starts_with("azure://")
                    {
                        let parts: Vec<&str> = file_path.split("://").collect();
                        if parts.len() > 1 {
                            let without_scheme = parts[1];
                            let path_parts: Vec<&str> = without_scheme.splitn(2, '/').collect();
                            if path_parts.len() > 1 {
                                path_parts[1].to_string()
                            } else {
                                without_scheme.to_string()
                            }
                        } else {
                            file_path.clone()
                        }
                    } else {
                        // Relative remote path
                        let uri_parts: Vec<&str> = self.uri.split("://").collect();
                        if uri_parts.len() > 1 {
                            let without_scheme = uri_parts[1];
                            let path_parts: Vec<&str> = without_scheme.splitn(2, '/').collect();
                            if path_parts.len() > 1 {
                                format!("{}/{}", path_parts[1], file_path)
                            } else {
                                file_path.to_string()
                            }
                        } else {
                            file_path.clone()
                        }
                    };

                    let path = object_store::path::Path::parse(&path_str)?;
                    let mut stream = self.store.get(&path).await?.into_stream();
                    while let Some(chunk_result) = stream.next().await {
                        let chunk = chunk_result?;
                        hasher.update(&chunk);
                    }
                } else {
                    let mut local_path =
                        std::path::PathBuf::from(benodb_iceberg::strip_file_scheme(&self.uri));
                    if !file_path.starts_with('/')
                        && !file_path.starts_with("file://")
                        && !file_path.starts_with("file:/")
                    {
                        local_path.push(file_path);
                    } else {
                        local_path =
                            std::path::PathBuf::from(benodb_iceberg::strip_file_scheme(file_path));
                    }

                    tracing::debug!(
                        "verify_integrity_async: self.uri={}, file_path={}, local_path={:?}",
                        self.uri,
                        file_path,
                        local_path
                    );

                    let mut file = std::fs::File::open(&local_path).map_err(|e| {
                        anyhow::anyhow!(
                            "Failed to open local data file {:?} for integrity check: {}",
                            local_path,
                            e
                        )
                    })?;

                    let mut buffer = [0; 65536];
                    use std::io::Read;
                    while let Ok(n) = file.read(&mut buffer) {
                        if n == 0 {
                            break;
                        }
                        hasher.update(&buffer[..n]);
                    }
                }

                let actual_checksum = format!("{:x}", hasher.finalize());
                if &actual_checksum != expected_checksum {
                    anyhow::bail!(
                        "Data integrity validation failed for segment {}: expected checksum {}, but got {}",
                        file_path,
                        expected_checksum,
                        actual_checksum
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod cluster_delete_gate_tests {
    use super::cluster_index_deletes_supported;
    use crate::core::manifest::{DeleteContent, DeleteFile, Manifest, ManifestEntry};

    fn make_df(path: &str, content: DeleteContent) -> DeleteFile {
        DeleteFile {
            file_path: path.to_string(),
            content,
            partition_values: Default::default(),
            record_count: 1,
            file_size_bytes: 16,
            sequence_number: None,
        }
    }

    #[test]
    fn cluster_delete_gate_accepts_attached_position_and_dv_only() {
        let pos = make_df("del_pos.parquet", DeleteContent::Position);
        let dv = make_df(
            "del_dv.puffin",
            DeleteContent::DeletionVector {
                puffin_file_path: "del_dv.puffin".to_string(),
                content_offset: 0,
                content_size_in_bytes: 32,
                referenced_data_file: Some("seg0.parquet".to_string()),
            },
        );
        let eq = make_df(
            "del_eq.parquet",
            DeleteContent::Equality {
                equality_ids: vec![1],
            },
        );

        let mut manifest = Manifest::new(1, Vec::new(), None);
        let mut entry = ManifestEntry {
            file_path: "seg0.parquet".to_string(),
            ..Default::default()
        };

        // Clean table.
        assert!(cluster_index_deletes_supported(
            &manifest,
            std::slice::from_ref(&entry)
        ));

        // Attached position delete + DV.
        manifest.delete_files = vec![pos.clone(), dv.clone()];
        entry.delete_files = vec![pos.clone(), dv];
        assert!(cluster_index_deletes_supported(
            &manifest,
            std::slice::from_ref(&entry)
        ));

        // Unlinked manifest position delete falls back.
        let orphan = make_df("orphan.parquet", DeleteContent::Position);
        manifest.delete_files.push(orphan);
        assert!(!cluster_index_deletes_supported(
            &manifest,
            std::slice::from_ref(&entry)
        ));

        // Equality delete falls back (both manifest and entry).
        manifest.delete_files = vec![eq.clone()];
        entry.delete_files = vec![pos];
        assert!(!cluster_index_deletes_supported(
            &manifest,
            std::slice::from_ref(&entry)
        ));

        manifest.delete_files.clear();
        entry.delete_files = vec![eq];
        assert!(!cluster_index_deletes_supported(
            &manifest,
            std::slice::from_ref(&entry)
        ));
    }

    #[test]
    fn merge_cluster_and_buffer_batches_sorts_and_truncates() {
        use super::merge_cluster_and_buffer_batches;
        use arrow::array::{Float32Array, Int32Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;

        let table_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("distance", DataType::Float32, false),
        ]));
        let base = RecordBatch::try_new(
            batch_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10, 20])),
                Arc::new(Float32Array::from(vec![1.5, 0.2])),
            ],
        )
        .unwrap();
        let buffer = RecordBatch::try_new(
            batch_schema,
            vec![
                Arc::new(Int32Array::from(vec![99, 100])),
                Arc::new(Float32Array::from(vec![0.1, 0.8])),
            ],
        )
        .unwrap();

        let merged =
            merge_cluster_and_buffer_batches(vec![base, buffer], None, &table_schema, 3).unwrap();
        assert_eq!(merged.num_rows(), 3);
        let ids = merged
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(ids.values(), &[99, 20, 100]);
    }

    #[test]
    fn derived_router_probes_caps_fanout_and_respects_allowed_segments() {
        use super::{HashSet, ManifestEntry, default_probes, derived_router_probes};
        use crate::core::index::VectorMetric;
        use crate::core::index::vector_router::{CentroidRecord, TableVectorRouter};
        use crate::core::manifest::IndexFile;

        let dim = 128;
        let mut records = Vec::new();
        let mut entries = Vec::new();
        for seg in 0..10 {
            let seg_id = format!("seg_{seg}");
            for cid in 0..20 {
                records.push(CentroidRecord {
                    segment_id: seg_id.clone(),
                    cluster_id: cid,
                    centroid: vec![0.0; dim],
                });
            }
            entries.push(ManifestEntry {
                file_path: format!("{seg_id}.parquet"),
                record_count: 100_000,
                index_files: vec![IndexFile {
                    index_category: "vector".to_string(),
                    column_name: "embedding".to_string(),
                    algorithm: "hnsw_f32".to_string(),
                    ..Default::default()
                }],
                ..Default::default()
            });
        }
        let router = TableVectorRouter::new(dim, VectorMetric::L2, records);
        let all_allowed: HashSet<String> = (0..10).map(|s| format!("seg_{s}")).collect();

        let unfiltered = derived_router_probes(&entries, "embedding", &router, &all_allowed, false);
        assert!(
            (2..=32).contains(&unfiltered),
            "expected bounded router probes, got {unfiltered}"
        );
        assert!(
            unfiltered < default_probes(router.len()),
            "router probes {unfiltered} must beat sqrt*5 default {}",
            default_probes(router.len())
        );

        let filtered = derived_router_probes(&entries, "embedding", &router, &all_allowed, true);
        assert!(
            (20..=32).contains(&filtered),
            "expected filtered router floor [20, 32], got {filtered}"
        );

        let none_allowed = HashSet::new();
        assert_eq!(
            derived_router_probes(&entries, "embedding", &router, &none_allowed, false),
            0
        );
    }
}
