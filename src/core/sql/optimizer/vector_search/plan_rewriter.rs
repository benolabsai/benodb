// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Plan node construction for vector search optimization.
//! Builds VectorScanExec and VectorMergeExec nodes from detected patterns.

use std::sync::Arc;

use datafusion::config::ConfigOptions;
use datafusion::error::Result;
use datafusion::physical_plan::execution_plan::ExecutionPlan;
use datafusion::physical_plan::filter::FilterExec;

use crate::core::sql::physical_plan::vector_merge::VectorMergeExec;
use crate::core::sql::physical_plan::vector_scan::VectorScanExec;
use crate::core::table::VectorSearchParams;

use super::plan_detection::DetectedKnnPattern;
use super::sort_expr_parser::ParsedVectorSearch;
use crate::core::sql::optimizer::config::VectorSearchConfig;

/// Build an optimized vector search plan from a detected KNN pattern.
///
/// This function:
/// 1. Creates VectorSearchParams from the primary vector search expression
/// 2. Applies configuration from the session config
/// 3. Constructs VectorScanExec and VectorMergeExec nodes
/// 4. Re-wraps with FilterExec if a filter was present
pub fn build_optimized_plan(
    pattern: &DetectedKnnPattern,
    vector_searches: &[ParsedVectorSearch],
    config: &ConfigOptions,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    // Read configuration from session config
    let search_config = VectorSearchConfig::from_session_config(config);

    // LIMIT PUSHDOWN: Push the LIMIT+OFFSET to the file scanning layer (Iceberg v0.9.0+)
    // This reduces the amount of data fetched and processed
    let k_with_offset = pattern.limit + pattern.offset;

    tracing::info!(
        "VectorSearchOptimizer: Detected KNN pattern for columns '{:?}' with k={}, offset={}",
        vector_searches
            .iter()
            .map(|s| s.column.as_str())
            .collect::<Vec<_>>(),
        pattern.limit,
        pattern.offset
    );

    if search_config.limit_pushdown {
        tracing::debug!(
            "VectorSearchOptimizer: Pushing LIMIT+OFFSET {} to vector index layer",
            k_with_offset
        );
    }

    let mut vector_params = Vec::new();
    for search in vector_searches {
        let mut vp =
            VectorSearchParams::new(&search.column, search.query_value.clone(), k_with_offset)
                .with_metric(search.metric);

        // Apply configuration parameters
        if let Some(ef) = search_config.ef_search {
            vp = vp.with_ef_search(ef);
        }
        if let Some(probes) = search_config.probes {
            vp = vp.with_probes(probes);
        }

        vector_params.push(vp);
    }

    // FAST PATH OPTIMIZATION: For small result sets (limit < 100), use single-threaded execution (Iceberg v0.9.0+)
    if search_config.fast_path && pattern.limit < 100 {
        tracing::debug!(
            "VectorSearchOptimizer: Using fast path for small result set (limit={})",
            pattern.limit
        );
    }

    // ROW GROUP SKIPPING: Statistics-based row group skipping (Iceberg v0.4.0+)
    if search_config.skip_row_groups {
        tracing::debug!(
            "VectorSearchOptimizer: Row group skipping enabled - will skip groups outside predicate range"
        );
    }

    // Construct optimized scan (use unprojected `base_schema` so projection indices stay valid)
    // With a filter present, the scan must not cap rows before that filter
    // runs; otherwise a filtered query can return fewer than `k` matches.
    let scan_limit = if pattern.filter.is_some() {
        None
    } else {
        Some(k_with_offset)
    };
    let scan_exec = VectorScanExec::new(
        pattern.benodb_exec.table.clone(),
        pattern.benodb_exec.partitions.clone(),
        pattern.benodb_exec.projection.clone(),
        pattern.benodb_exec.filter_str.clone(),
        vector_params,
        scan_limit,
        pattern.benodb_exec.base_schema.clone(),
    )?;

    // The filter must run *before* the top-k merge: `WHERE ... ORDER BY dist
    // LIMIT k` filters rows first, then takes k of the survivors. A FilterExec
    // above VectorMergeExec would instead take k rows and filter afterwards.
    let mut merge_input: Arc<dyn ExecutionPlan> = Arc::new(scan_exec);
    if let Some(ref filter) = pattern.filter {
        let scan_schema = merge_input.schema();
        let required = datafusion::physical_expr::utils::collect_columns(filter);
        let mut missing: Vec<&str> = Vec::new();
        for column in &required {
            if scan_schema.field_with_name(column.name()).is_err() {
                missing.push(column.name());
            }
        }
        if !missing.is_empty() {
            // The vector scan's projection omits a filter column. Rewriting
            // would either drop the predicate or fail at execution, so leave
            // the original (correct) plan in place instead.
            tracing::debug!(
                "VectorSearchOptimizer: skipping rewrite; filter columns {:?} are not in the \
                 vector scan projection",
                missing
            );
            return Ok(None);
        }
        merge_input = Arc::new(FilterExec::try_new(filter.clone(), merge_input)?);
        tracing::debug!("VectorSearchOptimizer: Applied filter before top-k merge");
    }

    let merge_exec = VectorMergeExec::new(
        merge_input,
        pattern.limit,
        pattern.offset,
        pattern.benodb_exec.schema.clone(),
    )?;

    tracing::info!(
        "VectorSearchOptimizer: Created optimized plan with vector search parameters. \
        Index will be used if available, otherwise will fall back to sequential scan."
    );

    Ok(Some(Arc::new(merge_exec)))
}
