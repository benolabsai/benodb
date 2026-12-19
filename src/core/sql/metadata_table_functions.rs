// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Read-only metadata table functions — observability from every SQL surface.
//!
//! ```sql
//! SELECT * FROM benodb_snapshots('documents');
//! SELECT * FROM benodb_table_stats('documents');
//! ```
//!
//! `benodb_snapshots(table[, limit])` — snapshot history, newest first:
//! `snapshot_id` (Int64, feeds `AS OF`), `parent_snapshot_id` (Int64, nullable)
//! and `committed_at` (Timestamp ns).
//!
//! `benodb_table_stats(table)` — one summary row from `Table::stats_async`,
//! pure metadata (no scan): `row_count`, `physical_row_count`,
//! `data_file_count`, `delete_file_count`, `manifest_file_count`,
//! `total_size_bytes`, `partition_count`, `snapshot_count`,
//! `needs_compaction` (Boolean), `index_coverage` (Utf8 JSON).
//!
//! Both are DataFusion table functions registered on the engine session and
//! every ad-hoc SQL context, so Python `Session`, Flight SQL, the Spark
//! pass-through reader, Trino, dbt and MCP inherit them with no per-connector
//! code (matching `graph_*` and `subscribe_events`).

use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, Int64Array, StringArray, TimestampNanosecondArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use async_trait::async_trait;
use datafusion::catalog::{Session, TableFunctionImpl, TableProvider};
use datafusion::common::plan_err;
use datafusion::datasource::TableType;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::SessionState;
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::scalar::ScalarValue;

use crate::core::sql::graph_udf::graph_table_functions::resolve_table;

/// Snapshot history table function.
pub const BENODB_SNAPSHOTS: &str = "benodb_snapshots";
/// Table statistics table function.
pub const BENODB_TABLE_STATS: &str = "benodb_table_stats";

/// Every metadata table function name.
pub fn metadata_table_function_names() -> Vec<String> {
    vec![BENODB_SNAPSHOTS.to_string(), BENODB_TABLE_STATS.to_string()]
}

/// Register the metadata table functions on a DataFusion context.
pub fn register_metadata_table_functions(ctx: &mut datafusion::prelude::SessionContext) {
    ctx.register_udtf(BENODB_SNAPSHOTS, Arc::new(SnapshotsFunc));
    ctx.register_udtf(BENODB_TABLE_STATS, Arc::new(TableStatsFunc));
}

/// Schema of `benodb_snapshots(table[, limit])`.
fn snapshots_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("snapshot_id", DataType::Int64, false),
        Field::new("parent_snapshot_id", DataType::Int64, true),
        Field::new(
            "committed_at",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ),
    ]))
}

/// Schema of `benodb_table_stats(table)`.
fn table_stats_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("row_count", DataType::Int64, false),
        Field::new("physical_row_count", DataType::Int64, false),
        Field::new("data_file_count", DataType::Int64, false),
        Field::new("delete_file_count", DataType::Int64, false),
        Field::new("manifest_file_count", DataType::Int64, false),
        Field::new("total_size_bytes", DataType::Int64, false),
        Field::new("partition_count", DataType::Int64, false),
        Field::new("snapshot_count", DataType::Int64, false),
        Field::new("needs_compaction", DataType::Boolean, false),
        Field::new("index_coverage", DataType::Utf8, false),
    ]))
}

#[derive(Debug)]
struct SnapshotsFunc;

impl TableFunctionImpl for SnapshotsFunc {
    fn call(&self, args: &[Expr]) -> Result<Arc<dyn TableProvider>> {
        let table = args
            .first()
            .ok_or_else(|| {
                DataFusionError::Plan(format!("{BENODB_SNAPSHOTS} requires a table name"))
            })
            .and_then(as_string)?;
        let limit = args.get(1).map(as_u64).transpose()?.map(|n| n as usize);
        Ok(Arc::new(SnapshotsProvider { table, limit }))
    }
}

#[derive(Debug)]
struct SnapshotsProvider {
    table: String,
    limit: Option<usize>,
}

#[async_trait]
impl TableProvider for SnapshotsProvider {
    fn schema(&self) -> SchemaRef {
        snapshots_schema()
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let session_state = state
            .as_any()
            .downcast_ref::<SessionState>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "{BENODB_SNAPSHOTS} requires a DataFusion SessionState"
                ))
            })?;
        let table = resolve_table(session_state, &self.table).await?;
        let batch = snapshots_batch(&table, self.limit).await?;
        let mem = datafusion::datasource::memory::MemTable::try_new(
            snapshots_schema(),
            vec![vec![batch]],
        )?;
        mem.scan(state, projection, filters, limit).await
    }
}

#[derive(Debug)]
struct TableStatsFunc;

impl TableFunctionImpl for TableStatsFunc {
    fn call(&self, args: &[Expr]) -> Result<Arc<dyn TableProvider>> {
        let table = args
            .first()
            .ok_or_else(|| {
                DataFusionError::Plan(format!("{BENODB_TABLE_STATS} requires a table name"))
            })
            .and_then(as_string)?;
        Ok(Arc::new(TableStatsProvider { table }))
    }
}

#[derive(Debug)]
struct TableStatsProvider {
    table: String,
}

#[async_trait]
impl TableProvider for TableStatsProvider {
    fn schema(&self) -> SchemaRef {
        table_stats_schema()
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let session_state = state
            .as_any()
            .downcast_ref::<SessionState>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "{BENODB_TABLE_STATS} requires a DataFusion SessionState"
                ))
            })?;
        let table = resolve_table(session_state, &self.table).await?;
        let batch = table_stats_batch(&table).await?;
        let mem = datafusion::datasource::memory::MemTable::try_new(
            table_stats_schema(),
            vec![vec![batch]],
        )?;
        mem.scan(state, projection, filters, limit).await
    }
}

/// Build the snapshot-history batch for one table.
async fn snapshots_batch(
    table: &Arc<crate::core::table::Table>,
    limit: Option<usize>,
) -> Result<arrow::record_batch::RecordBatch> {
    let infos = table
        .snapshots_async(limit)
        .await
        .map_err(|e| DataFusionError::Execution(format!("{BENODB_SNAPSHOTS}: {e}")))?;
    let ids = Int64Array::from_iter_values(infos.iter().map(|i| i.version as i64));
    let parents = Int64Array::from_iter(infos.iter().map(|i| i.parent_version.map(|v| v as i64)));
    let committed = TimestampNanosecondArray::from_iter_values(
        infos
            .iter()
            .map(|i| i.timestamp_ms.saturating_mul(1_000_000)),
    );
    let columns: Vec<ArrayRef> = vec![Arc::new(ids), Arc::new(parents), Arc::new(committed)];
    arrow::record_batch::RecordBatch::try_new(snapshots_schema(), columns)
        .map_err(|e| DataFusionError::Execution(e.to_string()))
}

/// Build the single-row statistics batch for one table.
async fn table_stats_batch(
    table: &Arc<crate::core::table::Table>,
) -> Result<arrow::record_batch::RecordBatch> {
    let s = table
        .stats_async()
        .await
        .map_err(|e| DataFusionError::Execution(format!("{BENODB_TABLE_STATS}: {e}")))?;
    let coverage = serde_json::to_string(&s.index_coverage).unwrap_or_else(|_| "{}".to_string());
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![s.row_count as i64])),
        Arc::new(Int64Array::from(vec![s.physical_row_count as i64])),
        Arc::new(Int64Array::from(vec![s.data_file_count as i64])),
        Arc::new(Int64Array::from(vec![s.delete_file_count as i64])),
        Arc::new(Int64Array::from(vec![s.manifest_file_count as i64])),
        Arc::new(Int64Array::from(vec![s.total_size_bytes as i64])),
        Arc::new(Int64Array::from(vec![s.partition_count as i64])),
        Arc::new(Int64Array::from(vec![s.snapshot_count as i64])),
        Arc::new(BooleanArray::from(vec![s.needs_compaction])),
        Arc::new(StringArray::from(vec![coverage])),
    ];
    arrow::record_batch::RecordBatch::try_new(table_stats_schema(), columns)
        .map_err(|e| DataFusionError::Execution(e.to_string()))
}

/// Extract a string literal argument.
fn as_string(expr: &Expr) -> Result<String> {
    match expr {
        Expr::Literal(ScalarValue::Utf8(Some(s)), _)
        | Expr::Literal(ScalarValue::LargeUtf8(Some(s)), _)
        | Expr::Literal(ScalarValue::Utf8View(Some(s)), _) => Ok(s.clone()),
        other => plan_err!("expected a string literal, got {other:?}"),
    }
}

/// Extract an integer literal argument as `u64`.
fn as_u64(expr: &Expr) -> Result<u64> {
    match expr {
        Expr::Literal(ScalarValue::Int64(Some(n)), _) => Ok(*n as u64),
        Expr::Literal(ScalarValue::Int32(Some(n)), _) => Ok(*n as u64),
        Expr::Literal(ScalarValue::UInt64(Some(n)), _) => Ok(*n),
        Expr::Literal(ScalarValue::UInt32(Some(n)), _) => Ok(*n as u64),
        other => plan_err!("expected an integer literal, got {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schemas_are_stable() {
        let s = snapshots_schema();
        assert_eq!(s.fields().len(), 3);
        assert_eq!(s.field(0).name(), "snapshot_id");
        assert_eq!(s.field(1).name(), "parent_snapshot_id");
        assert_eq!(s.field(2).name(), "committed_at");

        let t = table_stats_schema();
        assert_eq!(t.fields().len(), 10);
        assert_eq!(t.field(0).name(), "row_count");
        assert_eq!(t.field(8).name(), "needs_compaction");
        assert_eq!(t.field(9).name(), "index_coverage");
    }

    #[test]
    fn names_are_registered() {
        assert_eq!(
            metadata_table_function_names(),
            vec!["benodb_snapshots", "benodb_table_stats"]
        );
    }
}
