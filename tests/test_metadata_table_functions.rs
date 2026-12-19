// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Read-only metadata table functions — `benodb_snapshots('t')` and
//! `benodb_table_stats('t')`: observability from every SQL surface, and the
//! snapshot ids that `FROM t AS OF <id>` time travel needs.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{BooleanArray, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::sql::session::BenoDbSession;
use benodb::core::table::Table;
use tempfile::tempdir;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
}

fn batch(ids: &[i64]) -> RecordBatch {
    RecordBatch::try_new(schema(), vec![Arc::new(Int64Array::from(ids.to_vec()))]).expect("batch")
}

fn col_i64(batches: &[RecordBatch], name: &str) -> Vec<Option<i64>> {
    let mut out = Vec::new();
    for b in batches {
        let arr = b
            .column_by_name(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64 column");
        out.extend(arr.iter());
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshots_and_table_stats_are_queryable_from_sql() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri, schema()).await?;

    table.write_async(vec![batch(&[1, 2])]).await?;
    table.commit_async().await?;
    let v1 = table.snapshot_version().await?;

    table.write_async(vec![batch(&[3])]).await?;
    table.commit_async().await?;

    let session = BenoDbSession::new(None);
    session.register_table("t", Arc::new(table.clone()))?;

    // ── benodb_snapshots('t') ────────────────────────────────────────────
    let (durable, _) = session
        .sql("SELECT snapshot_id, parent_snapshot_id, committed_at FROM benodb_snapshots('t') ORDER BY snapshot_id")
        .await?;
    let snap_ids = col_i64(&durable, "snapshot_id");
    assert!(
        snap_ids.len() >= 2,
        "expected at least the two committed snapshots, got {snap_ids:?}"
    );
    assert!(
        snap_ids.iter().flatten().any(|id| *id == v1 as i64),
        "current history must include v1 ({v1}): {snap_ids:?}"
    );
    let parents = col_i64(&durable, "parent_snapshot_id");
    assert!(
        parents.iter().any(|p| p.is_some()),
        "a later snapshot must link to its parent: {parents:?}"
    );
    assert!(
        durable
            .iter()
            .any(|b| b.column_by_name("committed_at").is_some()),
        "committed_at column must be present"
    );

    // `limit` argument caps the history.
    let (one, _) = session
        .sql("SELECT snapshot_id FROM benodb_snapshots('t', 1)")
        .await?;
    assert_eq!(col_i64(&one, "snapshot_id").len(), 1);

    // The snapshot id from the function feeds SQL time travel.
    let (asof, _) = session
        .sql(&format!("SELECT id FROM t AS OF {v1} ORDER BY id"))
        .await?;
    let ids = col_i64(&asof, "id");
    assert_eq!(
        ids,
        vec![Some(1), Some(2)],
        "AS OF v1 sees the first commit"
    );

    // ── benodb_table_stats('t') ──────────────────────────────────────────
    let (stats, _) = session
        .sql("SELECT row_count, physical_row_count, data_file_count, needs_compaction, index_coverage FROM benodb_table_stats('t')")
        .await?;
    let rows = col_i64(&stats, "row_count");
    assert_eq!(rows, vec![Some(3)], "logical row count after 3 inserts");
    let physical = col_i64(&stats, "physical_row_count");
    assert_eq!(physical, vec![Some(3)]);
    let needs_compaction = stats[0]
        .column_by_name("needs_compaction")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap()
        .value(0);
    assert!(
        needs_compaction,
        "two tiny committed files trigger the needs_compaction hint"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metadata_functions_resolve_a_catalog_table_name() -> Result<()> {
    let dir = tempdir()?;
    let session = {
        let mut s = BenoDbSession::new(None);
        s.set_warehouse(Some(dir.path().to_str().unwrap().to_string()));
        s
    };
    session.sql("CREATE DATABASE mydb;").await?;
    session.sql("CREATE SCHEMA mydb.myschema;").await?;
    session
        .sql("CREATE TABLE mydb.myschema.t (id INT, name VARCHAR);")
        .await?;
    session
        .sql("INSERT INTO mydb.myschema.t VALUES (1, 'a'), (2, 'b');")
        .await?;

    let (stats, _) = session
        .sql("SELECT row_count FROM benodb_table_stats('mydb.myschema.t')")
        .await?;
    assert_eq!(col_i64(&stats, "row_count"), vec![Some(2)]);

    let (snaps, _) = session
        .sql("SELECT snapshot_id FROM benodb_snapshots('mydb.myschema.t')")
        .await?;
    assert!(!col_i64(&snaps, "snapshot_id").is_empty());

    // A missing table is a table error, not an unknown-function error.
    let err = session
        .sql("SELECT * FROM benodb_table_stats('__no_such_table__')")
        .await
        .expect_err("missing table must error");
    let message = err.to_string();
    assert!(message.contains("not found"), "unexpected error: {message}");

    Ok(())
}
