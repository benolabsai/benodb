// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `delete_by_keys` (#165): keyset delete via a hash set of key strings, with
//! coarse range pruning — no SQL `IN (...)` literal.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::sql::session::BenoDbSession;
use benodb::core::table::Table;
use tempfile::tempdir;

fn kv_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("grp", DataType::Utf8, false),
    ]))
}

fn kv_batch(ids: &[i64]) -> Result<RecordBatch> {
    let grps: Vec<String> = ids.iter().map(|id| format!("g{}", id % 3)).collect();
    Ok(RecordBatch::try_new(
        kv_schema(),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(StringArray::from(grps)),
        ],
    )?)
}

async fn read_ids(table: &Table) -> Result<Vec<i64>> {
    let session = BenoDbSession::new(None);
    session.register_table("t", Arc::new(table.clone()))?;
    let (batches, _) = session.sql("SELECT id FROM t ORDER BY id").await?;
    let mut out = Vec::new();
    for b in &batches {
        let ids = b
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        out.extend(ids.values().iter().copied());
    }
    Ok(out)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delete_by_keys_removes_exact_keys_across_segments() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri, kv_schema()).await?;

    // Three segments, ids 0..3000.
    for seg in 0..3i64 {
        let ids: Vec<i64> = (seg * 1000..(seg + 1) * 1000).collect();
        table.write_async(vec![kv_batch(&ids)?]).await?;
        table.commit_async().await?;
    }
    table.wait_for_background_tasks_async().await?;
    assert_eq!(read_ids(&table).await?.len(), 3000);

    // Delete one key from each segment (numeric column, string keys).
    let keys = vec!["5".to_string(), "1500".to_string(), "2999".to_string()];
    let deleted = table.delete_by_keys_async("id", &keys).await?;
    assert_eq!(deleted, 3, "one row per requested key");

    let ids = read_ids(&table).await?;
    assert_eq!(ids.len(), 2997);
    for k in [5i64, 1500, 2999] {
        assert!(!ids.contains(&k), "id {k} must be deleted");
    }
    assert!(ids.contains(&4) && ids.contains(&1501)); // neighbours survive

    // Repeating the delete is a no-op.
    assert_eq!(table.delete_by_keys_async("id", &keys).await?, 0);
    // Unknown key / empty key list: no-op.
    assert_eq!(
        table
            .delete_by_keys_async("id", &["999999".to_string()])
            .await?,
        0
    );
    assert_eq!(table.delete_by_keys_async("id", &[]).await?, 0);

    // String column delete: every `g1` row goes (1500 is g0, not affected).
    let expected_g1 = (0..3000i64).filter(|id| id % 3 == 1).count();
    let deleted_g1 = table
        .delete_by_keys_async("grp", &["g1".to_string()])
        .await?;
    assert_eq!(deleted_g1, expected_g1);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delete_by_keys_rejects_unknown_column() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri, kv_schema()).await?;
    table.write_async(vec![kv_batch(&[1, 2, 3])?]).await?;
    table.commit_async().await?;
    assert!(
        table
            .delete_by_keys_async("nope", &["1".to_string()])
            .await
            .is_err()
    );
    Ok(())
}
