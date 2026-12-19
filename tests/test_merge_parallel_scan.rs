// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Merge (upsert) scan path: candidate segments are scanned concurrently and
//! each streamed row is probed against the source key set (#164).
//!
//! Covers matches spread across several segments, new rows in the same merge,
//! and verifies the upsert does not duplicate existing keys.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::sql::session::BenoDbSession;
use benodb::core::table::{MergeMode, Table};
use tempfile::tempdir;

fn kv_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Utf8, false),
    ]))
}

fn kv_batch(rows: &[(i32, &str)]) -> Result<RecordBatch> {
    let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
    let vals: Vec<String> = rows.iter().map(|(_, v)| (*v).to_string()).collect();
    Ok(RecordBatch::try_new(
        kv_schema(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(vals)),
        ],
    )?)
}

async fn read_all(table: &Table) -> Result<HashMap<i32, String>> {
    let session = BenoDbSession::new(None);
    session.register_table("t", Arc::new(table.clone()))?;
    let (batches, _) = session.sql("SELECT id, val FROM t").await?;
    let mut out = HashMap::new();
    for b in &batches {
        let ids = b
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let vals = b
            .column_by_name("val")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..b.num_rows() {
            out.insert(ids.value(i), vals.value(i).to_string());
        }
    }
    Ok(out)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn merge_scans_multiple_segments_and_upserts() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri, kv_schema()).await?;
    table.set_primary_key(vec!["id".to_string()]).unwrap();

    // 4 segments × 2k rows → ids 0..8000
    for seg in 0..4i32 {
        let ids: Vec<i32> = (seg * 2000..(seg + 1) * 2000).collect();
        let vals: Vec<String> = ids.iter().map(|id| format!("orig-{id}")).collect();
        let batch = RecordBatch::try_new(
            kv_schema(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(vals)),
            ],
        )?;
        table.write_async(vec![batch]).await?;
        table.commit_async().await?;
        table.wait_for_background_tasks_async().await?;
    }

    // Upsert: one existing key from each segment + 3 new keys.
    let upsert = kv_batch(&[
        (5, "upd-5"),
        (2005, "upd-2005"),
        (4005, "upd-4005"),
        (6005, "upd-6005"),
        (8000, "new-8000"),
        (8001, "new-8001"),
        (8002, "new-8002"),
    ])?;
    let table_for_merge = table.clone();
    tokio::task::spawn_blocking(move || {
        table_for_merge.merge(vec![upsert], "id", MergeMode::MergeOnRead)
    })
    .await??;

    let got = read_all(&table).await?;
    assert_eq!(got.len(), 8003, "upsert must not duplicate existing keys");
    for (id, val) in [
        (5, "upd-5"),
        (2005, "upd-2005"),
        (4005, "upd-4005"),
        (6005, "upd-6005"),
    ] {
        assert_eq!(got.get(&id).map(String::as_str), Some(val), "id {id}");
    }
    assert_eq!(got.get(&8000).map(String::as_str), Some("new-8000"));
    assert_eq!(got.get(&8001).map(String::as_str), Some("new-8001"));
    assert_eq!(got.get(&8002).map(String::as_str), Some("new-8002"));
    assert_eq!(got.get(&0).map(String::as_str), Some("orig-0"));
    assert_eq!(got.get(&7999).map(String::as_str), Some("orig-7999"));
    Ok(())
}
