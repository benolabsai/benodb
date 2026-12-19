// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Batched primary-key validation on write (#164).
//!
//! The write path used to call `_check_composite_pk_in_storage_async` once per
//! row, reloading the manifest and re-reading the key column of every segment
//! for each row. These tests cover the batched `check_pk_keys_in_storage_async`
//! path: correctness (duplicates across segments and within a batch, composite
//! keys) and the throughput floor (a big PK-validated write must not fall back
//! to per-row segment scans).

use arrow::array::{Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::table::Table;
use std::sync::Arc;
use std::time::Instant;
use tempfile::tempdir;

fn int_batch(schema: &Arc<Schema>, ids: Vec<i32>) -> anyhow::Result<RecordBatch> {
    let vals: Vec<String> = ids.iter().map(|id| format!("value-{id}")).collect();
    Ok(RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(vals)),
        ],
    )?)
}

#[tokio::test]
async fn pk_batch_write_rejects_duplicates_across_segments_and_in_batch() -> anyhow::Result<()> {
    let tmp = tempdir()?;
    let uri = format!("file://{}", tmp.path().to_str().unwrap());

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Utf8, false),
    ]));

    let table = Table::create_async(uri, schema.clone()).await?;
    table.set_primary_key(vec!["id".to_string()]).unwrap();

    // Two commits → two segments, 5k rows each.
    for seg in 0..2i32 {
        let ids: Vec<i32> = (seg * 5_000..(seg + 1) * 5_000).collect();
        table.write_async(vec![int_batch(&schema, ids)?]).await?;
    }

    // 1) A key from an older segment inside a larger new batch → rejected.
    let mut ids: Vec<i32> = (10_000..12_000).collect();
    ids.push(4_999); // lives in segment 0
    let res = table.write_async(vec![int_batch(&schema, ids)?]).await;
    let err = res.expect_err("duplicate key from committed storage must be rejected");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("Duplicate primary key error") && msg.contains("4999"),
        "unexpected error: {msg}"
    );

    // 2) Duplicate inside the same batch → rejected.
    let res = table
        .write_async(vec![int_batch(&schema, vec![20_000, 20_001, 20_000])?])
        .await;
    assert!(
        res.is_err(),
        "duplicate key within one batch must be rejected"
    );

    // 3) All-new batch → accepted, and fast (batched storage check, not per row).
    let ids: Vec<i32> = (30_000..40_000).collect();
    let start = Instant::now();
    table.write_async(vec![int_batch(&schema, ids)?]).await?;
    let elapsed = start.elapsed();
    println!("10k-row PK write: {elapsed:?}");
    assert!(
        elapsed.as_secs() < 60,
        "PK-validated write too slow ({elapsed:?}) — likely still scanning per row"
    );

    Ok(())
}

#[tokio::test]
async fn pk_batch_write_composite_key() -> anyhow::Result<()> {
    let tmp = tempdir()?;
    let uri = format!("file://{}", tmp.path().to_str().unwrap());

    let schema = Arc::new(Schema::new(vec![
        Field::new("user_id", DataType::Int32, false),
        Field::new("ts", DataType::Int32, false),
        Field::new("val", DataType::Utf8, false),
    ]));

    let table = Table::create_async(uri, schema.clone()).await?;
    table
        .set_primary_key(vec!["user_id".to_string(), "ts".to_string()])
        .unwrap();

    let mk = |rows: Vec<(i32, i32)>| -> anyhow::Result<RecordBatch> {
        let users: Vec<i32> = rows.iter().map(|(u, _)| *u).collect();
        let ts: Vec<i32> = rows.iter().map(|(_, t)| *t).collect();
        let vals: Vec<String> = rows.iter().map(|(u, t)| format!("v-{u}-{t}")).collect();
        Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(users)),
                Arc::new(Int32Array::from(ts)),
                Arc::new(StringArray::from(vals)),
            ],
        )?)
    };

    table
        .write_async(vec![mk(vec![(1, 100), (1, 200), (2, 100)])?])
        .await?;

    // Existing composite tuple (1, 200) in a batch with new tuples → rejected.
    let res = table.write_async(vec![mk(vec![(1, 300), (1, 200)])?]).await;
    assert!(res.is_err(), "duplicate composite key must be rejected");

    // All-new composite tuples → accepted.
    table
        .write_async(vec![mk(vec![(1, 300), (2, 200), (3, 100)])?])
        .await?;

    Ok(())
}
