// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `coalesce_record_batch_stream` (#170): small scanner batches are merged
//! into batches of at least `batch_size` rows; the tail is flushed at the end.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::Int32Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::core::table::read::coalesce_record_batch_stream;
use futures::StreamExt;

fn tiny_batch(start: i32, n: i32) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(
            (start..start + n).collect::<Vec<_>>(),
        ))],
    )
    .expect("tiny batch")
}

async fn run(n_batches: i32, rows: i32, batch_size: usize) -> Result<Vec<usize>> {
    let batches: Vec<Result<RecordBatch>> = (0..n_batches)
        .map(|i| Ok(tiny_batch(i * rows, rows)))
        .collect();
    let stream = futures::stream::iter(batches).boxed();
    let out: Vec<RecordBatch> = coalesce_record_batch_stream(stream, batch_size)
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    Ok(out.iter().map(|b| b.num_rows()).collect())
}

#[tokio::test]
async fn coalesces_small_batches_to_batch_size() -> Result<()> {
    // 10 x 10 rows, target 20 -> five 20-row batches.
    assert_eq!(run(10, 10, 20).await?, vec![20, 20, 20, 20, 20]);
    // 9 x 10 rows, target 20 -> four 20-row batches + 10-row tail.
    assert_eq!(run(9, 10, 20).await?, vec![20, 20, 20, 20, 10]);
    Ok(())
}

#[tokio::test]
async fn leaves_stream_untouched_for_small_batch_size() -> Result<()> {
    assert_eq!(run(4, 10, 0).await?, vec![10, 10, 10, 10]);
    assert_eq!(run(4, 10, 1).await?, vec![10, 10, 10, 10]);
    Ok(())
}

#[tokio::test]
async fn preserves_row_order_and_values() -> Result<()> {
    let batches: Vec<Result<RecordBatch>> = (0..5).map(|i| Ok(tiny_batch(i * 4, 4))).collect();
    let stream = futures::stream::iter(batches).boxed();
    let out: Vec<RecordBatch> = coalesce_record_batch_stream(stream, 6)
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let ids: Vec<i32> = out
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(ids, (0..20).collect::<Vec<_>>());
    Ok(())
}
