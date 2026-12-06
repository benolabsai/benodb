// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Covers `Table::vector_search_batch_async`, the entry point behind the
//! Python `Table.search_batch` bridge (issue #138).
//!
//! The batch path must return, for every row, the same top-k the ordinary
//! single-query scored search returns, in query order, in ascending score
//! order. Rows that qualify for the cluster-index fast path are searched
//! through a borrowed slice; rows that do not qualify fall back to the
//! single-query path. This table has no cluster index, so every row here
//! exercises the fallback; the fast path shares the same Stage 1/Stage 2
//! machinery the single-query fast path uses and is covered by the
//! cluster-index parity tests.

use anyhow::Result;
use arrow::array::{FixedSizeListArray, Float32Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::core::index::VectorValue;
use benodb::core::planner::VectorSearchParams;
use benodb::Table;
use std::sync::Arc;

const DIM: usize = 4;
const ROWS: usize = 8;

fn schema() -> Arc<Schema> {
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(item, DIM as i32),
            false,
        ),
    ]))
}

/// Row `i` is the unit vector along axis `i % DIM`, so every query that is
/// itself a unit vector has one exact nearest neighbor.
fn batch() -> RecordBatch {
    let mut values = Vec::with_capacity(ROWS * DIM);
    for i in 0..ROWS {
        for d in 0..DIM {
            values.push(if d == i % DIM { 1.0 } else { 0.0 });
        }
    }
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let list =
        FixedSizeListArray::new(item, DIM as i32, Arc::new(Float32Array::from(values)), None);
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from((0..ROWS as i32).collect::<Vec<_>>())),
            Arc::new(list),
        ],
    )
    .expect("batch matches schema")
}

/// The single-query reference: what `execute_vector_search_as_scored_filtered`
/// returns for one row of the matrix.
async fn single_query(table: &Table, query: &[f32], k: usize) -> Result<Vec<(String, u32)>> {
    let params = VectorSearchParams::new("embedding", VectorValue::Float32(query.to_vec()), k);
    let scored = table
        .execute_vector_search_as_scored_filtered(params, None)
        .await?;
    Ok(scored
        .into_iter()
        .map(|r| (r.segment_id, r.row_id))
        .collect())
}

#[tokio::test]
async fn batch_matches_single_query_per_row() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let table = Table::create_async(format!("file://{}", dir.path().display()), schema()).await?;
    table.write_async(vec![batch()]).await?;
    table.commit_async().await?;

    // Three queries: exact matches for rows 0, 5, and 7.
    let queries: Vec<f32> = [0usize, 5, 7]
        .into_iter()
        .flat_map(|i| (0..DIM).map(move |d| if d == i % DIM { 1.0 } else { 0.0 }))
        .collect();

    let batched = table
        .vector_search_batch_async("embedding", &queries, 3, 2, None, 2)
        .await?;
    assert_eq!(batched.len(), 3, "one result set per query row");

    for (b, i) in [0usize, 5, 7].iter().enumerate() {
        let query: Vec<f32> = (0..DIM)
            .map(|d| if d == i % DIM { 1.0 } else { 0.0 })
            .collect();
        let expected = single_query(&table, &query, 2).await?;

        let got: Vec<(String, u32)> = batched[b]
            .iter()
            .map(|r| (r.segment_id.clone(), r.row_id))
            .collect();
        assert_eq!(
            got, expected,
            "batch row {b} must match the single-query result for axis {i}"
        );

        // Ascending score order, the contract the Python bridge documents.
        let scores: Vec<f32> = batched[b].iter().map(|r| r.score).collect();
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        assert_eq!(
            scores, sorted,
            "batch row {b} must be in ascending score order"
        );
    }
    Ok(())
}

#[tokio::test]
async fn batch_rejects_uneven_tiling_and_zero_batch() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let table = Table::create_async(format!("file://{}", dir.path().display()), schema()).await?;
    table.write_async(vec![batch()]).await?;
    table.commit_async().await?;

    assert!(
        table
            .vector_search_batch_async("embedding", &[], 3, 2, None, 2)
            .await
            .is_err(),
        "an empty matrix cannot tile 3 rows"
    );
    assert!(
        table
            .vector_search_batch_async("embedding", &[0.0; 3 * DIM + 1], 3, 2, None, 2)
            .await
            .is_err(),
        "a matrix that does not tile evenly must be rejected"
    );
    assert!(
        table
            .vector_search_batch_async("embedding", &[0.0; DIM], 0, 2, None, 2)
            .await?
            .is_empty(),
        "a zero-row batch returns no results"
    );
    Ok(())
}
