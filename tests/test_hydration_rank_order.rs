// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Covers the hydration order contract behind every scored search surface.
//!
//! `fetch_results_by_id` reads rows from Parquet by row group and bitmap, so it
//! returns them in physical row-id order, and it groups work by a hash map of
//! segment ids. Neither step knows anything about relevance. Callers hydrate
//! ranked results and hand the frame to a user who reads the first row as the
//! best match, so the hydrated output has to follow the order of the scored
//! input instead.
//!
//! The rows here are laid out so rank order is the reverse of physical order:
//! row `i` embeds `[i, 0, 0, 0]` and the query embeds `[10, 0, 0, 0]`, so L2
//! distance grows as the id shrinks.

use anyhow::Result;
use arrow::array::{Array, FixedSizeListArray, Float32Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::core::index::VectorValue;
use benodb::core::planner::VectorSearchParams;
use benodb::Table;
use std::sync::Arc;

const DIM: usize = 4;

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

fn batch_for(ids: &[i32]) -> RecordBatch {
    let mut values = Vec::with_capacity(ids.len() * DIM);
    for id in ids {
        values.extend([*id as f32, 0.0, 0.0, 0.0]);
    }
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let list =
        FixedSizeListArray::new(item, DIM as i32, Arc::new(Float32Array::from(values)), None);
    RecordBatch::try_new(
        schema(),
        vec![Arc::new(Int32Array::from(ids.to_vec())), Arc::new(list)],
    )
    .expect("batch matches schema")
}

fn query() -> Vec<f32> {
    vec![10.0, 0.0, 0.0, 0.0]
}

/// Hydrate `scored` and read back the `id` column in frame order.
async fn hydrated_ids(
    table: &Table,
    scored: &[benodb::core::search::ScoredResult],
) -> Result<Vec<i32>> {
    let batches = table.fetch_results_by_id(scored.to_vec(), None).await?;
    assert!(!batches.is_empty(), "hydration returned no batches");
    let merged = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    let ids = merged
        .column_by_name("id")
        .expect("id column present")
        .as_any()
        .downcast_ref::<Int32Array>()
        .expect("id is Int32")
        .values()
        .to_vec();
    Ok(ids)
}

/// Read back the appended score column in frame order.
async fn hydrated_scores(
    table: &Table,
    scored: &[benodb::core::search::ScoredResult],
) -> Result<Vec<f32>> {
    let batches = table.fetch_results_by_id(scored.to_vec(), None).await?;
    assert!(!batches.is_empty(), "hydration returned no batches");
    let merged = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    let scores = merged
        .column_by_name("distance")
        .expect("distance column present")
        .as_any()
        .downcast_ref::<Float32Array>()
        .expect("distance is Float32")
        .values()
        .to_vec();
    Ok(scores)
}

/// One segment, ranked order reversed against physical order. Before the rank
/// pass this came back as ids `0,1,2,3,4,5` no matter what the search asked for.
#[tokio::test]
async fn hydration_follows_rank_order_within_a_segment() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let table = Table::create_async(format!("file://{}", dir.path().display()), schema()).await?;
    table
        .write_async(vec![batch_for(&[0, 1, 2, 3, 4, 5])])
        .await?;
    table.commit_async().await?;

    let params = VectorSearchParams::new("embedding", VectorValue::Float32(query()), 6);
    let scored = table
        .execute_vector_search_as_scored_filtered(params, None)
        .await?;
    let ranked_ids: Vec<u32> = scored.iter().map(|r| r.row_id).collect();
    assert_eq!(
        ranked_ids,
        vec![5, 4, 3, 2, 1, 0],
        "the search must rank rows by descending id for this layout"
    );

    assert_eq!(hydrated_ids(&table, &scored).await?, vec![5, 4, 3, 2, 1, 0]);

    // Scores follow the same order; both columns ship in the frame.
    let scores = hydrated_scores(&table, &scored).await?;
    let expected: Vec<f32> = scored.iter().map(|r| r.score).collect();
    assert_eq!(scores, expected, "score column must follow rank order");
    Ok(())
}

/// Two segments, so the per-segment grouping is what decides frame order.
/// Physical order would give `0,1,2,3,4,5` or `3,4,5,0,1,2` depending on hash
/// iteration; ranked order interleaves the two segments.
#[tokio::test]
async fn hydration_interleaves_segments_in_rank_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let table = Table::create_async(format!("file://{}", dir.path().display()), schema()).await?;
    table.write_async(vec![batch_for(&[0, 1, 2])]).await?;
    table.commit_async().await?;
    table.write_async(vec![batch_for(&[3, 4, 5])]).await?;
    table.commit_async().await?;

    let params = VectorSearchParams::new("embedding", VectorValue::Float32(query()), 6);
    let scored = table
        .execute_vector_search_as_scored_filtered(params, None)
        .await?;
    // Row ids restart inside every segment, so the ranked list is `2,1,0` per
    // segment with the higher ids first because they sit closer to the query.
    let ranked_ids: Vec<u32> = scored.iter().map(|r| r.row_id).collect();
    assert_eq!(
        ranked_ids,
        vec![2, 1, 0, 2, 1, 0],
        "rows closer to the query must come first across segments"
    );

    assert_eq!(hydrated_ids(&table, &scored).await?, vec![5, 4, 3, 2, 1, 0]);

    let scores = hydrated_scores(&table, &scored).await?;
    let expected: Vec<f32> = scored.iter().map(|r| r.score).collect();
    assert_eq!(scores, expected, "score column must follow rank order");
    Ok(())
}

/// A caller that hands over a deliberately reordered rank list must get that
/// order back. This is the RRF case: the fused list arrives sorted by fused
/// score, and the frame has to keep it.
#[tokio::test]
async fn hydration_preserves_a_supplied_rank_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let table = Table::create_async(format!("file://{}", dir.path().display()), schema()).await?;
    table
        .write_async(vec![batch_for(&[0, 1, 2, 3, 4, 5])])
        .await?;
    table.commit_async().await?;

    let params = VectorSearchParams::new("embedding", VectorValue::Float32(query()), 6);
    let mut scored = table
        .execute_vector_search_as_scored_filtered(params, None)
        .await?;
    // An arbitrary but fixed permutation of the ascending-distance list. Slot
    // `i` of `scored` holds the row at distance rank `i`, so this yields the
    // rank list 3, 5, 0, 4, 1, 2.
    let order = [2usize, 0, 5, 1, 4, 3];
    scored = order.iter().map(|&i| scored[i].clone()).collect();

    assert_eq!(hydrated_ids(&table, &scored).await?, vec![3, 5, 0, 4, 1, 2]);
    Ok(())
}
