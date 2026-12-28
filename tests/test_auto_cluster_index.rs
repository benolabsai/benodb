// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! The automatic table-level cluster index: a vector-indexed table above the
//! row threshold builds the cluster artifact on commit
//! (docs/ARCHITECTURE.md "Table-Level Cluster Indexing").

use std::sync::Arc;

use arrow::array::{FixedSizeListArray, Int32Array};
use arrow::datatypes::{DataType, Field, Float32Type, Schema};
use arrow::record_batch::RecordBatch;

use benodb::core::manifest::IndexAlgorithm;
use benodb::core::table::Table;

fn vector_schema(dim: usize) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        ),
    ]))
}

fn vector_batch(n: i32, dim: usize) -> anyhow::Result<RecordBatch> {
    let ids: Vec<i32> = (0..n).collect();
    let vectors: Vec<Option<Vec<Option<f32>>>> = (0..n)
        .map(|i| Some(vec![Some((i as f32) / n as f32); dim]))
        .collect();
    Ok(RecordBatch::try_new(
        vector_schema(dim),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vectors, dim as i32),
            ),
        ],
    )?)
}

#[tokio::test]
async fn commit_builds_cluster_artifact_above_row_threshold() -> anyhow::Result<()> {
    // This test binary is its own process, so the override lands before the
    // first read of the OnceLock-cached threshold.
    // FIXME: Audit that the environment access only happens in single-threaded code.
    unsafe { std::env::set_var("BDB_AUTO_CLUSTER_MIN_ROWS", "100") };

    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let table = Table::new_async(uri).await?;
    table.set_autocommit(false);
    table.set_auto_cluster_index(true);
    table
        .add_index(
            "embedding".to_string(),
            IndexAlgorithm::HnswTq8 {
                metric: "l2".to_string(),
                complexity: 16,
                quality: 200,
            },
        )
        .await?;
    table.write_async(vec![vector_batch(200, 16)?]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    let manifest = table.manifest().await?;
    assert!(
        manifest
            .table_indexes
            .iter()
            .any(|idx| idx.column_name == "embedding" && idx.index_category == "vector"),
        "expected a table-level cluster artifact after commit"
    );
    Ok(())
}
