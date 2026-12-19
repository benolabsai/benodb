// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Secondary equality index for high-cardinality keys (#154): an indexed
//! distinct string column answers point lookups and `IN` lists via the sorted
//! identity posting map's binary-search path.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::manifest::IndexAlgorithm;
use benodb::core::sql::session::BenoDbSession;
use benodb::core::table::Table;
use tempfile::tempdir;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("code", DataType::Utf8, false),
    ]))
}

fn batch(start: i64, n: i64) -> Result<RecordBatch> {
    let ids: Vec<i64> = (start..start + n).collect();
    let codes: Vec<String> = ids.iter().map(|i| format!("key-{i:06}")).collect();
    Ok(RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(codes)),
        ],
    )?)
}

fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    let mut out = Vec::new();
    for b in batches {
        let col = b
            .column_by_name("id")
            .expect("id column")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64 id");
        out.extend(col.values().iter().copied());
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn secondary_equality_index_answers_point_lookups() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri.clone(), schema()).await?;
    table
        .add_index("code".to_string(), IndexAlgorithm::Bitmap)
        .await?;

    // 3 segments × 1000 distinct string keys.
    for seg in 0..3i64 {
        table.write_async(vec![batch(seg * 1000, 1000)?]).await?;
        table.commit_async().await?;
        table.wait_for_background_tasks_async().await?;
    }

    // Every segment carries the scalar/lexical posting index for `code`.
    let manager = benodb::core::manifest::ManifestManager::new(table.store.clone(), "", &uri);
    let (_, entries, _) = manager.load_latest_full().await?;
    assert_eq!(entries.len(), 3);
    assert!(
        entries
            .iter()
            .all(|e| e.index_files.iter().any(|f| f.column_name == "code")),
        "each segment must have a `code` index: {:?}",
        entries
            .iter()
            .map(|e| e
                .index_files
                .iter()
                .map(|f| f.column_name.clone())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );

    let session = BenoDbSession::new(None);
    session.register_table("t", Arc::new(table.clone()))?;

    let (rows, _) = session
        .sql("SELECT id FROM t WHERE code = 'key-001500' ORDER BY id")
        .await?;
    assert_eq!(ids(&rows), vec![1500], "point lookup on the secondary key");

    let (rows, _) = session
        .sql("SELECT id FROM t WHERE code IN ('key-000001', 'key-002999') ORDER BY id")
        .await?;
    assert_eq!(ids(&rows), vec![1, 2999], "IN over the secondary key");

    let (rows, _) = session
        .sql("SELECT id FROM t WHERE code = 'key-999999'")
        .await?;
    assert!(ids(&rows).is_empty(), "unknown key matches nothing");

    Ok(())
}
