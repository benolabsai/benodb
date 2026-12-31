// Copyright (c) 2026 Richard Albright and BenoDB Contributors.
//
// Fixture generator for the independent `iceberg-rust` oracle
// (`tests/iceberg_rust_oracle`). This is the only bridge between the two: the
// oracle itself never links BenoDB, because a reader built from the
// writer's own assumptions proves nothing.
//
// Ignored by default. Run it, then point the oracle at the printed path:
//
//   BDB_FIXTURE_DIR=/tmp/bdb_oracle_fixture \
//     cargo test --test oracle_fixture -- --ignored --nocapture
//
//   BDB_ORACLE_URI=file:///tmp/bdb_oracle_fixture/v3 \
//   BDB_ORACLE_SUITE=v3 BDB_ORACLE_EXPECT_IDS=1,2 \
//     cargo test --manifest-path tests/iceberg_rust_oracle/Cargo.toml -- --nocapture

use anyhow::{Context, Result};
use arrow::array::{FixedSizeListArray, Float32Array, Int32Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use std::sync::Arc;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("title", DataType::Utf8, false),
        Field::new("embedding", DataType::Float32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            true,
        ),
    ]))
}

fn batch(ids: &[i32]) -> Result<RecordBatch> {
    let titles: Vec<String> = ids.iter().map(|i| format!("doc-{i}")).collect();
    let embeddings: Vec<f32> = ids.iter().map(|i| *i as f32 / 10.0).collect();
    let vector_values: Vec<f32> = ids
        .iter()
        .flat_map(|i| {
            let base = *i as f32;
            [base, base + 0.5, base + 1.0, base + 1.5]
        })
        .collect();
    let vectors = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        4,
        Arc::new(Float32Array::from(vector_values)),
        None,
    )?;
    Ok(RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(StringArray::from(titles)),
            Arc::new(Float32Array::from(embeddings)),
            Arc::new(vectors),
        ],
    )?)
}

async fn build(dir: &std::path::Path, version: i32) -> Result<()> {
    let uri = format!("file://{}", dir.display());
    let table = if version == 2 {
        // Explicit V2 genesis manifest + metadata (new tables default to V3).
        let store = benodb::core::storage::create_object_store(&uri)?;
        let mm = benodb::core::manifest::ManifestManager::new(store.clone(), "", &uri);
        let manifest_schema = benodb::core::manifest::Schema::from_arrow(&schema(), 1);
        let mut genesis = benodb::core::manifest::Manifest::new_with_schema(
            1,
            vec![],
            None,
            vec![manifest_schema.clone()],
            1,
        );
        genesis.format_version = 2;
        mm.commit_manifest(genesis).await?;
        let mut meta = benodb::core::metadata::TableMetadata::new(
            2,
            uuid::Uuid::new_v4().to_string(),
            uri.clone(),
            manifest_schema,
            benodb::core::manifest::PartitionSpec::default(),
            benodb::core::manifest::SortOrder::default(),
        );
        meta.save_to_store(store.as_ref(), 1).await?;
        benodb::core::table::TableBuilder::new(uri)
            .with_index_all(false)
            .build_async()
            .await
            .with_context(|| format!("open v2 table at {}", dir.display()))?
    } else {
        benodb::core::table::Table::create_async(uri, schema())
            .await
            .with_context(|| format!("create table at {}", dir.display()))?
    };
    assert_eq!(table.get_format_version(), version);
    table.write_async(vec![batch(&[1, 2, 3, 4, 5])?]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;
    // Delete ids 3,4,5 so the oracle also proves deletes are applied.
    table.delete_async("id >= 3").await?;
    table.wait_for_background_tasks_async().await?;
    Ok(())
}

#[tokio::test]
#[ignore = "fixture generator; run explicitly to feed tests/iceberg_rust_oracle"]
async fn write_oracle_fixtures() -> Result<()> {
    let root =
        std::env::var("BDB_FIXTURE_DIR").unwrap_or_else(|_| "/tmp/bdb_oracle_fixture".to_string());
    let root = std::path::PathBuf::from(root);
    std::fs::create_dir_all(&root)?;

    let v2 = root.join("v2");
    let v3 = root.join("v3");
    for dir in [&v2, &v3] {
        if dir.exists() {
            std::fs::remove_dir_all(dir)?;
        }
        std::fs::create_dir_all(dir)?;
    }

    build(&v2, 2).await?;
    build(&v3, 3).await?;

    println!("V2 table: file://{}", v2.display());
    println!("V3 table: file://{}", v3.display());
    Ok(())
}
