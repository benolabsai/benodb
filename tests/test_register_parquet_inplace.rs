// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Zero-copy, in-place registration of externally-written Parquet (#155):
//! the file stays where it is (never copied/rewritten); footer stats + schema
//! (with Iceberg field ids) are validated and one manifest commit publishes it.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::manifest::ManifestManager;
use benodb::core::sql::session::BenoDbSession;
use benodb::core::table::Table;
use tempfile::tempdir;

fn kv_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
    ]))
}

fn kv_batch(ids: &[i64]) -> Result<RecordBatch> {
    let names: Vec<String> = ids.iter().map(|i| format!("name-{i}")).collect();
    Ok(RecordBatch::try_new(
        kv_schema(),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(StringArray::from(names)),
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
async fn register_parquet_files_in_place_without_rewriting() -> Result<()> {
    let dir = tempdir()?;
    let src_uri = format!("file://{}/src", dir.path().display());
    let dst_uri = format!("file://{}/dst", dir.path().display());

    // Source table produces a real data file (Iceberg field ids included).
    let src = Table::create_async(src_uri.clone(), kv_schema()).await?;
    src.write_async(vec![kv_batch(&(0..100).collect::<Vec<_>>())?])
        .await?;
    src.commit_async().await?;
    src.wait_for_background_tasks_async().await?;
    let src_manager = ManifestManager::new(src.store.clone(), "", &src_uri);
    let (_, src_entries, _) = src_manager.load_latest_full().await?;
    assert_eq!(src_entries.len(), 1);
    let src_file = src_entries[0].file_path.clone();

    // Copy the parquet file into the destination table's root as an
    // "externally written" file; record its checksum to prove no rewrite.
    let dst = Table::create_async(dst_uri.clone(), kv_schema()).await?;
    let src_path = std::path::Path::new(dir.path()).join("src").join(&src_file);
    let dst_rel = "ext_01.parquet".to_string();
    let dst_path = std::path::Path::new(dir.path()).join("dst").join(&dst_rel);
    std::fs::copy(&src_path, &dst_path)?;
    let before = std::fs::read(&dst_path)?;

    let registered = dst
        .register_parquet_files_async(std::slice::from_ref(&dst_rel))
        .await?;
    assert_eq!(registered.len(), 1);
    let e = &registered[0];
    assert_eq!(e.file_path, dst_rel);
    assert_eq!(e.record_count, 100);
    assert!(e.file_size_bytes > 0);
    assert!(e.column_stats.contains_key("id"));
    assert_eq!(
        e.column_stats["id"].min,
        Some(benodb::core::manifest::ManifestValue::Int64(0))
    );
    assert_eq!(
        e.column_stats["id"].max,
        Some(benodb::core::manifest::ManifestValue::Int64(99))
    );
    assert!(e.partition_values.is_empty());
    assert!(e.index_files.is_empty());

    // Zero-copy: the file is byte-identical and no other data file appeared.
    let after = std::fs::read(&dst_path)?;
    assert_eq!(before, after, "registration must not rewrite the file");
    let parquet_files: Vec<_> = std::fs::read_dir(std::path::Path::new(dir.path()).join("dst"))?
        .filter_map(|d| d.ok())
        .map(|d| d.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".parquet"))
        .collect();
    assert_eq!(parquet_files, vec![dst_rel.clone()]);

    // The registered rows are readable through SQL.
    let session = BenoDbSession::new(None);
    session.register_table("t", Arc::new(dst.clone()))?;
    let (rows, _) = session.sql("SELECT id FROM t ORDER BY id").await?;
    assert_eq!(ids(&rows), (0..100).collect::<Vec<_>>());
    assert_eq!(dst.stats_async().await?.row_count, 100);

    // Idempotent: re-registering the same path is a no-op.
    assert!(
        dst.register_parquet_files_async(std::slice::from_ref(&dst_rel))
            .await?
            .is_empty()
    );

    // A file without Iceberg field ids is rejected with a clear error.
    let bad_rel = "bad.parquet".to_string();
    let bad_path = std::path::Path::new(dir.path()).join("dst").join(&bad_rel);
    let f = std::fs::File::create(&bad_path)?;
    let mut writer = parquet::arrow::ArrowWriter::try_new(f, kv_schema(), None)?;
    writer.write(&kv_batch(&[1])?)?;
    writer.close()?;
    let err = dst
        .register_parquet_files_async(&[bad_rel])
        .await
        .expect_err("a file without field ids must be rejected");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("PARQUET:field_id"),
        "error should mention the missing field ids: {msg}"
    );

    // Missing file → clear error.
    let err = dst
        .register_parquet_files_async(&["nope.parquet".to_string()])
        .await
        .expect_err("missing file must be rejected");
    assert!(format!("{err:#}").contains("not found"));

    Ok(())
}
