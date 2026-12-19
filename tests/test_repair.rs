// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `repair()` (#161): a manifest entry whose data file is missing (writer killed
//! mid-batch) is dropped, the table is readable and writable again, and the
//! error names the broken segment.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::manifest::ManifestManager;
use benodb::core::sql::session::BenoDbSession;
use benodb::core::table::Table;
use tempfile::tempdir;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
}

fn batch(ids: &[i64]) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new(
        schema(),
        vec![Arc::new(Int64Array::from(ids.to_vec()))],
    )?)
}

async fn count(table: &Table) -> Result<usize> {
    let session = BenoDbSession::new(None);
    session.register_table("t", Arc::new(table.clone()))?;
    let (batches, _) = session.sql("SELECT id FROM t").await?;
    Ok(batches.iter().map(|b| b.num_rows()).sum())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn repair_drops_entries_with_missing_data_files() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri.clone(), schema()).await?;

    // Two segments: 0..1000 and 1000..2000.
    table
        .write_async(vec![batch(&(0..1000).collect::<Vec<_>>())?])
        .await?;
    table.commit_async().await?;
    table
        .write_async(vec![batch(&(1000..2000).collect::<Vec<_>>())?])
        .await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;
    assert_eq!(count(&table).await?, 2000);

    // Simulate an unclean crash: one segment's parquet file never landed.
    let manager = ManifestManager::new(table.store.clone(), "", &uri);
    let (_, entries, _) = manager.load_latest_full().await?;
    assert_eq!(entries.len(), 2);
    let victim = entries[0].file_path.clone();
    let victim_path = if victim.starts_with('/') {
        std::path::PathBuf::from(&victim)
    } else {
        dir.path().join(&victim)
    };
    std::fs::remove_file(&victim_path)?;
    // Drop the in-process caches so the read really goes to storage (the
    // earlier count() populated them for this segment).
    benodb::core::cache::invalidate_all_caches();

    // The metadata path reports the broken segment, names it, and hints at
    // repair() (the scan path treats a missing file as an empty stream).
    let cfg =
        benodb::SegmentConfig::new(&table.uri, "missing-segment").with_parquet_path(victim.clone());
    let reader = benodb::core::reader::HybridReader::new(cfg, table.store.clone(), &table.uri);
    let err = reader
        .get_parquet_metadata()
        .await
        .expect_err("missing parquet must fail the metadata load");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("Failed to get segment metadata"),
        "unexpected error: {msg}"
    );
    assert!(msg.contains(&victim), "error must name the segment: {msg}");
    assert!(msg.contains("repair()"), "error must hint at repair: {msg}");

    // Repair drops the dangling entry.
    let report = table.repair_async().await?;
    assert_eq!(report.entries_checked, 2);
    assert_eq!(report.entries_removed, 1);
    assert_eq!(report.missing_files, vec![victim]);
    let (_, entries, _) = manager.load_latest_full().await?;
    assert_eq!(entries.len(), 1, "the dangling manifest entry must be gone");

    // The surviving segment is readable, and the table is writable again.
    assert_eq!(count(&table).await?, 1000);
    let again = table.repair_async().await?; // idempotent: nothing left to drop
    assert_eq!(again.entries_removed, 0);
    table
        .write_async(vec![batch(&(2000..2100).collect::<Vec<_>>())?])
        .await?;
    table.commit_async().await?;
    assert_eq!(count(&table).await?, 1100);

    Ok(())
}
