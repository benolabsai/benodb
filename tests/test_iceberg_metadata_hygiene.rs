// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Iceberg metadata hygiene (#157 follow-up):
//! * `vacuum` expires snapshots outside the retention window in the table
//!   metadata (`snapshots` + `snapshot-log`), trims `metadata-log`, and
//!   reclaims old `metadata/v{N}.metadata.json` files;
//! * `remove_orphan_files` never deletes the table metadata / version hint.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::table::Table;
use tempfile::tempdir;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
}

fn batch(id: i64) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new(
        schema(),
        vec![Arc::new(Int64Array::from(vec![id]))],
    )?)
}

fn metadata_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let meta_dir = dir.join("metadata");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&meta_dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .map(|n| {
                            let n = n.to_string_lossy();
                            n.starts_with('v') && n.ends_with(".metadata.json")
                        })
                        .unwrap_or(false)
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

fn latest_metadata(dir: &std::path::Path) -> serde_json::Value {
    let files = metadata_files(dir);
    let latest = files.last().expect("at least one metadata file");
    serde_json::from_slice(&std::fs::read(latest).unwrap()).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vacuum_expires_metadata_and_orphans_keep_metadata() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let table = Table::create_async(uri, schema()).await?;

    // Five commits → five snapshots in the table metadata.
    for i in 0..5i64 {
        table.write_async(vec![batch(i)?]).await?;
        table.commit_async().await?;
    }
    let before = latest_metadata(dir.path());
    let snaps_before = before["snapshots"].as_array().unwrap().len();
    let log_before = before["snapshot-log"].as_array().unwrap().len();
    assert_eq!(snaps_before, 5, "one snapshot per commit");
    assert_eq!(log_before, 5);
    let files_before = metadata_files(dir.path()).len();
    assert!(
        files_before >= 2,
        "metadata versions accumulate: {files_before}"
    );

    // Vacuum keeping 2 versions → snapshots/logs trimmed to the window and old
    // metadata files reclaimed.
    table.vacuum_async(2).await?;
    let after = latest_metadata(dir.path());
    let snaps_after: Vec<i64> = after["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["snapshot-id"].as_i64().unwrap())
        .collect();
    assert!(
        snaps_after.len() <= 2,
        "expired snapshots removed: {snaps_after:?}"
    );
    let log_snaps: Vec<i64> = after["snapshot-log"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["snapshot-id"].as_i64().unwrap())
        .collect();
    assert!(
        log_snaps.iter().all(|id| snaps_after.contains(id)),
        "snapshot-log must only reference retained snapshots: log={log_snaps:?} snaps={snaps_after:?}"
    );
    let files_after = metadata_files(dir.path()).len();
    assert!(
        files_after <= 2,
        "old metadata files reclaimed: before={files_before} after={files_after}"
    );

    // Orphan removal must never touch the Iceberg table metadata / version hint.
    table.remove_orphan_files_async(-1).await?;
    assert_eq!(
        metadata_files(dir.path()).len(),
        files_after,
        "remove_orphan_files must not delete metadata files"
    );
    assert!(
        dir.path()
            .join("metadata")
            .join("version-hint.text")
            .exists(),
        "remove_orphan_files must keep metadata/version-hint.text"
    );

    Ok(())
}
