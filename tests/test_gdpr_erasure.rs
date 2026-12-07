// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! GDPR physical erasure end to end (compliance plan gap 6, issue #133).
//!
//! The controller's requirement is not "the rows are invisible"; it is "the
//! bytes are gone". This test deletes rows carrying a unique payload marker
//! through `erase_and_purge_async` and then scans every file under the table
//! directory, plus the engine's disk cache, for the marker bytes. A logical
//! delete alone would fail this test: the marker would survive in the
//! pre-delete Parquet files, the index sidecars, and the expired manifests.

use anyhow::Result;
use arrow::array::{Int32Array, StringArray};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use std::sync::Arc;

fn batch(start: i32, rows: i32, marker: &str) -> RecordBatch {
    let ids: Vec<i32> = (start..start + rows).collect();
    // The marker rows sit alphabetically inside the segment so column min/max
    // statistics never carry the marker string themselves.
    let bodies: Vec<String> = (start..start + rows)
        .map(|i| {
            if i % 10 == 5 {
                format!("mmm-{}", marker)
            } else if i % 2 == 0 {
                format!("aaa-{:06}", i)
            } else {
                format!("zzz-{:06}", i)
            }
        })
        .collect();
    RecordBatch::try_new(
        Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Int32, false),
            arrow::datatypes::Field::new("body", arrow::datatypes::DataType::Utf8, false),
        ])),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(bodies)),
        ],
    )
    .unwrap()
}

/// Every byte of every file under `root`, recursively.
fn all_file_bytes(root: &std::path::Path) -> Result<Vec<(String, Vec<u8>)>> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .display()
                    .to_string();
                out.push((rel, std::fs::read(&path)?));
            }
        }
    }
    Ok(out)
}

#[tokio::test]
async fn erase_and_purge_removes_marker_bytes_from_storage_and_caches() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let marker = format!("erase-{}", uuid::Uuid::new_v4());

    let table = Table::new_async(uri.clone()).await?;
    for s in 0..3 {
        table
            .write_async(vec![batch(s * 500, 500, &marker)])
            .await?;
        table.commit_async().await?;
    }
    table.wait_for_background_tasks_async().await?;

    // Sanity: the marker is physically present before erasure, in the data
    // files the pre-delete rows live in.
    let before = all_file_bytes(dir.path())?;
    assert!(
        before.iter().any(|(name, bytes)| {
            !name.contains("_manifest")
                && !name.contains("_wal")
                && bytes.windows(marker.len()).any(|w| w == marker.as_bytes())
        }),
        "the marker must exist in pre-erasure data files for this test to mean anything"
    );

    // Erase every marker row and purge.
    let report = table
        .erase_and_purge_async(&format!("body = 'mmm-{}'", marker))
        .await?;
    assert!(report.delete_committed);
    assert!(report.compaction_ran);
    assert!(report.caches_invalidated);

    // Readers see only the surviving rows: 1500 total, 150 marker rows
    // (every 10th row starting at 5, across 3 segments of 500).
    let batches = table.read_async(None, None, None).await?;
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 1350);

    // The physical purge: no file under the table directory carries the
    // marker bytes anymore, in any snapshot, sidecar, or manifest.
    for (name, bytes) in all_file_bytes(dir.path())? {
        assert!(
            !bytes.windows(marker.len()).any(|w| w == marker.as_bytes()),
            "file {} still contains the erased marker after erase_and_purge",
            name
        );
    }

    // A fresh handle sees the same post-erasure state (no stale manifest).
    let reopened = Table::new_async(uri.clone()).await?;
    let batches = reopened.read_async(None, None, None).await?;
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 1350);
    Ok(())
}
