// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Embedded readiness gap 2: concurrency and non-blocking maintenance.
//!
//! The contract an embedding host relies on:
//!
//! * `Table` is `Send + Sync`; one handle can be cloned across threads and
//!   tasks of the host application.
//! * Queries never take the maintenance lock, so a background compaction or
//!   index build cannot stall them. This test measures read latency while
//!   compaction holds `maintenance_lock.write()` and bounds it.
//! * Writes and flushes do take the maintenance lock (as readers), so they
//!   queue behind an in-flight compaction rather than corrupting it. They must
//!   complete once compaction finishes, never deadlock.

use anyhow::Result;
use arrow::array::{Int32Array, StringArray};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// `repeated_open_close_cycles_are_leak_free` snapshots process-global staging
/// roots under `std::env::temp_dir()`. Hold a read guard in sibling tests that
/// create staging directories and a write guard in the leak check so in-flight
/// sibling compactions cannot cause false positives.
static STAGING_GATE: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

/// Compile-time assertion: a `Table` handle may be shared across host threads.
#[test]
fn table_handle_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Table>();
    assert_send_sync::<Arc<Table>>();
}

fn batch(start: i32, rows: i32) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Int32, false),
            arrow::datatypes::Field::new("body", arrow::datatypes::DataType::Utf8, false),
        ])),
        vec![
            Arc::new(Int32Array::from(
                (start..start + rows).collect::<Vec<i32>>(),
            )),
            Arc::new(StringArray::from(
                (start..start + rows)
                    .map(|i| format!("payload-{:05}", i))
                    .collect::<Vec<String>>(),
            )),
        ],
    )
    .unwrap()
}

async fn seed(uri: &str, segments: i32, rows_per_segment: i32) -> Result<Table> {
    let table = Table::new_async(uri.to_string()).await?;
    for s in 0..segments {
        table
            .write_async(vec![batch(s * rows_per_segment, rows_per_segment)])
            .await?;
        table.commit_async().await?;
    }
    table.wait_for_background_tasks_async().await?;
    Ok(table)
}

/// Queries stay bounded while compaction holds the maintenance write lock.
#[tokio::test]
async fn queries_proceed_with_bounded_latency_during_compaction() -> Result<()> {
    let _staging_guard = STAGING_GATE.read().await;
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let segments = 12;
    let rows_per_segment = 4000;
    let total = (segments * rows_per_segment) as usize;
    let table = seed(&uri, segments, rows_per_segment).await?;

    // Compaction in the background on a cloned handle (multi-handle sharing).
    let compact_handle = table.clone();
    let compaction = tokio::spawn(async move {
        compact_handle.rewrite_data_files_async(None).await?;
        compact_handle.wait_for_background_tasks_async().await
    });

    // Give compaction a moment to acquire the write lock, then issue reads
    // that must overlap with it.
    tokio::time::sleep(Duration::from_millis(50)).await;

    let read_bound = Duration::from_secs(30);
    for round in 0..3 {
        let started = Instant::now();
        let batches = table.read_async(None, None, None).await?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        let elapsed = started.elapsed();
        assert_eq!(
            rows, total,
            "round {round}: concurrent compaction must not change the visible row set"
        );
        assert!(
            elapsed < read_bound,
            "round {round}: read took {elapsed:?} while compaction ran; \
             queries must not queue behind the maintenance lock"
        );
    }

    compaction.await??;

    // After compaction the row set is unchanged.
    let batches = table.read_async(None, None, None).await?;
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, total);
    Ok(())
}

/// A write issued while compaction holds the write lock queues and then
/// completes; it must never deadlock or lose the batch.
#[tokio::test]
async fn write_during_compaction_completes_after_it() -> Result<()> {
    let _staging_guard = STAGING_GATE.read().await;
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let segments = 8;
    let rows_per_segment = 3000;
    let table = seed(&uri, segments, rows_per_segment).await?;

    let compact_handle = table.clone();
    let compaction = tokio::spawn(async move {
        compact_handle.rewrite_data_files_async(None).await?;
        compact_handle.wait_for_background_tasks_async().await
    });

    tokio::time::sleep(Duration::from_millis(50)).await;

    // The write may wait for the compaction's lock window; it must still
    // finish with a bounded wait and commit its rows.
    let write_handle = table.clone();
    let write = tokio::spawn(async move {
        write_handle
            .write_async(vec![batch(1_000_000, 100)])
            .await?;
        write_handle.commit_async().await
    });

    let write_table = table.clone();
    let committed = tokio::time::timeout(Duration::from_secs(120), async move {
        write.await??;
        write_table.wait_for_background_tasks_async().await
    })
    .await
    .expect("write during compaction must complete, not deadlock")?;

    compaction.await??;
    let _ = committed;

    let batches = table.read_async(None, None, None).await?;
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, (segments * rows_per_segment + 100) as usize);
    Ok(())
}

/// Embedded readiness gap 3: repeated open/close cycles must be leak-free.
/// Each cycle drops every handle (draining `DaemonShutdownGuard`), writes one
/// more segment on the next open, and the final read proves no cycle lost or
/// duplicated rows. Staging directories from the cycles must be gone.
#[tokio::test]
async fn repeated_open_close_cycles_are_leak_free() -> Result<()> {
    let _staging_guard = STAGING_GATE.write().await;
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let cycles = 6u32;
    let rows_per_cycle = 500u32;

    // No staging artifact from any cycle survives its own drop guard. The
    // staging roots are shared across the process, so older runs may have left
    // age-gated garbage behind; the invariant this test owns is that its own
    // cycles add nothing.
    let staging_artifacts = || -> anyhow::Result<usize> {
        let temp = std::env::temp_dir();
        let mut n = std::fs::read_dir(&temp)?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("benodb_compact_")
            })
            .count();
        if let Ok(children) = std::fs::read_dir(temp.join("benodb_staging")) {
            n += children.filter_map(|c| c.ok()).count();
        }
        Ok(n)
    };
    let staging_before = staging_artifacts()?;

    for cycle in 0..cycles {
        // A fresh handle per cycle: the previous cycle's handles are all
        // dropped, which is what triggers the daemon drain.
        let table = Table::new_async(uri.clone()).await?;
        table
            .write_async(vec![batch(
                (cycle * rows_per_cycle) as i32,
                rows_per_cycle as i32,
            )])
            .await?;
        table.commit_async().await?;
        table.wait_for_background_tasks_async().await?;
        drop(table);
    }

    let table = Table::new_async(uri.clone()).await?;
    let batches = table.read_async(None, None, None).await?;
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, (cycles * rows_per_cycle) as usize);

    let staging_after = staging_artifacts()?;
    assert_eq!(
        staging_after, staging_before,
        "open/close cycles leaked staging directories"
    );
    Ok(())
}
