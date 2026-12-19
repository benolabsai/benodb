// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Bulk-load mode (#167): while `defer_indexes` is set, writes append segments
//! without index artifacts; `build_deferred_indexes_async` builds them in one
//! pass at the end of the load. Idempotent; normal writes resume once cleared.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::manifest::ManifestManager;
use benodb::core::sql::session::BenoDbSession;
use benodb::core::table::{MergeMode, Table};
use tempfile::tempdir;

fn kv_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Utf8, false),
    ]))
}

fn kv_batch(ids: &[i32]) -> Result<RecordBatch> {
    let vals: Vec<String> = ids.iter().map(|id| format!("v-{id}")).collect();
    Ok(RecordBatch::try_new(
        kv_schema(),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(StringArray::from(vals)),
        ],
    )?)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bulk_load_defers_index_builds_and_builds_once_at_the_end() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri.clone(), kv_schema()).await?;
    table.set_primary_key(vec!["id".to_string()]).unwrap();
    let manager = ManifestManager::new(table.store.clone(), "", &uri);

    // Normal write: the PK index is built at commit.
    table
        .write_async(vec![kv_batch(&(0..1000).collect::<Vec<_>>())?])
        .await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;
    let (_, entries, _) = manager.load_latest_full().await?;
    assert!(
        entries.iter().all(|e| !e.index_files.is_empty()),
        "normal write must build index artifacts: {:?}",
        entries
            .iter()
            .map(|e| e.index_files.len())
            .collect::<Vec<_>>()
    );

    // Bulk-load mode: three more segments land with no index artifacts.
    table.set_defer_indexes(true);
    assert!(table.get_defer_indexes());
    for seg in 1..4 {
        let ids: Vec<i32> = (seg * 1000..(seg + 1) * 1000).collect();
        table.write_async(vec![kv_batch(&ids)?]).await?;
        table.commit_async().await?;
    }
    table.wait_for_background_tasks_async().await?;

    let (_, entries, _) = manager.load_latest_full().await?;
    let unindexed = entries.iter().filter(|e| e.index_files.is_empty()).count();
    assert_eq!(
        unindexed,
        3,
        "deferred segments must have no index artifacts yet: {:?}",
        entries
            .iter()
            .map(|e| (e.record_count, e.index_files.len()))
            .collect::<Vec<_>>()
    );

    // Build once at the end (idempotent — a second call is a no-op).
    table.build_deferred_indexes_async().await?;
    let (_, entries, _) = manager.load_latest_full().await?;
    assert!(
        entries.iter().all(|e| !e.index_files.is_empty()),
        "deferred indexes must be built after build_deferred_indexes_async"
    );
    table.build_deferred_indexes_async().await?;

    // Data is intact and complete.
    let session = BenoDbSession::new(None);
    session.register_table("t", Arc::new(table.clone()))?;
    let (batches, _) = session.sql("SELECT id FROM t").await?;
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 4000, "all four segments must be readable");

    // Leaving bulk-load mode restores normal index building.
    table.set_defer_indexes(false);
    assert!(!table.get_defer_indexes());
    table
        .write_async(vec![kv_batch(&(4000..4100).collect::<Vec<_>>())?])
        .await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;
    let (_, entries, _) = manager.load_latest_full().await?;
    assert!(
        entries.iter().all(|e| !e.index_files.is_empty()),
        "writes after clearing defer must build indexes again"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bulk_load_defers_merge_index_builds() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri.clone(), kv_schema()).await?;
    table.set_primary_key(vec!["id".to_string()]).unwrap();
    let manager = ManifestManager::new(table.store.clone(), "", &uri);

    table
        .write_async(vec![kv_batch(&(0..1000).collect::<Vec<_>>())?])
        .await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    // Bulk-load mode: an upsert merge must not build indexes for the segments
    // it creates.
    table.set_defer_indexes(true);
    let upsert = kv_batch(&[0, 1, 2, 3, 4, 5000, 5001, 5002, 5003, 5004])?;
    let table_for_merge = table.clone();
    tokio::task::spawn_blocking(move || {
        table_for_merge.merge(vec![upsert], "id", MergeMode::MergeOnRead)
    })
    .await??;
    table.wait_for_background_tasks_async().await?;

    let (_, entries, _) = manager.load_latest_full().await?;
    assert!(
        entries.iter().any(|e| e.index_files.is_empty()),
        "merge in bulk-load mode must leave the new segment unindexed: {:?}",
        entries
            .iter()
            .map(|e| (e.record_count, e.index_files.len()))
            .collect::<Vec<_>>()
    );

    // Build once at the end: every segment gets its index artifacts back.
    table.build_deferred_indexes_async().await?;
    let (_, entries, _) = manager.load_latest_full().await?;
    assert!(
        entries.iter().all(|e| !e.index_files.is_empty()),
        "deferred merge indexes must be built: {:?}",
        entries
            .iter()
            .map(|e| (e.record_count, e.index_files.len()))
            .collect::<Vec<_>>()
    );
    table.set_defer_indexes(false);
    Ok(())
}
