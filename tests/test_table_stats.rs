// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `table.stats()` / `table.snapshots()` (#169): observability summary and
//! snapshot history.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::table::Table;
use tempfile::tempdir;

fn kv_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("grp", DataType::Utf8, false),
    ]))
}

fn kv_batch(ids: &[i64]) -> Result<RecordBatch> {
    let grps: Vec<String> = ids.iter().map(|id| format!("g{}", id % 3)).collect();
    Ok(RecordBatch::try_new(
        kv_schema(),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(StringArray::from(grps)),
        ],
    )?)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stats_and_snapshots_report_table_shape() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri, kv_schema()).await?;

    // Two segments → 2000 rows.
    for seg in 0..2i64 {
        let ids: Vec<i64> = (seg * 1000..(seg + 1) * 1000).collect();
        table.write_async(vec![kv_batch(&ids)?]).await?;
        table.commit_async().await?;
    }
    table.wait_for_background_tasks_async().await?;

    let st = table.stats_async().await?;
    assert_eq!(st.row_count, 2000, "logical rows");
    assert_eq!(st.physical_row_count, 2000, "physical rows");
    assert_eq!(st.data_file_count, 2);
    assert_eq!(st.delete_file_count, 0);
    assert!(st.manifest_file_count >= 1);
    assert!(st.total_size_bytes > 0);
    assert_eq!(
        st.partition_count, 1,
        "unpartitioned table has one partition"
    );
    assert_eq!(st.partitions.len(), 1);
    assert_eq!(st.partitions[0].row_count, 2000);
    assert_eq!(st.partitions[0].file_count, 2);
    assert_eq!(st.current_snapshot.version, table.snapshot_version().await?);
    assert!(st.needs_compaction, "two tiny files -> compaction hint");

    // Snapshot history, newest first, along the parent chain.
    let snaps = table.snapshots_async(None).await?;
    assert!(
        snaps.len() >= 2,
        "expected at least two snapshots: {snaps:?}"
    );
    assert_eq!(snaps[0].version, st.current_snapshot.version);
    assert_eq!(snaps.len(), st.snapshot_count);
    assert!(
        snaps.windows(2).all(|w| w[1].version < w[0].version),
        "newest first, strictly decreasing versions: {snaps:?}"
    );
    assert_eq!(snaps[0].parent_version, Some(snaps[1].version));
    assert!(snaps[0].timestamp_ms > 0);
    assert_eq!(table.snapshots_async(Some(1)).await?.len(), 1);

    // A delete lowers the logical count but not the physical one and is reported.
    let deleted = table.delete_by_keys_async("id", &["5".to_string()]).await?;
    assert_eq!(deleted, 1);
    let st2 = table.stats_async().await?;
    assert_eq!(st2.physical_row_count, 2000);
    assert_eq!(st2.row_count, 1999);
    assert_eq!(st2.delete_file_count, 1);
    assert!(st2.current_snapshot.version > st.current_snapshot.version);

    // Sync wrappers agree (called off the async runtime, like the merge tests).
    let t = table.clone();
    let (sync_row_count, sync_snaps) =
        tokio::task::spawn_blocking(move || -> Result<(u64, usize)> {
            let s = t.stats()?;
            let sn = t.snapshots(Some(1))?;
            Ok((s.row_count, sn.len()))
        })
        .await??;
    assert_eq!(sync_row_count, 1999);
    assert_eq!(sync_snaps, 1);

    Ok(())
}
