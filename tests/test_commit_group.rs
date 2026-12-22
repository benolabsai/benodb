// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Cross-table atomic commit groups (#156): a group record pins every member's
//! manifest version and `LATEST.json` is the single coordination point.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::table::Table;
use benodb::core::table::commit_group::{
    commit_group, load_commit_group, load_latest_commit_group,
};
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn commit_group_seals_member_versions_atomically() -> Result<()> {
    let dir = tempdir()?;
    let group_root = format!("file://{}/groups", dir.path().display());
    let t1 = Arc::new(
        Table::create_async(format!("file://{}/t1", dir.path().display()), schema()).await?,
    );
    let t2 = Arc::new(
        Table::create_async(format!("file://{}/t2", dir.path().display()), schema()).await?,
    );

    // Stage the write-set on both tables (data files written, nothing published).
    let e1 = t1.stage_data_files_async(vec![batch(&[1, 2])?]).await?;
    let e2 = t2
        .stage_data_files_async(vec![batch(&[10, 20, 30])?])
        .await?;

    let rec = commit_group(&group_root, &[(t1.clone(), e1), (t2.clone(), e2)]).await?;
    assert_eq!(rec.members.len(), 2);
    assert_eq!(rec.members[0].table_uri, t1.uri);
    assert_eq!(rec.members[0].row_count, 2);
    assert_eq!(rec.members[0].entry_count, 1);
    assert_eq!(rec.members[0].version, t1.snapshot_version().await?);
    assert_eq!(rec.members[1].table_uri, t2.uri);
    assert_eq!(rec.members[1].row_count, 3);
    assert_eq!(rec.members[1].version, t2.snapshot_version().await?);

    // The record round-trips through LATEST.json and the per-group file.
    assert_eq!(load_latest_commit_group(&group_root).await?, rec);
    assert_eq!(load_commit_group(&group_root, &rec.group_id).await?, rec);

    // A second group supersedes LATEST; the first group's versions stay pinned.
    let e1b = t1.stage_data_files_async(vec![batch(&[3])?]).await?;
    let e2b = t2.stage_data_files_async(vec![batch(&[40])?]).await?;
    let rec2 = commit_group(&group_root, &[(t1.clone(), e1b), (t2.clone(), e2b)]).await?;
    assert_ne!(rec2.group_id, rec.group_id);
    assert!(rec2.members[0].version > rec.members[0].version);
    assert_eq!(
        load_latest_commit_group(&group_root).await?.group_id,
        rec2.group_id
    );

    // A group reader pins every member to the recorded versions.
    let p1 = t1.at_version_owned(rec.members[0].version).await?;
    let p2 = t2.at_version_owned(rec.members[1].version).await?;
    assert_eq!(p1.stats_async().await?.row_count, 2);
    assert_eq!(p2.stats_async().await?.row_count, 3);
    // The heads have moved on.
    assert_eq!(t1.stats_async().await?.row_count, 3);
    assert_eq!(t2.stats_async().await?.row_count, 4);

    // An invalid group (duplicate member) is rejected before commit and does
    // not move the LATEST pointer.
    let e_dup = t1.stage_data_files_async(vec![batch(&[99])?]).await?;
    let err = commit_group(
        &group_root,
        &[(t1.clone(), e_dup.clone()), (t1.clone(), e_dup)],
    )
    .await
    .expect_err("duplicate member must be rejected");
    assert!(err.to_string().contains("appears more than once"), "{err}");
    assert_eq!(
        load_latest_commit_group(&group_root).await?.group_id,
        rec2.group_id
    );

    Ok(())
}
