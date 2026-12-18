// Copyright (c) 2026 Richard Albright and BenoDB Contributors.
//
// Integration & adversarial verification suite for Workstream 1:
// - Table::merge: pinned handle enforcement, equality deletes, V3 row lineage
// - rebuild_cluster_index_with_target: time travel & rollback preservation
// - Background worker lifecycle: streaming flush / observer / drop_index no-deadlock + clean drop
// - Coordinated ingest crash/lease-steal/Busy matrix

use anyhow::{Context, Result};
use arrow::array::{Array, FixedSizeListArray, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Float32Type, Schema};
use arrow::record_batch::RecordBatch;
use benodb::core::iceberg::iceberg_delete::IcebergDeleteWriter;
use benodb::core::lock::LockPayload;
use benodb::core::manifest::{
    CommitMetadata, IndexAlgorithm, ManifestManager, Schema as IcebergSchema, SchemaField,
};
use benodb::core::metadata::TableMetadata;
use benodb::core::table::{
    drain_background_tasks, ClaimOutcome, IngestOptions, MergeMode, ObjectStoreCoordinator, Table,
    WorkCoordinator, WorkUnit,
};
use object_store::path::Path as ObjPath;
use object_store::ObjectStoreExt as _;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tempfile::tempdir;

fn file_uri(path: &std::path::Path) -> String {
    format!("file://{}", path.to_string_lossy())
}

fn kv_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("val", DataType::Int32, false),
    ]))
}

fn make_kv_batch(rows: &[(i32, &str, i32)]) -> Result<RecordBatch> {
    let ids: Vec<i32> = rows.iter().map(|r| r.0).collect();
    let statuses: Vec<&str> = rows.iter().map(|r| r.1).collect();
    let vals: Vec<i32> = rows.iter().map(|r| r.2).collect();
    Ok(RecordBatch::try_new(
        kv_schema(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(statuses)),
            Arc::new(Int32Array::from(vals)),
        ],
    )?)
}

fn vector_schema(dim: i32) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        ),
    ]))
}

fn make_vector_batch(start_id: i32, count: usize, dim: usize) -> Result<RecordBatch> {
    let ids: Vec<i32> = (0..count as i32).map(|i| start_id + i).collect();
    let vecs: Vec<Option<Vec<Option<f32>>>> = (0..count)
        .map(|i| {
            let v: Vec<Option<f32>> = (0..dim)
                .map(|d| Some(((start_id as usize + i + d) as f32) * 0.01))
                .collect();
            Some(v)
        })
        .collect();
    let list_arr = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vecs, dim as i32);
    Ok(RecordBatch::try_new(
        vector_schema(dim as i32),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(list_arr)],
    )?)
}

fn write_source_parquet(path: &std::path::Path, count: usize) -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, false),
    ]));
    let ids: Vec<i32> = (1..=count as i32).collect();
    let names: Vec<String> = ids.iter().map(|i| format!("row_{i}")).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(names)),
        ],
    )?;
    let file = std::fs::File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

#[test]
fn table_merge_refuses_pinned_read_only_handle() -> Result<()> {
    let dir = tempdir()?;
    let uri = file_uri(dir.path());
    let table = Table::create(uri, kv_schema())?;
    let rt = table.runtime();

    let b1 = make_kv_batch(&[(1, "active", 10), (2, "active", 20)])?;
    rt.block_on(async {
        table.write_async(vec![b1]).await?;
        table.commit_async().await?;
        let ver = table.snapshot_version().await?;
        table.at_version(ver).await?;
        Result::<()>::Ok(())
    })?;

    let upsert = make_kv_batch(&[(1, "updated", 99)])?;
    let err = table
        .merge(vec![upsert], "id", MergeMode::CopyOnWrite)
        .unwrap_err();
    assert!(
        err.to_string().contains("pinned"),
        "expected read-only pinned error, got: {err}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn table_merge_respects_equality_deletes_and_preserves_v3_lineage() -> Result<()> {
    let dir = tempdir()?;
    let uri = file_uri(dir.path());
    let table = Table::create_async(uri.clone(), kv_schema()).await?;
    table.set_format_version(3);

    let initial = make_kv_batch(&[(1, "active", 10), (2, "deleted", 20), (3, "active", 30)])?;
    table.write_async(vec![initial]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    // Attach an equality delete file deleting rows where status == "deleted" (row id=2).
    let manager = ManifestManager::new(table.store.clone(), "", &uri);
    let (_m, entries, _) = manager.load_latest_direct_full_arc().await?;
    let entry = entries.first().context("expected initial segment")?.clone();
    let delete_writer = IcebergDeleteWriter::new(uri.clone(), 3, table.store.clone());
    let eq_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "status",
            DataType::Utf8,
            false,
        )])),
        vec![Arc::new(StringArray::from(vec!["deleted"]))],
    )?;
    let iceberg_schema = IcebergSchema {
        schema_id: 1,
        fields: vec![
            SchemaField {
                id: 1,
                name: "id".to_string(),
                type_str: "int".to_string(),
                required: true,
                fields: vec![],
                initial_default: None,
                write_default: None,
                indexes: vec![],
            },
            SchemaField {
                id: 2,
                name: "status".to_string(),
                type_str: "string".to_string(),
                required: true,
                fields: vec![],
                initial_default: None,
                write_default: None,
                indexes: vec![],
            },
            SchemaField {
                id: 3,
                name: "val".to_string(),
                type_str: "int".to_string(),
                required: true,
                fields: vec![],
                initial_default: None,
                write_default: None,
                indexes: vec![],
            },
        ],
        identifier_field_ids: vec![],
    };
    let eq_del = delete_writer
        .write_equality_delete(None, &eq_batch, &[2], &iceberg_schema)
        .await?;
    let mut updated_entry = entry.clone();
    updated_entry.delete_files.push(eq_del);
    manager
        .commit(
            &[updated_entry],
            std::slice::from_ref(&entry.file_path),
            CommitMetadata::default(),
        )
        .await?;

    // 1. Copy-on-Write merge updating id=1 and inserting id=4.
    //    id=2 (equality deleted) must NOT be resurrected by the CoW segment rewrite.
    let cow_batch = make_kv_batch(&[(1, "updated", 100), (4, "inserted", 400)])?;
    let t_cow = table.clone();
    tokio::task::spawn_blocking(move || t_cow.merge(vec![cow_batch], "id", MergeMode::CopyOnWrite))
        .await??;

    // 2. Merge-on-Read merge updating id=3 and inserting id=5.
    let mor_batch = make_kv_batch(&[(3, "mor_updated", 300), (5, "mor_new", 500)])?;
    let t_mor = table.clone();
    tokio::task::spawn_blocking(move || t_mor.merge(vec![mor_batch], "id", MergeMode::MergeOnRead))
        .await??;

    // Query visible rows via SQL
    let batches = table
        .sql("SELECT id, status, val FROM t ORDER BY id")
        .await?;
    let mut observed: Vec<(i32, String, i32)> = Vec::new();
    for b in &batches {
        let ids = b
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .context("id Int32")?;
        let stats = b
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .context("status Utf8")?;
        let vals = b
            .column(2)
            .as_any()
            .downcast_ref::<Int32Array>()
            .context("val Int32")?;
        for i in 0..b.num_rows() {
            observed.push((ids.value(i), stats.value(i).to_string(), vals.value(i)));
        }
    }
    assert_eq!(
        observed,
        vec![
            (1, "updated".to_string(), 100),
            (3, "mor_updated".to_string(), 300),
            (4, "inserted".to_string(), 400),
            (5, "mor_new".to_string(), 500),
        ],
        "equality-deleted id=2 must not reappear, and CoW+MoR updates/inserts must match"
    );

    // The table statistics row_count must agree with the logical result set
    // (position deletes, equality deletes and MoR versions all applied).
    let stats = table.get_table_statistics_async().await?;
    assert_eq!(
        stats.row_count, 4,
        "logical row_count must match the visible rows after equality/position deletes"
    );

    // Inspect raw Parquet V3 row lineage columns across all active entries
    let (_head_m, head_entries, _head_ver) = manager.load_latest_direct_full_arc().await?;
    let mut all_physical_row_ids = Vec::new();
    let mut id3_surviving_row_id: Option<i64> = None;
    for e in head_entries.iter() {
        assert!(
            e.first_row_id.is_some(),
            "V3 merge segment '{}' must carry first_row_id",
            e.file_path
        );
        let rel = e
            .file_path
            .strip_prefix(&uri)
            .unwrap_or(&e.file_path)
            .trim_start_matches('/');
        let file = std::fs::File::open(dir.path().join(rel))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
        for b_res in reader {
            let b = b_res?;
            let rids = b
                .column_by_name("_row_id")
                .context("V3 Parquet file missing _row_id column")?
                .as_any()
                .downcast_ref::<Int64Array>()
                .context("_row_id Int64")?;
            let seqs = b
                .column_by_name("_last_updated_sequence_number")
                .context("V3 Parquet file missing _last_updated_sequence_number")?
                .as_any()
                .downcast_ref::<Int64Array>()
                .context("_last_updated_sequence_number Int64")?;
            let ids = b
                .column_by_name("id")
                .context("id col")?
                .as_any()
                .downcast_ref::<Int32Array>()
                .context("id Int32")?;
            let stats = b
                .column_by_name("status")
                .context("status col")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("status Utf8")?;
            for i in 0..b.num_rows() {
                assert!(rids.is_valid(i), "_row_id must be non-null");
                assert!(
                    seqs.is_valid(i),
                    "_last_updated_sequence_number must be non-null"
                );
                let rid = rids.value(i);
                all_physical_row_ids.push(rid);
                // Surviving original row (id=3, status="active") in CoW file kept original _row_id == 2
                if ids.value(i) == 3 && stats.value(i) == "active" {
                    id3_surviving_row_id = Some(rid);
                }
            }
        }
    }
    assert_eq!(
        id3_surviving_row_id,
        Some(2),
        "CoW rewrite must preserve surviving row id=3's original _row_id"
    );
    let unique_rids: HashSet<i64> = all_physical_row_ids.iter().copied().collect();
    assert_eq!(
        unique_rids.len(),
        all_physical_row_ids.len(),
        "V3 _row_id values across segments must be unique: {:?}",
        all_physical_row_ids
    );

    let meta = TableMetadata::load_latest(table.store.as_ref()).await?;
    assert!(
        meta.next_row_id.unwrap_or(0) >= 6,
        "TableMetadata next_row_id must advance past V3 merge writes (got {:?})",
        meta.next_row_id
    );

    Ok(())
}

#[tokio::test]
async fn rebuild_cluster_index_preserves_prior_snapshot_for_time_travel_and_rollback() -> Result<()>
{
    let dir = tempdir()?;
    let uri = file_uri(dir.path());
    let table = Table::create_async(uri.clone(), vector_schema(4)).await?;

    table
        .write_async(vec![make_vector_batch(0, 12, 4)?])
        .await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    table
        .rebuild_cluster_index("embedding".to_string(), 2, 8, 50)
        .await?;
    let v_c1 = table.snapshot_version().await?;
    let m_c1 = table.manifest_at_version(v_c1).await?;
    assert_eq!(m_c1.table_indexes.len(), 1);
    let old_shards = if m_c1.table_indexes[0].shard_files.is_empty() {
        vec![m_c1.table_indexes[0].file_path.clone()]
    } else {
        m_c1.table_indexes[0].shard_files.clone()
    };

    // Append more data and rebuild cluster index again
    table
        .write_async(vec![make_vector_batch(100, 12, 4)?])
        .await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    table
        .rebuild_cluster_index("embedding".to_string(), 2, 8, 50)
        .await?;
    let v_c2 = table.snapshot_version().await?;
    assert!(v_c2 > v_c1);

    // Superseded shards must still exist for time travel & rollback!
    for shard in &old_shards {
        assert!(
            table
                .store
                .head(&ObjPath::from(shard.as_str()))
                .await
                .is_ok(),
            "superseded cluster shard '{}' must survive rebuild until vacuum/expire",
            shard
        );
    }

    // Time travel via at_version(v_c1) reads old snapshot cleanly
    table.at_version(v_c1).await?;
    let rows_c1: usize = table
        .read_async(None, None, None)
        .await?
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rows_c1, 12);
    table.unpin();

    // Rollback to v_c1 restores cluster index metadata pointing to intact shards
    table.rollback_to_snapshot(v_c1 as i64).await?;
    let after_rb = table.manifest().await?;
    assert_eq!(after_rb.table_indexes.len(), 1);
    assert_eq!(
        after_rb.table_indexes[0].file_path,
        m_c1.table_indexes[0].file_path
    );
    let rb_rows: usize = table
        .read_async(None, None, None)
        .await?
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rb_rows, 12);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_flush_does_not_deadlock_drop_index_or_leak_on_drop() -> Result<()> {
    let dir = tempdir()?;
    let uri = file_uri(&dir.path().join("main_tbl"));
    std::fs::create_dir_all(dir.path().join("main_tbl"))?;

    let ext_dir = tempdir()?;
    let ext_uri = file_uri(ext_dir.path());
    let ext_tbl = Table::create_async(ext_uri.clone(), vector_schema(4)).await?;
    ext_tbl
        .write_async(vec![make_vector_batch(0, 6, 4)?])
        .await?;
    ext_tbl.commit_async().await?;

    let table = Table::create_async(uri.clone(), vector_schema(4)).await?;
    table.start_streaming_flush_task(Duration::from_millis(20));
    table
        .add_index("embedding".to_string(), IndexAlgorithm::default())
        .await?;
    table
        .spawn_iceberg_observer(
            format!("{}/metadata/v1.metadata.json", ext_uri),
            Duration::from_millis(30),
        )
        .await?;

    table.write_async(vec![make_vector_batch(0, 8, 4)?]).await?;

    // Must not hang or deadlock with streaming flush / observer daemons running!
    tokio::time::timeout(
        Duration::from_secs(5),
        table.drop_index("embedding".to_string()),
    )
    .await
    .context("drop_index hung while background daemons were running")??;

    // Explicit shutdown stops all daemons cleanly.
    tokio::time::timeout(Duration::from_secs(5), table.shutdown_async())
        .await
        .context("shutdown_async hung")??;

    // Now test dropping the last user Table handle stops daemons automatically without hang.
    let drop_dir = tempdir()?;
    let table2 = Table::create_async(file_uri(drop_dir.path()), vector_schema(4)).await?;
    table2.start_streaming_flush_task(Duration::from_millis(20));
    let clone2 = table2.clone();
    drop(clone2);
    drop(table2);
    tokio::time::timeout(
        Duration::from_secs(5),
        drain_background_tasks(Duration::from_secs(4)),
    )
    .await
    .context("drain_background_tasks hung after dropping last Table handle")?;

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinated_ingest_busy_worker_waits_and_completes_all_units() -> Result<()> {
    let dir = tempdir()?;
    let src = dir.path().join("src.parquet");
    write_source_parquet(&src, 300)?;

    let tbl_uri = file_uri(&dir.path().join("tbl_busy"));
    let table_a = Table::new_async(tbl_uri.clone()).await?;
    let table_b = Table::new_async(tbl_uri).await?;

    let paths = vec![src.to_string_lossy().to_string()];
    let coord_a = table_a.object_store_coordinator(&paths, 100, Duration::from_secs(60))?;
    let coord_b = table_b.object_store_coordinator(&paths, 100, Duration::from_secs(60))?;

    // Hold leases on 2 units on worker A, leaving 1 unit claimable or holding ALL 3 briefly.
    let done = HashSet::new();
    let l1 = coord_a.claim(&done).await?.context("claim 1")?;
    let l2 = coord_a.claim(&done).await?.context("claim 2")?;
    let l3 = coord_a.claim(&done).await?.context("claim 3")?;

    assert!(
        matches!(coord_b.try_claim(&done).await?, ClaimOutcome::Busy),
        "worker B must observe Busy when all 3 units are leased by worker A"
    );

    let worker_b_fut = table_b.ingest_coordinated_async(
        IngestOptions {
            chunk_rows: 100,
            parallelism: 2,
            ..Default::default()
        },
        coord_b,
    );

    // Release locks after a short delay while worker B is polling on Busy.
    let releaser = async move {
        tokio::time::sleep(Duration::from_millis(120)).await;
        coord_a.release(l1);
        coord_a.release(l2);
        coord_a.release(l3);
    };

    let (res_b, _) = tokio::join!(worker_b_fut, releaser);
    let report_b = res_b?;
    assert_eq!(report_b.units_committed, 3);
    assert_eq!(report_b.rows_ingested, 300);

    let batches = table_a.sql("SELECT COUNT(*) FROM t").await?;
    let count = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .context("count col")?
        .value(0);
    assert_eq!(count, 300);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinated_ingest_crash_before_commit_steals_expired_lease() -> Result<()> {
    let dir = tempdir()?;
    let src = dir.path().join("src.parquet");
    write_source_parquet(&src, 200)?;

    let tbl_uri = file_uri(&dir.path().join("tbl_crash_pre_commit"));
    let table_b = Table::new_async(tbl_uri).await?;
    let paths = vec![src.to_string_lossy().to_string()];

    // Write an expired lease for unit 0 simulating worker A crashed right after claiming
    // and building artifacts, before committing to manifest.
    let unit0 = WorkUnit::new(src.to_string_lossy().to_string(), 0, 100);
    let expired = LockPayload {
        owner: "crashed-worker-a".to_string(),
        expires_at: 0,
        generation: 1,
    };
    table_b
        .store
        .put(
            &ObjPath::from(format!("_ingest_leases/{}.lock", unit0.slug())),
            serde_json::to_vec(&expired)?.into(),
        )
        .await?;

    let coord_b = Arc::new(
        ObjectStoreCoordinator::new(
            table_b.store.clone(),
            vec![
                unit0,
                WorkUnit::new(src.to_string_lossy().to_string(), 100, 200),
            ],
            Duration::from_secs(2),
        )
        .with_clock_skew(0),
    );
    let report = table_b
        .ingest_coordinated_async(
            IngestOptions {
                chunk_rows: 100,
                parallelism: 2,
                ..Default::default()
            },
            coord_b,
        )
        .await?;

    let _ = paths;
    assert_eq!(report.units_committed, 2);
    assert_eq!(report.rows_ingested, 200);

    let batches = table_b
        .sql("SELECT COUNT(*), COUNT(DISTINCT id) FROM t")
        .await?;
    let cnt = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .context("count")?
        .value(0);
    let distinct = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .context("distinct")?
        .value(0);
    assert_eq!(cnt, 200);
    assert_eq!(distinct, 200);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinated_ingest_crash_after_put_before_complete_converges_idempotently() -> Result<()> {
    let dir = tempdir()?;
    let src = dir.path().join("src.parquet");
    write_source_parquet(&src, 200)?;

    let tbl_uri = file_uri(&dir.path().join("tbl_crash_post_put"));
    let table_a = Table::new_async(tbl_uri.clone()).await?;
    let table_b = Table::new_async(tbl_uri.clone()).await?;

    // Worker A manually claims unit 0, writes & commits unit 0 with `work_unit_id`,
    // and simulates crashing BEFORE calling `coordinator.complete(lease)`!
    let unit0 = WorkUnit::new(src.to_string_lossy().to_string(), 0, 100);
    let unit1 = WorkUnit::new(src.to_string_lossy().to_string(), 100, 200);

    // Run single-unit ingest on unit 0 to write a real segment, then simulate crash by
    // deleting unit 0's `.done` marker and putting an expired lock in its place!
    let coord_a = Arc::new(
        ObjectStoreCoordinator::new(
            table_a.store.clone(),
            vec![unit0.clone()],
            Duration::from_secs(2),
        )
        .with_clock_skew(0),
    );
    let rep_a = table_a
        .ingest_coordinated_async(
            IngestOptions {
                chunk_rows: 100,
                parallelism: 1,
                ..Default::default()
            },
            coord_a,
        )
        .await?;
    assert_eq!(rep_a.units_committed, 1);

    // Simulate crash window: manifest v1 already has unit0 (including work_unit_id),
    // but `_ingest_done/<unit0>.done` was never written and an expired lease sits around.
    let done_path = ObjPath::from(format!("_ingest_done/{}.done", unit0.slug()));
    table_a.store.delete(&done_path).await?;
    let expired = LockPayload {
        owner: "crashed-worker-a".to_string(),
        expires_at: 0,
        generation: 1,
    };
    table_a
        .store
        .put(
            &ObjPath::from(format!("_ingest_leases/{}.lock", unit0.slug())),
            serde_json::to_vec(&expired)?.into(),
        )
        .await?;

    // Worker B runs across BOTH units: must converge on unit 0 WITHOUT duplicate rows,
    // ingest unit 1, and produce 200 distinct rows total.
    let coord_b = Arc::new(
        ObjectStoreCoordinator::new(
            table_b.store.clone(),
            vec![unit0.clone(), unit1],
            Duration::from_secs(2),
        )
        .with_clock_skew(0),
    );
    let rep_b = table_b
        .ingest_coordinated_async(
            IngestOptions {
                chunk_rows: 100,
                parallelism: 2,
                ..Default::default()
            },
            coord_b,
        )
        .await?;
    assert_eq!(rep_b.units_committed, 1, "only unit 1 needed fresh commit");
    assert_eq!(rep_b.rows_ingested, 100);
    assert!(
        table_b.store.head(&done_path).await.is_ok(),
        "unit 0 done marker must be repaired upon idempotent convergence"
    );

    let batches = table_b
        .sql("SELECT COUNT(*), COUNT(DISTINCT id) FROM t")
        .await?;
    let cnt = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .context("count")?
        .value(0);
    let distinct = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .context("distinct")?
        .value(0);
    assert_eq!(
        cnt, 200,
        "zero duplicate rows allowed after post-PutMode::Create crash"
    );
    assert_eq!(distinct, 200);

    // Also test direct CommitMetadata idempotency in ManifestManager::commit when racing:
    let mgr = ManifestManager::new(table_b.store.clone(), "", &tbl_uri);
    let pre_ver = mgr.load_latest_direct().await?.1;
    let res_m = mgr
        .commit(
            &[],
            &[],
            CommitMetadata {
                work_unit_id: Some(unit0.slug()),
                ..Default::default()
            },
        )
        .await?;
    assert_eq!(
        res_m.version, pre_ver,
        "re-committing an already recorded work_unit_id must converge without advancing manifest version"
    );

    Ok(())
}

#[tokio::test]
async fn coordinated_ingest_stale_lease_fenced_out_on_publication() -> Result<()> {
    let dir = tempdir()?;
    let tbl_uri = file_uri(dir.path());
    let table = Table::new_async(tbl_uri.clone()).await?;
    let unit = WorkUnit::new("input.parquet", 0, 100);

    let coord_a = ObjectStoreCoordinator::new(
        table.store.clone(),
        vec![unit.clone()],
        Duration::from_secs(60),
    )
    .with_clock_skew(0);
    let coord_b = ObjectStoreCoordinator::new(
        table.store.clone(),
        vec![unit.clone()],
        Duration::from_secs(60),
    )
    .with_clock_skew(0);

    let done = HashSet::new();
    let lease_a = coord_a.claim(&done).await?.context("worker A lease")?;

    // Simulate worker A stalling past TTL so worker B steals the lock in object store
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let stolen = LockPayload {
        owner: "worker-b".to_string(),
        expires_at: now + 60,
        generation: lease_a.generation + 1,
    };
    table
        .store
        .put(
            &ObjPath::from(format!("_ingest_leases/{}.lock", unit.slug())),
            serde_json::to_vec(&stolen)?.into(),
        )
        .await?;

    // Worker A's stale publication fence must reject PutMode::Create
    let mgr = ManifestManager::new(table.store.clone(), "", &tbl_uri);
    let err = mgr
        .commit(
            &[],
            &[],
            CommitMetadata {
                work_unit_id: Some(unit.slug()),
                publication_fence: Some(lease_a.fencing_verifier()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("Lease fencing violation"),
        "expected fencing error, got: {err}"
    );
    assert_eq!(mgr.load_latest_direct().await?.1, 0);
    drop(coord_b);
    Ok(())
}
