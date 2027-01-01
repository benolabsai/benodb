// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use anyhow::Result;
use arrow::array::Int32Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use std::sync::Arc;

async fn create_simple_batch(start_id: i32, num_rows: usize) -> RecordBatch {
    let id_array = Int32Array::from_iter_values(start_id..start_id + num_rows as i32);
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

    RecordBatch::try_new(schema, vec![Arc::new(id_array)]).unwrap()
}

#[tokio::test]
async fn test_wal_crash_recovery_uncommitted() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let uri = format!("file://{}", temp_dir.path().to_str().unwrap());

    // 1. Create table and write data, but DO NOT COMMIT
    {
        let table = Table::new_async(uri.clone()).await?;
        let batch = create_simple_batch(1, 10).await;

        // write_async appends to WAL and memory buffer
        table.write_async(vec![batch]).await?;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;

        // We drop the table here. Memory buffer is lost, but WAL should persist.
        // In a real crash, the process would terminate.
    }

    // 2. Re-open the table. It should replay the WAL.
    {
        let table = Table::new_async(uri.clone()).await?;

        // Verify that the data is available in the write buffer (recovered from WAL)
        let results = table.read_async(None, None, None).await?;
        let total_rows: usize = results.iter().map(|b| b.num_rows()).sum();

        assert_eq!(total_rows, 10, "WAL replay should have recovered 10 rows");

        // Verify contents
        let mut ids = Vec::new();
        for b in results {
            let id_col = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            for i in 0..b.num_rows() {
                ids.push(id_col.value(i));
            }
        }
        ids.sort();
        assert_eq!(ids, (1..11).collect::<Vec<i32>>());
    }

    Ok(())
}

#[tokio::test]
async fn test_wal_truncate_after_commit() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let uri = format!("file://{}", temp_dir.path().to_str().unwrap());

    // 1. Write and COMMIT
    {
        let table = Table::new_async(uri.clone()).await?;
        let batch = create_simple_batch(1, 10).await;
        table.write_async(vec![batch]).await?;
        table.commit_async().await?;

        // WAL should be truncated/cleaned up after successful commit
    }

    // 2. Re-open and verify data is still there (from main storage, not WAL)
    {
        let table = Table::new_async(uri.clone()).await?;
        let results = table.read_async(None, None, None).await?;
        let total_rows: usize = results.iter().map(|b| b.num_rows()).sum();

        assert_eq!(total_rows, 10);
    }

    // 3. Write more, DON'T commit, then check WAL recovery again
    {
        let table = Table::new_async(uri.clone()).await?;
        table.set_autocommit(false);
        let batch = create_simple_batch(11, 5).await;
        table.write_async(vec![batch]).await?;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }

    {
        let table = Table::new_async(uri.clone()).await?;
        let results = table.read_async(None, None, None).await?;
        let total_rows: usize = results.iter().map(|b| b.num_rows()).sum();

        // 10 from Parquet + 5 from WAL
        assert_eq!(
            total_rows, 15,
            "WAL replay should stack on top of persisted data"
        );
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// T1: Table-level remote object-store WAL host-loss & fail-closed recovery
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct WalFaultStore {
    inner: Arc<dyn object_store::ObjectStore>,
    fail_wal_put: std::sync::atomic::AtomicBool,
    fail_wal_list: std::sync::atomic::AtomicBool,
}

impl std::fmt::Display for WalFaultStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WalFaultStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for WalFaultStore {
    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        if self.fail_wal_put.load(std::sync::atomic::Ordering::SeqCst)
            && location.as_ref().contains("_wal/")
        {
            return Err(object_store::Error::Generic {
                store: "WalFaultStore",
                source: "injected remote WAL upload failure".into(),
            });
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        if self.fail_wal_list.load(std::sync::atomic::Ordering::SeqCst)
            && location.as_ref().contains("_wal/")
        {
            return Err(object_store::Error::Generic {
                store: "WalFaultStore",
                source: "injected remote WAL read failure".into(),
            });
        }
        self.inner.get_opts(location, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        if self.fail_wal_list.load(std::sync::atomic::Ordering::SeqCst)
            && prefix.is_some_and(|p| p.as_ref().contains("_wal"))
        {
            return Box::pin(futures::stream::once(async {
                Err(object_store::Error::Generic {
                    store: "WalFaultStore",
                    source: "injected remote WAL list failure".into(),
                })
            }));
        }
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        if self.fail_wal_list.load(std::sync::atomic::Ordering::SeqCst)
            && prefix.is_some_and(|p| p.as_ref().contains("_wal"))
        {
            return Err(object_store::Error::Generic {
                store: "WalFaultStore",
                source: "injected remote WAL list failure".into(),
            });
        }
        self.inner.list_with_delimiter(prefix).await
    }
}

async fn read_sorted_ids(table: &Table) -> Result<Vec<i32>> {
    let mut ids = Vec::new();
    for b in table.read_async(None, None, None).await? {
        let col = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        for i in 0..b.num_rows() {
            ids.push(col.value(i));
        }
    }
    ids.sort();
    Ok(ids)
}

#[tokio::test]
async fn remote_table_survives_total_wal_staging_loss_and_fails_closed() -> Result<()> {
    use benodb::core::table::WalDurability;
    use benodb::core::table::builder::TableBuilder;
    use benodb::core::wal::instance_id_for_staging;
    use object_store::ObjectStoreExt as _;
    use std::sync::atomic::{AtomicBool, Ordering};

    let inner: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let store = Arc::new(WalFaultStore {
        inner: inner.clone(),
        fail_wal_put: AtomicBool::new(false),
        fail_wal_list: AtomicBool::new(false),
    });
    let uri = "memory://t1-host-loss";
    let staging_a = tempfile::tempdir()?;
    let staging_a_path = staging_a.path().to_path_buf();
    let instance_a = instance_id_for_staging(&staging_a_path);

    {
        let table = TableBuilder::new(uri)
            .with_store(store.clone())
            .with_wal_dir(&staging_a_path)
            .with_durability(WalDurability::Sync)
            .build_async()
            .await?;

        // Committed baseline (1..=10) plus two acknowledged uncommitted batches (11..=30).
        table
            .write_async(vec![create_simple_batch(1, 10).await])
            .await?;
        table.commit_async().await?;
        table
            .write_async(vec![create_simple_batch(11, 10).await])
            .await?;
        table
            .write_async(vec![create_simple_batch(21, 10).await])
            .await?;

        // Failed remote WAL upload must NOT acknowledge the batch as durable.
        store.fail_wal_put.store(true, Ordering::SeqCst);
        let failed = table
            .write_async(vec![create_simple_batch(31, 10).await])
            .await;
        assert!(
            failed.is_err(),
            "failed remote WAL upload must fail the write"
        );
        store.fail_wal_put.store(false, Ordering::SeqCst);
    }

    // Simulate total host/container loss: delete entire local WAL staging dir.
    drop(staging_a);
    assert!(!staging_a_path.exists());

    // Fail-closed: unreadable remote WAL mirror must refuse startup.
    let staging_b = tempfile::tempdir()?;
    store.fail_wal_list.store(true, Ordering::SeqCst);
    let reopen_err = TableBuilder::new(uri)
        .with_store(store.clone())
        .with_wal_dir(staging_b.path())
        .with_durability(WalDurability::Sync)
        .build_async()
        .await;
    assert!(
        reopen_err.is_err(),
        "startup must fail closed when remote WAL recovery fails"
    );
    store.fail_wal_list.store(false, Ordering::SeqCst);

    // Scenario A: Replacement host with a DIFFERENT staging path does NOT steal
    // an unexpired lease (prevents duplicating a live writer's uncommitted WAL).
    {
        let live_peer = TableBuilder::new(uri)
            .with_store(store.clone())
            .with_wal_dir(staging_b.path())
            .with_durability(WalDurability::Sync)
            .build_async()
            .await?;
        assert_eq!(
            read_sorted_ids(&live_peer).await?,
            (1..=10).collect::<Vec<_>>()
        );
    }

    // Scenario B: Same staging path recreated empty (container restart wiping local disk)
    // restores immediately via `restore_from_mirror()`.
    std::fs::create_dir_all(&staging_a_path)?;
    {
        let same_path_recovered = TableBuilder::new(uri)
            .with_store(store.clone())
            .with_wal_dir(&staging_a_path)
            .with_durability(WalDurability::Sync)
            .build_async()
            .await?;
        assert_eq!(
            read_sorted_ids(&same_path_recovered).await?,
            (1..=30).collect::<Vec<_>>()
        );
    }
    let _ = std::fs::remove_dir_all(&staging_a_path);

    // Scenario C: Different staging path AFTER the crashed writer's lease expires
    // claims the abandoned namespace and recovers 1..=30 exactly once.
    let lease_key = object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
    let current: serde_json::Value =
        serde_json::from_slice(&inner.get(&lease_key).await?.bytes().await?)?;
    let expired = serde_json::json!({
        "owner": current["owner"],
        "epoch": current["epoch"],
        "heartbeat": 0
    });
    inner
        .put(&lease_key, serde_json::to_vec(&expired)?.into())
        .await?;

    let staging_c = tempfile::tempdir()?;
    {
        let replacement = TableBuilder::new(uri)
            .with_store(store.clone())
            .with_wal_dir(staging_c.path())
            .with_durability(WalDurability::Sync)
            .build_async()
            .await?;
        assert_eq!(
            read_sorted_ids(&replacement).await?,
            (1..=30).collect::<Vec<_>>()
        );
        replacement.commit_async().await?;
    }

    // Clean reopen after commit: still exactly 1..=30 (idempotent, 31..=40 absent).
    let staging_d = tempfile::tempdir()?;
    let final_tbl = TableBuilder::new(uri)
        .with_store(store)
        .with_wal_dir(staging_d.path())
        .with_durability(WalDurability::Sync)
        .build_async()
        .await?;
    assert_eq!(
        read_sorted_ids(&final_tbl).await?,
        (1..=30).collect::<Vec<_>>()
    );
    Ok(())
}

#[tokio::test]
async fn remote_table_s3_survives_total_wal_staging_loss() -> Result<()> {
    use benodb::core::table::WalDurability;
    use benodb::core::table::builder::TableBuilder;
    use object_store::ObjectStoreExt as _;

    if std::env::var("AWS_ENDPOINT_URL").is_err() {
        if std::env::var("BDB_REQUIRE_S3_TESTS").as_deref() == Ok("1") {
            anyhow::bail!("BDB_REQUIRE_S3_TESTS=1 but AWS_ENDPOINT_URL is not set");
        }
        eprintln!("skipping: AWS_ENDPOINT_URL not set");
        return Ok(());
    }

    let bucket = std::env::var("BDB_TEST_S3_BUCKET").unwrap_or_else(|_| "benodb-test".into());
    let prefix = format!(
        "t1-table-host-loss-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let uri = format!("s3://{bucket}/{prefix}");
    let staging_a = tempfile::tempdir()?;
    let staging_a_path = staging_a.path().to_path_buf();

    {
        let table = TableBuilder::new(&uri)
            .with_wal_dir(&staging_a_path)
            .with_durability(WalDurability::Sync)
            .build_async()
            .await?;
        table
            .write_async(vec![create_simple_batch(1, 10).await])
            .await?;
        table.commit_async().await?;
        table
            .write_async(vec![create_simple_batch(11, 10).await])
            .await?;
        table
            .write_async(vec![create_simple_batch(21, 10).await])
            .await?;
    }

    drop(staging_a);
    assert!(!staging_a_path.exists());
    // Recreate the same staging path empty to restore immediately without waiting for lease expiry.
    std::fs::create_dir_all(&staging_a_path)?;

    let recovered = TableBuilder::new(&uri)
        .with_wal_dir(&staging_a_path)
        .with_durability(WalDurability::Sync)
        .build_async()
        .await?;
    assert_eq!(
        read_sorted_ids(&recovered).await?,
        (1..=30).collect::<Vec<_>>()
    );
    recovered.commit_async().await?;
    let _ = std::fs::remove_dir_all(&staging_a_path);

    // Clean up bucket prefix.
    if let Ok(store) = benodb::core::storage::create_object_store(&uri) {
        let root = object_store::path::Path::from(prefix);
        let mut stream = store.list(Some(&root));
        while let Ok(Some(meta)) = futures::TryStreamExt::try_next(&mut stream).await {
            let _ = store.delete(&meta.location).await;
        }
    }
    Ok(())
}
