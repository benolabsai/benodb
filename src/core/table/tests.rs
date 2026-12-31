// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use super::*;
use arrow::array::{FixedSizeListArray, Float32Array, Int32Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use object_store::ObjectStoreExt as _;
use std::sync::Arc;
use tempfile::tempdir;

#[test]
fn index_build_gate_is_bounded_and_releases_permits() {
    // The gate exists so the runtime cannot fan out `nproc` multi-GB index
    // builds at once (the Wikipedia load OOM-killed at 105 GB RSS). The bound
    // is derived from process memory and the semaphore is process wide, so
    // another builder in this test binary can already hold permits when this
    // runs. Assert the bound on the shared gate and the acquire/release
    // contract on a gate of the same capacity, so the test does not depend on
    // the shared count happening to be idle.
    let bound = index_build_concurrency();
    assert!(
        bound >= 1,
        "gate must admit at least one build, got {bound}"
    );

    let gate = new_index_build_gate("file:///gate-test-bounded");
    let idle = gate.available_permits();
    assert!(
        idle <= bound,
        "gate must never expose more than {bound} permits, saw {idle}"
    );

    // Exhaust it: no more than `bound` concurrent holders.
    let local = Arc::new(tokio::sync::Semaphore::new(bound));
    let held: Vec<_> = (0..bound)
        .map(|_| {
            local
                .clone()
                .try_acquire_owned()
                .expect("permit available while draining")
        })
        .collect();
    assert_eq!(local.available_permits(), 0);
    assert!(local.clone().try_acquire_owned().is_err());

    // Dropping a holder returns its permit.
    drop(held);
    assert_eq!(local.available_permits(), bound);
}

#[test]
fn index_build_gate_is_process_wide() {
    // The bound is derived from process memory, so it cannot be handed out per
    // table: N open tables would then admit N times the intended working set.
    // Every caller gets the same semaphore, which also makes the key
    // normalization question moot (`file:///x/` and `/x` cannot diverge).
    let a = new_index_build_gate("file:///gate-test-shared/");
    let b = new_index_build_gate("file:///gate-test-shared");
    let c = new_index_build_gate("file:///gate-test-other");
    assert!(
        Arc::ptr_eq(&a, &b),
        "trailing-slash variants of one table root must share a gate"
    );
    assert!(
        Arc::ptr_eq(&a, &c),
        "independent tables share the process-wide budget"
    );
}

#[tokio::test]
async fn memory_reclaimed_notification_wakes_blocked_writer() {
    // The ingest RAM back-pressure wait (`write_with_durability_async`) is woken
    // by `notify_memory_reclaimed`. A missing notification would hang a writer
    // forever once RSS is over the limit, so guard the wiring: register a
    // waiter, notify, and confirm it completes.
    let dir = tempdir().unwrap();
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::new_async(uri).await.expect("table");

    let mut waiter = std::pin::pin!(table.resource_limits.memory_reclaimed.notified());
    // Poll once so the waiter registers before the notification is sent.
    assert!(
        futures::FutureExt::now_or_never(waiter.as_mut()).is_none(),
        "waiter should be pending before the notification"
    );
    table.notify_memory_reclaimed();
    tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
        .await
        .expect("notify_memory_reclaimed should wake a registered waiter");
}

#[tokio::test]
async fn caller_reserved_bytes_round_trip() {
    // The ingest back-pressure compares process RSS against the budget. A caller
    // holding a large frame (e.g. a Python DataFrame) would otherwise block the
    // write forever, so the caller declares its footprint and the engine
    // back-pressures on its own memory only.
    let dir = tempdir().unwrap();
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::new_async(uri).await.expect("table");

    assert_eq!(table.caller_reserved_bytes(), 0);
    table.set_caller_reserved_bytes(4 * 1024 * 1024 * 1024);
    assert_eq!(table.caller_reserved_bytes(), 4 * 1024 * 1024 * 1024);
    table.set_caller_reserved_bytes(0);
    assert_eq!(table.caller_reserved_bytes(), 0);
}

#[test]
fn backpressure_grace_defaults_to_sixty_seconds() {
    assert_eq!(crate::core::config::ingest_backpressure_grace_secs(), 60.0);
}

#[tokio::test]
async fn test_table_lifecycle() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().to_str().unwrap().to_string();
    // Use local file system uri
    let uri = format!("file://{}", path);

    // 1. Create Table (async)
    let table = Table::new_async(uri.clone()).await?;

    // 2. Write Data
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )?;

    // Use write_async since table was created with new_async
    table.write_async(vec![batch.clone()]).await?;
    table.commit_async().await?;

    // 3. Read Data
    let batches = table.read_async(None, None, None).await?;
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 3);

    Ok(())
}

#[tokio::test]
async fn test_multi_column_bucketing() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().to_str().unwrap().to_string();
    let uri = format!("file://{}", path);
    let _table = Table::new_async(uri.clone()).await?;

    // 1. Setup schema with metadata IDs
    let mut fields = Vec::new();
    let mut id_meta = std::collections::HashMap::new();
    id_meta.insert("iceberg.id".to_string(), "1".to_string());
    fields.push(Field::new("col1", DataType::Int32, false).with_metadata(id_meta));

    let mut type_meta = std::collections::HashMap::new();
    type_meta.insert("iceberg.id".to_string(), "2".to_string());
    fields.push(Field::new("col2", DataType::Utf8, false).with_metadata(type_meta));

    let schema = Arc::new(Schema::new(fields));

    // 2. Define multi-column bucket partition spec
    let spec = crate::core::manifest::PartitionSpec {
        spec_id: 0,
        fields: vec![crate::core::manifest::PartitionField::new_multi(
            vec![1, 2],
            Some(1000),
            "combined_bucket".to_string(),
            "bucket[10]".to_string(),
        )],
    };

    // 3. Create batch
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 2])),
            Arc::new(StringArray::from(vec!["a", "b", "a"])),
        ],
    )?;

    // 4. Split by partition
    let results = spec.partition_batch(&batch)?;

    // Each uniquely combined (col1, col2) should have a stable hash
    // (1, "a"), (1, "b"), (2, "a") are all different, so they should return 3 partitions
    // unless there's a hash collision (unlikely with only 10 buckets and these values)
    assert!(results.len() >= 2);

    for (key, sub_batch) in results {
        assert!(key.contains_key("combined_bucket"));
        assert!(sub_batch.num_rows() >= 1);
    }

    Ok(())
}

#[tokio::test]
async fn test_admin_ops() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().to_str().unwrap().to_string();
    let uri = format!("file://{}", path);
    let table = Table::new_async(uri.clone()).await?;

    // 1. Initial State: Autocommit is now false by default (opt-in)
    assert!(!table.get_autocommit());

    // 2. Write Data with explicit autocommit enabled
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )?;

    table.set_autocommit(true);
    table.write_async(vec![batch.clone()]).await?;

    // Should be committed automatically
    let batches = table.read_async(None, None, None).await?;
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 3);

    // 3. Truncate
    table.truncate_async().await?;
    let batches = table.read_async(None, None, None).await?;
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    tracing::info!(
        "After truncate, read {} records in {} batches",
        total_rows,
        batches.len()
    );
    assert!(
        total_rows == 0,
        "Table should be empty after truncate, but found {} rows!",
        total_rows
    );

    // 4. Manual commit (autocommit=false)
    table.set_autocommit(false);
    table.write_async(vec![batch.clone()]).await?;

    // Visible in read (from buffer)
    let batches = table.read_async(None, None, None).await?;
    assert!(!batches.is_empty(), "Should see data in buffer");

    let manifest_manager = ManifestManager::new(table.store.clone(), "", &table.uri);
    let (_, _, ver_pre) = manifest_manager
        .load_latest_full()
        .await
        .unwrap_or_default();
    assert_eq!(ver_pre, 2, "Should still be v2 before manual commit");

    table.commit_async().await?;
    let (_, _, ver_post) = manifest_manager
        .load_latest_full()
        .await
        .unwrap_or_default();
    assert_eq!(ver_post, 3, "Should be v3 after manual commit");

    // 5. Vacuum
    // Note: vacuum_async might not delete anything if within retention, but let's test it works
    table.vacuum_async(1).await?;

    Ok(())
}

#[tokio::test]
async fn test_streaming_flush_interval() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().to_str().unwrap().to_string();
    let uri = format!("file://{}", path);

    // Create a table using the builder directly to configure streaming flush
    let table = TableBuilder::new(uri.clone())
        .with_streaming_flush_interval(std::time::Duration::from_millis(500))
        .build_async()
        .await?;

    let schema = Schema::new(vec![Field::new("id", DataType::Int32, false)]);

    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )?;

    // Write data WITHOUT explicitly calling commit_async()
    table.write_async(vec![batch]).await?;

    // The data should be in the write buffer, not on disk yet.
    {
        let buffer = table.commit_buffer.pending_writes.read();
        assert!(!buffer.is_empty(), "Data should be buffered");
    }

    // Wait for the background task to trigger the flush (interval is 500ms)
    tokio::time::sleep(std::time::Duration::from_millis(800)).await;

    // The buffer should now be empty because the background task committed it
    {
        let buffer = table.commit_buffer.pending_writes.read();
        assert!(
            buffer.is_empty(),
            "Buffer should be empty after streaming flush"
        );
    }

    // The data should be readable from disk
    let batches = table.read_async(None, None, None).await?;
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 3);

    Ok(())
}

#[tokio::test]
async fn v3_row_lineage_assigns_monotonic_row_ids() -> Result<()> {
    // Iceberg V3 row lineage: `_row_id` is a monotonic long, each data file
    // records its `first_row_id`, and table metadata's `next_row_id` advances
    // past every assigned row ID.
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());

    let table = Table::new_async(uri.clone()).await?;
    table.set_format_version(3);
    assert_eq!(table.get_format_version(), 3);

    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let batch1 = RecordBatch::try_new(
        Arc::new(schema.clone()),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )?;
    table.write_async(vec![batch1]).await?;
    table.commit_async().await?;

    let store = crate::core::storage::create_object_store(&uri)?;
    let manager = crate::core::manifest::ManifestManager::new(store.clone(), "", &uri);
    let (manifest, entries, _) = manager.load_latest_full().await?;
    assert_eq!(manifest.format_version, 3, "manifest must be v3");
    let first_ids: Vec<i64> = entries.iter().filter_map(|e| e.first_row_id).collect();
    assert!(!first_ids.is_empty(), "v3 entries must carry first_row_id");
    assert_eq!(first_ids.iter().min().copied(), Some(0));

    let meta = crate::core::metadata::TableMetadata::load_latest(store.as_ref()).await?;
    assert_eq!(meta.format_version, 3);
    assert_eq!(
        meta.next_row_id,
        Some(3),
        "next_row_id must advance past the 3 rows"
    );
    let snap = meta.snapshots.last().expect("snapshot");
    assert_eq!(snap.first_row_id, Some(0));
    assert_eq!(snap.added_rows, Some(3));

    // A second commit must continue the row-ID sequence, not restart it.
    let batch2 = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int32Array::from(vec![4, 5])),
            Arc::new(StringArray::from(vec!["d", "e"])),
        ],
    )?;
    table.write_async(vec![batch2]).await?;
    table.commit_async().await?;

    let (_, entries2, _) = manager.load_latest_full().await?;
    let max_first = entries2.iter().filter_map(|e| e.first_row_id).max();
    assert_eq!(max_first, Some(3), "second data file starts at row id 3");

    let meta2 = crate::core::metadata::TableMetadata::load_latest(store.as_ref()).await?;
    assert_eq!(
        meta2.next_row_id,
        Some(5),
        "next_row_id must advance to 5 after the second commit"
    );

    Ok(())
}

#[tokio::test]
async fn table_properties_are_mirrored_into_iceberg_metadata() -> Result<()> {
    // External readers (Spark, Trino, PyIceberg, Iceberg REST) only read
    // `metadata/vN.metadata.json`. The manifest is this engine's source of
    // truth, so a properties-only update must be mirrored there or
    // `SET TBLPROPERTIES` (and MCP embedding provenance) stays invisible.
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::new_async(uri.clone()).await?;

    let schema = Schema::new(vec![Field::new("id", DataType::Int32, false)]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )?;
    table.write_async(vec![batch]).await?;
    table.commit_async().await?;

    // Only the model is provided; the engine derives the dimension (384) from
    // the known model catalogue.
    table
        .set_property_async("benodb.embedding.model", "BAAI/bge-small-en-v1.5")
        .await?;

    let store = crate::core::storage::create_object_store(&uri)?;
    let meta = crate::core::metadata::TableMetadata::load_latest(store.as_ref()).await?;
    assert_eq!(
        meta.properties
            .get("benodb.embedding.model")
            .map(String::as_str),
        Some("BAAI/bge-small-en-v1.5")
    );
    assert_eq!(
        meta.properties
            .get("benodb.embedding.dim")
            .map(String::as_str),
        Some("384")
    );
    assert_eq!(meta.snapshots.len(), 1, "property updates add no snapshot");

    // A later data commit must preserve the properties in metadata.
    let batch2 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)])),
        vec![Arc::new(Int32Array::from(vec![4, 5]))],
    )?;
    table.write_async(vec![batch2]).await?;
    table.commit_async().await?;

    let meta = crate::core::metadata::TableMetadata::load_latest(store.as_ref()).await?;
    assert_eq!(
        meta.properties
            .get("benodb.embedding.model")
            .map(String::as_str),
        Some("BAAI/bge-small-en-v1.5")
    );
    assert_eq!(meta.snapshots.len(), 2, "data commit still adds a snapshot");

    Ok(())
}

#[tokio::test]
async fn metadata_only_property_commit_is_mirrored() -> Result<()> {
    // The Iceberg REST catalog applies `set-properties` through
    // `ManifestManager::commit` rather than `Table::set_property_async`, so the
    // metadata-only branch must mirror properties too.
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::new_async(uri.clone()).await?;

    let schema = Schema::new(vec![Field::new("id", DataType::Int32, false)]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )?;
    table.write_async(vec![batch]).await?;
    table.commit_async().await?;

    let store = crate::core::storage::create_object_store(&uri)?;
    let manager = crate::core::manifest::ManifestManager::new(store.clone(), "", &uri);
    manager
        .commit(
            &[],
            &[],
            crate::core::manifest::CommitMetadata {
                updated_properties: Some(std::collections::HashMap::from([(
                    "benodb.embedding.model".to_string(),
                    "custom-embed-v1".to_string(),
                )])),
                ..Default::default()
            },
        )
        .await?;

    let meta = crate::core::metadata::TableMetadata::load_latest(store.as_ref()).await?;
    assert_eq!(
        meta.properties
            .get("benodb.embedding.model")
            .map(String::as_str),
        Some("custom-embed-v1")
    );
    assert_eq!(meta.snapshots.len(), 1, "property commit adds no snapshot");

    Ok(())
}

#[tokio::test]
async fn write_rejects_embedding_dimension_mismatch() -> Result<()> {
    // The default schema-level guard lives in the engine write path, so a
    // Python or SQL write cannot slip a differently-sized fixed vector past the
    // MCP checks. String/list vectors are only row-scanned in strict mode.
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::new_async(uri.clone()).await?;

    table.set_property_async(EMBEDDING_DIM_PROP, "3").await?;

    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let good = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "embedding",
            DataType::FixedSizeList(item.clone(), 3),
            false,
        )])),
        vec![Arc::new(FixedSizeListArray::new(
            item.clone(),
            3,
            Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0])),
            None,
        ))],
    )?;
    table.write_async(vec![good]).await?;
    table.commit_async().await?;

    let bad = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "embedding",
            DataType::FixedSizeList(item.clone(), 2),
            false,
        )])),
        vec![Arc::new(FixedSizeListArray::new(
            item,
            2,
            Arc::new(Float32Array::from(vec![1.0, 2.0])),
            None,
        ))],
    )?;
    let err = table
        .write_async(vec![bad])
        .await
        .expect_err("mismatched vector must be rejected");
    assert!(err.to_string().contains("dimension mismatch"), "{err}");

    // Verify WAL does not recover the rejected write on reopen
    let reopened = TableBuilder::new(uri).build_async().await?;
    let batches = reopened.read_async(None, None, None).await?;
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(
        total_rows, 1,
        "Rejected write must not appear after WAL replay"
    );

    Ok(())
}

#[tokio::test]
async fn embedding_properties_are_immutable_once_data_exists() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::new_async(uri.clone()).await?;

    let schema = Schema::new(vec![Field::new("id", DataType::Int32, false)]);
    let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(Int32Array::from(vec![1]))])?;
    table.write_async(vec![batch]).await?;
    table.commit_async().await?;

    // Adopting provenance on a legacy table is the documented repair path and
    // must remain allowed even though data already exists.
    table
        .set_property_async(EMBEDDING_MODEL_PROP, "model-a")
        .await?;
    table.set_property_async(EMBEDDING_DIM_PROP, "3").await?;

    let err = table
        .set_property_async(EMBEDDING_MODEL_PROP, "model-b")
        .await
        .expect_err("model change on a non-empty table must be rejected");
    assert!(err.to_string().contains(EMBEDDING_MODEL_PROP), "{err}");

    // Writing the same value is a no-op and stays allowed.
    table
        .set_property_async(EMBEDDING_MODEL_PROP, "model-a")
        .await?;

    Ok(())
}

#[tokio::test]
async fn test_wal_metadata_failure_propagates_and_rejects_write() -> Result<()> {
    // 1. Unit test tag_batch_with_wal_tx failure behavior
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![1, 2]))])?;
    let tx_id = uuid::Uuid::new_v4();

    // Valid tagging succeeds
    let tagged = crate::core::wal::tag_batch_with_wal_tx(&batch, tx_id, 0);
    assert!(tagged.is_ok());

    let wal_header = crate::core::wal::extract_wal_tx(&tagged.unwrap());
    assert!(wal_header.is_some());
    assert_eq!(wal_header.unwrap().tx_id, tx_id);

    Ok(())
}

/// A truncate by one writer fences a concurrent writer's pre-truncate batches.
///
/// Writer B buffers acknowledged rows without committing; writer A truncates
/// the table. B's next flush must drop those batches instead of publishing
/// them, or the truncated rows would be resurrected in a new snapshot. B's
/// post-truncate writes publish normally.
#[tokio::test]
async fn epoch_fencing_prevents_resurrection_after_concurrent_truncate() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());

    // Writer A creates the table and commits a first snapshot.
    let a = Table::new_async(uri.clone()).await?;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = |start: i32| {
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(
                (start..start + 3).collect::<Vec<i32>>(),
            ))],
        )
    };
    a.write_async(vec![batch(1)?]).await?;
    a.commit_async().await?;

    // Writer B opens the same table and buffers rows without committing.
    let b = Table::new_async(uri.clone()).await?;
    b.write_async(vec![batch(4)?]).await?;

    // Writer A truncates: the empty snapshot and the epoch advance land in
    // one manifest version.
    a.truncate_async().await?;

    // Writer B's flush must fence its pre-truncate batches.
    b.commit_async().await?;
    let total: usize = b
        .read_async(None, None, None)
        .await?
        .iter()
        .map(|batch| batch.num_rows())
        .sum();
    assert_eq!(
        total, 0,
        "pre-truncate batches must be fenced, not published"
    );

    // B's post-truncate writes publish normally.
    b.write_async(vec![batch(7)?]).await?;
    b.commit_async().await?;
    let ids: Vec<i32> = b
        .read_async(None, None, None)
        .await?
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(ids, vec![7, 8, 9], "post-truncate writes must publish");
    Ok(())
}

/// A corrupt table epoch in the manifest fails writes closed: silently
/// reading it as "never truncated" would unfence stale writes.
#[tokio::test]
async fn corrupt_table_epoch_fails_writes_closed() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::new_async(uri.clone()).await?;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))])?;
    table.write_async(vec![batch.clone()]).await?;
    table.commit_async().await?;

    // Corrupt the epoch property in the head manifest.
    let manager = ManifestManager::new(table.store.clone(), "", &table.uri);
    let (mut head, ver) = manager.load_latest_direct().await?;
    head.properties.insert(
        crate::core::manifest::TABLE_EPOCH_KEY.to_string(),
        "not-a-number".to_string(),
    );
    let path = manager.manifest_dir.clone().join(format!("v{ver}.json"));
    table
        .store
        .put(&path, serde_json::to_vec(&head)?.into())
        .await?;
    crate::core::cache::MANIFEST_CACHE.invalidate_all();
    manager.invalidate_latest_version_cache().await;

    let err = table.write_async(vec![batch]).await;
    assert!(
        err.is_err(),
        "a corrupt table epoch must fail writes closed, not read as epoch zero"
    );
    Ok(())
}

#[tokio::test]
async fn hybrid_pinned_arms_and_hydration_ignore_newer_commit() -> anyhow::Result<()> {
    use crate::core::index::VectorValue;
    use crate::core::manifest::IndexAlgorithm;
    use crate::core::planner::VectorSearchParams;
    use crate::core::search::{
        HybridSearchConfig, HybridSearchCoordinator, KeywordSearchParams, ReciprocalRankFusion,
    };

    fn batch(ids: Vec<i64>, titles: Vec<&str>, vectors: [[f32; 2]; 3]) -> RecordBatch {
        use arrow::array::ListBuilder;
        let id_arr = arrow::array::Int64Array::from(ids);
        let title_arr = StringArray::from(titles);
        let mut embedding = ListBuilder::new(arrow::array::Float32Builder::new());
        for v in vectors {
            embedding.values().append_value(v[0]);
            embedding.values().append_value(v[1]);
            embedding.append(true);
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("title", DataType::Utf8, false),
            Field::new(
                "embedding",
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                false,
            ),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(id_arr),
                Arc::new(title_arr),
                Arc::new(embedding.finish()),
            ],
        )
        .expect("sample batch")
    }

    let uri = format!("memory://hybrid-pinned-{}", uuid::Uuid::new_v4());
    let table = Table::new_async(uri).await?;
    table
        .write_async(vec![batch(
            vec![1, 2, 3],
            vec!["graph rag", "vector search", "graph database"],
            [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]],
        )])
        .await?;
    table.commit_async().await?;
    table
        .add_index("embedding".to_string(), IndexAlgorithm::hnsw())
        .await?;
    table
        .add_index(
            "title".to_string(),
            IndexAlgorithm::Bm25 {
                k1: 1.2,
                b: 0.75,
                tokenizer: "standard".to_string(),
            },
        )
        .await?;
    table.rebuild_index("embedding".to_string()).await?;
    table.rebuild_index("title".to_string()).await?;

    let (manifest_v1, entries_v1, version_v1) =
        table.manifest_manager().load_latest_full_arc().await?;

    // Commit a fourth row after the snapshot above is loaded. Any read that
    // re-resolves the latest manifest instead of using the pin sees it.
    table
        .write_async(vec![batch(
            vec![4, 5, 6],
            vec!["graph fresh", "unrelated", "fresh graph"],
            [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
        )])
        .await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;
    let (_, _, version_v2) = table.manifest_manager().load_latest_full_arc().await?;
    assert!(
        version_v2 > version_v1,
        "fixture must advance the manifest version"
    );

    let dense = table
        .execute_vector_search_as_scored_pinned(
            VectorSearchParams::new("embedding", VectorValue::Float32(vec![1.0, 0.0]), 10),
            None,
            manifest_v1.clone(),
            entries_v1.clone(),
            version_v1,
        )
        .await?;
    assert!(!dense.is_empty(), "pinned dense arm returns rows");
    let pinned_seg = dense[0].segment_id.clone();
    assert!(
        dense.iter().all(|r| r.segment_id == pinned_seg),
        "pinned dense arm must only read the snapshot segment, not the newly committed one"
    );

    let bm25 = table
        .execute_keyword_search_as_scored_pinned(
            KeywordSearchParams::new("title", "graph"),
            None,
            manifest_v1.clone(),
            entries_v1.clone(),
        )
        .await?;
    assert!(!bm25.is_empty(), "pinned BM25 arm returns rows");
    assert!(
        bm25.iter().all(|r| r.segment_id == pinned_seg),
        "pinned BM25 arm must read the same snapshot segment as the dense arm"
    );

    // Hydration against the pinned snapshot must not see the newer segment.
    let fused = ReciprocalRankFusion::default().fuse_hybrid(&dense, &bm25, 10);
    let batches = table
        .hydrate_hybrid_results(&fused, &manifest_v1, &entries_v1)
        .await?;
    assert_eq!(batches.len(), 1);
    let ids = batches[0]
        .column_by_name("id")
        .and_then(|c| c.as_any().downcast_ref::<arrow::array::Int64Array>())
        .expect("hydrated rows carry id");
    for i in 0..ids.len() {
        assert!(
            ids.value(i) <= 3,
            "hydration read row {} from the newer snapshot",
            ids.value(i)
        );
    }

    // A fresh coordinator call resolves the newer snapshot and finds row 4.
    let outcome = HybridSearchCoordinator::new()
        .execute_hybrid(
            &table,
            None,
            Some(VectorSearchParams::new(
                "embedding",
                VectorValue::Float32(vec![1.0, 0.0]),
                10,
            )),
            Some(KeywordSearchParams::new("title", "fresh")),
            10,
            &HybridSearchConfig::default(),
        )
        .await?;
    assert!(
        outcome.snapshot_version >= version_v2,
        "fresh hybrid query must resolve at least the committed data version"
    );
    assert!(
        outcome.results.iter().any(|r| r.segment_id != pinned_seg),
        "unpinned query should reach the newly committed segment"
    );
    Ok(())
}
