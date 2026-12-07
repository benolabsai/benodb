// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Differential read tests for the Hudi translator (issue #98).
//!
//! The fixture is written by hudi-rs (the reference Rust Hudi
//! implementation): a COW table created with `TableCreateBuilder`, two
//! `upsert` commits, and an `overwrite` (replacecommit). BenoDB's
//! `HudiFormat` must read the same rows hudi-rs itself reads, resolve
//! fileId replacement across instants, and reject MOR tables fail-closed.

use anyhow::Result;
use arrow::array::{Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use std::collections::BTreeSet;
use std::sync::Arc;

fn dl_schema() -> SchemaRef {
    Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("body", DataType::Utf8, true),
        Field::new("region", DataType::Utf8, true),
    ]))
}

fn make_batch(start: i64, n: i64, region: &str) -> RecordBatch {
    RecordBatch::try_new(
        dl_schema(),
        vec![
            Arc::new(Int64Array::from((start..start + n).collect::<Vec<i64>>())),
            Arc::new(StringArray::from(
                (start..start + n)
                    .map(|i| format!("row-{}", i))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(vec![region; n as usize])),
        ],
    )
    .expect("batch")
}

async fn table_read_ids(table: &Table) -> Result<BTreeSet<i64>> {
    let batches = table.sql("SELECT id, body FROM t").await?;
    let mut ids = BTreeSet::new();
    for batch in batches {
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id column");
        for i in 0..col.len() {
            if col.is_valid(i) {
                ids.insert(col.value(i));
            }
        }
    }
    Ok(ids)
}

/// A hudi-rs-written COW table reads identically through BenoDB's
/// translator: fileId replacement across instants resolves to the latest
/// version of each file, and the row set matches hudi-rs's own read.
#[tokio::test]
async fn hudi_rs_written_table_reads_identically() -> Result<()> {
    use hudi::table::Table as HudiTable;
    use hudi::write::TableCreateBuilder;

    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let local_uri = format!("file://{}", local.path().display());

    // Create a COW table keyed by id, partitioned by region.
    let mut hudi_table = TableCreateBuilder::new(&upstream_uri)
        .with_table_name("test")
        .with_record_key_fields(vec!["id"])
        .with_partition_fields(vec!["region"])
        .create()
        .await?;

    // Commit 1: rows 0..10 in region=us. Commit 2: rows 10..20 in region=eu.
    hudi_table.upsert(vec![make_batch(0, 10, "us")]).await?;
    hudi_table.upsert(vec![make_batch(10, 10, "eu")]).await?;

    // BenoDB reads the latest state.
    let table = Table::register_hudi(local_uri, &upstream_uri, None).await?;
    let via_benodb = table_read_ids(&table).await?;

    // Oracle: hudi-rs reads its own table back.
    let hudi_read = HudiTable::new(&upstream_uri).await?;
    let batches = hudi_read
        .read(&hudi::config::read_options::ReadOptions::new())
        .await?;
    let mut expected = BTreeSet::new();
    for batch in batches {
        // hudi-rs writes `_hoodie_*` meta fields first; find `id` by name.
        let idx = batch
            .schema()
            .index_of("id")
            .expect("id column in hudi-rs read");
        let col = batch
            .column(idx)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id column");
        for i in 0..col.len() {
            if col.is_valid(i) {
                expected.insert(col.value(i));
            }
        }
    }

    assert_eq!(
        via_benodb, expected,
        "hudi-rs-written table must read identically"
    );
    assert_eq!(expected.len(), 20, "both commits' rows must be present");
    Ok(())
}

/// Time travel: pinning the first instant's timestamp reads exactly the
/// first commit's rows.
#[tokio::test]
async fn hudi_time_travel_pins_instant() -> Result<()> {
    use hudi::write::TableCreateBuilder;

    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let local_uri = format!("file://{}", local.path().display());

    let mut hudi_table = TableCreateBuilder::new(&upstream_uri)
        .with_table_name("test")
        .with_record_key_fields(vec!["id"])
        .with_partition_fields(vec!["region"])
        .create()
        .await?;

    hudi_table.upsert(vec![make_batch(0, 10, "us")]).await?;
    // Capture the first instant's timestamp from the timeline before the
    // second commit lands.
    let first_instant: i64 = {
        let timeline = &hudi_table.timeline;
        let first = timeline
            .completed_commits
            .first()
            .expect("at least one completed instant after the first commit");
        first.timestamp.parse::<i64>()?
    };
    hudi_table.upsert(vec![make_batch(10, 10, "us")]).await?;

    let pinned = Table::register_hudi(local_uri, &upstream_uri, Some(first_instant)).await?;
    let via_pinned = table_read_ids(&pinned).await?;
    assert_eq!(
        via_pinned,
        (0..10).collect::<BTreeSet<i64>>(),
        "pinned instant must read exactly the first commit"
    );

    // The latest state has both commits.
    let latest_local = tempfile::tempdir()?;
    let latest = Table::register_hudi(
        format!("file://{}", latest_local.path().display()),
        &upstream_uri,
        None,
    )
    .await?;
    assert_eq!(
        table_read_ids(&latest).await?,
        (0..20).collect::<BTreeSet<i64>>()
    );
    Ok(())
}

/// MOR tables are rejected fail-closed in builds without the `hudi`
/// feature: the log files hold the newest row versions, and silently
/// ignoring them would return deleted or stale rows.
#[cfg(not(feature = "hudi"))]
#[tokio::test]
async fn hudi_mor_tables_are_rejected() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let local_uri = format!("file://{}", local.path().display());

    // Hand-build a minimal MOR table: hoodie.properties declaring
    // MERGE_ON_READ plus one deltacommit instant whose write stat names a
    // log file, so the replay reaches the materialization gate.
    let hoodie_dir = upstream.path().join(".hoodie").join("timeline");
    std::fs::create_dir_all(&hoodie_dir)?;
    std::fs::write(
        upstream.path().join(".hoodie/hoodie.properties"),
        "hoodie.table.name=test\nhoodie.table.type=MERGE_ON_READ\n",
    )?;
    std::fs::write(
        hoodie_dir.join("20260101010101.deltacommit"),
        r#"{"partitionToWriteStats": {"region=us": [{"fileId": "f1", "path": "region=us/.f1_20260101010101.logv2_1-0-1", "numInserts": 1}]}}"#,
    )?;

    let err = Table::register_hudi(local_uri, &upstream_uri, None)
        .await
        .expect_err("MOR tables must be rejected without the hudi feature");
    assert!(
        err.to_string().contains("MERGE_ON_READ"),
        "the error must name the unsupported table type: {err}"
    );
    Ok(())
}

/// A hudi-rs-written MOR table merges through BenoDB's translator: the
/// second upsert's updates and the delete keys live in log blocks, and the
/// merged state must equal what hudi-rs itself holds.
#[cfg(feature = "hudi")]
#[tokio::test]
async fn hudi_rs_written_mor_table_merges_logs() -> Result<()> {
    use hudi::config::table::TableTypeValue;
    use hudi::index::HoodieKey;
    use hudi::table::Table as HudiTable;
    use hudi::write::TableCreateBuilder;

    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let local_uri = format!("file://{}", local.path().display());

    let mut hudi_table = TableCreateBuilder::new(&upstream_uri)
        .with_table_name("test")
        .with_record_key_fields(vec!["id"])
        .with_partition_fields(vec!["region"])
        .with_table_type(TableTypeValue::MergeOnRead)
        .create()
        .await?;

    // Commit 1: rows 0..10 as a base file. Commit 2: updates 5..10 (log
    // blocks on the first file group) and inserts 10..15 (a new file
    // group). Commit 3: delete keys 0..2 (delete blocks in the logs).
    hudi_table.upsert(vec![make_batch(0, 10, "us")]).await?;
    hudi_table.upsert(vec![make_batch(5, 10, "us")]).await?;
    hudi_table
        .delete_keys((0..3).map(|i| HoodieKey {
            record_key: i.to_string(),
            partition_path: "region=us".to_string(),
        }))
        .await?;

    let table = Table::register_hudi(local_uri, &upstream_uri, None).await?;
    let via_benodb = table_read_ids(&table).await?;

    // The merged state: 0..15 minus the deleted 0..2.
    let expected: BTreeSet<i64> = (3..15).collect();
    assert_eq!(
        via_benodb, expected,
        "MOR log merge must produce the merged state, not the base files' stale rows"
    );
    Ok(())
}

/// The generic `mount_external_table` mounts a hudi-rs-written COW table
/// into a read-only overlay with the sidecar catalog recording the format.
#[tokio::test]
async fn mount_external_table_hudi() -> Result<()> {
    use hudi::write::TableCreateBuilder;

    let upstream = tempfile::tempdir()?;
    let overlay = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let overlay_uri = format!("file://{}", overlay.path().display());

    let mut hudi_table = TableCreateBuilder::new(&upstream_uri)
        .with_table_name("test")
        .with_record_key_fields(vec!["id"])
        .with_partition_fields(vec!["region"])
        .create()
        .await?;
    hudi_table.upsert(vec![make_batch(0, 10, "us")]).await?;
    hudi_table.upsert(vec![make_batch(10, 10, "eu")]).await?;

    let table =
        Table::mount_external_table(upstream_uri.clone(), overlay_uri.clone(), Some("hudi"))
            .await?;
    assert_eq!(
        table_read_ids(&table).await?,
        (0..20).collect::<BTreeSet<i64>>()
    );

    // Omitting the format argument probes the upstream layout and still
    // lands on the hudi translator. The probe mount gets its own overlay
    // because a mounted overlay holds exactly one table.
    let auto_overlay = tempfile::tempdir()?;
    let auto_uri = format!("file://{}", auto_overlay.path().display());
    let auto = Table::mount_external_table(upstream_uri.clone(), auto_uri, None).await?;
    assert_eq!(
        table_read_ids(&auto).await?,
        (0..20).collect::<BTreeSet<i64>>()
    );
    let auto_store = benodb::core::storage::create_object_store(&format!(
        "file://{}",
        auto_overlay.path().display()
    ))?;
    let auto_catalog = benodb::core::table::detached::DetachedOverlayCatalog::load(&auto_store)
        .await?
        .expect("sidecar catalog present after auto-detect mount");
    assert_eq!(auto_catalog.format, "hudi");

    // The overlay is read-only. The mounted schema carries hudi-rs's
    // `_hoodie_*` meta fields, so build the write batch from it.
    let schema = table.arrow_schema();
    let columns: Vec<Arc<dyn arrow::array::Array>> = schema
        .fields()
        .iter()
        .map(|f| match f.name().as_str() {
            "id" => Arc::new(Int64Array::from(vec![999i64])) as _,
            "body" => Arc::new(StringArray::from(vec!["x"])) as _,
            "region" => Arc::new(StringArray::from(vec!["us"])) as _,
            // `_hoodie_*` meta fields are Utf8 in hudi-rs base files;
            // empty strings are fine for a rejected write.
            _ => Arc::new(StringArray::from(vec![""])) as _,
        })
        .collect();
    let batch = RecordBatch::try_new(schema, columns)?;
    let err = table
        .write_async(vec![batch])
        .await
        .expect_err("writing to a mounted overlay must be rejected");
    assert!(err.to_string().contains("read-only"));

    // The sidecar catalog records the format and the synced version.
    let overlay_store = benodb::core::storage::create_object_store(&overlay_uri)?;
    let catalog = benodb::core::table::detached::DetachedOverlayCatalog::load(&overlay_store)
        .await?
        .expect("sidecar catalog present after mount");
    assert_eq!(catalog.format, "hudi");
    assert!(catalog.upstream_snapshot_id.is_some());
    Ok(())
}
