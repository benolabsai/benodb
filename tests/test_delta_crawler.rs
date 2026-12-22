// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Manual-poll tests for issue #99: `poll_external_table` imports new
//! versions incrementally with one small request per poll, never lists the
//! bucket, and records the imported version for restart resumption. The
//! automatic polling loop lives in benodb-enterprise.

use anyhow::Result;
use arrow::array::{Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use benodb::core::table_format::{CrawlerConfig, PollOutcome, backoff_interval, poll_upstream};
use object_store::ObjectStore;
use parquet::arrow::ArrowWriter;
use std::collections::BTreeSet;
use std::path::Path as StdPath;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn arrow_schema() -> SchemaRef {
    Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("body", DataType::Utf8, true),
    ]))
}

/// Object store that counts `list` calls: the poll must never list.
#[derive(Debug)]
struct ListCountingStore {
    inner: Arc<dyn ObjectStore>,
    lists: AtomicUsize,
}

impl ListCountingStore {
    fn lists(&self) -> usize {
        self.lists.load(Ordering::SeqCst)
    }
}

impl std::fmt::Display for ListCountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ListCountingStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for ListCountingStore {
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
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.lists.fetch_add(1, Ordering::SeqCst);
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.lists.fetch_add(1, Ordering::SeqCst);
        self.inner.list_with_delimiter(prefix).await
    }
}

/// Write one Parquet data file with rows `start..end` and return its size.
fn write_data_file(root: &StdPath, name: &str, start: i64, end: i64) -> Result<i64> {
    let data_dir = root.join("data");
    std::fs::create_dir_all(&data_dir)?;
    let path = data_dir.join(name);
    let batch = RecordBatch::try_new(
        arrow_schema(),
        vec![
            Arc::new(Int64Array::from((start..end).collect::<Vec<i64>>())),
            Arc::new(StringArray::from(
                (start..end)
                    .map(|i| format!("row-{}", i))
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;
    let file = std::fs::File::create(&path)?;
    let mut writer = ArrowWriter::try_new(file, arrow_schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(std::fs::metadata(&path)?.len() as i64)
}

fn add_action(path: &str, size: i64, num_records: i64) -> String {
    serde_json::json!({
        "add": {
            "path": path,
            "partitionValues": {},
            "size": size,
            "modificationTime": 1_700_000_000_000i64,
            "dataChange": true,
            "stats": format!(r#"{{"numRecords":{}}}"#, num_records),
        }
    })
    .to_string()
}

fn metadata_action() -> String {
    let schema_string = r#"{"type":"struct","fields":[{"name":"id","type":"long","nullable":true,"metadata":{}},{"name":"body","type":"string","nullable":true,"metadata":{}}]}"#;
    serde_json::json!({
        "metaData": {
            "id": "poll-test",
            "format": { "provider": "parquet", "options": {} },
            "schemaString": schema_string,
            "partitionColumns": [],
            "configuration": {},
            "createdTime": 1_700_000_000_000i64,
        }
    })
    .to_string()
}

fn protocol_action() -> String {
    serde_json::json!({
        "protocol": { "minReaderVersion": 1, "minWriterVersion": 1 }
    })
    .to_string()
}

fn write_commit(root: &StdPath, version: u64, actions: &[String]) -> Result<()> {
    let log_dir = root.join("_delta_log");
    std::fs::create_dir_all(&log_dir)?;
    let path = log_dir.join(format!("{:020}.json", version));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    use std::io::Write;
    for action in actions {
        writeln!(f, "{}", action)?;
    }
    f.flush()?;
    Ok(())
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

/// A manual poll imports an out-of-band append without ever listing the
/// bucket, and the imported version is recorded for restart resumption.
#[tokio::test]
async fn manual_poll_imports_out_of_band_append_without_listing() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let local_uri = format!("file://{}", local.path().display());

    // Version 0: rows 0..10.
    let size0 = write_data_file(upstream.path(), "part-0.parquet", 0, 10)?;
    write_commit(
        upstream.path(),
        0,
        &[
            protocol_action(),
            metadata_action(),
            add_action("data/part-0.parquet", size0, 10),
        ],
    )?;

    let table = Table::register_delta(local_uri, &upstream_uri, None).await?;
    assert_eq!(
        table_read_ids(&table).await?,
        (0..10).collect::<BTreeSet<i64>>()
    );

    // Out-of-band append: version 1 adds rows 10..20.
    let size1 = write_data_file(upstream.path(), "part-1.parquet", 10, 20)?;
    write_commit(
        upstream.path(),
        1,
        &[add_action("data/part-1.parquet", size1, 10)],
    )?;

    // One manual poll imports the new version.
    let outcome = table.poll_external_table(&upstream_uri).await?;
    assert_eq!(outcome, PollOutcome::Imported(1));
    assert_eq!(
        table_read_ids(&table).await?,
        (0..20).collect::<BTreeSet<i64>>(),
        "manual poll must import the out-of-band append"
    );

    // The imported version is recorded on the overlay manifest so the next
    // poll resumes without a full scan.
    let manager = benodb::core::manifest::ManifestManager::new(table.store.clone(), "", &table.uri);
    let (manifest, _) = manager.load_latest().await?;
    assert_eq!(
        manifest.properties.get("delta.version").map(String::as_str),
        Some("1"),
        "imported version must be recorded for restart resumption"
    );

    // A second poll with no new commit is quiet.
    let outcome = table.poll_external_table(&upstream_uri).await?;
    assert_eq!(outcome, PollOutcome::Quiet);
    Ok(())
}

/// The poll primitive itself reports Quiet when the next commit does not
/// exist and Imported when it does — one request, no listing.
#[tokio::test]
async fn poll_upstream_reports_quiet_and_imported() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let store = benodb::core::storage::create_object_store(&upstream_uri)?;

    let format = benodb::core::table_format::DeltaFormat {
        table_uri: upstream_uri.clone(),
        sidecar_store: None,
        sidecar_uri: None,
    };

    // No log at all: the poll for version 1 is quiet.
    assert!(
        poll_upstream(&format, &store, 0, Vec::new())
            .await?
            .is_none()
    );

    // Write version 0 and version 1; polling from 0 finds the new commit.
    let size0 = write_data_file(upstream.path(), "part-0.parquet", 0, 10)?;
    write_commit(
        upstream.path(),
        0,
        &[
            protocol_action(),
            metadata_action(),
            add_action("data/part-0.parquet", size0, 10),
        ],
    )?;
    let size1 = write_data_file(upstream.path(), "part-1.parquet", 10, 20)?;
    write_commit(
        upstream.path(),
        1,
        &[add_action("data/part-1.parquet", size1, 10)],
    )?;

    // `last_seen = 0` means version 0 is already imported: the replay
    // starts at version 1 and folds in only its add.
    let (version, entries) = poll_upstream(&format, &store, 0, Vec::new())
        .await?
        .expect("hit");
    assert_eq!(version, 1);
    assert_eq!(entries.len(), 1, "only version 1's add replays");
    // Version 2 does not exist: quiet again.
    assert!(
        poll_upstream(&format, &store, 1, Vec::new())
            .await?
            .is_none()
    );
    Ok(())
}

/// The poll never lists the bucket: wrap the upstream store in a counting
/// wrapper and drive several polls through it.
#[tokio::test]
async fn poll_never_lists_the_bucket() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());

    let size0 = write_data_file(upstream.path(), "part-0.parquet", 0, 10)?;
    write_commit(
        upstream.path(),
        0,
        &[
            protocol_action(),
            metadata_action(),
            add_action("data/part-0.parquet", size0, 10),
        ],
    )?;

    let counting = Arc::new(ListCountingStore {
        inner: benodb::core::storage::create_object_store(&upstream_uri)?,
        lists: AtomicUsize::new(0),
    });
    let format = benodb::core::table_format::DeltaFormat {
        table_uri: upstream_uri.clone(),
        sidecar_store: None,
        sidecar_uri: None,
    };

    // Several polls: quiet, hit, quiet. Zero list calls across all of them.
    assert!(
        poll_upstream(
            &format,
            &(counting.clone() as Arc<dyn ObjectStore>),
            0,
            Vec::new()
        )
        .await?
        .is_none()
    );
    let size1 = write_data_file(upstream.path(), "part-1.parquet", 10, 20)?;
    write_commit(
        upstream.path(),
        1,
        &[add_action("data/part-1.parquet", size1, 10)],
    )?;
    let (_, _) = poll_upstream(
        &format,
        &(counting.clone() as Arc<dyn ObjectStore>),
        0,
        Vec::new(),
    )
    .await?
    .expect("hit");
    assert!(
        poll_upstream(
            &format,
            &(counting.clone() as Arc<dyn ObjectStore>),
            1,
            Vec::new()
        )
        .await?
        .is_none()
    );

    assert_eq!(counting.lists(), 0, "polls must never list the bucket");
    Ok(())
}

/// Backoff doubles per miss, caps, and jitters within bounds (the contract
/// the benodb-enterprise scheduler drives).
#[test]
fn poll_backoff_contract() {
    let cfg = CrawlerConfig {
        poll_interval: Duration::from_millis(100),
        max_interval: Duration::from_millis(1600),
        jitter_fraction: 0.25,
    };
    let mut rng = rand::thread_rng();
    let mut previous = Duration::ZERO;
    for misses in 0..5 {
        let interval = backoff_interval(&cfg, misses, &mut rng);
        let base = cfg.poll_interval * (1u32 << misses.min(16));
        let base = base.min(cfg.max_interval);
        assert!(interval >= base, "{interval:?} below base {base:?}");
        assert!(
            interval < base.mul_f64(1.25),
            "{interval:?} exceeds base+25% jitter"
        );
        assert!(interval >= previous, "backoff must not shrink within a run");
        previous = interval;
    }
}
