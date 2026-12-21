// Copyright (c) 2026 Richard Albright and BenoDB Contributors.
//
//! WS-4: a throttled / fault-injecting object-store wrapper (delay + 503s) and
//! a round trip over it. Built from the harness in
//! `src/bin/bench_throttling.rs`; see plans/retrieval_study.md 16.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use arrow::array::Int32Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::core::table::builder::TableBuilder;
use benodb::Table;
use futures::stream::BoxStream;
use futures::StreamExt;
use object_store::memory::InMemory;
use object_store::path::Path as ObjPath;
use object_store::{
    GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tempfile::tempdir;

// ---------------------------------------------------------------------------
// Throttled & Fault-Injecting ObjectStore Wrapper
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct ThrottledStore {
    inner: Arc<dyn ObjectStore>,
    delay_ms: u64,
    fail_every_put: usize,
    fail_every_get: usize,
    puts: AtomicUsize,
    gets: AtomicUsize,
    failed_puts: AtomicUsize,
    failed_gets: AtomicUsize,
}

impl std::fmt::Display for ThrottledStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ThrottledStore(delay={}ms, fail_put={}, fail_get={})",
            self.delay_ms, self.fail_every_put, self.fail_every_get
        )
    }
}

impl ThrottledStore {
    fn new(
        inner: Arc<dyn ObjectStore>,
        delay_ms: u64,
        fail_every_put: usize,
        fail_every_get: usize,
    ) -> Self {
        Self {
            inner,
            delay_ms,
            fail_every_put,
            fail_every_get,
            puts: AtomicUsize::new(0),
            gets: AtomicUsize::new(0),
            failed_puts: AtomicUsize::new(0),
            failed_gets: AtomicUsize::new(0),
        }
    }

    async fn inject_delay(&self) {
        if self.delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
        }
    }
}

#[async_trait::async_trait]
impl ObjectStore for ThrottledStore {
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
        location: &ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let n = self.puts.fetch_add(1, Ordering::SeqCst) + 1;
        if self.fail_every_put > 0 && n.is_multiple_of(self.fail_every_put) {
            self.failed_puts.fetch_add(1, Ordering::SeqCst);
            return Err(object_store::Error::Generic {
                store: "ThrottledStore",
                source: "HTTP 503 SlowDown: Rate limit exceeded (transient PUT failure)".into(),
            });
        }
        self.inject_delay().await;
        self.inner.put_opts(location, payload, opts).await
    }

    async fn get_opts(
        &self,
        location: &ObjPath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let n = self.gets.fetch_add(1, Ordering::SeqCst) + 1;
        if self.fail_every_get > 0 && n.is_multiple_of(self.fail_every_get) {
            self.failed_gets.fetch_add(1, Ordering::SeqCst);
            return Err(object_store::Error::Generic {
                store: "ThrottledStore",
                source: "HTTP 503 SlowDown: Rate limit exceeded (transient GET failure)".into(),
            });
        }
        self.inject_delay().await;
        self.inner.get_opts(location, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjPath,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inject_delay().await;
        self.inner.put_multipart_opts(location, opts).await
    }

    fn list(
        &self,
        prefix: Option<&ObjPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let delay = self.delay_ms;
        let mut stream = self.inner.list(prefix);
        if delay > 0 {
            let s = async_stream::stream! {
                tokio::time::sleep(Duration::from_millis(delay)).await;
                while let Some(item) = stream.next().await {
                    yield item;
                }
            };
            Box::pin(s)
        } else {
            stream
        }
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjPath>,
    ) -> object_store::Result<ListResult> {
        self.inject_delay().await;
        self.inner.list_with_delimiter(prefix).await
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn make_batch(start: i32, n: i32) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let ids = Int32Array::from_iter_values(start..start + n);
    RecordBatch::try_new(schema, vec![Arc::new(ids)]).unwrap()
}

async fn count_rows(table: &Table) -> Result<i64> {
    let batches = table.sql("SELECT count(*) FROM t").await?;
    Ok(batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .unwrap()
        .value(0))
}

async fn read_all_ids(table: &Table) -> Result<Vec<i32>> {
    let batches = table.read_async(None, None, None).await?;
    let mut ids = Vec::new();
    for b in &batches {
        if let Some(col) = b.column_by_name("id") {
            if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
                ids.extend(arr.iter().flatten());
            }
        }
    }
    Ok(ids)
}

async fn write_batch_with_retry(
    table: &Table,
    batch: RecordBatch,
    max_retries: usize,
) -> Result<usize> {
    // A transient 503 can hit a WAL part upload inside write_async, not only
    // the manifest commit. Retry the write on the same backoff ladder; a failed
    // PUT leaves no WAL object, so the retry cannot double-append.
    let mut write_attempts = 0;
    loop {
        write_attempts += 1;
        match table.write_async(vec![batch.clone()]).await {
            Ok(()) => break,
            Err(_e) if write_attempts <= max_retries => {
                tokio::time::sleep(Duration::from_millis(10 * write_attempts as u64)).await;
            }
            Err(e) => return Err(e),
        }
    }
    let mut attempts = 0;
    loop {
        attempts += 1;
        match table.commit_async().await {
            Ok(()) => return Ok(attempts),
            Err(_e) if attempts <= max_retries => {
                tokio::time::sleep(Duration::from_millis(10 * attempts as u64)).await;
            }
            Err(e) => return Err(e),
        }
    }
}

async fn open_table(uri: &str, store: Arc<dyn ObjectStore>, wal: &Path) -> Result<Table> {
    TableBuilder::new(uri)
        .with_store(store.clone())
        .with_data_store(store)
        .with_wal_dir(wal)
        .build_async()
        .await
}

// ---------------------------------------------------------------------------
// Scenario Definition & Execution
// ---------------------------------------------------------------------------

#[tokio::test]
async fn throttled_store_round_trip() -> Result<()> {
    let inner = Arc::new(InMemory::new());
    let store = Arc::new(ThrottledStore::new(inner, 1, 0, 0));
    let tmp = tempdir()?;
    let uri = "memory://stall-roundtrip".to_string();
    let wal = tmp.path().join("wal");
    let table = open_table(&uri, store, &wal).await?;
    for i in 0..3 {
        let b = make_batch(i * 50, 50);
        write_batch_with_retry(&table, b, 5).await?;
    }
    assert_eq!(count_rows(&table).await?, 150);
    assert_eq!(read_all_ids(&table).await?.len(), 150);
    Ok(())
}

#[tokio::test]
async fn throttled_store_get_failures_never_return_wrong_rows() -> Result<()> {
    let inner = Arc::new(InMemory::new());
    let store = Arc::new(ThrottledStore::new(inner.clone(), 0, 0, 0));
    let tmp = tempdir()?;
    let uri = "memory://stall-failget".to_string();
    let wal = tmp.path().join("wal");
    let table = open_table(&uri, store, &wal).await?;
    for i in 0..3 {
        let b = make_batch(i * 50, 50);
        write_batch_with_retry(&table, b, 5).await?;
    }
    // A fresh wrapper over the same in-memory data fails every 3rd GET: the
    // read either succeeds with the exact row count or returns an error —
    // never a partial or wrong answer.
    let failing = Arc::new(ThrottledStore::new(inner, 0, 0, 3));
    let result: Result<i64> = async {
        let table2 = open_table(&uri, failing.clone(), &wal).await?;
        count_rows(&table2).await
    }
    .await;
    if let Ok(rows) = result {
        assert_eq!(rows, 150);
    }
    Ok(())
}
