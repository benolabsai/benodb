// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Shared test helpers: a throttled / fault-injecting object-store wrapper.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::path::Path as ObjPath;
use object_store::{
    GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

#[derive(Debug)]
pub struct ThrottledStore {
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
    pub fn new(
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
