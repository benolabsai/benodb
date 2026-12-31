// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use anyhow::Result;
use futures::StreamExt;
use object_store::path::Path;
use roaring::RoaringBitmap;

use super::*;

/// Process-wide ceiling on concurrent position-delete file fetches across all
/// readers and segments. Prevents concurrent multi-segment callers (such as
/// `merge` and `primary_key`) from fanning out into hundreds or thousands of
/// simultaneous object-store GET/HEAD requests when segments accumulate many
/// `del-pos-*.parquet` files.
pub(crate) const POSITION_DELETE_FETCH_CONCURRENCY: usize = 16;

pub(crate) fn position_delete_fetch_gate() -> std::sync::Arc<tokio::sync::Semaphore> {
    static GATE: std::sync::OnceLock<std::sync::Arc<tokio::sync::Semaphore>> =
        std::sync::OnceLock::new();
    GATE.get_or_init(|| {
        std::sync::Arc::new(tokio::sync::Semaphore::new(
            POSITION_DELETE_FETCH_CONCURRENCY,
        ))
    })
    .clone()
}

/// Result of fetching a single delete file, before it is merged into the
/// segment-wide bitmap. Kept as an enum so the (cheap) conversion from the
/// parsed representation to a `RoaringBitmap` can be timed separately from
/// the (async) fetch in `load_merged_deletes_inner`.
enum FileDeletes {
    /// Parsed position-delete content, keyed by data-file path. The CPU-bound
    /// filtering to the target data file is deferred to the parallel merge.
    Map(std::sync::Arc<std::collections::HashMap<String, std::collections::HashSet<i64>>>),
    /// A native roaring bitmap read directly from storage.
    Bitmap(RoaringBitmap),
}

impl HybridReader {
    pub async fn load_merged_deletes(&self) -> Result<RoaringBitmap> {
        crate::telemetry::metrics::MERGED_DELETES_CALLS_TOTAL.inc();
        let bitmap = self
            .cached_deletes
            .get_or_try_init(|| async { self.load_merged_deletes_inner().await })
            .await?;
        let t_clone = std::time::Instant::now();
        let cloned = bitmap.clone();
        crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
            .with_label_values(&["clone"])
            .observe(t_clone.elapsed().as_secs_f64());
        Ok(cloned)
    }

    /// Deduplicated view of the segment's delete files, keyed by path.
    ///
    /// The manifest can attach the same physical delete file to a data entry
    /// many times (once per manifest version / matching data entry), which
    /// makes `config.delete_files` contain thousands of duplicate paths.
    /// Merging a file more than once is pure waste (the OR is idempotent), so
    /// every consumer works from this deduplicated list.
    fn unique_delete_files(&self) -> Vec<&crate::core::manifest::DeleteFile> {
        let mut seen = std::collections::HashSet::with_capacity(self.config.delete_files.len());
        self.config
            .delete_files
            .iter()
            .filter(|d| seen.insert(d.file_path.as_str()))
            .collect()
    }

    /// Build a cache key from the delete file list. Delete files are immutable
    /// and identified by path, so the sorted list of paths + the target data
    /// file is a stable fingerprint for the merged bitmap.
    ///
    /// The previous key concatenated every delete-file path into one giant
    /// string (hundreds of KB at scale) and sorted it on every call. Instead we
    /// fold the sorted paths into a 128-bit FNV-1a hash (two 64-bit lanes with
    /// different offsets), which is O(n) and collision-negligible.
    fn merged_deletes_cache_key(&self) -> Option<String> {
        if self.config.delete_files.is_empty() {
            return None;
        }
        let target_path = if let Some(p) = &self.config.parquet_path {
            p.clone()
        } else {
            format!(
                "{}/{}.parquet",
                self.config.base_path, self.config.segment_id
            )
        };
        let mut parts: Vec<&str> = self
            .unique_delete_files()
            .iter()
            .map(|d| d.file_path.as_str())
            .collect();
        parts.sort_unstable();

        let cache_root = self.cache_root();
        let mut h1: u64 = 0xcbf29ce484222325;
        let mut h2: u64 = 0x84222325cbf29ce4;
        for b in cache_root.as_bytes() {
            h1 = (h1 ^ (*b as u64)).wrapping_mul(0x100000001b3);
            h2 = (h2 ^ (*b as u64)).wrapping_mul(0x100000001b3);
        }
        h1 = (h1 ^ 0xfe).wrapping_mul(0x100000001b3);
        h2 = (h2 ^ 0xfe).wrapping_mul(0x100000001b3);
        for part in parts {
            for b in part.as_bytes() {
                h1 = (h1 ^ (*b as u64)).wrapping_mul(0x100000001b3);
                h2 = (h2 ^ (*b as u64)).wrapping_mul(0x100000001b3);
            }
            h1 = (h1 ^ 0xff).wrapping_mul(0x100000001b3);
            h2 = (h2 ^ 0xff).wrapping_mul(0x100000001b3);
        }
        for b in target_path.as_bytes() {
            h1 = (h1 ^ (*b as u64)).wrapping_mul(0x100000001b3);
            h2 = (h2 ^ (*b as u64)).wrapping_mul(0x100000001b3);
        }
        Some(format!(
            "{}:{}:{}:{}",
            cache_root.len(),
            target_path.len(),
            h1,
            h2
        ))
    }

    async fn load_merged_deletes_inner(&self) -> Result<RoaringBitmap> {
        let t_total = std::time::Instant::now();

        let t_key = std::time::Instant::now();
        let cache_key_opt = self.merged_deletes_cache_key();
        crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
            .with_label_values(&["cache_key"])
            .observe(t_key.elapsed().as_secs_f64());

        if let Some(cache_key) = &cache_key_opt {
            let t_lookup = std::time::Instant::now();
            let cached = crate::core::cache::POSITION_DELETE_CACHE
                .get(cache_key)
                .await;
            crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
                .with_label_values(&["merged_cache_lookup"])
                .observe(t_lookup.elapsed().as_secs_f64());
            if let Some(cached) = cached {
                crate::telemetry::metrics::MERGED_DELETES_CACHE_TOTAL
                    .with_label_values(&["hit"])
                    .inc();
                // Convert HashSet<i64> → RoaringBitmap
                let t_conv = std::time::Instant::now();
                let mut bm = RoaringBitmap::new();
                for &pos in cached.iter() {
                    if pos >= 0 && pos <= u32::MAX as i64 {
                        bm.insert(pos as u32);
                    }
                }
                crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
                    .with_label_values(&["merged_cache_convert"])
                    .observe(t_conv.elapsed().as_secs_f64());
                crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
                    .with_label_values(&["total"])
                    .observe(t_total.elapsed().as_secs_f64());
                return Ok(bm);
            }
            crate::telemetry::metrics::MERGED_DELETES_CACHE_TOTAL
                .with_label_values(&["miss"])
                .inc();
        }

        let mut deleted_bitmap = RoaringBitmap::new();

        // Determine target path for Iceberg delete matching
        let target_path = if let Some(p) = &self.config.parquet_path {
            p.clone()
        } else {
            format!(
                "{}/{}.parquet",
                self.config.base_path, self.config.segment_id
            )
        };

        // Deduplicate: the manifest can attach the same physical delete file to
        // a data entry thousands of times, and merging it more than once is
        // pure waste (the OR is idempotent).
        let unique = self.unique_delete_files();
        crate::telemetry::metrics::MERGED_DELETES_FILES_TOTAL
            .with_label_values(&["unique"])
            .inc_by(unique.len() as u64);

        // Separate tasks into native deletes and iceberg position deletes for concurrent fetching
        let mut futures = Vec::new();

        let gate = position_delete_fetch_gate();

        for delete_file in unique.iter().copied() {
            if let crate::core::manifest::DeleteContent::Position = &delete_file.content {
                crate::telemetry::metrics::MERGED_DELETES_FILES_TOTAL
                    .with_label_values(&["position"])
                    .inc();
                let path_str = delete_file.file_path.clone();
                // External-table overlays carry upstream-absolute delete
                // paths, so fetch through `data_store` (rooted to resolve
                // absolute paths); it falls back to the table store for
                // native tables.
                let store = self.data_store().clone();
                let root_uri = self.root_uri.clone();
                let seg_dir = self.segment_dir_prefix();
                let gate = gate.clone();

                futures.push(async move {
                    let _permit = match gate.acquire_owned().await {
                        Ok(permit) => permit,
                        Err(_) => {
                            tracing::warn!(
                                "Position-delete fetch gate closed unexpectedly while reading {}",
                                path_str
                            );
                            return FileDeletes::Map(std::sync::Arc::new(
                                std::collections::HashMap::new(),
                            ));
                        }
                    };
                    // Relativize the delete-file URI against the table root so
                    // the object store can resolve it. Works for `file://` and
                    // remote schemes (s3://, gs://, …). External-table overlays
                    // carry upstream-absolute delete paths, so fetch through
                    // `data_store` (rooted to resolve absolute paths) with the
                    // table store as the fallback.
                    let resolved_path =
                        crate::core::segment::relativize_against(&root_uri, &path_str);

                    if resolved_path.ends_with(".parquet") || resolved_path.ends_with(".avro") {
                        let fetch_path = if !resolved_path.contains('/') && !seg_dir.is_empty() {
                            match store.head(&Path::from(resolved_path.as_str())).await {
                                Ok(_) => resolved_path.clone(),
                                Err(_) => {
                                    crate::core::segment::ensure_prefix(&seg_dir, &resolved_path)
                                }
                            }
                        } else {
                            resolved_path.clone()
                        };
                        let reader = crate::core::iceberg::PositionDeleteReader::new(store);
                        match reader.fetch_deletes_map(&fetch_path).await {
                            Ok(map) => FileDeletes::Map(map),
                            Err(e) => {
                                tracing::warn!(
                                    "Failed to read Iceberg delete file {}: {}",
                                    path_str,
                                    e
                                );
                                FileDeletes::Map(std::sync::Arc::new(
                                    std::collections::HashMap::new(),
                                ))
                            }
                        }
                    } else {
                        let mut local_bitmap = RoaringBitmap::new();
                        let path = Path::from(resolved_path.as_str());
                        let bytes_opt = match store.get(&path).await {
                            Ok(ret) => ret.bytes().await.ok(),
                            Err(_) if !resolved_path.contains('/') && !seg_dir.is_empty() => {
                                let fallback =
                                    crate::core::segment::ensure_prefix(&seg_dir, &resolved_path);
                                match store.get(&Path::from(fallback.as_str())).await {
                                    Ok(ret) => ret.bytes().await.ok(),
                                    Err(_) => None,
                                }
                            }
                            Err(_) => None,
                        };
                        if let Some(bytes) = bytes_opt {
                            crate::telemetry::metrics::IO_BYTES_READ_TOTAL
                                .inc_by(bytes.len() as u64);
                            if let Ok(bm) = RoaringBitmap::deserialize_from(&bytes[..]) {
                                local_bitmap |= bm;
                            }
                        }
                        FileDeletes::Bitmap(local_bitmap)
                    }
                });
            }
        }

        // Fetch Position deletes bounded by the process-wide semaphore so
        // multi-segment callers cannot saturate object-store I/O pools.
        let t_join = std::time::Instant::now();
        let results: Vec<FileDeletes> = futures::stream::iter(futures)
            .buffer_unordered(POSITION_DELETE_FETCH_CONCURRENCY)
            .collect()
            .await;
        crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
            .with_label_values(&["position_join_all"])
            .observe(t_join.elapsed().as_secs_f64());

        // Convert the parsed representations to bitmaps. NOTE: this is kept
        // sequential on purpose — measurement showed the CPU-bound filter +
        // bitmap construction is a tiny fraction of the merge cost, and
        // offloading it to `spawn_blocking` + rayon cost more in scheduling
        // overhead than it saved (see plans/production_readiness_plan.md).
        let t_conv = std::time::Instant::now();
        let mut maps = Vec::new();
        let mut native_bitmaps = Vec::new();
        for r in results {
            match r {
                FileDeletes::Map(m) => maps.push(m),
                FileDeletes::Bitmap(bm) => native_bitmaps.push(bm),
            }
        }

        let target_rel = crate::core::segment::relativize_against(&self.root_uri, &target_path);
        let mut merged_from_maps = RoaringBitmap::new();
        for m in &maps {
            merged_from_maps |=
                crate::core::iceberg::PositionDeleteReader::filter_map_to_bitmap(m, &target_rel);
        }
        crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
            .with_label_values(&["position_convert"])
            .observe(t_conv.elapsed().as_secs_f64());

        let t_merge = std::time::Instant::now();
        deleted_bitmap |= merged_from_maps;
        for bm in native_bitmaps {
            deleted_bitmap |= bm;
        }
        crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
            .with_label_values(&["position_merge"])
            .observe(t_merge.elapsed().as_secs_f64());

        // Process deletion vectors (Puffin) sequentially as they are fewer
        let t_dv = std::time::Instant::now();
        for delete_file in unique.iter().copied() {
            if let crate::core::manifest::DeleteContent::DeletionVector {
                puffin_file_path,
                referenced_data_file,
                content_offset,
                content_size_in_bytes,
            } = &delete_file.content
            {
                if let Some(ref_file) = referenced_data_file {
                    let ref_rel =
                        crate::core::segment::relativize_against(&self.root_uri, ref_file);
                    if ref_rel != target_rel {
                        continue;
                    }
                }
                crate::telemetry::metrics::MERGED_DELETES_FILES_TOTAL
                    .with_label_values(&["deletion_vector"])
                    .inc();
                let rel_dv =
                    crate::core::segment::relativize_against(&self.root_uri, puffin_file_path);
                let primary_path = Path::from(rel_dv.as_str());
                let range =
                    (*content_offset as u64)..((*content_offset + *content_size_in_bytes) as u64);
                // Same store choice as the position-delete fetch: external
                // overlays need `data_store` to resolve upstream paths.
                let dv_store = self.data_store().clone();
                let range_res = match dv_store.get_range(&primary_path, range.clone()).await {
                    Ok(bytes) => Ok(bytes),
                    Err(first_err) if !rel_dv.contains('/') => {
                        let fallback_dv = self.resolve_index_path(puffin_file_path);
                        if fallback_dv != rel_dv {
                            dv_store
                                .get_range(&Path::from(fallback_dv.as_str()), range)
                                .await
                        } else {
                            Err(first_err)
                        }
                    }
                    Err(e) => Err(e),
                };
                match range_res {
                    Ok(bytes) => {
                        crate::telemetry::metrics::IO_BYTES_READ_TOTAL.inc_by(bytes.len() as u64);
                        match crate::core::puffin::read_deletion_vector_from_bytes(&bytes) {
                            Ok(dv_bitmap) => {
                                deleted_bitmap |= dv_bitmap;
                            }
                            Err(puffin_err) => {
                                // Delta Lake deletion vectors are raw portable
                                // Roaring bitmaps in `.bin` sidecars with no
                                // Puffin framing. Fall back to a direct
                                // deserialization so Delta DVs apply without a
                                // second fetch.
                                match RoaringBitmap::deserialize_from(&bytes[..]) {
                                    Ok(bm) => {
                                        deleted_bitmap |= bm;
                                    }
                                    Err(raw_err) => {
                                        tracing::warn!(
                                            "Failed to deserialize deletion vector from {}: \
                                             puffin: {}; raw roaring: {}",
                                            puffin_file_path,
                                            puffin_err,
                                            raw_err
                                        );
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Failed to read deletion vector from Puffin file {}: {}",
                            puffin_file_path,
                            e
                        );
                    }
                }
            }
        }
        crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
            .with_label_values(&["deletion_vector"])
            .observe(t_dv.elapsed().as_secs_f64());

        // Store the merged result in the global cache so other HybridReader
        // instances for the same segment + delete-file set get an instant hit.
        if let Some(cache_key) = cache_key_opt {
            let t_insert = std::time::Instant::now();
            let as_set: std::collections::HashSet<i64> =
                deleted_bitmap.iter().map(|v| v as i64).collect();
            crate::core::cache::POSITION_DELETE_CACHE
                .insert(cache_key, std::sync::Arc::new(as_set))
                .await;
            crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
                .with_label_values(&["merged_cache_insert"])
                .observe(t_insert.elapsed().as_secs_f64());
        }

        crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
            .with_label_values(&["total"])
            .observe(t_total.elapsed().as_secs_f64());

        Ok(deleted_bitmap)
    }

    pub(crate) async fn load_equality_deletes(&self) -> Result<Vec<EqualityDelete>> {
        let t_eq = std::time::Instant::now();
        let unique = self.unique_delete_files();

        // Fast path: no equality delete files at all — skip the cache and the
        // per-file reads entirely (this is the common case).
        let has_equality = unique.iter().any(|d| {
            matches!(
                &d.content,
                crate::core::manifest::DeleteContent::Equality { .. }
            )
        });
        if !has_equality {
            crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
                .with_label_values(&["equality"])
                .observe(t_eq.elapsed().as_secs_f64());
            return Ok(Vec::new());
        }

        // Equality deletes depend only on the delete-file set, so cache the
        // parsed values (same key as the merged position-delete cache). This
        // is called on every segment read; without the cache it re-reads and
        // re-parses every equality delete file each time.
        let cache_key_opt = self.merged_deletes_cache_key();
        if let Some(cache_key) = &cache_key_opt
            && let Some(cached) = crate::core::cache::EQUALITY_DELETE_CACHE
                .get(cache_key)
                .await
        {
            crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
                .with_label_values(&["equality"])
                .observe(t_eq.elapsed().as_secs_f64());
            return Ok(cached.as_ref().clone());
        }

        let mut results = Vec::new();

        for delete_file in unique.iter().copied() {
            if let crate::core::manifest::DeleteContent::Equality { equality_ids } =
                &delete_file.content
            {
                let path_str = delete_file.file_path.as_str();

                // Relativize path against table root (handles file://, s3://, etc.)
                let resolved_path =
                    crate::core::segment::relativize_against(&self.root_uri, path_str);

                // Use provided schema or return error
                let schema = if let Some(s) = &self.iceberg_schema {
                    s.clone()
                } else {
                    return Err(anyhow::anyhow!(
                        "Cannot apply equality deletes (ID based) without table schema in HybridReader"
                    ));
                };

                let iceberg_reader =
                    crate::core::iceberg::EqualityDeleteReader::new(self.store.clone());
                match iceberg_reader
                    .read_equality_deletes(&resolved_path, equality_ids, &schema)
                    .await
                {
                    Ok(batches) => {
                        // Iceberg equality deletes may declare multiple field
                        // ids; the delete file's columns follow `equality_ids`
                        // order. Collect one concatenated array per key column
                        // so the mask applies the tuple match (all columns AND).
                        let mut key_columns: Vec<(String, arrow::array::ArrayRef)> = Vec::new();
                        let mut resolved_all = true;
                        for (position, field_id) in equality_ids.iter().enumerate() {
                            let Some(field) = schema.fields.iter().find(|f| f.id == *field_id)
                            else {
                                tracing::warn!(
                                    "Equality delete references unknown field id {}; skipping file",
                                    field_id
                                );
                                resolved_all = false;
                                break;
                            };
                            let mut arrays = Vec::new();
                            for batch in &batches {
                                if position >= batch.num_columns() {
                                    resolved_all = false;
                                    break;
                                }
                                arrays.push(batch.column(position).clone());
                            }
                            if !resolved_all || arrays.is_empty() {
                                resolved_all = false;
                                break;
                            }
                            let array_refs: Vec<&dyn arrow::array::Array> =
                                arrays.iter().map(|a| a.as_ref()).collect();
                            match arrow::compute::concat(&array_refs) {
                                Ok(combined) => key_columns.push((field.name.clone(), combined)),
                                Err(e) => {
                                    tracing::warn!(
                                        "Failed to concat equality delete values: {}",
                                        e
                                    );
                                    resolved_all = false;
                                    break;
                                }
                            }
                        }
                        if resolved_all && !key_columns.is_empty() {
                            let (columns, values): (Vec<_>, Vec<_>) =
                                key_columns.into_iter().unzip();
                            results.push(EqualityDelete { columns, values });
                        }
                    }
                    Err(e) => {
                        return Err(anyhow::anyhow!(
                            "Failed to read equality delete file {}: {}",
                            resolved_path,
                            e
                        ));
                    }
                }
            }
        }
        if let Some(cache_key) = cache_key_opt {
            crate::core::cache::EQUALITY_DELETE_CACHE
                .insert(cache_key, std::sync::Arc::new(results.clone()))
                .await;
        }

        crate::telemetry::metrics::MERGED_DELETES_PHASE_SECONDS
            .with_label_values(&["equality"])
            .observe(t_eq.elapsed().as_secs_f64());
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug, Default)]
    struct ConcurrencyTrackingStore {
        inner: InMemory,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
    }

    impl std::fmt::Display for ConcurrencyTrackingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ConcurrencyTrackingStore")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for ConcurrencyTrackingStore {
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(active, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            let res = self.inner.get_opts(location, options).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            res
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
    }

    #[tokio::test]
    async fn load_merged_deletes_respects_process_wide_concurrency_cap() {
        let store = std::sync::Arc::new(ConcurrencyTrackingStore::default());
        let root_uri = format!("memory:///delete_gate_{}", uuid::Uuid::new_v4());
        let num_readers = 4usize;
        let files_per_reader = 12usize;
        let mut readers = Vec::with_capacity(num_readers);

        for r in 0..num_readers {
            let mut delete_files = Vec::with_capacity(files_per_reader);
            for f in 0..files_per_reader {
                let row_id = (r * files_per_reader + f) as u32;
                let mut bm = RoaringBitmap::new();
                bm.insert(row_id);
                let mut bytes = Vec::new();
                bm.serialize_into(&mut bytes).unwrap();
                let rel_path = format!("del_{r}_{f}.roaring");
                store
                    .put(&Path::from(rel_path.as_str()), bytes.into())
                    .await
                    .unwrap();
                delete_files.push(crate::core::manifest::DeleteFile {
                    file_path: rel_path,
                    content: crate::core::manifest::DeleteContent::Position,
                    record_count: 1,
                    file_size_bytes: 0,
                    partition_values: std::collections::HashMap::new(),
                    sequence_number: None,
                });
            }
            let cfg = SegmentConfig::new("", &format!("seg_{r}"))
                .with_parquet_path(format!("seg_{r}.parquet"))
                .with_delete_files(delete_files);
            readers.push(HybridReader::new(cfg, store.clone(), &root_uri));
        }

        let results =
            futures::future::join_all(readers.iter().map(|r| r.load_merged_deletes())).await;

        let max_seen = store.max_in_flight.load(Ordering::SeqCst);
        assert!(
            max_seen <= POSITION_DELETE_FETCH_CONCURRENCY,
            "concurrent delete fetches ({max_seen}) exceeded gate limit ({POSITION_DELETE_FETCH_CONCURRENCY})"
        );
        for (r, res) in results.into_iter().enumerate() {
            let bm = res.unwrap();
            assert_eq!(bm.len() as usize, files_per_reader);
            for f in 0..files_per_reader {
                assert!(bm.contains((r * files_per_reader + f) as u32));
            }
        }
    }
}
