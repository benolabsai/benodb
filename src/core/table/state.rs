// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use crate::SegmentConfig;
use crate::core::index::memory::InMemoryVectorIndex;
use crate::core::query::QueryConfig;
/// Table state management: indexing state, catalog identity, and configuration accessors.
///
/// Contains:
/// - `TableIndexState` / `TableCatalogState` structs
/// - `ColumnIndexConfig` / `LabelPattern` types
/// - State accessor/mutator methods on `Table`
use anyhow::Result;
use arrow::datatypes::SchemaRef;
use object_store::ObjectStore;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::runtime::Runtime;

use super::Table;

// ---------------------------------------------------------------------------
// Public type definitions (re-exported from mod.rs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ColumnIndexConfig {
    pub device: Option<String>,
    pub tokenizer: Option<String>,
    pub enabled: bool,
    pub algorithms: Vec<crate::core::manifest::IndexAlgorithm>,
}

/// Strategy for labeling unnamed or numerically named columns during first write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum LabelPattern {
    /// Excel style: A, B, C... AA, AB... (Default for premium UX)
    #[default]
    ExcelAlpha,
    /// Polars style: column_1, column_2...
    Polars,
    /// Pandas style: 0, 1, 2...
    Pandas,
}

/// Indexing state and configuration for a Table
#[derive(Clone)]
pub(crate) struct TableIndexState {
    pub index_all: bool,
    pub index_columns: Arc<parking_lot::RwLock<Vec<String>>>,
    pub index_configs: Arc<parking_lot::RwLock<HashMap<String, ColumnIndexConfig>>>,
    pub default_device: Arc<parking_lot::RwLock<Option<String>>>,
    pub memory_index: Arc<parking_lot::RwLock<Option<InMemoryVectorIndex>>>,
    pub vector_routers:
        Arc<parking_lot::RwLock<HashMap<String, Arc<crate::core::index::TableVectorRouter>>>>,
    /// Table-level, cluster-keyed vector indexes, keyed by column.
    ///
    /// Populated lazily by `ensure_cluster_index`; cleared whenever a rebuild or
    /// a data commit invalidates the artifact.
    pub cluster_indexes:
        Arc<parking_lot::RwLock<HashMap<String, Arc<crate::core::index::ClusterIndex>>>>,
    /// Table-level centroids for the next per-segment rebuild, keyed by column.
    ///
    /// Set by `rebuild_indexes_with_global_centroids` and consumed by the
    /// backfill path so every segment in one pass assigns against the same
    /// centroid set. Empty for ordinary builds.
    pub global_centroids: Arc<parking_lot::RwLock<HashMap<String, Vec<Vec<f32>>>>>,
    /// Newest manifest version at which every segment present had index
    /// artifacts. Used to publish `bdb_index_lag_versions`.
    pub indexed_through_version: Arc<std::sync::atomic::AtomicU64>,
    /// Bulk-load mode (#167): while set, writes/staged writes/ingest skip
    /// building index artifacts for the appended segments. The end of the load
    /// calls `build_deferred_indexes_async` to build them in one pass.
    pub defer_indexes: Arc<std::sync::atomic::AtomicBool>,
    /// Per-table override for automatic cluster index builds on commit:
    /// `0` = unset (fall back to `BDB_AUTO_CLUSTER_INDEX`, default off),
    /// `1` = explicitly disabled, `2` = explicitly enabled.
    pub auto_cluster_index: Arc<std::sync::atomic::AtomicU8>,
    /// Row threshold at which automatic cluster index builds kick in.
    pub auto_cluster_min_rows: Arc<std::sync::atomic::AtomicU64>,
    /// Optional per-table Parquet data page size override (`0` = default 32 KiB).
    pub parquet_page_bytes: Arc<std::sync::atomic::AtomicUsize>,
    /// Optional per-table Parquet max row-group row count override (`0` = default 1,048,576).
    pub parquet_row_group_rows: Arc<std::sync::atomic::AtomicUsize>,
    /// Optional per-table ClusterIndex Moka cache budget override in KiB (`0` = `BDB_CACHE_GB / 4`).
    pub cluster_cache_kib: Arc<std::sync::atomic::AtomicU64>,
    /// Packed [`crate::core::index::cluster_index::ClusterSearchOptions`] bitfield.
    pub cluster_search_options: Arc<std::sync::atomic::AtomicU8>,
}

/// Catalog identity and synchronization state for a Table
#[derive(Clone)]
pub(crate) struct TableCatalogState {
    pub catalog: Option<Arc<dyn crate::core::catalog::Catalog>>,
    pub namespace: Option<String>,
    pub table_name: Option<String>,
}

/// Shared Tokio runtime for tables constructed asynchronously.
///
/// Async construction ([`Table::new_async`]) deliberately does not create a
/// runtime because it is already running inside one, but the synchronous
/// compatibility APIs still need somewhere to drive their futures. They share
/// this process-wide multi-thread runtime instead of panicking on a missing
/// runtime. Construction can only fail when the OS refuses threads or event
/// sources — an unrecoverable process-startup condition allowlisted in
/// `docs/NO_PANIC_POLICY.md`, like `Metrics::new`.
#[allow(clippy::expect_used)]
fn shared_fallback_runtime() -> Arc<Runtime> {
    static SHARED: std::sync::OnceLock<Arc<Runtime>> = std::sync::OnceLock::new();
    SHARED
        .get_or_init(|| {
            Arc::new(
                tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .thread_name("benodb-fallback-rt")
                    .build()
                    .expect("failed to build the process fallback Tokio runtime"),
            )
        })
        .clone()
}

// ---------------------------------------------------------------------------
// impl Table — state accessors / mutators
// ---------------------------------------------------------------------------

impl Table {
    /// Publish the index-freshness gauges from a manifest snapshot.
    ///
    /// `bdb_index_unindexed_segments` is the number of active segments carrying
    /// no index artifacts at all. `bdb_index_lag_versions` is how many manifest
    /// versions have landed since the newest fully-indexed version; it is zero
    /// when every segment is indexed.
    pub(crate) fn observe_index_freshness_for_manifest(
        &self,
        manifest: &crate::core::manifest::Manifest,
        entries: &[crate::core::manifest::ManifestEntry],
        manifest_version: u64,
    ) {
        let current_segments = super::preload::bare_segment_ids(entries);
        let covered_segments: std::collections::HashSet<&str> = manifest
            .table_indexes
            .iter()
            .filter(|tidx| tidx.is_valid_base_for(&current_segments))
            .flat_map(|tidx| tidx.source_segments.iter().map(String::as_str))
            .collect();

        let unindexed = entries
            .iter()
            .zip(current_segments.iter())
            .filter(|(e, seg)| e.index_files.is_empty() && !covered_segments.contains(seg.as_str()))
            .count();
        crate::telemetry::metrics::INDEX_UNINDEXED_SEGMENTS_GAUGE.set(unindexed as i64);

        let lag = if unindexed == 0 {
            0
        } else {
            let indexed_through = self
                .indexing
                .indexed_through_version
                .load(std::sync::atomic::Ordering::Relaxed);
            manifest_version.saturating_sub(indexed_through)
        };
        crate::telemetry::metrics::INDEX_LAG_VERSIONS_GAUGE.set(lag as i64);
    }

    /// Record that every segment present at `version` has index artifacts.
    pub(crate) fn mark_indexes_current(&self, version: u64) {
        self.indexing
            .indexed_through_version
            .fetch_max(version, std::sync::atomic::Ordering::Relaxed);
    }

    /// Get the current SegmentConfig derived from the table's state.
    pub fn get_config(&self) -> SegmentConfig {
        SegmentConfig::new(&self.uri, "")
            .with_index_all(self.indexing.index_all)
            .with_columns_to_index(self.indexing.index_columns.read().clone())
            .with_parquet_page_bytes(self.get_parquet_page_bytes())
            .with_parquet_row_group_rows(self.get_parquet_row_group_rows())
    }

    pub fn set_index_all(&mut self, enabled: bool) {
        self.indexing.index_all = enabled;
    }

    pub fn get_index_all(&self) -> bool {
        self.indexing.index_all
    }

    /// Bulk-load mode (#167): while enabled, the write paths skip building
    /// index artifacts for the appended segments (they are attached by
    /// [`Table::build_deferred_indexes_async`] at the end of the load).
    ///
    /// Cost: indexed writes pay one index build (and its follow-up manifest
    /// commit) per commit; deferred writes pay a single `backfill_indexes`
    /// pass at the end, which re-reads each segment from Parquet. Deferring
    /// therefore wins when a load is many small commits (one index build per
    /// commit), and is roughly neutral for a handful of large writes.
    ///
    /// `Relaxed` is sufficient: a user-facing mode toggle, not a
    /// synchronization primitive (same rationale as `set_autocommit`).
    pub fn set_defer_indexes(&self, defer: bool) {
        self.indexing
            .defer_indexes
            .store(defer, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether index builds are deferred (see [`Table::set_defer_indexes`]).
    pub fn get_defer_indexes(&self) -> bool {
        self.indexing
            .defer_indexes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Enable or disable automatic table-level cluster index builds on commit
    /// for this table. Overrides the process-wide `BDB_AUTO_CLUSTER_INDEX` env
    /// var (which defaults to **off**).
    pub fn set_auto_cluster_index(&self, enabled: bool) {
        self.indexing.auto_cluster_index.store(
            if enabled { 2 } else { 1 },
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Whether automatic table-level cluster index builds are enabled for this
    /// table (checks the per-table override first, then `BDB_AUTO_CLUSTER_INDEX`,
    /// defaulting to **off**).
    pub fn get_auto_cluster_index(&self) -> bool {
        match self
            .indexing
            .auto_cluster_index
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            2 => true,
            1 => false,
            _ => crate::core::config::auto_cluster_index_enabled(),
        }
    }

    /// Override the row threshold at which automatic cluster index builds kick in.
    pub fn set_auto_cluster_min_rows(&self, min_rows: u64) {
        self.indexing
            .auto_cluster_min_rows
            .store(min_rows.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    /// Row threshold at which automatic cluster index builds kick in.
    pub fn get_auto_cluster_min_rows(&self) -> u64 {
        self.indexing
            .auto_cluster_min_rows
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Override Parquet data page size (bytes, values `< 1024` ignored) and/or
    /// max row-group row count (`0` ignored) for subsequent segment writes.
    /// Pass `None` for either field to reset to the engine default.
    pub fn set_parquet_layout(&self, page_bytes: Option<usize>, row_group_rows: Option<usize>) {
        self.indexing.parquet_page_bytes.store(
            page_bytes.filter(|&b| b >= 1024).unwrap_or(0),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.indexing.parquet_row_group_rows.store(
            row_group_rows.unwrap_or(0),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn get_parquet_page_bytes(&self) -> Option<usize> {
        let v = self
            .indexing
            .parquet_page_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        (v >= 1024).then_some(v)
    }

    pub fn get_parquet_row_group_rows(&self) -> Option<usize> {
        let v = self
            .indexing
            .parquet_row_group_rows
            .load(std::sync::atomic::Ordering::Relaxed);
        (v > 0).then_some(v)
    }

    /// Override the deserialized ClusterIndex Moka cache capacity (in KiB).
    /// Passing `None` or `0` restores the default (`BDB_CACHE_GB / 4`).
    /// Drops already-cached ClusterIndex handles so the next search reloads
    /// with the new capacity.
    pub fn set_cluster_cache_kib(&self, kib: Option<u64>) {
        self.indexing
            .cluster_cache_kib
            .store(kib.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
        self.indexing.cluster_indexes.write().clear();
    }

    pub fn get_cluster_cache_kib(&self) -> Option<u64> {
        let v = self
            .indexing
            .cluster_cache_kib
            .load(std::sync::atomic::Ordering::Relaxed);
        (v > 0).then_some(v)
    }

    /// Configure default ClusterIndex search/ablation knobs for this table
    /// (zero-lock atomic load on the hot path).
    pub fn set_cluster_search_options(
        &self,
        options: crate::core::index::cluster_index::ClusterSearchOptions,
    ) {
        self.indexing
            .cluster_search_options
            .store(options.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn get_cluster_search_options(
        &self,
    ) -> crate::core::index::cluster_index::ClusterSearchOptions {
        crate::core::index::cluster_index::ClusterSearchOptions::from_bits(
            self.indexing
                .cluster_search_options
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    pub fn set_autocommit(&self, enabled: bool) {
        // `Relaxed` is intentional: `autocommit` is a user-facing mode toggle,
        // not a synchronization primitive. It guards no other memory, and the
        // write path reads it once per operation, so plain atomicity is all
        // that is required — no acquire/release ordering.
        self.autocommit
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn get_autocommit(&self) -> bool {
        // See `set_autocommit`: `Relaxed` is sufficient — a best-effort mode
        // switch, not a happens-before edge.
        self.autocommit.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Set the write-buffer spillover threshold in bytes. `0` restores the
    /// default resolution (the cache budget).
    /// `Relaxed` ordering matches `set_autocommit`: a user-facing knob read
    /// once per insert, not a synchronization primitive.
    pub fn set_write_buffer_bytes(&self, max_bytes: u64) {
        self.write_buffer_max_bytes
            .store(max_bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// The configured write-buffer spillover threshold in bytes (`0` =
    /// resolve the cache budget on each check).
    pub fn get_write_buffer_max_bytes(&self) -> u64 {
        self.write_buffer_max_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Check if the table currently has an active in-memory vector index.
    pub fn has_memory_index(&self) -> bool {
        let pc_guard = self.commit_buffer.pending_commit.lock();
        if let Some(pc) = pc_guard.as_ref()
            && pc.phase == super::CommitPhase::Staging
            && pc.frozen_memory_index.is_some()
        {
            return true;
        }
        self.indexing.memory_index.read().is_some()
    }

    /// Get the number of rows currently in the write buffer (not yet flushed).
    pub fn write_buffer_row_count(&self) -> usize {
        let pc_guard = self.commit_buffer.pending_commit.lock();
        let pending = self.commit_buffer.pending_writes.read();
        let staging_rows: usize = pc_guard
            .as_ref()
            .filter(|pc| pc.phase == super::CommitPhase::Staging)
            .map(|pc| pc.batches.iter().map(|b| b.num_rows()).sum())
            .unwrap_or(0);
        let pending_rows: usize = pending.iter().map(|p| p.batch.num_rows()).sum();
        staging_rows + pending_rows
    }

    /// Get the list of currently indexed column names.
    pub fn get_index_columns(&self) -> Vec<String> {
        self.indexing.index_columns.read().clone()
    }

    pub fn set_default_device(&mut self, device: Option<String>) {
        let mut d = self.indexing.default_device.write();
        *d = device;
    }

    pub fn get_default_device(&self) -> Option<String> {
        self.indexing.default_device.read().clone()
    }

    pub fn remove_index_columns(&mut self, columns: Vec<String>) {
        let mut index_cols = self.indexing.index_columns.write();
        index_cols.retain(|c| !columns.contains(c));
    }

    pub fn remove_all_index_columns(&mut self) {
        let mut index_cols = self.indexing.index_columns.write();
        index_cols.clear();
        self.indexing.index_all = false;
    }

    pub fn object_store(&self) -> Arc<dyn ObjectStore> {
        self.store.clone()
    }

    pub fn table_uri(&self) -> &str {
        &self.uri
    }

    pub fn query_config(&self) -> &QueryConfig {
        &self.query_config
    }

    /// The Tokio runtime backing this table's synchronous APIs.
    ///
    /// `rt` is set by every public constructor; the `expect` below is the one
    /// documented structural invariant kept in NO_PANIC_POLICY.md. Returning
    /// The Tokio runtime backing synchronous compatibility APIs.
    ///
    /// Tables constructed with [`Table::new`] own a runtime. Tables constructed
    /// asynchronously ([`Table::new_async`]) do not, and previously panicked
    /// here — a user-reachable panic on a supported construction path. They now
    /// fall back to a shared process runtime, so a synchronous call on an async
    /// table works instead of aborting.
    pub fn runtime(&self) -> Arc<Runtime> {
        match &self.rt {
            Some(rt) => rt.clone(),
            None => shared_fallback_runtime(),
        }
    }

    /// Run a future to completion for a synchronous table API.
    ///
    /// Uses the table's runtime when present. Async-constructed tables
    /// ([`Table::new_async`]) have no runtime, so a temporary current-thread
    /// runtime is created. Callers must not already be inside a Tokio runtime —
    /// the synchronous merge/delete APIs are driven from `spawn_blocking`.
    pub(crate) fn block_on_io<F: std::future::Future>(&self, fut: F) -> Result<F::Output> {
        Ok(self.runtime().block_on(fut))
    }

    pub fn arrow_schema(&self) -> SchemaRef {
        self.schema_state.schema.read().clone()
    }

    /// A manifest manager bound to the version this handle reads.
    ///
    /// Every read path builds its manager here, so a pinned handle resolves
    /// the pinned version in the segment loads and index lookups as well as
    /// in [`Table::manifest`].
    pub(crate) fn manifest_manager(&self) -> crate::core::manifest::ManifestManager {
        crate::core::manifest::ManifestManager::new(self.store.clone(), "", &self.uri)
            .with_pinned_version(self.pinned_version())
    }

    pub async fn manifest(&self) -> Result<crate::core::manifest::Manifest> {
        // A pinned handle answers from the version it was pinned to, which is
        // what makes the index follow the data through time travel: the
        // artifact set lives in `table_indexes` and in each segment's
        // `index_files`, both carried by that version.
        let (manifest, _) = self.manifest_manager().load_latest().await?;
        Ok(manifest)
    }

    /// Pin this handle to a historical manifest version for reads.
    ///
    /// Every subsequent read resolves that version, including its index
    /// artifacts. Writes are refused while the handle is pinned. The version is
    /// verified to exist before the pin takes effect, so a typo fails here
    /// rather than at the first query.
    pub async fn at_version(&self, version: u64) -> Result<()> {
        let _ = self.manifest_at_version(version).await?;
        *self.pinned_version.write() = Some(version);
        Ok(())
    }

    /// A read-only handle on the same table pinned to `version` without
    /// moving this handle's own pin (#153).
    ///
    /// `Table::clone` shares the pin (`Arc`), so the SQL `AS OF` rewrite takes
    /// a clone with a fresh pin slot and pins that: other queries keep reading
    /// the head.
    pub async fn at_version_owned(&self, version: u64) -> Result<Table> {
        let mut handle = self.clone();
        handle.pinned_version = Arc::new(parking_lot::RwLock::new(None));
        handle.at_version(version).await?;
        Ok(handle)
    }

    /// The version this handle is pinned to, if any.
    pub fn pinned_version(&self) -> Option<u64> {
        *self.pinned_version.read()
    }

    /// Return the handle to the head.
    pub fn unpin(&self) {
        *self.pinned_version.write() = None;
    }

    /// Error unless the handle is unpinned and writable, used by every write
    /// path. Detached overlays read an upstream table BenoDB does not own, so
    /// they are permanently write-blocked.
    pub fn ensure_writable(&self) -> Result<()> {
        if self.read_only.load(std::sync::atomic::Ordering::Relaxed) {
            anyhow::bail!(
                "table is mounted read-only (detached overlay over an external table); writes are not permitted"
            );
        }
        if let Some(version) = self.pinned_version() {
            anyhow::bail!(
                "table handle is pinned to version {} for reads; call unpin() before writing",
                version
            );
        }
        Ok(())
    }

    /// MVCC snapshot version: the latest committed manifest version.
    ///
    /// Every commit is a monotonically increasing `v{N}.json` written with
    /// `PutMode::Create`, so this value is a stable snapshot identifier. A
    /// reader can pin it and later read exactly that snapshot via
    /// [`Table::manifest_at_version`].
    pub async fn snapshot_version(&self) -> Result<u64> {
        let (_, version) = self.manifest_manager().load_latest_direct().await?;
        Ok(version)
    }

    /// Load a specific historical snapshot (MVCC read).
    ///
    /// Returns the manifest for `version`, or an error if that version does not
    /// exist. This is the read half of MVCC: a long-running reader can hold a
    /// version and observe a consistent view even while writers commit newer
    /// versions.
    pub async fn manifest_at_version(
        &self,
        version: u64,
    ) -> Result<crate::core::manifest::Manifest> {
        crate::core::manifest::ManifestManager::new(self.store.clone(), "", &self.uri)
            .load_version(version)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_runtime_is_shared_and_usable() {
        // Async-constructed tables have no owned runtime. `runtime()` must hand
        // them a working shared runtime instead of panicking, and must reuse one
        // process-wide instance rather than leaking a runtime per call.
        let a = shared_fallback_runtime();
        let b = shared_fallback_runtime();
        assert!(
            Arc::ptr_eq(&a, &b),
            "the fallback runtime must be created once per process"
        );
        assert_eq!(a.block_on(async { 7u8 }), 7);
    }
}
