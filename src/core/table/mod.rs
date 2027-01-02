// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

/// Core Table API - High-level interface for BenoDB tables
///
/// This module provides the main Table abstraction that encapsulates:
/// - Query execution (with filters, vector search)
/// - Write operations
/// - Delete operations
/// - Merge-on-read & Merge-on-write
/// - Compaction & maintenance
/// - External catalog integration
///
/// Language bindings (Python, Java, etc.) are thin wrappers around this core API.
use anyhow::Result;
use arrow::record_batch::RecordBatch;
use object_store::ObjectStore;
use std::sync::Arc;
use tokio::runtime::Runtime;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing;

pub mod builder;
pub use builder::TableBuilder;
pub mod catalog;
pub mod coordinator;
pub mod detached;
pub use coordinator::{ClaimOutcome, Lease, ObjectStoreCoordinator, WorkCoordinator, WorkUnit};
pub use detached::DetachedOverlayCatalog;
pub mod fluent;
pub use fluent::TableQuery;
pub mod erasure;
pub use erasure::ErasureReport;
pub mod graph;
pub use graph::GraphNeighborhoodOptions;
pub mod graph_metadata;
pub use graph_metadata::{GraphMetadata, TableType};
pub mod index_config;
pub mod ingest;
pub use ingest::{IngestOptions, IngestReport};
pub mod commit_group;
pub mod maintenance;
pub use maintenance::{IndexCompactionStats, RepairReport};
pub mod merge;
pub use merge::MergeMode;
pub mod preload;
pub mod properties;
pub use preload::{PreloadOptions, PreloadStats};
pub use properties::{
    EMBEDDING_DIM_PROP, EMBEDDING_ENDPOINT_PROP, EMBEDDING_MODEL_PROP, EMBEDDING_PROVIDER_PROP,
    EMBEDDING_QUERY_PREFIX_PROP,
};
pub mod primary_key;
pub mod read;
pub mod schema;
pub mod state;
pub use state::{ColumnIndexConfig, LabelPattern};
pub(crate) use state::{TableCatalogState, TableIndexState};
pub mod stats;
pub use stats::{DataFileInfo, IndexCoverage, Split, TableStatistics};
pub mod subscribe;
pub use subscribe::{Subscription, TableEvent};
pub mod stage;
pub mod write;

#[cfg(feature = "candle")]
pub mod candle;
#[cfg(feature = "torch")]
pub mod torch;

#[cfg(test)]
mod tests;

pub use crate::core::planner::VectorSearchParams;

use crate::SegmentConfig;
use crate::core::manifest::{
    ManifestManager, NullOrder, PartitionSpec, SortDirection, SortField, SortOrder,
};
use crate::core::metadata::TableMetadata;
use crate::core::query::QueryConfig;
use crate::core::reader::HybridReader;
use crate::core::storage::create_object_store;
use crate::core::wal::WriteAheadLog;
use arrow::datatypes::{Schema, SchemaRef};

/// Live tables' background-task queues, drained at process exit so a running
/// index build (which may be using the GPU) does not fault during runtime
/// teardown. Stores `Weak` references so a dropped table leaves no entry.
static LIVE_BACKGROUND_TASKS: std::sync::LazyLock<
    parking_lot::Mutex<Vec<std::sync::Weak<tokio::sync::Mutex<Vec<JoinHandle<()>>>>>>,
> = std::sync::LazyLock::new(|| parking_lot::Mutex::new(Vec::new()));

type DaemonRegistryEntry = (
    std::sync::Weak<tokio::sync::watch::Sender<bool>>,
    std::sync::Weak<parking_lot::Mutex<Vec<JoinHandle<()>>>>,
);

static LIVE_DAEMON_TASKS: std::sync::LazyLock<parking_lot::Mutex<Vec<DaemonRegistryEntry>>> =
    std::sync::LazyLock::new(|| parking_lot::Mutex::new(Vec::new()));

/// Drops when the final user [`Table`] handle goes away, waking all long-lived
/// table daemons immediately without waiting for periodic intervals.
///
/// This is a lifecycle mechanism, not a handle: it is constructed only by
/// [`Table::clone`]/[`TableBuilder`] bookkeeping, has no public constructor, and
/// must not be held by a caller (holding it would pin the daemons alive). It is
/// public because the daemon-exit contract is part of the documented behaviour
/// of [`Table::shutdown_async`] and the background workers.
pub struct DaemonShutdownGuard {
    tx: Arc<tokio::sync::watch::Sender<bool>>,
}

impl Drop for DaemonShutdownGuard {
    fn drop(&mut self) {
        let _ = self.tx.send(true);
    }
}

/// Register a table's background-task queue for exit-time draining.
pub(crate) fn register_background_tasks(arc: &Arc<tokio::sync::Mutex<Vec<JoinHandle<()>>>>) {
    let mut reg = LIVE_BACKGROUND_TASKS.lock();
    reg.retain(|w| w.strong_count() > 0);
    reg.push(Arc::downgrade(arc));
}

/// Register a table's daemon-task queue for exit-time shutdown and draining.
pub(crate) fn register_daemon_tasks(
    tx: &Arc<tokio::sync::watch::Sender<bool>>,
    arc: &Arc<parking_lot::Mutex<Vec<JoinHandle<()>>>>,
) {
    let mut reg = LIVE_DAEMON_TASKS.lock();
    reg.retain(|(_, w)| w.strong_count() > 0);
    reg.push((Arc::downgrade(tx), Arc::downgrade(arc)));
}

/// Await every live table's background tasks, bounded so shutdown cannot hang.
///
/// A background index build can still be running when the interpreter exits;
/// leaving it running while the tokio runtime is torn down makes a worker
/// thread fault (observed as a flaky segfault on GPU workloads). Draining the
/// tasks first makes exit deterministic. The `budget` caps the total wait so a
/// long-running (e.g. streaming) task cannot block exit forever.
pub async fn drain_background_tasks(budget: std::time::Duration) {
    let arcs: Vec<_> = LIVE_BACKGROUND_TASKS
        .lock()
        .iter()
        .filter_map(|w| w.upgrade())
        .collect();
    let deadline = std::time::Instant::now() + budget;
    for arc in arcs {
        let taken: Vec<_> = {
            let mut handles = arc.lock().await;
            handles.drain(..).collect()
        };
        for handle in taken {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return;
            }
            let _ = tokio::time::timeout(remaining, handle).await;
        }
    }

    let daemons: Vec<_> = LIVE_DAEMON_TASKS
        .lock()
        .iter()
        .filter_map(|(tx_w, q_w)| q_w.upgrade().map(|q| (tx_w.upgrade(), q)))
        .collect();
    for (tx_opt, q_arc) in daemons {
        if let Some(tx) = tx_opt {
            let _ = tx.send(true);
        }
        let taken: Vec<_> = {
            let mut handles = q_arc.lock();
            handles.drain(..).collect()
        };
        for handle in taken {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return;
            }
            let _ = tokio::time::timeout(remaining, handle).await;
        }
    }
}

pub(crate) struct PendingWrite {
    pub(crate) batch: RecordBatch,
    pub(crate) tx_id: uuid::Uuid,
    /// The table epoch the batch was buffered under. A truncate by any writer
    /// advances the epoch in the manifest; the flush fences batches stamped
    /// below the head's epoch so a concurrent writer cannot resurrect
    /// truncated rows.
    pub(crate) epoch: u64,
}

/// The write path's shared buffer state: pending batches, the in flight
/// commit state machine, durably recorded WAL transaction ids, and the epoch
/// that invalidates stale buffer reads.
///
/// These four change together on every commit path, and three of them are
/// locks with a documented acquisition order. Grouping them gives that order
/// an owning type instead of a comment: `clear_for_truncate` holds the
/// canonical sequence, and new write path code reaches these locks through
/// this struct rather than off `Table` directly.
#[derive(Clone)]
pub(crate) struct CommitBufferState {
    pub(crate) pending_writes: Arc<parking_lot::RwLock<Vec<PendingWrite>>>,
    pub(crate) pending_commit: Arc<parking_lot::Mutex<Option<PendingCommit>>>,
    pub(crate) committed_wal_txs: Arc<parking_lot::Mutex<std::collections::HashSet<uuid::Uuid>>>,
    pub(crate) buffer_epoch: Arc<std::sync::atomic::AtomicU64>,
}

impl CommitBufferState {
    /// Clear every in memory buffer in the canonical order truncate uses:
    /// the pending commit state, the pending batches, and the frozen memory
    /// index under one lock scope, so no reader observes a half cleared view,
    /// then the committed WAL transaction ids.
    pub(crate) fn clear_for_truncate(&self, indexing: &TableIndexState) {
        {
            let mut pc = self.pending_commit.lock();
            let mut pending = self.pending_writes.write();
            let mut idx = indexing.memory_index.write();
            *pc = None;
            pending.clear();
            *idx = None;
        }
        self.committed_wal_txs.lock().clear();
    }
}

/// The WAL and durability state: the log handle, the durability mode writes
/// were configured with, and the recovered segment paths from the last open.
#[derive(Clone)]
pub(crate) struct WalState {
    pub(crate) wal: Arc<Mutex<WriteAheadLog>>,
    pub(crate) durability: WalDurability,
    pub(crate) recovered_wal_paths: Arc<parking_lot::Mutex<Vec<String>>>,
    /// The newest manifest version this handle has observed.
    ///
    /// The write path stamps every buffered batch with the table's current
    /// epoch, which requires a linearizable head observation: probing forward
    /// from this version costs one point lookup on the common path instead of
    /// a directory list per write.
    pub(crate) last_seen_head: Arc<std::sync::atomic::AtomicU64>,
}

/// Resource governance: the ingest RAM cap and its wake signal, the caller
/// reserved byte adjustment, and the index build concurrency gate. See
/// `docs/RESOURCE_LIMITS.md`.
#[derive(Clone)]
pub(crate) struct ResourceLimits {
    /// Maximum RAM (in GB) allowed for ingest before blocking writes.
    pub(crate) max_ingest_ram_gb: Option<f64>,
    /// Signalled when a background task releases memory (a segment index
    /// build finished, or the ingest loop trimmed the heap), so writers
    /// blocked by `max_ingest_ram_gb` wake immediately instead of polling
    /// RSS on a timer.
    pub(crate) memory_reclaimed: Arc<tokio::sync::Notify>,
    /// Bytes the *caller* is using outside the engine (e.g. a Python process
    /// holding a large DataFrame before calling `write`). Subtracted from
    /// process RSS in the ingest back-pressure check so the engine blocks on
    /// its own memory, not the caller's — otherwise a caller holding a big
    /// frame deadlocks the write (the caller cannot free the frame until the
    /// write returns). Set via [`Table::set_caller_reserved_bytes`].
    pub(crate) caller_reserved_bytes: Arc<std::sync::atomic::AtomicU64>,
    /// Bounds how many segment index builds run at once.
    ///
    /// Index building is spawned onto the tokio runtime, whose worker count is
    /// the CPU count (32 on a typical workstation). Each build holds its
    /// segment's vectors plus the HNSW/IVF/quantizer structures — several GB at
    /// the demo's 1 GB flush size. Unbounded, N concurrent builds blow past
    /// physical RAM: the workstation OOM-killed the Wikipedia load at **105 GB
    /// RSS**, and before that thrashed so badly that per-chunk time exploded
    /// 43 min → 8.65 h. This gate keeps the build working set inside the memory
    /// budget (see [`crate::core::memory`]) and, by avoiding page-cache
    /// eviction, is usually *faster* than unbounded fan-out.
    ///
    /// Sized by `BDB_INDEX_BUILD_CONCURRENCY` (memory-scaled default).
    pub(crate) index_build_gate: Arc<tokio::sync::Semaphore>,
}

/// The three coarse write path locks, with the acquisition order the codebase
/// depends on: maintenance first (write to exclude maintenance work, read to
/// bar it), then the commit lock, then the primary key validation lock. The
/// nesting sites — truncate, staged commits, and the flush path — take them
/// in exactly that sequence; a site that inverts the order deadlocks under
/// concurrent maintenance and flush. `flush_unlocked_async` exists so the
/// flush body can run with either the write guard (compaction callers) or
/// none; it takes only the commit lock itself.
#[derive(Clone)]
pub(crate) struct LockSet {
    /// Held write by maintenance operations (compaction, vacuum, truncate);
    /// held read by flush and staged commit paths that only need to bar
    /// concurrent maintenance.
    pub(crate) maintenance_lock: Arc<tokio::sync::RwLock<()>>,
    /// Serializes manifest-advancing commits on this handle.
    pub(crate) commit_lock: Arc<Mutex<()>>,
    /// Serializes primary key validation and reservation before admission.
    pub(crate) pk_validation_lock: Arc<tokio::sync::Mutex<()>>,
}

/// The Iceberg schema and spec state: the Arrow schema, sort order, primary
/// key, partition spec, and table format version. Every field here is
/// published to Iceberg table metadata on commit, so they change together
/// through the schema evolution paths.
#[derive(Clone)]
pub(crate) struct SchemaState {
    pub(crate) schema: Arc<parking_lot::RwLock<SchemaRef>>,
    /// Sort order to apply when writing data (Iceberg V2 spec compliance)
    pub(crate) sort_order: Arc<parking_lot::RwLock<Option<SortOrder>>>,
    /// Column names for sort order (needed for column lookup)
    pub(crate) sort_order_columns: Arc<parking_lot::RwLock<Option<Vec<String>>>>,
    pub(crate) primary_key: Arc<parking_lot::RwLock<Vec<String>>>,
    pub(crate) partition_spec: Arc<PartitionSpec>,
    /// Iceberg table format version (1, 2, or 3). v3 enables row lineage
    /// (`_row_id` / `_last_updated_sequence_number`).
    pub(crate) format_version: Arc<std::sync::atomic::AtomicI32>,
}

/// Phase of an in-flight buffered table commit in the M2 state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CommitPhase {
    /// Batches & frozen in-memory vector index drained into staging prior to manifest commit.
    /// Still readable by concurrent queries and restorable on pre-manifest failure.
    Staging,
    /// Manifest commit has succeeded on disk; batches are readable via manifest and WAL TX IDs
    /// are durably recorded. Tail steps (metadata, catalog, WAL pruning, subscriber notify)
    /// can safely converge idempotently.
    ManifestCommitted,
    /// `TableMetadata` and any configured external catalog have published the snapshot.
    IcebergPublished,
}

pub(crate) type PendingIndexBuild = (
    crate::core::manifest::ManifestEntry,
    RecordBatch,
    std::collections::HashMap<String, serde_json::Value>,
    String,
);

pub(crate) struct PendingCommit {
    pub(crate) id: uuid::Uuid,
    pub(crate) phase: CommitPhase,
    pub(crate) batches: Vec<RecordBatch>,
    pub(crate) wal_tx_ids: Vec<uuid::Uuid>,
    /// The table epoch each batch was buffered under, parallel to `batches`.
    /// Restored alongside them so a pre-manifest failure re-fences correctly
    /// against a head that advanced meanwhile.
    pub(crate) epochs: Vec<u64>,
    pub(crate) frozen_memory_index: Option<crate::core::index::memory::InMemoryVectorIndex>,
    pub(crate) segment_entries: Vec<crate::core::manifest::ManifestEntry>,
    pub(crate) v3_row_id_base: i64,
    pub(crate) added_rows_total: i64,
    pub(crate) committed_manifest: Option<crate::core::manifest::Manifest>,
    pub(crate) metadata_location: Option<String>,
    pub(crate) published_snapshot: Option<crate::core::metadata::Snapshot>,
    pub(crate) should_update_schema: bool,
    pub(crate) pending_builds: Vec<PendingIndexBuild>,
    pub(crate) subscribers_notified: bool,
}

/// Main Table struct - represents a BenoDB table
pub struct Table {
    pub uri: String,
    pub store: Arc<dyn ObjectStore>,
    /// Optional separate store for external data (Layered Indexing)
    pub data_store: Option<Arc<dyn ObjectStore>>,
    pub rt: Option<Arc<Runtime>>,
    pub(crate) query_config: QueryConfig,
    /// When set, every read resolves this manifest version instead of the head.
    ///
    /// Time travel needs the index to follow the data. The index artifact set
    /// lives in the manifest version that referenced it, so pinning the version
    /// pins the data files, the per segment index files, and `table_indexes`
    /// together. Writes are refused while pinned, because a read view that also
    /// wrote would advance the head it is supposed to ignore.
    pub(crate) pinned_version: Arc<parking_lot::RwLock<Option<u64>>>,

    // Sub-modules (Internal State Groups)
    pub(crate) indexing: TableIndexState,
    pub(crate) catalog_state: TableCatalogState,

    pub(crate) schema_state: SchemaState,
    pub(crate) commit_buffer: CommitBufferState,
    pub(crate) locks: LockSet,
    pub(crate) wal_state: WalState,
    pub(crate) background_tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
    /// Long-lived polling/flush daemons kept separate from finite `background_tasks`
    /// so `wait_for_background_tasks_async()` never blocks or deadlocks on daemons.
    pub(crate) daemon_tasks: Arc<parking_lot::Mutex<Vec<JoinHandle<()>>>>,
    pub(crate) daemon_shutdown_tx: Arc<tokio::sync::watch::Sender<bool>>,
    /// Held only by user `Table` handles (NOT background clones) so dropping the
    /// last user handle signals daemon shutdown even across multiple clones/daemons.
    pub(crate) daemon_shutdown_guard: Option<Arc<DaemonShutdownGuard>>,
    pub(crate) resource_limits: ResourceLimits,
    pub(crate) autocommit: Arc<std::sync::atomic::AtomicBool>,
    /// Write-buffer spillover threshold in bytes; `0` resolves
    /// the cache budget on each check. Set
    /// explicitly with `Table::set_write_buffer_bytes`.
    pub(crate) write_buffer_max_bytes: Arc<std::sync::atomic::AtomicU64>,
    /// Set when the handle reads an external table through a detached overlay.
    /// Every write path refuses to mutate a table BenoDB does not own.
    pub(crate) read_only: Arc<std::sync::atomic::AtomicBool>,
    /// Naming pattern to use for unnamed columns
    pub(crate) label_pattern: LabelPattern,
    /// Broadcast channel for `Table::subscribe()` — committed batches and
    /// commit markers. Shared across clones so every handle publishes to the
    /// same subscribers.
    pub(crate) subscribers: Arc<tokio::sync::broadcast::Sender<TableEvent>>,
}

/// Durability level for WAL writes.
///
/// Contract (implemented in `core::wal::WriteAheadLog::spawn_worker`):
/// - [`WalDurability::Sync`] — **the default**. A write returns only after its
///   WAL record has been `fdatasync`'d (falling back to `fsync`) to stable
///   storage, and a failed fsync is reported as an error rather than a
///   successful commit.
/// - [`WalDurability::Async`] — a write returns once the batch is handed to the
///   WAL worker channel; the worker syncs on a batch/interval boundary
///   (default 10 batches / 100 ms). Higher throughput, but writes inside that
///   un-synced window can be lost on process failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum WalDurability {
    /// Each write waits for its WAL record to be fsynced before returning.
    #[default]
    Sync,
    /// Writes are handed to the WAL worker without blocking for fsync; the
    /// worker syncs on a batch/interval boundary.
    Async,
}

/// Generates an Excel-style column label (A, B, C... AA, AB...) for a given index.
pub fn excel_column_label(mut index: usize) -> String {
    let mut label = String::new();
    loop {
        let remainder = index % 26;
        label.push((b'A' + remainder as u8) as char);
        if index < 26 {
            break;
        }
        index = (index / 26) - 1;
    }
    label.chars().rev().collect()
}

/// Bytes of working set assumed per concurrent index build.
///
/// Each build holds its segment's vectors plus the HNSW/IVF/quantizer
/// structures — several GB at a 1 GB flush size. Used to scale the default
/// concurrency to the memory actually available.
const INDEX_BUILD_WORKING_SET_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Build the concurrency gate for background segment index builds.
///
/// Always bounded. `BDB_INDEX_BUILD_CONCURRENCY` overrides the default; a
/// non-positive value is ignored. The default scales with the memory available
/// to the process (one build per ~8 GB, capped at the CPU count, at least 1), so
/// a 4 GB container runs one build at a time while a large host fans out.
pub(crate) fn index_build_concurrency() -> usize {
    if let Some(n) = std::env::var("BDB_INDEX_BUILD_CONCURRENCY")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0)
    {
        return n;
    }
    let cpus = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    index_build_concurrency_for(crate::core::resources::effective_memory_bytes(), cpus)
}

/// Memory-scaled build concurrency for a given memory budget and CPU count.
///
/// Pure so the derivation can be asserted for a specific container size.
pub(crate) fn index_build_concurrency_for(memory_bytes: u64, cpus: usize) -> usize {
    let by_memory = (memory_bytes / INDEX_BUILD_WORKING_SET_BYTES) as usize;
    by_memory.clamp(1, cpus.max(1))
}

/// The index-build gate: one per process, shared by every table.
///
/// The gate bounds how many index builds run concurrently, and that bound is
/// derived from *process* memory (`index_build_concurrency`). It used to be
/// created per table root, which fixed the narrower bug of N handles on one
/// table each getting a full budget, but left the wider one in place: N open
/// tables each got their own full budget, so the process could run N times the
/// working set the budget was computed for. Memory is a property of the process,
/// so the gate has to be too.
///
/// `table_uri` is accepted for logging only. There is deliberately no key to
/// normalize: `file:///x/` and `/x` no longer reach different gates because
/// there is only one.
pub(crate) fn new_index_build_gate(table_uri: &str) -> Arc<tokio::sync::Semaphore> {
    static GATE: std::sync::OnceLock<Arc<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    let gate = GATE.get_or_init(|| {
        let permits = index_build_concurrency();
        tracing::debug!(
            permits,
            "index build concurrency gate initialised (process wide)"
        );
        Arc::new(tokio::sync::Semaphore::new(permits))
    });
    tracing::trace!(%table_uri, "index build gate (process wide)");
    gate.clone()
}

/// RAII gauge for `bdb_index_build_queue_depth`.
///
/// Increments when a build is queued (including while it waits on the gate) and
/// decrements when it finishes or fails, so the gauge tracks queued + running
/// builds rather than only the ones that got a permit.
pub(crate) struct IndexBuildQueueGuard;

impl IndexBuildQueueGuard {
    pub(crate) fn new() -> Self {
        crate::telemetry::metrics::INDEX_BUILD_QUEUE_DEPTH_GAUGE.inc();
        Self
    }
}

impl Drop for IndexBuildQueueGuard {
    fn drop(&mut self) {
        crate::telemetry::metrics::INDEX_BUILD_QUEUE_DEPTH_GAUGE.dec();
    }
}

impl Clone for Table {
    fn clone(&self) -> Self {
        Self {
            uri: self.uri.clone(),
            store: self.store.clone(),
            data_store: self.data_store.clone(),
            rt: self.rt.clone(),
            query_config: self.query_config.clone(),
            // A clone is the same view, so it keeps the pinned version.
            pinned_version: self.pinned_version.clone(),
            indexing: self.indexing.clone(),
            catalog_state: self.catalog_state.clone(),
            schema_state: self.schema_state.clone(),
            commit_buffer: self.commit_buffer.clone(),
            locks: self.locks.clone(),
            wal_state: self.wal_state.clone(),
            background_tasks: self.background_tasks.clone(),
            daemon_tasks: self.daemon_tasks.clone(),
            daemon_shutdown_tx: self.daemon_shutdown_tx.clone(),
            daemon_shutdown_guard: self.daemon_shutdown_guard.clone(),
            resource_limits: self.resource_limits.clone(),
            autocommit: self.autocommit.clone(),
            write_buffer_max_bytes: self.write_buffer_max_bytes.clone(),
            read_only: self.read_only.clone(),
            label_pattern: self.label_pattern,
            subscribers: self.subscribers.clone(),
        }
    }
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Table")
            .field("uri", &self.uri)
            .field("index_all", &self.indexing.index_all)
            .finish()
    }
}

impl Drop for Table {
    fn drop(&mut self) {
        if let Ok(tasks) = self.background_tasks.try_lock() {
            let pending = tasks.iter().filter(|t| !t.is_finished()).count();
            if pending > 0 {
                tracing::warn!(
                    "Table instance for '{}' dropped with {} pending background tasks. These tasks are now detached.",
                    self.uri,
                    pending
                );
            }
        }
        crate::telemetry::tracing::flush_telemetry();
    }
}

impl Table {
    /// Clone this handle for use by internal background tasks without keeping
    /// [`DaemonShutdownGuard`] alive when all external user handles drop.
    pub(crate) fn clone_for_background(&self) -> Self {
        let mut cloned = self.clone();
        cloned.daemon_shutdown_guard = None;
        cloned
    }

    pub(crate) fn subscribe_daemon_shutdown(&self) -> tokio::sync::watch::Receiver<bool> {
        self.daemon_shutdown_tx.subscribe()
    }

    pub(crate) fn spawn_daemon_loop<F>(&self, future: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let handle = if let Some(rt) = &self.rt {
            rt.spawn(future)
        } else {
            tokio::spawn(future)
        };
        let mut daemons = self.daemon_tasks.lock();
        daemons.retain(|h| !h.is_finished());
        daemons.push(handle);
    }

    pub(crate) fn bump_buffer_epoch(&self) {
        self.commit_buffer
            .buffer_epoch
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn builder(uri: impl Into<String>) -> builder::TableBuilder {
        builder::TableBuilder::new(uri)
    }

    pub fn new(uri: String) -> Result<Self> {
        // Do NOT default to indexing every column: that triggered large HNSW
        // builds on every write (see the `index_all` note in write.rs). Indexes
        // are opt-in via `add_index` / `add_index_columns`, or by explicitly
        // building with `.with_index_all(true)` (or `index_all_columns()`).
        // Matches `new_async`.
        TableBuilder::new(uri).with_index_all(false).build()
    }

    /// Starts a background task to automatically flush the write buffer at the specified interval.
    pub fn start_streaming_flush_task(&self, interval: std::time::Duration) {
        let bg_table = self.clone_for_background();
        let mut shutdown_rx = self.subscribe_daemon_shutdown();
        self.spawn_daemon_loop(async move {
            let mut ticker = tokio::time::interval(interval);
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            tracing::debug!("Shutdown requested, stopping streaming ingest task");
                            break;
                        }
                    }
                    _ = ticker.tick() => {
                        if *shutdown_rx.borrow() {
                            tracing::debug!("Shutdown requested, stopping streaming ingest task");
                            break;
                        }
                        let has_pending = {
                            let pc = bg_table.commit_buffer.pending_commit.lock();
                            let pending = bg_table.commit_buffer.pending_writes.read();
                            pc.is_some() || !pending.is_empty()
                        };

                        if has_pending {
                            tracing::info!(
                                "Micro-batch timer elapsed. Flushing buffer to Iceberg snapshot."
                            );
                            if let Err(e) = bg_table.commit_async().await {
                                tracing::error!("Background flush failed: {}", e);
                            }
                        }
                    }
                }
            }
        });
    }

    pub async fn new_async(uri: String) -> Result<Self> {
        if let Some((base_url, prefix, namespace, table_name)) = Self::detect_iceberg_rest(&uri) {
            tracing::info!(
                "Detected Iceberg REST URI. Automatically configuring catalog: {}{}",
                base_url,
                prefix
                    .as_ref()
                    .map(|p| format!("/{}", p))
                    .unwrap_or_default()
            );
            return Self::new_from_rest(base_url, prefix, namespace, table_name, &uri).await;
        }

        TableBuilder::new(uri)
            .with_index_all(false)
            .build_async()
            .await
    }

    pub fn create(uri: String, schema: SchemaRef) -> Result<Self> {
        let rt = Arc::new(Runtime::new()?);
        let mut table = rt.clone().block_on(Self::create_async(uri, schema))?;
        table.rt = Some(rt);
        Ok(table)
    }

    pub async fn create_async(uri: String, schema: SchemaRef) -> Result<Self> {
        let store = create_object_store(&uri)?;
        let manifest_manager = ManifestManager::new(store.clone(), "", &uri);

        let (_, version) = manifest_manager.load_latest_direct().await?;
        if version > 0 {
            return Err(anyhow::anyhow!("Table already exists at {}", uri));
        }
        manifest_manager.invalidate_caches().await;

        let manifest_schema = crate::core::manifest::Schema::from_arrow(&schema, 1);
        let max_id = manifest_schema
            .fields
            .iter()
            .map(|f| f.id)
            .max()
            .unwrap_or(0);

        manifest_manager
            .update_schema(vec![manifest_schema.clone()], 1, Some(max_id))
            .await?;

        let mut metadata = TableMetadata::new(
            3,
            uuid::Uuid::new_v4().to_string(),
            uri.clone(),
            manifest_schema,
            PartitionSpec::default(),
            SortOrder::default(),
        );
        metadata.next_row_id = Some(0);
        metadata.save_to_store(store.as_ref(), 1).await?;

        TableBuilder::new(uri)
            .with_index_all(false)
            .build_async()
            .await
    }

    /// Create a new table at `uri` and attach an external catalog so that
    /// subsequent commits perform the Iceberg atomic swap through it.
    ///
    /// This is the catalog-backed counterpart of [`Table::create_async`], used
    /// by the SQL `CREATE TABLE` path so a table created over Flight SQL lands
    /// in the same catalog the instance is configured with.
    pub async fn create_with_catalog_async(
        uri: String,
        schema: SchemaRef,
        catalog: Arc<dyn crate::core::catalog::Catalog>,
        namespace: &str,
        table_name: &str,
    ) -> Result<Self> {
        let store = create_object_store(&uri)?;
        let manifest_manager = ManifestManager::new(store.clone(), "", &uri);

        let (_, version) = manifest_manager.load_latest_direct().await?;
        if version > 0 {
            return Err(anyhow::anyhow!("Table already exists at {}", uri));
        }
        manifest_manager.invalidate_caches().await;

        let manifest_schema = crate::core::manifest::Schema::from_arrow(&schema, 1);
        let max_id = manifest_schema
            .fields
            .iter()
            .map(|f| f.id)
            .max()
            .unwrap_or(0);

        manifest_manager
            .update_schema(vec![manifest_schema.clone()], 1, Some(max_id))
            .await?;

        let mut metadata = TableMetadata::new(
            3,
            uuid::Uuid::new_v4().to_string(),
            uri.clone(),
            manifest_schema,
            PartitionSpec::default(),
            SortOrder::default(),
        );
        metadata.next_row_id = Some(0);
        metadata.save_to_store(store.as_ref(), 1).await?;

        TableBuilder::new(uri)
            .with_index_all(false)
            .with_catalog(catalog, namespace, table_name)
            .build_async()
            .await
    }

    pub async fn create_partitioned_async(
        uri: String,
        schema: SchemaRef,
        spec: crate::core::manifest::PartitionSpec,
    ) -> Result<Self> {
        let store = create_object_store(&uri)?;
        let manifest_manager = ManifestManager::new(store.clone(), "", &uri);

        let (_, version) = manifest_manager.load_latest_direct().await?;
        if version > 0 {
            return Err(anyhow::anyhow!("Table already exists at {}", uri));
        }
        manifest_manager.invalidate_caches().await;

        let manifest_schema = crate::core::manifest::Schema::from_arrow(&schema, 1);

        let genesis_manifest = crate::core::manifest::Manifest::new_with_spec(
            1,
            vec![],
            None,
            vec![manifest_schema.clone()],
            1,
            spec.clone(),
        );

        manifest_manager.commit_manifest(genesis_manifest).await?;

        let mut metadata = TableMetadata::new(
            3,
            uuid::Uuid::new_v4().to_string(),
            uri.clone(),
            manifest_schema,
            spec,
            SortOrder::default(),
        );
        metadata.next_row_id = Some(0);
        metadata.save_to_store(store.as_ref(), 1).await?;

        TableBuilder::new(uri)
            .with_index_all(false)
            .build_async()
            .await
    }

    pub async fn wait_for_background_tasks_async(&self) -> Result<()> {
        let mut tasks = {
            let mut t = self.background_tasks.lock().await;
            std::mem::take(&mut *t)
        };

        for task in tasks.drain(..) {
            task.await
                .map_err(|e| anyhow::anyhow!("Background task failed: {}", e))?;
        }
        Ok(())
    }

    pub fn wait_for_background_tasks(&self) -> Result<()> {
        if let Some(ref rt) = self.rt {
            rt.block_on(self.wait_for_background_tasks_async())
        } else {
            anyhow::bail!(
                "No runtime configured for Table to wait for background tasks synchronously"
            )
        }
    }

    /// Signal long-lived daemon loops (streaming flush, detached sync, iceberg
    /// observer) to stop and wait for both daemons and finite background tasks.
    pub async fn shutdown_async(&self) -> Result<()> {
        let _ = self.daemon_shutdown_tx.send(true);
        let daemons = {
            let mut d = self.daemon_tasks.lock();
            std::mem::take(&mut *d)
        };
        for task in daemons {
            task.await
                .map_err(|e| anyhow::anyhow!("Background daemon task failed: {}", e))?;
        }
        self.wait_for_background_tasks_async().await
    }

    /// Synchronous counterpart to [`Table::shutdown_async`].
    pub fn shutdown(&self) -> Result<()> {
        self.block_on_io(self.shutdown_async())?
    }

    /// Wake writers blocked by the ingest RAM high-water mark.
    ///
    /// Called when a background task has released memory — a segment index build
    /// finished, or the ingest loop trimmed the heap — so
    /// `write_with_durability_async` re-checks RSS at once instead of waiting out
    /// its fallback poll interval.
    pub(crate) fn notify_memory_reclaimed(&self) {
        self.resource_limits.memory_reclaimed.notify_waiters();
    }

    /// Report how many bytes the caller is holding outside the engine.
    ///
    /// The ingest RAM back-pressure compares *process* RSS against
    /// `max_ingest_ram_gb`. When the caller (e.g. a Python script) holds a large
    /// frame, that memory is counted against the engine and the write blocks
    /// forever — the caller cannot free the frame until the write returns. This
    /// lets the caller declare its footprint so the engine back-pressures on its
    /// own memory instead. Pass `0` to clear.
    pub fn set_caller_reserved_bytes(&self, bytes: u64) {
        self.resource_limits
            .caller_reserved_bytes
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Bytes the caller has declared as its own (see
    /// [`Table::set_caller_reserved_bytes`]).
    pub fn caller_reserved_bytes(&self) -> u64 {
        self.resource_limits
            .caller_reserved_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Acquire a permit bounding concurrent segment index builds.
    ///
    /// The permit is released when dropped, so the caller must move it into the
    /// spawned build task. This back-pressures the writer instead of letting the
    /// tokio runtime fan out `nproc` multi-GB builds at once (the Wikipedia
    /// load OOM-killed at 105 GB RSS). See [`Table::index_build_gate`].
    pub(crate) async fn acquire_index_build_permit(
        &self,
    ) -> Result<tokio::sync::OwnedSemaphorePermit> {
        let start = std::time::Instant::now();
        let permit = self
            .resource_limits
            .index_build_gate
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| anyhow::anyhow!("index build gate closed: {}", e))?;
        // Observability: how long writers wait for a build slot. A rising value
        // means the gate (BDB_INDEX_BUILD_CONCURRENCY) is the throughput limit.
        crate::telemetry::metrics::INDEX_BUILD_GATE_WAIT_SECONDS
            .observe(start.elapsed().as_secs_f64());
        Ok(permit)
    }

    pub fn replace_sort_order(&self, columns: &[&str], ascending: &[bool]) -> Result<()> {
        if columns.len() != ascending.len() {
            anyhow::bail!("columns and ascending arrays must have same length");
        }

        let fields: Vec<SortField> = columns
            .iter()
            .zip(ascending.iter())
            .enumerate()
            .map(|(i, (_col, asc))| SortField {
                source_id: i as i32 + 1,
                transform: "identity".to_string(),
                direction: if *asc {
                    SortDirection::Asc
                } else {
                    SortDirection::Desc
                },
                null_order: if *asc {
                    NullOrder::NullsFirst
                } else {
                    NullOrder::NullsLast
                },
            })
            .collect();

        let order = SortOrder {
            order_id: 1,
            fields,
        };

        let mut guard = self.schema_state.sort_order.write();
        *guard = Some(order);

        self.schema_state
            .sort_order_columns
            .write()
            .replace(columns.iter().map(|s| s.to_string()).collect());

        Ok(())
    }

    pub fn get_sort_order(&self) -> Option<SortOrder> {
        self.schema_state.sort_order.read().clone()
    }

    /// Iceberg table format version (1, 2, or 3).
    pub fn get_format_version(&self) -> i32 {
        self.schema_state
            .format_version
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Set the Iceberg table format version. v3 enables row lineage
    /// (`_row_id` / `_last_updated_sequence_number`). The change is persisted on
    /// the next commit.
    pub fn set_format_version(&self, version: i32) {
        self.schema_state
            .format_version
            .store(version, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn apply_sort_order(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let guard = self.schema_state.sort_order.read();
        let order = match guard.as_ref() {
            Some(o) if !o.fields.is_empty() => o,
            _ => return Ok(batch.clone()),
        };

        let columns_guard = self.schema_state.sort_order_columns.read();
        let column_names = match columns_guard.as_ref() {
            Some(names) => names,
            None => return Ok(batch.clone()),
        };

        let mut sort_columns = Vec::new();
        for (field, col_name) in order.fields.iter().zip(column_names.iter()) {
            if let Some((idx, _)) = batch.schema().column_with_name(col_name) {
                let column = batch.column(idx).clone();
                let options = arrow::compute::SortOptions {
                    descending: matches!(field.direction, SortDirection::Desc),
                    nulls_first: matches!(field.null_order, NullOrder::NullsFirst),
                };
                sort_columns.push(arrow::compute::SortColumn {
                    values: column,
                    options: Some(options),
                });
            }
        }

        if sort_columns.is_empty() {
            return Ok(batch.clone());
        }

        let indices = arrow::compute::lexsort_to_indices(&sort_columns, None)?;

        let sorted_columns: Vec<Arc<dyn arrow::array::Array>> = batch
            .columns()
            .iter()
            .map(|col| arrow::compute::take(col.as_ref(), &indices, None))
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(RecordBatch::try_new(batch.schema(), sorted_columns)?)
    }

    /// Iceberg V3 row lineage: append the `_row_id` and
    /// Append V3 row-lineage metadata columns (`_row_id` and
    /// `_last_updated_sequence_number`) to a batch.
    pub(crate) fn add_v3_metadata_columns_to_batch(
        batch: &RecordBatch,
        sequence_number: i64,
        first_row_id: i64,
    ) -> Result<RecordBatch> {
        use arrow::array::Int64Array;
        use arrow::datatypes::{DataType, Field};

        let num_rows = batch.num_rows();

        let row_ids: Vec<i64> = (0..num_rows as i64).map(|i| first_row_id + i).collect();
        let row_id_array = Arc::new(Int64Array::from(row_ids));

        let seq_numbers = vec![sequence_number; num_rows];
        let seq_array = Arc::new(Int64Array::from(seq_numbers));

        let mut new_fields: Vec<Arc<Field>> = batch.schema().fields().iter().cloned().collect();
        new_fields.push(Arc::new(Field::new("_row_id", DataType::Int64, false)));
        new_fields.push(Arc::new(Field::new(
            "_last_updated_sequence_number",
            DataType::Int64,
            false,
        )));
        let new_schema = Arc::new(arrow::datatypes::Schema::new(new_fields));

        let mut new_columns: Vec<Arc<dyn arrow::array::Array>> = batch.columns().to_vec();
        new_columns.push(row_id_array);
        new_columns.push(seq_array);

        Ok(RecordBatch::try_new(new_schema, new_columns)?)
    }

    /// `_last_updated_sequence_number` metadata columns to a batch.
    ///
    /// `_row_id` is a monotonically assigned `long` (Iceberg spec v3), starting
    /// at `first_row_id` for the first row of the batch. The caller advances the
    /// base across batches and data files so that row IDs are unique and
    /// contiguous within each file — i.e. `_row_id == first_row_id + position`.
    pub(crate) fn add_v3_metadata_columns(
        &self,
        batch: &RecordBatch,
        sequence_number: i64,
        first_row_id: i64,
    ) -> Result<RecordBatch> {
        Self::add_v3_metadata_columns_to_batch(batch, sequence_number, first_row_id)
    }

    pub(crate) async fn load_initial_schema(store: Arc<dyn ObjectStore>, _uri: &str) -> SchemaRef {
        let manifest_manager = ManifestManager::new(store.clone(), "", _uri);
        if let Ok((manifest, version)) = manifest_manager.load_latest_direct().await {
            if version > 0 && !manifest.schemas.is_empty() {
                if let Some(latest) = manifest
                    .schemas
                    .iter()
                    .find(|s| s.schema_id == manifest.current_schema_id)
                {
                    return Arc::new(latest.to_arrow());
                } else if let Some(latest) = manifest.schemas.last() {
                    return Arc::new(latest.to_arrow());
                }
            }

            // `Manifest::entries` is the legacy inline list and is empty by
            // design — data entries live in the Avro manifest list. Reading the
            // field here made this fallback unreachable, so a manifest without
            // `schemas` fell straight through to the path-inference sweep below.
            // Ask the tiered accessor for the entries instead.
            if let Ok((_manifest, entries, _)) = manifest_manager.load_latest_full().await
                && let Some(entry) = entries.first()
            {
                let rel_parquet = crate::core::segment::relativize_against(_uri, &entry.file_path);
                let segment_id = crate::core::segment::segment_id_from_path(&rel_parquet);
                let config = SegmentConfig::new("", segment_id).with_parquet_path(rel_parquet);
                let reader = HybridReader::new(config, store.clone(), _uri);
                if let Ok(mut s) = reader
                    .stream_all(None as Option<arrow::datatypes::SchemaRef>)
                    .await
                {
                    use futures::StreamExt;
                    if let Some(Ok(batch)) = s.next().await {
                        return batch.schema();
                    }
                }
            }
        }

        // Last-resort fallback: infer the schema from any data file. The manifest
        // paths above are the normal case; this only runs for a table whose
        // manifest is missing or schema-less. `list(None)` is a lazy recursive
        // listing, so bound how many entries we examine — otherwise a large table
        // with the first data file late in the listing would scan unboundedly.
        use futures::StreamExt;
        const MAX_LIST_ENTRIES: usize = 10_000;
        tracing::warn!(
            "load_initial_schema: no manifest schema/entries for '{}'; falling back to a bounded directory listing",
            _uri
        );
        let mut stream = store.list(None);
        let mut first_file = None;
        let mut examined = 0usize;
        while let Some(res) = stream.next().await {
            examined += 1;
            if examined > MAX_LIST_ENTRIES {
                break;
            }
            if let Ok(meta) = res {
                let p = meta.location.to_string();
                if crate::core::segment::is_data_parquet_path(&p) {
                    first_file = Some(p);
                    break;
                }
            }
        }

        if let Some(path) = first_file {
            let rel_parquet = crate::core::segment::relativize_against(_uri, &path);
            let segment_id = crate::core::segment::segment_id_from_path(&rel_parquet);
            let config = SegmentConfig::new("", segment_id).with_parquet_path(rel_parquet);
            let reader = HybridReader::new(config, store.clone(), _uri);
            if let Ok(mut s) = reader
                .stream_all(None as Option<arrow::datatypes::SchemaRef>)
                .await
                && let Some(Ok(batch)) = s.next().await
            {
                return batch.schema();
            }
        }
        Arc::new(Schema::empty())
    }

    pub fn set_max_parallel_readers(&mut self, max: usize) {
        self.query_config = self.query_config.clone().with_max_parallel_readers(max);
    }

    pub fn auto_detect_parallel_readers(&mut self) {
        self.query_config.max_parallel_readers = None;
    }

    pub fn get_max_parallel_readers(&self) -> Option<usize> {
        self.query_config.max_parallel_readers
    }
}

#[cfg(test)]
mod resource_tests {
    use super::*;

    #[test]
    fn four_gb_container_runs_one_build() {
        let four_gib = 4 * 1024 * 1024 * 1024;
        assert_eq!(index_build_concurrency_for(four_gib, 8), 1);
        assert_eq!(index_build_concurrency_for(four_gib, 1), 1);
    }

    #[test]
    fn concurrency_scales_with_memory_and_caps_at_cpus() {
        let gib = 1024 * 1024 * 1024;
        assert_eq!(index_build_concurrency_for(16 * gib, 32), 2);
        assert_eq!(index_build_concurrency_for(32 * gib, 32), 4);
        // 128 GiB / 8 GiB = 16, but only 8 CPUs -> capped at 8.
        assert_eq!(index_build_concurrency_for(128 * gib, 8), 8);
    }

    #[test]
    fn concurrency_is_never_zero() {
        assert_eq!(index_build_concurrency_for(0, 0), 1);
        assert_eq!(index_build_concurrency_for(1, 0), 1);
    }
}
