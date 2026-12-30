# Concurrency and Atomic Commits

BenoDB is designed for high-concurrency environments where multiple clients may be reading from and writing to the same table simultaneously.

## Optimistic Concurrency Control (OCC)

BenoDB employs **Optimistic Concurrency Control** to ensure ACID compliance without the need for heavyweight central locks in most cases.

### Snapshot Versioning
Every table state is represented by a specific version of the manifest file (e.g., `_manifest/v100.json`). These files are immutable once written.

### The Commit Protocol
When a client (writer) wants to commit changes:
1.  **Read Latest**: The client reads the current latest version (e.g., `v100`).
2.  **Prepare**: The client calculates the new state (`v101`) based on the changes (e.g., added or removed segments).
3.  **Atomic Swap**: The client attempts to write the new manifest file `v101.json` using an **atomic "create-if-not-exists"** primitive.

### Conflict Resolution
If another client successfully committed `v101.json` while the first client was preparing its changes:
- The first client's write operation will fail with an `AlreadyExists` or conflict error.
- BenoDB automatically **retries** the commit inside the `ManifestManager` / `TableMetadata` CAS loops (and up to 64 attempts on strict V3 row-lineage OCC conflicts, cleaning up obsolete staged Parquet files before retrying).
- In each retry, the client re-reads the *new* latest version, merges its changes again, and attempts to commit the *next* version (e.g., `v102`).
- Randomized backoff is used between retries to reduce contention. For concurrent writes buffered inside a single handle, commits transition explicitly through `PendingCommit` (`Staging -> ManifestCommitted -> IcebergPublished`); see [ADR-008](https://www.benolabsai.com/docs/guides/adr_008.html).

## Distributed Locking (`FileBasedLock`) & Coordinated Ingest

BenoDB includes a built-in cloud-agnostic distributed lock mechanism (`FileBasedLock`) and an object-store work coordinator (`ObjectStoreCoordinator` / `WorkCoordinator`):
- **Object Storage CAS**: Uses atomic conditional object creation (`PutMode::Create`) on S3, GCS, Azure Blob, and local filesystems.
- **Heartbeats & Expiration**: Automatically manages lock leases with configurable TTL and proactive heartbeat renewals.
- **Maintenance Locking**: Compaction and snapshot expiration acquire dedicated maintenance locks to prevent concurrent mutations while active queries proceed cleanly.
- **Transaction & Coordination Scope**: BenoDB provides **single-table OCC + at-least-once work leases** with publication fencing and manifest-recorded work-unit idempotency (`benodb.committed_work_units`) so stolen leases converge without duplicate rows. It does **not** provide cross-table (multi-table) atomic transactions or multi-node consensus (Raft/Paxos).

### Primary-key publication lock

Tables with a primary key serialize publication across processes on a per-table file lease at
`_metadata/pk_commit_<sha256(canonical table URI)>.lock`. The path is exposed by
`Table::pk_lock_path` (Rust) / `Table.pk_lock_path()` (Python), so operators can identify the exact
object to inspect when diagnosing contention. Concurrent writers on the same table wait on this
lease; exhausting the retry window returns `LockAcquireFailed` rather than publishing without
mutual exclusion.

The lease payload is JSON with the holder's `owner` UUID, `expires_at` (Unix seconds), and monotonic
`generation`. A lost lease reports the current holder's owner, expiry and generation alongside our
own owner/generation; the message is surfaced by `verify_valid` and the manifest publication fence.
On release, BenoDB atomically transitions the active lease to a short-lived releasing marker and
deletes the lock file, so released leases do not accumulate as stale `pk_commit_*.lock` tombstones
(legacy `expires_at: 0` tombstones are claimed and removed on the next acquisition/release).

## Write-Ahead Log (WAL) Durability Modes

> **Remote tables mirror the WAL to the table's bucket.** For `s3://`, `gs://`,
> `az://`, and `abfs://` URIs, every batch is uploaded to immutable
> `<table>/_wal/<segment>/part-<seq>.arrow` objects before `WalDurability::Sync`
> acknowledges it, and startup restores any segment present in the bucket but
> absent from local staging (failing closed if remote recovery fails).
> `BDB_WAL_DIR` (or `TableBuilder::with_wal_dir()`) selects local staging only
> — affecting restart re-download volume and local I/O, not durability. Details
> in [`RECOVERY_RUNBOOK.md`](RECOVERY_RUNBOOK.md) and
> [`RELEASING.md`](RELEASING.md#durability-model-read-this-before-deploying).

BenoDB writes each incoming batch as a transaction-tagged Arrow IPC record (`benodb:tx_id`, `benodb:seq`) into rotated WAL segment files (`log_<timestamp>_<pid>_<seq>.arrow` under `<table>/_wal/` for local tables, or local staging mirrored to `<table>/_wal/<segment>/part-<seq>.arrow` for object-store tables). Before committing a snapshot, the active segment is flushed and sealed via `rotate_async()` so concurrent writes open a fresh segment, and `prune_committed_segments()` removes sealed segments (and their remote parts) only once every transaction ID in that file appears in the durable manifest (`benodb.committed_wal_tx`). If a sealed segment remains unpruned across commits, its committed TX IDs remain pinned in `benodb.committed_wal_tx` and older evicted TX IDs roll into `_manifest/wal_tx_archive_*.json` (`benodb.wal_tx_archive`).

Two `WalDurability` policies are supported via `BDB_WAL_DURABILITY` or `TableBuilder::with_durability(...)`:
- **`sync` (Default, `WalDurability::Sync`)**: Runs `fdatasync` (`File::sync_data`, falling back to `File::sync_all`) on the WAL segment before acknowledging the write to the caller (`RPO = 0` for acknowledged writes). Failed syncs propagate as write errors rather than false acknowledgements.
- **`async` (`WalDurability::Async`)**: Enqueues batches to the dedicated WAL worker channel and returns without waiting for disk sync. The worker flushes and syncs every `10` batches or `100` ms. Individual segments compact automatically above `1024` MiB.

## Read Isolation

Readers in BenoDB always see a **consistent snapshot** of the table. Once a reader loads a particular version (e.g., `v100`), it will continue to see that state even if newer versions are committed by other clients. This provides **Snapshot Isolation**, which is ideal for long-running analytical queries.

## Cross-table Commit Groups (#156)

OCC and snapshot isolation are **per table**: each manifest commit advances that
table's head. A pipeline that writes a coordinated write-set across several
tables (dimension + facts + edges, say) therefore needs a coordination point so
readers do not observe a partially committed set. That point is a **commit
group**:

```rust
// Stage entries per table (data files written; nothing published), then seal:
let record = benodb::core::table::commit_group::commit_group(
    "s3://bucket/_commit_groups",            // group_root (any object-store URI)
    &[(t_companies.clone(), entries_a), (t_filings.clone(), entries_b)],
).await?;
```

What happens, in order:
1. every member's staged manifest entries are committed on that member's table
   (the usual single-table OCC, PK validation, dedupe and publish);
2. after all members committed, `{group_root}/_commit_groups/<group_id>.json`
   records the group `{group_id, created_ms, members: [{table_uri, version,
   row_count, entry_count}]}`, and `{group_root}/_commit_groups/LATEST.json` is
   replaced with a single atomic PUT — that pointer is the **single coordination
   point**.

**Read contract (the documented guarantee).** A reader that needs an
all-or-nothing multi-table view:
- calls `load_latest_commit_group(group_root)` (Python:
  `benodb.load_latest_commit_group(group_root)`) — or
  `load_commit_group(group_root, group_id)` for a specific group;
- pins each member to its recorded `version`: `Table::at_version(version)` /
  `at_version_owned(version)`, or SQL `FROM t AS OF <version>` /
  `FROM t AT SNAPSHOT <version>` (see `docs/PYTHON_VECTOR_API.md`).

Because `LATEST.json` is updated only after every member committed, such a
reader never observes a partial write-set: it resolves the previous group's
versions until the new group is sealed. Plain per-table readers keep the usual
per-table snapshot isolation (they may see members at different versions — that
is outside the group contract).

**Failure / retry.** If a member's commit fails, the group is not sealed
(`LATEST.json` untouched), so group readers stay on the previous group. Members
that already committed remain at their new versions; re-running the call with
the same entries is idempotent (the staged commit path skips already-registered
file paths).

## Query Execution Concurrency (I/O vs CPU)

BenoDB decouples I/O stream concurrency from CPU compute parallelism:

1. **I/O Pipeline (auto-sized)**: Tokio asynchronously pulls Parquet segments concurrently via non-blocking streams (`buffer_unordered`), bounded automatically by `auto_detect_parallel_readers` (`core::query`). Non-blocking tasks spend the majority of their time awaiting network packets or NVMe block reads without consuming CPU cores.
2. **Compute Pipeline (`RAYON_NUM_THREADS`)**: As segment buffers arrive in memory, Rayon parallelizes CPU-intensive SIMD distance metrics, HNSW graph deserialization, and scalar filters across dedicated OS worker threads.

### Sizing & Tuning Matrix

| Deployment Profile | Machine Specs | `RAYON_NUM_THREADS` (Compute) | Focus |
|:---|:---|:---|:---|
| **Benchmark / Container** | 4 Cores, 4 GB RAM | `2` – `4` | Low memory footprint, zero cache thrashing. |
| **Production Server** | 16 Cores, 32 GB RAM | `8` – `14` | High-throughput mixed analytics and hybrid search. |
| **Cloud Object Store (S3/GCS)** | 8 Cores, 32 GB RAM | `6` | Leaves headroom for Tokio async I/O to hide cloud network latency. |

## Embedded Thread-Safety Contract

When BenoDB runs in process inside a host application, the concurrency surface
is threads and tasks in your process, not network clients. The contract:

### Handle sharing

`Table` is `Send + Sync` (asserted at compile time in
`tests/test_embedded_concurrency.rs`). Clone the handle and move clones to
other threads or tokio tasks freely. All handles on one table share the same
in-process lock set: `maintenance_lock` (a `tokio::sync::RwLock`) serializes
maintenance against writes, and `commit_lock` serializes manifest-advancing
commits per handle. Cross-process writers coordinate through the manifest CAS
protocol described above, not through these in-process locks.

### What blocks what

| Operation | Lock taken | Effect while compaction runs |
|:---|:---|:---|
| Query / scan / vector search | none | Never blocked. Bounded-latency proof: `queries_proceed_with_bounded_latency_during_compaction`. |
| `write_async` / flush | `maintenance_lock.read()` | Queues behind the compaction's write window, then proceeds. |
| `commit_async` | `maintenance_lock.read()` + `commit_lock` | Same queueing; conflict retries re-read the merged head. |
| `compact` / `vacuum` / schema change | `maintenance_lock.write()` | Exclusive against writes and other maintenance. |

The design goal is that background maintenance costs the host throughput, not
availability: reads proceed during compaction, writes pause for the duration
of one compaction job, and nothing deadlocks
(`write_during_compaction_completes_after_it` proves the write completes).

### Python embedding (GIL)

Python bindings release the GIL around every blocking call
(`py.detach(...)` in `src/python/table.rs`), so a long compaction or query on
one thread does not hold the interpreter hostage. Two Python threads may hold
`Table` handles to the same table; the same in-process lock set applies. Do
not fork a process that holds open handles: the WAL and lock files are not
fork-safe.

### Concurrent-writer conflict semantics

Two writers that read the same head and both commit hit the manifest CAS
conflict. The loser retries automatically: it re-reads the new head, merges
its changes, and writes the next version, with randomized backoff, up to 64
attempts on strict V3 row-lineage conflicts. Hosts do not need their own retry
loop for ordinary appends; hosts that need compare-and-swap semantics on
table state should use the coordinator work leases
(`ObjectStoreCoordinator`) rather than hand-rolled retries.

### Scheduling maintenance in an embedded host

Run compaction and index builds on a background task of your own runtime, not
on a request thread. `Table::wait_for_background_tasks_async()` joins the
library's own background work; call it before process exit or before dropping
the last handle so `DaemonShutdownGuard` drains cleanly. The durability
implications of skipping that drain are in
[`DURABILITY_CONTRACT.md`](DURABILITY_CONTRACT.md).

