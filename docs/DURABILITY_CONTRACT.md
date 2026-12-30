# Durability Contract for Embedded Hosts

BenoDB runs inside your process. There is no server to restart for you, so the
library states plainly what a `SIGKILL` destroys, what the next open rebuilds,
and what you must provision yourself. Read this before you deploy; every claim
here is backed by a named mechanism and, where it exists, a test in the
repository.

## What survives a process kill

An acknowledged write survives `SIGKILL` when the table runs with
`WalDurability::Sync` (the default). The write path appends the batch to a
rotated WAL segment file and runs `fdatasync` on that segment before the call
returns. A kill after the acknowledgement therefore lands on a synced file, and
the next `Table::new_async` replays it. The subprocess test
`pillar2_subprocess_sigkill_sustained_sync_writes` in
`tests/test_m2_commit_state_machine.rs` kills a child process mid-stream and
asserts every acknowledged row id is present after recovery.

Committed snapshots survive independently of the WAL. The manifest commit is a
single atomic create-if-not-exists (`PutMode::Create`) on
`_manifest/v<N>.json`, so a snapshot becomes visible all at once or not at all.
There is no torn manifest: the crash-injection sweep
(`tests/test_crash_injection_workload.rs`) aborts writes, deletes, compaction,
vacuum, and index builds at all 14 named boundaries and asserts after each one
that the row set is exactly the pre-commit or post-commit set, never a mix,
never duplicated, and never with a deleted row resurrected.

## What the next open reconstructs

Three artifact classes are reconstructible rather than durable, and the library
rebuilds them without operator action:

1. **Index sidecars.** Puffin containers and `graph_v2` CSR sidecars are
   derived state. `Table::recover_indexes_async()` (also exposed as the SQL
   action `recover_indexes()` and as `Table.recover_indexes()` in Python)
   rebuilds any index whose sidecar is missing or partial. A query that runs
   before recovery completes falls back to a Parquet scan and returns correct
   results at flat-scan speed.
2. **Uncommitted WAL tail.** Batches that were synced but whose manifest commit
   had not happened at kill time replay on the next open. The commit protocol
   prunes a WAL segment only after every transaction id in it appears in the
   durable manifest (`benodb.committed_wal_tx`), so replay is idempotent.
3. **Scratch staging directories.** Segment builds stage under
   `<temp>/benodb_staging/<uuid>` and compaction under
   `<temp>/benodb_compact_<uuid>`. A `Drop` guard removes the compaction
   directory on every error or panic path, and the startup sweep
   (`src/core/staging_sweep.rs`) reclaims directories a `SIGKILL` bypassed,
   once the directory is older than six hours. The six hour threshold is not
   tunable caution: a 100M cluster build legitimately holds its staging
   directory for hours, and age is the only cross-process liveness signal
   available.

## What is lost, and what you must provision

* **`WalDurability::Async` unacked window.** The async policy batches syncs
  (`10` batches or `100` ms). A kill loses the
  batches accepted since the last sync. That is the trade the policy sells:
  lower write latency, a nonzero recovery point objective. Use `sync` when a
  lost acknowledged write is unacceptable.
* **Remote WAL mirror vs. local staging.** For `s3://`, `gs://`, `az://`, and
  `abfs://` tables, the local WAL directory (`BDB_WAL_DIR`,
  `TableBuilder::with_wal_dir()`, or the default `/tmp/benodb_wal_staging/...`)
  is **staging only**. Every batch is uploaded to immutable
  `<table>/_wal/<segment>/part-<seq>.arrow` objects in the table's bucket before
  `WalDurability::Sync` acknowledges it, and startup restores any segment the
  bucket holds and staging does not (failing closed if remote WAL recovery
  cannot complete). A host or container loss therefore does not discard
  acknowledged `Sync` writes; `BDB_WAL_DIR` affects only recovery download
  volume and local staging I/O. See `docs/RECOVERY_RUNBOOK.md` and
  `docs/CONCURRENCY.md`.
* **Cross-table atomicity.** A commit covers one table. There is no
  multi-table transaction and no distributed consensus. Two tables that must
  move together need an application-level protocol.

## The host's side of the contract

1. Place `BDB_WAL_DIR` (or `TableBuilder::with_wal_dir()`) on fast local disk
   when running high-throughput remote ingests so staging does not compete with
   `/tmp` tmpfs or the page cache; durability for remote tables comes from the
   object-store mirror (`<table>/_wal/<segment>/part-<seq>.arrow`).
2. Call `shutdown_async()` (or drop the last `Table` handle) on graceful
   exit. The `DaemonShutdownGuard` drains background workers; a `SIGKILL` skip
   is safe but leaves the replay and sweep work to the next open.
3. Treat `recover_indexes_async()` as part of warmup if you serve queries
   immediately after open. Correctness never depends on it; recall and latency
   do.
4. Size the temp volume for staging. Compaction and index builds write their
   full working set through `<temp>`; `TMPDIR` redirects the
   cluster build spill to a storage volume when `/tmp` is a sized tmpfs.

## Boundary summary

| Artifact | On `SIGKILL` | Restored by |
|:---|:---|:---|
| Acked `sync`-mode write | Survives (fdatasync before ack) | WAL replay on next open |
| Committed manifest snapshot | Survives (atomic create) | Nothing needed |
| Index sidecars | Reconstructible | `recover_indexes_async()` |
| Synced-but-uncommitted WAL tail | Reconstructible | WAL replay, idempotent |
| Async-mode unacked batches | Lost | None (policy trade) |
| Remote WAL staging in `/tmp` default | Local staging discarded; restored from bucket mirror | `<table>/_wal/<segment>/part-<seq>.arrow` |
| Scratch staging directories | Leaked until swept | `Drop` guard, startup sweep |
