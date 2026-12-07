# BenoDB — Embedded Production-Readiness Gaps Plan

**Status:** Highest-Priority Gap Remediation Plan (`priority: highest`)
**Progress (this branch):** Gap 1 crash sweeps for compaction/vacuum/index build plus the subprocess `SIGKILL` test already existed; this branch adds the orphan-sweep-after-crash assertion (`tests/test_crash_injection_workload.rs`) and [docs/DURABILITY_CONTRACT.md](https://github.com/benolabsai/benodb/blob/main/docs/DURABILITY_CONTRACT.md). Gap 2 adds the embedded thread-safety contract in [docs/CONCURRENCY.md](https://github.com/benolabsai/benodb/blob/main/docs/CONCURRENCY.md) and the bounded-latency regression tests (`tests/test_embedded_concurrency.rs`). Gap 3 adds the startup staging sweep (`src/core/staging_sweep.rs`), the compaction `TempDirGuard`, the mmap page-cache accounting and shutdown sections in [docs/RESOURCE_LIMITS.md](https://github.com/benolabsai/benodb/blob/main/docs/RESOURCE_LIMITS.md), and the leak-free open/close test. Gap 4 adds sidecar format-version negotiation with Parquet-scan fallback (`is_index_valid`, `unknown_sidecar_format_version_falls_back_to_scan`) and [docs/SEMVER.md](https://github.com/benolabsai/benodb/blob/main/docs/SEMVER.md). Gap 5 adds redacting `Debug` for catalog auth state (`debug_format_redacts_catalog_secrets`) and [docs/EMBEDDED_SECURITY.md](https://github.com/benolabsai/benodb/blob/main/docs/EMBEDDED_SECURITY.md).
**Scope:** Bridges Developer Preview (`v0.17.x`) to production readiness as an **in-process, scale-to-zero embedded library** (Rust and Python).  
**Companion Plans:**  
- [`compliance_and_gateway_security_plan.md`](compliance_and_gateway_security_plan.md) (Track B: Compliance, Gateway Security & Single-Tenant Isolation, `#133`–`#137`)  
- [`production_readiness_plan.md`](production_readiness_plan.md) (WS1–WS5 storage/transaction correctness gates)  

**Last reviewed:** 2026-12-04. An external review of `v0.17.4` assessed the codebase as an embedded library. Its findings are reconciled onto the tracks below in [Track A2](#track-a2-2026-12-04-external-embedded-review). The review verdict matches section 0: the storage and index architecture is the strongest part, and the open risk is proof of lifecycle behavior under real application conditions.

---

## 0. Framing: Embedded Library vs. Server Service

BenoDB's primary deployment mode is an **in-process, scale-to-zero embedded library** inside a host application. Multi-node HA, service TLS, and exposed network ports apply only when running optional server gateways (`benodb-flight`, `bdb-search`) or the `benodb-enterprise` Coordinator (tracked separately in [`compliance_and_gateway_security_plan.md`](compliance_and_gateway_security_plan.md)).

This plan tracks the five embedded-library production-readiness gaps: crash/compaction recovery at scale ([#128](https://github.com/benolabsai/benodb/issues/128)), concurrency/non-blocking maintenance contracts ([#129](https://github.com/benolabsai/benodb/issues/129)), resource isolation/shutdown cleanup ([#130](https://github.com/benolabsai/benodb/issues/130)), `1.0` semver/sidecar compatibility ([#131](https://github.com/benolabsai/benodb/issues/131)), and in-process credential/telemetry hygiene ([#132](https://github.com/benolabsai/benodb/issues/132)).

---

## Track A: Embedded Library Production-Readiness Gaps

### Gap 1: Scale-Bounded Crash & Compaction Recovery (`10M–100M+`)
- **Current State:** `PendingCommit` state machine (`src/core/table/write.rs`), segmented WAL recovery, `FileBasedLock` CAS, and 1M-vector concurrency/lifecycle tests exist. Advisory Puffin/CSR sidecars are recoverable via `recover_indexes_async`.
- **Gap:** Compaction recovery, interrupted index-build cleanup, and catalog/object-store failure recovery are not yet verified in the lifecycle stress suite at 10M–100M+ scale. Host applications also lack an explicit durability contract stating what survives process `SIGKILL` versus what must be rebuilt.
- **Target Deliverables:**
  - Fault-injected interrupted-compaction + `SIGKILL` recovery tests at 10M+ scale (verifying zero data loss, zero resurrected deletes, and clean orphan cleanup).
  - Published durability-vs-reconstructible contract for host applications.

### Gap 2: Explicit Concurrency, Thread-Safety & Non-Blocking Maintenance Contract
- **Current State:** `Table` coordinates flushes, `rewrite_data_files`/`compact`, and vacuum via `maintenance_lock`, `commit_lock`, and `index_build_gate`.
- **Gap:** Calling `compact()` takes `maintenance_lock.write()`, and heavy indexing contends on `index_build_gate` permits, which can stall application writes/flushes inside the same process. Thread-safety (`Send`/`Sync`), multi-handle sharing, and concurrent-writer conflict semantics are not codified as a host integration contract.
- **Target Deliverables:**
  - Documented thread-safety and multi-writer embedding contract for Rust and Python (`Table` sharing, GIL release, conflict retries).
  - Non-blocking / decoupled maintenance scheduling (or bounded-pause compaction/indexing) with regression tests ensuring read/query latency stays bounded during background maintenance.

### Gap 3: Resource Isolation, Scratch-Disk Cleanup & Predictable Shutdown
- **Current State:** `BDB_CACHE_GB` bounds decoded Moka caches, `DiskCache` sweeps within a disk budget, and `DaemonShutdownGuard` drains background daemons on drop/`shutdown_async()`.
- **Gap:** `mmap`-backed `.codes` and `.graph_v2.csr.*` sidecars consume OS page cache outside `BDB_CACHE_GB`, and interrupted segment builds/compactions can leave temp staging artifacts (`temp_dir` / `local_staging_dir`) or open FDs behind.
- **Target Deliverables:**
  - Deterministic cleanup of staging/temp directories on panic, error, or startup sweep.
  - Documented memory-accounting contract (`BDB_CACHE_GB` heap vs. OS page-cache `mmap` footprint), FD bounds, and leak-free `shutdown_async()` verification under repeated open/close cycles.

### Gap 4: `1.0` Semver, Rust/Python API Stability & Sidecar Format Compatibility
- **Current State:** `v0.17.x` is marked Developer Preview, where APIs, config schemas, and Puffin/CSR sidecar layouts may change between releases.
- **Gap:** Embedded host applications tie library upgrades to their own release and rollback cycles; breaking API changes or unreadable sidecar versions block safe rollouts/rollbacks.
- **Target Deliverables:**
  - Semver policy for Rust/Python public APIs ahead of `1.0`.
  - Explicit Puffin / `graph_v2` format version negotiation, forward-compatible fallback to Parquet scans on unrecognized sidecar versions, and cross-version upgrade/rollback tests.

### Gap 5: In-Process Credential Hygiene & Telemetry/Log Scrubbing
- **Current State:** Catalog/object-store credentials flow through host env/config; queries emit `tracing`/OTel spans, Prometheus `/metrics`, and error strings.
- **Gap:** Query literals, filter predicates, and catalog/object-store secrets must be guaranteed never to leak into logs, OTel spans, `/metrics`, or error messages, and host-process IAM (`s3:GetObject` detached overlays) needs explicit verification.
- **Target Deliverables:**
  - Automated log/span/error redaction tests for credentials, tokens, SQL string literals, and search payloads.
  - Documented host-IAM and secret-passing best practices for embedded deployments.

---

## Track A2: 2026-12-04 External Embedded Review

An external review dated 2026-12-04 assessed `v0.17.4` as an in process embedded library rather than a server. Its verdict matches section 0: the storage and index architecture is the strongest part, and the remaining risk is evidence that the commit, WAL, maintenance, and shutdown paths compose correctly under real application conditions (concurrent handles, process termination, storage faults, and ongoing maintenance). The review classes the engine as an advanced developer preview whose production safety is not yet established across all supported configurations.

The review's highest value recommendation is not a feature. It is a targeted audit that traces the public `Table` write path through acknowledgement, publication, recovery, and cleanup, and converts each P0 finding into a source location and a required patch. This track records that audit scope and folds each finding onto the existing Gaps in Track A.

### P0 findings and source anchors

| P0 area | Source anchors | Gap it belongs to |
|---|---|---|
| Single durability contract | `src/core/wal.rs` mirror sync barrier and `restore_from_mirror`; `prune_committed_segments`; `src/core/table/builder.rs` WAL recovery | Gap 1 |
| Commit state machine | `CommitPhase` (`PendingCommit`) in `src/core/table/mod.rs`; `src/core/table/write.rs`; `src/core/manifest/manager/commit.rs` | Gap 1 |
| Writer coordination | `src/core/lock.rs` (`FileBasedLock`, CAS versus non CAS release); `BDB_ALLOW_NON_CAS_COORDINATION` | Gap 2 |
| Maintenance lifecycle | `src/core/maintenance.rs` (`expire_snapshots`, vacuum commit lock); `src/core/manifest/manager/commit.rs` (vacuum grace period) | Gap 1 and Gap 3 |

### P0.1 The durability contract is stated three different ways

The code shipped a bucket mirror. For a remote table the WAL uploads each sync barrier to `<table>/_wal/` before the barrier acknowledges, and `BDB_WAL_DIR` now selects the staging location, not durability (`CHANGELOG.md` and `docs/RECOVERY_RUNBOOK.md` describe this). Two documents still state the older contract:

- `docs/CONCURRENCY.md` (Write-Ahead Log section) says a remote table requires a persistent `BDB_WAL_DIR` and that the default `/tmp/benostream_wal` breaks the `WalDurability::Sync` RPO = 0 guarantee.
- `docs/PRODUCTION_READINESS_ASSESSMENT.md` (verdict table and Durability Invariant) says remote host loss RPO=0 requires pointing `BDB_WAL_DIR` at a persistent volume.

Both statements predate the mirror and contradict `docs/RECOVERY_RUNBOOK.md`, which describes the bucket copy as authoritative and staging as disposable. A reader cannot tell which contract the engine actually provides.

Deliverable: reconcile the three documents to one contract, and state the failure model in the public API (process crash versus machine loss, and what each backend provides). Do not claim RPO=0 for a backend until the acknowledgement path, the recovery path, and the storage configuration have been tested together.

Required tests at the public API level, extending `tests/test_m2_commit_state_machine.rs` and the `tests/test_crash_injection*.rs` family:

| Failure | Required result |
|---|---|
| Process killed after an acknowledged write | Write recovered |
| Process killed during WAL append | Complete acknowledged records recovered, partial record handled safely |
| Process killed after manifest commit, before WAL prune | No duplicate rows |
| Local staging lost, bucket intact | Recovery matches the stated guarantee |
| Mirror upload fails | No false acknowledgement |
| Disk full during WAL sync | Error returned, table remains recoverable |

### P0.2 Prove the commit state machine end to end

`CommitPhase` moves through `Staging`, `ManifestCommitted`, and `IcebergPublished`. For each phase the audit must record which files exist, which are authoritative, which retries are safe, what a concurrent reader observes, and what a crash leaves behind to clean up. The hard cases are retries after partial success (a commit succeeds but a later publication step errors and the caller retries), a second writer committing between the original read and publication, a restart while a commit is pending, and a writer that loses its lease after preparing files but before publication. The requirement is exactly once logical effects, not exactly once execution.

### P0.3 Match writer coordination to the storage backend

`src/core/lock.rs` separates strict conditional write locking on cloud stores from an optimistic fallback on local and non CAS backends. Define which backends support concurrent writers, refuse unsupported configurations unless the caller opts in explicitly (`BDB_ALLOW_NON_CAS_COORDINATION`), and verify fencing at the publication boundary rather than only at lease acquisition. A stale writer must not publish after it loses its lease. Test two independent `Table` handles in one process separately from multiple processes, so a single process embedded application does not need to reason about lease internals to avoid conflicting writes.

### P0.4 Make maintenance safe for in flight readers

Trace `expire_snapshots`, vacuum, and `remove_orphan_files` against a reader that pinned an older snapshot while compaction rewrote files and maintenance expired the old references. Establish the definition of an in flight reference, confirm the grace period (`vacuum_min_file_age_secs`) and the live set re validation cover it, and prove that no valid reader, committed snapshot, or recoverable transaction loses a file it needs. Automate overlapping read, write, compact, expire, and vacuum sequences in `tests/test_maintenance_invariant.rs` and `tests/soak.rs`.

### P1 findings folded into the existing Gaps

- Embedded lifecycle (open and close, multiple handles, background task ownership, async runtime ownership, cancellation, reopen after a failure) maps to Gap 2 and Gap 3. Add an open, write, build index, close, reopen, query round trip test, repeated with shutdown during active indexing and during a pending flush.
- Resource bounds (memory, disk, task and queue growth, query backpressure, cache eviction, shutdown wait) map to Gap 3. The embedded case matters more than the server case because a spike ends the host application, not just a tenant.
- Index correctness as a database invariant (indexed result equals the authoritative scan across insert, delete, update, deletion vector, snapshot rollback, schema evolution, corrupt sidecar, interrupted build, and compaction) maps to the WS1 oracle in the companion `production_readiness_plan.md`.
- Corruption and error boundary maps to Gap 4. A no panic gate is not a corruption safety guarantee. Fuzz the externally reachable decoders, confirm a corrupt sidecar falls back to the authoritative scan, and confirm a failure does not leave partially initialized index state.
- Support surface and release qualification map to Gap 4 and the release gates in `docs/SUPPORT_MATRIX.md`. Qualify the supported core (CPU, local persistent storage, documented catalogs, single process, defined concurrent handle behavior) as the primary production target, and qualify remote storage and multi process writing separately rather than treating every build as equally mature.

### Exit criterion for this track

A source level audit note that lists, for each P0 area, the file and function, whether the finding is a defect or a missing safeguard, and the patch or test that closes it. The durability contract documents agree with the shipped WAL mirror behavior.

