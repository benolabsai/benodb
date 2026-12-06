# BenoDB — Embedded Production-Readiness Gaps Plan

**Status:** Highest-Priority Gap Remediation Plan (`priority: highest`)
**Progress (this branch):** Gap 1 crash sweeps for compaction/vacuum/index build plus the subprocess `SIGKILL` test already existed; this branch adds the orphan-sweep-after-crash assertion (`tests/test_crash_injection_workload.rs`) and [`docs/DURABILITY_CONTRACT.md`](../docs/DURABILITY_CONTRACT.md). Gap 2 adds the embedded thread-safety contract in [`docs/CONCURRENCY.md`](../docs/CONCURRENCY.md) and the bounded-latency regression tests (`tests/test_embedded_concurrency.rs`). Gap 3 adds the startup staging sweep (`src/core/staging_sweep.rs`), the compaction `TempDirGuard`, the mmap page-cache accounting and shutdown sections in [`docs/RESOURCE_LIMITS.md`](../docs/RESOURCE_LIMITS.md), and the leak-free open/close test. Gap 4 adds sidecar format-version negotiation with Parquet-scan fallback (`is_index_valid`, `unknown_sidecar_format_version_falls_back_to_scan`) and [`docs/SEMVER.md`](../docs/SEMVER.md). Gap 5 adds redacting `Debug` for catalog auth state (`debug_format_redacts_catalog_secrets`) and [`docs/EMBEDDED_SECURITY.md`](../docs/EMBEDDED_SECURITY.md).
**Scope:** Bridges Developer Preview (`v0.17.x`) to production readiness as an **in-process, scale-to-zero embedded library** (Rust and Python).  
**Companion Plans:**  
- [`compliance_and_gateway_security_plan.md`](compliance_and_gateway_security_plan.md) (Track B: Compliance, Gateway Security & Single-Tenant Isolation, `#133`–`#137`)  
- [`production_readiness_plan.md`](production_readiness_plan.md) (WS1–WS5 storage/transaction correctness gates)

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
