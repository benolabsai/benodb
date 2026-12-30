# BenoDB v0.21.0 Beta — Known Issues & Disclosed Boundaries

**Status:** `v0.21.0 Beta` (initial beta release — embedded Rust database engine with Python bindings for SQL, vector, lexical, and graph retrieval over Apache Iceberg and Parquet).

This page lists the explicit scope exclusions, security/isolation boundaries, open tracked defects, and benchmark notes for `v0.21.0 Beta`.

---

## 1. Explicit Scope Exclusions (Not Included in Beta)

- **No distributed high availability (HA) or multi-node consensus:** Coordination is single-table optimistic concurrency control (OCC) against object storage / Iceberg catalogs. Cross-table atomicity is application-managed (see [`CONCURRENCY.md`](CONCURRENCY.md)).
- **Single-process Arrow Flight SQL:** `benodb-flight` serves bounded single-process workloads; distributed query execution is not implemented.
- **No native TLS termination:** Network servers (`benodb-flight`, `bdb-search`, and `benodb-mcp --transport sse`) must run on `127.0.0.1` / a trusted internal network or behind a TLS-terminating reverse proxy (see [SECURITY.md](https://github.com/benolabsai/benodb/blob/main/SECURITY.md)).
- **Opt-in `WalDurability::Async` loss window:** Default `WalDurability::Sync` provides `RPO = 0` (including host loss on remote object stores via immutable `<table>/_wal/<segment>/part-<seq>.arrow` mirrors). Opting into `Async` trades durability for latency with an un-synced tail window of `10` batches or `100` ms.
- **Best-effort security response:** Security issues are handled on a best-effort basis during beta by project maintenance; pin versions and keep backups of authoritative Iceberg/Parquet data.
- **Evolving API / sidecar layouts:** Public `Table`/`Session` APIs and manifest/Iceberg compatibility follow [`SEMVER.md`](SEMVER.md); `BDB_*` config keys, telemetry names, experimental connectors, and sidecar layouts may evolve before `1.0`.
- **Experimental / optional connectors excluded from beta core:** `spark-benodb`, `trino-benodb`, `benodb-gpu-ann`, and live Snowflake External Volume / Open Catalog accounts remain experimental.

---

## 2. Disclosed Security & Isolation Boundaries (`S1`–`S4`)

From the targeted `v0.21.0` source audit of WAL, manifest commit, shared auth, Search REST, MCP, and Flight SQL paths *(note: targeted critical-path review, not a formal audit of all source files)*:

- **S1 — Shared `BDB_API_KEY` is always `admin` (`src/core/auth.rs:179-182`):** A matching API key resolves to `subject: "api-key"` and `roles: ["admin"]`. It offers no per-client identity or scoped revocation. Treat `BDB_API_KEY` as an administrator secret and use JWTs (`BDB_JWT_PUBLIC_KEY` / `BDB_JWT_SECRET`) with distinct `sub` and `roles` claims for multi-user deployments.
- **S2 — Flight SQL transaction isolation under shared API key (`server/flight_sql/src/server.rs:236-252`):** Transaction state keyed by `x-benodb-session-id` is scoped to `hdr:{subject}:{value}`. Two clients sharing `BDB_API_KEY` share subject `"api-key"` and will share transaction state if they reuse the same `x-benodb-session-id`. Always supply a **unique `x-benodb-session-id` per logical connection** or authenticate with distinct JWT subjects.
- **S3 — MCP policy is connector-level schema authorization (`contrib/benodb-mcp/src/server.rs:711-716`):** `guard_schema_writes()` enforces schema write permissions by parsing recognized DDL/DML SQL statements inside the MCP gateway; it is **not** a universal database-wide or row/column-level authorization layer across embedded SQL sessions. Per `guard_schema_writes()`, reads remain unrestricted across schemas in the MCP SQL handler.
- **S4 — Search gateway resolves `.benodb-policy.json` once at startup (`contrib/benodb-search/src/state.rs:48,159-170`):** Policy edits do not take effect in an already-running `bdb-search` process until restart. Live policy reload/invalidation is planned post-beta.

---

## 3. Open Tracked Issues & Targeted Follow-Ups

- **[benodb#200](https://github.com/benolabsai/benodb/issues/200) (planned fix: `v0.21.1`):** Opening a local table through a symlinked root directory mismatches canonicalized paths in `TableBuilder` vs. manifest entries (`path_is_under` returns `false`). With `refine_factor = 1` this fails loudly with `Failed to get segment metadata`; with `refine_factor > 1` the rescore fallback can silently return `recall@10 = 0.0`. **Workaround:** always open local tables using their canonical (`realpath`) directory path.
- **Fixed in `v0.21.0 Beta` (WAL replay schema conformance):** Reopening after an unclean kill with uncommitted rows in variable-length `List<T>` (including variable-length `List<Float32>` vectors) or `Struct<...>` columns previously failed pre-commit SQL queries with `column types must match schema types` due to missing `iceberg.id` child-field metadata on WAL-replayed batches. Fixed in `recover_wal_state()` via recursive zero-copy type conformance (`conform_array_to_type`).
- **Live policy reload for `bdb-search` (S4):** Restart `bdb-search` after `.benodb-policy.json` updates until reload support lands.
- **Pre-existing `TableVectorRouter` per-segment probe budget:** Tracked separately from beta release readiness.

---

## 4. `v0.21.0` Benchmark Notes

- **Higher-dimensional HNSW build time:** Diversity-pruned reverse-edge placement (`44e3d883`) substantially improves 1M/high-D recall (`glove-100 f32` `+3.52 pt` to `0.9866`, `gist-960 f32` `+3.50 pt` to `0.9892`) at the cost of `1.3–2.6×` longer index build times on high-dimensional vectors.
- **`hnsw_tq4` on Cohere 10M (768-D):** Unrescored `rf=1` throughput improves `2.40×` with a top-10 recall shift (`0.8521 → 0.8331`); `rf=4` holds recall flat (`0.9688–0.9882`) at `1.75–2.10×` higher throughput.
- **Single-threaded / competitive context:** BenoDB leads throughput across general-purpose DBs in the 20k CPU matrix; dedicated C++ ANN libraries (`faiss`, `hnswlib`) remain faster for small fully in-memory datasets without SQL, Iceberg storage, or hybrid retrieval. See [`benchmarks/results/BENCHMARK_REPORT.md`](https://github.com/benolabsai/benodb/blob/main/benchmarks/results/BENCHMARK_REPORT.md).

---

## 5. Reporting Bugs

Use the [Beta Bug Report template](https://github.com/benolabsai/benodb/blob/main/.github/ISSUE_TEMPLATE/bug_report.md) and include BenoDB version, OS/arch/CPU features, storage URI scheme, index algorithm/`refine_factor`, redacted `BDB_*` env vars, and a minimal reproducible example.
