# BenoDB v0.17.4 — Stabilization & Hardening Plan

> The filename is historical: this plan opened during the v0.17.3
> stabilization pass, but v0.17.3 is already released and every change
> below lands in **v0.17.4**.

**Sources:**
- External Codebase Review (`v0.17.3`, `HEAD` `6229fa0d`)
- Direct Architectural Source Audit (`src/`, `crates/benodb-iceberg/`, `benodb-gpu-ann/`, `server/`, `contrib/`)

**Scope:** Engineering stabilization across transaction/manifest integrity, concurrency, coordinator recovery, Iceberg/delete correctness, security/auth surfaces, GPU parity, observability, resource isolation, and incremental maintainability—without a major architectural rewrite.

---

## Already Completed in This Pass

- **WAL `MAX_TRACKED_WAL_TX` Hardening:**
  - Added `WriteAheadLog::sealed_txs()` (`src/core/wal.rs`), `CommitMetadata::pinned_wal_tx` (`src/core/manifest/manager.rs`), and pinned-TX retention in `ManifestManager::commit()` (`src/core/manifest/manager/commit.rs`) so unpruned local sealed WAL segments keep their committed TX IDs in `benodb.committed_wal_tx` across arbitrary commit counts.
  - Added immutable `_manifest/wal_tx_archive_*.json` batch rollover (`benodb.wal_tx_archive`) and recovery resolution (`ManifestManager::resolve_archived_wal_txs()` in `src/core/manifest/manager/load.rs`, wired into `TableBuilder::build_async()` and `Table::stage_and_commit_manifest_async()`), plus non-wedging warn-and-retry handling in `finish_pending_commit_tail_async()`.
  - Added regression tests `test_wal_tx_pinning_and_archive_across_over_512_commits` and `pillar4_wal_prune_failure_across_over_256_commits_no_duplicate_replay`.
- **REST Catalog Loopback Proxy Bypass:**
  - Added `catalog_http_client_with_options(no_proxy)` (`src/core/catalog/mod.rs`) and `RestCatalogClient::with_no_proxy()` (`src/core/catalog/rest.rs`) and wired it into `pillar1_axum_rest_catalog_409_conflict_requirements_and_diverged_location` (`tests/test_m2_commit_state_machine.rs`).
- **Workstream 1 (Transaction, Manifest & Coordinator Integrity):**
  - Unified `ManifestManager` tiering via `write_tiered_manifest_list` + `cleanup_uncommitted_files` (`commit_imported_entries`, `commit_synced_snapshot`) and preserved full manifest metadata via `Manifest::next_version_from` (`update_schema`, `update_partition_spec`, `update_index_specs`, `rollback_to_snapshot`).
  - Hardened `ManifestManager::vacuum` (direct store `head` probe on `NotFound` version gaps while keeping corrupt manifests fail-closed, `collect_referenced_files` with path relativization, cache invalidation) and fixed `Maintenance::{new, expire_snapshots, remove_orphan_files}` (`base_path = ""` for `PrefixStore`, retention of delete files, `table_indexes`/shards, and shared `manifest_list_path`).
  - Scoped file-level `DeletionVector` attachment by `referenced_data_file` in `load_all_entries`, `load_avro_manifest`, `HybridReader::load_merged_deletes`, and `ManifestManager::commit`.
  - Hardened `Table::merge` (`ensure_writable()`, `maintenance_lock.write()`, `flush_unlocked_async()`, `commit_lock`, `acquire_pk_publication_lock` + synchronous `release().await`, `CommitMetadata` `expected_version`/`require_remove_paths_exist`/`publication_fence`), added equality-delete filtering + Iceberg V3 `_row_id`/`_last_updated_sequence_number`/`first_row_id` tracking in `MergePlanner::execute_merge`, and preserved prior cluster index shards in `rebuild_cluster_index_with_target` for time travel and rollback.
  - Separated long-lived daemon loops (`daemon_tasks` + `DaemonShutdownGuard` / `shutdown_async()`) from finite `background_tasks` so `wait_for_background_tasks_async()` / `drop_index()` never deadlocks with `start_streaming_flush_task`, `start_detached_sync_worker`, or `spawn_iceberg_observer`, and tracked `auto_warmup` in `background_tasks`.
  - Added `ClaimOutcome::{Claimed, Busy, AllCompleted}` to `WorkCoordinator` / `ObjectStoreCoordinator::try_claim`, bounded `Busy` backoff retry + snapshot publication + locks in `ingest_coordinated_units_async`, and manifest-atomic `work_unit_id` (`benodb.committed_work_units`) idempotency for crash-after-`PutMode::Create` recovery.
  - Documented single-table OCC + at-least-once work-lease boundaries in `docs/CONCURRENCY.md` and added adversarial tests in `tests/test_workstream1_integrity.rs` plus unit tests in `commit.rs`, `maintenance.rs`, and `coordinator.rs`.
- **Workstream 2 (Iceberg Interop, Delete Correctness, SQL Pushdown & Caches):**
  - Aligned `benodb_iceberg::catalog::TableRequirement` to the REST spec's `"type"` tag (it used `"requirement"`, so `SpecCatalog::commit_table` could not parse requirements built by the crate) and added wire-shape/round-trip tests.
  - Multi-column equality deletes: `EqualityDelete` now carries `(columns, values)` tuples; `load_equality_deletes`, the projection lists in `scan/mod.rs`/`filter.rs`/`merge.rs`, and both mask appliers AND all key columns so a row is deleted only on a full-tuple match. Single-column behavior is unchanged (regression-tested).
  - `ClusterIndex` eligibility now disables the fast path whenever the authoritative `manifest.delete_files` (which includes equality deletes) or any per-entry delete view is non-empty.
  - Detached overlays are enforced read-only: `Table::read_only` blocks every write path in `ensure_writable()`, mount sets it, and `TableBuilder::build_async` restores the marker, the upstream `data_store`, and the manifest's sort order when reopening an overlay from storage.
  - `import_iceberg_snapshot` links delete files **globally** after all manifests are read (independent writers place deletes in other manifests) and scopes deletion vectors to their `referenced_data_file`; extracted `link_delete_files` with cross-manifest and DV-target tests.
  - `VectorSearchOptimizer` places the pushed filter **below** the top-k merge (pre-LIMIT), drops the scan's row cap when a filter exists, and skips the rewrite when a filter column is outside the scan projection instead of mis-filtering.
  - `expr_to_sql` only pushes an OR down when every disjunct targets the same column; `Table::read_segment_expr` applies pushed predicates on version-0 handles instead of returning unfiltered rows.
  - Puffin centroids are column-scoped: writers record `column` on header blobs, readers select by column (legacy untyped blobs still load), and `load_centroids_from_puffin` takes the column so multi-vector tables route correctly.
  - `invalidate_table_caches` scope-evicts byte, Parquet-bytes/metadata, block, bloom, analyzer, position-delete, full-delete, and equality-delete caches alongside the index caches.
  - Verified: `cargo test --lib` (535 passed), `cargo clippy --lib --tests` clean, detached-overlay/multi-vector/pgvector/sql-multi suites pass, and a live Spark→RustFS→BenoDB read of an 18,404-row table (detached overlay, append/delete/compaction lifecycle) completed end-to-end.
- **Workstream 3 (Security, Policy Enforcement & Server Surface Hardening):**
  - SSRF guard now rejects IPv4-mapped IPv6, IPv6 unique-local (`fc00::/7`), IPv6 link-local (`fe80::/10`), CGNAT (`100.64.0.0/10`), `0.0.0.0/8`, `localhost.` and `*.localhost`, and resolves domains to reject any that land on internal space; regression tests cover each range.
  - Untrusted/server connector permissions enforce `no_access_schemas` over the write allowlist **and** the `scratch` fallback, and a corrupt/unreadable policy now fails closed (`read_schemas_all = false`, no writes) instead of degrading to the no-policy floor; the existing malformed-policy test was updated to the stricter contract.
  - `iceberg_rest` binds `127.0.0.1` by default, refuses a non-loopback bind without credentials, and enforces bearer/`ApiKey`/`api-key` auth on catalog routes (health and metrics stay public).
  - MCP SSE enforces the same credentials (`Authorization`, `api-key`, or `?api_key=` for EventSource) and refuses non-loopback binds without credentials; `bind_is_loopback` is unit-tested.
  - The `gateway` PoC requires `BDB_GATEWAY_ALLOW_DEV=1`, is loopback-only, and refuses to start otherwise.
  - Flight SQL transaction state is keyed per session (`x-benodb-session-id`, else peer address) instead of one global `TransactionState`, so one client's COMMIT can no longer publish another client's staged statements; concurrency isolation test added.
  - Completed the `BenoStream*` → `BenoDb*`/`BenoDB` rename across Rust sources, docs, examples, configs, and packaging (lowercase storage/serde keys such as `benostream:tx_id` are unchanged for wire compatibility).
- **Documentation & Feature Comment Alignment:**
  - Standardized `benodb.committed_wal_tx` and `benodb:tx_id` / `benodb:seq` across `docs/CONCURRENCY.md`, `docs/PRODUCTION_READINESS_ASSESSMENT.md`, `docs/RECOVERY_RUNBOOK.md`, and `docs/architecture/ADR_008_PENDING_COMMIT_STATE_MACHINE.md`.
  - Updated the stale `no-panic` feature comment in `Cargo.toml` to reflect the active CI zero-site baseline and hard gate.

---

## Architectural Code Review Findings (Verified in Source)

The core architectural separation (`benodb-iceberg`, OCC `ManifestManager`, segmented WAL, derived-state indexes, and out-of-core readers) is sound, but direct source inspection surfaced concrete bugs and structural seams across layers:

### A. Manifest, Tiering & Garbage Collection Bugs
1. **Inline vs. `manifest_list_path` Divergence (`src/core/manifest/manager/commit.rs`):**
   - `commit_imported_entries` (`L875-889`) and `commit_synced_snapshot` (`L997-1013`) write `entries` inline while preserving `current_manifest.manifest_list_path`. On reads, `load_all_entries` loads the old manifest list plus inline entries (resurrecting retired/compacted upstream files on sync); on the next append `commit()`, `final_entries` is reset to `Vec::new()`, silently dropping inline index updates.
2. **Metadata-Only Manifest Commits Drop State (`src/core/manifest/manager/{schema,partition}.rs`):**
   - `update_schema` (`schema.rs:45-58`) constructs a fresh `Manifest::new_with_spec` without copying `properties` (losing `benodb.committed_wal_tx`, `benodb.wal_tx_archive`, `benodb.embedding.*`), `partition_specs`, `default_spec_id`, `sort_orders`, `default_sort_order_id`, or `table_indexes`.
   - `update_partition_spec` (`partition.rs:25-68`) drops `partition_specs` history, `sort_orders`, `default_sort_order_id`, `last_column_id`, and `table_indexes`, and updates `LATEST_VERSION_CACHE` non-monotonically.
   - `update_index_specs` (`schema.rs:280-292`) similarly drops `table_indexes`, `partition_specs`, `default_spec_id`, `sort_orders`, `default_sort_order_id`, and `last_column_id`.
3. **Vacuum & Duplicate Maintenance Path Hazards:**
   - `ManifestManager::vacuum` (`commit.rs:1226-1227`) checks `e.downcast_ref::<object_store::Error>()` on errors already stringified by `load_version`, so version gaps abort vacuum; `active_files` (`L1257, 1342`) inserts un-relativized `del.file_path`, risking deletion of full-URI delete files compared against store-relative `store.list(None)` paths (`L1372`).
   - Duplicate `Maintenance::{expire_snapshots, remove_orphan_files}` (`src/core/maintenance.rs:18-90`) double-prefixes remote URI paths (despite `PrefixStore`), locks an unused `_manifest/commit.lock`, and collects only `entry.file_path` and `entry.index_files` (omitting `delete_files`, `table_indexes`, and `manifest_list_path`).

### B. Concurrency, Background Task Lifecycle & Coordinator Bugs
1. **Unchecked `Table::merge` (`src/core/table/merge.rs:27-168`):**
   - Acquires no `maintenance_lock`, `commit_lock`, or `pk_validation_lock`, commits via `CommitMetadata::default()` (no `expected_version`, `require_remove_paths_exist`, or `publication_fence`), and omits V3 row-lineage tracking and `load_equality_deletes()`.
2. **Background Worker Shutdown & Deadlock (`src/core/table/mod.rs:429-506, 666-677`):**
   - `start_streaming_flush_task` (and `start_detached_sync_worker` in `detached.rs`) terminates only when `Arc::strong_count(&bg_table.autocommit) == 1`. Calling `wait_for_background_tasks_async()` under `maintenance_lock.write()` (e.g., `drop_index`, `rebuild_cluster_index_with_target`) hangs if a long-lived background worker is running, and multiple background clones prevent `strong_count` from ever reaching `1`. `Table::drop` warns without cancelling tasks, and `TableBuilder::build_async` (`builder.rs:591-596`) spawns `auto_warmup` untracked outside `background_tasks`.
3. **Coordinator Premature Exit (`src/core/table/coordinator.rs:185-213`, `src/core/table/ingest.rs:410-418`):**
   - `ObjectStoreCoordinator::claim()` returns `Ok(None)` both when all units are done and when remaining units are leased by peer workers; `ingest_coordinated_units_async` immediately `break`s on `leases.is_empty()` instead of waiting/retrying until completion.

### C. Iceberg Boundary, Delete Application, SQL Pushdown & Cache Consistency
1. **Spec Catalog Serde Tag Mismatch (`crates/benodb-iceberg/src/catalog.rs:22` vs `src/core/catalog/common.rs:17`):**
   - `benodb_iceberg::catalog::TableRequirement` uses `#[serde(tag = "requirement")]`, whereas `src/core/catalog/common.rs` (and `spec.rs:141-147` consumers) expects `#[serde(tag = "type")]`.
2. **Delete-File & Detached Overlay Gaps:**
   - `ClusterIndex` eligibility (`src/core/table/read.rs:754-755`) checks only `e.delete_files.is_empty()`, ignoring `equality_delete_files` and `manifest.delete_files`.
   - `HybridReader::load_equality_deletes` (`src/core/reader/delete.rs:430-460`) skips multi-column equality deletes (`equality_ids.len() > 1`), leaving matching rows visible.
   - `Table::import_iceberg_snapshot` (`src/core/table/catalog.rs:548-605`) links delete files only within individual manifests by `partition_values`; `Table::mount_external_iceberg` (`detached.rs:231-310`) lacks read-only write guards in `ensure_writable()`, and `TableBuilder::build_async` (`builder.rs:535-598`) hardcodes `sort_order: None` and does not restore `DetachedOverlayCatalog` (`data_store`).
3. **SQL Optimizer & Filter Bypass Bugs:**
   - `VectorSearchOptimizer` (`src/core/sql/optimizer/vector_search/plan_rewriter.rs:111-114`) attaches `FilterExec` above `VectorMergeExec` (post-`LIMIT` filtering).
   - `expr_to_sql` (`src/core/sql/mod.rs:662-688`) assigns `left_parts[0].0` on `OR` predicates and drops unsupported operators.
   - `Table::read_segment_expr` (`src/core/table/read.rs:1437`) skips `planner.filter_expr` post-filtering whenever `manifest_version == 0`.
4. **Multi-Column Puffin Centroids & Scoped Cache Invalidation:**
   - `HnswIvfIndex::load_centroids_from_puffin` (`src/core/index/hnsw_ivf.rs:3181-3220`) calls `read_blob_by_type(PUFFIN_BLOB_HNSW_IVF_CENTROIDS)` without column filtering, loading the first vector column's centroids on multi-vector tables.
   - `invalidate_table_caches` (`src/core/cache.rs:901-933`) leaves `BYTE_CACHE`, `PARQUET_BYTES_CACHE`, `PARQUET_META_CACHE`, `BLOCK_CACHE`, `BLOOM_FILTER_CACHE`, `POSITION_DELETE_CACHE`, `FULL_DELETE_FILE_CACHE`, `EQUALITY_DELETE_CACHE`, and `ANALYZER_META_CACHE` populated.

### D. GPU Stack Duplication & Thread Context Bug
1. **`benodb-gpu-ann` CUDA Kernel Mismatch (`benodb-gpu-ann/src/backend/cuda.rs:173-182`):**
   - Requests `"batch_l1_distance_kernel"` from `benodb-gpu-ann/src/kernels/cuda/batch_distance.cu`, which defines only `batch_l2_distance_kernel`, `batch_cosine_distance_kernel`, and `batch_inner_product_kernel`.
   - `ComputeContext::to_gpu_ann_context` (`src/core/index/gpu.rs:1517-1544`) silently falls back to `auto_detect()` on failure and duplicates `src/core/index/gpu.rs` + `nvrtc.rs`.
   - `set_thread_gpu_context` (`src/core/index/gpu.rs:1760-1762`) mutates `*GLOBAL_GPU_CONTEXT.write()` globally rather than thread-local state.

### E. Security, Auth & Server Exposure Gaps
1. **SSRF Validation Gaps (`src/core/storage.rs:270-323`):**
   - `is_internal_ip` omits IPv4-mapped IPv6 (`::ffff:127.0.0.1`, etc.), IPv6 ULA (`fc00::/7`), IPv6 link-local (`fe80::/10`), and CGNAT (`100.64.0.0/10`); `validate_external_uri` checks only `"localhost"` and literal IPs without DNS lookup.
2. **Policy Fail-Open (`src/core/catalog/policy.rs:382-482, 649-712`):**
   - `resolve_permissions_for_untrusted_connector` does not strip `policy.no_access_schemas` from `final_rw` (and unconditionally falls back to `["scratch"]`); `for_untrusted_connector` and `for_server_connector` re-read policy with `.ok().flatten()` and set `read_schemas_all = true` on unreadable/corrupt policies.
3. **Unauthenticated Endpoints & Shared Server State:**
   - `contrib/benodb-mcp/src/server.rs:1298-1317` (`run_sse`) and `src/bin/iceberg_rest.rs:48-72` (binding `0.0.0.0:8181`) lack auth middleware; `src/bin/gateway.rs:163-245` is an unauthenticated PoC hardcoding `segment_001` and mock ingest.
   - `BenoDbFlightSqlService` (`server/flight_sql/src/server.rs:24-45`) shares a single global `TransactionState` and `BenoDbSession` across all concurrent clients.

---

## Workstream 1 (Critical): Transaction, Manifest & Coordinator Integrity — COMPLETED (v0.17.4)

**Targets:** `src/core/manifest/manager/{commit,load,schema,partition}.rs`, `src/core/table/{mod,merge,coordinator,ingest}.rs`, `src/core/maintenance.rs`

### Objectives
Eliminate silent manifest metadata/entry loss, synchronize `Table::merge` and metadata-only operations under OCC + locks, fix `vacuum`/GC live-file retention, and prove coordinator lease/fencing safety.

### Action Items
1. **Unify Manifest & Metadata Mutations:**
   - Fix `commit_imported_entries` and `commit_synced_snapshot` (`commit.rs`) to write tiered Avro manifests/lists cleanly (or clear obsolete `manifest_list_path`) so retired files are not resurrected and subsequent appends do not drop inline index updates.
   - Preserve `properties`, `partition_specs`, `sort_orders`, `last_column_id`, and `table_indexes` across `update_schema`, `update_partition_spec`, and `update_index_specs`, using monotonic cache updates and syncing `TableMetadata` where appropriate.
2. **Harden `Table::merge` & `Maintenance` / `vacuum`:**
   - Guard `Table::merge` (`table/merge.rs`) with `ensure_writable()`, `maintenance_lock.write()`, `commit_lock`, V3 row-lineage columns, `load_equality_deletes()`, and `CommitMetadata` (`expected_version`, `require_remove_paths_exist`, `publication_fence`).
   - Fix `ManifestManager::vacuum` (`commit.rs:1226-1227, 1257, 1342`) to propagate `object_store::Error::NotFound` cleanly and relativize all `delete_files`/`index_files` paths before checking `active_files`.
   - Retire or reconcile `src/core/maintenance.rs` with `ManifestManager::vacuum` (fix remote URI `base_path` double-prefixing and protect delete files, table indexes, and manifest lists).
3. **Background Worker Cancellation & Coordinator Retry:**
   - Replace `Arc::strong_count(&autocommit) == 1` polling (`table/mod.rs`, `detached.rs`) with a shared `CancellationToken` / shutdown flag excluded from `wait_for_background_tasks_async()` deadlock paths; track `auto_warmup` in `background_tasks`.
   - Distinguish "all units completed" vs. "all remaining units leased" in `WorkCoordinator::claim()` (`coordinator.rs`) so `ingest_coordinated_units_async` (`ingest.rs`) waits/retries cleanly.
4. **Crash & Lease-Steal Adversarial Test Matrix** (in `tests/test_m2_commit_state_machine.rs` or `tests/test_coordinator_adversarial.rs`):
   - Worker A crashes after building artifacts and **before** manifest commit; Worker B claims and commits cleanly with zero duplicate rows/entries.
   - Worker A crashes **after** `PutMode::Create` and **before** `complete()`; Worker B reclaims and converges idempotently.
   - Worker A's lease expires mid-build -> Worker B steals the lease -> `publication_fence()` rejects Worker A's stale publication.
   - Document explicitly that BenoDB provides **single-table OCC + at-least-once work leases**, not multi-table transactions or multi-node consensus.

### Exit Criteria
- All 5 coordinator crash/lease-steal scenarios pass deterministically; `Table::merge`, `update_schema`, `vacuum`, and `commit_synced_snapshot` preserve WAL properties, indexes, and delete files under concurrent tests.

---

## Workstream 2 (High): Iceberg Interop, Delete Correctness, SQL Pushdown & Caches — COMPLETED (v0.17.4)

**Targets:** `crates/benodb-iceberg/`, `src/core/catalog/{spec,common}.rs`, `src/core/table/{read,detached,catalog,builder}.rs`, `src/core/reader/delete.rs`, `src/core/sql/`, `src/core/index/hnsw_ivf.rs`, `src/core/cache.rs`

### Objectives
Ensure Iceberg catalog traits, V2/V3 delete files, detached overlays, SQL optimizer plans, multi-column indexes, and global caches stay mutually consistent.

### Action Items
1. **Fix `benodb-iceberg` Trait & Catalog Mismatch:**
   - Align `benodb_iceberg::catalog::TableRequirement` serde tag (`"type"` vs `"requirement"`) with `src/core/catalog/common.rs` and cover `SpecCatalog::commit_table` with round-trip tests.
2. **Close Delete-File & Detached Overlay Gaps:**
   - Include `equality_delete_files` and `manifest.delete_files` in `ClusterIndex` eligibility (`table/read.rs:754`).
   - Support multi-column equality deletes (`equality_ids.len() > 1`) in `HybridReader::load_equality_deletes` (`reader/delete.rs:430-460`) instead of skipping with a warning.
   - Enforce read-only mode on detached overlays in `ensure_writable()`, restore `DetachedOverlayCatalog` (`data_store`) and `sort_order` in `TableBuilder::build_async`, and link delete files across manifests (and by `referenced_data_file`) in `import_iceberg_snapshot`.
   - Prioritize independent-writer -> BenoDB-reader and BenoDB-writer -> independent-reader round-trips (PyIceberg, `iceberg-rust`, Spark 3.5/4.0, Trino 482/484) over new V3 feature surface.
3. **Fix SQL Pushdown, Multi-Column Puffin & Cache Invalidation:**
   - Move pushed-down `FilterExec` below `VectorMergeExec` (pre-`LIMIT`) or reject unsafe rewrites in `VectorSearchOptimizer`; fix `expr_to_sql` (`sql/mod.rs:662-688`) for multi-column `OR` predicates and `read_segment_expr` (`table/read.rs:1437`) when `manifest_version == 0`.
   - Scope `HnswIvfIndex::load_centroids_from_puffin` (`hnsw_ivf.rs:3181`) by column name so multi-vector-column tables load the right centroids.
   - Expand `invalidate_table_caches` (`cache.rs:901-933`) to scope-evict byte, Parquet metadata, bloom, block, analyzer, and delete caches alongside index caches.

### Exit Criteria
- Multi-column equality deletes, `ClusterIndex` with equality deletes, `VectorSearchOptimizer` pre-`LIMIT` filters, and `SpecCatalog` round-trips pass regression tests; Spark/Trino write-to-BenoDB-read interop passes.

---

## Workstream 3 (High): Security, Policy Enforcement & Server Surface Hardening — COMPLETED (v0.17.4)

**Targets:** `src/core/storage.rs`, `src/core/catalog/policy.rs`, `contrib/benodb-mcp/src/server.rs`, `server/flight_sql/src/server.rs`, `src/bin/{iceberg_rest,gateway}.rs`

### Objectives
Close SSRF bypasses, fail-open catalog policies, unauthenticated HTTP endpoints, and shared multi-client session state in servers.

### Action Items
1. **SSRF & Policy Hardening:**
   - Extend `is_internal_ip` (`storage.rs:316-323`) for IPv4-mapped IPv6, IPv6 ULA (`fc00::/7`), IPv6 link-local (`fe80::/10`), and CGNAT (`100.64.0.0/10`), and reject `"localhost."` / DNS-resolved internal IPs where external URIs are validated.
   - Fix `resolve_permissions_for_untrusted_connector` and `SchemaPermissions::{for_untrusted_connector, for_server_connector}` (`policy.rs`) to enforce `no_access_schemas` unconditionally (including over `scratch`) and **fail closed** (`read_schemas_all = false`) on corrupt/unreadable policy files.
2. **Server Auth & Per-Session Isolation:**
   - Add `AuthConfig` middleware and loopback bind checks to `benodb-mcp` (`run_sse`) and `iceberg_rest` (default loopback bind rather than `0.0.0.0:8181`); gate or isolate `gateway.rs` behind dev-only feature/docs if kept as a PoC.
   - Scope `TransactionState` and session state per connection/session ID in `BenoDbFlightSqlService` (`flight_sql/src/server.rs`) instead of sharing one global `Arc<Mutex<TransactionState>>` across all clients.

### Exit Criteria
- Policy corrupt-file and `no_access_schemas` tests fail closed; SSRF unit tests reject IPv4-mapped IPv6/ULA/CGNAT; Flight SQL concurrent client transaction isolation test passes.

---

## Workstream 4 (Medium): GPU Backend Consolidation & CPU-Oracle Parity — COMPLETED (v0.17.4)

**Targets:** `benodb-gpu-ann/`, `src/core/index/{gpu,nvrtc}.rs`

### Objectives
Fix broken CUDA kernel loading in `benodb-gpu-ann`, fix `set_thread_gpu_context`, consolidate duplicated GPU stacks, and maintain the **CPU implementation as the single correctness oracle** across `CUDA`, `Metal`, and `WGPU`.

### Action Items
1. **Fix Immediate GPU Bugs:**
   - Add `batch_l1_distance_kernel` to `benodb-gpu-ann/src/kernels/cuda/batch_distance.cu` (or align `backend/cuda.rs` kernel list) and sync `nvrtc.rs` preflight/dlopen fixes from `src/core/index/nvrtc.rs`.
   - Fix `set_thread_gpu_context` (`src/core/index/gpu.rs:1760`) to update thread-local state (or rename/split explicit global vs. thread-local setters) so concurrent workers/columns do not clobber one another.
2. **Unified Differential Parity Suite & Consolidation:**
   - Assert CPU-vs-GPU numerical tolerances and result parity across `CPU`, `WGPU`, `Metal`, and `CUDA` for distance metrics (`L2`, cosine, dot, L1), quantization/FastScan (`PQ`, `SQ`, `BenoQuant`), K-means/E-means, and HNSW/IVF/CAGRA search edge cases.
   - Deduplicate `src/core/index/gpu.rs` and `benodb-gpu-ann/src/backend/` onto one shared implementation; freeze new GPU algorithms until parity tests pass cleanly in CI.

### Exit Criteria
- `benodb-gpu-ann` CUDA PTX loading succeeds without silent `auto_detect()` fallback; every supported backend passes differential parity against the CPU oracle.

### Delivered (v0.17.4)
- Added `batch_l1_distance_kernel` to `benodb-gpu-ann/src/kernels/cuda/batch_distance.cu` (tiled `fabsf` accumulation, no `sqrt`), so the L1 batch path no longer fails `load_ptx` and silently degrades to `auto_detect()`.
- New `benodb-gpu-ann/tests/kernel_source_consistency.rs` (integration test, compiled regardless of the `cuda` feature) extracts every `_kernel` literal the backend passes to `load_ptx`/matches on and asserts each is defined in the included `.cu` sources — the original drift class now fails `cargo test` instead of degrading at runtime.
- Split `set_thread_gpu_context` (`src/core/index/gpu.rs`) so it writes only the thread-local `THREAD_GPU_CONTEXT`; added `set_global_gpu_context` for process-wide configuration. Daemon/FFI/segment entry points use the global setter; per-request/fluent paths keep the thread-local one. Regression test `thread_context_is_thread_local_and_global_is_process_wide`.
- Extended `tests/test_gpu_cpu_parity.rs` to 6 tests: batch distance vs scalar oracle on every available backend (CPU/CUDA/MPS/Intel/ROCm) for L2, cosine, inner-product, L1, plus a binary dataset for Hamming/Jaccard; `compute_kmeans` assignments vs nearest-centroid oracle; PQ LUT distance vs the independent scalar codebook `distance_adc`; and SQ/BenoQuant/PQ top-1 ranking invariants.
- Cleaned a pre-existing `clippy::needless_range_loop` in `benodb-gpu-ann/src/fastscan.rs` so `cargo clippy -p benodb-gpu-ann --all-targets -- -D warnings` is clean.
- Full dedup of `src/core/index/gpu.rs` onto `benodb-gpu-ann` is deliberately **not** attempted here; per the plan's freeze clause, no new GPU algorithms are added until the parity suite stays green in CI.

---

## Workstream 5 (Medium): Production Observability & Resource Isolation — COMPLETED (v0.17.4)

**Targets:** `src/telemetry/metrics.rs`, `src/core/resources.rs`, `src/core/wal.rs`, `src/core/index/`

### Objectives
Expose WAL backlog and index freshness lag to operators, align unit/gate scoping across open `Table` instances, and verify concurrent multi-domain workloads under memory pressure.

### Action Items
1. **WAL & Index Observability (`src/telemetry/metrics.rs`):**
   - Add WAL backlog gauges/counters (`bdb_wal_sealed_segments`, `bdb_wal_unpruned_bytes`, `bdb_wal_prune_failures_total`, `bdb_wal_tx_archive_depth`).
   - Add index freshness lag metrics (`bdb_index_unindexed_segments`, `bdb_index_lag_versions`, `bdb_index_build_queue_depth`).
2. **Resource Governance & Multi-Domain Concurrency:**
   - Align `resources::max_ingest_ram_gb_for` / `write.rs` GB-vs-GiB (`10^9` vs `1024^3`) units, route `Compactor`/`MergePlanner`/`ingest`/`stage` builds through a shared process-wide `index_build_gate`, and move CPU/sync disk work (`spawn_pending_index_builds`, `backfill_indexes_inner`, `build_staged_indexes`, `read_range`) onto `spawn_blocking`.
   - Run sustained mixed workloads combining DataFusion + Rayon SIMD queries, ingest backpressure, background index builds, and compaction; measure `p95`/`p99` query latency, RSS high-water stability, and thread-pool oversubscription.

### Exit Criteria
- Prometheus metrics expose WAL backlog and index lag cleanly; sustained mixed-load soak completes without OOM, Tokio worker starvation, or unbounded WAL/RSS growth.

### Delivered (v0.17.4)
- **WAL backlog metrics** (`src/telemetry/metrics.rs`, `src/core/wal.rs`): `bdb_wal_sealed_segments`, `bdb_wal_unpruned_bytes`, `bdb_wal_prune_failures_total`, `bdb_wal_tx_archive_depth`. Gauges are refreshed whenever the sealed set changes (`seal_active_writer`, `register_recovered_segment`, `prune_committed_segments`, `truncate`); the prune path counts failed removals. Archive depth is persisted in `WalTxArchive.depth` (serde-defaulted for older archives) and extended by one on each rollover.
- **Index freshness metrics**: `bdb_index_unindexed_segments`, `bdb_index_lag_versions`, `bdb_index_build_queue_depth`. `Table::observe_index_freshness` publishes unindexed-segment count and version lag; `Table::mark_indexes_current` records the newest fully-indexed version. The queue-depth gauge is an RAII `IndexBuildQueueGuard` around every queued build (flush, backfill, staged, compaction).
- **Unit alignment**: added `resources::BYTES_PER_GIB` and made `max_ingest_ram_gb_for`, the `BDB_MAX_INGEST_RAM_GB`/`BDB_DATAFUSION_MEMORY_GB` overrides, and the ingest back-pressure all use it. The derived default previously divided by `10^9` while overrides multiplied by `1024^3`, disagreeing by ~7.4%; both now mean GiB. Tests updated (`four_gib_container_derives_safe_defaults` asserts 3.2 GiB).
- **Shared build gate**: `new_index_build_gate(table_uri)` now returns a process-wide semaphore keyed by table root (weakly held), so N handles on one table share one budget instead of multiplying it. Wired into the flush path, `backfill_indexes_inner`, `build_staged_indexes`, and `Compactor`. Regression test `index_build_gate_is_shared_per_table_root`.
- **Blocking work**: `read_range` (Parquet/CSV/JSON/IPC parse + disk read) moved to `spawn_blocking` via `read_range_async`. `HybridSegmentWriter::build_indexes` already runs on a dedicated Rayon pool under `run_blocking`/`block_in_place`; a full `spawn_blocking` conversion needs an owned/`'static` writer and is left for the incremental split in WS6.
- **Verification**: 543 lib tests, `test_core_ingestion`, `test_concurrent_writers`, `test_compact_indexes`, `test_detached_overlay`, `test_m2_commit_state_machine` all pass; a 20s `mixed_workload_soak` completed 138 writes / 28k rows at 249 MB peak RSS. Longer soaks remain available via `BDB_SOAK_SECONDS`.

---

## Workstream 6 (Medium): Incremental Code Splits & No-Panic Remainder — COMPLETED (v0.17.4)

**Targets:** Large core modules, `src/bin/`, `server/flight_sql/`, `contrib/benodb-mcp/`, `docs/NO_PANIC_POLICY.md`

### Objectives
Improve ownership boundaries incrementally **only when touching a subsystem** (avoiding a risky big-bang rewrite), deduplicate `Table` segment-write/schema-alignment pipelines, and close remaining panic sites.

### Incremental Split & Deduplication Order (as modules are touched)
1. `src/core/table/write.rs` (~89 KB) + unify shared segment staging/upload/schema-alignment helpers used by `stage.rs`, `compaction.rs`, and `merge.rs`.
2. `src/core/table/maintenance.rs` (~75 KB) -> compaction, vacuum/GC, catalog sync, snapshot expiration.
3. `src/core/table/read.rs` (~98 KB) -> linearizable snapshot/buffer resolution, scan planning, ANN/hybrid execution.
4. `src/core/index/cluster_index.rs` (~204 KB) -> build & assignment, artifact serialization, graph construction, query execution, reranking, validation (deduplicating `MmapOwner` and graph builders shared with `hnsw_ivf.rs`).
5. `src/core/index/gpu.rs` (~86 KB) -> consolidate into `benodb-gpu-ann`.
   *(Secondary backlog as touched: `hnsw_ivf.rs` ~154 KB, `python/table.rs` ~154 KB using `BenoDbSession` + `py.detach`, `planner.rs` ~96 KB, `benoquant.rs` ~85 KB, `wal.rs` ~67 KB.)*

### No-Panic Policy Remainder
- Add `clippy::panic` to `server/flight_sql` and `contrib/benodb-mcp` (`unwrap_used`/`expect_used` already denied), remove `Table::runtime().expect(...)` panic hazard on async `Table` handles (`table/state.rs:182-186`), and extend lint coverage to non-daemon binaries in `src/bin/`.
- Plan replacement/wrapping of vendored `hnsw_rs` `hnswio` dump/load paths with `Result`-returning bounds-checked readers so corrupt index files degrade to exact Parquet scans rather than panicking.

### Exit Criteria
- Each touched file split preserves public APIs, passes `cargo clippy --workspace --all-targets`, and preserves `scripts/no_panic_check.sh` at a `0` production-site baseline.

### Delivered (v0.17.4)
- **`Table::runtime()` no longer panics.** Async-constructed tables have no owned runtime; `runtime()` now returns a shared process-wide runtime (`shared_fallback_runtime`) instead of `expect`-ing. `block_on_io` delegates to it. Regression test `fallback_runtime_is_shared_and_usable`. The only remaining `expect` is the shared runtime's construction (OS thread/reactor exhaustion), documented in `NO_PANIC_POLICY.md`.
- **Lint coverage extended.** `server/flight_sql` and `contrib/benodb-mcp` (lib + bin) now `deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)`, matching the four production-serving `src/bin` targets (`bdb`, `bdb-admin`, `gateway`, `iceberg_rest`). Dev/bench utilities under `src/bin/` are documented as exempt rather than retrofitted.
- **Corrupt index degrades instead of unwinding.** `ClusterIndex::load` decodes inside `catch_unwind`, so a truncated/garbage Puffin artifact returns `Err` and the query falls back to an exact Parquet scan. Regression test `corrupt_artifact_returns_error_instead_of_panicking`. `HnswIvfIndex::load` per-segment sidecars remain the tracked Phase 2 `Result` conversion.
- **Incremental splits** were deliberately not forced: WS6's guidance is to split modules only as they are touched, and this pass touched `state.rs`, `index_config.rs`, `stage.rs`, `ingest.rs`, `compaction.rs`, and `metrics.rs` without moving their public APIs. The `write.rs`/`maintenance.rs`/`read.rs`/`cluster_index.rs`/`gpu.rs` split backlog is carried to the next line.

---

## Workstream 7 (Low): Release Discipline & Feature Surface Guardrails — COMPLETED (v0.17.4)

- Treat `v0.17.x` as a **stabilization release line**: defer new SQL functions, new index families, and broader Iceberg V3 extensions until Workstreams 1–5 pass sustained hostile workload verification.
- Keep `WalDurability::Sync` vs. remote object-store `BDB_WAL_DIR` requirements prominent in deployment guides (`docs/RECOVERY_RUNBOOK.md`, `docs/CONCURRENCY.md`).

### Delivered (v0.17.4)
- Added [`docs/RELEASING.md`](https://github.com/benolabsai/benodb/blob/main/docs/RELEASING.md): the `0.17.x` stabilization-line deferral policy, the pre-tag gate list (lib tests, clippy, `scripts/no_panic_check.sh`, subsystem integration suites, short soak, changelog + version bump), tag rules, and the remote-table durability prerequisite.
- Added a prominent durability callout to the top of `docs/RECOVERY_RUNBOOK.md` and the WAL section of `docs/CONCURRENCY.md`: remote tables must set `BDB_WAL_DIR` to persistent local storage and keep `WalDurability::Sync`, otherwise the RPO = 0 guarantee does not hold.
- Linked the policy from `docs/INDEX.md` and recorded the v0.17.4 changes in `CHANGELOG.md` (with 0.17.3 marked released).
