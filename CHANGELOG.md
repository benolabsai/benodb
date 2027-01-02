## [0.21.1] - Unreleased

### Fixed

- **Write-buffer spillover now bounds the in-memory vector index alongside the pending batches (`src/core/table/write.rs`, `src/core/index/memory.rs`, `src/core/resources.rs`, `src/core/table/state.rs`)**:
  - The spillover check previously summed only the pending Arrow batches against `BDB_CACHE_GB`, so the `InMemoryVectorIndex` fed by every insert grew unbounded until the allocator aborted (observed as an OOM abort at ~200k of 512k EnterpriseRAG-Bench documents inside a 16-GiB cgroup). The check now counts both accumulators a flush drains, taken together under the canonical `pending_writes -> memory_index` lock order.
  - The threshold is the write buffer's own named budget: `Table::set_write_buffer_bytes()`, defaulting to the cache budget so existing deployments keep their current spillover point, and capped by `max_ingest_ram_gb` when set so the buffer flushes before the RSS back-pressure gate can stall a writer.
  - `InMemoryVectorIndex::estimated_bytes()` reports the exact heap footprint (per-chunk `f32` payload by capacity plus `Arc`/`Vec` headers); `Table::pending_write_bytes()` exposes the live buffer size; the spillover log line now states batch bytes, index bytes, and the limit.
  - Added the `write_buffer_spills_on_byte_threshold` unit test (a 1-byte threshold forces the spill; the buffer drains to zero and the rows are readable).
- **Release publish no longer fails on crates.io index-propagation lag (`.github/workflows/release.yml`)**: `publish_crate` retries only the transient "failed to select a version for the requirement" resolution failure with 30-second backoff (up to 12 attempts) after a dependent crate uploads; "already exists" still continues and every other error stays fatal.
- **CI no longer times out the `python, hudi` feature test on a cold cache (`.github/workflows/ci.yml`)**: the 25-minute step ceiling rose to 45 minutes — a GitHub Actions cache 429 forces a near-cold build of ~770 crates that the old cap killed mid-test.

### Performance

- **BM25 at scale: 0.20 → 5.70 QPS hybrid at 512k documents, p50 2.5 s → 165 ms, Recall@10 unchanged** (`src/core/segment.rs`, `src/core/index/bm25.rs`, `src/core/reader/scan/mod.rs`, `src/core/cache.rs`). EnterpriseRAG-Bench `benodb_hybrid` on 511,963 docs / 470 gold questions, 8 vCPU, `BDB_CACHE_GB=2`; R@10 0.642–0.649 across every step (the table is one segment, so ranking is identical — the spread is HNSW build noise).
  - Inverted index blobs are written as **term-sorted 32-term row groups** instead of one giant row group; a query selects only the groups whose `key` min/max covers its tokens (groups without statistics are always read, so selection is exact).
  - The reader fetches and decodes only the selected groups' column chunks (`RangedParquetReader` over prefetched byte ranges) instead of the whole blob.
  - Per-segment BM25 document statistics (doc lengths, `n_docs`, `avgdl`) are cached once per segment instead of being re-read/derived per query, and the term dictionary is built only for the query's tokens.
  - Scoring uses dense `Vec<f32>`/`Vec<u32>` accumulators with touched-row lists instead of two `SipHash` maps per query; `idf` is hoisted out of the posting loop.
  - The parsed Parquet footer (`InvertedIndexFooter`) is cached alongside the row-group ranges, so a decode miss no longer re-reads and re-parses the footer (was ~15 ms per keyword call).
  - Segments are searched concurrently (`buffer_unordered(4)`) instead of in a serial loop, with the global best-first sort and the per-segment `k = 1000` cap unchanged.
  - Debug-level `keyword_search_index phases` timing line (`meta/fetch/parquet/decode/aux/score/filter/total`).
  - Compatibility: the Puffin blob type (`org.apache.iceberg.lexical.bm25`), the `analyzer` KV metadata and the first three columns (`key`, `row_ids`, `positions`) are unchanged; a fourth `block_max: List<UInt32>` column (per-128-posting max term frequency, for future block-max pruning) is additive. v0.21.0 readers decode the new blobs (multiple row groups are just multiple batches; the extra column is ignored) and v0.21.1 readers decode v0.21.0 blobs (single group, no `block_max`). `IndexFile.format_version` is not bumped.

### Changed

- **Hybrid search nominates 10×k (floor 50) dense candidates per arm instead of 2×k (`src/core/table/read.rs`)**: `hybrid_search_batches_filtered` requested only 20 dense candidates at `k = 10` while the BM25 arm contributed its full per-segment list, so a document the dense arm ranked 21–100 but BM25 did not rank at all could never reach the fused top-10. EnterpriseRAG-Bench `benodb_hybrid` (511,963 docs, 470 gold questions, 8 vCPU, `BDB_CACHE_GB=2`): R@5 0.5282 → 0.5901, **R@10 0.6427 → 0.6812**, MRR@10 0.5213 → 0.5639, nDCG@10 0.5241 → 0.5642, at flat throughput (5.70 → 5.52 QPS, p50 165 → 173 ms) and unchanged index size; `weaviate_hybrid` is R@10 0.6834 at 6.1 QPS. Note: PR #206 replaces this function with `HybridSearchConfig { dense_k, bm25_k }` — the depth should move into that config when #206 lands.

### Added

- **Write-buffer API (`src/core/table/mod.rs`, `src/core/index/memory.rs`)**: `Table::set_write_buffer_bytes(u64)`, `Table::get_write_buffer_max_bytes() -> u64`, `Table::pending_write_bytes() -> u64` and `InMemoryVectorIndex::estimated_bytes() -> usize`. Additive; no existing signature or default changed.
- **EnterpriseRAG-Bench retrieval workload (`benchmarks/enterpriserag/`)**: an LLM-free, doc-level evaluation over the 511,963-document Onyx EnterpriseRAG-Bench corpus (bge-large-en-v1.5 embeddings, cosine) scoring Recall@5/@10, MRR@10, and nDCG@10 against `expected_doc_ids` on the 470 gold questions, with per-question-category breakdown, QPS, p50/p99, build time, and index bytes. `docker_bench.sh --workload enterpriserag` runs BenoDB (dense and BM25+dense hybrid) plus every competitor adapter inside the shared 8-vCPU/16-GiB envelope, one runner container per engine so a native crash cannot abort the sweep; `--build-wheel` now fails fast when `maturin` is missing and puts `~/.local/bin` on PATH for a zig shim.

## [0.21.0] - 2026-12-31 (Developer Preview)

### Changed

- **Iceberg V3 is now the default table format (`crates/benodb-iceberg/src/writer.rs`, `src/core/manifest/types.rs`, `src/core/metadata.rs`, `src/core/table/mod.rs`, `src/core/table/write.rs`, `src/core/table/merge.rs`, `src/core/table/stage.rs`, `src/bin/iceberg_rest.rs`)**:
  - Newly created tables default to `format_version = 3` with `next_row_id = 0`. Existing V2 tables stay on V2 until explicitly upgraded.
  - Added `Table::upgrade_format_version(version)` / `upgrade_format_version_async(version)` (and Python binding) for metadata-only V2 to V3 upgrades that assign `first_row_id` to entries lacking one and initialize `next_row_id` without rewriting Parquet data files (previously `table.format_version = 3; table.commit()` silently returned early on an empty write buffer).
- **Iceberg V3 deletion-vector coalescing (`crates/benodb-iceberg/src/delete.rs`, `src/core/merge.rs`, `src/core/table/maintenance.rs`, `src/core/manifest/manager/commit.rs`)**:
  - Added `write_coalesced_deletion_vector_puffin()`, which fetches and unions any prior `deletion-vector-v1` blobs targeting the same data file with new positions (failing closed on fetch/decode errors so deletes are never resurrected) and replaces prior DVs instead of appending. Manifest commits now enforce at most one live DV per data file per snapshot.
- **Iceberg V3 staged writes and `register_parquet_files` (`src/core/table/stage.rs`)**:
  - Enabled `write_mode() == "files"` for V3 tables. `commit_staged_entries_async()` assigns contiguous, non-overlapping `first_row_id` ranges at commit time under `expected_version` OCC, retrying on `ManifestVersionMismatch`. Removed the V2-only guard in `register_parquet_files_async()`.
- **Compaction V3 row-lineage preservation (`src/core/compaction.rs`)**:
  - Compaction reads V3 bins without stripping `_row_id` or `_last_updated_sequence_number`, preserves both columns across compacted output segments when present on all inputs, and stamps `first_row_id` to the minimum surviving `_row_id`.
- **Docs accuracy & Alpha status alignment (`docs/ICEBERG_COMPATIBILITY.md`, `docs/source/guides/ICEBERG_STORAGE.md`, `docs/source/guides/INSTALLATION.md`, `docs/source/guides/adr_008.md`, `docs/ROADMAP.md`, `docs/source/guides/PRODUCTION_READINESS_ASSESSMENT.md`, `README.md`)**:
  - Removed overstated `"100% spec-compliant"` and checked-off default-value claims; explicitly documented bounded V3 scope and unimplemented V3 features (`variant`, `geometry`/`geography`, `unknown` Arrow execution, table encryption, multi-arg transforms, runtime `initial-default`/`write-default` materialization).
  - Updated remaining stale Beta labels in `ROADMAP.md` and `PRODUCTION_READINESS_ASSESSMENT.md` to Developer Preview (`3 - Alpha`).
- **Iceberg V2 compatibility fixes (`crates/benodb-iceberg/src/{manifest_types,schema,transform,writer}.rs`, `src/core/manifest/types.rs`, `src/core/manifest/manager/load.rs`)**:
  - Preserved `sequence_number` on `DeleteFile` and enforced Iceberg V2 delete applicability (`data_seq < del_seq` for equality deletes, `data_seq <= del_seq` for position deletes and DVs) so re-inserted rows after an equality delete are never dropped.
  - Fixed `transform.rs`: UTF-8 `truncate(W)` now slices on Unicode code-point boundaries instead of bytes; integer/decimal truncation uses `rem_euclid` floor math; pre-1970 temporal transforms use `div_euclid`; added `Binary`/`FixedSizeBinary`/`Timestamp` bucketing and `Binary`/`FixedSizeBinary`/`Decimal128` truncation; zero widths/bucket counts return `null` instead of panicking on `% 0`; unsupported bucket types return `null` instead of bucket `0`.
  - Fixed `schema.rs`: Iceberg `"uuid"` now maps to `FixedSizeBinary(16)` instead of `Utf8`.
  - Fixed legacy `write_manifest_file()` in `writer.rs` to write `"data"` (not `"0"`) for Avro `content` metadata and populate `null_value_counts`, `lower_bounds`, and `upper_bounds`.
  - Disclosed omitted optional V2 stats (`column_sizes`, `value_counts`, `nan_value_counts`), omitted `split_offsets`/`key_metadata`/`sort_order_id`, unemitted `DELETED` (`status = 2`) entries, and read-only equality delete status in `docs/ICEBERG_COMPATIBILITY.md`.

### Added

- **Opt-in disposable global-graph overlay over `cluster-codes`
  (`src/core/index/cluster_index.rs`)**:
  - `ClusterGraphScope::{Cluster, Global}` (default `Cluster`) with
    `ClusterIndex::set_graph_scope()` and `build_global_graph_overlay()`. The
    mode is selected only by explicit code; there is no environment variable
    and no automatic activation.
  - `GlobalGraphOverlay` (`BGGO` v1: degree, CSR offsets, neighbor ids,
    `node_cluster` / `node_local`) is an in-memory, disposable CSR graph over
    flat code positions, searched with a single beam search at `ef` and
    resolved through the existing exact rerank.
  - Eligibility gate: local or in-memory shards only (never S3/GCS/Azure)
    and `total_codes_bytes + estimate_global_graph_bytes(rows, m) <= 0.5 * M`
    against `effective_memory_bytes()`. Filtered or delete-aware queries, and
    any index that is remote or exceeds the budget, fall back to the standard
    512 MiB sharded codes-first path. The on-disk layout is unchanged; the
    overlay is never the source of truth and can be dropped at any time.
  - Test `global_graph_overlay_round_trip_gate_and_search` covers the budget
    gate, `BGGO` round-trip and corruption rejection, self-query ranking, and
    the filtered-query fallback.
- **Zero-copy `merge_arrow` / `merge_polars` upsert API
  (`src/core/table/merge.rs`, `src/python/table.rs`, `python/benodb/__init__.py`)**:
  - Exposed native Rust `Table::merge_arrow()` and optional `polars` Cargo
    feature (`Table::merge_polars()` via Arrow FFI).
  - Added `_RustTable.merge_arrow(arrow_table, key_column, mode=None,
    device=None)` reusing `pyarrow_to_arrow_batches()` and `Table::merge()`
    without Pandas conversion overhead.
  - Added `Table.merge_arrow()` and `Table.merge_polars()` helpers in Python;
    `Table.upsert()` dispatches `pyarrow.Table` and `polars.DataFrame`
    directly to `merge_arrow()` before falling back to Pandas.
- **Hardware-profile auto-scaling for retrieval defaults
  (`src/core/resources.rs`, `src/core/reader/scan/mod.rs`,
  `src/core/table/stats.rs`, `src/core/table/write.rs`, `src/core/cache.rs`,
  `src/core/index/cluster_index.rs`, `src/core/index/hnsw_ivf.rs`)**:
  - Portable `HardwareProfile` / `CpuTopology` detection: effective memory
    (cgroup-aware), logical CPUs (`available_parallelism`), physical cores
    (`num_cpus::get_physical`), sockets/NUMA (Linux sysfs, `1` elsewhere), and
    NVMe PCIe link generation (Linux sysfs, `0` on macOS/Windows/object
    storage).
  - Uses a fresh cached bandwidth calibration entry
    (`$XDG_CACHE_HOME/benodb/hwcal` / `%LOCALAPPDATA%\benodb\hwcal`, 30-day
    TTL) or the conservative DDR4-3200 baseline (`20.1 GB/s`) with a `5.0 ms`
    default latency budget to derive segment IVF-HNSW `n_probe`
    (`clamp(round(budget * eff_bw / bytes_per_probe), 2, 32)`, snapped to
    multiples of 8; `probes` in `vector_filter` still overrides per query).
  - `table.stats()["hardware"]` reports `memory_bytes`, `cpus`,
    `memory_stream_gbs`, `storage_gen`, `cache_gb`, and
    `search_p50_budget_ms`.
- **Codes-first unified retrieval & budget-aware auto-clustering
  (`src/core/table/write.rs`, `src/core/table/read.rs`,
  `src/core/index/cluster_index.rs`, `src/core/index/memory.rs`)**:
  - `auto_cluster_algorithm_for_budget` selects `f32` (`m=0`, capped at
    256 MiB scan bytes) when `rows * (dim * 4 + 16) <= 0.5 * M`, else `tq8`
    when `rows * (dim + 16) <= 0.9 * M`, else `tq4`; cluster-missing errors
    fall back instead of silently returning empty hits.
  - Delete-aware codes-only fast path (`ClusterDeleteSet`, 4-entry
    `delete_mask_cache`, `resolve_cluster_delete_set()` via
    `HybridReader::load_merged_deletes()`, fail-closed on missing `node_meta`).
  - Exact scalar prefiltering on the codes-only path
    (`ClusterRowFilter::{Exclude, Allow}`, 16-entry `allow_mask_cache`, sparse
    `<= 25%` direct scan, zero-match cluster skip on S3, probe expansion).
  - Staging/active write-buffer hits merge with
    `InMemoryVectorIndex::search_with_metric()`, and duplicate per-segment
    vector builds are skipped when a table-level cluster index covers the
    column.
- **SIMD scan, FastScan, and HNSW traversal optimizations
  (`src/core/index/benoquant.rs`, `src/core/index/sq.rs`,
  `src/core/index/cluster_index.rs`,
  `src/core/index/hnsw_rs/arrow_hnsw.rs`)**:
  - In-register `hsum256_ps`, 4-candidate batched AVX2+FMA and AVX-512F TQ8 L2
    scans, and Apple Silicon / Graviton `aarch64` NEON parity (`vqtbl4q_u8` +
    `vfmsq_f32` + `prfm`).
  - 4-candidate batched AVX2+FMA, AVX-512F (16-lane), and ARM64 NEON SQ8
    scans with software prefetch (`_mm_prefetch` / `prfm pldl1keep`) for L2,
    Cosine/InnerProduct, and L1 (reusing `hsum256_ps`), with tail and
    multi-metric unit coverage (AVX2 20k×128-D L2: `1.29x` full / `1.66x`
    tight; 5k×768-D L2: `1.34x` at `19.23 GB/s`).
  - 4-candidate batched TQ8 Cosine/InnerProduct scans (AVX-512F, AVX2+FMA,
    ARM64 NEON) and TQ4 Cosine/InnerProduct scans (AVX2+FMA, ARM64 NEON) with
    prefetch (AVX2 20k×128-D TQ8: `9.11 GB/s` Cosine, `10.68 GB/s` IP; TQ4:
    `2.85 GB/s` Cosine, `3.22 GB/s` IP).
  - 4-candidate batched PQ ADC scan (`k == 256` fast path) with prefetch across
    L2, Cosine/InnerProduct, and L1 in `src/core/index/pq.rs` (AVX2 20k×128-D
    `m=16`: `106.7 µs` tight L2, `102.1 µs` L1).
  - Shrank `TopKCandidate` from `24 B` to `12 B` (`u32` IDs with compile-time
    size assertion) and added look-ahead prefetch in sparse-allow
    `scan_cluster_codes` loops.
  - Added lazy in-memory `CentroidGraph` (`CENTROID_GRAPH_MIN_CLUSTERS =
    1_024`, CSR degree `<= 16`, zero on-disk format change) in
    `ClusterIndex::rank_probes` for 100M–TB cluster counts.
  - Switched `TableVectorRouter` segment-fallback probe budgets in
    `src/core/table/read.rs` to `derived_router_probes()` backed by
    `derived_probes_for_index` (respecting `allowed_seg_ids`, floor 20 when
    filtered).
  - Two-stage integer TQ4 FastScan with runtime dispatch: 2-candidate batched
    AVX2 (`pshufb` + `maddubs`), 4-candidate batched AVX-512 VNNI
    (`_mm512_dpbusd_epi32`, 128 dims/load), 4-candidate batched ARM64
    `dotprod` (`vdotq_s32`), and 4-candidate batched baseline ARM64 NEON
    (`vqtbl1q_u8` + `vmull_s8`). High-dimensional vectors (`dim >= 256`)
    automatically use `6 * sigma` Stage-1 pruning (`1.56x–1.72x` faster at
    768-D, zero missed top-40 in testing) while `< 256-D` keeps exact
    deterministic L1 bounds.
  - `ClusterIndex::rank_probes` uses `select_nth_unstable_by` and sorts only
    the top `probes`.
  - `ArrowHnsw` uses 8-byte `Copy` `Candidate { idx: u32, dist: f32 }`, a
    thread-local epoch-cleared `VisitedBitset`, cached `worst_dist`,
    look-ahead-2 prefetch (`_mm_prefetch` / `prfm`), pre-flattened layer-0
    `(start, end)` ranges, and a uniform fixed-stride vector byte lookup fast
    path.
- **Per-table auto-cluster controls (`src/core/table/state.rs`,
  `src/python/table.rs`, `python/benodb/__init__.py`)**:
  Added `Table::set_auto_cluster_index(bool)` / `table.auto_cluster_index` and
  `Table::set_auto_cluster_min_rows(u64)`.
- **Documentation & benchmarks**:
  Updated `docs/CONFIGURATION.md` and `docs/RESOURCE_LIMITS.md`, canonicalized
  built docs on `www` (stopped publishing raw sources), added
  `plans/hardware_profile_auto_scaling.md` and `scripts/hardware_matrix.py`,
  and added `lancedb_ivfpq` (`rf=4/25/100`) to
  `benchmarks/competitors/run_competitor.py` with refreshed 1M SIFT artifacts
  in `benchmarks/competitors/results/embedded_compare_v021/`.
- **Test coverage**:
  Added tests for S3 client caching, `merge_arrow` / `merge_polars`,
  AVX2/NEON/`dotprod` batched kernels & FastScan, and updated
  `tests/test_auto_cluster_index.rs` to opt in via
  `set_auto_cluster_index(true)` and `set_auto_cluster_min_rows(100)`.

### Performance (release sweep, 0.21.0 vs 0.19.1)

`benchmarks/results/BENCHMARK_REPORT.md` re-measured on 0.21.0 (session
`2c5e4a5f9ffc`) with `benchmarks/results/BENCHMARK_DELTA_v0.19.1_to_v0.21.0.{md,json}`
(2,055 matched metrics). The 20k ANN-Benchmarks competitor matrix runs in the
8 vCPU / 16 GiB container envelope, and BenoDB rows are the median of three
runs per cell:

- **Budget-derived probe count** (`derived_probes_for_index`: 25 → 16 probes at
  784–960-D, and `cap_saturated_high_dim_probes` restoring the 25-probe
  heuristic when the derived value saturates to `n_lists` at `dim >= 512`):
  f32 HNSW pure-index QPS **+32.8%** on `fashion-mnist-784` (994.4 → 1,320.4),
  **+44.1%** on `mnist-784` (853.6 → 1,230.1) and **−6.0%** on `gist-960`
  (791.3 → 743.7, after raising recall from 0.9776 to **0.9988**).
- **HNSW graph-construction recall fix** (`44e3d883`, `hnsw_rs/hnsw.rs`):
  fixed `reverse_update_neighborhood_simple` placing layer-0 back-edges from
  multi-layer hubs at `new_point`'s top level instead of loop layer `l`, and
  replaced naive furthest-edge `pop()` overflow pruning with the
  Malkov-Yashunin / Navarro diversity heuristic (`shrink_neighbors_heuristic`,
  same `M` / `2·M` degree cap and index size). Re-measured on 20k `f32`
  (median of 3 runs, 8 vCPU / 16 GiB):
  - `sift-128`: 0.9970 → **1.0000** (tied #1, 2,019.9 Idx / 1,485.7 Row QPS)
  - `fashion-mnist-784`: 0.9976 → **1.0000** (tied #1, 1,320.4 / 1,024.2)
  - `mnist-784`: 0.9892 → **0.9996** (1,230.1 / 959.9; `sq8` 0.9894 → **0.9998**)
  - `gist-960`: 0.9776 → **0.9988** (tied #1, 743.7 / 537.4; `sq8` 0.9680 → **0.9878**)
  - `glove-100`: 0.9916 → **1.0000** (tied #1, 1,727.5 / 1,323.0)
  - `glove-200`: 0.9592 → **0.9890** (+2.98 pt, 1,446.1 / 1,140.9; `sq8` 0.9528 → **0.9798**)
  - `nytimes-256`: 0.9962 → **0.9992** (#1 outright, 1,199.6 / 978.5)
  - `lastfm-64`: 0.9918 → **1.0000** (tied #1, 2,067.2 / 1,526.2)
  With `ef=400/800`, `mnist-784` and `sift-128` reach **1.0000** and `gist-960`
  holds **0.9988**. Build times on the 20k `f32` sets increased ~1.3–2.6×
  (e.g. `sift-128` 0.78 → 1.04 s, `glove-200` 4.92 → 12.74 s) from pairwise
  heuristic checks on reverse-edge overflows.
- **Recall**: `lastfm-64` `sq` 0.935 → **0.9900** (inner-product distance
  clamp plus the probe count and reverse-edge fixes), and BenoDB now leads all
  16/16 `f32`/`sq` tables on both Index QPS and Row QPS while tying or
  beating the #1 recall leader on 6/8 `f32` datasets (`sift-128`,
  `fashion-mnist-784`, `gist-960`, `glove-100`, `nytimes-256`, `lastfm-64`).
- **Out-of-core recall** (`87748bd2`, SPANN 2-way boundary replication in
  `hnsw_ivf.rs`, gated on `n_lists >= 64`, ratio
  `1 + 0.05·sqrt(128/dim)` clamped `[1.02, 1.06]`, plus non-adjacent
  deduplication in `search_clusters_internal` / `rescore_inner_product`):
  1M `glove-100` f32 0.8998 → **0.9514** R@10, `glove-100` `tq8` 0.9044 →
  0.9410, `sift-128` f32 0.9844 → **0.9942**, `gist-960` f32 0.8750 →
  **0.9542** (p99 79.2 → 30.6 ms), `gist-960` `sq8` 0.9294 → 0.9422 at equal
  QPS (artifacts in `benchmarks/competitors/results/1m_spann/`).
- **Traversal cost** (`eaea3e5e`): the per-query `HashSet` dedup introduced by
  `87748bd2` hashed every candidate before `truncate(k)` (~65–75 µs/query at
  20k rows); replaced by `take_top_k_unique` (zero-alloc linear scan for
  `k <= 64` with early exit) and by a zero-alloc
  `select_adaptive_probes_iter`, with the adaptive probe branch skipped
  entirely when `max_probes <= min_probes`. A same-machine alternating A/B of
  the two 0.21.0 builds shows parity on 20k `sift-128` (f32 mean +0.6%,
  `sq8` median +4.5%, identical recall and graph work).
- **Faster 20k builds** (streaming HDF5 → `pa.FixedSizeListArray` loader in
  `benchmarks/ann_benchmarks/run.py`, measured pre-`44e3d883`): sift f32 build
  1.03 → **0.77 s**, mnist 2.79 → **1.87 s**, and 1M `gist-960` now fits in the
  16 GiB envelope.
- **BEIR lexical BM25** (same envelope): `arguana` 53.9 → **241.9** QPS
  (+349%), `scifact` 344.5 → **932.6** (+171%), `nfcorpus` 740.4 → **1,170**
  (+58%).
- **Machine state**: a first 2026-12-29 pass ran while desktop apps held the
  host (session calibration triad 11–13 GB/s, and a control run of the
  previous 0.21.0 wheel `b1ab0a20` dropped to 1,812–1,890 QPS on `sift-128`
  f32 against 2,025.6 in the 2026-12-28 report); that pass was discarded and
  the whole sweep repeated on the quiet box (triad 14.9–16.1 GB/s, gather
  6.6 ns). The regenerated report reflects the `44e3d883` quiet pass
  (3-repeat CPU matrix medians + refined + GPU + 24 host ANN-Benchmarks runs +
  production concurrency; 203 vector records verified, 0 failures / 0 warnings).
- **Out-of-core and MuSiQue re-runs (`v0.21.0`)**: §11–§13 (BigANN 10M
  `table1`–`table3`, Cohere 10M `table4`, BigANN 100M `table7`–`table8` +
  `table8_default_rf2`) and MuSiQue `table5` (full `f32`/`tq8`/`tq4` matrix
  including `Qwen3-Reranker-4B`, `Jev 1.13`, alternate embedders, and
  `ClusterIndex` codes-only baselines) were re-measured on `v0.21.0`
  (`2026-12-29`/`30`; prebuilt on-disk 100M database directories were reused
  rather than rebuilt from scratch). `entity_rag_results.json` and
  `musique_graphrag_sq8.json` were not re-run. §1 internal ANN-Benchmarks
  and §5 production concurrency were re-run on the shared host and land
  within session noise (−2…−10%), so no gain is claimed there.

### Changed

- **Simplified `BDB_*` environment variable surface (`75 → 27` runtime vars,
  plus 3 test-only) and living-doc audit**:
  - Collapsed cache knobs (`BDB_BLOCK_CACHE_GB`, `BDB_CLUSTER_CACHE_KIB`,
    `BDB_CLUSTER_CACHE_CAPACITY`, `BDB_DISK_CACHE`) into `BDB_CACHE_GB` and
    `BDB_DISK_CACHE_GB` (`0` disables disk cache).
  - Collapsed RAM knobs (`BDB_INGEST_MEMORY_BUDGET_GB`,
    `BDB_DATAFUSION_MEMORY_GB`, `BDB_DRIFT_MEMORY_MB`) into
    `BDB_MAX_INGEST_RAM_GB` and host/cgroup auto-detection.
  - Removed internal A/B, ablation, and micro-tuning env vars
    (`BDB_CLUSTER_SEARCH_MODE`, `BDB_CLUSTER_PREFETCH`,
    `BDB_CLUSTER_SELECTIVE_META`, `BDB_CLUSTER_STREAMING`,
    `BDB_CLUSTER_BUILD_*`, `BDB_CLUSTER_MAX_COUNT`,
    `BDB_INDEX_TARGET_SHARD_BYTES`, `BDB_INDEX_RESIDENCY_PROBE`,
    `BDB_KEEP_SEGMENT_VECTOR_INDEX`, `BDB_DISABLE_IP_RESCORE`, `BDB_EMEANS`,
    `BDB_READER_SKIP`, `BDB_REFINE_FACTOR`, `BDB_ROUTING_*`,
    `BDB_AUTO_CLUSTER_ALGORITHM`, `BDB_AUTO_CLUSTER_MIN_ROWS`,
    `BDB_AUTO_WARMUP`, `BDB_HARDWARE_PROFILE`, `BDB_MEMORY_STREAM_GBS`,
    `BDB_BANDWIDTH_PROBE`, `BDB_SEARCH_P50_BUDGET_MS`, `BDB_PARQUET_*`,
    `BDB_TARGET_PARTITIONS`, `BDB_MANIFEST_MAX_FILES_BEFORE_CONSOLIDATION`,
    `BDB_INGEST_BACKPRESSURE_GRACE_SECS`, `BDB_STREAMING_FLUSH_INTERVAL_SECS`,
    `BDB_COORDINATOR_IDLE_TIMEOUT_SECS`, `BDB_MIN_FREE_DISK_GB`,
    `BDB_WAL_COMPACT_MB`, `BDB_WAL_LEASE_TTL_SECS`, `BDB_WAL_SYNC_*`) and
    removed stale `BDB_MAX_CONCURRENCY` references from docs.
  - Inlined dead constant `cluster_index` env wrappers and cleaned stale
    removed `BDB_*` references from `benchmarks/`, `scripts/`, and `src/`
    comments/logs.
- **Auto cluster index remains opt-in (`src/core/config.rs`,
  `src/core/table/state.rs`)**:
  Defaults **off** so bulk ingest commits never trigger unexpected rebuilds;
  opt in per table with `Table::set_auto_cluster_index(true)` /
  `table.auto_cluster_index = True`, or process-wide with
  `BDB_AUTO_CLUSTER_INDEX=1`.
- **Memory-derived cache budgets (`src/core/cache.rs`, `src/core/resources.rs`)**:
  `BDB_CACHE_GB` defaults to `clamp(M / 16 GiB, 1, 16)` (was fixed `1`); block
  cache defaults to `clamp(M / 16 GiB, 1, 32)`; `ClusterIndex` cache derives
  as `BDB_CACHE_GB / 4`.
- **Default `ef_search`**: `clamp(4 * k, 32, 128)` when unset, with a floor
  of 100 for filtered queries, replacing the fixed 40 / 100
  (`src/core/index/hnsw_ivf.rs`, `src/core/index/cluster_index.rs`).
- **Raised `DEFAULT_CLUSTER_MAX_COUNT` (`4,096 → 65,536`)
  (`src/core/index/cluster_index.rs`, `docs/CONFIGURATION.md`)**:
  `auto_cluster_count` now scales `0.5 * sqrt(n)` through 100M (`5,000`), 1B
  (`15,811`), and 10B (`50,000`) rows before capping at `65,536` (~17.2B
  rows). Documented all 27 runtime `BDB_*` vars, `DEFAULT_CLUSTER_MAX_COUNT`,
  and `CentroidGraph` in `docs/CONFIGURATION.md`.
- **Auto cluster-artifact quantizer**: `f32` (`m=0`, capped at 256 MiB scan
  bytes) when `<= 0.5 * M`, else `tq8` (`<= 0.9 * M`), else `tq4`
  (`src/core/table/write.rs`).
- **MCP manifest version (`contrib/benodb-mcp/server.json`)**: bumped to
  `0.21.0`.

### Fixed

- **S3 client caching & bounded connection pool (`src/core/storage.rs`)**:
  `create_object_store()` now caches base `Arc<dyn ObjectStore>` (`AmazonS3`)
  clients in `S3_STORES` keyed by `(bucket, endpoint, access_key_id)` with
  `ClientOptions::new().with_pool_max_idle_per_host(32).with_pool_idle_timeout(60s)`,
  wrapping each path cheaply in `PrefixStore`. Previously, every call built a
  fresh `reqwest::Client`, DNS resolver, and TCP connection pool — leaking
  13.5k+ file descriptors, hammering `/etc/hosts` 38k+ times per flush, and
  triggering `EMFILE` under default `ulimit -n`.
- **Windows build fix (`src/core/index/residency.rs`)**:
  Gated the `mincore` residency import behind `#[cfg(unix)]`.
- **Polars feature fix (`Cargo.toml`)**:
  Removed invalid `polars-arrow` `ffi` feature and fixed corresponding unit
  tests.
- **SQ8 `InnerProduct` distance clamp (`src/core/index/sq.rs`)**:
  `PreparedSqQuery::distance()` no longer clamps negative `-dot` MIPS
  distances to `0.0` via `dist.max(0.0)` (retaining non-negative clamping for
  `L2`, `Cosine`, and `L1`).
- **Segment write error context (`src/core/segment.rs`)**:
  `File::create(&tmp_path)` now includes `tmp_path` in the error context.
- **Transient lock heartbeat renewal retries (`src/core/lock.rs`, #208)**:
  The background lease heartbeat task now retries transient object-store
  errors (`get`, body read, conditional `put_opts`, and fallback `put`) with
  jittered exponential backoff (`100 ms` base, `2 s` cap) while within the
  remaining confirmed lease TTL minus a safety margin, advancing
  `last_confirmed_expires_ms` only after a renewal `PUT` succeeds.
  Ownership/generation mismatches, malformed lock payloads, `NotFound`,
  `Precondition`, `AlreadyExists` (including cloud-wrapped
  `PreconditionFailed`), and permission/auth errors continue to fail closed
  immediately. Added fault-injecting unit tests covering recovery, immediate
  fail-closed behavior, and TTL exhaustion.
- **Bounded position-delete fetch concurrency (`src/core/reader/delete.rs`)**:
  Replaced the unbounded `futures::future::join_all` in
  `load_merged_deletes_inner()` with a process-wide semaphore
  (`POSITION_DELETE_FETCH_CONCURRENCY = 16`) and `buffer_unordered(16)`.
  Previously, multi-segment callers (`merge`, `primary_key`, scans) running
  8–16 segments in parallel could fire hundreds or thousands of simultaneous
  object-store `GET`/`HEAD` requests when segments accumulated many
  `del-pos-*.parquet` files, saturating object-store I/O pools and starving
  lease heartbeats. Added a unit test verifying the process-wide concurrency
  cap across concurrent readers.
- **Delete-file-count compaction threshold (`src/core/compaction.rs`)**:
  Added `CompactionOptions::min_delete_files` (default
  `DEFAULT_MIN_DELETE_FILES = 16`; `0` disables) so `Compactor` rewrites
  segments that accumulate too many delete files even when
  `file_size_bytes >= min_file_size_bytes`. Added unit tests covering
  candidate selection and end-to-end delete folding with
  `min_file_size_bytes = 0`.
- **Obsolete V2 position-delete pruning on segment retirement
  (`src/core/manifest/manager/commit.rs`)**:
  Previously, `ManifestManager::commit()` pruned retired V3 deletion vectors
  whose target data file was no longer active, but retained every V2
  `DeleteContent::Position` (`del-pos-*.parquet`) file indefinitely — even
  after compaction rewrote every segment it referenced. When a commit retires
  at least one data file (compaction / CoW rewrite / drop; zero overhead on
  appends and MoR `AddDelete` commits), `commit()` now inspects V2
  position-delete files through the shared fetch semaphore and cache, dropping
  any file whose referenced data files are all gone from the active manifest
  (failing safe by keeping uninspectable files). Added tests verifying both
  pruning and retention of shared delete files referencing a still-live
  segment.
- **Compaction single-upload, transient `PUT` retries, and incremental wave
  commits (`src/core/compaction.rs`)**:
  `compact_bin()` previously uploaded each compacted data Parquet file twice
  (once before `finish_indexing()` and again in the `generated_files` loop)
  with no retry on transient upload failures, and `rewrite_data_files()` held
  every bin until a single commit at the very end. It now uploads the data
  Parquet once (recording path, size, and SHA-256 checksum on the first upload),
  retries transient `PUT` errors up to `5` times with jittered exponential
  backoff (`500 ms` base, `10 s` cap, failing immediately on definitive errors),
  and commits incrementally per wave of `max_concurrent_bins.max(1)` bins so
  late failures preserve completed waves. Also added per-entry transient read
  retries (`4` attempts, jittered `500 ms`→`10 s` backoff, buffering per entry
  so retries never duplicate rows) and exposed optional `max_concurrent_bins`
  and `min_delete_files` keyword arguments on Python `compact()` /
  `rewrite_data_files()`. Added unit tests covering read/write retries,
  definitive errors, single-upload verification, and incremental wave commits.
- **Symlinked local table roots and silent `rf > 1` rescore fallback
  (`src/core/segment.rs`, `src/core/table/read.rs`, #200)**:
  `path_is_under()` and `relativize_against()` now canonicalize local paths
  (including the longest existing ancestor for paths not yet on disk) when a
  direct lexical prefix match misses, so tables opened through a symlinked
  directory resolve their segment files identically under both canonical and
  symlinked roots. Stage-2 `rescore_cluster_candidates()` failures are wrapped
  in `ClusterRescoreError` and propagated instead of falling back to the
  per-segment scan and silently returning `recall = 0.0`. Added symlink
  regression tests in `src/core/segment.rs`.
- **Streaming multipart upload for large `.puffin` index bundles
  (`src/core/segment.rs`)**:
  Replaced `std::fs::read(&staging_puffin_path)` + single non-multipart
  `store.put()` with `upload_local_file_to_store()`, matching `write.rs` and
  `stage.rs`: bundles `<= MIN_MULTIPART_PART_BYTES` (`5 MiB`) still use a
  single `PUT`, while larger bundles stream in `multipart_part_bytes(len)`
  chunks via `put_multipart` (aborting cleanly on error) to avoid multi-GB RAM
  spikes, `180s` single-`PUT` timeouts, and S3's `5 GB` single-`PUT` ceiling.
  Added a streaming multipart round-trip test.

## [0.20.3] - 2026-12-26

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed

- **Auto cluster index guard (`src/core/table/write.rs`)**:
  `maybe_auto_build_cluster_index_async()` now skips columns whose Arrow type
  is not a float vector (`FixedSizeList<Float32|Float64>` or
  `List<Float32|Float64>`) via `is_vector_datatype()`. Previously, any table
  with `>= 250,000` rows and a non-vector index (`bitmap`, `bm25`, etc.) in
  `index_columns` failed on `commit()` with
  `RuntimeError: expected a vector column, found Int64` / `Utf8` under default
  settings (`BDB_AUTO_CLUSTER_INDEX` enabled). Added unit test
  `auto_cluster_guard_tests::accepts_only_float_list_vector_columns`.

## [0.20.2] - 2026-12-22

### Rust Edition 2024

- Migrated all 6 workspace crates (`benodb`, `benodb-iceberg`, `benodb-gpu-ann`,
  `benodb-flight`, `benodb-search`, `benodb-mcp`) from `edition = "2021"` to
  `edition = "2024"` (MSRV remains `1.100.0`).
- Applied `cargo fix --edition`, collapsed nested `if let` blocks into Rust
  2024 `let` chains, and fixed 2 hardcoded MCP scratch-schema test assertions
  to use `scratch_schema_for_subject(...)`.

### Security, correctness, and Iceberg lineage fixes (#196)

- **Manifest pruning (`src/core/manifest/manager/load.rs`)**:
  `load_manifest_list_decoded` now only decodes and prunes `identity` partition
  fields (keyed by source column name), preventing transformed bounds (`day`,
  `year`, `bucket`, `truncate`) from causing false manifest pruning.
- **MCP tenant isolation (`contrib/benodb-mcp/src/server.rs`)**:
  `scratch_schema_for_subject` appends a 12-hex-char SHA-256 suffix of the raw
  trimmed subject so distinct subjects that sanitize alike cannot collide;
  `default_scratch_ttl()` now logs a warning on unparseable
  `BDB_MCP_SCRATCH_TTL_SECS` and keeps the 24h default (`"0"` explicitly
  disables expiration).
- **Path traversal (`src/core/table/stage.rs`)**:
  `register_parquet_files_async` explicitly rejects relative `..` components
  and propagates `Path::parse` errors instead of falling back to `Path::from`.
- **Keyset delete (`src/core/table/maintenance.rs`)**:
  `delete_by_keys_async` skips SQL `NULL` rows before string comparison (so
  `"null"` cannot delete `NULL` rows), keeps literal `""` keys, and quotes the
  column name in its coarse-prune SQL.
- **Bulk-load deferral (`src/core/table/write.rs`)**:
  `maybe_auto_build_cluster_index_async` returns early when `defer_indexes` is
  set so bulk loads do not trigger a mid-load cluster-index build.
- **CUDA vector cache (`src/core/index/gpu.rs`)**:
  Caps `CudaBackend` cached vector batches at `MAX_CACHED_VECTOR_BYTES` (64 MiB)
  to bound host+device memory.
- **Iceberg lineage counts (`benodb-iceberg`, `manifest/manager/commit.rs`)**:
  Added `ManifestChunk` and tracked `added` vs `existing` file/row counts
  separately in `ManifestListEntry` to match entry lineage (`status = 0`).
- **Commit-group CAS (`src/core/table/commit_group.rs`)**:
  Uses conditional `PutMode::Create` / `PutMode::Update` for `LATEST.json`
  (falling back to unconditional PUT only on `NotImplemented`/`NotSupported`).
- **Puffin codec map (`src/core/index/hnsw_ivf.rs`)**:
  Keyed `load_lazy_from_store` codecs by `(offset, length)` span instead of raw
  `filename`.
- **Workspace clippy cleanup**: cleared all remaining warnings across
  `benodb-flight` and integration tests (`test_delta_crawler`,
  `test_embedded_concurrency`, `test_register_parquet_inplace`,
  `test_storage_stall`).

### Ranged Puffin reads on object stores (#194, #195)

- Added `read_puffin_footer_ranged`, `read_puffin_blob_range`, and
  `read_puffin_blob_by_type_ranged` in `src/core/puffin.rs`, charging every
  ranged GET to `CLUSTER_RANGE_GETS` / `CLUSTER_RANGE_BYTES`.
- `HnswIvfIndex::load_centroids_from_puffin` uses ranged GETs on remote object
  stores instead of downloading the whole container (local stores keep `mmap`).
- `HnswIvfIndex::load_from_puffin` now uses a range-backed `LazyPuffinBlobs`
  (`PuffinBlobSource::Remote`) on remote object stores — fetching only the
  footer trailer, footer payload, and centroids blob at load time (3 ranged
  GETs), then hydrating only the probed clusters' graph and mapping blobs via
  `HnswIvfIndex::hydrate_clusters` before `search_hnsw_ivf`.
- Added `tests/test_puffin_range.rs` verifying GET/byte counts, cache reuse,
  and exact top-1 search; fixed `clippy::items_after_test_module` in
  `src/core/puffin.rs`; serialized the global staging-dir leak check in
  `tests/test_embedded_concurrency.rs` with `STAGING_GATE` to fix the parallel
  `llvm-cov` flake.

### 8-bit quantizers default to a refine factor of 2

`QuantizerImpl::default_refine_factor` now returns 2 for the 8-bit quantizers
(`tq8`, `sq8`) and keeps 4 for 4-bit `tq4` — the highest-recall configuration
per precision in `BENCHMARK_REPORT.md` §9. A search that passes no explicit
`refine_factor` now reranks 2k candidates from Parquet: 1M SIFT TQ8 cluster
search at default probes moves from recall 0.9778 @ 320 qps to **0.9994 @
255 qps**; glove-100 1.18M reaches 0.9812 @ 129 qps (was ~0.908 at rf=1).

### Automatic table-level cluster index for large tables (BDB_AUTO_CLUSTER_INDEX)

A vector-indexed table above `BDB_AUTO_CLUSTER_MIN_ROWS` rows (default
250,000) now builds the table-level cluster artifact on commit when none
exists: codes-only (`m=0`), auto cluster count (`k=None`), TQ8 codes (8-bit
Blocked8 rotation + SQ — the engine default; `BDB_AUTO_CLUSTER_ALGORITHM=sq8`
or `tq4` overrides, per BENCHMARK_REPORT.md §9/§11.1/§12) and the table's
configured metric. Without it a 1M-row table queried the per-segment HNSW
graph (~129k distance evaluations per query, 74.9 qps at recall 0.9846); the
cluster artifact serves IVF probes + quantized codes + Parquet rerank. Set `BDB_AUTO_CLUSTER_INDEX=0` to disable;
`BDB_AUTO_CLUSTER_MIN_ROWS=N` to move the threshold. Existing artifacts are
never rebuilt.

### Query work counters for the retrieval stages

`bdb.reader_stats()` now also returns the work the retrieval stages actually
did, reset with the existing `bdb.reset_reader_stats()` before a measured pass:

- `graph_nodes_visited` — HNSW graph nodes expanded (popped from the candidate
  set) during traversal;
- `graph_distance_evals` — distance evaluations performed during graph
  traversal;
- `codes_decoded` — quantized codes decoded and scored by the cluster index;
- `candidates_produced` — candidates produced by the ANN stage before the final
  top-k truncation;
- `exact_distance_evals` — exact float32 distance evaluations (the Parquet
  rerank and the unquantized cluster fallback).

Documented in `docs/BENCHMARKING.md` §"Query work counters".

### Shared residency probing, throttling harness, and benchmarks

- Extracted shared `MmapOwner`, `mincore` residency-probe helpers, and one
  `BDB_INDEX_RESIDENCY_PROBE` gate in `src/core/index/residency.rs`, applied
  across cluster index, `hnsw_ivf` mmaps, and CSR graph mappings.
- Added the HTTP-aware object-store throttle proxy, shared `ThrottledStore`
  in `core::testing`, WAL part upload retry in `bench_throttling`, and
  `tests/test_storage_stall.rs`.
- Added the cluster-index benchmark harness (`run_cluster.py`) and
  documentation, plus the 1M CPU `gist-960-euclidean` competitor result.

## [0.20.1] - 2026-12-21

v0.20.1 is a patch release with no breaking API changes. It adds an opt-in
codes-only (no-graph) `ClusterIndex` build mode (`m=0`), auto-selected default
cluster counts (`k=None` / `k=0`), and the `InfinoAdapter` competitor harness.

### ClusterIndex: codes-only build mode and auto cluster count (#189, #190)

- **Codes-only build mode (`m=0`)**: passing `m=0` to `rebuild_cluster_index`
  (or `ClusterIndex::build_from_*`) skips per-cluster HNSW graph construction,
  temporary dump files, and `hnsw-graph` Puffin blobs. On 1M `SIFT-128`
  (`k=512`), build time dropped from `69.63 s` to `36.88 s` (`-47.0%`) for `SQ8`
  and from `53.88 s` to `37.04 s` (`-31.3%`) for `TQ8`, while total on-disk
  footprint dropped from `1,042.07 MB` to `629.98 MB` (`-39.5%`) with identical
  `0.9896` Recall@10. Default `m=16` shards remain fully readable by v0.20.0;
  opt-in `m=0` shards require v0.20.1+.
- **Auto cluster count (`k=None` / `k=0`)**: adds `auto_cluster_count(row_count)`
  using a `0.5 * sqrt(n)` heuristic clamped to `[16, 4096]` for tables with at
  least 16 rows (`k=500` at 1M, `1,581` at 10M, `4,096` at 100M), selected from
  a 1M `SIFT-128` ablation (`k=128..2048`). Python's
  `Table.rebuild_cluster_index` now defaults `k=None` instead of `1024`;
  explicit `k=...` values behave unchanged.

### Benchmarks

- Added `InfinoAdapter` (`--engine infino`) to
  `benchmarks/competitors/run_competitor.py`.

## [0.20.0] - 2026-12-19

v0.20.0 is a minor release. It adds SQL snapshot time travel (`AS OF` /
`AT SNAPSHOT`), zero-copy registration of externally-written Parquet files,
cross-table atomic commit groups, keyset deletes, bulk-load mode, table
observability (`stats()` / `snapshots()` and their SQL table functions), and a
machine-checked API parity contract across the Python, JNI and SQL connectors.
On the Iceberg path it adds manifest-list pruning by partition summaries,
expires snapshots/logs/metadata during `vacuum`, protects the live metadata
from orphan removal, and fixes manifest-entry lineage. There are no on-disk
format breaks: tables written by v0.19.x read unchanged.

It also adds MPS and AMD ROCm tensor-device support (`candle-metal`,
`Device::Mps`, ROCm LibTorch), the new `Tensor Stack` guide
(`docs/TENSOR_STACK.md`), and the `safetensors` dependency in the `torch`
extra; the minimum supported Python is now 3.11.

Documentation: ADR-012 records the core's cryptography boundary — standard
primitives only, no signing keys in the core, and the dated hybrid post-quantum
migration — and `SECURITY.md` points at it. No behaviour change.

### Tensor adapters: MPS (`candle-metal`, `Device::Mps`) and AMD ROCm (#138)

- **`candle-metal`** feature enables Candle's Metal backend on Apple Silicon
  (`candle-core/metal`); a Metal tensor is accepted and staged to CPU like the
  CUDA path. The macOS `metal` CI job builds the feature and runs
  `table::candle::metal_tests`.
- **PyTorch MPS**: `Table::to_tensors_async(..., Device::Mps)` and the other
  adapter entry points accept MPS tensors (staged to CPU first);
  `torch_accelerator_tensors_stage_through_cpu` covers MPS (and `Device::Cuda`
  on a ROCm build) and skips on a CPU-only LibTorch. New `torch-macos` CI job
  runs `table::torch` against the arm64 LibTorch 2.15.0 archive, published as
  `libtorch-macos-arm64-2.15.0.zip` on the `libtorch-2.15.0` release. The
  GitHub macOS runner lacks Metal 2.0, so the MPS probe skips there; the
  `metal` job's Candle Metal test runs on a real Metal device.
- **AMD ROCm**: no new feature — link a ROCm LibTorch
  (`rocm10.0`, `libtorch-shared-with-deps-2.15.0+rocm10.0.zip`, or a ROCm 10.0
  PyTorch wheel with `LIBTORCH_USE_PYTORCH=1`); `torch-sys` links `torch_hip` /
  `c10_hip` and `Device::Cuda(n)` is the HIP device. Documented in
  `docs/TENSOR_INTEROP.md`.
- **Python**: `Table.to_torch(device=...)` moves exported tensors to a torch
  device (`"mps"`, `"cuda"`, `"xpu"`; `"rocm"` aliases `"cuda"`), and
  `Device.auto_detect()` now detects torch's MPS backend on Apple Silicon.

### Python 3.11 minimum

- `requires-python` is now `>=3.11` in the core wheel and the connector
  packages (`benodb-search`, `benodb-mcp`, `bdb-flight`, `dbt-benodb`); the
  `Programming Language :: Python :: 3.10` classifier is removed and the PyO3
  stable ABI is `abi3-py311`. Release and docs workflows build on Python 3.11.
  Python 3.10 is no longer supported — PyTorch 2.15, the interop version in the
  tensor guides, requires 3.11+.

### Tensor stack guide, review fixes, and `safetensors` in the torch extra

- New `docs/TENSOR_STACK.md` ("Tensor Stack: PyTorch, safetensors, and
  Candle"): how Arrow/DLPack, PyTorch (`torch`, `tch`/LibTorch), Candle and the
  safetensors checkpoint format relate; pairwise interop; which runtime to
  pick; install recipes for Python, Candle and tch on CPU/CUDA/MPS/ROCm;
  worked cross-runtime examples; copy semantics, the `pa.foreign_buffer`
  lifetime contract, and pitfalls; a CI coverage table. Linked from the README
  and registered in the docs toctree alongside `TENSOR_INTEROP.md`.
- `benodb[torch]` now also installs `safetensors>=0.4` (the checkpoint format
  shared with Candle and tch).

### Table-property analyzer configuration (#118)

- **`analyzer` and `stopwords` table properties**: `analyzer = 'english' | 'standard'`
  (normalized to `analyzer:english` / `analyzer:standard`) and `stopwords = 'en'`.
  They are validated on every property commit (including
  `CREATE TABLE … WITH (analyzer = …)` and `ALTER TABLE SET TBLPROPERTIES`), so
  an unknown analyzer is rejected instead of being silently ignored.
- **BM25 build/query honour the property**: `set_index_columns` and the
  backfill/reindex paths apply the declared analyzer to BM25 columns that do not
  carry their own tokenizer, and an explicit index tokenizer that disagrees is
  rejected. Changing the property to a value that disagrees with an existing
  BM25 index fails closed with the column and the recorded analyzer in the error.
  Tests: `tests/test_analyzer_properties.rs`.

### GPU: cached vector uploads (#108)

- **`CudaBackend` caches the uploaded vector batch** (`cached_vectors` /
  `cached_binary_vectors`, keyed by content like the existing query cache), so
  repeated `compute_distance` calls over the same batch (e.g. a vector UDF
  evaluated row by row) reuse the device copy instead of re-uploading it. The
  k-means path already keeps vectors resident across iterations.

### AVX-512BW u4 codebook distance (#147 follow-up)

- **`l2_distance_u4_levels_avx512bw`** (AVX-512F + AVX-512BW, runtime
  detection, scalar tail) uses `_mm512_permutexvar_ps` for the 16-level lookup;
  dispatched ahead of AVX2 in `l2_distance_u4_levels`. Differential test
  `avx512bw_u4_levels_matches_scalar` gated on `BDB_REQUIRE_AVX512BW` for the
  `simd-avx512.yml` lane. Remaining from #147: AVX-512 FWHT and the asymmetric
  u4 scan kernels.

### Incremental CSR graph indexes for edge tables (#4)

- **Declaring `table_type = 'edge'` materialises the forward (source) and
  reverse (target) CSR overlays in core**: `replace_properties_async` calls
  `ensure_edge_indexes_async`, so Rust, Python and SQL `SET TBLPROPERTIES` all
  get them without duplicate caller-side calls.
- **Undirected CSR fast path finds the reverse index registered under the target
  endpoint column** (`graph_neighborhood`), matching `shortest_path` and
  `load_csr_pair` (previously only `{column}_rev` was checked).
- **Appends build CSR for the new segment only** — earlier segment CSR artifacts
  are not rebuilt — and both forward/reverse CSRs stay available across
  continuous appends. Test: `tests/test_csr_incremental.rs`.

### Graph table functions run off the JVM thread (stack-overflow fix)

- **`GraphTraversalTableProvider::scan`** now resolves the graph view and runs
  the traversal on a Tokio worker thread (2 MiB stack) via `Handle::spawn`, and
  the Trino `openQuery` / `openQueryMulti` JNI entry points run the whole query
  on one (`block_on_worker`). The nested async chain (graph view -> region
  estimate -> table scan -> manifest load) exceeded a 1 MiB JVM thread stack in
  debug builds and intermittently SIGSEGV'd the Trino connector tests (crash in
  jemalloc `rtree_read`). Covered by the Trino `TestBenoDBQueries` suite and
  `integration_test_sql_multi`.
- Removed a stale doc comment in `src/core/ffi.rs` that tripped clippy
  `empty_line_after_doc_comment` under `--features java`.

### BM25 query structures cached; default analyzer (#151)

- **`BM25_AUX_CACHE`** holds the derived per-index structures: a
  `term -> [(batch, row)]` posting dictionary plus `doc_lengths` dense by row
  id with `n_docs` / `avg_doc_len`, built once per cached inverted index
  (`HybridReader::build_bm25_aux`) and invalidated with the inverted cache
  (file / column / scoped / all). `keyword_search_index` looks each query
  token up instead of scanning every distinct key of every decoded batch
  (`O(tokens * vocab)`), and no longer re-fetches and re-parses the doclen
  Parquet blob on every query.
- **An omitted BM25 tokenizer now defaults to `analyzer:english`** (stop-word
  removal): `index_config` no longer rewrites an empty tokenizer to the plain
  standard tokenizer (and clears a stale value); the Python parser and
  `IndexAlgorithm::from_name("bm25")` default to the empty tokenizer. Existing
  indexes keep answering with the analyzer recorded in their footer.

### In-memory vector index: no second payload copy (#152)

- **`InMemoryVectorIndex` stores chunks (`Arc<Vec<f32>>` + start row).**
  `from_prepared` / `append_prepared` move the prepared buffer into a chunk
  instead of copying it again into one growing flat `Vec`; `extend_from`
  shares chunks by `Arc` clone; `search` reads chunks in parallel and reports
  global row ids.

### Policy tooling, effective permissions, denial metric (#114)

- **`bdb policy show|set|lint`**: show prints `.benodb-policy.json` (or the
  untrusted-connector floor), set updates readwrite / readonly / no-access /
  immutable / default-write-schema / description / lock-all-read-only, lint
  lists the schema prefixes present in storage and flags uncovered schemas
  plus contradictions (read-write vs veto overlaps, wildcard write, missing
  policy; exit 1 on findings). Core: `lint_policy` + `PolicyLintReport`.
- **`GET /_benodb/permissions`** on the search gateway returns the effective
  `SchemaPermissions` JSON (`SchemaPermissions::effective_permissions_json`).
- **`bdb_policy_denials_total{schema,action}`** (`POLICY_DENIALS_TOTAL`,
  `record_policy_denial`) is incremented by the search-gateway read/write
  guards and the MCP schema-policy denials.

### MCP per-session scratch namespace and TTL (#113)

- **Subject-derived scratch namespace.** An authenticated MCP session (JWT
  `sub` / API-key id) gets its own writable scratch schema
  `scratch_<subject>` (sanitised, bounded) as its default write schema and
  loses the shared `scratch` write grant; writes to another session's
  namespace are denied. The SSE auth middleware attaches the verified
  `AuthClaims`, and `POST /message` derives the subject from them.
- **Scratch TTL.** `BDB_MCP_SCRATCH_TTL_SECS` (default 86400, 0 = off); a sweep
  on each `tools/call` drops tables in the session scratch namespace whose
  first-seen time exceeds the TTL (`BenoDbSession::list_tables_in_schema`);
  policy-granted shared schemas are never collected.

### Flight SQL streaming subscriptions: `DoGet` + `DoExchange` (#117)

- **`benodb.Subscribe` is now a true stream**: the server holds one
  `Table::subscribe[_filtered]` subscription and emits one `FlightData`
  message per committed change event (the schema once, then `event_type` /
  `rows` rows) instead of one drain built from the `subscribe_events` SQL table
  function (which also missed events between polls).
- `follow: true` keeps the stream open (`max_events: 0` = unbounded) until the
  client disconnects; `follow: false` (default) is a one-shot drain bounded by
  `max_events` / `timeout_ms`. Backpressure is the response stream itself and
  a disconnect drops the subscription — there is no server-side buffer.
- `DoExchange` subscription: the first request `FlightData.data_header` is a
  prost-encoded Flight SQL `Any` (`type.googleapis.com/benodb.Subscribe`, same
  JSON body); `DoGet` keeps working with the ticket. Unknown table ->
  `INVALID_ARGUMENT`.
- Tests: `server/flight_sql/tests/test_flight_subscribe.rs` (follow-mode DoGet,
  one-shot timeout, unknown table, real gRPC `DoExchange` round trip).

### Native PyTorch (`tch`) adapter and zero-copy torch ingest (#138)

- **`--features torch`** links `tch` 0.27 against **LibTorch 2.15** (optional:
  the default build, `--features java` and the published wheels never link
  LibTorch). `src/core/table/torch.rs` mirrors the Candle adapter and uses
  only the fallible `tch::Tensor::f_*` API: `write_tensor_async`,
  `vector_search_tensor_async`, `to_tensors_async` (device staging via
  `f_to_device`; copies once into torch-owned storage because `f_from_blob`
  has no deleter hook — the zero-copy tensor boundary stays DLPack) and
  `tensor_stream_async` (snapshot-pinned, coalesced `RecordBatch` stream).
- **Python `Table.write(torch.Tensor)`** builds the Arrow vector column over
  `pa.foreign_buffer` for a contiguous CPU float32 tensor — the payload is no
  longer copied at ingest.
- Docs: `docs/TENSOR_INTEROP.md` (LibTorch section), `docs/governance/DEPENDENCY_RISK.md`
  (optional native runtimes).
- The LibTorch 2.15.0 CPU archive (129 MB + sha256) is published as the
  `libtorch-2.15.0` release asset on this repo; a CI `torch` job downloads and
  verifies it, then runs the torch adapter tests and no-panic clippy lints.
- **`pip install "benodb[torch]"`** extra: installs the `torch` Python package
  for the Python interop (`write`/`search` with torch tensors, `to_torch`,
  `benodb.torch.IcebergIterableDataset`). The Rust `tch` adapter stays a
  source build (`--features torch` + LibTorch); Cargo features cannot be
  switched on by a pip extra.
- No-panic cleanup: removed five `expect()`s (`time_travel.rs`, coalesce
  stream) and two `manual_checked_div` clippy errors, so
  `scripts/no_panic_check.sh` and the hard gate pass again.

### `repair_async` future is `Send` (fixes the `benodb-mcp` build)

- `Table::repair_async` built its per-entry check futures with a closure
  returning an async block whose `Arc<dyn ObjectStore>` parameter carried a
  higher-ranked `FnOnce` bound, making the future non-`Send`. Because the new
  `ALTER TABLE ... EXECUTE repair` action awaits it, `BenoDbSession::sql`
  stopped being `Send` and the MCP crate failed to compile. The futures are
  now built in a plain loop; `tests/test_sql_future_send.rs` guards the
  property.

### SQL snapshot time travel: `AS OF` / `AT SNAPSHOT` (#153)

- **`SELECT ... FROM t AS OF <version>` and `FROM t AT SNAPSHOT <version>`** read
  a pinned manifest version without moving the table head (batch and streaming
  both go through `sql_to_df`). `core::sql::time_travel::rewrite_sql` rewrites the
  table reference to a synthetic `__benodb_asof_<table>_<v>` name and registers a
  provider backed by a pinned `Table` handle; `Table::at_version_owned(version)`
  returns a clone with its own pin slot so other queries keep reading the head.
- Snapshot ids can be discovered from SQL with `benodb_snapshots('t')` (below).

### High-cardinality point lookups: binary search on the scalar posting map (#154)

- **Equality / `IN` lookups on identity scalar indexes binary-search the posting
  map** instead of scanning every distinct key. The posting map is written from
  a `BTreeMap`, so keys are sorted across the decoded batches;
  `lookup_equal_keys_binary` searches each wanted string/integer key in
  `O(log n)` comparisons and appends the delta-encoded row ids for hits. Other
  key types (float/date/boolean/binary), mixed values and timestamp-day maps fall
  back to the scan.

### Zero-copy ingest: `register_parquet_files` (#155)

- **`Table::register_parquet_files[_async](files)`** registers already-written,
  Iceberg-field-id-correct Parquet files in one manifest commit without copying
  or rewriting them. Paths may be table-relative (`seg_x.parquet` or hive
  `year=2024/seg_x.parquet`) or absolute under the table root (outside the root
  is rejected). Only each file's Parquet footer is read: `record_count` and
  column statistics (min/max merged across row groups, null counts summed) come
  from the footer, `file_size_bytes` from object metadata, partition values from
  the hive `name=value` path segments. The file schema must match the table
  schema and carry the table's Iceberg field ids in the `PARQUET:field_id`
  metadata (clear error naming the column and expected id). Format-version 2
  tables; idempotent (already-registered paths are skipped); PK tables validate
  the primary-key invariant. Python: `table.register_parquet_files(files)`.

### Cross-table atomic commit groups (#156)

- **New `core::table::commit_group` module.** Each member commits its staged
  manifest entries on its own table (unchanged single-table OCC, PK validation,
  publish); after every member committed, `{group_root}/_commit_groups/<id>.json`
  pins each member's manifest version and `LATEST.json` is replaced with one
  atomic PUT. A reader that needs an all-or-nothing view resolves the latest
  group record and pins each member to its recorded version (`at_version` or
  SQL `AS OF`), so a partial write-set is never observed through that path;
  per-table head readers keep normal snapshot isolation. On failure the group is
  not sealed (`LATEST` untouched) and retry is idempotent. APIs:
  `commit_group(root, &[(Arc<Table>, Vec<ManifestEntry>)])`,
  `load_latest_commit_group(root)`, `load_commit_group(root, id)`; Python
  `benodb.load_latest_commit_group` / `benodb.load_commit_group` (dicts).

### Iceberg metadata: manifest-list pruning, expiry, lineage, scaling (#157)

- **Manifest-list pruning by partition summaries.** `write_manifest_chunks`
  aggregates min/max per partition field per chunk; `write_manifest_list` emits
  the `partitions` summaries in partition-spec field order with Iceberg
  single-value binary bounds; the reader parses them
  (`load_manifest_list_decoded`) and planning skips manifest files that cannot
  match the predicate (`load_all_entries_pruned` / `load_all_entries_with_expr`),
  never pruning on an unknown/empty summary. 200k-entry soak (`year = 2012`,
  20 partitions): full decode 682 ms -> 28 ms pruned locally, 643 ms -> 28 ms on
  RustFS. Manifest lists written before this change carry no summaries and fall
  back to the full decode.
- **`vacuum` expires snapshots and metadata logs** in the table metadata
  (`snapshots`, `snapshot-log`, `metadata-log`) and reclaims old
  `metadata/v{N}.metadata.json` files; **`remove_orphan_files` never deletes**
  `metadata/`, `_commit_groups/`, `.benodb-policy.json` or lock files.
- **Manifest entry lineage.** The writer records each entry's own `status` and
  `snapshot_id` / `sequence_number` / `file_sequence_number`; entries carried
  over a manifest rewrite stay `EXISTING` with the numbers that added them, and
  only new files are `ADDED` stamped with the new snapshot. `read_manifest`
  unwraps Avro unions and parses the lineage fields.
- **Scale soak harness.** `tests/manifest_scale_validation.rs` and
  `docs/MANIFEST_SCALE_VALIDATION.md` (4k -> 200k entries, local and RustFS).

### Keyset delete: `delete_by_keys(column, keys)` (#165)

- **`Table::delete_by_keys[_async](column, keys)`** — key values are passed as
  data (string form, so numeric columns match) and held in a hash set, never
  parsed as an `IN (...)` literal (the >13 min 20k-element `price_id IN (...)`
  path). Coarse statistics pruning from the typed key range skips
  non-overlapping segments; each surviving segment's key column is scanned once
  (projected unless equality deletes need more columns); prior and equality
  deletes are honoured; returns the number of rows marked deleted. Python:
  `table.delete_by_keys`.

### Bulk-load mode: defer index maintenance (#167)

- **Table-level `defer_indexes` flag.** While set, the write / staged-write /
  ingest / merge paths append segments without index artifacts and without
  queueing background index builds; `build_deferred_indexes[_async]()` runs the
  idempotent `backfill_indexes` pass at the end. Rust: `set_defer_indexes`,
  `get_defer_indexes`, `build_deferred_indexes[_async]`,
  `MergePlanner::with_defer_indexes`; Python: `table.defer_indexes`,
  `table.build_deferred_indexes()`, `with table.bulk_load(): ...`. Measured
  (200 x 1k-row commits with a PK, local): 63.2 s -> 55.9 s; BM25/HNSW roughly
  neutral (finalize re-reads each segment from Parquet).

### Schema coercion on write (#168)

- **`write_arrow` / `write_pandas` coerce the incoming table to the target
  schema by column name**: missing columns are filled with nulls, compatible
  types are cast, and unknown/missing columns raise clear errors.
- **Coercion never narrows nullability**: a nullable incoming column (or one
  with nulls) stays nullable when the target column is still required, so the
  required → nullable schema evolution keeps working (the coercion was turning
  it back into a non-null field and Arrow rejected the batch with "declared as
  non-nullable but contains null values"). Regression tests in
  `tests/python/test_schema_coercion_nullability.py`.

### Observability: `stats()` and `snapshots()` (#169)

- **`Table::stats[_async]()`** returns a `TableStats` summary: logical row count
  (after deletes) and physical row count, data/delete/manifest file counts,
  total size bytes, index coverage, partition count and top-20 partitions, the
  current snapshot, snapshot count and the `needs_compaction` hint.
- **`Table::snapshots[_async](limit=None)`** returns the manifest-version
  history newest-first (`{version, timestamp_ms, parent_version}`). Python:
  `table.stats()` (dict) and `table.snapshots(limit)` (list of dicts).

### Streaming reads: `batch_size`, `iter_batches()`, lazy polars `scan()` (#170, #171)

- **`coalesce_record_batch_stream(stream, batch_size)`** in core and
  `to_arrow_stream(..., batch_size=None)` coalesce the scanner's small batches
  into ~`batch_size`-row batches (tail flushed at the end). Python
  `Table.iter_batches(batch_size=65536)` yields `pyarrow.RecordBatch` without
  materializing the result; `Table.scan(...)` returns a `polars.LazyFrame`
  backed by the Arrow C stream (`pl.scan_arrow_c_stream`) with filter/column
  pushdown.

### `vacuum` uses bulk deletes (#172)

- **Unreferenced manifests and data files are deleted through
  `ObjectStore::delete_stream`** instead of one `store.delete()` round-trip per
  object (on S3 this issues batched `DeleteObjects`; local stores delete with
  bounded concurrency); a `Vacuum complete` summary logs totals. Fresh local
  RustFS measurement: 61 files in 4.3 s.

### `set_primary_key` propagates errors (#173)

- **Sync `Table::set_primary_key` returns `Result`** and no longer swallows the
  "No schema found" error on a schema-less path (`bdb.Table(uri,
  primary_key=...)` now raises instead of silently leaving the PK unset).
  `Table.create(uri, schema, ..., primary_key=...)` orders schema creation
  before the PK.

### `BDB_WAL_DIR` is namespaced per table (#159)

- **`resolve_wal_dir` appends the table's `safe_uri` suffix under
  `BDB_WAL_DIR`** (the same scheme the default staging dir uses), so WAL segments
  from one table can no longer replay into another. An explicit
  `with_wal_dir` stays verbatim; local tables keep `<table>/_wal`.

### `table.repair()` and `Catalog::purge_table()` (#160, #161)

- **`Table::repair[_async]()`** heads every manifest entry's data file (16
  concurrent) and commits a new manifest dropping entries whose file is
  `NotFound` (transient errors keep the entry); returns
  `RepairReport { entries_checked, entries_removed, missing_files }`. The
  "Failed to get segment metadata" error now names the segment and hints at
  `table.repair()`. Python: `table.repair()` -> dict.
- **`Catalog::purge_table(ns, table)`** loads the table metadata, drops the
  catalog entry, then deletes every object under `metadata.location` with
  `delete_stream` (same batched path as vacuum); exposed on all Python catalog
  adapters. `drop_table` stays metadata-only; use `purge_table` when the storage
  should go too.

### Merge / upsert performance (#164)

- **Batch primary-key uniqueness on the write path.** The write and both
  staging paths collect the batch key set and run one existence check (manifest
  loaded once, each segment's PK column projected and scanned once, 8-way
  parallel, hash-set lookup) instead of one manifest reload + reader per row.
  47.5k rows into a populated PK table: ~103 s -> 0.25-0.33 s; a duplicate is
  rejected in 0.04 s.
- **Merge path: concurrent segment scans and parallel pruning.**
  `prune_segments` tests 16 segments concurrently (reader config carries
  `file_size`, no per-segment `head()`); `execute_merge` scans each candidate
  segment in its own task (16 in flight), projecting only the key columns; and
  `bloom_may_contain_any` + `load_column_bloom_filters` fetch one
  metadata/bloom pair per segment with in-memory checks for the whole key set.
  Measured (200 segments x 1k rows, local): 1k-row update merge 1.03 s -> 0.28 s
  (prune 970 ms -> 31 ms); all-new merge 1.28 s -> 0.20 s.

### SQL metadata table functions: `benodb_snapshots()` / `benodb_table_stats()`

- **Two read-only DataFusion table functions** registered on the engine session
  and every ad-hoc SQL context (`Table::sql`, `sql_multi`, Python
  `execute_sql`), so Python `Session`, Flight SQL, Spark/Trino `openQuery`, dbt
  and MCP inherit them with no per-connector code:
  - `benodb_snapshots('t'[, limit])` -> `snapshot_id`, `parent_snapshot_id`,
    `committed_at` (the snapshot ids `AS OF` consumes);
  - `benodb_table_stats('t')` -> `row_count`, `physical_row_count`,
    `data_file_count`, `delete_file_count`, `manifest_file_count`,
    `total_size_bytes`, `partition_count`, `snapshot_count`, `needs_compaction`,
    `index_coverage` (JSON).
- `registered_table_functions()` now lists graph + `subscribe_events` + the two
  metadata functions.

### API parity contract across Python, JNI and the SQL connectors

- **`docs/API_PARITY.md`** records the contract: SQL is the universal surface;
  PyO3 delegation; JNI symbol rules with the documented Trino-only / Spark-only
  exceptions; gateway and Flight surfaces; and the connector boundaries that are
  by design.
- **`tests/python/test_jni_parity.py`** — every native declared in the Trino Java
  / Spark Scala bridges has a matching `Java_com_benodb_*` export in
  `src/core/ffi.rs` and vice versa (no dead exports); the two connectors expose
  the same JNI operation set modulo the documented exceptions.
- **JNI fixes:** Trino gains `deleteRowsBatch`; Spark declares
  `setGpuDevicePool` (the Rust export existed but had no Scala native) and wires
  the device pool in `GpuContextResolver` like Trino; four dead JNI exports
  removed (`trino.BenoDBPageSource.openSession` / `readBatch`,
  `trino.BenoDBSplitManager.getSplits`, `spark.BenoDBScanBuilder.getSplits`).
- **SQL:** new `ALTER TABLE ... EXECUTE repair` table action
  (`Table::repair_async`), reachable from every SQL surface.
- **`tests/python/test_gateway_parity.py`** — MCP `tools/list` == `tools/call`
  == the guide's tool table (12 tools, all documented now; the guide listed 3);
  search-gateway ES/Qdrant routes match their compatibility matrices
  (`_graph_search`, `_rebuild_cluster`, `_warmup`, `DELETE /_search/scroll/{scroll_id}`
  were undocumented); core search capabilities and policy enforcement asserted.
- **`tests/python/test_flight_parity.py`** — Flight SQL RPC surface (statements,
  prepared statements, metadata, transactions, statement update/ingest), the
  `benodb.Subscribe` change-feed ticket, `rebuild_cluster_index` / `warmup`
  actions, `require_write_access` guards, and the new "Flight SQL Surface"
  section in `docs/integrations/FLIGHT_SQL.md`.

### Build / Tests / Docs

- `Cargo.lock` / `fuzz/Cargo.lock` refreshed; `cargo fmt` clean; new tests:
  `test_sql_time_travel`, `test_secondary_equality_index`,
  `test_manifest_entry_lineage`, `test_iceberg_metadata_hygiene`,
  `test_register_parquet_inplace`, `test_commit_group`, `test_delete_by_keys`,
  `test_bulk_load_mode`, `test_repair`, `test_table_stats`,
  `test_record_batch_stream_coalesce`, `test_pk_batch_validation`,
  `test_merge_parallel_scan`, `test_set_primary_key_error`,
  `test_metadata_table_functions`, `manifest_scale_validation`, plus the Python
  parity suites above.
- Docs: `API_PARITY.md` (new), `MANIFEST_SCALE_VALIDATION.md` (new),
  `ICEBERG_COMPATIBILITY.md`, `CONCURRENCY.md`, `PYTHON_VECTOR_API.md`,
  `docs/integrations/{MCP,FLIGHT_SQL}.md`, the OpenSearch compatibility matrix,
  and `docs/INDEX.md`.

## [0.19.3] - 2026-12-18

v0.19.3 is a patch release fixing three correctness and diagnostics defects.
There are no public API or on-disk format changes.

### Logical `row_count` (#162)

- **`TableStatistics.row_count` is now logical (post-delete).** The statistics
  path previously summed the manifest's physical `record_count` across data
  files, so rows hidden by merge-on-read position deletes, deletion vectors, or
  equality deletes were still counted. `table.row_count` / `statistics.row_count`
  now subtracts position deletes and applies equality deletes (streaming only
  the equality-delete key columns), matching `SELECT count(*)` and `to_polars()`.
  `list_data_files()` still reports each file's physical row count.
- **Documented semantics** in the Python/Rust docstrings and Iceberg storage
  guide.

### Primary-key lease diagnostics and lock-file cleanup (#163)

- **Released `pk_commit_*.lock` files are removed instead of accumulating.**
  Release now transitions the active lease to a short-lived releasing marker
  with a conditional update and then deletes the object; while the marker is
  unexpired no concurrent acquirer can steal the path, so the delete cannot
  race a new holder. Legacy `expires_at: 0` tombstones are claimed and removed
  on the next acquisition/release.
- **Lease-lost errors now identify the holder.** Fencing/expiry/heartbeat
  failures include the current owner, expiry, and generation alongside our own
  owner and generation (for example `owner 'other' expires_at ... generation 9`,
  expected `generation 1`).
- **Concurrent-writer documentation** in `CONCURRENCY.md` describes the
  per-table `_metadata/pk_commit_<hash>.lock` publication lock and how to find
  it via `Table::pk_lock_path`.

### Bitmap index pushdown for `IS NULL` / `IS NOT NULL` and explain reporting (#166)

- **`IS NULL` / `IS NOT NULL` now use scalar/bitmap indexes.** Previously these
  predicates produced no `QueryFilter`, so `to_polars(filter=...)` and SQL scans
  fell back to a full table scan even when the column carried a bitmap index.
  They now map to a null-test predicate answered from an identity-analyzed
  inverted/bitmap index (`all rows - non-null postings`), with fallback to a scan
  for tokenized indexes or legacy `.idx` blobs. `IN (...)` continues to use the
  same index path and is covered by regression tests.
- **`EXPLAIN` visibility.** `table.explain()` reports the predicate op
  (`IS NULL`, `IN`, ...), the actual access path (`Bitmap Index (Puffin)` vs
  `Inverted Index` / `Full Scan`), estimated selectivity, and how many scanned
  segments the index prunes to zero rows. Manifest/row-group pruning now
  understands null predicates (including `null_count` based `StatsNoNulls`).
- **Documented supported predicate shapes** in the Iceberg storage guide.

## [0.19.2] - 2026-12-16

v0.19.2 is a point release fixing Python catalog handles. `catalog.load_table()`
and the other catalog adapters previously returned the raw Rust `Table`
handle, so Python methods such as `to_polars`, `upsert`, `vector_search`, and
`graph_rag_search` were missing depending on how a table was opened (#158).

### Python Catalog Wrapper Parity (#158)

- **Catalog loads return `benodb.Table`.** All catalog adapters (memory, JDBC,
  REST, Glue, Hive, Nessie, S3 Tables, Unity) wrap the loaded table in the
  package-level `Table` adapter through `Table._from_inner`.
- **Same surface from every open path.** `open_table(uri)` and
  `catalog.load_table(...)` now expose identical methods, including
  `to_polars(filter=..., columns=...)`, `upsert`, `primary_key`, and
  `vector_search`.
- **Regression tests.** Added tests asserting wrapper type, method surface,
  zero-copy Polars conversion, and parity between URI and catalog opens.

## [0.19.1] - 2026-12-15

v0.19.1 fixes vector columns in the Iceberg table metadata. Tables written
through v0.19.0 recorded a `FixedSizeList<Float32>` column as the type string
`fixedsizelist(N x float32)` in `metadata/vN.metadata.json`, which is not part
of the Iceberg type grammar. External readers that parse the metadata rejected
the table: DuckDB `iceberg_scan` failed with `Invalid fixed type format`, and
PyIceberg failed with `Could not match fixedsizelist`, while scalar tables and
direct Parquet reads worked. BenoDB's own reader accepted the string, so no
internal round-trip test saw the defect.

### Iceberg Vector Column Compatibility

- **Vector columns are written as canonical Iceberg `list<float>` (or
  `list<double>`).** The fixed length travels in a `benodb-fixed-size`
  attribute on the `list` type object. Standard readers ignore the attribute
  and see a `list<T>` column; BenoDB restores `FixedSizeList<T, N>` on
  open. The element type now round-trips, so a `Float64` vector column no
  longer collapses to `Float32`.
- **Existing tables still open.** A manifest carrying the legacy
  `fixedsizelist(N x T)` type string parses as before. The change is on the
  write side; no migration is needed for v0.19.0 tables.
- **Conformance tests.** The `benodb-iceberg` crate has unit tests for the
  canonical list JSON, the dimension attribute, the `Float64` element type,
  legacy string parsing, and plain `list` columns not being misread as
  vectors. It also rejects primitive type names outside Iceberg's schema
  grammar (`float16`, unresolved Arrow spellings) before metadata JSON is
  emitted. Integration tests verify that DuckDB `iceberg_scan` and PyIceberg
  read a BenoDB table with a vector column, and that `read_parquet` stays
  independent of the Iceberg metadata. `duckdb` and `pyiceberg` are now in the
  `dev` extras so CI's integration shard runs both suites, and the local
  pre-release gate runs the DuckDB interop test. The `iceberg-rust` oracle
  fixture now includes a vector column and asserts the upstream schema parser
  exposes it as `list<float>`.
- **Docs.** `docs/ICEBERG_COMPATIBILITY.md` documents the
  `benodb-fixed-size` attribute.

### DuckDB Vector Baseline in the Benchmark Report

- **DuckDB `vss` extension HNSW measured on all eight 20k datasets.** The
  `vss` extension provides an in-memory, uncompressed `f32` HNSW graph queried
  through SQL. Under the shared 8 vCPU / 16 GiB Docker envelope, SIFT-128
  records `0.9986` Recall@10 at `690.1` Row QPS (p50 `1.433` ms) against
  BenoDB `f32` at `0.9970` Recall@10 and `1485.9` Row QPS. The `Index (MB)`
  column is the in-memory database footprint (table plus graph), and the SQL
  parse/bind cost is included per call.

## [0.19.0] - 2026-12-14

v0.19.0 changes the BenoQuant code format, adds native tensor adapters over the
DLPack boundary, moves the CUDA backend to `cudarc 0.19` with a two stream
pipeline, enables sequential page cache warming by default on local cluster
reads, and lets table rebuilds select quantizers (`tq4`, `sq8`, `tq8`, `pq`,
`f32`) explicitly. A Puffin blob written by v0.18.x still loads: a payload without the
new rotation and codebook fields is decoded as the legacy layout. The tensor
work covers Candle and PyTorch on CPU, and Candle staging through a CUDA
device. On the GPU side, single query distance now stays on the CPU on this
host because the measured crossover is high, and batches above 32,768 vectors
overlap upload with compute across two streams.

### BenoQuant: Block Rotation, 4-bit Codebook, Calibration (#147)

- **The rotation acts on blocks of eight coordinates.** The Rademacher signs
  are folded into groups of eight, so the Walsh-Hadamard transform is exact
  for any dimension that is a multiple of eight. A 768-dimensional vector
  keeps 768 codes instead of padding to 1,024. At 768 dimensions the TQ4 code
  drops from 514 to 386 bytes and the TQ8 code from 1,024 to 770 bytes.
- **TQ4 carries an f16 renormalization scalar; Blocked8 TQ8 drops it for the
  fast L2 scan.** The two bytes remove the shrinkage that uniform
  quantization introduces at 4 bit. At 8 bit the shrinkage is small enough
  that the trailing scalar cost more in scan bandwidth than it recovered in
  recall, so the default Blocked8 TQ8 code carries no scalar and serves from
  the fast L2 u8 kernel; artifacts whose manifest sets `renorm=true` keep the
  scalar and the scaled scan path.
- **The fast L2 u8 kernel handles the trailing scalar.** `DistL2u8` reads the
  f16 scale that follows the code bytes and folds it into the calibrated
  distance, so a renorm carrying artifact scans through the same batch loop
  as one without it.
- **TQ4 defaults to Stage 2 refinement (`refine_factor = 4`).** 4 bit codes
  cap out around 0.77 recall@10 without rescoring on the benchmark corpora;
  the default now recovers 8 bit parity while an explicit
  `refine_factor = 1` still honors the raw codes path.
- **TQ4 stores a 16 level Lloyd-Max codebook** fitted to the rotated marginal.
  Uniform levels over the global minimum and maximum spend code space on
  sparse tails; the fitted codebook spends it where the coordinates live.
  Encode, decode, and the graph build distance share the same codebook.
- **Optional per coordinate calibration** (`HnswTq4 { calibrate: true }`,
  `calibrate=True` in Python) fits a shift and a scale per rotated coordinate
  and refits the offset, scale, and codebook on the calibrated values.
  Training stays uncalibrated, and the pass is off by default. TQ8 rejects it:
  a per coordinate rescale removes the shared uniform grid TQ8 relies on.
- **An AVX-512BW lane for u8 L2.** The 64 byte loop takes the unsigned byte
  difference as `max - min`, widens it to 16 bit lanes, and squares pairs with
  `_mm512_madd_epi16`. A masked load handles the tail. Integer addition is
  associative, so the AVX-512 and AVX2 totals are bit identical, and the
  differential test demands equality at every length from 0 to 200. The f32
  lanes stay on SimSIMD, which already selects AVX-512 at runtime.

Recall@10 on the first 6,000 vectors of each ann-benchmarks corpus, 200
queries per corpus:

| corpus | TQ4 before | TQ4 after | TQ4 calibrated | TQ8 before | TQ8 after |
| --- | --- | --- | --- | --- | --- |
| sift-128 | 0.8340 | 0.8775 | 0.9170 | 0.9875 | 0.9865 |
| glove-100 | 0.8340 | 0.8710 | 0.8850 | 0.9845 | 0.9875 |
| fashion-784 | 0.8135 | 0.9125 | 0.9405 | 0.9930 | 0.9905 |

### Vector Search: InnerProduct Ranks by True Dot (#150)

- **The quantized scans and the exact rescore now rank in the same space.**
  The SQ8 and BenoQuant ADC scans grouped `Cosine | InnerProduct` into one arm
  and computed cosine distance for both, while the Stage 2 exact rescore
  implements true inner product (`-dot`). On an unnormalized corpus declared
  as `inner_product` the two stages ranked in different spaces, and
  `refine_factor > 1` actively degraded recall: Cohere 10M measured 0.9172
  Recall@10 at `refine_factor = 1` and 0.4281 at `refine_factor = 4`, with
  larger factors scoring worse. The fix splits the IP arm at every scan site;
  the kernels already return `(dot, v_norm_sq)`, so IP ranks by `-dot` and the
  ascending threshold logic is unchanged. The HNSW graph build already
  implemented true IP, so codes mode and graph mode agree on one artifact.
- **Conformance tests pin the property.** Both quantizers carry a test that
  scans an unnormalized corpus with an order of magnitude norm spread and
  asserts the scan's top 10 matches the exact IP top 10; an end to end probe
  on a synthetic IP table confirms `refine_factor = 4` no longer degrades
  recall.

### Tensor Interoperability (#138)

- **The DLPack boundary covers four element types.** `float32`, `float16`,
  `int64`, and `uint8` each map to their DLPack code, bit width, and natural
  alignment. Export checks the byte length and alignment before it hands out
  an Arrow allocation; import validates the descriptor once and returns an
  error for the wrong requested type instead of reinterpreting bits. The
  producer's deleter runs exactly once, including on the type mismatch path.
- **The Candle adapter** (`--features candle`) adds
  `write_candle_tensor_async`, `vector_search_candle_async`, and
  `to_candle_tensors_async`. The adapter copies at the Arrow boundary because
  Candle owns a `Vec<T>` and Arrow buffers are reference counted and read
  only. Nulls are rejected rather than zero filled.
  `candle-cuda = ["candle", "candle-core/cuda"]` lets a tensor live on
  `Device::Cuda`; the adapter stages it to CPU before ingest, so write,
  export, and search keep the CPU path.
- **Candle on two devices.** A CUDA tensor and a CUDA id tensor write,
  export, and search through the staging path on both CUDA devices.
- **`Table.to_torch` exports DLPack capsules** for `float32`, `float16`,
  `int64`, `uint8`, and `FixedSizeList<Float32>` columns. The default is zero
  copy and the tensors alias read only Arrow buffers; `copy=True` returns
  writable clones. Other dtypes fall back to the pyarrow NumPy view. The
  capsule destructor tells an unconsumed `dltensor` from a consumed
  `used_dltensor`, so torch owns the deleter exactly once.
- **`Table.uri`, `Table.at_version`, `Table.unpin`, and
  `Table.pinned_version`** are exposed to Python, and
  `benodb.torch.IcebergIterableDataset` pins one manifest version per worker
  and shards scan batches. It requires a spawn based `DataLoader` because the
  engine owns a Tokio runtime.
- **DLPack verification** runs against torch 2.15.0+cu132: eleven pytest cases
  pass, including capsule lifetime and a two worker `DataLoader`.

### GPU Transfers and Dispatch (#107, #108, #109)

- **`cudarc 0.19` with runtime loading.** The backend owns a `CudaContext`,
  the default stream, and a second stream forked from it. Kernels are loaded
  once into a name keyed map because 0.19 dropped the module level function
  cache. Uploads go straight from the caller's slice, so the temporary host
  `Vec` copy per transfer is gone. Fallback runtime loading keeps a plain
  `--features cuda` build free of `nvcc` and any link time `libcuda` stub;
  Candle's `dynamic-linking` selection wins when both features are enabled.
- **Batched distance tiles across two streams.** The vector set splits into
  32,768 vector tiles that alternate between the streams, so the upload for
  tile `i + 1` overlaps compute and download for tile `i`. Results are
  drained oldest first into the output matrix. Each stream owns its query
  upload, which avoids a cross stream event per tile.
- **The uploaded query is cached per device.** Repeated searches with the
  same float or binary query skip the H2D copy. The cache holds an `Arc` to
  the slice, and launches stay synchronous, so replacing an entry cannot free
  memory still in use.
- **The dispatch threshold is measured, not assumed.** At context creation
  the CUDA backend times the device and the CPU oracle at two batch sizes and
  stores the crossover. When the fit says the device never overtakes the CPU
  at a realistic size, dispatch stays on the CPU instead of using a stale
  constant. `GPU_DISPATCH_THRESHOLD` (50,000) remains only the fallback when
  measurement fails. On this host the measured 768-dimensional crossover is
  1,000,000 vectors, so single query distance runs on the CPU while the
  batched entry point still uses the device.
- **NVRTC selection follows the driver.** The resolver asks `libcuda` for
  `cuDriverGetVersion` and takes the newest NVRTC whose version is not newer
  than the driver. Driver 595.112.07 reports CUDA 13.2 and rejects 13.4 PTX
  (`.version 9.4`) and 13.5 PTX (`.version 9.5`) with
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`; 12.9 PTX (`.version 8.8`) loads.
  `BDB_NVRTC_PATH` is now a true override, and preflight reports both
  versions when no compatible NVRTC exists.

### Cluster Index Zero Copy Streaming and Read Instrumentation

- **Sequential warming enabled by default (`BDB_CLUSTER_STREAMING`).** Local
  cluster reads probe memory residency with `mincore` (`probe_span_residency`,
  using a 256 page / 1-MiB stack buffer before heap fallback), coalesce missing
  page runs across gaps up to 256 KiB (`PREFETCH_MERGE_GAP`), and warm those
  byte ranges into the OS page cache via buffered `read_exact_at` transfers up
  to 4 MiB (`warm_shard_spans`). The transient scratch buffer is dropped right
  after warming, so `CachedClusterCodes` stays a zero copy `mmap` slice with
  zero duplicate anonymous heap retention. Set `BDB_CLUSTER_STREAMING=0` to
  revert to kernel demand paging for ablations.
- **Cache hit eviction handling and handle reuse.** Cached entries carry
  `file_origin: Option<(usize, usize)>`, so Moka cache hits on local shards
  re-probe residency in `ensure_codes_resident` and re-warm pages evicted from
  the OS page cache instead of faulting one page at a time. Shards cache read
  only file descriptors lazily in `OnceLock<Option<File>>`, `node_meta` misses
  warm evicted ranges through `warm_local_slice`, and remote or in memory
  indexes (`local_root == None`) bypass local warming cleanly.
- **Reader residency and streaming counters (`bdb.reader_stats()`).** Adds
  `cluster_codes_fills`, `cluster_codes_fill_skips`,
  `cluster_span_resident_bytes`, `cluster_span_fault_bytes`,
  `cluster_stream_reads`, `cluster_stream_bytes`,
  `cluster_stream_resident_skips`, and `cluster_stream_fallbacks` across both
  local and object store hydration paths.

### Cluster Index Quantizer Overrides and Benchmark Tooling

- **Direct algorithm selection on `rebuild_cluster_index`.**
  `Table::rebuild_cluster_index_with_options` (Rust) and
  `Table.rebuild_cluster_index(..., algorithm=None)` (`src/python/table.rs`,
  `python/benodb/__init__.py`) accept an explicit algorithm string or config
  dictionary (including `hnsw_tq4` / `tq4`, `hnsw_sq8` / `sq8`, `hnsw_tq8` /
  `tq8`, `hnsw_pq` / `pq`, and `hnsw` / `f32`). Rebuilds update `schemas`,
  `table_indexes`, and `index_configs` atomically without spawning per segment
  HNSW backfills, and preserve the existing column metric when the caller does
  not supply an explicit `"metric"` override.
- **Deduplication before first commit.** `deduplicate_column_indexes` and
  `Table::record_virtual_column_index` (`src/core/table/index_config.rs`) replace
  any existing entry in the same unique index family (vector, BM25, Bloom, CSR)
  so consecutive `add_index` calls before the first write keep the latest
  quantizer rather than stacking prior configurations.
- **Benchmark harness and container propagation.** Parameterizes quantizer
  selection end to end in `benchmarks/run100m.sh`, `benchmarks/step1_thrash.sh`,
  `benchmarks/sweep100m.sh`, `benchmarks/run_neurips_bigann.py`,
  `benchmarks/quantizer_index_build.py`, `benchmarks/rerun_all_envelopes.sh`,
  `benchmarks/run_musique_docker.sh`, `benchmarks/docker-compose.neurips.yml`,
  `benchmarks/docker-compose.musique.yml`, `benchmarks/Dockerfile.neurips.local`,
  and `benchmarks/competitors/docker_bench.sh` (`benodb_tq4`), and adds
  `benchmarks/RUNBOOK.md`.

### Connectors

- **Spark 4.2 on Java 25 joins the matrix.** The CI lane builds and tests the
  Spark connector against Spark 4.2 under Java 25 alongside the existing
  Spark 3.5/4.0 on Java 17/21 lanes and the Trino Java 25 lane;
  `build-connectors.sh` and the connector docs carry the same matrix.

### Benchmark Reproducibility

- **One script regenerates every paper table.**
  `benchmarks/run_paper_tables.sh` runs the build, index, and query stages for
  Tables 1 through 8 in table order inside the 8 vCPU / 16 GiB envelope, with a
  guarded 100M build stage, and writes the per run JSON records under
  `benchmarks/results/table_rerun/`.
- **The Cohere harness evaluates in L2.** The official `gt_100.fbin` ranks by
  Euclidean distance on the raw vectors: the exact L2 top 10 reproduces it id
  for id, while the exact inner product top 10 overlaps 2 of 10. The dataset
  default metric changes from `inner_product` to `l2` so Stage 1, Stage 2, and
  the ground truth share one metric.
- **The MuSiQue harness honors the sample manifest.** `--sample-manifest`
  loaded the dev split's first N questions before intersecting the manifest,
  which silently dropped 588 of the 1,000 manifest questions; the runners now
  load the full split when a manifest is given. The OpenRouter Decisions
  request sends its criteria as an array.

### Boundaries

- `POSIX_FADV_DONTNEED` eviction is a no-op on Linux `tmpfs`; page cache
  thrashing measurements require a block backed filesystem such as `ext4`.

- `tch-rs` is not in this release. It needs a LibTorch installation and a CPU
  test lane, and neither exists in the repository yet.
- The AVX-512BW kernel is compiled and dispatches on this workstation, which
  has no AVX-512 flag. Execution and timing run in the dedicated
  `simd-avx512.yml` lane. The VNNI kernels from Phase 2 need `avx512_vnni`
  hardware and are not part of this release.
- The `GpuBackend` entry points are synchronous. Cross-call asynchronous
  submission would change the trait and has no caller in the search path, so
  streams overlap work inside one batch call, not across calls.
- Single query multi-GPU sharding remains open. The device pool spreads
  concurrent dispatches across devices, but one large query still runs on one
  device.
- CUDA 12.9 is the working toolkit on driver 595.112.07. The driver caps the
  loadable PTX version below what CUDA 13.4 and 13.5 produce.

## [0.18.1] - 2026-12-10

### MCP Ingestion Subcommands

`benodb-mcp` now carries its own ingestion tools. A local knowledge base over
repositories, issues, and agent sessions no longer needs a second set of
scripts: the binary is the server with no arguments, and five subcommands cover
the write side.

- **One binary, one embedding implementation.** `ingest-repo`, `ingest-json`,
  and `ingest-session` embed through the same `EmbeddingConfig` the server
  reads, so the stored vectors and the query vectors come from the same code.
  The subcommands honor `--embedding-provider local|http|none`,
  `--embedding-url`, `--embedding-api-key`, `--embedding-dim`, `--model`, and
  `--cache-dir`, and the `BDB_EMBEDDING_*` variables, so a GPU host can serve
  embeddings over HTTP while the CLI runs anywhere. The HTTP arm speaks the
  OpenAI request and response shape, which covers OpenAI's `/v1/embeddings`,
  Qwen through DashScope's compatible mode, and Text Embeddings Inference.
  Inputs are split by `--embedding-batch-size` because providers cap them
  (DashScope's Qwen embedding models accept ten per request), and a rejected
  request reports the provider's own message rather than a bare status code.
- **Typed vectors, not JSON text.** Every write goes through the engine's
  `Table` API with a `FixedSizeList<Float32>` column. On 18,600 rows, vector
  search over the typed column takes 13 ms against 185 ms for the same vectors
  stored as JSON text, which is what the MCP `ingest_records` tool produces.
- **Incremental by content hash.** Each row carries the SHA-256 of its source
  file, so a re-run re-embeds only files that changed and reports how many it
  skipped. `--force` re-embeds everything, and `--dry-run` reports the chunk
  count without loading the model or writing a row.
- **`seed-model` uses the platform trust store.** The server's downloader uses
  bundled roots, so it fails behind a proxy that re-signs TLS with a private
  CA, and it fails silently. `seed-model` resolves the revision through the
  Hugging Face API, writes the cache layout the server reads, and takes the
  repository's own file list, so a model that ships only
  `pytorch_model.bin` is reported instead of half-installed. Other runtimes'
  weights (`*.h5`, `*.msgpack`, `*.onnx`, `*.bin`) are skipped.
- **Hooks are subcommands too.** `log-tool` appends one `PostToolUse` payload to
  a JSON Lines usage log, and `ingest-session` turns a transcript into one row
  per turn with tool input and output dropped.
- **`docs/BENODB-MCP_SETUP.md` is repository agnostic.** It documents the
  subcommands, the provider flags, the warehouse policy, and registration for
  every MCP client the maintainers could verify, including the VS Code forks of
  Cline (Roo Code, Kilo Code, Zoo Code), and states plainly that any stdio
  client works.
- **The MCP library's tests run in CI.** `cargo test --lib --tests` selects the
  root package, so the MCP binary's library ran in no gate; its nine ingestion
  tests need no model, and both `ci.yml` and the pre release script now run
  `cargo test -p benodb-mcp --lib`. This is the same selection trap that hid the
  Flight SQL session test until the release line documented it.

### MCP Schema Resolution

- **Read tools can reach a configured schema.** `hybrid_search`,
  `graph_rag_search`, and `subscribe_events` routed every table reference
  through `sanitize_table_name`, which preserves a schema qualifier only for the
  literal prefix `scratch`. A reference such as `code.benodb` became
  `code_benodb`, the generated SQL failed to plan, and
  `query_to_json(...).unwrap_or_default()` reported that failure as an empty
  result, so a populated table searched as though it held no rows.
  `sanitize_table_name_with_permissions` keeps a qualifier when the schema is
  `scratch`, a configured readwrite schema, or a configured readonly schema, and
  falls back to the previous behaviour otherwise. The three read paths use it,
  `create_scratch_table` keeps the original function, and `sanitize_table_name`
  is unchanged, so the write guard and its test are untouched.
- **The sandbox boundary does not move.** Unqualified names still resolve to the
  default schema, filenames such as `report.xlsx` are still treated as names
  rather than schemas, and a schema the server was not configured to expose
  still collapses. `sanitize_table_name` itself is unchanged, so
  `sanitize_table_name("default.malicious")` is still `default_malicious`; the
  permission aware variant keeps that qualifier only because `default` ships in
  the default read-only set. `test_mcp_sanitize_table_name` passes unmodified,
  and the new `test_mcp_sanitize_table_name_with_permissions` covers the
  configured, read-only, filename, and empty-name cases.

### Boundaries

The subcommands write directly through the engine and are not subject to
`.benodb-policy.json`, which governs MCP clients; point both at the same
warehouse. Local weights must be `safetensors`, because Candle cannot read
`pytorch_model.bin`. The fixed schema means an existing table from another
source must be dropped or written to a different table name.

## [0.18.0] - 2026-12-08

### Read One Table, Three Ways: Iceberg, Delta Lake, Apache Hudi

Until now a host with a Delta or Hudi upstream had to run a second system to
copy data into Iceberg before BenoDB could index it. This release reads all
three layouts directly, so the overlay indexes build against the upstream
table where it already lives and the copy step disappears.

- **One translator contract (#96).** The read path now goes through a
  `TableFormat` trait (`load_snapshot`, `load_snapshot_at` for time travel,
  `read_deletes`, `partition_transform`). The standalone `benodb-iceberg`
  crate is untouched; the engine consumes it through the trait.
- **Delta Lake, read only (#97).** The translator replays `_delta_log` JSON
  commits, loads single and split checkpoint Parquet, applies Delta 3.x
  deletion vectors (Roaring bitmaps in the `p`, `u`, and `i` storage types),
  and decodes percent encoded paths. Tables with column mapping are rejected
  fail closed rather than read wrong. delta-rs 1.1 writes the test fixtures,
  so the reader is validated against real Delta output on the same Arrow 59
  stack this release ships.
- **Apache Hudi, copy on write and merge on read, read only (#98).** The
  translator walks the `.hoodie/timeline/` instants (14 and 17 digit
  timestamps, the v8 and later `{requested}_{completed}.{action}` file naming),
  applies file level replacement, and reads commit metadata written as JSON or
  as an Avro object container file. Merge on read tables replay `deltacommit`
  instants alongside `commit` and `replacecommit`, grouping each fileId's base
  file and log files. A file group whose records live in log files is merged
  through hudi-core's `FileGroupReader` (the reference implementation of
  Java's log block semantics: block gates, rollbacks, corrupt blocks,
  compaction resolution) and materialized as Parquet under
  `_hudi_materialized/` in the overlay, so the upstream table is never
  written. hudi-core sits behind the opt-in `hudi` cargo feature (the shipped
  Python wheel enables it); a build without it rejects merge on read
  tables fail closed. hudi-rs 0.6 writes the COW and MOR
  fixtures, including log block upserts and key deletes.
- **Time travel.** `load_snapshot_at` pins a Delta version or a Hudi instant,
  and `register_delta` / `register_hudi` record the pinned version in the
  overlay manifest properties.
- **One mount entry point.** `Table::mount_external_table(table_uri,
  overlay_uri, format)` probes the upstream layout (`_delta_log/`, then
  `.hoodie/`, then Iceberg metadata) when the format argument is omitted, and
  pins the translator when it is given. The sidecar catalog records which
  format the overlay tracks.
- **Incremental on staleness (#99).** `Table::poll_external_table` costs one
  HEAD request on the next Delta commit file (no bucket listing), replays the
  commits after the last seen version, and backfills the overlay indexes as a
  background task, so a stale overlay serves queries from its indexes while
  the refresh runs.
- **Out of band append correctness (#100).** A keyword search that reaches a
  segment the poller has not indexed yet falls back to a scored scan of that
  segment instead of erroring, and vector search keeps its brute force
  fallback, so results stay complete across the refresh window.

### Arrow 59 Across The Stack

The workspace moves to Arrow, Parquet, and Arrow Flight 59.2.0, DataFusion
55.1.0, object_store 0.13.2, and pyo3 0.29. The object store trait split
(`ObjectStoreExt`) and the pyo3 GIL API rename (`detach`/`attach`) are
mechanical for callers; the DataFusion 55 recursion depth needs a 16 MiB
minimum thread stack, which `.cargo/config.toml` now sets. delta-rs and
hudi-rs pin the same Arrow 59, so the test writers and the engine share one
ABI.

- **Object store 0.13 prefix reads.** `PrefixStore` in 0.13 returns the full
  prefixed location from `head`, so passing that location back into the same
  store applied the prefix twice and every read from a prefixed S3, Azure, or
  GCS table 404'd; local tables were unaffected because `LocalFileSystem`
  returns the path it was given. The reader now reuses the path it asked for
  instead of the returned location, and the S3 durability suite (multi writer
  OCC, full lifecycle, differential) is green against RustFS.

### Embedded Production Readiness (#128-#132)

Five contracts an embedding host can rely on, each with the test that holds it:

- **Durability (#128).** The crash injection sweeps already covered writes,
  deletes, compaction, vacuum, and index builds at all 14 named boundaries,
  plus a real subprocess `SIGKILL` under sustained synced writes. This
  release adds the orphan sweep assertion after an interrupted compaction and
  publishes the durability versus reconstructible contract in
  `docs/DURABILITY_CONTRACT.md`: what survives a kill, what the next open
  rebuilds, and what the host must provision.
- **Concurrency (#129).** `Table` is `Send + Sync` (asserted at compile
  time), queries never take the maintenance lock, and the regression tests
  bound read latency while compaction holds the write lock and prove a write
  issued during compaction completes without deadlock. The contract, the
  lock table, and the Python GIL behavior are documented in
  `docs/CONCURRENCY.md`.
- **Resources (#130).** A startup sweep reclaims staging directories a
  `SIGKILL` left in the temp directory once they are older than six hours,
  and never touches the durable WAL staging; a drop guard removes the
  compaction staging directory on every error or panic path. The mmap page
  cache accounting (what `BDB_CACHE_GB` bounds and what the kernel owns) and
  the shutdown contract are documented in `docs/RESOURCE_LIMITS.md`, and a
  repeated open/close test proves the cycles leak nothing.
- **Compatibility (#131).** Index sidecars now negotiate their format
  version: layouts 1 and 2 decode, anything newer is rejected with a warning
  and the query falls back to a Parquet scan, so an old binary against new
  sidecars degrades in speed, never in correctness. `docs/SEMVER.md` states
  what is stable, what may change before 1.0, and the rollback path.
- **Hygiene (#132).** Catalog bearer tokens and OAuth2 client secrets render
  as `<redacted>` through `Debug`, which is the path every tracing field,
  error context, and panic message formats through. `docs/EMBEDDED_SECURITY.md`
  documents host IAM scopes per deployment mode, including the
  `s3:GetObject` only posture for detached overlays.

### Compliance Core (#133, #134)

- **Physical erasure (#133).** `Table::erase_and_purge_async(filter)` chains
  the existing primitives in the order that makes each step safe: logical
  delete, compaction of the affected segments and sidecars, vacuum with a
  retention window of one version, an orphan sweep, and invalidation of the
  Moka caches and the disk cache. The verification test deletes rows carrying
  a unique marker and then scans every file under the table directory for the
  marker bytes: a logical delete alone fails that scan, the workflow passes
  it. Region pinning arrives as `BDB_RESIDENCY_ALLOWLIST`, a fail closed
  check on every explicitly configured network endpoint; the doc states
  plainly that it cannot verify a native S3 bucket whose region the
  credential chain resolves, and that hosts with a hard boundary should set
  an explicit regional endpoint.
- **One RBAC vocabulary (#134).** `Action` (Read, Write, Admin) with fixed
  role bindings now answers "what may this principal do" identically on
  Flight SQL port 50051 and bdb-search ports 9200 and 6333, replacing the ad
  hoc role string checks each gateway carried.

### Performance (#95, #103)

- **Multi column predicates intersect bitmaps (#95).** An `AND` across
  columns is answered by intersecting the columns' own bitmaps at scan time,
  which serves ranges and IN lists the synthesized composite column never
  could. The composite rewrite is demoted to a fallback that fires only when
  a column has no index of its own, and conjuncts are ordered by a
  selectivity rank so the narrowest bitmap materializes first. The regression
  test asserts the intersection path runs; it does not settle for correct
  rows.
- **Distance kernels dispatch at runtime (#103).** L2, dot product, packed
  Hamming, and packed Jaccard route through SimSIMD 6.5, which picks the best
  compiled kernel (AVX2, AVX-512, NEON, SVE) for the CPU at call time. The
  hand written NEON and AVX2 kernels are deleted; the scalar loops remain as
  the fallback and the parity reference, and the parity test holds the
  dispatched result against them.

### Torch CPU Tensor Interoperability (#138)

- **Tensors cross into the engine through Arrow, not through a copy chain.**
  `Table.write()` accepts a 1-D or 2-D `torch.Tensor` directly. For an
  eligible input (contiguous, CPU, dtype mapping onto an Arrow type) the
  tensor's memory becomes the Arrow `FixedSizeListArray` buffer without a
  copy; the old path round-tripped through a wide pandas DataFrame, which
  copied the payload twice and produced `d` scalar columns instead of one
  vector column. Every copying path is documented at the call site: `.cpu()`
  copies GPU tensors, `.contiguous()` copies non-contiguous tensors, and
  persistence to Parquet is not part of the guarantee.
- **Batch search over one query matrix.** `Table::vector_search_batch_async`
  takes a contiguous row-major `(B, d)` matrix and resolves the manifest
  snapshot and the table-level cluster index once for the whole batch. Rows
  that qualify for the cluster-index fast path are searched through a
  borrowed `&[f32]` slice with no per-row `Vec<f32>` clone; rows that do not
  qualify fall back to the single-query path, which copies the row because
  its segment readers require owned query memory.
- **DLPack is the interchange boundary, in native Rust.**
  `src/core/dlpack.rs` defines the `DLManagedTensor` C ABI with no external
  dependency and works in both directions: an Arrow `Float32` buffer exports
  as a DLPack tensor whose deleter is anchored to the buffer's reference
  count, and a foreign CPU float32 tensor imports as a validated, read only
  `&[f32]` view whose producer deleter runs exactly once when the guard
  drops. Device, dtype, shape, element count, and alignment are validated
  before any pointer is dereferenced; malformed tensors are rejected rather
  than viewed. The `tch-rs` and Candle adapters build on this boundary in the
  next release; they are not part of this one.
- **`Table.to_torch()` exports columns as CPU tensors.** The export is not
  unconditionally zero copy: vector columns pass through `combine_chunks()`
  and a writable copy (Arrow-backed numpy arrays are read only, and
  `torch.from_numpy` refuses read-only memory), and the docstring says so.
- **The default build stays free of LibTorch.** The Python API requires no
  Rust `torch` feature, no wheel bundles `libtorch`, and Python Torch
  support says nothing about GPU tensors.

### Correctness

- **Hydrated search results follow rank order, not file order.**
  `fetch_results_by_id` reads rows through `read_rows_by_id`, which addresses
  Parquet by row group and bitmap and therefore returns physical row-id order,
  and it grouped work by a `HashMap` keyed on segment id. Neither step knows
  anything about relevance, so a kNN set came back sorted by file position and
  a fused RRF set came back in a different order on each run, which is what
  `test_hybrid_search_fusion` caught: three documents with scores 0.0323,
  0.0164, and 0.0161 arrived as 0.0323, 0.0161, 0.0164. The grouping now keeps
  the order in which each segment first appears in the ranked input, and the
  appended score column maps every hydrated row back to its rank, so the frame
  ships in the order the search produced. Ties keep their row-id order, which
  makes the output reproducible. Regression tests cover one segment, two
  interleaved segments, and a caller supplied permutation
  (`tests/test_hydration_rank_order.rs`).
- **The opt-in feature suite runs on its own runner.** `Rust Tests` built the
  default feature set and then `python,hudi` in the same job, so two full link
  graphs shared one hosted disk. `rust-lld` died with SIGBUS while linking
  `test_concurrency_robust`, after an earlier run lost the runner's own
  diagnostic log to "No space left on device". The opt-in suite is now a
  separate `Rust Tests (python, hudi features)` job with the same setup and its
  own disk, which also runs the two suites in parallel.
- **The release wheel jobs install protoc.** The wheel is the first to carry
  the opt-in `hudi` feature, which pulls `lance-encoding` and its prost-build
  step, and the three `release.yml` wheel jobs had never needed protoc before.
  A wheel build reached `Build core wheels` and stopped with "Could not find
  `protoc`" before producing an artifact. The jobs now run the same pinned
  `.github/actions/protoc-setup` that CI uses, which also gained a Windows
  branch (`win64`, `protoc.exe`) for the wheel job on that runner. The win64
  archive ships no `include/` tree while the protos import
  `google/protobuf/{any,empty,timestamp}.proto`, so on Windows the headers
  come from the Linux archive. The action also extracts whole archives rather
  than naming members: the Ubuntu Info-ZIP lets `include/*` match nested
  paths, the MSYS2 build Git for Windows ships stops `*` at `/`, and these
  archives carry no directory entries, so the same pattern exited 11 there.
- **The interop JAR fetches retry through a second host.** The Spark interop
  job curls the pinned `iceberg-spark-runtime` jar instead of resolving it
  through Ivy, and the Trino job mounts a pinned PostgreSQL JDBC driver. One
  release run answered every retry, ten of them five seconds apart, with HTTP
  429 from `repo1.maven.org`, so the jobs failed on rate limiting rather than
  on the format. Both fetches alternate `repo1.maven.org` and
  `repo.maven.apache.org`, each with its own retry budget, and back off 30
  seconds between rounds.

### Boundaries

Single node. No distributed consensus, no cross table multi statement
transactions, no automated failover. Delta column mapping is rejected fail
closed. Hudi merge on read tables read only in builds that carry the
opt-in `hudi` feature (the log merge engine, enabled in the shipped
wheel); a build without it rejects them fail closed. 100M vectors remains the empirical single node boundary at a
4.8 times working set to RAM ratio.

## [0.17.4] - 2026-12-01

### Security & Hardening
- **Flight SQL and MCP no-panic gate**: `server/flight_sql` and `contrib/benodb-mcp` (lib + bin) now `deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)`, matching the production-serving `src/bin` targets. Dev/bench utilities are documented as exempt in `docs/NO_PANIC_POLICY.md`.
- **SSRF & connector policy hardening**: SSRF guard rejects IPv4-mapped IPv6, IPv6 ULA/link-local, CGNAT, `0/8`, `localhost.`/`*.localhost`, and DNS-resolved internal addresses; untrusted/server connector permissions enforce `no_access_schemas` (including scratch fallback) and fail closed on corrupt policies.
- **Server auth & session isolation**: `iceberg_rest` and MCP SSE default to loopback bind, refuse non-loopback without credentials, and enforce bearer/API-key auth on routes; `gateway` requires `BDB_GATEWAY_ALLOW_DEV=1` and loopback only; Flight SQL uses per-session transaction state (header/peer keyed) in place of global `TransactionState`.
- **The WAL For A Remote Table Lives In That Table's Bucket**: a local WAL directory cannot be the durable copy of a write for a table whose data is in an object store. Staging survives a process crash and nothing else, so a host loss discarded every write acknowledged since the last manifest commit and the `WalDurability::Sync` guarantee held only for process crashes. `WriteAheadLog::with_object_store_mirror` now uploads each sync barrier's batches to `<table>/_wal/<segment>/part-<seq>.arrow` before the barrier replies, and `restore_from_mirror` downloads the segments the bucket has and staging does not before the ordinary replay runs. A part is one immutable Arrow IPC file, so recovery from the bucket needs no torn-tail handling; a failed upload fails the append and leaves the batches queued for the next flush. Pruning a committed segment deletes its parts, `TruncateAll` clears the bucket, and compaction replaces the mirror with a **new generation**: parts go to `_wal/g<N>/`, the new generation is verified, `_wal/CURRENT` is published, and only then is the previous generation deleted, so a crash at any point leaves one complete generation readable. A compaction whose mirror replacement fails now returns the error instead of reporting success. `BDB_WAL_DIR` / `with_wal_dir()` now choose the staging location for a remote table, not its durability. Pruning and the mirror's reads are exercised against `InMemory`; an S3/GCS run is still needed before the guarantee is claimed for those backends.
- **Coordination Strength Is Checked Against The Backend, Not Assumed**: `ObjectStoreCoordinator` needs an atomic create (every backend has one, including the local filesystem) and an atomic conditional update (S3/GCS/Azure do; the local filesystem reports `NotImplemented`). Without the second, releasing a lease falls back to an unconditional delete, which can drop a lease another process acquired between the expiry check and the delete. A remote store is now probed once per coordinator with a create-then-update and refused with a message naming the missing primitive; a local store is treated as single-node local coordination, and `BDB_ALLOW_NON_CAS_COORDINATION=1` or `allowing_non_atomic_release()` accepts the narrower guarantee explicitly. Tests cover the refusal, the opt-in, and two coordinators racing to steal one expired lease (exactly one wins).
- **Multi-Writer WAL Recovery Is Fenced End To End**: the mirror's sync barrier verifies lease ownership before *and* after the part uploads, so a takeover landing mid-upload fails the barrier instead of acknowledging a transaction the takeover's recovery may not have seen (the two-check protocol requires read-after-write and list consistency for completed puts, which every supported backend provides). Every writer-originated manifest mutation — semantic truncate, background index attachment, and the startup recovery-fence publication — carries the writer's namespace identity and lease epoch, validated inside the OCC loop against the head's `benodb.wal_fences` map and stamped into the published version, so a writer whose lease was taken over cannot mutate or publish the manifest through any path. A corrupt lease is never taken over automatically (an epoch that does not advance the manifest fence would leave the previous owner valid), and epoch increments use `checked_add`. Abandoned-writer recovery is a durable ownership transfer: the claimant writes an immutable, per-claimant recovery-intent record (`_wal/instances/<source>/RECOVERY/<claimant>-<epoch>.json`) before the e_tag-conditional lease CAS — concurrent claimants each write their own record, so the loser cannot clobber the winner's durable state, and a failed record write aborts the takeover before the lease changes hands — copies every part into its own namespace with verification, and never deletes the source, so a replacement that dies before its first manifest commit leaves the source recoverable. The claimant heartbeats its claimed leases alongside its own, restart reconstruction re-claims namespaces whose intent record matches the lease's owner and epoch (a stale record never authorizes takeover of a newer lease), and the takeover's fencing epoch is published into `benodb.wal_fences`, fencing the previous owner at the publication boundary. Semantic truncate also empties the snapshot's delete-file metadata, and a malformed `benodb.table_epoch` fails writes and startup closed instead of reading as "never truncated". Tests cover the barrier race (both claimants' intent records persisted before the CAS, exactly one winner, the winner's ownership reconstructible), takeover-during-upload, pause/takeover/resume fencing, idle and claimed-lease heartbeats past the expiry boundary, stale-record refusal, marker-failure abort, and truncate delete-file clearing.

### Correctness
- **Scored Vector Search Honored Manifest-Level Deletes**: `execute_vector_search_as_scored_filtered` gated its `ClusterIndex` fast path on the per-entry delete view only (`all_entries.iter().any(|e| !e.delete_files.is_empty())`), while `read_expr_stream_async` gates on that *or* `manifest.delete_files`. The artifact is delete-unaware, so a delete that surfaced only in the authoritative manifest list — an equality delete not yet linked to its segment entry — routed a scored or filtered vector query through the cluster index and returned deleted rows. Both paths now use the same predicate. The function reads committed manifest entries only, so it has no staging or write-buffer rows that a fast path could omit; the staging clause in `read_expr_stream_async` has no counterpart there.
- **ClusterIndex Built And Merged In The Column's Metric**: `metric_for_algo` returns L2 for every algorithm, because an `IndexAlgorithm` carries no metric. `rebuild_cluster_index` used it to build the artifact, so a cosine column's centroids, quantizer training, and cluster assignment all happened in L2 space; and `search_cluster_index_with_rerank` merged L2-scored base candidates with delta candidates rescored in each segment's own metric, putting incomparable distance scales into one top-k heap. The rebuild now reads the column's metric from its vector `IndexFile` and builds through the new `ClusterIndex::build_from_table_with_metric`, and the delta request scores in `index.metric` (`VectorSearchRequest::with_segment_metric_resolution(false)`) instead of resolving per segment. `metric_for_algo` remains only as the fallback for callers with no configured metric.
- **Cache Invalidation Scoped To The Table Path, And No Longer A Silent No-Op**: `invalidate_table_caches` matched `k.contains(table_dir)` where `table_dir` was the final path segment, so invalidating `.../events` also evicted every entry whose key contained `events`, `data`, or `table` — across all fourteen caches, including other tables and namespaces. It now matches the full table path with a required separator, and a regression test pins that a sibling path (`target` vs `target_archive`) survives. Fixing the predicate exposed a larger defect: every cache was built without moka's `support_invalidation_closures`, so `invalidate_entries_if` rejected the predicate and `let _ =` discarded the error. The function had never evicted anything. All caches now enable invalidation closures, and a rejected predicate logs a warning instead of vanishing.
- **Flight SQL Session State Bounded, Scoped, And Released**: the session map inserted `hdr:{value}` / `peer:{ip:port}` entries and never removed them, so every client that opened a transaction leaked an entry permanently. Entries are now removed on COMMIT/ROLLBACK, the map is capped at 1024 entries with idle entries reclaimed before refusing (a disconnected client never sends either verb), and a header-pinned key is scoped to the authenticated subject (or the peer when unauthenticated) so two clients sending the same `x-benodb-session-id` can no longer stage SQL into each other's transaction. A failed multi-statement commit now reports how many statements were applied and that cross-statement rollback is unavailable, instead of failing as though the batch were atomic.
- **ClusterIndex Load Paths Cannot Panic On A Corrupt Artifact**: the Puffin readers index into raw bytes, so a truncated artifact panics rather than returning an error. `load` guarded its own decode but `load_sharded` and `load_sharded_remote` parsed shard-0 headers, per-shard footers, and slice maps outside any guard. All artifact decoding now runs through one `decode_or_err` helper that turns a panic into an `Err`, so a corrupt index degrades to an exact Parquet scan. A corrupt multi-shard descriptor is also no longer mistaken for a single-shard artifact, which previously loaded shard 0 as if it were the whole index and silently returned partial results.
- **WAL Mirror Restore Ignored Every Prefix Above `_wal`**: `WalMirror::list_parts` parsed an object key as `_wal/<segment>/part-<seq>.arrow` and took components 1 and 2, which holds only when the mirror prefix is a single component. A real table root (`s3://bucket/<table>/_wal`) has more, so every part was classified as "not a part" and `restore_from_mirror` returned 0 while the upload had succeeded — a silent hole in the host-loss path the mirror exists for. The parse now keys off the trailing two components. Found by running the S3-gated test against RustFS; the `InMemory` test used a one-component prefix and could not see it.
- **Replacement Never Deletes The Durable Copy First**: the first mirror implementation deleted every part and then re-uploaded the compacted segments. A crash between the two, or an upload failure the worker only logged, left acknowledged writes recoverable solely from local staging, and the earlier claim that this matched the pre-mirror exposure was wrong: those writes had already been acknowledged. Replacement now writes generation `N+1`, verifies it is complete, publishes it through `_wal/CURRENT`, and reclaims generation `N` afterwards; an incomplete generation is never published. `failed_compaction_keeps_the_previous_generation_restorable` injects an upload failure in the new generation and asserts every acknowledged batch still recovers after staging is discarded.
- **Remote WAL Recovery Fails Closed**: the builder treated a failed `restore_from_mirror` as a warning and continued, which on a replacement host with empty staging started the table without the writes it had acknowledged whenever the bucket was momentarily unreachable. Startup now returns the error. A staging segment that does not parse is repaired from the immutable mirror copy. That is safe only because the mirror is scoped to the staging instance: no other live writer's parts are visible, and restore runs before this process accepts a write, so an unparseable segment is genuinely damaged.
- **Coordination Capability Probe Is Unique Per Caller**: the probe used one fixed object key, so two processes starting together could share a version and have one conditional update lose as a conflict, reported as "no conditional update support" on a backend that has it, and both deleted the shared object. Each probe now uses `_ingest_leases/.capability-probe/<uuid>`, deletes only its own object, and logs a cleanup failure instead of treating it as a capability result. `concurrent_capability_probes_all_succeed` starts 32 coordinators against one store and requires all to succeed.
- **S3-Gated Tests Run In CI**: every S3 test skips when `AWS_ENDPOINT_URL` is unset, and no workflow set it, so the multi-writer OCC tests, the full-lifecycle round trip, and the WAL mirror had never run in CI. An `S3 Durability (RustFS)` job starts the same store `docker-compose-rustfs-nessie.yml` brings up locally, creates the bucket, and runs the four gated tests with `BDB_REQUIRE_S3_TESTS=1`, so a skip fails the job instead of passing quietly. `BDB_SSRF_ALLOW_HOSTS=localhost` is what admits the container endpoint; the guard accepts loopback only. The hard-coded `mstar-staging` bucket name, left over from another environment, is `benodb-test` in the tests, the compose file, and the readiness plan.
- **S3 Durability Job Starts RustFS Correctly**: the image runs as a non-root user and a service container has no volume, so its default `/data` was unwritable and the job failed with "File access denied" before any test ran. A service container cannot attach a named volume and a tmpfs is root-owned, so the server is started from a step with `-v rustfs-data:/data` — the invocation that works locally — and the image is pinned by digest so a storage integration test cannot change under itself.
- **WAL Mirror Adopts The Published Generation At Startup**: a new mirror started at generation 0 while `_wal/CURRENT` could name 5, so a post-restart acknowledgement was uploaded into a generation recovery never reads. `adopt_published_generation` runs before the worker accepts a write and fails startup if it cannot read the pointer. `restart_adopts_the_published_generation` compacts, restarts, appends, discards staging and asserts both batches recover.
- **Recovery Never Selects An Unpublished Generation**: without `CURRENT`, recovery took the highest generation, which is exactly the partially uploaded replacement a crash during the first compaction leaves behind. It now takes the lowest: uploads only ever target the generation `CURRENT` names, so without a pointer that is generation 0. `unpublished_generation_is_never_preferred` plants a partial generation 1 with no pointer and requires generation 0 to be read.
- **Ambiguous-Ack Detection Compares Expanded Entries**: the append-only path leaves `Manifest::entries` empty and references shards through the manifest list, so comparing JSON vectors could never establish that an errored PUT landed. The check now expands both sides through `load_all_entries` and requires the landed manifest's `prev_version` to be the base this attempt read.
- **Duplicate Rows Caused By Cross-Writer WAL Recovery**: the mirror was scoped to the table, so a process opening it restored *every* uncommitted part it could see — including a live writer's — and committed those batches as its own, producing the row twice. In the differential test this surfaced as exactly each writer's first batch (the one in flight when the next writer opened), two or three times. Mirror keys are now `_wal/g<gen>/<instance>/<segment>/part-*`, where the instance id is derived from the staging path: concurrent processes never see each other's WAL, and a restart on the same staging volume still recovers it. Three changes back that up: each part records the transactions it carries and is reclaimed when they commit (`prune_mirror_committed`), a commit retry no longer re-applies entries a previous attempt already published, and the `AlreadyExists` path compares entries expanded through `load_all_entries` and requires `prev_version`. `test_multi_writer_differential`'s S3 phase now passes repeatedly and is a gate in the S3 job.
- **Per-Segment HNSW Sidecar Decode Cannot Panic**: the table-level `ClusterIndex::load` converted a decoder panic into `Err`, but the per-segment `HnswIvfIndex` entry points (`load_lazy_from_container`, `deserialize_single_cluster`, `load`) ran their Parquet and Puffin decoding outside any guard, so a truncated per-segment artifact aborted the process instead of degrading the query to an exact scan. All three now run under `decode_guard`, and `corrupt_per_segment_sidecars_return_errors_not_panics` drives garbage, empty, and non-Parquet blobs through the reachable entry points. `docs/NO_PANIC_POLICY.md` no longer defers anything to 0.18: the vendored `hnswio` reader is documented as vendored API with no caller in the crate, which a grep confirms, rather than as a remaining reachable panic path.
- **Index Build Gate Is Process-Wide**: the gate bounds concurrent index builds by a permit count derived from *process* memory, but was created per table root, so N open tables each received the full budget and the process could run N times the working set the budget was computed for. There is now one semaphore per process; the table URI is logging only, which also removes the trailing-slash scheme-alias question rather than answering it.
- **Vacuum Grace Compares Full-Precision Timestamps**: vacuum rebuilt each file's mtime from `timestamp()` (whole seconds), then compared `age.num_seconds()` against the grace, so a file written at t=0.99 floored to t=0.00 and could clear a 1s margin. The precise `DateTime` is kept and the comparison is a `chrono::Duration`. The 60s default is unchanged; this matters for `BDB_VACUUM_MIN_FILE_AGE_SECS=1`.
- **`lifecycle_bench.py` Checks The Fresh-Inflight File At Vacuum Time**: `fresh_inflight_preserved` was evaluated when the results dict was built at the end of the suite, minutes after the file's grace period expired, so the check passed whether or not vacuum had deleted it. It is now captured immediately after `table.vacuum(1)`.
- **SSRF Guard Resolves DNS Only Where It Matters**: `validate_external_uri` resolved every URI host synchronously. A bucket name in `s3://`, `gs://`, or `az://` is not a DNS name, so that was a blocking resolver call on the caller's thread on every `create_object_store`, and a source of false rejections when a bucket shared a hostname. Resolution now runs only for `http`/`https`. The resolve-then-connect rebinding gap is documented in the function rather than implied.
- **Unpublished Manifest Artifacts That Cannot Be Deleted Are Counted**: `cleanup_uncommitted_files` discarded every delete error (`let _ =`), so a bucket policy or transient permission failure left the artifacts of each retried commit unreclaimed with no signal anywhere. It now returns the number of paths it could not remove, increments `bdb_orphan_cleanup_failures_total`, and logs the object path. A missing object is not a failure — the delete is idempotent and another writer may have reclaimed it — and a regression test drives a store that owns writes and refuses deletes.

### Build & Documentation
- **`benostreamdb` References Removed**: the `~/projects/benostreamdb` symlink is gone, `build.rs` emits `BENODB_VERSION` (nothing read the old name), the dbt project is `dbt_benodb`, and the tutorial paths, `libbenostreamdb.so` references, Python logger names, demo banners, compose volume, and service config example use the current names. `docs/RESOURCE_LIMITS.md`, `ADR-004`, and `plans/production_readiness_plan.md` documented metrics as `benostreamdb_*`; the code registers `bdb_*`, so those docs named metrics that do not exist. `CHANGELOG.md` keeps its history as written, including the published `benostreamdb-0.16.0.crate`.
- **Pre-Push Hook Skips Ref Deletions**: deleting a branch ran the whole sixteen-step suite, because a deletion carries no branch name for the working-branch bypass to match. The hook now counts refs that push code and exits immediately when that count is zero; tag creates and `main` updates still gate.
- **Pre-Push Hook Gates on the Destination Ref**: the gate matched the *local* ref name, so `git push origin topic:main` landed on `main` with the local ref `refs/heads/topic` and skipped the suite entirely. It now reads the remote ref from stdin and gates when any pushed ref targets `refs/heads/main` or `refs/heads/master`, independently of what the local ref is called. Verified against seven stdin shapes (deletion only, branch to branch, branch to `main`, `main` to `main`, tag create, tag delete, branch to `master`).
- **`rustfmt` Cleanliness of the Workstream Commits**: the WS1–WS7 commits landed 29 files that `cargo fmt --check` rejects (`benodb-gpu-ann/src/fastscan.rs`, `contrib/benodb-mcp/src/server.rs`, the `contrib/benodb-search` handlers, and 20 files under `src/` and `tests/`), which failed the `Rust Lint & Format` job on `main`. Reformatting is mechanical; no logic changed.
- **Process-Wide Gate Test Made Idle Independent**: `index_build_gate_is_bounded_and_releases_permits` (`src/core/table/tests.rs`) asserted that the shared semaphore was idle (`available_permits() >= 1`) and then drained exactly that many permits. Once the gate became process wide, any other test in the same binary that already held the whole budget made the assertion fail (it did so in CI: 545 passed, 1 failed). The test now asserts the configured bound (`index_build_concurrency()`) and the bound on the shared gate, and exercises the acquire/drain/release contract on a semaphore of the same capacity.
- **No-Panic Gate Covers The Serving Binaries**: the hard gate compiled `--lib` only, so `src/bin/*` and `benodb-search/src/main.rs` — the targets an operator runs — were never compiled with the restriction lints, while the library was. The root gate is now `--lib --bins`, `benodb-search` has its own `--lib --bins` gate, and the gateway binary joins the ratchet. All six targets report zero sites, so the change closes the coverage gap without a cleanup.
- **Flight SQL Session Test Aligned With the Scoped Key, and the Job That Misses It Closed**: `transaction_state_is_isolated_per_session` (`server/flight_sql/src/server.rs`) looked up `hdr:client-a`, but `session_key` scopes a pinned header to the caller (`hdr:{subject}:{id}`, or `hdr:{peer}:{id}` for an unauthenticated request with no peer), so the entry never matched, and the test also expected `end_transaction` to reset an entry that it now removes. The test asks `session_key` for the key instead of hard-coding its shape and asserts removal. The reason it survived unnoticed is the same selection trap as the clippy step: `cargo test --lib --tests` selects the root package alone, so `benodb-flight`'s unit tests ran only in the coverage job. `Run benodb-flight tests` (`cargo test -p benodb-flight --lib`) is now a step in `ci.yml` and in `scripts/pre_release_check.sh` step 9.

### Vector & Iceberg Storage
- **`ClusterIndex` Stage 2 sparse Parquet reranking**: wired `search_cluster_index_with_rerank` and `rescore_candidates_in_metric` across `read_expr_stream_async` and `execute_vector_search_as_scored_filtered` (`src/core/table/read.rs`, `src/core/reader/scan/mod.rs`) so `refine_factor > 1` fetches `k * refine_factor` Stage 1 candidates from `ClusterIndex` and rescores exact Float32 vectors via sparse 32-KB Parquet `OffsetIndex`/`RowSelection` in `index.metric`; added `BDB_CLUSTER_PREFETCH` and `BDB_CLUSTER_SELECTIVE_META` component controls.
- **BenoStream to BenoDB rename completion**: updated remaining `BenoStream*` identifiers to `BenoDb*`/`BenoDB` across Rust, docs, examples, configs, and packaging while keeping lowercase storage/serde keys (`benostream:tx_id`) for wire compatibility.

### Observability
- **WAL backlog metrics**: `bdb_wal_sealed_segments`, `bdb_wal_unpruned_bytes`, `bdb_wal_prune_failures_total`, `bdb_wal_tx_archive_depth`. Gauges refresh on seal/recover/prune/truncate; archive depth is persisted on `WalTxArchive` and extended per rollover.
- **Index freshness metrics**: `bdb_index_unindexed_segments`, `bdb_index_lag_versions`, `bdb_index_build_queue_depth`, published from manifest snapshots, backfill completion, and an RAII guard around every queued build.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Manifest, transaction & coordinator integrity**: tiered manifests for imported/synced entries; metadata-only commits preserve properties, partition specs, sort orders, and index specs; `vacuum` retains live files across full retention history; guarded `Table::merge` and separated daemon-task shutdown from finite background tasks; coordinator claim lease backoff and idempotent work-unit commits.
- **Iceberg interop, deletes, SQL pushdown & caches**: REST `TableRequirement` uses `"type"` tag; multi-column equality deletes match full tuples; `ClusterIndex` fast path disables when delete files exist; detached overlays enforced read-only with restored `data_store`/sort order; cross-manifest delete linking & file-scoped deletion vectors; pre-`LIMIT` filter placement, single-column `OR` pushdown restriction, version-0 scan filtering, column-scoped Puffin centroids, and scope-evicted byte/Parquet/block/bloom/delete caches.
- **Async `Table` no longer panics on a sync call**: `Table::runtime()` returns a shared process runtime for asynchronously constructed tables instead of `expect`-ing `rt`; `block_on_io` delegates to it.
- **Corrupt index artifacts degrade to exact scans**: `ClusterIndex::load` decodes inside `catch_unwind`, returning `Err` instead of unwinding on a truncated/garbage Puffin file.
- **Ingest RAM limit unit mismatch**: derived defaults divided by `10^9` while `BDB_MAX_INGEST_RAM_GB` / `BDB_DATAFUSION_MEMORY_GB` multiplied by `1024^3`; both now use `resources::BYTES_PER_GIB` (GiB).
- **Shared index-build gate per table root**: multiple handles on one table previously multiplied the build concurrency; the gate is now process-wide and keyed by table root.
- **Blocking ingest reads**: `read_range` runs on `spawn_blocking`, so Parquet/CSV/JSON parsing no longer holds a Tokio worker.

### GPU
- **CUDA L1 batch kernel**: added `batch_l1_distance_kernel` so the L1 batch path stops failing `load_ptx` and silently falling back to CPU.
- **Kernel-source drift guard**: `benodb-gpu-ann/tests/kernel_source_consistency.rs` cross-checks every kernel literal the backend requests against the compiled `.cu` sources.
- **Thread-local vs global GPU context**: `set_thread_gpu_context` is thread-local again; new `set_global_gpu_context` for process-wide pins. Extended CPU-oracle parity suite covers metrics, binary metrics, k-means, and PQ/SQ/BenoQuant.

### Docs
- **Release discipline**: new `docs/RELEASING.md` states the `0.17.x` stabilization-line deferral policy, the pre-tag gate list, and the remote-table `BDB_WAL_DIR` + `WalDurability::Sync` prerequisite, now also called out at the top of `docs/RECOVERY_RUNBOOK.md` and in `docs/CONCURRENCY.md`.

## [0.17.3] - 2026-11-28

### Security & Hardening
- **`benodb-iceberg` Extracted & Added to the No-Panic Ratchet**: Extracted the standalone Apache Iceberg format crate (`crates/benodb-iceberg`, spec types, catalog/transaction/scan planning), carrying its own staged `no-panic` feature (`crates/benodb-iceberg/Cargo.toml`, `crates/benodb-iceberg/src/lib.rs`); `scripts/no_panic_check.sh` ratchets its `--lib` target against the shared baseline and gates it separately under `--features no-panic`, and `docs/NO_PANIC_POLICY.md` documents the fifth target entering at 0 production panic sites.
- **Flight SQL RBAC, `DoGet` Mutation Guard, and Identifier Validation**: Enforced `"admin"` role checks via `require_write_access` across `GetFlightInfo` DDL/DML, `DoGet` (`do_get_statement`, `do_get_prepared_statement`), `DoPut` updates/ingest, transactions, and `do_action_fallback` maintenance actions (`SetAutocommit`, `rebuild_cluster_index`, `warmup`) in `server/flight_sql/src/server.rs`. Added `validate_sql_identifier` to reject SQL injection payloads in Flight ingest descriptors and JSON maintenance actions.
- **RFC 9110 Case-Insensitive Auth Schemes & JWT Config Warning**: Extracted shared `extract_auth_token` in `src/core/auth.rs` matching `Bearer` / `ApiKey` / `Api-Key` case-insensitively across `benodb-flight` and `benodb-search`, and added a startup warning when JWT verification is enabled without both `BDB_JWT_AUDIENCE` and `BDB_JWT_ISSUER`.
- **HNSW IPC Bounds Checks**: Hardened `ArrowHnsw::load_from_mmap` and `ArrowHnsw::load_from_buffer` (`src/core/index/hnsw_rs/arrow_hnsw.rs`) with checked trailer/footer bounds, `checked_ipc_slice` block validation, and typed downcast errors so corrupt IPC sidecars return `Err` instead of panicking; hardened legacy `hnswio.rs` `load_point` reads and capped unchecked allocations.

### Tests
- **Detached Overlay Out-of-Band Append Coverage**: Replaced `tests/python/test_pyiceberg_detached_sync.py` and `tests/integration/test_pyiceberg_compat.py` with `TestSparkOutOfBandAppend` in `tests/test_cross_engine_compat.py`. PyIceberg speaks Iceberg v2 only and is no longer used for Iceberg outside BenoDB, so its detached sync tests could not model an external writer, and the integration file's module-scope import would have failed collection as soon as the dependency was dropped. The replacement runs two separate `spark-submit` JVMs: the first creates the upstream table, the second appends to it after BenoDB has mounted the overlay and built a BM25 index. It asserts that the unsynced mount stays pinned and returns its imported snapshot's rows, that after `sync_detached_overlay()` all five rows come back with no index build awaited (the appended file has no sidecar yet, so it is read from Parquet), and that the reconciled index still serves the original file. This supplies the regression test recorded as the open criterion in #100 and drops the `pyiceberg[sql-sqlite]` development dependency.

### Build / CI
- **Pre-Push Hook Gates `main` & Tags Only**: `scripts/git-hooks/pre-push` now runs the full pre-release verification suite only when pushing code to `main`/`master` or creating/updating tags, bypassing working-branch pushes and pure ref deletions (stdin field parsing also corrected to `<local_ref> <local_sha> <remote_ref> <remote_sha>`).

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Bare Filesystem Paths in `qualify_data_file_path`**: Normalized bare absolute paths (`/...`) for both `path` and `root_uri` into `file:///...` URIs in `qualify_data_file_path` (`crates/benodb-iceberg/src/lib.rs`). When Spark's `HadoopCatalog` is configured with a bare local warehouse directory (such as `/tmp/...`), it writes bare paths without a scheme into table metadata and Avro manifests; previously `qualify_data_file_path` left those bare paths un-schemed, causing `relativize_against` (`src/core/segment.rs`) to strip them to their basename outside the overlay root and detached overlay SQL scans (`TestSparkOutOfBandAppend`) to return empty results.
- **Hadoop/Spark Single-Slash `file:/` Iceberg URI Handling**: `qualify_data_file_path` (`crates/benodb-iceberg/src/lib.rs`), `upstream_data_store_uri`, `normalize_uri`, and `resolve_iceberg_metadata_uri` (`src/core/table/detached.rs`), `from_iceberg` (`src/core/table/catalog.rs`), `relativize_against` (`src/core/segment.rs`), `create_object_store` (`src/core/storage.rs`), and `verify_integrity_async` (`src/core/table/read.rs`) now recognize and normalize single-slash local URIs (`file:/...`) emitted by Spark HadoopCatalog metadata and manifests into `file:///...`. Previously `qualify_data_file_path` prefixed `location` onto already-absolute `file:/` data-file paths and `upstream_data_store_uri` failed to root `data_store` at `file:///`, causing detached overlay SQL scans over Spark-created Iceberg tables (`TestSparkOutOfBandAppend`) to return empty results.
- **Competitor Report Index-Family Labels**: `VectorAdapter` now carries `index_family` and `index_quantization` as separate fields alongside `index_type`, emitted in the vector record, and `MilvusAdapter` names its lanes by both (`milvus`, `milvus_hnsw_sq`, `milvus_ivf_sq8`). The `ivf_sq8` lane had become an alias that built `HNSW_SQ` while reporting the single name `milvus_sq`, so an IVF measurement and a graph measurement could land in one column; it builds `IVF_SQ8` again, an unknown index type is rejected at construction instead of falling through to `HNSW`, and the build path asserts that `describe_index` reports the requested `index_type` rather than trusting the request, which is how a silently substituted `AUTOINDEX` previously reached the reported numbers. `milvus_sq` remains as an alias for `HNSW_SQ`, and the sweep scripts use the explicit key so new artifacts carry the unambiguous name. Refinement, `HNSW_PQ`/`HNSW_PRQ`, and the Cohere 1M reproduction remain open in #125.
- **WAL & Segment Rename Durability**: Added `sync_dir` parent-directory fsyncs on Unix renames/unlinks (`src/core/wal.rs`, `src/core/segment.rs`), propagated `finish()`/`sync_all()` errors and synced the temp WAL file in `WriteAheadLog::compact()`, synced temp Parquet segment files before rename in `segment.rs`, and wired `if wal_lock.should_compact()? { wal_lock.compact_async().await?; }` in `src/core/table/write.rs`.
- **Service Dockerfiles MSRV Alignment**: Updated `docker/Dockerfile.{flight,search,cuda,gpu}` from `rust:1.98-slim` to `rust:1.100-slim`, added `benodb-gpu-ann` and `contrib/benodb-mcp` manifests/sources to the build layers, and aligned `BDB_FLIGHT_BIND`/`BDB_FLIGHT_PORT` in the GPU Dockerfiles.
- **Iceberg Interop & CI Hygiene**: Added caching and Maven Central 429 retry/checksum verification for the PostgreSQL JDBC driver in `.github/workflows/iceberg-interop.yml`, and added `helpers:pinGitHubActionDigests` to `.github/renovate.json`.
- **Documentation Credibility Alignment**: Reconciled `README.md`, `docs/PRODUCTION_READINESS_ASSESSMENT.md`, `docs/SUPPORT_MATRIX.md`, `docs/NO_PANIC_POLICY.md`, `docs/CATALOG_USAGE.md`, and `docs/PYTHON_VECTOR_API.md` (explicit process-crash vs. host-loss WAL durability, bounded Iceberg V3 scope, CI-verified Iceberg cross-engine reads vs. experimental `spark-benodb`/`trino-benodb` connectors, `--lib --features no-panic` coverage scope, and untested-against-live-Snowflake notices).

## [0.17.2] - 2026-11-23

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Search Gateway Route-Level Write Authorization**: Replaced trailing substring matching with segment-aware path routing in `benodb-search`, guaranteeing that document IDs ending in `_search` or `count` cannot bypass `admin` role checks on `POST` requests.
- **RS256 X.509 SPKI and PKCS#1 Key Support**: Extracted raw ASN.1 `RSAPublicKey` bitstrings from SubjectPublicKeyInfo (SPKI) PEM envelopes, enabling out-of-the-box JWT token verification using public keys from enterprise identity providers (Auth0, Okta, Keycloak) and standard OpenSSL exports.
- **Consistent Floating-Point JWT `nbf` Parsing**: Aligned `nbf` claim parsing with `exp` to handle floating-point timestamps from Python runtime environments.
- **Storage URI Scheme Alias Normalization**: Normalized cloud storage schemes (`s3a` $\rightarrow$ `s3`, `gcs` $\rightarrow$ `gs`, `abfs`/`abfss` $\rightarrow$ `az`) in `canonicalize_table_uri`, ensuring that clients accessing identical physical tables through different storage aliases share the same cross-process primary-key lock.
- **Flight SQL Interceptor Error Sanitization**: Redacted detailed internal auth error strings in tonic gRPC responses to `"invalid credentials"`, logging granular failures to `tracing::warn!` to prevent internal configuration leakage.
- **Container Quickstart & Toolchain Alignment**: Bumped Dockerfile builder to Rust 1.100 MSRV, included all workspace manifests (`benodb-gpu-ann`, `benodb-mcp`), mapped `BDB_*` environment variables with `0.0.0.0` container binds, and propagated child process exit codes in `quickstart-entrypoint.sh`.
- **Lock Ownership Validation and Atomic Conditional Release**: Eliminated TOCTOU lease-stealing race in `LockGuard` by making release conditional on object `UpdateVersion` (ETag and version). Stale guards whose leases expired no longer delete newly acquired locks held by competing nodes.
- **Write Coercion Error Propagation**: Propagated schema coercion errors with `?` across batch writes rather than silently discarding invalid record batches via `filter_map`.
- **Composite Primary Key Enforcement**: Implemented tuple-level uniqueness validation for multi-column primary keys across committed storage, pending writes, and staged writes using `check_composite_value_exists`.
- **Concurrent Primary Key Validation Serialization**: Introduced dedicated primary key validation mutex (`pk_validation_lock`) to serialize validation and reservation before appending to pending writes and WAL, eliminating concurrent insert duplicate key admission.
- **Distributed Ingest Idempotency and Deduplication**: Enforced shared storage completion marker checks (`is_completed`) in work unit claim loops and before manifest publication. Tied segment identities deterministically to work unit hash slugs (`format!("seg_{}_{:04x}", slug, part_idx)`), preventing duplicate segment commits under OCC rebase.
- **CSR Graph Storage Alignment and Structural Validation**: Replaced raw unaligned byte slicing with typed, aligned `GraphStorage<T>` (`offsets: GraphStorage<u64>`, `edges: GraphStorage<CsrEdge>`, `dict: GraphStorage<u64>`) with bounds and monotonicity validation (`offsets[0] == 0`, `offsets[i] <= offsets[i+1] <= num_edges`).
- **SIMD Distance Kernel Dimension Guards**: Added length bounding (`a.len().min(b.len())`) and debug assertions across AVX2 L2, dot product, and Hamming kernels to prevent out-of-bounds reads on mismatched vector dimensions.
- **Query Planner Compound Identifier Guard**: Rejected SQL compound identifiers with greater than four parts prior to DataFusion planner lowering, preventing panic during deep schema resolution fuzz testing.

## [0.17.1] - 2026-11-21

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Native In-Engine RRF Hybrid Search**: Exposed `Table.hybrid_search` directly through PyO3 FFI to delegate to `Table::hybrid_search_batches_filtered` in Rust core.
- **Schema-Agnostic Physical Row Identity**: Eliminated all hardcoded column assumptions in Python; rank fusion operates natively over physical `(segment_id, row_id)` identities with exact theoretical RRF bounds (<= 2 / (k + 1)).
- **Safe Extraction**: Added archive path validation against CVE-2007-4559 with Python 3.12+ `filter='data'` support in tutorial examples.

## [0.17.0] - 2026-11-19

### Highlights

- **BenoDB Product & Package Rename (`14a3ffb4`, `ee6a3a04`):**
  Canonical rename of the engine, Rust workspace crates, Python package (`benodb`),
  JVM connector packages (`com.benodb.*`), C-FFI exports, and docs from
  `benostreamdb` to `benodb`. Ecosystem connectors (PyArrow, DataFusion, Iceberg
  REST, Trino, dbt) are fully unified under the `benodb` namespace.

- **Interactive SQL Client (`bsql`) & Short Administrative CLI (`bdb`):**
  Introduced `bsql` as an interactive SQL terminal and command-line query executor
  (modeled after PostgreSQL's `psql`) running directly over Apache Iceberg tables
  and Parquet files with embedded DataFusion and native pgvector syntax (`<=>`, `<->`, `<#>`).
  Registered `bdb` as the primary short CLI entry point alongside canonical `benodb`.

- **Canonical `BDB_*` Environment Variable Modernization:**
  All configuration environment variables have migrated to the canonical `BDB_*`
  prefix (including `BDB_CACHE_GB`, `BDB_CLUSTER_SEARCH_MODE`, `BDB_SEARCH_PORT`,
  `BDB_STORAGE_URI`, and `BDB_API_KEY`).

- **GPU Acceleration Crate Rename (`benodb-gpu-ann` v0.2.0):**
  Renamed the standalone GPU index construction and ANN search crate from
  `benostream-gpu-ann` to `benodb-gpu-ann` (v0.2.0), providing out-of-the-box
  Apple Metal (MPS), NVIDIA CUDA, and Vulkan/WGPU acceleration.

- **Immutable Manifest-Version Caching (`b53e59e4`):**
  `load_latest_direct_full_arc` now caches parsed `(Arc<Manifest>, Arc<Vec<ManifestEntry>>)`
  tuples keyed by immutable snapshot version. On a 100M table with 40,100 segment
  entries, this eliminates repetitive 32 MB JSON parsing on every query, reducing
  logical metadata I/O by 100x (from 33.4 MB/q to 0.32 MB/q), cutting anonymous
  heap overhead by 2.6x (from 1,859 MiB to 537-727 MiB), and lifting query
  throughput by 1.9x to 3.4x across the 100M Pareto frontier.

- **Codes-First ClusterIndex Retrieval (`BDB_CLUSTER_SEARCH_MODE=codes`):**
  Introduced sharded contiguous flat quantized codes (`cluster-codes` Puffin blobs)
  alongside pipelined AVX2 SIMD dot-product scanning and asynchronous `posix_fadvise`
  prefetching. Bypassing out-of-core graph pointer chasing eliminates random NVMe
  4 KB page faults, lifting NeurIPS BigANN 100M throughput from 0.40-0.95 QPS to
  49.7-148.4 QPS across 0.8420 to 0.9810 Recall@10 under a strict 16 GiB container envelope.

- **NeurIPS BigANN 100M & Cohere 10M Cgroup-Verified Audits:**
  Official empirical verification under the standardized Azure `Standard_D8lds_v5`
  envelope (--cpus=8 --memory=16g):
  - **BigANN 100M:** 76.49 GiB store ($4.8\times$ host RAM), 49.7 to 148.4 QPS, peak memory
    14,071.1 MiB (2.26 GiB headroom below 16 GiB limit), 0 swap, 0 OOM kills.
  - **Cohere 10M (768-D MIPS):** BenoQuant TQ8 ($H \cdot D$) delivers 0.9800 Recall@10
    at 65.9 QPS and 0.8025 at 344.3 QPS (22.64 ms p50), peaking at 10,396 MiB RAM.
  - **Sparse Parquet Reranking:** 32 KB data pages with Parquet `OffsetIndex` and
    Arrow `RowSelection` cut cold physical I/O from 380.55 MB to 3.80 MB ($100.2\times$ reduction)
    with zero post-read row filtering.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed

- **A remote index open read every shard footer**
  (`src/core/index/cluster_index.rs`): `load_sharded_remote` fetched each shard's
  Puffin footer to learn its cluster offsets — a HEAD plus two ranged reads per
  shard, so the 78 shards of a 100M artifact meant 234 requests before the first
  query. Shard 0 now carries a shard descriptor (path, cluster range, object
  size) as its `cluster-shards` blob, so an open costs two ranged reads for one
  footer, two for the header blobs and one for the descriptor: five requests
  regardless of shard count. Shards 1..N resolve their offsets the first time a
  query probes one of their clusters and cache the result, which is two ranged
  reads per shard per process. The descriptor records the assignment the builder
  already made — clusters go to shards in ascending id order — so it is not a
  second assignment. An artifact written before the descriptor still opens: the
  legacy path list is recognized and falls back to reading every footer.

  Measured on containerized RustFS over loopback, counting cluster range GETs
  with `reader_stats()`: on a 19-shard artifact written before the change, open
  plus the first query issued 54 GETs and 14,272 KiB, of which 41 GETs were the
  open (38 footer reads, centroids, segments, descriptor). On a 3-shard artifact
  written after it, the same sequence issued 14 GETs and 1,351 KiB, of which 5
  GETs were the open. Open latency is unchanged on loopback (0.12 s against
  0.18 s) because the round trips this removes are LAN or WAN, not microseconds.

- **The cluster cache weighed each cluster at five times its cost**
  (`src/core/index/cluster_index.rs`): the byte weighed cache charged each entry
  `HnswGraph::footprint_bytes`, which for the Arrow graphs the cluster index
  loads reports Arrow's `get_array_memory_size`. On the object store arm that
  reported 6,819 KiB per cluster while the store returned about 900 KiB for the
  cluster's two blobs, and the whole process — Python, numpy and every decoded
  graph — peaked at 529 MB RSS against the 2.05 GB the cache claimed to hold. The
  budget therefore retained a fifth of the clusters it could hold, so no larger
  budget could have fixed the hit rate. Entries now carry the byte length of the
  blobs that produced them: the graph is decoded with `load_from_bytes_owned`
  and aliases the fetched buffer, so the fetched bytes are both the resident cost
  and the cost the store bills for. At the 256 MiB default the resident set went
  from 114 to 295 clusters of 512, the hit rate at nprobe 16 from 8.0% to 55.7%,
  range GETs per query from 15.01 to 7.08, and bytes per query from 15,625 KiB to
  8,789 KiB. With 768 MiB every cluster stays resident: 99.5% hits and 0.16 GETs
  per query at nprobe 32.

- **The cluster index pulled whole shards into the page cache**
  (`src/core/index/cluster_index.rs`): `open_shard_container` mapped every shard
  with `MADV_WILLNEED`, so loading the 100M artifact faulted all 78 shards and
  43 GB before the first query. Under a 16 GiB cap that evicted itself, so every
  query re-read the artifact: 724 MB of physical bytes per query against 2.3 MB
  of logical reads. Shards are now mapped without prefetch, and a query advises
  `POSIX_FADV_WILLNEED` on the byte ranges of the clusters it probed, which is
  the smallest set that answers it. On 100M at nprobe 32 a warm query now reads
  no physical bytes and returns in about 0.4 s, where the pass median had been
  2.86 s.

- **The Python `manifest()` reported the head while the handle was pinned**
  (`src/core/table/stats.rs`): `get_snapshot_segments` and
  `get_snapshot_segments_with_version` built their own `ManifestManager`, so
  `table.manifest()` returned the head version even after `at_version`. Both now
  resolve through `Table::manifest_manager`, which carries the pin. At 100M,
  pinned to v107, the handle reports v107 while the head is v109.

- **Table level index builds used six threads of thirty two**
  (`src/core/index/cluster_index.rs`): the cluster graph build parallelised with
  `cluster_ids.par_iter()` inside a sequential loop over spill buckets. After the
  bucket sizing change a 256 MB bucket held about six of 1024 clusters, so the
  phase that dominates a 100M build ran at roughly 400% CPU while 32 cores sat
  idle. The builder now reads, groups, and builds a window of buckets together
  (`BDB_CLUSTER_BUILD_PARALLEL_BUCKETS`, default 3, clamped 1 through 8) and
  keeps the shard writer ordered, so cluster slices still ascend.

- **Table level index builds spilled into the system temp directory**
  (`src/core/index/cluster_index.rs`): the builder writes its buckets and final
  shards through `std::env::temp_dir()`, which is a sized tmpfs on many hosts. At
  100M that is about 90 GB, so the build died with `Disk quota exceeded` after
  filling a 61 GB tmpfs that was already 73% used, two hours in. The spill
  directory is now `BDB_CLUSTER_BUILD_TMPDIR` when set, the builder refuses up
  front when the target filesystem cannot hold about twice the raw vector bytes,
  and it removes spill directories older than six hours at start, which is what
  an OOM killed build leaves behind. Two such directories held 32 GB on this
  host.

- **`compact_indexes` reported shards it never wrote**
  (`src/core/table/maintenance.rs`): the function counted indexed segments,
  estimated a shard count from 134 bytes per vector, rebuilt the vector router,
  and returned. It wrote no shard, dropped no sidecar, and published no table
  artifact. On the 100M table it answered in 201 ms with `output_shards: 24`
  while the measured build at the same 512 MiB target produced 77 shards and
  40.30 GB, so a caller that logged the statistic recorded 53 shards that did
  not exist. It now delegates to `rebuild_cluster_index_with_target` at the
  documented defaults (k=1024, m=16, ef=200) and reads the result back from the
  manifest and from a HEAD per shard, so `output_shards`, the new `output_bytes`,
  and the new `source_manifest_version` describe files that exist. Per segment
  retirement stays a separate call, and post ingest compaction no longer builds
  a column twice. `test_manual_index_compaction_sidecars_only` now reloads the
  manifest, counts the shards that exist, and compares the byte total to the
  store.

- **Orphan cleanup deleted table level index artifacts**
  (`src/core/maintenance.rs`): the live set was built from segment entries and
  ignored `Manifest::table_indexes`, so a table artifact looked like garbage.
  At 100M, `remove_orphan_files(0)` unlinked all 77 shards of a 40.30 GB table
  index and left the table with no vector index in either tier. Table index
  paths and their `shard_files` now join the live set for every manifest version
  in history, which is what makes rollback to a checkpoint resolve its artifact.

- **The table index builder was killed by its own spill**
  (`src/core/index/cluster_index.rs`): assigning 100M vectors spills about 51 GB
  through bucket files, and the builder never synced them. Dirty page cache is
  charged to the memory cgroup and cannot be reclaimed before writeback, so a
  build under `memory.max` hit the OOM killer with under 1 GB of anonymous
  memory. Bucket files now sync once per segment, bounding the dirty window to
  one segment's spill, and the bucket count is derived from the vector bytes at
  a 256 MB target instead of a fixed 64. `BDB_CLUSTER_BUILD_BUCKETS` still
  overrides.

- **Index preload charged a thousandth of what it loaded**
  (`src/core/table/preload.rs`): a Puffin container holds one vector index split
  across many blobs, and `warm_in_memory` materialises the container, but
  `index_size_bytes` returned `blob_length`. At 100M the manifest lists 40,100
  blob records across 100 containers, so every container was charged at about
  100 KB against an 8 GiB budget, the budget never tripped, and the pass warmed
  40 GB of index. In a 16 GiB cgroup the kernel then spent the warmup reclaiming
  mapped pages: 572 GB read before the run was stopped. A container backed index
  is now charged at its container size. On the existing 100M table with an 8 GiB
  budget the pass warms 19 containers, reports 8,233,029,099 bytes, and stops in
  0.8 s. Any 100M result recorded before this commit measured an unbounded
  preload and is not comparable to one taken after it, whatever its record says
  about `BDB_CACHE_GB`.

### Added

- **Codes-only first stage, Codes-First Puffin shard layout, and selective
  metadata hydration** (`src/core/puffin.rs`, `src/core/index/cluster_index.rs`,
  `src/core/table/read.rs`): table-level `ClusterIndex` shards now emit a
  16-byte aligned flat codes blob (`org.apache.iceberg.vector.cluster-codes`,
  `BSCD` v1) alongside `cluster-node-meta` and `hnsw-graph`. Centroids are
  ordered by spatial locality before assignment (`order_centroids_by_locality`,
  deterministic recursive furthest-pair projection bisection with Hilbert-style
  seam flipping) so co-probed clusters receive adjacent IDs while keeping
  monotonic `[cluster_start..=cluster_end]` shard ranges intact. Disk-staged
  shard sealing writes all `codes` blobs contiguously at the front of each
  512 MiB shard, followed by all `node_meta` blobs and then `hnsw-graph` blobs,
  using `PuffinWriter::add_blob_from_reader` to keep peak build RAM flat. At
  query time, `ClusterIndex::search` and `search_async` scan the flat codes blob
  directly without reading or deserializing HNSW graphs, and hydrate `node_meta`
  only for the winning clusters that contribute to top-$k$. Cluster members are
  ordered deterministically by `(row_id, segment_idx)` so quantized-code ties
  interleave across segments. Legacy artifacts lacking `cluster-codes` fall back
  transparently to HNSW graph traversal, and `BDB_CLUSTER_SEARCH_MODE`
  (`auto` | `codes` | `graph`) enables A/B comparison on the same artifact.

- **S3 concurrent shard pipelining, singleflight request coalescing, and unified
  cluster cache** (`src/core/index/cluster_index.rs`): remote object-store
  queries (`search_async`, `hydrate_for_query`, `hydrate_clusters`) now resolve
  shard footers and fetch touched shards concurrently (`REMOTE_SHARD_CONCURRENCY
  = 8`) instead of serially, pipeline remote hydration batches (`REMOTE_PIPELINE_BATCH
  = 8`) on Tokio while scanning on CPU, and pipeline local `posix_fadvise(WILLNEED)`
  in chunks of 4 clusters over codes spans only. Per-key async `SingleFlight`
  gates (`tokio::sync::watch` with RAII guards) deduplicate concurrent remote
  footer and blob GETs across parallel query threads, while local loads use
  `moka::sync::Cache::optionally_get_with`. Graphs, flat codes, and `node_meta`
  share a single byte-weighed `moka` cache under `BDB_CLUSTER_CACHE_KIB` (or
  `BDB_CACHE_GB / 4`).

- **Cross-architecture SIMD quantizer and distance kernels (`x86_64` AVX2+FMA
  and `aarch64` NEON)** (`src/core/index/benoquant.rs`, `src/core/index/sq.rs`,
  `src/core/index/pq.rs`, `src/core/index/distance.rs`, `src/core/index/mod.rs`):
  added hoisted AVX2+FMA (`x86_64`) and native ARM64 NEON (`aarch64`, Apple
  Silicon M-series / AWS Graviton / Azure Cobalt) kernels for both batch
  `PreparedQuantizedQuery::scan_codes` and single-vector `distance()` (so
  per-segment `HnswIvfIndex` queries also get SIMD acceleration without
  rebuilding indexes). Covers BenoQuant TQ8 and TQ4 (16-nibble SIMD unpacking)
  for L2 and Cosine/IP, SQ8 (precomputed `q_shifted = query - offsets`) for L2,
  Cosine/IP, and L1, 4-way unrolled `k == 256` L1-LUT accumulation for PQ, and
  16-wide NEON `l2_distance_squared_neon` / `dot_product_neon` for unquantized
  F32 with squared-space `sqrt` pruning.

- **Object store request counting** (`src/core/reader/stats.rs`,
  `src/core/index/cluster_index.rs`, `src/python/helpers.rs`): `reader_stats()`
  reports `cluster_range_gets`, `cluster_range_bytes` and `cluster_cache_hits`,
  plus `cluster_cache_entries` and `cluster_cache_weighted_kib` as occupancy
  gauges. They are recorded in `hydrate_clusters` and in the footer reader, the
  only two places that issue cluster range reads, so a request count claim rests
  on counted requests instead of an inference from egress. The occupancy gauges
  are what distinguished "the budget is too small" from "the weigher is wrong"
  when the hit rate stayed near zero.

- **An object store read arm** (`benchmarks/s3_arm.py`): builds a 200k x 64 table
  on S3, then measures cold open plus per query store egress, cluster range GETs,
  cache hits and resident clusters at nprobe 8, 16 and 32. Every number it prints
  is from a containerized RustFS on the loopback interface, not from AWS S3, GCS
  or Azure: the byte and request counts carry over, the latencies do not, because
  there is no WAN round trip, TLS or throttling. `build` refuses a prefix that
  already holds objects, because `write` appends and six diagnostic rebuilds into
  one prefix had produced a table 6.3x the size the module claims.

- **A pinned read view makes the index follow the data through time**
  (`src/core/table/state.rs`, `src/core/manifest/manager.rs`,
  `src/core/manifest/manager/load.rs`): `table.at_version(N)` pins a handle to
  version N for reads. Every reader builds its manifest manager through
  `Table::manifest_manager`, which stamps the pin, so `load_latest`,
  `load_latest_direct`, and `load_latest_full` resolve `vN.json` and its entries
  instead of the head. A query at a checkpoint therefore resolves that version's
  segment `index_files` and `table_indexes`, which is the artifact set built at
  or before the checkpoint. The version is verified before the pin takes effect.
  Every write entry point refuses a pinned handle, `write`, `commit`,
  `flush_async`, `truncate_async`, and both checkpoint calls, so a read view
  cannot advance the head it is ignoring. `unpin()` returns the handle to the
  head. `test_at_version_pins_index_set_and_refuses_writes` reads 20 rows at the
  checkpoint and 40 at the head through one handle, and gets an error from the
  write issued while pinned. `at_version` is exposed on the Rust and Python
  surfaces only: the Spark, Trino, and Flight SQL connectors resolve a snapshot
  through catalog metadata instead of holding a handle, and the SQL surface has
  no `AS OF` clause, so a pinned read is unavailable from those three.

- **True LSM vector retrieval and post-ingest index compaction**
  (`src/core/manifest/manager/commit.rs`, `src/core/manifest/types.rs`,
  `src/core/table/read.rs`, `src/core/table/preload.rs`,
  `src/core/table/ingest.rs`): table-level Voronoi cluster indexes
  (`table_indexes`) are now preserved across data append commits whenever all
  base segments ($S_{\text{base}}$) remain active in the table, rather than
  being aggressively discarded on every append. `TableIndexFile::is_valid_base_for`
  relaxes preload cache checks to accept valid historical base subsets. Query
  retrieval in `read_expr_stream_async` and `execute_vector_search_as_scored_filtered`
  operates as a two-tier LSM search: the coarse Voronoi index probes
  $S_{\text{base}}$ while uncompacted delta segments
  ($S_{\text{delta}} = S_{\text{current}} \setminus S_{\text{base}}$) are searched
  via per-segment readers, merging and deduplicating both candidate sets into
  the final top-$k$. `compact_after_ingest_async()` automates background
  compaction when `compact_after` is set: it snapshots active cluster index
  metadata, binpacks small Parquet data files to 512 MiB, compacts per-segment
  index sidecars, and rebuilds the Voronoi cluster index so newly ingested delta
  rows fold into refreshed base centroids.

- **Checkpoints now publish an index version** (`src/core/table/write.rs`):
  `checkpoint()` compacted the WAL and left index artifacts without a metadata
  version to belong to, so time travel could recover data but not the index that
  makes it queryable. It now commits a version with no data change that pins
  `Manifest::table_indexes` and the segment `index_files` as they stand, and
  returns without writing when the table has no indexes.

- **Index builds are bound to the checkpoint they read**
  (`src/core/table/maintenance.rs`): a table level artifact records
  `source_manifest_version` as the base version the build read, not the version
  it is published into. The build reloads the head before publishing and refuses
  if the table advanced, so an artifact cannot claim a checkpoint it never saw.

- **Retiring covered per segment sidecars**
  (`Table::retire_covered_vector_indexes`): drops per segment vector entries for
  segments a valid table artifact covers, rewriting the manifest only. It reloads
  the manifest after the commit and fails closed if the table artifact is no
  longer referenced, so the per segment tier cannot be removed while the serving
  tier has already vanished.

- **Reader counters for the candidate read path** (`src/core/reader/stats.rs`,
  `bsdb.reader_stats()` and `bsdb.reset_reader_stats()`): `rows_requested`,
  `rows_selected`, `rows_decoded`, `row_groups_read`, `row_groups_total`, and
  `decoded_fraction`. The pair that matters is decoded against selected: a
  reader that skipped pages keeps them equal, a reader that filtered after the
  read shows the file row count in both. On BigANN 10M at 160 candidates the
  skip arm decoded 3,200 rows against 3,200 selected.

- **Writer and reader controls for the rerank ablation**:
  `BDB_PARQUET_PAGE_BYTES` (default 32 KiB),
  `BDB_PARQUET_ROW_GROUP_ROWS` (default 1,048,576, arrow-rs's own default), and
  `BDB_READER_SKIP=0` to force a full selection as the control arm. All three
  default to the previous behaviour, so an unset environment writes byte
  identical Parquet and reads it the same way.

### Benchmarks

- **The object store arm measures recall, and sweeps dimensions**
  (`benchmarks/s3_arm.py`): `measure` computes an exact-L2 top-k oracle from the
  same seeded corpus and reports recall@k per pass, so a cheaper index can no
  longer be reported as a free win. `sweep` builds and measures a grid of
  dimensions and quantizers and tabulates it, and `--dim`, `--rows`, `--dims`,
  `--algorithms`, `--m` and `--rows-budget-mb` make the grid reproducible. Two
  calibration points are baked into the harness because the first runs were
  misread without them: probes below the cluster count measure probe selection
  rather than quantizer fidelity, and a vector budget too small for the dimension
  starves the per-cluster graphs. Results from this arm belong in the paper's
  experiment plan (Phase D), not in this file.

- **Reader counters report how much of the corpus a query scanned**
  (`src/core/reader/stats.rs`, `src/core/index/cluster_index.rs`,
  `src/python/helpers.rs`): `reader_stats()` adds `cluster_corpus_rows`, the
  vectors in the clusters a query actually scanned. A probe count cannot serve as
  a work measure across clusterings — equal `nprobe` examines a different number
  of vectors when cluster sizes differ — so recall compared at equal `nprobe`
  answers the wrong question. `benchmarks/s3_arm.py` now reports coverage and
  interpolates two measured curves onto a common coverage grid (`compare`), which
  is what makes a centroid-trainer ablation valid.

- **Cold rerank measurement in the BigANN harness**
  (`benchmarks/run_neurips_bigann.py`, `benchmarks/phase_c_sweep.sh`): each
  record now carries cgroup memory counters, physical and logical bytes read,
  input file digests, and the reader counters above. `BDB_BENCH_EVICT=query`
  drops the Parquet pages before every timed query and forces one query worker,
  because a resident table makes the physical counters flat. Measured cold on
  10M, 40 candidates, recall 0.910: 3.80 MB per query with 32 KiB pages against
  380.55 MB with 128 MB pages, 100.2 times fewer bytes at identical recall.

### Tests

- **A test that fails when the index is ignored** (`tests/test_index_usage.rs`,
  `scripts/pre_release_check.sh`): a vector query that falls back to a flat scan
  returns the same nearest neighbours, so a result only test cannot see it. The
  new test measures the reader counters on an indexed table and on an unindexed
  control with identical data. On 2,000 rows of 64 dimensions the indexed query
  decoded 5 rows and the control decoded all 2,000. Reaching that number needed
  the two paths that never build a `RowSelection` to count at all:
  `search_hnsw_ivf` now records the candidates it selected and materialised, and
  `vector_search_flat` records the rows it scored. Both previously reported zero.

- **The counters now observe the table level tier** (`ClusterIndex::search`):
  the cluster index builds no `RowSelection`, so a query served by the 100M
  artifact reported zero in every reader counter while reading 723 MB of
  physical bytes per query. The search records the candidates it selected and
  materialised, and `tests/test_index_usage.rs` now covers that tier after a
  real compaction: the query decodes k rows of 2,000 and reports non zero
  counters.

- **The maintenance soak now checks what it returns** (`tests/soak.rs`): the
  vector query between stages was discarded with `let _ =`, so the doc comment
  that promises it never returns a deleted row was untested. The returned ids are
  now checked against the rows the round deleted.

## [0.16.1] - 2026-11-13

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed

- **The published README still announced `Developer Preview (v0.15.1)`**
  (`README.md`): a crate's README is frozen into the `.crate` tarball at publish
  time — `benostreamdb-0.16.0.crate` really does contain the stale banner, and
  PyPI's long description works the same way — so crates.io showed the previous
  preview number on the 0.16.0 page with no way to edit it in place. The banner is
  now version-free, and `scripts/pre_release_check.sh` fails the release if a
  pinned `Developer Preview (vX.Y.Z)` reappears, so this cannot ship again.

### Added

- **Version-stamped connector aliases in GitHub releases**
  (`.github/workflows/release.yml`): the connector matrices publish band-keyed
  artefacts (`spark-benostream-spark-4.0-java-17.jar`, `trino-benostream-484.zip`)
  whose names carry the *tooling* version, which is why the website's download page
  had been pointing at files that never existed. The release job now derives
  `spark-benostream-<version>.jar` and `trino-benostream-<version>.zip` from those
  before the release is created, warning rather than failing if a source file is
  renamed. The 0.16.0 release was backfilled with the same two aliases.

## [0.16.0] - 2026-11-13

### Added

- **Iceberg REST base-path autodetection** (`src/core/catalog/rest.rs`,
  `src/core/catalog/unity.rs`): the Unity client registers
  `…/api/2.1/unity-catalog/iceberg` (open source) and
  `…/api/2.1/unity-catalog/iceberg-rest` (Databricks) as probe candidates, probes
  `GET /v1/config?warehouse=…` on each in order, and caches the winner for the life of
  the client, so callers no longer have to know which flavour they are talking to. An
  explicit `…/iceberg` or `…/iceberg-rest` URL is probed first, preserving custom mount
  points. `warehouse` is always sent when known because the open-source server rejects
  a bare `/v1/config` with `400 Must supply a proper catalog in warehouse property`.
  Verified against `unitycatalog/unitycatalog:v0.7.0`.
- **Real-service catalog conformance tests** (`tests/python/test_catalog_real_services.py`):
  every networked catalog client is exercised end to end — create namespace, create
  table, write, commit, reload, SQL count, drop — against the real server that
  implements it: open-source Unity Catalog (`rest`, and `unity` in Iceberg REST mode
  including base-path autodetection), Apache Polaris — the engine behind Snowflake Open
  Catalog — through the OAuth2 `rest` path with `/v1/config` prefix discovery, Project
  Nessie (`nessie`), Apache Hive Metastore standalone (`hive`), and PostgreSQL (`jdbc`).
  Containers start on demand and every test skips when Docker is absent. The `glue`
  Data Catalog client runs against the AWS Emulator (unpacked from its LTS `.deb`
  without root, credentials and CA read from the per-run `$HOME/.aws/emulator/<port>`
  directory). `s3tables` stays on the unit-test path: the emulator routes Glue's
  `/iceberg` prefix to the Glue JSON-RPC surface (`400 missing x-amz-target`) and
  answers `501` for S3 Tables' Iceberg REST mount, and our S3 Tables client only
  speaks that mount.
- **`BDB_SSRF_ALLOW_HOSTS` — loopback-only SSRF override**
  (`src/core/storage.rs`): the guard is always on, so the conformance tests needed a
  deliberate way to reach a container on `127.0.0.1`. The variable takes a
  comma-separated list of hosts; an entry is honoured only when it is loopback, so
  private, link-local, and public addresses stay rejected even if listed, and every
  accepted host logs a warning naming the variable. Documented in
  [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) (the stale `BDB_SSRF_GUARD` row,
  which was never read by the code, is gone).
- **Glue SDK errors now carry the modeled code and message**: `SdkError`'s `Display`
  is just `service error`, which hid `AccessDenied` and friends; the adapters format
  the `Debug` form instead (`src/core/catalog/glue.rs`).
- **Nessie content fetch fixed for API v2** (`src/core/catalog/nessie.rs`):
  `load_table` asked for `/api/v2/trees/{ref}/content?key=…`, an endpoint that no
  longer exists, so every table read 404'd right after a successful `create_table`.
  It now uses `/api/v2/trees/{ref}/contents/{keyElements}`. Found by running the client
  against a real Nessie server.
- **`e-means` coarse quantizer + SIMD residual fastscan** (`benostream-gpu-ann/src/e_means.rs`,
  `src/core/index/e_means.rs`): a k-means-family coarse quantizer with Meta scaling
  laws and attribution, plus residual-encoded IVF postings (`IvfIndex::use_residuals`
  in `src/core/index/ivf.rs`). The SIMD fastscan lives in the sub-crate —
  `benostream-gpu-ann/src/fastscan.rs` and `benostream-gpu-ann/src/ivf_fastscan.rs` —
  with `benostream-gpu-ann/tests/test_ivf_fastscan.rs` as its gate, and a new
  `fuzz/fuzz_targets/e_means.rs` target. Merged from `feature/e-means`.
- **Iceberg V3 deletion vectors, end to end** (`V3.2`/`V3.3`): `DELETION_VECTOR_TYPE`
  is the spec identifier `deletion-vector-v1`; `encode_deletion_vector_v1` /
  `decode_deletion_vector_v1` implement the exact envelope (4B BE length, magic
  `D1 D3 39 64`, portable 64-bit roaring bitmap, 4B BE CRC-32) with length/magic/CRC
  validation surfacing `BenoDbError::DeletionVectorDeserialize`. `IcebergWriter`
  carries the table format version and stamps the Avro `format-version` metadata
  (previously hardcoded `"2"`); the manifest entry schema declares fields `143`
  (`referenced_data_file`), `144` (`content_offset`), `145`
  (`content_size_in_bytes`). `Table::delete_async` writes a
  `del-dv-<uuid>.puffin` blob co-located with the data file when
  `format_version >= 3` and records an entry with `content = 1` (`POSITION_DELETES`)
  and `file_format = "PUFFIN"`. See
  [`ADR-010`](docs/architecture/ADR_010_ICEBERG_V3_DELETION_VECTORS_AND_CROSS_ENGINE_CONFORMANCE.md).
- **Independent `apache/iceberg-rust` reader oracle** (`tests/iceberg_rust_oracle`,
  `V3.4`): an excluded standalone crate that links `iceberg` 0.11 and never links
  `benostreamdb`, plus `tests/oracle_fixture.rs` to generate V2/V3 fixtures. It
  verifies format version, `next-row-id`, the snapshot row range, and the exact
  scanned row set against a foreign reader.
- **`tests/test_iceberg_v3_conformance.rs`**: parses the Avro container header with
  a hand-written reader rather than `apache_avro`, so a wrong key name cannot pass
  by construction.
- **`CatalogType::Memory` — in-process reference catalog** (`src/core/catalog/memory.rs`,
  `PyMemoryCatalog`): backed by `Arc<parking_lot::RwLock<MemoryCatalogState>>`, with
  two clients naming the same `memory://<name>` URI sharing one process-wide state.
  Enforces full `commit_table_with_requirements` semantics (`assert-table-uuid`,
  `assert-ref-snapshot-id`, `assert-current-schema-id`, `assert-last-assigned-field-id`,
  `assert-default-spec-id`) and returns `CatalogRequest { status: Some(409), .. }` on
  conflict, so multi-writer convergence is testable with zero infrastructure. See
  [`ADR-009`](docs/architecture/ADR_009_CATALOG_PARITY_AND_CAS_HARDENING.md).
- **`CatalogType::S3Tables` + `RestCatalogAuth::AwsSigV4`** (`src/core/catalog/rest.rs`,
  `PyS3TablesCatalog`): AWS SigV4 request signing over the Iceberg REST v1 protocol
  for Amazon S3 Tables, with region derivation from the table-bucket ARN, `/v1/config`
  warehouse-prefix discovery, and optional `Glue` `mode = "rest"`. Signing reuses the
  `aws-sigv4` implementation already present transitively via `aws-sdk-glue` and
  `object_store`, so no dependency was added.
- **Atomic compare-and-swap across every catalog adapter:** `jdbc` (`$N` vs `?`
  dialect placeholders, canonical `metadata/v0.metadata.json` pointer, `UPDATE …
  WHERE metadata_location = ?` with zero-rows-affected → `409`), `glue`
  (`expected_version_id` from `Table::version_id()`), `hive`
  (`alter_table_with_environment_context` + `expected_parameter_key/value`),
  `unity` (Databricks Iceberg REST mode), and `nessie` (explicit
  `set-metadata-location` so metadata-only commits advance the pointer). All
  adapters map a lost race to `CatalogRequest { status: Some(409), .. }` rather
  than overwriting the winner's snapshot.
- **Cross-catalog conformance suite** (`tests/test_catalog_conformance.rs`, 13 tests):
  one contract run against in-process memory, SQLite in-memory and file-backed CAS,
  optional PostgreSQL, and Axum mocks for Iceberg REST (OAuth2), AWS SigV4
  (`s3tables`, Glue REST), Unity, and Nessie REST v2.
- **`PendingCommit` transaction state machine and segmented WAL recovery** (`M2`):
  explicit commit phases replacing implicit control flow across `write.rs`,
  `read.rs`, `stage.rs`, `maintenance.rs`, `wal.rs`, and `metadata.rs`, with
  linearizable reads during the `buffer`→`manifest` handoff, retained drained
  batches across pre-manifest upload failures, and WAL truncation that cannot drop
  transactions appended during a flush. See [`ADR-008`](docs/architecture/ADR_008_PENDING_COMMIT_STATE_MACHINE.md).
- **Hive-partitioned indexing and query-execution conformance**: partition-constrained
  vector routing (`TableVectorRouter::route_allowed` / `route_with_policy_allowed`),
  cache-root/`segment_id` parity between `Table` and `HybridReader`, Hive-aware
  data-file discovery (`is_data_parquet_path`), per-plan `FilterExpr` parsing in
  `BenoDbExec` / `VectorScanExec`, partition-aware and index-preserving
  `MergePlanner`, and `is_local_uri` guards so non-local writes stop creating
  `s3:/bucket/...` directories in the process CWD. New
  `tests/test_partitioned_indexing.rs` (6/6). (This work has no ADR: it is a
  correctness fix set, not a design decision.)
- **Trino `system.keyword_search`** (`trino-benostreamdb`): BM25-only retrieval
  as a table function, the lexical counterpart of `system.hybrid_search`. It
  returns every table column plus `score`, validated against the engine's BM25
  index path (an equality predicate on a BM25-indexed column).
- **Spark TopN pushdown** (`spark-benostreamdb`): `BenoDbScanBuilder` now
  implements `SupportsPushDownTopN`. Unlike Trino's `SortItem`, a Spark
  `SortOrder` carries a full expression, so `ORDER BY cosine_distance(embedding,
  …) LIMIT k` is rendered back into the scan SQL and reaches the engine's KNN
  optimizer rule instead of being sorted after a full scan. A pushed TopN forces
  the single SQL scan, because a per-file fan-out cannot produce a global top-k.
- **Iceberg `timestamp_ns` / `timestamptz_ns` / `time` schema mapping**
  (`src/core/manifest/types.rs`): V3 nanosecond timestamp types and `time`
  resolve to their Arrow counterparts instead of falling through to a string
  type, with nanosecond `ManifestValue` bounds decode.
- **`reindex_inverted_column` analyzer inheritance** (`src/core/table/index_config.rs`):
  reindexing a legacy two-column inverted index now prefers the configured
  analyzer from `index_configs[column].tokenizer` instead of falling back to
  `identity`, so a reindex preserves tokenization rather than flattening it.

### Changed

- **`CatalogType` gained two variants** (`Memory`, `S3Tables`). It is a public,
  non-`#[non_exhaustive]` enum reachable through `benostreamdb::core::catalog`,
  so downstream crates that `match` it exhaustively will need a new arm. This is
  the only breaking surface in the release.
- `plans/` now contains a single live document. Completed plans were promoted to
  ADRs only where they recorded a decision: the connector plan became `ADR-007`,
  `ADR-008` covers `PendingCommit`, `ADR-009` covers catalog parity and CAS
  hardening, and `ADR-010` covers Iceberg V3 and cross-engine conformance. Three
  former records were deleted as non-ADRs (a graph-RAG feature set, a binding
  ergonomics fix ledger, and a partitioned-indexing fix ledger); their surviving
  content lives in this changelog.
- **The ADR series was renumbered contiguously (001–010)** after those
  deletions, and the standard is now written down in
  [`docs/architecture/README.md`](docs/architecture/README.md): an ADR must
  record a choice that constrains future work together with the alternatives it
  rejected, the consequences it accepts, and the gate that enforces it.
  What-changed narratives belong in this file. Numbers are never reused, so the
  next record is 011.
- Catalog semantics now live in one place (`src/core/catalog/common.rs`):
  `ensure_storage_table_initialized`, `extract_metadata_location_from_updates`,
  `load_table_metadata_from_location`, `persist_updates_to_storage`,
  `table_root_from_metadata_location`, `validate_requirements_against_metadata`,
  and `catalog_conflict_error` are shared by all adapters rather than
  reimplemented per backend.
- `M2` is described in `docs/architecture/ADR_008_PENDING_COMMIT_STATE_MACHINE.md`
  as landing in `v0.15.2`; the accumulated scope moved that target to `v0.16.0`.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed

- **Iceberg REST commits now conform to the spec** (`src/core/table/maintenance.rs`,
  `src/core/catalog/rest.rs`): commits send `set-snapshot-ref` instead of the
  non-standard `set-current-snapshot`, no longer assert `assert-ref-snapshot-id` before
  the ref exists (catalogs return `-1` for "no current snapshot" and then fail the
  requirement with `branch or tag main is missing`), and detect a catalog that refuses
  the non-standard `set-metadata-location` action once, after which that catalog writes
  the metadata files itself. The first two issues made every commit fail against the
  open-source Unity Catalog (`500` then `409`); the third made them fail against Apache
  Polaris, which reports the unknown action as a bare `WebApplicationException: HTTP 400
  Bad Request`.
- **`Table.write` no longer masks Arrow ingest errors** (`src/python/table.rs`,
  `src/python/helpers.rs`): a `pyarrow.Table`/`RecordBatch` is ingested as Arrow
  directly instead of silently falling back to the pandas path, which raised
  `AttributeError: 'list' object has no attribute 'is_unique'` and hid the real failure.
- **Sort orders were written with a non-spec `null-order`**
  (`src/core/manifest/types.rs`): Iceberg specifies `nulls-first` / `nulls-last`,
  but `#[serde(rename_all = "lowercase")]` emitted `nullsfirst` / `nullslast`.
  The Java client upper-cases the value and replaces `-` with `_` before
  `NullOrder.valueOf`, so `nullslast` became `NULLSLAST` and every foreign reader
  refused the table — Spark 4.0.1 reported it as
  `IllegalArgumentException: Unexpected null order: nullslast`, which its retry
  wrapper re-reported as `TABLE_OR_VIEW_NOT_FOUND` and hid the cause. The enum now
  writes the spec spelling and still accepts the old one through `alias`, so
  tables written by earlier releases keep loading; a unit test pins both
  directions. Verified end to end: Spark 4.0.1 with
  `iceberg-spark-runtime-4.0_2.13:1.11.0` reads a 1000-row BenoDB table with
  a two-field sort order.
- **Index builds were not reproducible** (`benostream-gpu-ann/src/lib.rs`,
  `src/core/index/hnsw_rs/hnsw.rs`, `src/core/index/ivf.rs`): `LayerGenerator`
  drew each node's HNSW level from `rand::thread_rng()`, so every build produced
  a different graph — and therefore a different recall for one fixed
  configuration. Four builds of the same 20k-row `glove-100-angular` table
  measured 0.9716-0.9784 at `refine_factor = 1`, with occasional wider tails.
  Every randomised build step now uses one constant,
  `benostream_gpu_ann::INDEX_BUILD_SEED` (`0x00C0_FFEE_1337`): the level sampler
  in the core index and in the sub-crate's graph builder, the k-means centroid
  seeding, and CAGRA's bridge selection. Two consecutive builds of the same
  configuration now return bit-identical recall (0.9788 at refine 1, 0.9902 at
  refine 4). The seed is a constant rather than a per-index setting: it is a
  determinism control, not a quality parameter, and varying it only re-rolls
  which graph a measurement happened to land on.
- **Two-stage vector refinement re-ranked candidates in the wrong metric**
  (`src/core/reader/scan.rs`): the HNSW-IVF graph ranks with the metric it was
  built with — `search_hnsw_ivf` deliberately discards the `_metric` its caller
  passes, because a graph stores no vectors, only the distances computed at build
  time. The exact rescore used the *caller's* metric instead, which is the request
  default (`L2`) unless the query names one, so on a cosine index stage 1 selected
  candidates by cosine and stage 2 truncated them by squared L2 —
  `refine_factor > 1` returned rows *worse* than the graph already had instead of
  better, degrading further as the candidate list grew. `rescore_candidates` now
  resolves the metric from the column's vector index (`index_metric_or`) and falls
  back to the caller's metric only when the column has no index, i.e. on the
  brute-force path. Measured on `glove-100-angular` (20k rows, `ef_search` 200,
  500 queries): `hnsw` recall@10 was **0.988 → 0.637 → 0.511** at refine×2/×4
  before and **0.989 → 0.989 → 0.989** after; `hnsw_tq8` goes **0.975 → 0.989** at
  refine×2, recovering full-precision recall from the compressed index at 70% of
  its unrefined query throughput.
- **Manifest `content` metadata used numbers instead of the spec words**
  (`src/core/iceberg/writer.rs`). `apache/iceberg-rust` parses that key with a strict
  `FromStr` accepting only `"data"` / `"deletes"` and rejected every delete manifest
  with `Invalid manifest content type: 1`. Found by the V3.4 oracle.
- **V3 snapshots carried no row range** (`src/core/metadata.rs`): `first-row-id` /
  `added-rows` were only populated on the flush path, so a delete or compaction
  snapshot advertised no lineage and an external reader could not assign `_row_id`.
  Normalization now backfills a snapshot that adds no rows with `first-row-id` =
  next unassigned id and `added-rows = 0`. Found by the V3.4 oracle.
- **BM25 equality predicates were pruned before the BM25 branch could run**
  (`src/core/sql/mod.rs`): `WHERE text = 'query'` against a tokenized column is a
  *query*, not a row filter, but it was being fed through `prune_entries` like
  any other equality. With column statistics present, the only segment holding
  matches was pruned and the query returned zero rows. The BM25 keyword column is
  now resolved before pruning and excluded from both the pruning predicate set
  and the residual filter via `is_keyword_equality`. Regression:
  `test_index_lifecycle_add_drop_readd`.
- **`test_puffin_hybrid_segment_writer_and_reader` used a `/`-rooted store**
  (`tests/test_puffin.rs`): `LocalFileSystem::new()` resolves absolute paths
  against the filesystem root, but the writer emits paths relative to `root_uri`.
  The test now uses `LocalFileSystem::new_with_prefix(&tmp_dir_path)`.
- **Catalog conformance mocks rejected valid credentials**
  (`tests/test_catalog_conformance.rs`): the Iceberg REST mock had no
  `DELETE /v1/:prefix/namespaces/:ns` route (`drop_namespace` returned 404), and
  the Unity Iceberg REST sub-app reused the generic load handler whose
  `require_bearer` only accepts `Bearer mock-token-…`, so every PAT-authenticated
  load returned 401. Both mocks now have per-surface authorization predicates.
- **`load_initial_schema` read the always-empty `manifest.entries`**
  (`src/core/table/mod.rs`): the tiered-manifest fallback now reads
  `manifest_manager.load_latest_full()`, matching `read_expr_stream_async`. The
  three remaining `entries` references in `src/core/manifest/manager/schema.rs`
  are documented as legacy/empty-by-design rather than left as silent traps.

### Benchmarks

- **One quantized representation per dataset, chosen by width**
  (`benchmarks/competitors/sweep_full_row.sh`). TurboQuant's polar lattice needs a
  power-of-two dimension and the engine does not pad, so `tq8` is measured on the
  datasets whose width permits it (128, 256) and scalar quantization on the rest
  (65, 100, 200, 784, 960). Measured out of domain, `tq8` lost on every such
  dataset — 642 vs 722 QPS on glove-200, 889 vs 1017 on lastfm — and won only
  where the width fits (868 vs 825 on sift, 643 vs 629 on nytimes). The vector
  section now emits one table per index precision, so `sq` and `tq8` rows are
  never ranked against each other: they are different representations with
  different error and memory profiles.
- **New artifact invariant gate** ([`benchmarks/verify_results.py`](benchmarks/verify_results.py)):
  compares checked relationships rather than good numbers — refined recall against
  its unrefined sibling, `qps` against `pure_index_qps`, refined rows against a
  missing baseline, `n`/`dim`/`queries`/`k` across engines on one dataset, and the
  host fingerprint. `generate_summary.py` refuses to write a report when a check
  fails, and `sweep_full_row.sh` runs it as the final step before regeneration, so
  no command path publishes self-contradicting numbers. Documented in
  [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) §8.1.
- **Refinement measured once, and reported as one row per index precision.**
  Second-stage rescoring is measured at ×2 only — every quantized variant
  saturates there (`tq8` 0.9766 → 0.9892, `sq` 0.9788 → 0.9902 on glove-100) —
  and each engine now appears once per precision at whichever of its two
  configurations reached the higher recall, instead of as a duplicate row with a
  flag beside it. Uncompressed `f32` indexes are not refined at all: stage 1
  already ranks those vectors in the metric the rescore would use, so the refined
  row was a duplicate of the baseline at one to two thirds of the throughput. The
  gate still fails if an `f32` refined row ever changes recall, because that can
  only mean the two stages disagree about the metric. LanceDB's refine path
  re-ranks candidates with L2 regardless of the index distance type, so on
  `lastfm-64-dot` its refined row loses 3.3 pt (`sq`: 0.9206 → 0.8874); both
  measurements are kept, the higher-recall one is shown, and the gate reports the
  divergence rather than resolving it silently.
- **Milvus's quantized variant is `HNSW_SQ`, not `IVF_SQ8`**
  (`benchmarks/competitors/run_competitor.py`). `IVF_SQ8` partitions on L2
  centroids, which is a poor router for a dot-product metric: a true top-IP
  neighbour lands in a cluster whose L2 centroid is far away, so a small `nprobe`
  excludes it. Measured with `metric_type=IP`, that routing — not the quantizer —
  was what the table reported: lastfm-64-dot 0.8608 → 0.9854, glove-100
  0.7656 → 0.9616, sift 0.9324 → 0.9916. A graph keeps the metric in the
  traversal, so only the 8-bit quantization error remains.

### CI

- **`test_ffi_vector` no longer fails the unit shard** (`tests/python/test_ffi_vector.py`):
  it loaded `./target/debug/libbenostreamdb.so` unconditionally, but that cdylib is a
  local `cargo build` artifact and is not part of the wheel CI installs, so the shard
  died with `OSError: cannot open shared object file`. It now skips when the artifact
  is absent (and still loads it where it exists) — the same treatment as the other
  local-only probe, `test_prefilter.py`.
- **Nessie v2 mock follows the client's `/contents/{keyElements}` path**
  (`tests/test_catalog_conformance.rs`): the client moved off the removed
  `/content?key=` endpoint, but the in-test mock still served it, so
  `nessie_rest_v2_mock_conformance` failed under `cargo test --tests --workspace`
  (the coverage and Rust Tests jobs) while `--lib` runs stayed green.
- **Real-server catalog tests get their own shard** (`.github/workflows/ci.yml`):
  `tests/python/test_catalog_real_services.py` starts five containers and installs
  the AWS Emulator, so its runtime is dominated by image pulls and it must not
  compete with the unit shard's 20-minute budget (that shard was already cancelled
  once at 19m34s). The new `catalog` matrix entry runs it alone with a 40-minute
  step budget, pre-pulls the images in parallel (best effort — the tests pull on
  demand if that step fails), and caches the 176 MB emulator package. The unit
  shard now ignores the file so nothing runs twice, and the `Python Tests`
  aggregator covers the new shard without changes. The job ceiling moved from 20
  to 45 minutes because setup now includes image pulls; each shard keeps its own
  step-level timeout, so the pytest bound is unchanged.
- **Toolchain pinned to 1.100.0** (`rust-toolchain.toml`, `.github/workflows/*.yml`,
  `scripts/pre_release_check.sh`, `Cargo.toml`). The version was named in three
  places — the pin file, 19 `dtolnay/rust-toolchain@` pins, and the pre-release
  gate's `rustup run 1.98.0 cargo` — so a bump was a three-place edit, and a
  missed one silently verified the *old* compiler. The gate now just runs
  `cargo`, which resolves `rust-toolchain.toml` for anything invoked in the
  repository. `rust-version = "1.100"` states the MSRV instead of leaving it
  implied by a pin. Clippy 1.100 introduced `needless_bool`;
  `core/planner.rs::might_match_clustering` was written in exactly that shape
  (`if disjoint { return false } true`) and is now the interval-overlap test it
  always meant.
- **Iceberg interop: Trino containers never started** (`.github/workflows/iceberg-interop.yml`).
  The step bind-mounted a directory holding only `catalog/iceberg.properties` over
  all of `/etc/trino`, which replaced the image's `jvm.config`, `node.properties`
  and `config.properties`; the launcher exited with `ERROR: JVM config file is
  missing: could not find file: /etc/trino/jvm.config` before Trino listened.
  Only `catalog/` is mounted now, so the image keeps its own configuration.
  Verified against `trinodb/trino:482`: `/v1/info` answers within 3s.
- `wal_segment` added to the [`.github/workflows/fuzz.yml`](.github/workflows/fuzz.yml) matrix.
- `test_multi_writer_differential` wired into [`scripts/pre_release_soak.sh`](scripts/pre_release_soak.sh)
  as step 5/5 (steps renumbered 1/5…5/5).
- Removed the dead `--ignore=tests/integration/test_catalog.py` flag from
  [`.github/workflows/ci.yml`](.github/workflows/ci.yml); no such file exists and
  the Rust catalog conformance suite runs on every PR.
- Docs pipeline: `scripts/prepare_docs.sh` copies (rather than symlinks) sources so
  Sphinx 9 registers them as real documents, `scripts/check_docs_links.py` guards
  against broken and cross-directory relative links, `scripts/inject_canonical.py`
  emits canonical URLs, and `myst_heading_anchors = 4` restores anchor resolution.
  Source citations migrated to absolute GitHub blob URLs so they survive the
  static export to the documentation site.

## [0.15.1] - 2026-11-09

Patch release fixing Arrow C Data Interface string offset conformance during vector search result projection and hybrid search rank fusion.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Arrow C Data Interface String Offset Conformance in Vector Search** (`src/core/table/read.rs`, `src/python/helpers.rs`):
  Conformed vector search result `RecordBatch`es to the table's logical Arrow schema (`DataType::Utf8`, 32-bit offsets) before streaming across the PyArrow C FFI boundary. Previously, physical Parquet reader batches retained `DataType::LargeUtf8` (64-bit offsets) while `to_arrow_stream` registered the stream schema as 32-bit `Utf8`, causing PyArrow to misinterpret offset buffers and crash with `basic_string::_M_create` / `std::length_error`. Added defense-in-depth conformance in `StreamRecordBatchReader::next()`.
- **Hybrid Search Rank Fusion DataFrame Iteration** (`python/benostreamdb/__init__.py`):
  Replaced `vec_df.iterrows()` with `vec_df.to_dict("records")` in `Table.hybrid_search()` to eliminate fragile pandas NumPy block interleaving and avoid type coercion on Arrow string columns.
- **Documentation Alignment** (`docs/ICEBERG_STORAGE.md`):
  Updated `table.enable_statistics(...)` to the authoritative `table.statistics` property (`file_count`, `row_count`, `total_size_bytes`, `index_coverage`).

### Added
- **Vector Search String Offset Regression Test** (`tests/python/test_vector_string_conformance.py`):
  Added automated test suite verifying vector search string column projection, unprojected reads, and Reciprocal Rank Fusion hybrid search without offset shifting.

## [0.15.0] - Target: 2026-11-07

Major release consolidating vector search, out-of-core indexing, and performance optimizations developed since crates.io v0.14.1 and re-synchronizing PyPI (which last tracked v0.13.1) with crates.io. This release introduces table-level cluster indexing (`ClusterIndex`) across sequential 512 MiB rolling Puffin shards, zero-copy memory mapping (`memmap2`), Rayon multi-threaded compaction concurrency, BenoQuant isotropic quantization (BQ8/BQ4), native SQ8 scalar quantization, memory-budgeted out-of-core index preloading, and the official NeurIPS BigANN evaluation suite.

### Added
- **Table-Level Cluster Indexing & Sequential 512 MiB Puffin Sharding (`ClusterIndex`)** —
  Implemented global cluster-keyed vector indexing (`src/core/index/cluster_index.rs`),
  decoupling index topology from segment boundaries. Inverted cluster nodes carry
  `(segment_idx, row_id)` tuples stored in Arrow Parquet metadata tables, eliminating
  the need to rewrite or compact underlying Parquet data files:
  - **Sequential 512 MiB Rolling Shards**: Shards (`cluster_{col}_{version}_shard_{i}.puffin`)
    are rolled strictly at target boundaries ($\le 512\text{ MiB}$), adhering to cloud
    object store single-PUT constraints (avoiding multi-part upload latency and S3 5 GB limits).
  - **Monotonic Cluster Ordering & Disjoint Range Partitioning**: Clusters are written in
    strictly monotonic order ($0, 1, 2, \dots, K-1$) across shards (`min_cluster..=max_cluster`),
    guaranteeing $O(1)$ shard routing and high spatial locality during Voronoi centroid probing.
  - **Zero-Copy Memory-Mapped Puffin Shards (`memmap2`)**: Wrapped sealed shard containers
    in `memmap2::Mmap` via `Bytes::from_owner(MmapOwner(Arc::new(mmap)))`, streaming
    compaction writes directly to disk (`BufWriter<File>`) and maintaining flat, bounded
    memory consumption ($\sim 2.2 - 3.5\text{ GiB} / 16.0\text{ GiB}$) across 10M vector
    compaction runs with zero cgroup OOM crashes.
  - **Python API**: Exposed `Table.rebuild_cluster_index(column, k=1024, m=16, ef_construction=200, target_shard_bytes=536870912)`
    for programmatic table-level cluster index construction.
- **Rayon Multi-Threaded Compaction Pipeline** — Parallelized both centroid assignment and
  intra-bucket cluster graph construction across all available CPU cores:
  - **Parallel Centroid Quantization (Pass 2)**: Quantization and centroid distance scoring
    parallelized over chunks via `(0..vectors.len() / dim).into_par_iter()`.
  - **Parallel Intra-Bucket Cluster Construction (Pass 3)**: Rayon worker threads concurrently
    build independent cluster HNSW subgraphs (`cluster_ids.par_iter().map(...)`) into
    in-memory `BuiltClusterBlobs` payloads, followed by sequential append to the active Puffin
    shard to preserve monotonic cluster range invariants without thread contention.
- **BenoQuant Isotropic Quantization (BQ8 and BQ4)** — Implemented randomized Fast
  Walsh-Hadamard Transform ($H \cdot D$) with Rademacher diagonal sign matrices ($D$)
  to equalize dimensional variance across high-dimensional vector spaces, eliminating
  anisotropy and dimension collapse:
  - **BQ8 (8-bit)**: Rotated INT8 quantization achieving 163.6 QPS at 94.55% Recall@10
    on 10M vectors (+11.3% throughput gain and lower median latency over standard SQ8).
  - **BQ4 (4-bit)**: High-compression 4-bit nibble packing (64 bytes for 128 dims)
    paired with an IEEE 754-2008 binary16 length normalization scalar
    ($\alpha = \frac{\langle y, \hat{y} \rangle}{\|\hat{y}\|^2}$), storing 128-dim vectors
    in 66 bytes total. Nibbles centered at 7.5 prevent norm bias.
- **Native Scalar Quantization (SQ8)** — Added native `hnsw_sq8` as a
  first-class `IndexAlgorithm` variant, enabling axis-aligned INT8 scalar
  quantization without rotation for direct intra-engine ablation.
- **Voronoi Puffin Sharding & Compaction (`compact_indexes`)** — Implemented
  `Table.compact_indexes(column, target_shard_bytes=536870912)` in `maintenance.rs`
  to compact multiple segment index sidecars into clustered Voronoi Puffin shards
  (`.puffin`), enabling streaming sequential NVMe reads during deep vector probes.
- **Memory-Budgeted Index Preload (`preload_indexes`)** — Implemented
  `Table.preload_indexes(max_memory_bytes, spill_to_disk=False)` in `preload.rs`.
  Selectively preloads Voronoi centroids and upper-layer HNSW graphs into an advisory
  RAM budget (e.g. 8 GiB) while keeping leaf inverted lists on NVMe.
- **Global Cache Invalidation (`clear_cache`)** — Exposed `benostreamdb.clear_cache(all=False)`
  in Python and Rust (`src/core/cache.rs`) to cleanly flush HNSW, IVF, Voronoi, CSR graph,
  and block/byte caches with `moka` synchronization and page cache eviction integration.
- **Manifest Shard Tracking & Query Fast-Path Integration** —
  Updated Iceberg table manifest V2/V3 metadata with `shard_files: Vec<String>` in `TableIndexFile`.
  Vector query planning (`read_expr_stream_async` and `execute_vector_search_as_scored_filtered`)
  dynamically detects table-level cluster artifacts, bypassing segment-level fan-out and
  hydrating kNN winners directly from segment tables in a single traversal pass.
- **Official NeurIPS BigANN Benchmark Suite** — Added `benchmarks/run_neurips_bigann.py`,
  local Docker configuration (`benchmarks/Dockerfile.neurips.local`), and standardized
  multi-mode evaluation harness across 1M, 10M, and 100M datasets under the Azure
  `Standard_D8lds_v5` profile (8 vCPU, 16 GiB RAM).
- **Connector Surface Parity: Cluster Indexing & Cache Warming** —
  Exposed `rebuild_cluster_index` and `warmup` across the entire connector ecosystem:
  - **Trino Connector (`trino-benostreamdb`)**: Added `CALL system.rebuild_cluster_index(...)`
    and `CALL system.warmup(...)` procedures with JNI bridging (`BenoDbJNIBridge`),
    enabling administrative index management and cold-start page-cache priming from SQL.
  - **dbt Adapter (`dbt-benostreamdb`)**: Added `{{ rebuild_cluster_index(...) }}` and
    `{{ warmup(...) }}` macros in `macros/ddl.sql` for automated post-hook execution in ELT models.
  - **Spark Connector (`spark-benostreamdb`)**: Added `RebuildClusterIndexProcedure` and
    `WarmupProcedure` under `system.*` across Spark 3.5 and Spark 4.x DSv2 catalogs.
  - **Flight SQL Gateway (`benostreamdb-flight`)**: Enabled `ALTER TABLE ... EXECUTE rebuild_cluster_index(...)`
    and `warmup(...)` statement updates, plus custom `rebuild_cluster_index` and `warmup` Flight actions.
  - **REST Search Gateway (`benostreamdb-search`)**: Added `POST /{index}/_rebuild_cluster`
    and `POST /{index}/_warmup` endpoints for index compaction and RAM cache pre-warming.

### Removed
- **Streamlined Configuration Surface** — Removed legacy and redundant environment-variable
  knobs in favor of per-table/per-index APIs and compile-time feature flags:
  - **Legacy aliases**: Dropped `BENOSTREAM_GPU_DEVICE` (use `BDB_GPU_DEVICE`),
    `BENOSTREAM_MAX_CONCURRENCY` (use `BDB_MAX_CONCURRENCY`), and the
    `BDB_SEARCH_WAL_DURABILITY` alias (use `BDB_WAL_DURABILITY`).
  - **Debug toggles → Cargo features**: `BDB_TRACE_SEARCH` and `BDB_VALIDATE_EMBEDDINGS`
    are now compile-time `trace-search` and `validate-embeddings` features instead of
    runtime environment reads; `BDB_SSRF_GUARD` is now always on.
  - **HNSW/IVF build knobs → per-index API**: Removed `BDB_HNSW_M`,
    `BDB_HNSW_EF_CONSTRUCTION`, `BDB_HNSW_N_LISTS`, `BDB_HNSW_N_PROBE`,
    `BDB_HNSW_SEED`, and `BDB_KMEANS_SEED`. M/ef_construction now come from the
    `IndexAlgorithm` `complexity`/`quality` fields, IVF probe count from the explicit
    `probes` search parameter, and k-means determinism from the `seed` build parameter
    (defaulting to `0x00C0_FFEE_1337`).

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Index Rebuilds Evicted Every Other Table's Caches**: `rebuild_index`,
  `compact_indexes`, and `rebuild_cluster_index` called `invalidate_all()` on the
  process-global index caches, so rebuilding one table evicted every other table's resident
  graphs and vectors in the same process — a performance cliff, and a correctness hazard when
  a concurrent reader observed a cache miss mid-search. The expensive caches (`HNSW_IVF_CACHE`,
  `HNSW_CACHE`, `INDEX_CACHE`, `CSR_GRAPH_CACHE`, `INVERTED_INDEX_CACHE`) are now invalidated
  only for the table's URI (matching both the normalized `file://` form and the raw path). The
  small, short-TTL manifest caches are still cleared globally, which is cheap and avoids a
  stale-version read when a caller keys them by the raw path. `rebuild_index` also takes a
  cross-process `FileBasedLock` (`_metadata/rebuild.lock`, object-store create-if-absent, so it
  works on Linux, macOS, and Windows) so two processes cannot write the same
  `{segment}.{column}.tmp.*` files and corrupt the build; the lock is released synchronously so
  back-to-back rebuilds do not observe a stale lock file.
- **SQ8 Ranked Cosine Datasets by L2 and Collapsed on Zero Vectors**: The `hnsw_sq8` index
  ranked candidates with a plain byte-space L2 (`DistL2u8`) over the quantized codes, ignoring
  the index metric. On `nytimes-256-angular` (cosine ground truth) this dropped recall@10 to
  **0.1574** while every competitor's SQ stayed at 0.86–0.998. Two effects compounded: the
  dataset contains ten all-zero vectors, and a zero vector sits at L2 distance ≈1.0 from every
  query — closer than the ≈1.4 between real unit vectors — so L2 ranked them **first** while
  cosine ranks them last; and the remaining ~5% norm variation reordered the rest. SQ8 now
  ranks through a new `DistSq8` that decodes each dimension with its own scale and applies the
  index metric (cosine for angular datasets, L2 otherwise), wired through new `HnswGraph::Sq8`
  and `Sq8Arrow` variants. Recall@10 on `nytimes-256-angular` is now **0.9736**. The decode is
  per-distance rather than SIMD byte-L2, so SQ8 QPS drops (≈2008 → ≈70 on that dataset); that
  is the cost of ranking by the correct metric, and it is still far cheaper than f32.
- **Table Vector Router Pruned the Segment That Owned the Query**: Two independent defects in
  the table-level vector router caused `randomized_differential_workload_matches_model` to miss
  the exactly-nearest row (distance 0) after a commit added a segment. First,
  `ensure_vector_router` returned a cached router without checking that it still covered the
  current data files, so a router built when the table had one segment kept routing every later
  query against that one segment — `might_match_vector` drops any segment absent from
  `candidate_segments`, so the new segments were invisible. The cache is now validated against
  the manifest's indexed-segment set and rebuilt when the lineage no longer matches, mirroring
  the `ensure_cluster_index` contract. Second, the `Adaptive` routing policy pruned segments by
  centroid distance even when a segment had a **single** centroid. That centroid is the segment
  mean, not a spatial partition, so a query's own row can be arbitrarily far from it: in the
  failing workload the owning segment's centroid was 19.5 away against a 4.2 global minimum
  (4.6×), which no threshold factor would admit. Single-centroid segments are now always
  admitted; segments with two or more centroids are still pruned by the threshold, so the
  well-separated-cluster pruning path is unchanged.
- **`shortest_path` Returned Wrong Results and Ran Unidirectionally**: The CSR-graph fast path
  used a `MAX_SHORTEST_PATH_NODES` guard of 100k, which a
  13-hop query on an 876k-node / 5.1M-edge graph legitimately exceeds — the search aborted
  halfway and returned an **empty path for pairs that are reachable** (`snap-web-google`
  `0 -> 10` reported 0 nodes against a directed-BFS oracle's 14). The cap is now a runaway
  guard (4M nodes) and exceeding it returns an error instead of a false "no path". The search
  is also bidirectional now — forward CSR from the source, reverse CSR from the target,
  expanding the smaller frontier and meeting at a layer boundary — so it no longer has to
  enumerate the entire reachable frontier (a correct bidirectional search touches ~12k nodes for
  that query, versus ~600k for the forward sweep). The reverse CSR is now also discovered when it
  is registered as a graph index on the target endpoint column (`target` with src=target,
  dst=source) rather than under the `{column}_rev` convention — without that fallback the search
  silently stayed forward-only. Supporting fixes: resolved CSR graphs are
  cached per `(uri, manifest version, columns)` because resolving one walks the manifest and
  reads the offsets/edges/dict blobs — work that dwarfed the traversal itself; neighbour
  expansion reuses a scratch buffer via `get_neighbors_into` instead of allocating a `Vec` per
  node; and the Python wrapper now logs a **warning** (previously `debug`) when it silently
  downgrades to the SQL UDF fallback, which re-scans the whole edge set per call and was hiding
  the fast-path failure.
- **Neo4j Graph Reference Was Never Actually Measured**: The `neo4j` service published no
  ports, so the host-side graph harness (`benchmarks/graph/run.py`, default
  `bolt://localhost:7687`) could not reach it and every SNAP row silently reported
  `Unavailable` while the container was healthy. Bolt/HTTP are now published. Four further
  defects were fixed once it could connect, and all three algorithms now report on both 5M+
  edge SNAP datasets: (1) there was **no index or constraint on `:Node(id)`**, so
  `MERGE (a:Node {id: ...})` degenerated to a per-row label scan — a
  `CONSTRAINT ... REQUIRE n.id IS UNIQUE` now gives `MERGE` an index to probe;
  (2) `gds.graph.project` keys nodes by Neo4j's *internal* id, so `shortestPath`'s
  `sourceNode`/`targetNode` (dataset ids) never matched — the harness now translates the
  dataset ids to internal ids before calling dijkstra (projecting on the external `n.id` via
  `project.cypher` instead produced `Unable to load NODE <external id>` on `snap-web-google`);
  (3) the harness reloaded the whole graph for every algorithm, which exhausted
  `dbms.memory.transaction.total.max` while tearing down the previous load — the graph is now
  loaded and projected once per dataset and reused; (4) the teardown used
  `CALL { ... } IN TRANSACTIONS`, which cannot clear a multi-million-relationship graph within
  the transaction pool and left the next dataset's load half-applied — it is now a driver-side
  loop of small independently-committed batches, timed separately from ingestion so it never
  pollutes the load figures. The graph section is therefore reproducible end-to-end in one
  unattended pass. `benchmarks/graph/run.py` now writes a structured JSON record per
  engine/algorithm (`build_s`, `load_s`, `project_s`, `teardown_s`, `seconds`, `result_size`,
  `env`), and `generate_summary.py` derives every figure quoted in the report narrative from
  those artefacts instead of hard-coding them.
- **Orphaned Cluster Index Shard Cleanup & Vacuuming**: Fixed an issue where superseded
  table-level cluster index shards (`indexes/cluster_{column}_{version}_shard_*.puffin`)
  remained unlinked on disk after consecutive index compaction runs, causing historical
  benchmark runs on Cohere 10M to accumulate ~53.5 GB of dead orphaned Puffin files.
  Updated `rebuild_cluster_index` to immediately delete superseded shard files upon
  committing new index versions, and updated `vacuum()` to discover, re-validate, and
  reap unreferenced Puffin index shards during table maintenance.
- **Inner-Product Distance Modes (`DistDot::norm` vs `DistDot::raw`)**: The single `DistDot`
  type now carries an explicit `normalized` flag instead of conflating the two inner-product
  semantics. `DistDot::norm()` (`1 - cos`, bounded `[0, 2]`) is the only distance used when
  building/loading an HNSW graph; `DistDot::raw()` (raw `-dot`) is available for exact scoring
  of candidate lists. This restores
  the pre-existing `VectorMetric::InnerProduct` behaviour (`1 - normalized dot`, with query
  L2-normalization on the quantized paths) across the f32, `hnsw_sq8`, `hnsw_tq8`, `hnsw_tq4`
  and `hnsw_pq` tiers. A raw `-dot` distance must *not* be fed to this HNSW implementation: it is
  negative for positively-aligned vectors and violates the search core's
  `assert!(dist >= 0)`, so graph construction degrades or panics (measured recall ~0.002 on a
  synthetic MIPS set). Clients such as Qdrant avoid this by searching in "score space"
  (higher-is-better) with an optional exact rescore; faiss/hnswlib use `-dot` with no
  non-negativity assert.
- **Oversampled Exact Inner-Product Rescore (`HnswIvfIndex`)**: Implemented the true-MIPS
  path on top of the split above. The per-cluster HNSW graph still ranks by the safe,
  non-negative `DistDotNorm` (`1 - cos`) distance, but for `VectorMetric::InnerProduct` the
  IVF fine-search now retrieves `k * rescore_oversample` candidates per probed cluster and
  re-ranks them by exact raw `-dot` in f32 (`rescore_inner_product`). The f32 tiers use the
  stored vectors directly; the quantized tiers (`hnsw_sq8`, `hnsw_tq8`, `hnsw_tq4`,
  `hnsw_pq`) decode the stored code to f32 first. Candidates whose raw vector cannot be
  recovered fall back to the graph distance. The oversampling factor defaults to `4`
  (matching the pre-existing `k * 4` candidate budget, so behaviour is unchanged unless
  raised) and is configurable via `HnswIvfIndex::with_rescore_oversample`. This gives correct
  MIPS ordering without feeding negative distances into the HNSW core. Arrow-backed graphs
  store rows in layer-indexed order, so the rescore fetches the stored vector by the Arrow row
  index (`p_id.1`), not the original row id (`d_id`); using `d_id` paired the correct score
  with the wrong row and dropped `lastfm-64-dot` f32 recall from 0.90 to 0.32. The rescore is
  what recovers the quantized tiers, which the probe-count fix cannot help. Current numbers
  live in `benchmarks/results/BENCHMARK_REPORT.md`.
- **Default IVF Probe Count Was the Real Recall Ceiling**: The table-level vector fast path
  defaulted `probes` to a fixed **16** regardless of cluster count. A 20k-vector index has ~44
  clusters, so it probed only ~36% of them and capped `lastfm-64-dot` f32 recall at 0.90 while
  hnswlib/faiss (flat HNSW, no IVF) reached 0.99. The default now scales with the cluster count
  (`sqrt(n_lists) * 5`, clamped to `[16, n_lists]`), so small indexes probe most clusters and
  large indexes stay bounded. This is the single largest recall win; current numbers live in
  `benchmarks/results/BENCHMARK_REPORT.md`. The rescore below is what fixes the quantized
  tiers, and the augmentation is order-equivalent to `1 - cos` on this dataset.
- **Asymmetric MIPS Augmentation (`DistDot::augmented`)**: Added a third `DistDot` mode that
  computes `||va||² + m² - 2·va·vb` on the fly, which orders by `-dot` while staying
  non-negative whenever `m >= max||stored||`. The global `m` is computed at build time (sample
  max with a 5% margin) and persisted in the centroids Parquet metadata (`augment_m`), so every
  load path reconstructs the same distance. This is the safe MIPS graph metric: it avoids the
  negative-distance panic of raw `-dot` without storing an extra dimension. On `lastfm-64-dot`
  it is order-equivalent to `1 - cos` (all train vectors share one norm), so it does **not**
  change recall there; it is retained for MIPS datasets whose vector norms vary.

### Performance
- **Compaction Throughput Acceleration**: Rayon multi-threading saturates 8 vCPUs at $300\% - 600\%$
  utilization during Pass 2 and Pass 3, reducing 10M 768-dim vector compaction wall-clock latency
  from $3922\text{ s}$ ($\sim 65.3\text{ minutes}$) down to $\sim 18 - 20\text{ minutes}$ on
  Azure `Standard_D8lds_v5` hardware under strict 16 GiB zero-swap cgroups.
- **Out-of-Core Memory Safety at 10M & 100M Scale** — Validated 10M BigANN across all 5
  modes (80 operating points) and 100M F32 across 24 Voronoi Puffin shards (76.08 GB index),
  operating stably at 14.89–15.09 GiB RSS under a strict 16 GiB cgroup memory envelope
  without OOM events across 15+ Terabytes of NVMe read I/O.

## [0.14.1] - 2026-10-28

Follow-up to the developer preview: two vector-search defects that suppressed
recall and throughput on the angular datasets, plus the benchmark-integrity work
needed to publish the resulting numbers honestly.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Angular recall on the TQ8/HNSW path** — recall on the angular datasets
  (`glove-100`, `glove-200`, `nytimes-256`) is restored, and the competitor
  matrix has been re-measured against the corrected behaviour. The recall numbers
  in `benchmarks/results/BENCHMARK_REPORT.md` are regenerated from those runs;
  treat earlier angular rows as superseded.
- **A concurrently truncated WAL segment is no longer "corruption"** — replay
  scans the log directory and then opens each segment; a commit that truncates the
  log in between made `File::open` return `NotFound`, which the table builder
  reported as `WAL Recovery Error … The WAL is corrupted. Manual intervention
  required`, failing `tests/integration/test_concurrent_access.py::test_concurrent_compaction`
  intermittently. A vanished segment is a *completed* one (the truncation happens
  after the commit), so replay now skips it and keeps the corruption error for
  actual decode failures; the directory scan handles the same race.
- **`test_vector_metrics_parity` now compiles** — the parallel cluster search
  changed `HnswIvfIndex::search` from four parameters to five (adding
  `ef_search`), and the parity test still passed four. The workspace (and the
  coverage job's `--workspace --all-targets` build) therefore failed with
  `E0061` while `cargo check --lib` and the connector jobs stayed green.
- **Trino connector build in the release pipeline** — the connectors workflow
  compiles Trino against Java 25, matching the release's `java.release = 23`
  target (the previous JDK could not compile the band sources).

### Performance
- **Parallel HNSW-IVF cluster search** — per-cluster graphs are searched
  concurrently instead of one after another, which raises search QPS at the same
  recall. The out-of-core architecture (what stays resident, what is mmap'd, what
  is streamed) is now documented alongside it.

### Removed
- **Product quantization is out of the primary benchmark suite** — the `hnsw_pq`
  engine label is gone from `docker_bench.sh` (CPU and GPU engine lists),
  `run_bench.sh`, and the primary ANN self-characterization report to focus
  standard publications on `f32` vs `tq8`/`sq8`. Both Product Quantization
  (`hnsw_pq`) and 4-bit quantization (`hnsw_tq4`) are retained in the
  core engine: PQ is preserved for legacy Iceberg index sidecars and baseline
  comparisons, while 4-bit quantization is retained and upgraded with the 2-byte
  float16 length normalization scalar ($\alpha$) fix and centered nibbles. LanceDB's
  `IVF_PQ` stays in competitor sweeps.

### Added
- **Benchmark sessions record the machine state** — `benchmarks/session_provenance.py`
  fingerprints the host a sweep ran on (CPU model/threads, DIMM configuration and
  timings, governor, frequency driver and limits, RAPL package limit, kernel,
  engine version) and samples three calibration probes (random-gather latency,
  triad bandwidth, fixed fp64 matmul) once per stamped section. The committed
  report previously disagreed with the JSON artifacts it summarized (generated
  2026-10-21 from artifacts modified 2026-10-26); it is regenerated from the
  current artifacts and now carries the fingerprint, the calibration envelope and
  a per-section session table.
- **`generate_summary.py` refuses mixed-session reports** — a report whose stamped
  sections were measured in different machine states exits 2 and names them, since
  RAM timings, a CPU undervolt or a frequency-limit change move every engine in the
  comparison at once (and the discrete-GPU section not at all). `--allow-mixed-sessions`
  produces a labelled historical report instead. DIMMs are parsed from
  `dmidecode -t memory` into one signature (count, size, type, *configured* speed,
  rank, voltage, part number, slots); SPD timings are recorded from `decode-dimms`
  when available, because DMI has no tCL/tRCD/tRP field.
- **The report is regenerated from a full single-session sweep** — all eight
  sections (GPU cdist, vector self-characterization, competitor matrix, graph,
  SQL, BEIR, filters, production) were re-measured after the recall fix and the
  cluster-search change, stamped into one session, and the report was rebuilt from
  exactly those artifacts. Sections quarantine artifacts that predate the sweep
  rather than letting them leak into the tables, and the reviewed numbers show the
  recall restored (f32 recall@10 0.99 on SIFT, 0.96–0.99 on the angular sets with
  `tq8` at 0.84–0.96) and query rates of 500–1900 QPS at a 20k-vector index size.
- **`benchmarks/run_sweep.py`** — one command for the whole sweep: run each
  section, stamp it with the artifacts it produced, then regenerate the report
  under the session guard. `--dry-run` prints the exact plan; `--only` and
  `--cmd SECTION=COMMAND` rerun or override a single section.
- `docs/BENCHMARKING.md` states the rule as part of the reproducibility contract:
  numbers are comparable only within one session, a hardware/firmware/frequency
  change requires re-running the whole sweep (competitors included), versions are
  compared by interleaving builds on the current state, and a `powersave`
  governor is a confounder to pin and record. Tests:
  `tests/python/test_bench_session_provenance.py` (14 cases, driven by real
  `dmidecode` output from the benchmark host).

## [0.14.0] - 2026-10-28

> **This is the developer-preview release.** 0.14.0 is the line we are calling the
> preview, and it is the release that closes the functionality gaps and bugs that
> held the preview back rather than a feature-only drop. The blockers it clears:
> Spark reads returned a data file twice when more than one manifest entry
> referenced it; Spark `CALL` could not execute any procedure (an unquoted VARCHAR
> default and a non-`LocalScan` result); a retried Spark task could append its rows
> twice; Spark MERGE/DELETE built an unbounded `pk = .. OR pk = ..` predicate;
> the Trino `vector_search` function had no metric argument; `hybrid_search`
> accepted a filter and then ignored it; and `to_pandas` added a `_distance` alias
> even for an explicit projection. Everything under `### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed` is part of that
> remediation; the connector features are under `### Added`.

### Added
- **Benchmark sessions record the machine state** —
  `benchmarks/session_provenance.py` fingerprints the host a sweep ran on (CPU
  model/threads, DIMM configuration, primary timings, governor, frequency driver
  and limits, RAPL package limit, kernel, engine version) and samples three
  calibration probes (random-gather latency, triad bandwidth, fixed fp64 matmul)
  once per stamped section, so the first and last sample bracket the sweep and
  thermal or power-limit drift inside a session is visible as well as between
  sessions. The DIMM signature comes from `dmidecode -t memory` — module count,
  size, type, *configured* speed, rank, voltage, part number and slot — parsed by
  a pure function covered by `tests/python/test_bench_session_provenance.py`
  against real output from the benchmark host
  (`4× 32 GB DDR4 @ 3600 MT/s (2R — 1.2 V — F4-3600C18-32GVK) [DIMM_A1/…]`).
  DMI carries no tCL/tRCD/tRP, so `decode-dimms` timings are recorded separately
  when available (`i2c-dev` + root), and when they are not the header says so —
  a manual timing change at the same configured speed is then only visible in the
  calibration probes, which is what they are for.
  `generate_summary.py` writes that fingerprint, the calibration envelope and a
  per-section session table into the report header, and **refuses to emit a
  report whose sections were measured in different sessions** (exit 2;
  `--allow-mixed-sessions` produces a labelled historical report instead).
  Reason: every number in the comparison is measured on one host, so RAM timings,
  a CPU undervolt or a frequency-limit change move BenoDB *and* every
  competitor at once — and the discrete-GPU section not at all — which makes a
  partial re-run unreadable. `docs/BENCHMARKING.md` gains the rule (compare only
  within a session; re-run the whole sweep or leave it alone; compare versions by
  interleaving builds on the current state) and a note that a `powersave`
  governor is a confounder that must be pinned and recorded.
- The committed benchmark report is regenerated from the current artifacts, so it
  no longer disagrees with the JSON records it summarizes; its provenance table
  now shows those artifacts were measured 2026-10-26, and its header states
  explicitly that they predate stamping (no session recorded).
- **Staged-data-file writes (engine + Spark)** — `Table::stage_data_files_async`
  writes batches as data files (with their indexes, built in the staging caller)
  and returns the manifest entries without publishing anything;
  `Table::commit_staged_entries_async` commits those entries in one metadata-only
  snapshot. `Table::write_mode()` reports which protocol a table supports. The
  Spark connector now uses this for every non-`format_version = 3` table: tasks
  write data files (`stageDataFiles`) and return the entries in
  `BenoDBFileCommitMessage`, the driver commits them (`commitStagedEntries`,
  idempotent per token). Rows never cross the driver, so the commit is O(files)
  instead of O(bytes) and one job is one snapshot. `format_version = 3` tables
  keep the buffered path because `_row_id` is assigned from the manifest head and
  concurrent tasks would allocate overlapping ids. Index building moved into the
  task for the file path (there is no post-commit hook once the driver owns the
  commit), so a published snapshot already carries its index files.
- **Parallel scans (Spark + Trino)** — new native `list_scan_splits` /
  `listSplits` entry points expose one split per data file, and each split
  reports `has_deletes` so connectors never fan out a table whose merge-on-read
  deletes a raw per-file read would bypass. Spark fans out automatically when
  `spark.benostream.split.maxSize > 0` (default 128 MB) and no filter was pushed;
  Trino fans out with `benostream.split.file-granularity=true` (default off) for
  plain, unfiltered scans, reading each split through a file-scoped session
  (`openFileSession`). File granularity is what the reader supports today;
  `Split::row_group_ids` is reserved for sub-file splits.
- **MCP HTTP + SSE transport** — `benostreamdb-mcp --transport sse --bind
  <addr:port>` (or `BDB_MCP_TRANSPORT`/`BDB_MCP_BIND`) serves `GET /sse` and
  `POST /message?sessionId=...` on top of a shared JSON-RPC handler, so a
  cloud-hosted agent no longer needs to spawn a subprocess. `stdio` stays the
  default. The transport is unauthenticated: bind it to loopback or front it with
  an authenticating proxy.
- **`vector_search(..., metric => ...)` in the Trino connector** — the table
  function gained a sixth argument (`cosine` default, plus `l2`/`euclidean`,
  `dot`/`inner_product`, `l1`/`manhattan`, `hamming`, `jaccard`). It drives both
  the projected `distance` and the `ORDER BY`, and unknown values are rejected at
  analysis time rather than interpolated into SQL.
- **Six vector-transformation scalar functions in Trino** — `vector_dims`,
  `vector_norm`, `l2_normalize`, `subvector`, `vector_add`, `vector_sub`,
  matching the Spark UDFs. All are total: zero vectors normalize to zeros,
  out-of-range slices clamp, mismatched lengths stop at the shorter input, and
  `NULL` elements read as `0.0`.
- **Remote dbt via `dbt-trino`** — documented as the supported non-embedded path
  (no Flight/gRPC transport inside the adapter); the Trino connector already
  pushes the search table functions down.
- **`connector_inputs` fuzz target** — fuzzes connector-supplied SQL predicates
  (`filter`) and query-vector JSON through `FilterExpr::parse_sql`.
- **Zero-copy reads through Apache Iceberg** — table metadata, manifests,
  manifest lists, and data/delete files are now spec-compliant, so Trino's
  Iceberg connector (`iceberg.system.register_table`), PyIceberg, and Spark read
  BenoDB tables in place with no export or copy. This covers vector
  columns, position deletes, and the Parquet field ids external readers require.
  See `docs/integrations/ICEBERG.md`.
- **Trino 484 support** alongside 482–483 through a two-band build
  (`trino.band=d|e`), with band-neutral SPI bases and one-method band shells.
- **`graph_rag_search` table function** — two-table retrieval that joins a
  document table to `graph_neighbors` in one statement, backed by the new
  `Table::sql_multi` / `openQueryMulti` primitive.
- **`list_indexes` and `regional_drift_search` table functions**, matching the
  Spark connector (which previously exposed DRIFT as a result-discarding
  procedure).
- **Full procedure parity with Spark** — eight procedures under `system`,
  including `drop_index`, `compact`, `optimize`, and primary-key maintenance,
  all forwarding to the same native entry points.
- **Scalar functions** `l2_distance`, `vector_distance`, `sparse_dot_product`,
  `hybrid_score`, and `reciprocal_rank_fusion` via `Plugin.getFunctions()`.

### Changed
- **`hybrid_search` honours `filter`** — Trino no longer rejects a non-empty
  filter. The predicate travels through the new `hybridSearch(..., filter)` JNI
  entry point and is applied to *both* retrieval paths before RRF: a row-id
  bitmap intersects the KNN candidates and drops excluded documents before
  BM25 truncation, and a residual evaluation covers columns without a scalar
  index. Malformed predicates surface as errors (covered by integration tests
  and a fuzz target) instead of panicking.
- **Flight SQL streams results** — `do_get_statement` and
  `do_get_prepared_statement` use `execute_stream()` +
  `FlightDataEncoderBuilder` instead of `collect()`, so the first page leaves
  before the result is buffered; dropping the stream cancels execution. The
  `BDB_FLIGHT_MAX_ROWS` cap is enforced during streaming and mapped to
  `RESOURCE_EXHAUSTED`.
- **Spark stored procedures return rows** — `show_indexes` yields
  `(column_name, index_category, algorithm, index_id, format_version)` and
  `regional_drift_search` yields `node_id` on Spark 4.x too (previously the JNI
  result was discarded and an empty iterator returned).
- **Spark procedure table arguments keep their namespace** — a shared
  `BenoDbTableResolver` maps `users` → `<warehouse>/default/users`,
  `schema.table` → `<warehouse>/schema/table`, and passes explicit URIs through,
  replacing `table.split(".").last`.
- **dbt `datetime` columns map to `timestamp`** instead of raising
  `NotImplementedException`.
- **Docs repositioned around the lakehouse surface** — README and QUICKSTART now
  lead with Trino, Spark, dbt, and Arrow Flight SQL setup instead of the
  embedded-engine-only story.
- **Connector releases build with the `java` Cargo feature** and fail the build
  if the native library exports no JNI symbols; CI now builds and tests Trino
  482/484 and Spark 3.5/4.0 explicitly.
- **Release workflow** — removed the post-publish rollback job; artifacts are
  verified before publishing rather than rolled back afterwards.
- **Trino tests run on JUnit 6.1.3** (`junit-bom`, Surefire 3.6.0, vintage
  engine), matching `trino-testing`.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Trino connector packaging on release** — The release workflow installed JDK 23
  for Trino, but Trino 482+ / 484 SPI bytecode requires class file version 69.0
  (Java 25). `.github/workflows/release.yml` and `build-connectors.sh` now set up
  JDK 25 for Trino connectors matching CI.
- **Connector CI** — Trino band d's plugin dependency check failed on a `~/.m2`
  entry restored from a repository ID the build no longer uses (`trino-spi:482`
  "cached from a remote repository ID that is unavailable"), which made the check
  treat every SPI artifact as non-SPI and reject `io.airlift:slice`; the job now
  runs with `-Dmaven.legacyLocalRepo=true`, and `slice` is declared explicitly so
  its version no longer floats with the band. The Spark 3.5 job runs on Java 17:
  on Java 21 the Arrow 12 build it ships fails in `MemoryUtil` ("sun.misc.Unsafe
  or java.nio.DirectByteBuffer.<init>(long, int) not available") and INSERTs die
  as a task failure. `hybridSearchEndToEnd` now waits for a fused *score* rather
  than just a row count — a search that races the index build returns rows whose
  `rrf_score` is still zero.
- **Documentation site build** — a public doc comment on `SchemaField::type_str`
  linked to the private `schema_field_to_json`, and `#![deny(warnings)]` promotes
  rustdoc's `private_intra_doc_links` to an error, so the Pages workflow failed
  after the change had already landed. The link is now plain text, and `cargo doc
  --no-deps` runs in the `lint` job so the lint is part of the normal gate instead
  of only the deploy pipeline.
- **Spark writes are exactly-once and produce one snapshot per job** — Spark only
  guarantees that a task attempt's work is committed once if the *driver* commits
  it (`BatchWrite.commit`), so tasks no longer append. On `files` tables the task
  writes data files and the driver commits the manifest entries they returned; on
  `buffered` tables (`format_version = 3`) the task encodes Arrow IPC and the
  driver replays it through a per-write staging buffer that is written and
  committed in a single `write_async` + `commit_async`. Either way: a task that
  appends successfully and is then retried cannot duplicate its rows; a
  20-partition `INSERT` creates one manifest commit instead of 20; a retried
  `BatchWrite.commit` is a no-op (the staging buffer is drained before the write,
  and committed file-entry tokens are recorded). MERGE applies all delete
  predicates as one OR-combined `deleteRows` commit, then the staged inserts.
  Buffered commit messages are `Vector[Array[Byte]]` — on Scala 2.12
  `Iterator.toSeq` returns a lazy `Stream` whose tail captures the iterator, which
  Spark rejected with `not serializable result: scala.collection.Iterator$$anon$10`.
  New tests: `stagedAppendCommitsOnceAndIsRetrySafe` (one data file for two staged
  batches, no duplicates after a repeated commit),
  `stagedFilesAreInvisibleUntilCommittedAndCommitOnce` (staged files are invisible
  until the driver commits, and a replayed commit publishes once), and the MERGE
  test asserts the updated row is replaced, not duplicated.
- **Spark `CALL` now works for every procedure** — two connector-side bugs, no
  JNI/Rust change: a VARCHAR parameter default must be a *quoted* SQL literal
  (`defaultValue("'vector'")`), because Spark parses the default as an expression
  and rejected unquoted values with `INVALID_DEFAULT_VALUE.UNRESOLVED_EXPRESSION`;
  and a procedure's result `Scan` must be a `LocalScan`, or Spark aborts with
  "Only local scans are temporarily supported as procedure output". Verified with a
  warehouse-backed `CALL add_index(...)` + `CALL show_indexes(...)` test on Spark
  4.0.1, 4.1.2 and 4.2.0.
- **Duplicate rows from file-split scans** — a data file reachable through more
  than one manifest entry (carried-over `EXISTING` entries) was emitted as two
  splits, so a fan-out consumer read its rows twice. `list_scan_splits` now
  collapses by path and keeps the strongest signals (index metadata and delete
  files). Caught by the new Spark warehouse test (`4` rows read back as
  `1,2,2,3,4`).
- **Bounded memory in Spark MERGE/DELETE** — the delta writer buffers at most
  `spark.benostream.write.batchSize` (default 10,000) keys/rows. Deletes are
  applied as `pk IN (...)` batches (1,000 keys) or compound-key chunks (500),
  with `IS NULL` predicates handled separately, instead of one multi-megabyte
  `pk = .. OR pk = ..` string; inserts are encoded in `batchSize`-row chunks.
  Tables without a primary key no longer index an empty key list.
- **Trino MERGE deletions are batched** — row ids are collected as literals and
  applied as `key IN (...)` predicates of 1,000 keys (rendered predicate capped
  at 64 KiB) instead of one `deleteRows` JNI call per deleted row.
- **CI: `ubuntu-latest` migration** — the Ubuntu 26.04 runner image no longer
  carries the CUDA 13.0 packages (`cuda-13-0`), so the Rust test job pins
  `ubuntu-24.04`. All `ci.yml` jobs are pinned for reproducible toolchains.
- **Dependency audit** — `skiplist` bumped to 1.3 (RUSTSEC-2026-0408/-0409),
  `zstd-sys` to 2.1.2 (RUSTSEC-2026-0410); the remaining `zstd` 0.13 /
  `zstd-safe` 7.x advisories are documented as unreachable in
  `docs/DEPENDENCY_RISK.md` (no `with_context` reuse, no `seekable` feature, no
  write-mode stream decoder).
- **Formatting and lint gates** — `cargo fmt` drift in four files and two
  `clippy::unnecessary_to_owned` sites in `src/core/iceberg/writer.rs` cleared.
- **Python `distance`/`_distance` alias respects projections** — the
  backward-compat alias is added only when the caller did not pass `columns=`,
  so an explicit projection returns exactly the requested columns.
- **MERGE, compaction, and TRUNCATE now publish a metadata snapshot.** They
  previously committed manifests only, so external Iceberg readers never saw
  those operations. Snapshots carry the spec's `summary.operation` (`append`,
  `overwrite`, `replace`, `delete`), and metadata versioning never regresses
  `version-hint.text`.
- **Delete files are spec-compliant** — each snapshot references exactly one
  `content = 1` manifest, position deletes are Parquet with Iceberg's reserved
  field ids and full data-file URIs, and carried-over deletes are `EXISTING`
  with a null `snapshot_id` instead of being re-added on every commit.
- **`build_index` no longer fails when it races** with the detached build that
  `add_index` schedules; it waits (bounded) for either side to finish.
- **`DOUBLE[]`/`REAL[]` columns** map to Arrow lists instead of silently
  degrading to `VARCHAR`.
- Removed an orphaned duplicate delete-writer file that was shadowed by a module
  alias and never compiled.

### Removed
- The stale "Trino 468" support claim; the supported bands are 482–483 and 484+.

## [0.13.1]

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Python `vector_filter` index tuning** — `to_arrow_stream()` (and therefore
  `to_pandas()`, `to_arrow()`, `vector_search()`, and `search()`) now reads
  `ef_search`, `probes`, and `use_mmap` from the `vector_filter` dict, matching
  the behavior already implemented in `Table.explain()`.
- **`INDEX_HINT` in Python SQL** — `Table.sql()` / `execute_sql()` now parses
  `/*+ INDEX_HINT(ef_search=..., probes=..., use_index=...) */` and applies it to
  the query session, matching the core and connector SQL paths.
- **Documentation examples** — corrected Python, SQL, and catalog examples to
  match the current public API (distance function names, `ComputeContext` /
  `Device`, catalog `create_catalog` + `load_table`, index configuration shape,
  maintenance calls, and Iceberg V2/V3 behavior).
- **Dependency advisories** — updated `ctutils` to 0.4.5 (RUSTSEC-2026-0385),
  `tokio` to 1.54.1 (RUSTSEC-2026-0386), and `clipboard-win` to 5.4.3
  (yanked-version warning), and dropped the stale RUSTSEC-2026-0381 ignore from
  `deny.toml` / `audit.toml`.

## [0.13.0]

### Added
- **GPU batch distance kernels and multi-GPU acceleration** — added 2D-tiled
  batched distance kernels in CUDA NVRTC (`compute_distances_batch`), VRAM-resident
  GPU k-means clustering for IVF segment indexing, and intra-cluster CAGRA
  acceleration. Exposed `bsdb.cdist` in Python supporting device routing across
  CPU and multiple CUDA devices (`cuda:0`, `cuda:1`).
- **Dynamic heap discipline and proactive cache eviction** — added
  `invalidate_file_caches()` across all global moka caches (`BLOCK_CACHE`,
  `PARQUET_BYTES_CACHE`, `BYTE_CACHE`, `PARQUET_META_CACHE`, delete caches) on
  vacuum, compaction, and row deletions, eliminating stale cache retention.
  Wired `init_jemalloc()` to start 4 background worker threads
  (`background_thread: true`) and implemented `trim_heap()` using jemalloc
  `arena.4096.purge` and `arena.4096.decay` (`MALLCTL_ARENAS_ALL`) to return
  freed pages to the OS.
- **Embedding provenance and vector-space guard (core)** — tables can declare
  `benostream.embedding.model`, `.dim`, `.provider`, `.endpoint`, and
  `.query_prefix` as Iceberg table properties. The engine mirrors them into
  `metadata/vN.metadata.json`, derives the dimension from a known-model
  catalogue or a `FixedSizeList` column, validates writes against the declared
  dimension, and refuses to change or remove a declared model/dimension on a
  non-empty table. Covers Python, SQL/Flight SQL, MCP, bulk ingest, and
  catalog-driven `set-properties` (Spark/Trino).
- **Local, no-LLM embeddings in the MCP server** — pure-Rust Candle BERT
  inference with `BAAI/bge-small-en-v1.5` (384-d, F32 safetensors) as the
  default, plus Ollama, OpenAI-compatible, and TEI HTTP endpoints. Models are
  fetched with `hf-hub`, dimensions are inferred from the model config, and
  `tokenizers` handles truncation and batching. New `--embedding-*` flags and
  `BDB_EMBEDDING_*` variables; `list_embedding_models` exposes the active
  provider, model, dimension, cache, and local catalogue.
- **GPU device pools across Python, Flight SQL, and MCP** — `BDB_GPU_DEVICE`
  now accepts a comma-separated list (`cuda:0,cuda:1`) and installs a
  round-robin device pool. Python exposes `set_gpu_device_pool()` /
  `gpu_device_pool()`. Worker threads are assigned one device each; a single
  HNSW search still runs on one device.
- **2D-tiled GPU distance kernels and resident k-means** — 16×16 tiled CUDA
  kernels for L2/cosine/inner-product/L1 with coalesced loads and
  bank-conflict-free shared memory, VRAM-resident k-means (no per-iteration
  PCIe swap), CAGRA graph initialisation and intra-cluster edges routed through
  `compute_batch_distance`, `bsdb.cdist` in Python, and 65,536-row out-of-core
  bucketing.
- **Cross-connector configuration and API documentation** — `docs/CONFIGURATION.md`
  now covers every `BDB_*` variable, including embeddings, catalog, GPU/HNSW,
  OTLP, Flight SQL, and MCP.

### Changed
- **MCP default embeddings are local** — the first embedding call downloads the
  model into a private cache (`~/.benostreamdb/models` by default). Set
  `BDB_EMBEDDING_PROVIDER=http` or `none` to avoid the download.
- Examples and demo builders default to `BAAI/bge-small-en-v1.5` instead of
  `all-MiniLM-L6-v2` / `bge-large-en-v1.5`.
- `BDB_FLIGHT_READ_ONLY` is consistently a boolean: `1`/`true` enables it, and
  `0` no longer blocks the ingest/update paths.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Explicit GPU/CPU device selection** — `Device("cpu")` and
  `Device("cuda:1")` no longer execute on auto-detected GPU 0. `PyDevice` now
  resolves and caches a concrete backend per `(backend, index)` instead of
  storing `implementation: None`, so device construction is a hash lookup after
  the first use (previously ~250–800 ms per construct/call and per worker
  thread). `cdist` releases the GIL around the kernel, so pools actually scale
  across GPUs, and an unavailable explicit device raises instead of silently
  running elsewhere. New `Device.initialized` reports whether a device resolved
  to a real backend.
- **Non-deterministic IVF k-means clustering and CPU-dependent list count
  causing vector search recall test failures** — `simple_kmeans` in
  `src/core/index/ivf.rs` sampled initial centroids using unseeded
  `rand::thread_rng()`, and `n_lists` for small collections (`N < 1000`) scaled
  with `num_cpus.min(4)`, producing different cluster topologies on 2-vCPU CI
  runners versus multi-core workstations. Added `simple_kmeans_with_seed`,
  defaulting to deterministic PRNG seed `0x00C0_FFEE_1337` (configurable via
  `BDB_KMEANS_SEED` and `BDB_HNSW_SEED`), exposed `seed` in
  `Device.kmeans(..., seed=...)`, and normalized small collection cluster counts
  to a constant `4`.
- **Disk-cache key collisions across stores, runs, and CI steps** (long-standing;
  present since the on-disk index cache was introduced) — `DiskCache` hashed only
  the relative object path into the host-global `/tmp/hdb_cache`, so an entry
  written for one store (or by an earlier process using the same relative layout)
  could be served for another. `HnswIvfIndex::load_async_with_cache_key()` now
  keys centroids, HNSW graphs, and `row_id` mappings by the store-qualified
  `cache_key` via new `get_bytes_with_key()` / `get_mmap_with_key()` methods, so a
  graph can no longer be paired with a mapping from a different k-means
  assignment. This was the root cause of the intermittent
  `test_hnsw_ivf_native_integration` failure (`Dist: 0` reported against rows
  827..836 instead of row 50) in the second `cargo test` step of a job, where the
  first step had already populated `/tmp/hdb_cache` for the same relative
  filenames.
- **Compiler memory exhaustion (OOM) during release builds** — disabled Thin
  LTO (`lto = false`) in `[profile.release]` and configured `jobs = 4` in
  `.cargo/config.toml`, eliminating 30+ GB memory spikes during compilation of
  DataFusion and Arrow dependencies.
- **Table properties reach external readers** — metadata-only property commits
  now write `TableMetadata.properties` alongside the manifest, so Spark, Trino,
  and PyIceberg see `SET TBLPROPERTIES` values (including embedding provenance).
- **`version-hint.text` no longer regresses** when a concurrent writer commits a
  newer metadata version first.
- Metadata-only property commits preserve the existing snapshot list and do not
  fabricate a data snapshot.

### Notes
- Model identity is not recoverable from a vector; the declared table property is
  the contract. Writes that bypass the engine and catalog (direct
  Parquet/object-store mutation) remain outside the guard.
- `BDB_VALIDATE_EMBEDDINGS=strict` enables per-row `List`/stringified-vector
  length checks; the default only validates `FixedSizeList` columns.

## [0.12.0]

### Benchmarks
- **Report: "Index Precision" column** — the vector tables now report the
  quantization (`f32`/`tq8`/`pq`) rather than the algorithm name, and the
  `_tq8`/`_pq` suffix is dropped from the Engine column (the precision
  column carries it). The §4 BEIR table is sorted by dataset then QPS, with
  lexical BM25 rows reading `-` (no vector index) and hybrid `f32`. The SQL
  harness now carries the dataset name (recovered from the filename for older
  records) and duplicate SQL runs are collapsed.
- **Competitor matrix expanded** — added **Qdrant**, **Milvus** and **Weaviate**
  (vector) and **Memgraph** (MAGE) and **Kùzu** (embedded) graph engines, all
  under the shared Docker envelope. The report gains a **§10 "Competitor
  Configurations"** reference table (index/engine setup + measurement layer) and
  **§2** now renders the graph matrix (incl. Neo4j + GDS) with a `layer` column.
- Re-ran the graph (SNAP + synthetic) and vector (8 ANN-Benchmarks datasets)
  matrices under the shared envelope after the fixes below.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Resolved a stale README claim about gateway authentication** — the Search
  API compatibility list said "authentication/security" was unsupported, which
  contradicted the security section. Authentication (stateless API key / JWT,
  admin-only writes) **is** enforced on every search and Qdrant route; the list
  is corrected. Added a middleware regression test
  (`api_key_is_required_and_enforced_on_writes`) asserting `401` without
  credentials and that authenticated writes are permitted.
- **Policy `no_access_schemas`** — an explicit deny (read **and** write) that
  overrides the read-only floor; enforced on both the `CatalogPolicy` and the
  `SchemaPermissions` used by untrusted connectors.
- **Search gateway now enforces the catalog policy on reads** — the OpenSearch
  (`_search`, `_count`, `_doc/{id}`, `_mapping`) and Qdrant (search / query /
  scroll / retrieve / count / recommend / discover) read paths were unguarded;
  they now consult `SchemaPermissions::is_schema_readable` before touching
  storage, so an untrusted client cannot read a schema the policy does not name.
- **Qdrant mutation routes now enforce the write policy** — collection
  update/delete, payload-index create/delete, snapshot create, and alias
  create/rename were previously unguarded and are now subject to
  `ensure_index_writable`.
- **Catalog policy read-modify-write is now CAS (optimistic concurrency)** —
  `set_catalog_schema_access` / `lock_catalog_read_only` retry on a stale
  object-store version instead of last-writer-wins, so concurrent admin updates
  no longer lose schemas.
- **Search gateway adopts remote (`s3://`, `gs://`, …) policies** — policy
  resolution now goes through the object-store resolver rather than assuming a
  local path (previously it failed closed to scratch-only for non-local roots).
- **Vector distance UDF formulas corrected** — `l2_distance` and
  `cosine_distance` scalar UDFs now correctly compute Euclidean ($L_2$) distance
  and cosine distance ($1 - \cos(\theta)$), matching pgvector operators `<->` and `<=>`.
- **Neo4j graph benchmark measured the driver, not the database** —
  `_graph_neo4j` timed `gds.*.stream` with `list(res)`, i.e. Python marshalling
  of 100k+ Bolt records (PageRank read as ~3.7 s on web-Google). It now runs
  native GDS `.mutate` in the Neo4j JVM (~0.1 s of compute) and returns a
  summary row; results carry a `layer` describing the measurement layer.
- **pgvector L2 queries did a full sequential scan** — the query used `<=>`
  (cosine) against a `vector_l2_ops` index, so Postgres could not use the HNSW
  index. Fixed to `<->` to match the opclass (QPS ~3x higher; recall now
  properly approximate). Raised `shared_buffers`/`maintenance_work_mem` and the
  container `shm_size` so the HNSW build is not throttled by the Postgres
  defaults or Docker's 64 MB `/dev/shm`.
- **hnswlib built dot-product datasets in L2 space** — now maps
  `inner_product` → `ip`; LanceDB maps it to `dot` and applies the `ef`
  (HNSW) / `nprobes` (IVF_PQ) recall knob, which it previously ignored.
- **DuckDB / DataFusion ignored the cgroup envelope** — DuckDB now pins
  `threads`/`memory_limit` and DataFusion `target_partitions` to
  `BENCH_CPUS`/`BENCH_MEM` (they otherwise used every host core).
- **Benchmark env over-reported host resources** — `env.cores`/`env.ram_gb` now
  read the cgroup CPU/memory limits. The containers were always capped at
  8 CPU / 16 GiB, but the *reported* values previously showed 32 CPUs / 121 GB.
- **Memgraph loader hung / pegged a core** — the un-indexed
  `MERGE (n:Node {id})` load was O(n²); a `:Node(id)` index is now created
  first (500k-edge load: minutes/hang → ~5 s). Kùzu's default 8 TB `max_db_size`
  and host-sized buffer pool also failed to mmap under the cgroup cap; both are
  now sized from the envelope.

### Changed
- **Search gateway read-only posture is loud and fail-fast-able** — the gateway
  logs a `WARN` at startup when it has no writable schema, and
  `BDB_SEARCH_REQUIRE_POLICY=1` makes it **refuse to start** instead of running
  read-only.
- **Reproducibility is now checked** — the release workflow builds the core wheel
  twice under the pinned `SOURCE_DATE_EPOCH` and fails unless the archives are
  byte-identical.
- **Workflow lint** — CI runs `actionlint` on every change, so tag-only release
  jobs are at least statically validated on PRs.
- **The search gateway is a server connector (no default `scratch`)** — unlike
  the local MCP agent, it gets **no default writable namespace**: schemas are
  provisioned on the backend and the gateway never creates one, writes are
  allowed only to schemas the policy lists `read-write`, and reads follow a
  read-only floor / policy allowlist. Reads and writes are enforced identically
  across the OpenSearch and Qdrant APIs. See
  `contrib/benostreamdb-search/README.md`.
- **Reproducible release artifacts** — the release workflow pins
  `SOURCE_DATE_EPOCH` so wheels/sdists are byte-reproducible for a given
  revision, and smoke-tests a clean install + import on each platform.

### Added
- **Feature-boundary lock test** — `tests/test_feature_boundary.rs` asserts the
  default build stays CPU-only (`default = []`) and the experimental surfaces
  (`python`, `java`, `cuda`, `wgpu`, `observability`, …) remain opt-in, so the
  supported/experimental split in `docs/SUPPORT_MATRIX.md` is enforced, not just
  documented.
- **Authoritative Warehouse Catalog Policy (`.benostream-policy.json`)** — Added a
  bucket-level catalog policy file that defines schema permissions (`readwrite_schemas`,
  `readonly_schemas`, and `immutable_schemas`). The core database exposes administrative
  functions (`Session.catalog_policy()`, `Session.set_schema_access(schema, read_only)`,
  and `Session.lock_all_read_only()`) to configure and inspect bucket access from
  Python, Rust, and CLI. System schemas (`default`, `public`, `sys`, `system`,
  `information_schema`) are strictly immutable.
- **Untrusted Connector Security Lockdown** — Established an explicit security
  boundary between trusted data pipelines (Core DB, Flight SQL, Spark, Trino, dbt) and
  untrusted endpoints (MCP agents, Search gateway). When `.benostream-policy.json` is
  missing or unspecified, untrusted connectors are conservatively locked down to
  **read-only mode across all tables**, permitting mutations strictly in isolated
  `scratch.*` workspace tables.
- **Python Network & Search Clients (`FlightClient`, `SearchClient`)** — Added
  high-level native Python clients to `benostreamdb`: `FlightClient` for zero-copy
  streaming of Arrow Flight SQL queries directly into PyArrow Tables and Pandas
  DataFrames over gRPC, and `SearchClient` for full-text, vector, and hybrid RRF
  search over the OpenSearch 7.10 / Qdrant REST gateway.
- **Workflow tutorials** — one runnable tutorial per core workflow: AI/semantic
  retrieval via MCP, JSON/document retrieval with a JSON-path index, and graph
  traversal via `graph_neighbors(...)`. Python versions are Jupyter notebooks
  (`examples/tutorials/*.ipynb`, verified to execute end-to-end); the
  SQL/connector forms (Spark/Trino/dbt/Flight/MCP/Rust) are markdown pages under
  `docs/tutorials/`.
- **GPU device selection on every surface** — one shared core mapping
  (`gpu::context_from_device_str`, accepting `auto` | `cpu` | `cuda[:N]` |
  `mps`/`metal` | `intel`/`xpu` | `rocm`/`hip`) now backs the Spark/Trino JNI
  bridges, the Python binding (`benostreamdb.set_gpu_device` / `gpu_device`),
  the dbt adapter (profile `gpu_device`), and the Flight SQL + MCP servers
  (`BDB_GPU_DEVICE` / `BENOSTREAM_GPU_DEVICE` at startup). Previously only
  Python/Spark/Trino exposed a device; Flight, dbt, and MCP had none.
- **Multi-GPU execution** — `gpu::set_gpu_device_pool` (+ `set_gpu_device_pool_from_str`)
  installs a round-robin pool of devices; each engine worker thread is assigned
  one the first time it asks for a context, so a single query spreads across
  GPUs. Wired into the Trino connector (`benostream.gpu-device` may be a
  comma-separated list; `BenoDbJNIBridge.setGpuDevicePool`) and the Spark
  JNI bridge. A single device keeps the previous process-wide behaviour.
- **Reactive subscriptions (`Table::subscribe()`)** — a per-table
  `tokio::sync::broadcast` change feed that publishes committed `RecordBatch`es
  plus a `Commit` marker on every successful flush. `subscribe_filtered("age > 30")`
  re-applies a SQL predicate above each batch (DataFusion) and yields only
  matching rows (commit markers are suppressed for filtered subscriptions);
  `Subscription::close()` unsubscribes deterministically. Exposed on **every**
  surface: native Python (`Table.subscribe()` → `Subscription.recv`/`try_recv`/
  `close`, context-manager), the `subscribe_events` DataFusion table function
  (reachable from Python/dbt/Spark/Trino/Flight), a Flight SQL streaming ticket
  (`type.googleapis.com/benostreamdb.Subscribe`), and an MCP `subscribe_events`
  tool. The feed is in-process.
- **Declarative edge tables auto-configure their CSR overlays** — declaring
  `table_type = 'edge'` with `src_col`/`dst_col` (via `SET TBLPROPERTIES` or
  Python `set_property`/`set_properties`) now materialises the forward (source)
  and reverse (target) CSR graph indexes through
  `Table::ensure_edge_indexes_async` (idempotent; no-op for non-edge tables).
- **Spark stored procedures are now real (not stubs)** — the
  `CALL benostream.system.*` surface routes end-to-end into the engine over JNI:
  `add_index` (with an `algorithm` argument: `hnsw`, `hnsw_pq`, `hnsw_tq4`,
  `hnsw_tq8`, `bm25`, `bloom`, `bitmap`, `composite_bitmap`, `csr_graph`,
  `json_path`), `drop_index`, `build_index`, `rebuild_index`, `set_primary_key`,
  the new **`drop_primary_key`**, `show_indexes` (real JSON from the manifest),
  and `compact`. Previously each native entry point only logged and returned a
  sentinel, so index/PK management silently did nothing.
- **`IndexAlgorithm::from_name`** — parses a user-supplied algorithm name or
  physical category (`vector`, `lexical`, `scalar`, `graph_v2`, `bloom`) into an
  `IndexAlgorithm`; the single string→algorithm mapping shared by the connectors.
- **`Table::list_index_files` / `Table::rebuild_index`** — engine helpers backing
  the connector `show_indexes` and `rebuild_index` procedures.
- **dbt macro coverage for the whole engine function surface** — new/expanded
  macros in `dbt-benostreamdb`: vector distances (`l2_distance`,
  `cosine_distance`, `inner_product`, `l1_distance`, `hamming_distance`,
  `jaccard_distance`), transforms (`vector_add/sub/mul/concat`, `vector_dims`,
  `vector_norm`, `l2_normalize`, `binary_quantize`, `subvector`,
  `vector_to_binary`), aggregates (`vector_sum`, `centroid`, `vector_median`,
  `vector_stddev`, `vector_min`, `vector_max`), sparse (`sparse_to_vector`,
  `vector_to_sparse`), lexical search (`bm25_score`, `tf_idf`,
  `keyword_search`), JSON (`json_extract_path`, `json_extract_path_text`,
  `json_contains`, `json_exists`, `json_typeof`, `json_path_exists`,
  `json_path_query`), and graph (`triangle_count`, `modularity`,
  `closeness_centrality`, `betweenness_centrality`, `all_shortest_paths`,
  `leiden` via `community_detect`, `drift_search`, `regional_drift`). The
  broken `topological_sort` macro (the engine registers no such function) was
  removed. Verified by new dbt models (`test_all_functions`,
  `test_vector_aggregates`, `test_search_functions`, `test_json_functions`,
  `test_all_graph_functions`) — 8/10 models green, including all 20 graph
  macros.
- **`CREATE TABLE AS SELECT` in the engine** — `create_table` now derives the
  target schema from the source query, creates the table, and populates it via
  `INSERT INTO ... SELECT` (executed through the DataFusion context to keep the
  async call graph acyclic). The query text is sliced from the original
  statement (`extract_ctas_query`) because sqlparser's AST re-render mangles
  parenthesized `WITH` queries — the form dbt emits. Covered by 5 unit tests.
- **Unified default schema (`default`)** — the engine's DDL default
  (`catalog_ddl::DEFAULT_SCHEMA`), DataFusion's unqualified-name search path
  (`with_default_catalog_and_schema`), Spark's V2 default namespace, and the
  dbt adapter's profile default now all agree on `default` (lakehouse
  convention), so `CREATE TABLE t` and `INSERT INTO t` resolve identically
  across every connector surface.
- **`Session(warehouse=...)` Python binding** — the embedded session accepts a
  warehouse base location (as the Flight server does via `BDB_WAREHOUSE`), so
  DDL/CTAS can derive table URIs; the dbt adapter passes the profile `path`
  through (`:memory:` maps to the engine's in-memory store).
- **Native Spark connector (v0.12.0)** — the Spark DataSource V2 connector is
  now fully native: catalog/DDL (`BenoDBCatalog` via JNI
  `listSchemas`/`listTables`/`createTable`/`dropTable`), reads (engine SQL via
  `openQuery` + Arrow C Data Interface with filter/projection pushdown), writes
  (`appendBatch`), and **row-level operations** — `DELETE` / `UPDATE` / full
  `MERGE` matrix through `SupportsDelta` using primary-key row identity
  (matched deletes become engine predicate deletes; inserts/updated rows are
  appended as Arrow batches). Verified on Spark 3.5.9 and 4.2.0 with
  whole-stage codegen enabled. Spark 4.x builds carry **no
  `iceberg-spark-runtime` dependency**; the 3.5 profile links it `provided`
  only for `CALL` support (Spark 3.5 lacks the native DSv2 procedure API). One
  Scala 2.12 artifact serves Spark 3.5.x and one Scala 2.13 artifact serves
  Spark 4.0/4.1/4.2 (`DeltaWriter`/`SupportsDelta` APIs are identical). On
  Spark 4.x, `BenoDbProcedureCatalog` extends the native catalog so tables,
  namespaces, and `system.*` procedures share a single catalog.
- **Spark catalog functions (`FunctionCatalog`)** —
  `benostream.system.cosine_distance` / `l2_distance` / `dot_product` /
  `vector_distance` / `sparse_dot_product` / `hybrid_score` /
  `reciprocal_rank_fusion` resolve natively from SQL, DataFrames, and PySpark
  with zero session registration (works on Spark 3.4+ including 3.5 and 4.x).
  `SHOW FUNCTIONS IN benostream.system` lists them; `BenoDBFunctions.register`
  remains for unqualified session names. pgvector operators are intentionally
  not exposed in Spark SQL (grammar rejects them; use the function spelling,
  which matches the Trino/DataFusion names).
- **Search gateway (`contrib/benostreamdb-search`)** — a standalone,
  embeddable HTTP service exposing Elasticsearch/OpenSearch-compatible and
  Qdrant-compatible REST APIs over BenoDB tables. Covers document
  get/delete, bulk ingest, phrase/multi-match search, custom sort, index
  aliases, nested queries, `search_after` pagination, highlighting, regexp
  queries, snapshots, payload indexing, `best_score` recommendation, and
  prefetch RRF fusion. Position-aware inverted indexes back phrase search, and
  sparse-vector + hybrid (BM25 + kNN) collections are supported.
- **Stateless authentication & RBAC** — API-key and JWT authentication for the
  search gateway, Qdrant, and Flight SQL (`src/core/auth.rs`), with role-based
  access control.
- **Arrow Flight SQL server (`server/flight_sql`)** — an optional Flight SQL
  endpoint over the engine's DataFusion session, with DDL/DML executed inside
  `GetFlightInfo` (ADBC cancels the follow-up `DoGet` for DML) and catalog /
  warehouse startup configuration.
- **OTLP telemetry export** — `src/telemetry/otlp.rs` adds OpenTelemetry
  protocol metrics export.
- **dbt adapter standalone PyPI distribution** — `dbt-benostreamdb` ships as a
  standalone package with its own `pyproject.toml`.
- **PostgreSQL `json` path functions** — `json_extract_path` /
  `json_extract_path_text` (variadic path), `json_contains` (recursive `@>`),
  `json_exists`, `json_typeof`, and `json_path_exists` / `json_path_query`
  (jsonpath subset: `$.a.b[0]`, `[*]` wildcards). JSON is stored as a `Utf8`
  string column, so the functions use PostgreSQL's `json_*` names (not
  `jsonb_*`, which implies a decomposed binary representation). DataFusion 52
  ships no JSON module, so these are registered as scalar UDFs in
  `src/core/sql/udf/json.rs`.
- **JSON-path inverted index overlay** — `IndexAlgorithm::JsonPath { paths }`
  builds a `(path, value) -> row_ids` Parquet overlay for selected JSON paths in
  a `Utf8` column (`src/core/index/json_path.rs`), packed into the segment's
  Puffin bundle under the `json_path` category. The planner rewrites
  `json_contains`, `json_exists`, `json_path_exists`, and
  `json_extract_path_text(...) = 'value'` predicates into index lookups
  (`HybridReader::query_json_path_first`), falling back to a full scan for
  unindexed paths. The index records a presence marker and one level of array
  elements so every lookup is a *superset* of the true matches — the filter is
  re-applied above the scan, preserving the Overlay Invariant. Verified by a
  differential oracle against a full scan (`tests/test_json_path_index.rs`).
- **Detached Overlay Catalog** —
  `Table.mount_external_iceberg(table_uri, overlay_storage_uri)` mounts an
  external, read-only Apache Iceberg table and writes its derived overlay
  indexes into a separate writable prefix, without any write access to the
  upstream lake or catalog. A persisted `detached_catalog.json` sidecar pins the
  upstream snapshot ID, and `Table.sync_detached_overlay()` /
  `Table.start_detached_sync_worker(interval)` incrementally reconcile
  out-of-band upstream appends and compaction. Correctness is preserved by the
  checksum lineage contract: stale indexes are rejected in favour of a Parquet
  scan. Implemented in `src/core/table/detached.rs` with Python bindings and
  integration tests.
- **BenoDB Native DRIFT Search (Global & Regional)** — Ported Microsoft
  GraphRAG's DRIFT (Dynamic Reasoning and Inference with Flexible Traversal)
  algorithm onto native graph primitives. Exposes `Table.drift_search(...)` and
  `Table.regional_drift_search(...)` in Python, corresponding Rust core methods,
  and `drift_search` / `regional_drift` SQL UDAFs. Both support an adaptive
  `GraphMode` (`auto` / `in_memory` / `out_of_core` / `cached`) that dynamically
  selects between in-memory structures and mmap-backed CSRs depending on the
  available memory budget. Includes vector-based community search, early PPR
  convergence checks, score decay, and returns full search traces with PPR
  scores and community assignments.
- **First-class graph traversal primitives in the core engine** —
  `src/core/table/graph.rs` exposes core Rust APIs (`load_graph_index`,
  `shortest_path`, `connecting_paths`, `graph_neighbors`, `subgraph_edges`)
  alongside robust Python result containers (`PathResult`, etc.) that directly
  integrate with `.to_pandas()` and `.to_arrow()`. All graph operations unify
  under a shared `GraphView` trait for memory-adaptive multi-modal execution.
- **Graph RAG vector re-ranking & Neo4j-style global search** —
  `graph_rag_search(..., rerank_vector=True, rerank_k=N)` re-ranks local-mode
  candidate node sets using restricted vector searches.
  `graph_rag_search(mode="global")` now selects communities via vector search
  over community report embeddings (HNSW) and recursively descends the hierarchy
  to leaves, falling back to heuristics when embeddings are missing.
- **New Python `Table` helpers** — `find_entities(...)` (full-text index with
  ILIKE fallback), and `lookup_entities(...)` (bulk id → name resolution).
- **`commit_synced_snapshot`** — commits an externally synchronized Iceberg
  snapshot with full reconciliation against the current manifest (retries on
  conflict, preserves delete files).
- **`docs/architecture_review_response.md`** — evaluation and remediation plan
  for the concurrency review (H1–H3) and the repository restructuring.
- **Full SQL DDL / maintenance surface over the core `Table` API** — a new
  interception layer (`src/core/sql/catalog_ddl.rs`) parses with
  `GenericDialect`
  and dispatches to the core `Table` API before DataFusion planning (mirroring
  `merge_into`), wired into `session.sql_to_df` / `is_ddl` / `get_schema`.
  Reachable from Rust, Python, and the Flight SQL gateway:
  - **Catalog**: `CREATE/DROP DATABASE`, `CREATE/DROP SCHEMA` (DataFusion +
    external catalog via the new `Catalog::create_namespace` / `drop_table`).
  - **Tables**: `CREATE TABLE` (catalog-backed, `LOCATION`, `WITH` options),
    `DROP TABLE` (drops from the catalog too), `TRUNCATE`.
  - **Indexes**: `CREATE INDEX` (single/composite, default Bitmap),
    `ALTER TABLE ADD INDEX`, `DROP INDEX`.
  - **Primary keys**: `ALTER TABLE ADD/DROP PRIMARY KEY`.
  - **Schema evolution**: `ADD/DROP/RENAME/ALTER COLUMN`.
  - **Maintenance**: `OPTIMIZE`/`COMPACT`, `VACUUM`, `MSCK REPAIR TABLE`,
    `DELETE FROM`, and `ALTER TABLE ... EXECUTE <action>` procedures.
  - **Session settings**: `SET/SHOW benostream.<key>` — allowlisted,
    session-scoped, and never writes process environment variables.
- **Vector companion aggregates** — `centroid`, `vector_min`, `vector_max`,
  `vector_stddev`, `vector_median` (`src/core/sql/udf/vector_stats.rs`), the
  natural companions to `vector_sum` / `vector_avg`.
- **Text-scoring UDFs** — `bm25_score(text, query)` and `tf_idf(text)`
  (`src/core/sql/udf/text.rs`), corpus-free variants for ranking rows against a
  single query.
- **Python bindings for the new aggregates** — `centroid`, `vector_min`,
  `vector_max`, `vector_stddev`, `vector_median`, `bm25_score`, `tf_idf` in
  `python/benostreamdb/__init__.py`, keeping the Rust, Python, and SQL surfaces
  1:1.
- **[`docs/architecture/ADR_005_SQL_DDL_AND_MAINTENANCE_SURFACE.md`](docs/architecture/ADR_005_SQL_DDL_AND_MAINTENANCE_SURFACE.md)** — design spec for the SQL surface, and a full
  SQL language guide (all statements, UDFs, and pgvector syntax) in
  `server/flight_sql/README.md`.
- **`Table::reindex_inverted_column`** — a *targeted* reindex that rebuilds only
  a column's lexical index blob in place, upgrading legacy 2-column
  (position-less) inverted indexes to the 3-column position-aware format without
  touching the segment's other indexes (notably the HNSW vector indexes). The
  analyzer recorded in the existing blob is preserved, so query semantics are
  unchanged — only the O(1) term-frequency path is enabled. Driven by the new
  `reindex_inverted` binary.
- **`relocate_table` binary** — rewrites a moved table's absolute paths to its
  new location across all three places Iceberg stores them: the table metadata
  JSON (`location`, `snapshots[].manifest-list`, `metadata-log`), the
  BenoDB manifest entries, and the Avro manifest list / manifest files. An
  optional `--catalog-type` step repoints a catalog's metadata-location via a
  `set-metadata-location` commit.
- **Trino connector: real metadata + SQL pushdown over JNI** — the connector no
  longer hardcodes `listSchemaNames`/`listTables` or silently returns mock data
  on `UnsatisfiedLinkError`. New JNI entry points (`listSchemas`, `listTables`,
  `openQuery`/`readQueryBatch`/`closeQuery`) let the connector enumerate the
  warehouse and run each scan through the engine's DataFusion session, so the
  pushed-down predicate travels as a SQL `WHERE` clause and the planner applies
  the full index/vector-search pushdown. The split is now `(tableUri, sql)`
  instead of a file range, and the page source streams the query result.
- **`jni_bridge` fuzz target** — fuzzes the JNI bridge's untrusted-input
  parsing (the `[{name,type,nullable}]` schema JSON and the Arrow type-name
  mapping), shared by the Trino and Spark connectors. The pure-Rust helpers
  moved to `core::jni_util` so they can be fuzzed without a JVM. The
  `benostreamdb-search` dependency is now optional in the fuzz workspace (only
  the Qdrant target needs it), so the other targets build independently.
- **Spark catalog functions cover the whole engine surface** — the DSv2
  `FunctionCatalog` now exposes 30 functions (distances incl. `l1`/`hamming`/
  `jaccard` and the `inner_product` alias, transforms, `bm25_score`/`tf_idf`,
  and the seven `json_*` functions) under `benostream.system.*`, and a new
  pass-through reader (`BenoDbQueryTable`, `option("query", "<engine SQL>")`)
  makes the vector aggregates and graph UDAFs — which have no DSv2 scalar
  equivalent — reachable from Spark. The engine's ad-hoc `Table::sql()` context
  now registers the full custom function surface (vector scalar UDFs, JSON,
  vector aggregates, graph UDAFs) via a single shared helper
  (`udf::register_all_custom_udfs`), so pass-through queries no longer fail with
  "Invalid function".
- **Cross-surface function-parity test** — `tests/python/test_function_parity.py`
  treats `udf::registered_function_names()` as the source of truth and asserts
  every core function is exposed (or explicitly documented as a gap) across the
  Python session, dbt macros, Spark catalog/pass-through, and Trino. Adding a
  core UDF without wiring a surface now fails the test.
- **SQL graph traversal table functions** — `graph_neighbors`,
  `graph_shortest_path`, `graph_all_shortest_paths`, `graph_subgraph`, and
  `graph_connecting_paths` are now DataFusion table functions, so a graph walk
  is a `FROM` source (`SELECT * FROM graph_neighbors('edges', '101', 2, 'auto')`)
  rather than an aggregate. Implemented in
  `src/core/sql/graph_udf/graph_table_functions.rs`; each follows the same
  in-memory / out-of-core `GraphMode` pattern as the graph UDAFs and accepts
  optional trailing `source`/`target` column names (auto-detected otherwise).
  Registered in the engine session, the ad-hoc `Table::sql()` context, and the
  Python `execute_sql` path, so they are reachable from Python, dbt, Spark
  (pass-through), Trino, and Flight SQL. The parity test now also covers the
  Flight SQL surface.
- **Surface parity beyond functions** — `tests/python/test_surface_parity.py`
  asserts the engine's **index algorithms** (`IndexAlgorithm::all_names()`),
  **DDL statements** (`catalog_ddl::handled_ddl_statements()`), and **table
  actions** (`catalog_ddl::table_action_names()`) are consistent across Python,
  dbt, Spark, Trino, and Flight SQL. New `registered_index_algorithms()` /
  `registered_ddl_statements()` / `registered_table_actions()` bindings expose
  the source-of-truth sets. The Python index parser now accepts every engine
  algorithm (`composite_bitmap`, `json_path`, and `csr_graph` as a string were
  missing).
- **dbt DDL + graph table-function macros** — `create_index` / `drop_index`
  (`macros/ddl.sql`) expose the index lifecycle, and `graph_neighbors_table` /
  `graph_shortest_path_table` / `graph_all_shortest_paths_table` /
  `graph_subgraph_table` / `graph_connecting_paths_table` (`macros/graph.sql`)
  emit the `FROM graph_*(...)` table functions, so a graph walk is a dbt model
  source. Verified by a new `test_surface_macros` model.
- **Table-type metadata (declarative edge/node tables)** — a table can declare
  its role and endpoints in its properties: `table_type` (`node` | `edge` |
  `table`), `src_col`, `dst_col`, `relation_col`, `weight_col`, `id_col`,
  `label_col`. Set with `ALTER TABLE t SET TBLPROPERTIES (...)` or Python
  `Table.set_property` / `set_properties` (backed by `Manifest.properties`,
  metadata-only commits). `create_edge_table` / `create_node_table` stamp the
  convention; the graph functions resolve endpoints **metadata-first** (then the
  standard name candidates); and `Session.list_graph_tables()` enumerates the
  node/edge tables — the discovery primitive an MCP agent uses. New
  `Table.table_type()` / `graph_metadata()` / `edge_endpoints()` (metadata-first)
  bindings.
- **Model Context Protocol (MCP) server overhaul (`contrib/benostreamdb-mcp`)** —
  A production-ready stdio MCP server for agentic SQL execution, RAG, and memory:
  - **Multimodal file ingestion (`ingest_file`)** — Ingests local files into scratch
    tables with automatic format detection: Microsoft Word (`.docx`), PowerPoint (`.pptx`),
    Excel spreadsheets (`.xlsx`, `.xls`, `.ods` via `calamine`), structured XML (`.xml`),
    transparent Zstandard decompression (`.zst`, `.zstd`), recursive ZIP archives (`.zip`),
    PDF documents (with page/line metadata chunking via `pdf-extract`), images (`.png`, `.jpg`,
    `.jpeg`, `.webp`, `.svg` with base64 Data URI encoding and optional multimodal embeddings),
    source code/text chunking, and JSON/NDJSON.
  - **Extensible MCP Architecture (`McpExtension`)** — Refactored `benostreamdb-mcp` into an
    embeddable core library engine (`benostreamdb_mcp`) with pluggable `CustomFileExtractor`,
    `CustomSchemaResolver`, and dynamic tool extensions, enabling specialized vertical MCP servers
    (Finance, Healthcare, Legal) to cleanly build on top of BenoDB without protocol duplication.
  - **Tool surface consolidation** — Consolidated record insertion into `ingest_records`
    (schema inference, auto table creation, and optional vector embeddings) and removed
    redundant `insert_scratch_records`, standardizing the MCP surface to 11 unified tools.
  - **Automatic table naming** — `table_name` is optional in `ingest_file`, defaulting
    to a sanitized file stem in `scratch.<stem>`.
  - **Injection hardening & table name sanitization** — Spaces, hyphens, and
    non-alphanumerics in table names and file stems are automatically converted to `_`
    via `sanitize_table_name`, digit-leading names are prefixed with `t_`, column
    names are validated, and schema DDLs are AST-verified to prevent SQL injection and
    unauthorized command execution.
  - **Fuzzing resilience** — Hardened JSON-RPC loop against corrupt payloads, random
    garbage inputs, and invalid methods without exiting or leaking state; verified
    with Node `@modelcontextprotocol/inspector --cli` and 23 passing unit tests.

### Changed
- **Puffin compound bundles are the index storage format.** Every secondary
  index — lexical (BM25 + doc-length), scalar inverted
  (Int32/Int64/Float/Date/Bool), vector (HNSW-IVF centroids/graph/mapping), and
  graph (CSR offsets/edges/dict) — is packed into a single `{segment}.puffin`
  container per segment, reducing object counts by 75%+. Readers load vector
  indexes via `HnswIvfIndex::load_from_puffin`, graph indexes via
  `MmapCsrGraph::from_bytes`, and lexical/scalar indexes via byte-range reads.
- **Query parallelism scales to the CPU budget.** DataFusion `target_partitions`
  and the SQL scan partition count now derive from
  `effective_target_partitions()` (the process-visible CPU count, respecting
  cgroup limits) instead of a hard-coded `4` / the framework default.
  `BDB_TARGET_PARTITIONS` overrides for tuning.
- **Community detection now defaults to Leiden** — `communities`,
  `update_communities`, `graph_rag_search(community_algorithm=...)`,
  `summarize_communities(algorithm=...)`, and the Rust `communities_csr*`
  bindings default to `"leiden"` (connected communities) instead of `"louvain"`.
- **Repository restructured into a three-tier layout.** The core workspace is
  now strictly the database engine plus first-class data-platform connectors,
  with experimental integrations moved out of the root package:
  - `benostreamdb-search` → `contrib/benostreamdb-search` (optional HTTP search
    gateway; `contrib/*` is excluded from the root Cargo package).
  - `benostreamdb-flight` → `server/flight_sql` (optional Arrow Flight SQL
    server).
  - `trino-config/` → `trino-benostreamdb/etc/`; new `spark-benostreamdb/` and
    per-integration READMEs (`dbt-benostreamdb`, `spark-benostreamdb`,
    `trino-benostreamdb`).
  - The root Cargo workspace now contains only the core engine,
    `benostream-gpu-ann`, `server/flight_sql`, and
    `contrib/benostreamdb-search`.
  - CI trimmed to test the core engine and the Tier-2 integrations (Trino,
    Spark,
    dbt).
- README documents three deployment modes (embedded core, optional Arrow Flight
  SQL server, future distributed) and clarifies that Flight SQL is
  single-process.
- ROADMAP condensed from ~811 to ~100 lines, removing stale historical
  benchmarks.
- **Flight SQL executes DDL and DML inside `GetFlightInfo`** — ADBC cancels the
  follow-up `DoGet` for DML, so the statement would otherwise never run.
- **`BenoDbTableProvider::insert_into`** — `INSERT INTO` now writes and
  commits the rows, so they are immediately visible to subsequent scans.
- **Flight SQL startup loads `CatalogConfig` and `BDB_WAREHOUSE`** so
  `CREATE TABLE` lands in the instance's catalog.
- **`Table::checkpoint_async`** — an async WAL checkpoint safe to call from
  within a Tokio runtime (the sync `checkpoint` uses `blocking_lock`).
- **`Catalog` trait** gains `create_namespace` and `drop_table` (default no-ops;
  implemented for REST, JDBC, Glue, Hive, and Unity).

### Security
- **SQL injection fix (A03)** — the DDL/maintenance interception layer no longer
  interpolates untrusted identifiers into SQL; statements are parsed and
  dispatched through the core `Table` API.
- **SSRF guard (A10)** — `BDB_SSRF_GUARD` blocks requests to link-local,
  private, and non-public endpoints, including Azure/GCP metadata endpoints and
  IP-literal hosts.
- **Dependency-advisory tracking plan (A06)** — documented in
  `docs/DEPENDENCY_RISK.md`.
- **Stateless API-key + JWT auth** — the search gateway, Qdrant, and Flight SQL
  reject unauthenticated requests by default (see `src/core/auth.rs`).

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Inner-product vector search returned the *least* similar results** — the IVF
  coarse search computes cluster distances via `gpu::compute_distance`, whose
  CPU fallback returned `+dot` for `InnerProduct` while the explicit fallback and
  the flat scan use `-dot` (smaller = more similar). A query was therefore routed
  to the *least* similar clusters. Fixed in `compute_cpu` and in the CUDA, Metal,
  and WGSL `inner_product_kernel`s (all now negate). On `lastfm-64-dot`
  BenoDB's recall@10 went from **0.065 → 0.712**.
- **`DistDot` did not normalize** — the HNSW inner-product distance was
  `(1 - dot).max(0)`, which is not a metric, so the hnswlib-style
  neighbour-selection heuristic built a graph dominated by high-norm hubs and
  recall collapsed on unnormalized vectors. It now computes `1 - cosine`
  (inner product on L2-normalized vectors), which is what the `hnsw_rs` crate's
  `DistDot` expects.
- **`DistL2` scalar fallbacks returned the squared distance** — the `f64`/`i32`/
  `u32`/`u16`/`u8` impls omitted the `.sqrt()` the `f32` impl has, so the
  reported distance was inconsistent across element types.
- **IVF centroid routing used L2 for the Cosine metric** — `find_closest_centroid`
  mapped `L2 | Cosine => l2_distance_squared`, but the engine does not
  L2-normalize on insert, so cosine queries were routed by L2 while the HNSW
  graph used true cosine. Cosine now routes by `cosine_distance`.
- **The search gateway treated the ES `_count` endpoint as a write** — the
  read-shaped-POST allowlist matched `/count` but not `_count`, so a read
  required the `admin` role. Extracted into a tested `is_write_request` helper.
- **ClickHouse could not load nullable Parquet columns** — the SQL adapter built
  non-nullable ClickHouse types from the Parquet schema, so a nullable column
  (e.g. NYC TLC's `passenger_count`) failed with "Unable to create native array".
  Nullable Parquet fields now map to `Nullable(...)`.
- **Quickstart container had an unsafe default network posture** — the search
  images defaulted `BDB_QDRANT_BIND=0.0.0.0` and the quickstart compose
  published `9200`/`6333`/`50051` on all host interfaces with no credentials
  (the server fails closed, so it would exit rather than serve). The image
  defaults are now loopback, the quickstart publishes on `127.0.0.1` only, and
  it sets a local dev `BDB_API_KEY`.
- **`CREATE INDEX ... USING <algorithm>` silently ignored most algorithms** —
  the engine's parser accepts `CREATE INDEX` but **drops the `USING` clause**
  (`ci.using` is always `None`), and the mapped set was only `hnsw*`/`bm25`, so
  every other algorithm (including `json_path`, `hnsw_pq`, `bloom`,
  `csr_graph`, `composite_bitmap`) became a scalar Bitmap. The algorithm is now
  read from the raw SQL via the shared `IndexAlgorithm::from_name`, so every
  engine algorithm is reachable from DDL. A trailing `WITH (paths = '$.a,$.b')`
  (which the generic dialect also rejects) is stripped and hand-parsed to supply
  the JSON paths a `json_path` index needs.
- **Flaky crash at interpreter exit on GPU workloads** — a background index
  build (which may use the GPU) could still be running on a tokio worker when
  the runtime was torn down, faulting the worker. `Table` background-task queues
  are now registered globally and **drained at exit** (bounded, via the Python
  `atexit` handler `benostreamdb.shutdown_gpu`), and hardware GPU backends are
  leaked on drop so cudarc never releases a CUDA resource after the driver has
  deinitialised. Repeated GPU exit runs went from ~2-4/10 crashes to 0/12.
- **Spark connector did not compile on Spark 4.0/4.1** — the shared
  `spark-4` catalog marked `listProcedures` as `override`, but that member only
  exists in Spark 4.2 (it is absent in 4.0/4.1 and abstract from 4.2). Dropping
  the `override` modifier (legal when implementing an abstract member and a
  plain new method on 4.0/4.1) makes one source root build against every 4.x
  minor. Verified with the offline `mvn test` matrix on 3.5/4.0/4.2.
- **Spark connector did not compile on Spark 3.5 (Scala 2.12)** —
  `BenoDBCatalogFunctions` used `view.mapValues`, which does not exist on
  Scala 2.12's `IterableView`; replaced with a plain `map`.
- **Dead Spark JNI stubs removed** — `queryIndexIn` (always returned `{}`) and
  `commitPositionDeletes` (a no-op) had no callers: the connector prunes with the
  SQL that `openQuery` plans and commits deletes as predicate removals. Both the
  native functions and their `@native` declarations are gone, and the Spark docs
  now describe the real pushdown path.
- **Compiler/clippy warnings cleared** — an unreachable `java.math.BigDecimal`
  arm in the Spark filter literal builder (already covered by `java.lang.Number`),
  plus `clippy::useless_vec`, `clippy::manual_is_multiple_of`, and
  `clippy::large_enum_variant` in `bench_throttling` / `iceberg_rest`.
- **Graph table functions assumed the default catalog** — `resolve_table` looked
  up an unqualified / 2-part name only in the session's default catalog, so a
  table registered under a different catalog (e.g. the dbt adapter's `database`)
  was reported "not found". It now falls back to searching every catalog/schema
  for the table name.
- **Graph functions assumed `source`/`target` column names** — the Python
  `Table.pagerank()` / `personalized_pagerank()` / `shortest_path()` wrappers
  hard-coded `source`/`target` in their generated SQL, so an edge table using
  `src`/`dst` (or any other convention) failed. They now auto-detect the
  endpoint columns via `edge_endpoint_columns()`. The core
  `Table::graph_neighbors` / `shortest_path` / `connecting_paths` gained
  `_with_columns` variants (and `subgraph_edges_with_columns`), and the Python
  `core_*` bindings expose optional `source_column`/`target_column`, so every
  graph entry point can name its endpoints explicitly.
- **Ingest RAM back-pressure could block a writer forever** — the high-water
  check compared *absolute* process RSS against `BDB_MAX_INGEST_RAM_GB`, so once
  the process baseline (a prior test in the same process, caches, the runtime
  itself) was already at/above the cap and no background task could reclaim it,
  `write` spun indefinitely. The check is now baseline-relative (it bounds the
  engine's *growth* since the write began) with a bounded fail-open grace
  (`BDB_INGEST_BACKPRESSURE_GRACE_SECS`, default 60s) that logs an error and
  proceeds when RSS is stuck above the cap for reasons the write cannot relieve.
  The soak suite's memory-backpressure test now completes instead of hanging.
- **`graph_betweenness_centrality` panicked** — the result builder indexed the
  score map with `cb[&node]` for every node, but only intermediate vertices
  have an entry, so any graph with a non-intermediate node aborted with
  "no entry found for key" (a NO_PANIC_POLICY violation). Missing nodes now
  score `0.0`.
- **`vector_to_binary` / `vector_to_sparse` rejected `List` inputs** — both
  required `FixedSizeList`, so a `::FLOAT[]` cast failed ("could not cast array
  of type List(Float32) to FixedSizeListArray" / "Expected FixedSizeListArray").
  They now accept both layouts; `sparse_to_vector(vector_to_sparse(v))`
  round-trips correctly.
- **Vector aggregate UDFs over table columns** — `vector_sum`, `vector_avg`,
  `centroid`, `vector_median`, `vector_stddev`, `vector_min`, `vector_max` all
  failed on real tables: the `count` state field was declared as
  `List(Float32)` while the accumulator emits `UInt64`, and scan batches
  carried the table schema's nested Iceberg metadata (`iceberg.id`) while the
  plan's schema is metadata-free, so DataFusion's aggregate state coalescing
  panicked inside arrow's `coalesce` kernel. The scan now rebuilds batches
  against the plan schema (casting away nested field metadata), and the count
  state field is `UInt64`. All seven aggregates verified with correct values.
- **Vector UDF signature/return-type bugs** — `vector_add`/`vector_sub`/
  `vector_mul`/`vector_concat`/`subvector` declared scalar `Float32` arguments
  (rejecting every list-typed call) and `l2_normalize` plus the element-wise
  ops declared the input type while producing `FixedSizeList(Float32)`, tripping
  DataFusion's result-type assertion. Signatures now accept list arguments and
  the implementations emit `List(Float32)`.
- **dbt adapter: graph macros were never executable** — `subgraph`,
  `personalized_pagerank`, and `connecting_paths` used
  `map('format', "arrow_cast(%s, ...)")`, which Jinja applies in the wrong
  direction (the item becomes the format string), raising "not all arguments
  converted during string formatting". Replaced with a shared
  `_bsdb_arrow_array` helper. `pagerank` also omitted the `UInt64` casts on
  source/target that every other graph macro applies, so it failed with
  "Expected UInt64Array for sources". The CI test had hardcoded the rendered
  SQL, which is why neither bug was caught.
- **dbt adapter: SQL guard vs. dbt-issued scripts** — the engine's
  `sanitize_sql` rejects `;`/`--` anywhere; the adapter now strips `--` line
  comments (quote-aware) and a single trailing `;` before execution while still
  rejecting embedded semicolons (multi-statement protection preserved).
- **dbt adapter: drop-then-create cycle** — the embedded session starts with an
  empty relation cache, so `load_cached_relation` never saw warehouse-resident
  tables and the drop was skipped, leaving `Table already exists`. The `table`
  materialization now always issues an idempotent `drop table if exists`.
- **Engine DDL: quoted identifiers and `DROP TABLE IF EXISTS`** — `split_three`
  / `split_db_schema` now strip identifier quoting (dbt renders fully-quoted
  names), which previously leaked `"` into warehouse paths and broke catalog
  resolution; `DROP TABLE IF EXISTS` tolerates an unresolvable catalog path and
  deletes the underlying data (mirroring the FFI `dropTable`), so re-created
  tables start clean.
- **`SHOW TABLES` listed the `.keep` namespace placeholder** — `list_subdirs`
  (`src/core/ffi.rs`) now skips dot-prefixed entries, so the `CREATE SCHEMA`
  `.keep` marker no longer surfaces as a table in Trino/Spark `SHOW TABLES`
  (covered by `list_subdirs_tests::hidden_keep_marker_is_not_listed`).
- **H1 — write/WAL atomicity**: `write_buffer` and `pending_wal_tx_ids` unified
  into a single `pending_writes: Arc<RwLock<Vec<PendingWrite>>>` so a batch and
  its WAL transaction id are always taken together at flush time, structurally
  guaranteeing idempotent WAL replay.
- **H2 — `truncate_async()` race**: added a table-wide `maintenance_lock`
  (`tokio::sync::RwLock`); writes take a read lock while `truncate`,
  `rewrite_data_files`/compaction, `vacuum`, `delete`, `add_index`/`drop_index`,
  `update_schema`, `rollback_to_snapshot`, and `remove_orphan_files` take a
  write
  lock, preventing concurrent writes from being silently discarded.
- **H3 — destructive truncate error suppression**: `truncate_async()` no longer
  substitutes an empty manifest on load failure; the error is propagated.
  `flush_async` likewise propagates manifest-load errors instead of
  `unwrap_or_default()`.
- **Vacuum fail-closed**: `vacuum()` aborts (rather than deleting every data
  file) when a manifest version or its entries cannot be read, including during
  re-validation.
- **Orphan cleanup preserves delete files**: `remove_orphan_files` now treats
  position/equality delete files referenced by the manifest as live, so they are
  no longer reaped.
- **`ManifestManager::load_all_entries` relativizes inline manifest entries**:
  entries stored directly in the manifest JSON (e.g. after a `relocate_table`)
  are now normalized against the table URI, matching the Avro-entry handling.
  Without this, an absolute inline `file_path` reached the writer, whose
  `finish_indexing` derived a bogus nested `file:` output path.
- **Equality-delete read failures propagate**: `HybridReader` now returns an
  error instead of warning-and-continuing when an equality delete file cannot be
  read.
- **Lock robustness**: an unparseable lock payload is now treated as expired
  (with a warning) instead of being silently ignored.
- **Graph UDAFs are mode-invariant again**: DataFusion fans an aggregate out
  over `target_partitions` input partitions, and every empty partition emits a
  partial state whose scalar arguments are the accumulator defaults. The graph
  UDAFs adopted those defaults unconditionally in `merge_batch`, so a late
  empty partial could clobber the real arguments (e.g. `directed=true` reset to
  `false`, or `node2=3` reset to `0`) and the result depended on the
  non-deterministic merge order. `GraphAccumulatorBase::state_has_edges` now
  lets each UDAF skip scalar-argument adoption for empty partials.
- **`SubgraphView`/`CachingGraph`/`MmapCsrGraph` report `all_nodes`/`num_edges`**:
  the CSR-backed graph views previously fell back to the trait defaults
  (empty/zero), so global algorithms (`triangle_count`, `degree_centrality`,
  `pagerank`, `connected_components`, …) returned different answers in
  `out_of_core`/`cached`/`auto` than in `in_memory`. They now mirror
  `SimpleGraph`'s source-node semantics.
- **`CachingGraph::get_neighbors_into` caches only the appended slice**: it
  previously cached the caller's whole append buffer, so a reused scratch
  buffer could poison later cache hits.
- **`graph_preferential_attachment` uses one degree definition**: the
  retained-edges and resolved-graph branches now both count undirected degree.
- **Sparse row hydration no longer reads the whole Parquet file**:
  `fetch_rows_with_distances` read the entire file (up to 500 MB) into
  `BLOCK_CACHE` to return a handful of rows. A kNN/BM25 query hydrating 10 of
  100k rows now uses Parquet row selection instead, so it reads only the needed
  rows. This is the dominant cost of a gateway-style vector query (the search
  gateway's kNN path hydrates the top-k payloads). Small files (< 64 MB) are
  still cached whole: row selection reads whole row groups anyway, so caching a
  small file is strictly cheaper than re-reading it per query (this restores the
  ~10x kNN throughput regression the sparse-only guard introduced on small
  tables).
- **Ingest RAM back-pressure no longer deadlocks on caller-held memory**:
  `write_with_durability_async` compared *process* RSS against
  `max_ingest_ram_gb`, so a caller holding a large frame (e.g. a 1M-row Python
  DataFrame) pushed RSS over the limit and the write blocked forever — the
  caller cannot free the frame until the write returns. `Table` now has a
  `caller_reserved_bytes` accounting, set automatically by the Python `write`
  bindings from the incoming frame and by the JNI `appendBatch`/`mergeRows`
  from the Arrow batch, that is subtracted from RSS so the engine
  back-pressures on its own memory only. The ANN harness also writes in chunks.
- **Trino connector packaging**: the connector now runs in the stock
  `trinodb/trino:468` image. Fixed the SPI-version mismatch (compiled against
  Trino 468, updating the changed `ConnectorMetadata` signatures), the nested
  plugin ZIP (flattened), the host-glibc native lib (manylinux_2_28 build, with
  `arrow/pyarrow` gated behind the `python` feature so the JNI build does not
  link libpython), the non-serializable transaction handle (now an enum), the
  missing `libstdc++` (copied from a UBI stage for Arrow's JNI lib), and Arrow
  14's `MemoryUtil` reflection on Java 23 (`--add-opens` in `jvm.config`).
- **Trino connector surface area**: exercised the full connector through Trino
  468 (23/23 checks). Fixed a `NullPointerException` in `applyFilter` for
  single-value equality predicates (Trino 468's `ConstraintApplicationResult`
  rejects a null `ConnectorExpression`; now passes `Constant.TRUE`). Added a
  hidden `_bsdb_row_id` column (the Iceberg `$row_id` pattern) so the merge row
  id is not one of the data columns, switched the merge sink to the SPI
  `MergePage` helper, ordered merge deletes before inserts, and overrode the
  4-arg `beginMerge`. Implemented `CREATE SCHEMA` and `DROP TABLE` (native
  `createSchema`/`dropTable` over the object store). Verified: metadata
  (`SHOW`/`DESCRIBE`/`SHOW CREATE TABLE`/`information_schema`), reads,
  predicate pushdown (`=`/`<`/`IN`/`BETWEEN`), aggregates, `EXPLAIN`, `CTAS`,
  `INSERT … VALUES`/`SELECT`, `DELETE`, `MERGE`, `CREATE SCHEMA`, `DROP TABLE`.
- **Trino `MERGE` is fully supported** (all Trino clauses: `WHEN MATCHED THEN
  UPDATE`/`DELETE`, `WHEN NOT MATCHED THEN INSERT`, multi-clause and `AND`
  conditions). The `UPDATE` branch was previously a silent no-op: Trino's
  planner compares `ColumnHandle`s across separate `getColumnHandles()` calls
  (`QueryPlanner.planMerge` does `mergeCaseSetColumns.indexOf(dataColumnHandle)`),
  and the connector's handles had no `equals`/`hashCode`, so the lookup always
  missed and the planner fell back to the pre-update target row (and to `NULL`
  for `INSERT`). Every connector handle type now implements value equality.
  Verified end-to-end with value assertions: `UPDATE` writes the new value,
  `DELETE` removes the row, `INSERT` writes the source values, and a conditional
  clause is correctly skipped. The hidden row-id column now carries the primary
  key's own type (numeric, `VARCHAR`, or boolean), and the delete predicate is
  quoted for strings, so non-numeric keys work too.
- **Trino `DROP TABLE` now removes the table from `SHOW TABLES`**: the native
  `list_subdirs` derives names from the objects actually present instead of
  `list_with_delimiter`'s common prefixes, so a local filesystem's leftover empty
  directory no longer makes a dropped table reappear. `dropTable` also
  invalidates the manifest caches (`ManifestManager::invalidate_caches`) so a
  `CREATE TABLE` immediately after a `DROP TABLE` no longer reports "already
  exists" (the `LATEST_VERSION_CACHE`/`MANIFEST_CACHE` entries have short TTLs
  but were not cleared on drop). Covered by Rust unit tests
  (`core::ffi::list_subdirs_tests`).

### Tests
- `tests/test_index_lifecycle_invariants.rs` — indexes survive **compaction** and
  **snapshot rollback**, `DROP TABLE` removes index files, and `vacuum` removes
  orphaned index files.
- `tests/test_h1_h2_concurrency_regression.rs` — H1/H2/H3 regression coverage
  (truncate-vs-write race, `PendingWrite` atomicity under parallel writers, safe
  error bubbling).
- Orphan-cleanup-preserves-delete-files, `commit_synced_snapshot`
  reconciliation,
  and vacuum fail-closed tests.
- `tests/test_catalog_ddl.rs` — 28 tests covering every statement group, error
  cases, idempotency, whitespace robustness, and the `SET`/`SHOW` allowlist.
- `tests/test_vector_aggregates.rs` — 5 tests for the new aggregates and UDFs.
- `tests/python/test_vector_aggregates.py` — correctness of the Python helpers
  against numpy (vector aggregates) and hand-computed references (BM25/TF-IDF).
- `server/flight_sql/tests/test_flight_randomized_workload.py` — a randomized
  differential workload over the wire (INSERT/DELETE/OPTIMIZE/VACUUM/index/PK),
  asserting the visible id set matches an independent model after every step.

### Benchmarks
- **Full plan dataset matrix.** The benchmark suite now covers the datasets the
  plan calls for, all under the shared Docker envelope: vector — all eight
  ANN-Benchmarks sets (`sift`, `gist`, `fashion-mnist`, `mnist`, `glove-100`,
  `glove-200`, `nytimes`, `lastfm`); lexical — BEIR `scifact`, `nfcorpus`,
  `arguana` (plus the `scifact` hybrid RRF run); graph — SNAP `web-Google`,
  `roadNet-CA`, `com-LiveJournal` (500k-edge slices) against NetworkX and Neo4j
  GDS; SQL — ClickBench, TPC-H `lineitem`, and NYC TLC. `docker_bench.sh` gained
  `--datasets` (vector), `--graph-edges-host` (real edge lists), and
  `--sql-parquet-host`/`--sql-query`/`--sql-dataset` (real Parquet + query).
- **BEIR lexical/hybrid comparisons now run under the same Docker envelope.**
  The BEIR harness (`benchmarks/beir/run.py`, `run_hybrid.py`) is wired into the
  shared-envelope matrix as `docker_bench.sh --workload beir`: BenoDB,
  Tantivy, and the server-backed OpenSearch all run in containers under one
  `--cpus`/`--memory` profile (previously BenoDB/Tantivy ran in-process on
  the host while OpenSearch ran in a separately-sized container, so the
  comparison was not resource-matched). BEIR is CPU-bound (Okapi BM25 has no
  GPU path; the hybrid dense half is an HNSW query), so there is no GPU pass and
  every engine reports `backend: cpu`. The harness gained `--data-dir` (for the
  read-only mount), an auto-download of the BEIR corpus when absent, a
  self-describing `Resource Envelope` line, and a per-engine `backend` field
  (the backend the algorithm actually ran on). Each engine also emits a
  competitor-schema JSON record (`--json-dir`), which `generate_summary.py`
  rolls into the consolidated benchmark report as a table alongside the
  vector/graph/SQL rows. CI runs the embedded `benostreamdb,tantivy` baseline on
  the single runner.
- **The GPU pass now runs every engine.** `docker_bench.sh --gpu`/`--both` runs
  the same engine set as the CPU pass instead of only the GPU-capable ones, so
  the CPU-only competitors (pgvector, LanceDB, OpenSearch, Neo4j CPU GDS,
  DuckDB) run on CPU inside the GPU container under the same envelope. This
  makes the GPU/no-GPU distinction explicit in the results rather than hiding
  it. Restrict with `--gpu-engines` for a smaller pass.
- **LanceDB is reported with both of its ANN algorithms.** The vector adapter
  now runs LanceDB's **default** disk-ANN index (IVF_PQ, `lancedb`) *and* its
  scalar-quantized HNSW variant (`lancedb_hnsw`), instead of only the
  HNSW-shaped one. On the 20k SIFT run the default IVF_PQ index reaches
  recall@10 0.492 vs 0.924 for HnswSq — reporting only the HNSW variant
  overstated LanceDB's recall. The BEIR hybrid adapter also builds the IVF_PQ
  index (its docstring claimed a vector index but none was created).
- **Docker competitor matrix runs end-to-end.** The shared-envelope runner
  (`benchmarks/competitors/docker_bench.sh`) now builds and runs every
  participant — FAISS, hnswlib, LanceDB, pgvector, OpenSearch, and
  BenoDB — under one `--cpus`/`--memory` profile. Fixes: `.dockerignore`
  no longer excludes the harness; the runner image installs `build-essential`
  (hnswlib builds from source) and `opensearch-py`; the runner logic moved to
  `run_bench.sh` (YAML folding mangled the inline compose `command:`);
  pgvector's `CREATE INDEX` inlines its integers (DDL cannot take bind
  parameters); the OpenSearch adapter uses `knn_vector` mappings and the
  `query.knn` search shape; and the rollup only includes results written during
  the current run. The BenoDB harness now emits the same JSON record as
  the competitors (previously it wrote markdown into a `.json` path, so the
  rollup silently dropped our engine), so BenoDB appears in the rollup
  with its index size.
- **Like-for-like vector comparison.** The competitor adapters return ids only
  (no payload fetch), so the rollup now reports BenoDB's *pure-index*
  number rather than its full search+row-fetch number, and LanceDB projects
  only `id` in its search. Previously the rollup compared BenoDB's
  full-search QPS against the competitors' search-only QPS.
- **cuGraph on Blackwell.** The `cugraph-cu12` wheels have no sm_120 kernels;
  the GPU runner now installs `cugraph-cu13`, and the adapter sets
  `renumber=True` and `rmm.reinitialize(managed_memory=True)`. Verified against
  NetworkX (max abs diff 2.6e-06, identical top-5). `networkx` now pulls in
  `scipy`.
- **cuGraph now runs through the normal compose path.** The harness applied
  `RLIMIT_AS` (the RAM envelope) to every engine, but CUDA/RAPIDS managed memory
  reserves far more *virtual* address space than physical RAM, so the `dlopen`
  of `libcugraph.so` failed with a misleading "cannot open shared object file".
  `apply_envelope` now skips `RLIMIT_AS` for GPU engines (`cugraph`, or any
  `--device gpu` run); the container cgroup
  (`deploy.resources.limits.memory`) already enforces the physical RAM envelope.
  The `docker run` workaround in `docker_bench.sh` is removed, and the GPU pass
  now builds the base runner image before the GPU image (the GPU image is
  `FROM bsdb-bench-runner:latest`, so a stale base shipped an old harness).
- **Matrix wheels are manylinux.** `--build-wheel` now builds with
  `maturin --zig --compatibility manylinux_2_28`, so the wheel loads on the
  slim runner image regardless of the host's (newer) glibc. The release
  pipeline already ships manylinux wheels via `maturin-action`.
- **Trino SQL competitor.** `_sql_trino` connects to a `trino` compose service
  (Hive connector, file metastore) and registers the shared Parquet as an
  external table `t`, so the shared SQL runs unchanged. Config in
  `benchmarks/competitors/trino/etc/`.
- **Iceberg / Delta round-trip harness.** `benchmarks/iceberg_roundtrip/run.py`
  writes a table with BenoDB (Iceberg) and reads it back through Spark or
  Trino (Iceberg), or compares against Delta Lake — the Tier-2 table-format
  interop baseline.

## [0.11.1] - 2026-09-29

### Added
- **GPU-Native Index Construction crate (`benostream-gpu-ann`) (A11 Complete)**
  —
  A standalone, community-ready Rust library delivering high-performance
  GPU-native
  approximate nearest neighbor (ANN) vector indexing. Designed from first
  principles
  to target all three major GPU execution backends: NVIDIA CUDA (via `cudarc`
  and
  dynamic NVRTC runtime compilation), Apple Silicon Metal (via `metal-rs`), and
  cross-platform AMD/Intel/Vulkan GPUs (via `wgpu` and optimized WGSL compute
  shaders),
  with an automatic fallback to AVX2/NEON Rayon CPU SIMD.
  - **Stage 1 (GPU IVF-Flat)**: Coarse Voronoi k-means partitioning with
    parallel GPU
    centroid scans and flat cluster search, bypassing graph construction
    entirely.
  - **Stage 2 (GPU-Accelerated HNSW)**: Solved the long-standing roadmap
    challenge
    without forking `hnsw_rs`. Owns flat contiguous memory buffers natively in
    Rust
    and offloads multi-layer candidate frontier distance evaluations to GPU
    shaders.
    Achieves **100% Recall@10** on active RTX 3090 hardware (`WGPU_Default`).
  - **Stage 3 (GPU-Native CAGRA)**: Fixed-degree regular graph (`[N *
    graph_degree]`)
    engineered specifically for GPU memory hierarchy and single-transaction
    coalesced
    warp memory loads. Features GPU Voronoi clustering, GPU 2-hop neighbor
    refinement
    (NN-Descent iterations), and anisotropic edge pruning. Achieves **96.75%
    Recall@10**.
  - **Unified Public API**: Provides `VectorIndex`, `IndexBuilder`, and
    `Algorithm`
    abstractions with 100% bidirectional CPU ↔ GPU interoperability. An index
    built
    on CPU can be queried on GPU, and an index built on GPU can be queried on
    CPU.
  - **Comprehensive Metric Parity**: Strict differential parity verified across
    all 6
    distance metrics (L2, Cosine, InnerProduct, L1, Hamming, Jaccard) within
    $10^{-4}$
    relative numerical tolerance and self-match rankings.
  - **No-Panic Fuzz & Soak Hardening**: Includes a randomized adversarial fuzz
    suite
    (`tests/test_fuzz_no_panic.rs`) verifying total ordering and graceful error
    handling
    under non-finite/adversarial floats (NaN, Inf, zeroes, dimension mismatches,
    sparse
    filters), alongside a sustained high-throughput soak harness
    (`tests/test_soak.rs`)
    verifying zero memory or VRAM handle leaks.
  - **Product Integration**: Wired directly into root `Cargo.toml` with feature
    forwarding
    (`cuda`, `wgpu`), with `ComputeContext::to_gpu_ann_context()` and
    `VectorMetric`
    bi-directional conversions.

## [0.11.0] - 2026-09-28

### Added
- **Index preload (`Table::preload_indexes_async`)** — warms the read-path
  caches (HNSW/IVF vector, inverted/BM25, CSR graph, manifest/PARQUET metadata)
  at table-open time so the first query is served from memory instead of the
  object store — the Dgraph-style "in-memory posting list" residency, but on
  demand. `PreloadOptions` takes an explicit `max_memory_bytes` budget: indexes
  are warmed into RAM until the budget is exhausted, then the remainder spills
  into the mmap disk cache (`BENOSTREAM_DISK_CACHE_DIR`, `MADV_RANDOM`) for
  out-of-core serving. The bounded moka caches evict by LRU/TinyLFU + TTI, so
  overflow simply evicts the least-recently-used entries. Type filters
  (`include_vector` / `include_inverted` / `include_graph`) and idempotent
  re-warm are supported. Exposed via `Table.preload_indexes(...)` in Python.
  The `benostream-search` gateway calls it on open, controlled by
  `BENOSEARCH_PRELOAD` (default on) and `BENOSEARCH_PRELOAD_GB` (default 4 GiB;
  overflow spills to disk). 5 tests cover budget, disk spill, correctness,
  idempotency, and type filters.
- **Wikipedia section extraction (`ingest_wikipedia --sections`)** — extracts
  every `== Section ==` header with byte ranges so a downstream build can carve
  full wikitext into a 3-tier dataset (article → section → section text). The
  regex is now multiline and the extraction is per-page, fixing two bugs: the
  non-multiline anchor only matched a page's leading header, and the running
  `end_byte` state accumulated across pages, corrupting every section's range.
- **3-tier Wikipedia build pipeline (`scripts/build_three_tier.py`)** — a single
  end-to-end, idempotent script with resumable stages (`download`, `parse`,
  `merge`, `tier`, `embed`, `load`): fetch the enwiki XML chunks, run
  `ingest_wikipedia --sections --full-text` in parallel, merge the per-worker
  parquets, build the articles / sections / section_texts tiers, compute GPU
  SentenceTransformer embeddings over section text, then load into BenoDB
  with an edge table (CSR) + HNSW and preload the index caches. It replaces the
  earlier separate `embed_sections.py` and `load_three_tier.py` helpers.
- **CSR-backed `subgraph()` / `graph_neighbors()` fast path.** `Table.subgraph`
  and `Table.graph_neighbors` now accept an optional `graph_column` kwarg. When
  a memory-mapped CSR graph index exists on that column, the multi-hop BFS runs
  in Rust over `MultiSegmentCsrGraph::get_neighbors` (bounded, visited-set)
  instead of the SQL `bfs_visited` path, which re-materialized the entire
  deduplicated symmetric adjacency (`SELECT DISTINCT src,dst ... UNION ALL
  SELECT DISTINCT dst,src ...`) to parquet on every call. On the 383M-edge wiki
  demo this turns a ~100 s-class 1-hop `subgraph()` into a sub-second call.
  `subgraph(..., graph_column=...)` returns the induced edges with payload
  columns preserved. The CSR is forward-directed; for `directed=False` a reverse
  CSR is used when the table has a graph index on the other endpoint column,
  otherwise the call transparently falls back to the SQL path so undirected
  results are unchanged. The default (`graph_column=None`) is byte-for-byte the
  old behaviour.
- **`Table.has_graph_index(column)`** — reports whether a CSR graph index exists
  on a column, so callers can opt into the fast path.
- **Shared CSR loader** `python::helpers::load_multi_csr` — one implementation
  of the manifest → mmap → `MultiSegmentCsrGraph` block, now used by
  `GraphAPI`, `Table.subgraph`, `Table.graph_neighbors` and `Table.drift_search`
  (previously copy-pasted in three places).
- **Graph RAG uses the CSR fast path.** `graph_rag_search` (local mode) now
  routes its induced-subgraph extraction through the CSR when the edge table has
  a graph index on `source` and no relation/time filters are requested, with a
  fallback to the original call for tables without a CSR.
- **Max-degree truncation for CSR traversal.** `Table.subgraph`,
  `Table.graph_neighbors` and `Table.graph_rag_search` accept an optional
  `max_degree` kwarg. Nodes whose degree exceeds the cap (Wikipedia
  "super-nodes" such as `United States`) are reported but not expanded, bounding
  the frontier explosion at each hop. On the wiki demo an unconstrained 2-hop
  BFS from 5 seeds reached ~44M rows; truncation keeps it bounded.
- **Token-budget cap for CSR traversal.** `Table.subgraph` and
  `Table.graph_neighbors` accept an optional `max_nodes` kwarg, and
  `Table.graph_rag_search` accepts `traversal_max_nodes` (distinct from its
  existing output `max_nodes`). It is a hard cap on the total visited set (seeds
  included): once reached, expansion stops mid-hop. Unlike `max_degree` it
  bounds memory regardless of graph density.
- **Leiden community detection.** `Table.leiden_communities(resolution)` and the
  `leiden_communities` SQL UDAF add a connectivity-refinement phase on top of
  Louvain's greedy modularity local move, so every returned community is
  internally connected. `Table.communities(resolution, algorithm=...)` selects
  between `'louvain'` (default) and `'leiden'`; `summarize_communities` and
  `graph_rag_search` (global mode) accept the same selector.
- **LLM-generated community reports.** `summarize_communities` accepts optional
  `llm` and `embed` callables. `llm(prompt) -> str` generates a model-authored
  report per community (stored in `report_column`); `embed(texts) -> vectors`
  embeds the reports and writes an `embedding` column with an HNSW index, making
  community reports first-class vector-retrieval units.
- **Dynamic community selection via an LLM router.** `graph_rag_search` (global
  mode) accepts `llm_router(query, community_summary) -> float` and
  `relevance_threshold`. Communities scoring below the threshold are pruned
  before descending, so irrelevant subtrees are never expanded. Without a
  router, the existing `seed_overlap`/`member_count` heuristic is used.
- **`Table.extract_graph()`.** Builds a knowledge graph from a document table
  using an LLM: `llm(prompt) -> json` returns entities, relationships, and
  claims, which are materialized as an edge table (with a graph index on
  `source`) plus an optional claims table (`subject`, `object`, `claim`,
  `source_doc`, `confidence`). Entity names map to stable uint64 node IDs via
  SHA-256, so the graph is reproducible across runs.
- **Bounded, configurable DataFusion memory.** `BenoDbSession::new(None)`
  and `Table.execute_sql` (the path the graph UDFs run on) now apply a query
  memory limit instead of leaving it unbounded, so SQL sorts/joins/aggregations
  spill to disk rather than OOMing. The limit is derived from the effective
  (cgroup-aware) memory at `DATAFUSION_MEMORY_FRACTION` of it, and is
  independently configurable via `BDB_DATAFUSION_MEMORY_GB`; an explicit limit
  still wins. Deliberately its own knob, not part of a fixed split — see
  `docs/RESOURCE_LIMITS.md`.
- **CSR-backed community detection.** `Table.communities()` now runs Louvain or
  Leiden over the memory-mapped CSR when the table has a graph index, keeping
  only **O(V)** state resident (`community`, `degree`, `comm_tot`) instead of
  buffering every edge in RAM. On a 6M-node graph that is ~72 MB versus ~7.7 GB
  for the 383M-edge accumulator path. The SQL UDAF remains the fallback for
  tables without a CSR.
- **`Table.subgraph_nodes()` and bounded Graph RAG materialization.** New
  `subgraph_nodes(seeds, hops, ...)` returns the BFS visited node IDs without
  the edge join. `graph_rag_search` (local mode) now uses it to compute the
  neighbourhood set, and materializes induced edges only for the ranked
  `max_nodes` nodes — so peak memory scales with `max_nodes`, not the graph
  size. `summarize_communities` fetches only `(id, content, title)` instead of
  `SELECT *` over the whole document table.
- **Incremental communities with stable IDs.** `Table.communities()` and the
  new `Table.update_communities(previous=...)` now return a `community_id`
  column alongside `community`. `update_communities` warm-starts the CSR
  algorithm from a previous partition, so a graph that grows by a few edges
  does not renumber every community; unchanged communities keep their IDs.
  Without a CSR it falls back to a full recompute.
- **`build_profile()` / `is_debug_build()`** — report whether the loaded
  extension was compiled with optimisations, so benchmarks can refuse to report
  timings from a `maturin develop` (debug) build.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Binary literal parser panicked on a bare `B'` prefix (fuzz-found).**
  `parse_binary_vector` sliced `&trimmed[2..trimmed.len() - 1]` after only
  checking that the input started with `B'`/`b'` and ended with `'`. For the
  two-character input `B'` (or `b'`, including with surrounding whitespace) the
  opening prefix and the closing quote overlap, so the slice range was reversed
  (`2..1`) and panicked with *"byte range starts at 2 but ends at 1"*. A length
  guard now rejects such inputs with a `Plan` error; `B''` (a well-formed empty
  literal) still parses. The crash input is added to
  `fuzz/corpus/parse_binary/prefix_only` as a permanent regression seed.
- **CSR graph index direction mismatch.** `add_index` registered a graph index
  under both its `src_column` and the original `column` argument, so two graph
  indexes (forward + reverse) collided in `index_configs`, clobbering each other
  and mislabeling the physical CSR files. The CSR fast path could then follow
  the wrong direction, returning a different induced subgraph than the SQL
  `bfs_visited` path. Graph indexes are now keyed solely by `src_column`. The
  on-disk format is bumped to `graph_v2`; legacy v1 files are ignored (the table
  falls back to the correct SQL path) and rebuilt in the background on open.
- **`graph_rag_search` text query against a vector column.** Passing a raw
  string query when `vector_column` is a configured embedding column previously
  routed to `search(column=<vector col>, query=<str>)` and failed with
  `No keyword/inverted index found for column 'embedding'`. It now falls back to
  BM25/keyword search on a real text column (`title`/`summary`/`content`/...),
  or raises a clear `ValueError` telling the caller to pass an embedding vector
  when no text column exists.
- **OpenSearch/Elasticsearch aggregations in `bsdb-search`.** `POST
  /{index}/_search` now accepts an `aggs` (or `aggregations`) object, compiled
  to SQL and executed with DataFusion: `terms`, `histogram`, `date_histogram`,
  `range`, `filter`, `missing`, `avg`, `sum`, `min`, `max`, `value_count`,
  `cardinality`, `stats`, `extended_stats`, and nested `aggs` on bucket
  aggregations. Aggregations run over the top-level `filter`. See
  `docs/OPENSEARCH_COMPATIBILITY.md`.
- **Complete Qdrant v1.x REST API in `bsdb-search` (port 6333).** The
  Qdrant-compatible listener now implements the full surface instead of the
  three-endpoint subset: collection list/exists/get/create/update/delete and
  payload-index create/delete; point upsert, retrieve (`GET` **and** `POST`),
  get-by-id, `search`, `query` (universal query API), `scroll`, `count`,
  `recommend`, `discover`, `batch`, and delete-by-ids/filter; payload
  set/overwrite/delete/clear; vector updates; collection aliases
  (list/create/delete/rename); and the service endpoints `GET /`, `/healthz`,
  `/livez`, `/readyz`, `/telemetry`. See `docs/QDRANT_COMPATIBILITY.md` for the
  support matrix.
- **Qdrant collection metadata sidecar.** The distance metric and HNSW config
  are persisted in `_qdrant_collection.json` under the collection root, so
  `GET /collections/:name` reports the configured `distance` and `size`.
- **`benostreamdb-search/tests/qdrant_api.rs`** — an in-process conformance
  suite (axum `Router` + `tower::ServiceExt::oneshot`) covering every endpoint.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Qdrant `points_count` is now the real row count.** `GET /collections/:name`
  previously read stale manifest statistics and reported `0` immediately after
  an upsert; it now counts the effective rows (including the write buffer).
- **Qdrant search scores follow the collection's `distance`.** The engine's
  trailing distance column (squared L2 / `1-cos` / `-dot` / L1) is converted to
  the Qdrant score for the configured metric — Euclidean distance for `Euclid`,
  cosine similarity for `Cosine`, dot product for `Dot` — and results are
  ordered best-first. Previously every metric returned squared-L2.
- **Qdrant upserts overwrite by id.** Upserts are now *flush → delete-by-id →
  append* (merge-on-read via Iceberg position deletes) instead of a plain
  append, so re-upserting an id replaces the point.
- **Qdrant `GET /` returns service info** (`{title, version, commit}`) instead
  of `404`, and error/success envelopes carry the real elapsed `time`.
- **Qdrant collections index only the `vector` column.** The shared
  `open_or_create` path indexes every column (needed for OpenSearch BM25); the
  new `open_or_create_qdrant` path avoids building inverted indexes over payload
  columns, which made each point write rebuild indexes for columns that are
  never lexically searched.

### Changed
- **Qdrant docs are now honest.** `README.md`, `docs/INSTALLATION.md`,
  `docs/architecture.md`, `docs/index.md`, `docs/ROADMAP.md`, and
  `docs/PYTHON_VECTOR_API.md` no longer claim blanket "Qdrant-compatible"
  support; they link to the new `docs/QDRANT_COMPATIBILITY.md` support matrix.

## [0.10.0] - 2026-09-24

### Changed
- **Resource limits are now cgroup-aware and always active (serverless-safe).**
  The ingest RAM high-water mark previously defaulted to 80% of the *host's*
  physical memory (`/proc/meminfo`), so a 4 GB container on a 32 GB host got a
  ~25 GB ceiling and OOM-killed instead of throttling. `core::resources` now
  resolves the memory actually available to the process — cgroup v2
  `memory.max`, then cgroup v1 `memory.limit_in_bytes`, then host RAM, then a
  conservative 4 GiB fallback — and every memory limit is derived from it:
  `BDB_MAX_INGEST_RAM_GB` and `BDB_INGEST_MEMORY_BUDGET_GB` default to 80% of
  it,
  and `BDB_INDEX_BUILD_CONCURRENCY` scales as one build per ~8 GiB (capped at
  the
  CPU count, at least 1). The "off unless configured" semantics are gone: an
  unset or non-positive variable now means "use the derived default", never
  "disable the guard". `BDB_MIN_FREE_DISK_GB` defaults to 1 GiB, and
  `BDB_INDEX_BUILD_CONCURRENCY=0` no longer re-enables unbounded fan-out.
  `HeapTrimPolicy::from_budget_or_env` always returns a policy. See
  `RESOURCE_LIMITS.md` for how the knobs interact, with worked 4 GB → 128 GB
  examples.
- **`bincode` 1.3 → 2.x.** bincode 1.3.3 is unmaintained (RUSTSEC-2025-0141).
  The vendored HNSW dump/load path now uses `bincode::serde` with
  `bincode::config::legacy()`, which is byte-compatible with 1.3, so existing
  index dumps still load. The yanked `chacha20` (0.10.1 → 0.10.2) and `spin`
  (0.9.8 → 0.9.9) transitive crates were updated. The unmaintained `paste`
  (RUSTSEC-2024-0436) remains, pulled in transitively by `datafusion-common`
  52.x; it is a compile-time proc-macro with no runtime surface and is
  documented in `deny.toml`.
- **`cargo fmt --all` applied** across the workspace.
- **Memory guards now size from *available* memory, not total.** The value that
  derives `BDB_MAX_INGEST_RAM_GB`, `BDB_INGEST_MEMORY_BUDGET_GB`, and
  `BDB_INDEX_BUILD_CONCURRENCY` previously used the host's `MemTotal`, so on a
  shared machine the guards were sized for RAM the process could not actually
  get — the demo load was OOM-killed at ~74 GB RSS on a 121 GiB host because the
  derived high-water mark was ~102 GB. `effective_memory_bytes()` now prefers
  `MemAvailable` (Linux) for the host-RAM fallback; a cgroup limit or
  `RLIMIT_AS` ceiling is still used as-is. New `usable_memory_bytes()` exposes
  the value.

### Added
- **Disk-headroom admission limit + a single resource-limits reference.** New
  `core::resources` module: `BDB_MIN_FREE_DISK_GB` refuses a flush when a local
  table's filesystem is below the threshold, so the failure is a clear error
  *before* any bytes are written rather than a partial segment, and
  `benostreamdb_free_disk_bytes` exposes the sampled headroom. Fail-open when
  the threshold is unset or the free space cannot be queried. Every
  resource/back-pressure knob (`BDB_MAX_INGEST_RAM_GB`,
  `BDB_INGEST_MEMORY_BUDGET_GB`, `BDB_INDEX_BUILD_CONCURRENCY`,
  `BDB_MIN_FREE_DISK_GB`, and the CPU/concurrency bounds) is now documented in
  one place: `RESOURCE_LIMITS.md`.
- **No-panic gate enforced for the library.** The production `unwrap()`/
  `expect()`/`panic!` count across both crates went **289 → 0** (247 core
  library
  + 42 search library remediated). With the baseline at zero the staged
  `no-panic` cargo feature is now live: `scripts/no_panic_check.sh` runs the
  ratchet *and* `cargo clippy --features python,no-panic`, which turns the three
  restriction lints into hard errors for non-test code. The only exemptions are
  the vendored `hnsw_rs` subtree (graph invariants in the inner search loop) and
  `src/telemetry/metrics.rs` (static `prometheus` definitions with no infallible
  constructor), both module-scoped and documented in `NO_PANIC_POLICY.md`.
- **Fuzzing workspace (`fuzz/`).** Coverage-guided fuzzing (cargo-fuzz /
  libFuzzer) for the untrusted-input parsers: the dense, sparse, and binary
  vector literal parsers, the SQL string rewriters (`strip_partitioned_by`,
  `rewrite_sql_string`), and the Qdrant-compatible request bodies (whose
  `#[serde(untagged)]` enums are a classic pathological-input surface). Seed
  corpora are committed; the `Fuzz` workflow runs each target for a 5-minute
  budget on push and uploads crash artifacts. `fuzz/` is its own workspace
  root so `libfuzzer-sys` never enters the main build, and it shares the root
  lockfile to stay on the pinned toolchain. See `fuzz/README.md`.
- **Soak / stress suite (`tests/stress/`).** A maintained replacement for the
  one-off `test_oom.py` script, asserting graceful degradation under saturation:
  a low ingest RAM high-water mark must pause and resume rather than OOM
  (`test_memory_backpressure.py`), gated index builds must not starve queries
  (`test_cpu_saturation.py`), many commit cycles must stay durable
  (`test_disk_io.py`), and a mixed write/search/read churn must keep memory
  bounded over a wall-clock budget (`test_mixed_soak.py`). Skipped unless
  `BDB_STRESS=1`; run on push by the `Soak` workflow. A Rust long-running soak
  harness (`tests/soak.rs`, `#[ignore]`) provides the same coverage in-process.
- **Event-driven ingest back-pressure.** The ingest RAM high-water mark
  (`BDB_MAX_INGEST_RAM_GB`) previously blocked writers with a flat 500 ms sleep
  loop that re-read `/proc/self/status` on every iteration — wasting time when
  memory had already been freed and delaying resumption when it had not. Writers
  now wait on a `tokio::sync::Notify` signalled by the tasks that release memory
  (a segment index build finishing, or the ingest loop trimming the heap) with a
  250 ms bounded fallback poll, so they resume the instant memory is reclaimed.
  New Prometheus metrics expose the sampled RSS gauge, the back-pressure pause
  count and duration distribution, and index-build gate wait time
  (`benostreamdb_ingest_rss_bytes`,
  `benostreamdb_ingest_backpressure_pauses_total`,
  `benostreamdb_ingest_backpressure_pause_seconds`,
  `benostreamdb_index_build_gate_wait_seconds`). Covered by
  `memory_reclaimed_notification_wakes_blocked_writer`.
- **No-panic ratchet for production code paths.** `scripts/no_panic_check.sh`
  counts `unwrap()`/`expect()`/`panic!` sites in production (non-test) code via
  `cargo clippy --lib` with the restriction lints forced on, and fails if the
  count grows beyond `scripts/no_panic_baseline.txt`. Test code (`#[cfg(test)]`
  blocks and the `tests/` crates) is excluded automatically. Wired into CI as
  the `no-panic` job. A staged `no-panic` cargo feature already carries the
  `#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used,
  clippy::panic))]` attributes for when remediation completes. See
  `NO_PANIC_POLICY.md`.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **The `bsdb-search` server binary could not be built.**
  `benostreamdb-search`'s
  `main.rs` installed `dhat::Alloc` as the global allocator while the
  `benostreamdb` library installs jemalloc on Linux, so linking failed with
  "the `#[global_allocator]` in this crate conflicts with global allocator in:
  benostreamdb". Heap profiling is now opt-in behind a `dhat-heap` feature and
  the default build works. CI now runs `cargo check --bins` (and the search
  crate's bin), which would have caught this: clippy does not lint bin targets
  when a same-package lib exists, so nothing was compiling them.
- **Panics removed from the network-server binaries.** `src/bin/gateway.rs`
  unwrapped a user-supplied filter (`QueryFilter::parse(...).unwrap()` in the
  `POST /query` handler) — a malformed filter now returns 400. Also fixed: the
  gateway's store creation, mock batch construction and listener bind; the
  iceberg_rest server's bind, graceful-shutdown and metrics response;
  `bsdb.rs`'s `print_batches`; and the search server's bind/parse/signal-handler
  `expect`s. The four production bins and the search bin now carry the
  `cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used,
  clippy::panic))` gate.
- **Panics removed from the search request path.** `benostreamdb-search` had 42
  production `unwrap()` sites: `handlers/search.rs` unwrapped JSON map lookups
  and every Arrow→JSON downcast, and `handlers/{bulk,qdrant,docs,metrics}.rs`,
  `infer.rs` and `state.rs` unwrapped request data. JSON lookups now use
  `ok_or_else`/`if let`, and the Arrow downcasts (guaranteed by the
  `data_type()` match) are total — a violated invariant yields `null` instead of
  crashing the handler. The crate is now clean.
- **Panics removed from the graph UDF compute path.** All 14
  `src/core/sql/graph_udf/*.rs` accumulators unwrapped `states[i]` downcasts in
  `merge_batch`/`update_batch`; they now return
  `DataFusionError::Execution`. These run inside SQL `GROUP BY` for graph
  analytics, so a malformed state previously aborted the query with a panic.
- **Panics removed from the manifest decode, reader filter, and segment paths.**
  `ManifestValue::from_array` (Arrow type-invariant downcasts), the
  inverted-index
  filter's key downcasts, and the segment writer's path handling no longer
  `unwrap()`; the filter's `NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()` sites
  became `NaiveDate::default()`.
- **Panics removed from the write/index-build path.** `table/write.rs` schema
  `index_of` lookups, `index/csr_graph.rs` fixed-size reads and id
  binary-searches, and `index/build_graph.rs` edge downcasts are now total.
- **`build.rs` returns `Result`** instead of unwrapping `OUT_DIR`/file writes.
- **Unbounded concurrent index builds OOM-killed large loads.** The write path
  spawns one segment index build per flush onto the tokio runtime, whose worker
  count is the CPU count. On a 32-core workstation that meant up to 32 builds in
  flight, each holding its segment's vectors plus the HNSW/IVF/quantizer
  structures (several GB at the demo's 1 GB flush size) — the Wikipedia load hit
  **105 GB RSS** and was OOM-killed, and before that thrashed so badly that
  per-chunk time exploded 43 min → 8.65 h. Builds now go through a shared
  semaphore (`Table::index_build_gate`, default 2,
  `BDB_INDEX_BUILD_CONCURRENCY`)
  that back-pressures the writer; the bounded working set also removes the
  page-cache eviction that made the unbounded case slow, not just fatal.
- **`add_index` re-indexed every prior segment on each call (O(n²) demo-load
  OOM).** `add_index` on a non-empty table unconditionally triggered
  `backfill_indexes_async`, which rebuilt the indexes of *every* manifest entry
  via an unbounded `futures::future::join_all` — with no "already indexed" skip
  and no per-segment build gate (the single permit gated the whole task, not the
  fan-out). The demo's chunked load calls `add_index` in every fresh process, so
  each chunk re-indexed all previously loaded data: per-chunk time grew
  293s → 885s → 2071s and peak RSS climbed until the process was killed.
  Backfill
  now skips segments that already carry the required `(column, index_type)` pair
  and bounds in-flight builds with `buffer_unordered(index_build_concurrency)`,
  taking the shared build gate per segment. `prepare_demo.py` also sets the
  default device once and only applies `add_index` for columns not already
  configured (the config is restored from the manifest on open). A full
  51.8M-row node load now completes in **~45 min** (est.) at a flat **~46–56 s
  per M rows (~20k rows/s)**, versus the escalating 293s → 885s → 2071s that
  preceded the kill — see `examples/web_ui/README.md`.
- **Heap not returned to the OS at flush/build boundaries.** glibc keeps freed
  memory in per-thread arenas, so the HNSW/TQ builders' millions of small
  allocations ratcheted RSS toward the sum of every arena's high-water mark.
  Both
  the flush path and the end of each background index build now call
  `memory::trim_if_over_budget` (budget via `BDB_INGEST_MEMORY_BUDGET_GB`,
  default 8 GiB) so freed arena pages are released before the next build starts.
- **`simple_kmeans` allocated a `Vec` per vector** in the capacity-capped final
  assignment. Over millions of vectors that churned and fragmented the heap. It
  now reuses a thread-local scratch buffer, keeping the strict capacity cap.

### Security
- **PR security checks + a local AI diff review.** A new `PR Security Checks`
  workflow runs `cargo-deny` (advisories, bans, licenses, sources) and gitleaks
  on every pull request — free and secret-free. For deeper review,
  `scripts/ai_pr_review.py` is a local tool that reads the standard `OPENAI_*`
  environment variables (OpenRouter by default) and asks an LLM to look for
  *injected* vulnerabilities in a diff (backdoors, weakened checks, credential
  exfiltration, unsafe deserialization, injection, disabled security controls,
  supply-chain changes), printing findings and optionally posting a PR comment.
  It is intentionally not run in CI, so no secrets are stored.
- **`SECURITY.md` right-sized for a one-person open-source project.** The bug
  bounty program was removed, the response SLA is now explicitly best-effort,
  and only the latest release is supported (fast-moving project).

## [0.9.1] - 2026-09-23

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Metal distance kernels read past the end of the vector buffer.** The
  dispatch covers `ceil(n/256)*256` threads, but the kernels indexed rows by
  `thread_position_in_grid` with no bounds guard, so up to 255 threads read out
  of bounds. Added an `n_vectors` argument + guard to all six kernels, and
  aligned the Hamming (`!=`) and Jaccard (`> 0.0`) comparisons with the CPU/CUDA
  definition. Covered by the new macOS CI job (Apple Silicon).
- **rustdoc: `VEC_TMP_MAGIC` linked to a private item**, breaking
  `cargo doc --features python,wgpu,java`. Now plain text.
- **CUDA distance kernels launched with the wrong grid and no shared memory.**
  `CudaBackend::compute_distance` used `LaunchConfig::for_num_elems`, which
  packs
  rows into 1024-thread blocks and sets `shared_mem_bytes: 0`, but the kernels
  use one block per row with an `extern __shared__` reduction — an illegal
  memory access, not a wrong answer. Now launches `n_vectors` blocks of 256
  threads with the shared memory sized for the block. Caught by the new
  cross-backend harness.
- **CUDA JIT now works with pip's CUDA 13 wheels.** cudarc 0.13's nvrtc loader
  probes a fixed candidate list (`libnvrtc.so`, `libnvrtc64*.so`,
  `libnvrtc.so.{12,11,10,1}`) that predates CUDA 13, so `nvidia-*-cu13` wheels
  (`libnvrtc.so.13`) were never found: the probe panicked and the GPU silently
  fell back to CPU. `core::index::nvrtc` now resolves *whatever* `libnvrtc.so*`
  is installed — any version, any layout (`BDB_NVRTC_PATH`, the interpreter's
  `site-packages`, `CUDA_HOME`/`CUDA_PATH`, `PYTHONPATH`, `LD_LIBRARY_PATH`,
  system paths) — preloads the `libnvrtc-builtins` companion with `RTLD_GLOBAL`,
  and compiles the embedded `.cu` sources itself, handing the PTX to cudarc. No
  re-exec, no env-var prefix, no shim script (`scripts/create_cuda_shims.sh`
  removed).
- **Demo load resume no longer duplicates rows.** `scripts/prepare_demo.py`
  resumed from the rounded-down chunk boundary on the assumption that chunks
  commit atomically. They don't: the write path spills to a real commit whenever
  the buffer exceeds `BENOSTREAM_CACHE_GB` (default 1 GB), so a killed chunk
  leaves partial rows committed and the round-down re-wrote them. Resume now
  continues from the exact committed row count (`_resume_offset`), guarded by a
  regression test.

### Added
- **GPU acceleration for sparse vectors (dense-conversion path)**: batched
  `bsdb.sparse_l2_batch` / `bsdb.sparse_cosine_batch` /
  `bsdb.sparse_inner_product_batch` convert a sparse query plus N sparse vectors
  to dense and dispatch to the existing dense GPU kernels. Backend-agnostic, so
  it works on every backend; it pays off once the batch clears
  `GPU_DISPATCH_THRESHOLD`. Equivalence with the sparse CPU reference is covered
  by `sparse_dense_equivalence_tests`.
- **GPU-accelerated packed-binary distance (CUDA + WGPU)**:
  `GpuBackend::compute_binary_distance`
  plus packed-u8 Hamming/Jaccard kernels for CUDA (`hamming_packed.cu`,
  `jaccard_packed.cu`) and WGPU (`wgpu_binary_kernel.wgsl`, covering AMD/Intel
  via Vulkan). New batched Python API `bsdb.hamming_distance_batch` /
  `bsdb.jaccard_distance_batch` (one packed query vs N packed vectors), plus
  Metal (`mps/hamming_packed.metal`, `mps/jaccard_packed.metal`) — verified by
  the new `metal` CI job on Apple Silicon. Cross-backend harness passes on an
  RTX 3090 (`["cpu", "cuda", "wgpu"]`) and on macOS CI (`["cpu", "mps"]`).
- **Cross-backend GPU correctness harness**:
  `cross_backend_matches_cpu_all_metrics`
  runs the same vectors through every *available* backend (CUDA, Metal, WGPU)
  and asserts agreement with the **CPU reference (the gold source)** within
  tolerance. Backends absent from the machine are skipped, so the same test runs
  everywhere. Verified on an RTX 3090 with `["cpu", "cuda", "wgpu"]` across
  L2/Cosine/IP/L1/Hamming/Jaccard.
- **Native ingest orchestrator (A4)**: `Table::ingest_async` /
  `table.ingest(paths, chunk_rows, parallelism, index_all, resume)` plans
  parquet
  inputs into row-range work units, runs a bounded
  `buffer_unordered(parallelism)`
  pool where each worker builds a *private* segment (data + indexes)
  concurrently,
  and commits completed segments through the OCC manifest CAS. Completed units
  are
  recorded in a `_ingest_state.json` sidecar so an interrupted load resumes at
  the
  unit boundary. Returns a report (`units_total/skipped/committed`,
  `rows_ingested`, `segments`). `IngestOptions::compact_after` runs
  `rewrite_data_files` at the end so segment/manifest counts stay bounded.
  CLI: `bsdb table ingest --uri … --input … [--plan] [--chunk-rows N]
  [--parallelism N] [--index-all] [--compact]`, with `--row-start/--row-end` as
  the serverless thin-runner mode (`Table::ingest_range_async`).
  **Multi-format inputs**: `.parquet` (row-range units) plus `.csv`, `.json` /
  `.ndjson`, and `.arrow` / `.ipc` / `.feather` (one unit per file, streamed
  whole-file with schema inference) — all via Arrow readers already in the tree.
- **Ingest memory discipline**: `core::memory::HeapTrimPolicy` returns freed
  heap pages to the OS (`malloc_trim`) at work-unit boundaries once RSS exceeds
  a budget, so long-lived in-process loads no longer ratchet toward the sum of
  every glibc arena's high-water mark. Wired through
  `IngestOptions::memory_budget_bytes`, the `BDB_INGEST_MEMORY_BUDGET_GB` env
  var, `bsdb table ingest --memory-budget-gb`, and
  `table.ingest(..., memory_budget_gb=…)`. Allocator evaluation recorded in
  `core::memory`: glibc + `malloc_trim` chosen; jemalloc deferred; mimalloc
  rejected (static-TLS under pyo3).
- **Multi-machine ingest (A4)**: `WorkCoordinator` trait +
  `ObjectStoreCoordinator`
  backend (`core::table::coordinator`) — lease-based work stealing over the
  object store, reusing `FileBasedLock` (CAS claim + heartbeat + expiry-steal).
  `Table::ingest_coordinated_async` claims units dynamically (build in parallel,
  commit serially via the OCC CAS, release-on-failure so another node retries);
  a dead node's lease expires and its unit is stolen. Surfaces:
  `bsdb table ingest --coordinate [--lease-ttl-secs N]` and
  `table.ingest(..., coordinate=True, lease_ttl_secs=300)`. No broker, no etcd,
  no Raft cluster.

### Removed
- **Dead OpenCL kernels** (`src/core/index/opencl/*.cl`) — no `OpenClBackend`
  was ever wired into `ComputeBackend`.

### Performance
- **IVF clustering is now balanced (k-means++ seeding + capacity cap).** The
  index build slowed down over successive ingest chunks because `simple_kmeans`
  seeded centroids at random, leaving dense regions uncovered: one 750k-row
  segment produced 173 clusters where the largest held ~25x the mean (604 KB vs
  443 B of row-id mappings). Since the per-bucket HNSW build is superlinear in
  cluster size, those few oversized clusters dominated Pass 3. Centroids are now
  seeded with **k-means++ (D² sampling)** and the final assignment is
  **capacity-capped** at 1.5x the mean, spilling overflow points to their
  next-nearest cluster. Regression test
  `test_kmeans_clusters_are_balanced_on_skewed_data` asserts no cluster exceeds
  the cap on a deliberately skewed dataset.
- **Out-of-core HNSW-IVF build is now parallel and skips a full file re-scan.**
  Two changes to `HnswIvfIndex::build_from_file`:
  1. The per-bucket HNSW graphs (Pass 3) were built in a **sequential** loop —
     the dominant cost of a large index build. Buckets are independent and
     bounded in size, so they now build with `rayon` (`into_par_iter`), using
     all cores.
  2. The temp vector file written by `build_vector_index` now carries a
     self-describing header (`magic` + `dim`); the builder derives the vector
     count from the file length instead of re-reading the whole file just to
     count vectors (a multi-GB read per segment). Legacy header-less files still
     work via the old full-scan path.
  Tuning knobs (no rebuild): `BDB_HNSW_N_LISTS`, `BDB_HNSW_M`,
  `BDB_HNSW_EF_CONSTRUCTION`.

## [0.9.0] - 2026-09-23

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Statistics pruning was inert — four independent faults, all fixed.**
  Per-column
  min/max never reached the planner, so only partition pruning did any work:
  1. Parquet statistics were **disabled** (`EnabledStatistics::None`) → now
  `Chunk`.
  2. The Avro manifest writer hardcoded `lower_bounds` / `upper_bounds` /
     `null_value_counts` to `Null`, and the reader rebuilds `column_stats` from
     exactly those three → added `encode_iceberg_value` (mirror of the existing
     `decode_iceberg_value`) and `bounds_avro_values`.
  3. The reader never unwrapped Avro's nullable-union wrapper:
  `parse_map_int_long`
     / `parse_map_int_bytes` matched a bare `Array`, but a `["null", T]` field
     decodes as `Union(1, Box(Array(..)))`, so every stats map silently parsed
     as
     `None` → `unwrap_nullable_union`.
  4. `BETWEEN` produced no `QueryFilter` at all (DataFusion does not lower it to
     `>= AND <=`) → added an `Expr::Between` arm.
  Result: `id >= 100` prunes 5/5 segments ("column max < filter min"),
  `id = 15` prunes 4/5, `id >= 40` keeps exactly the matching segment; query
  results unchanged.
- **Binary column statistics pruned matching rows** — the manifest writer
  encodes bounds as raw bytes (`encode_iceberg_value`), but the reader decoded
  `binary`/`fixed` bounds unconditionally to **base64**, so a `blob` column's
  stats came back as `"YmFy"`/`"cXV4"` while the filter literal was `"foo"`.
  `"cXV4" < "foo"` therefore held and the segment was pruned with
  `StatsBelowMin`, dropping the matching row (surfaced by
  `tests/all_types_index_test.rs`). `decode_iceberg_value` now treats
  `binary`/`fixed` symmetrically with `string` — UTF-8 when valid, base64 only
  as a fallback for non-UTF-8 bytes.
- **`Device.auto_detect()` raised instead of falling back** when
  `torch.cuda.is_available()` reported `True` but no usable device existed (no
  GPU, or a missing `libnvrtc`): constructing the CUDA/ROCm/Intel device now
  falls through to native probing and finally CPU rather than propagating the
  error. Previously this failed every GPU-context test on a GPU-less host with
  a CUDA-enabled torch build.
- **AWS Glue `metadata_location` is now authoritative**: Glue is the only
  catalog whose commit API cannot return a metadata location (REST/Nessie
  return it; Hive/JDBC set it directly), so the client must supply one. The
  code reconstructed it from the snapshot's `sequence-number`, which only
  matches the metadata version because `write.rs` happens to set those two
  counters equal. The writer now captures the path
  `TableMetadata::save_to_store`
  returns and sends an explicit `set-metadata-location` update; Glue prefers it,
  falls back to the old derivation with a warning, and warns rather than
  silently no-op'ing when neither is available.

### Added
- **`vector_search_scored` — ids and scores with no Parquet I/O**: new Python
  method returning `(segment_id, row_id, score)` straight from the HNSW/BM25
  index, for seed discovery, RRF fusion, and candidate reranking. Fetch rows
  only for the winners. (`Table::execute_vector_search_as_scored` and
  `HybridReader::vector_search_index_raw` already existed underneath.)
- **`EXPLAIN` now says *why* segments were pruned**:
  `QueryPlanner::might_match_condition`
  gained `classify_condition(entry, filter, emit_metrics)`, returning a
  `PruneReason` (partition below-min / above-max / not-in-IN-list, stats
  all-null / below-min / above-max / not-in-IN-list). `explain()` prints a
  ranked breakdown instead of a bare count, and suppresses metric emission so
  diagnostic EXPLAINs don't inflate the operational pruning counters.
- **Sparse query vectors as SQL maps**: the vector-search sort-expr parser now
  accepts a sparse query as a `Map<key, f32>` literal
  (`{'1': 0.5, '10': 0.3}`), in addition to the existing `Struct` form
  (`indices`/`values`/`dim`). Keys may be integer or numeric-string typed;
  entries are sorted by index and de-duplicated. A map cannot carry the vector
  dimension, so it is inferred as `max(index) + 1` — use the Struct form to
  state the true dimension.
- **OR-over-ranges pushdown (A1.6)**: `TableProvider::scan` recognises a
  same-column disjunction of ranges — `(id BETWEEN 1 AND 5) OR (id BETWEEN 50
  AND 55)`, including the lowered `a >= x AND a <= y` form — and unions the
  per-range index bitmaps to skip segments that cannot match before reading
  them. Mixed-column disjunctions are left to DataFusion, and pruning only
  happens when the column is indexed and every range yields a bitmap.
- **Row-value IN-list pushdown on the read path (A1.7)**: new
  `Table::read_pk_filter_async`, plus a `TableProvider::scan` hook, push
  `(c1, c2) IN ((..), (..))` down as a single expression and use the per-column
  inverted indexes to prune non-matching segments. The guard requires *every*
  PK column to be indexed, since a partial index would under-count matches.
- **Sparse vector Arrow IPC serialization (A1.9)**: the `ArrowType` trait was a
  zero-copy `as_bytes(&[Self]) -> &[u8]`, which a variable-length `SparseVector`
  cannot satisfy (its elements live in separate allocations). It is now an owned
  `to_bytes`/`from_bytes` pair with a self-describing little-endian encoding for
  sparse vectors; fixed-width `f32`/`u8` still `bytemuck`-cast.
  `ArrowHnsw::get_vector` returns an owned `Vec<T>`.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Score-only vector search failed / read the whole row**: projecting only the
  synthesised `distance` column built an *empty* Parquet projection and failed
  with "must either specify a row count or at least one column". An empty
  projection is now the signal to skip Parquet entirely — the reader emits the
  score straight from the index search using an explicit row count, and
  `fetch_results_by_id` short-circuits the same way. Removed a stray `println!`
  from the HNSW chunk-search hot path.
- **Vector-search column projection was ignored**:
  `HybridReader::read_rows_by_id`
  took a `columns` parameter but never used it (`_columns`), so a vector search
  projecting two columns still read *every* column of the row from Parquet. It
  now builds a projected schema and reads only what was asked for, falling back
  to the full schema when a requested name is unknown.

### Removed
- Dead code: `src/core/planner/filter.rs` and
  `src/core/planner/vector_search.rs`.
  Neither was declared as a module (`planner.rs` has no `mod filter;` /
  `mod vector_search;`) and nothing referenced them, so they were orphaned
  duplicates of the live `QueryFilter` / `VectorSearchParams` in `planner.rs`.
  Removing them is a no-op for behaviour.
- **MVCC manifest commits (lock-free)**: the global `commit.lock` is gone from
  `update_schema` — schema/index-spec evolution is now pure optimistic
  concurrency (`PutMode::Create` + rebase).
  `CommitMetadata::skip_missing_remove_paths`
  lets a writer rebase onto a newer snapshot when a candidate file was
  concurrently removed (compaction uses it, so racing compactions no longer
  abort). New `Table::snapshot_version()` exposes the monotonic snapshot id
  (also on the Python `Table`). Metrics:
  `benostreamdb_manifest_commit_rebases_total`,
  `benostreamdb_manifest_commit_skipped_removals_total`.
- **Cross-partition compaction**: `PartitionSpec::partition_batch` now applies
  the declared Iceberg transform (`identity`/`void`/`bucket`/`truncate`/`year`/
  `month`/`day`/`hour`) via the canonical `IcebergTransform`, so a merged bin
  re-partitions deterministically. `CompactionOptions::allow_cross_partition`
  (default `true`) controls whether bins may span partitions.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **`add_primary_key` / `drop_primary_key` panicked from Python** with
  "Cannot start a runtime from within a runtime": the async
  `_validate_pk_uniqueness` called the sync `read_with_columns`, which
  re-enters the Tokio runtime. It now uses the async read path.
- **Index joins returned no rows for non-int/string keys**:
  `extract_distinct_values` only handled `Int32`/`Int64`/`Utf8`, so a join on
  a date, timestamp, float, boolean, or `large_string` key produced an empty
  filter. It now derives keys via `ManifestValue::from_array` (all scalar
  types).
- **`SparseVector(indices, values, dim)` rejected plain Python lists** despite
  documenting them; it now accepts lists and NumPy arrays
  (`PyArrayLike1` + `AllowTypeChange`).
- **Partition values were the raw source value, not the transform result**:
  `partition_batch` ignored `PartitionField::transform`, so `bucket`/`truncate`/
  time partitions stored the untransformed value. Now routed through
  `IcebergTransform` (which also gained `bucket(N)`/`truncate(W)` parenthesis
  syntax and `large_string`/`Utf8View` support).
- **Manifest Avro partition type was derived from the source column**: a
  `bucket` transform yields an `int`, but the writer declared the source type
  (e.g. `string`), so the commit failed with an Avro type mismatch. The type is
  now derived from the transform.
- **Compaction dropped the Hive partition directory**: compacted files were
  written to the table root instead of `col=value/`, silently losing the
  physical partitioning. Compaction now preserves the partition path.
- **`ManifestValue::from_array` ignored `LargeUtf8`**: `large_string` partition
  columns (PyArrow's default) silently became `null`. Also added `Utf8View`,
  `Date32`, `Date64`, and `Timestamp` handling.

### Performance
- **Chunked-ingest memory is now a knob, not a wall**: demo load defaults to
  fresh-process 2M-row chunks (measured 9.5 GB peak per chunk, 2M rows/118 s);
  `--load-chunk-rows 500000` fits serverless tasks (~3-4 GB). ROADMAP gained
  the scale-out items this implies (serverless chunk orchestrator on the OCC
  manifest CAS; long-lived-process allocator discipline).
- **Out-of-core vector serving**: `DiskCache::get_mmap` now applies
  `MADV_RANDOM` to serving mmaps (HNSW graph/vectors, CSR offsets/edges/dict).
  Combined with the existing `use_mmap` default and TQ4 quantization, whole-site
  dense search runs on memory-constrained hosts with a bounded resident set.
- **Demo prep is now laptop-feasible on RAM**: `prepare_demo.py` embed streams
  per row-group (was materializing the whole slice, ~9 GB/worker), resolve joins
  per edge-chunk against one broadcast title map (was ~47 GB), and load deletes
  each embedding shard after ingesting it (bounds peak disk). Embed runs on GPU;
  default model pivoted to `all-MiniLM-L6-v2` (384-d seed-index centroids,
  ~6,000 sent/s on an RTX 3090 → ~2.5 h for 51.8M pages; bge-large-1024 measured
  279 sent/s = 50 h, impractical for a whole-site seed index).

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Allocator-stranded memory during index-heavy loads**: the whole-site node
  load (32 in-process HNSW-IVF/TQ8 builders) ratcheted RSS to 82 GB — builders
  free everything, but glibc strands freed small allocations in per-thread
  arenas (430 observed) *and* in the unreturnable interior of the main heap
  (~2.6 GB per million rows even with `MALLOC_ARENA_MAX=2`). Two-part fix:
  the Python extension now calls `mallopt(M_ARENA_MAX, 2)` at import (respects
  an explicit user value; no-op on musl/macOS), and the demo load writes the
  nodes table in **fresh-process 10M-row chunks** so the allocator high-water
  mark resets per chunk — peak RSS ~25 GB regardless of dataset size.
- **Embedding column type**: the demo pipeline wrote `LargeList` embeddings,
  which
  the vector index silently ignores (it matches `List`/`FixedSizeList` only) —
  switched to `FixedSizeList`, so the HNSW index actually builds.
- **Demo load OOM + data-loss hazards** (`prepare_demo.py`): stage `load` read
  each embedding shard with a whole-shard `pq.read_table` — a 37 GB single-shard
  run was OOM-killed by the kernel; it now streams shards in 250k-row batches
  (verified position-aligned across multi-shard/coprime-batch boundaries).
  Shard deletion moved to strictly AFTER table commit (an earlier delete-on-
  advance variant destroyed the only embedding copy). Stage `embed` now rotates
  5M-row shards (`BDB_EMBED_SHARD_ROWS` override) so load can reclaim disk
  incrementally. Covered by `tests/python/test_prepare_demo.py`.

### Added
- **Two-level Graph RAG in the Wikipedia demo** (`examples/web_ui/app.py`): the
  local-search tab now reranks with a bitmap-filtered vector search — the PPR
  neighborhood becomes an `id IN (...)` RoaringBitmap predicate on the HNSW
  index (topology prunes, semantics orders), mirroring the seed-index → CSR
  expansion → filtered-rerank architecture validated at whole-site scale.
- **Roadmap**: LangChain + LlamaIndex connector detail (Active Roadmap §9,
  Phase 12): vector stores, Graph-RAG retrievers wrapping
  `graph_rag_search`/`drift_search`, and an edge-table property-graph store.
- **Wikipedia demo dataset pipeline** (`scripts/build_demo_dataset.py`):
  consumes
  the full dump parquets, resolves mixed curid/title edge endpoints to int64
  curids (parallel, memory-bounded), prunes to the largest connected component
  and
  a dense hub-centered subgraph **inside BenoDB** (`connected_components`,
  `degree_centrality`, `subgraph`), and emits `data/demo_nodes.parquet` /
  `data/demo_edges.parquet` with integer node ids the CSR index requires.
  Optional `sentence-transformers` embeddings (default `BAAI/bge-large-en-v1.5`,
  1024-d) for the UI's semantic entity resolution.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Merge/upsert nested-runtime panic**: `Table::merge` no longer drives the
  synchronous
  `MergePlanner` entry points inside a running tokio runtime (fixes
  `Cannot start a runtime from within a runtime` in `test_compound_pk.py`);
  `runtime_block_on` additionally offloads to a dedicated thread when invoked
  from
  within a runtime context.
- **Merge-path performance**: one reused current-thread runtime per
  `MergePlanner`
  (was: a new runtime per async call), object-store client hoisted out of
  per-segment
  loops, streams/bloom checks drained in a single runtime turn, and key matching
  changed from O(source × segment) linear scan to a hash index.
- **Graph UDAFs were stubs**: implemented real BFS in `shortest_path` and
  `graph_neighbors`, union-find in the `connected_components` UDAF, and
  neighborhood
  Jaccard similarity in `jaccard_coefficient` (previously returned hardcoded
  values).
- **Missing `connecting_paths` UDF**: implemented and registered
  `ConnectingPathsUDF` (pairwise BFS paths between seed nodes).
- **Scalar-arg overwrite in multi-partition merges**: `hops`/`directed` in the
  `subgraph`/`graph_neighbors`/`connecting_paths` accumulators are now optional
  so
  empty partitions no longer clobber captured values during `merge_batch`.
- **Python graph API drift**: `subgraph`, `connecting_paths`, `shortest_path`,
  `graph_neighbors` wrappers now match the Rust bindings (CSR-index route when
  `graph_column` is given, SQL route otherwise; `hops`/`directed`/`max_depth`
  accepted); `drift_search` now passes keyword arguments to the binding.
- `subgraph()` now returns full edge rows (payload columns such as `weight`
  preserved) by joining the extracted edge set back against the table.
- Added `jinja2` to the `dev` extra so `test_dbt_macro_file_syntax` runs in CI.

### Performance
- **Frontier-based out-of-core graph traversal**: new
  `core::algorithms::frontier`
  executes BFS (level-synchronous, one hash join per hop over a deduplicated
  symmetric adjacency, parquet-materialized visited/frontier state with early
  exit) inside DataFusion. The `subgraph()` and `graph_neighbors()` bindings now
  route through it instead of the UDAF accumulator that buffered the entire edge
  set plus a `HashMap` adjacency in RAM (tens of GB at 100M+ edge scale). The
  UDAFs remain available for raw SQL use.
- **Connected components at scale**: rewrote `compute_connected_components` from
  textbook per-hop label propagation (O(diameter) rounds, two full edge joins
  per
  round) to **pointer jumping + edge contraction** with a single symmetric edge
  join per round and a cheap checksum convergence probe. Validated on the
  English-Wikipedia link graph (160.5M raw / 91.7M clean edges):
  `connected_components()` completes in **~137s** (was effectively intractable
  at this scale).
- **Label propagation**: pre-materializes a symmetric edge set so each round
  does
  one join instead of two; per-run unique temp directory; state-sized
  convergence.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- **Intermittent vector-index panic**: `ArrowHnsw::get_vector` casts an Arrow
  binary value slice to `&[f32]`; when the IPC buffer landed on a misaligned
  byte
  offset, `bytemuck::cast_slice` panicked with
  `TargetAlignmentGreaterAndInputNotAligned` (debug-only, order-dependent). The
  binary buffer is now repacked into an aligned buffer once at load when needed,
  keeping the search hot path zero-copy.

### Notes
- Evaluated `mimalloc` as a `#[global_allocator]` for the Python extension; it
  fails to import under glibc (`cannot allocate memory in static TLS block`) and
  was reverted. A future option is `ld_preload`/`GLIBC_TUNABLES` or a non-TLS
  allocator.

---

## [0.8.1] - 2026-09-19

### Added
- **Graph RAG (CSR Graph + Shared Algorithms)**:
  - Extracted shared graph algorithms into `src/core/algorithms/` (connected
    components, label propagation, topological sort).
  - Added CSR graph index (`src/core/index/csr_graph.rs`) and builder
    (`build_graph.rs`); registered `IndexAlgorithm::CsrGraph` across manifest,
    index_config, segment, and Python helpers.
  - Refactored graph UDFs (pagerank, personalized_pagerank, shortest_path,
    strongly_connected_components, connected_components, label_propagation,
    jaccard_coefficient) to use shared algorithms + CSR graph.
  - Added `drift_search` UDF and Python GraphAPI + drift_search bindings.
- **Vector Index Joins**:
  - Reworked the index-join optimizer and physical plan; added a vector search
    sort-expression parser; updated HNSW-IVF, GPU, and HNSW paths.
- **Raw Vector Search API**:
  - Added `execute_vector_search_raw_with_config` for raw vector search
    returning `ScoredResult` with segment and row IDs.
- **PrimaryKeyFilter Row-Value IN-List Pushdown**:
  - Added `PrimaryKeyFilter` type representing a set of candidate PK rows
    (row-value IN list).
  - `from_expr` supports `Expr::InList`, equality, AND of disjoint columns, and
    OR (row-value IN lists).
  - `from_batch` builds from a RecordBatch; `to_expr` converts back to a
    DataFusion Expr; `to_query_filter` yields a single-column IN-list
    QueryFilter for inverted-index pushdown.
  - Reworked `check_primary_key_uniqueness_async` to push the whole batch as a
    single expression.
- **Time32/Time64 Datatype Support**:
  - Safely ignore Time datatypes for in-memory vector indexing.

### Changed
- Reworked compaction, reader (filter/scan), segment, manifest, query, and
  cache; renamed `MergeMode::MergeOnWrite` to `CopyOnWrite`.
- Extended PyTable bindings and the Python package with graph and drift_search
  APIs.
- DRY up release workflow, add deps, and document tech debt.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Fixed FFI `load_async_with_cache_key` call missing `use_mmap` argument
  (compile error with `java` feature).
- Fixed clippy lints: `manual_map`, `needless_borrow`, `new_without_default`,
  `len_zero`, `needless_borrows_for_generic_args`.

---

## [0.8.0] - 2026-09-16

### Added
- **Graph RAG & Graph Analytics**:
  - Added a comprehensive suite of graph UDFs: pagerank, personalized_pagerank,
    shortest_path, strongly_connected_components, connected_components,
    label_propagation, jaccard_coefficient, degree_centrality,
    preferential_attachment, subgraph, louvain_communities, modularity,
    clustering_coefficient, adamic_adar, connecting_paths, neighbors,
    resource_allocation, to_graphviz, and topological_sort.
  - Added a graph search handler to the `benostreamdb-search` gateway.
  - Added the Python Graph API and graph RAG pipeline bindings.
  - Added dbt graph macros and graph RAG edge-table documentation.
- **Arrow IPC Vector Index & Micro-Batch Streaming Ingest Buffer**:
  - Implemented the Arrow IPC vector index and a micro-batch streaming ingest
    buffer.
  - Reworked HNSW-IVF index construction and search.
- **Zero-Copy Arrow IPC vectorSearch FFI Bridge**:
  - Added a zero-copy Arrow IPC `vectorSearch` FFI bridge for Spark and Trino.
  - Added `vectorSearch` JNI bindings to the Java connectors.
- **Python CLI for Background Services**:
  - Added Python CLI commands for installing and uninstalling background
    services.
  - Added a universal installer/uninstaller and a centralized configuration file
    for background services.
  - Added native background service configurations for `benostream-search`.

### Changed
- Reworked vector search for correctness and SQL aggregate consistency.
- Updated the Trino and Spark connectors.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Updated rustls to 0.23.45 to fix RUSTSEC-2026-0285.
- Various connector and CI/CD hotfixes.

### Build / CI
- DRY up the CI pipeline to dynamically install `[dev]` extras directly from the
  built wheel.
- Added networkx, cffi, and scikit-learn to CI test environments.
- Upgraded `actions/checkout` from v4 to v5 for Node.js 24 support.
- Added the Renovate workflow; removed Dependabot.

---

## [0.7.0] - 2026-09-10

### Added
- **Multi-Vector Search & Reciprocal Rank Fusion (RRF)**:
  - Coordinate multi-vector search queries across multiple vector columns (e.g.,
    `title_vec` and `body_vec`) using reciprocal rank fusion ($1 / (k +
    \text{rank} + 1)$).
  - DataFusion SQL physical plan optimization and optimizer pushdown for
    multi-vector expressions (`dist_l2(col1, ...) as dist1, dist_l2(col2, ...)
    as dist2`).
  - Added programmatic and SQL end-to-end integration tests in
    `tests/test_multi_vector_search.rs`.
- **Composite Scalar Roaring Bitmap Indexes
  (`IndexAlgorithm::CompositeBitmap`)**:
  - Multi-column point and range query acceleration using combined composite
    inverted bitmap indexes.
  - Virtual composite column naming and tokenization using exact `"identity"`
    tokenization to preserve multi-column key terms (`val1\0val2`).
  - Fluent table API `table.add_composite_index(name, columns)` and filter
    rewriting.
  - Added end-to-end integration tests in `tests/test_composite_index.rs`.
- **Apache Polaris & Lakekeeper Iceberg REST Catalog OAuth2 Client
  Credentials**:
  - Implemented standard `/v1/oauth/tokens` client credentials grant flow for
    Iceberg REST catalogs.
  - Added token caching with automatic expiry tracking and refresh within
    60-second window.
  - Injected `Authorization: Bearer <token>` across all REST catalog requests
    (`load_table`, `create_table`, `commit_table`).
- **Core Community TurboQuant™ (TQ4 / TQ8) Scalar Quantization**:
  - Polar Quantization (PQ) and TurboQuant 4-bit / 8-bit quantized HNSW vector
    index algorithms integrated into open-source core engine.
- **Production Hardening & Correctness Enhancements**:
  - **Vector Metric Propagation**: Dynamic metric parsing
    (`VectorMetric::from_str`) and propagation from `IndexAlgorithm` (`L2`,
    `Cosine`, `InnerProduct`, `L1`, `Hamming`, `Jaccard`) through index
    construction and Puffin/Parquet serialization.
  - **Global KNN Ordering**: Refactored `merge_and_rerank_vector_results` to
    guarantee monotonic ascending distance order across all returned batches
    without unordered `HashMap` bucketing.
  - **Metric Parity Test Suite**: Added `tests/test_vector_metrics_parity.rs`
    establishing 100% nearest-neighbor accuracy against exact brute force ground
    truth across all 6 metrics.
  - **Strict Query Execution Semantics**: Segment vector search failures now
    fail the query immediately with actionable diagnostics rather than silently
    omitting rows.
  - **Zero-Warning Standard**: Eliminated diagnostic `println!` statements in
    favor of structured `tracing::debug!`, resolved all clippy compiler warnings
    with `#![deny(warnings)]`.

---

## [0.6.0] - 2026-09-09

### Added
- **Multi-Protocol Gateway Ecosystem**:
  - **`benostreamdb-search` Service (`bsdb-search` binary)**: Dual Elasticsearch
    7.10 (Port 9200) and Qdrant (Port 6333) compatible REST APIs over
    BenoDB tables.
    - Elasticsearch 7.10 API: Full document CRUD (`POST /{index}/_doc`), hybrid
      search (`POST /{index}/_search` with BM25 + HNSW kNN + Reciprocal Rank
      Fusion), index management (`PUT /{index}`, `POST /{index}/_refresh`), and
      cluster health (`GET /_cluster/health`).
    - Qdrant REST API: Collection management (`/collections/{name}`), point
      upsert/retrieval (`/collections/{name}/points`), and vector search
      (`/collections/{name}/points/search`).
    - Prometheus metrics exporter on `/metrics` (Port 9090).
  - **`benostreamdb-flight` Gateway Service**: Native Arrow Flight SQL gRPC
    gateway (Port 50051) enabling zero-copy analytics for DuckDB, Polars, Apache
    Spark, and JDBC/ODBC BI tools via standard Flight SQL/ADBC.
- **Multi-Flavor GPU Acceleration & Hardware Auto-Detection**:
  - Optional GPU acceleration exposed across `benostreamdb-search` and
    `benostreamdb-flight` via `cuda`, `wgpu`, `rocm`, `intel`, and `all-gpu`
    feature flags.
  - Runtime device selection via
    `BENOSEARCH_DEVICE=auto|cuda[:N]|rocm[:N]|intel[:N]|mps|cpu`.
  - Active compute backend (`compute` block) exposed in `GET /` cluster info and
    `GET /_cluster/stats`.
  - `docker/Dockerfile.gpu`: Multi-flavor GPU container image with CUDA 12
    runtime, NVRTC JIT compilation, and Vulkan/Mesa drivers for AMD Radeon and
    Intel Arc.
  - `docker/docker-compose.gpu.yml`: Compose GPU override with hardware
    reservations and device pass-through.
- **Iceberg Compaction Resilience & Index Recovery**:
  - `Table::recover_indexes_async(&self)` / `recover_indexes(&self)`: Re-indexes
    data files that are missing overlay index sidecars, recovering fast vector
    (HNSW) and keyword (BM25) search after external Iceberg tools (Spark
    `rewriteDataFiles`, Trino `OPTIMIZE`, PyIceberg) compact table data files.
- **Docker Container Infrastructure**:
  - `benostreamdb/quickstart:latest`: Single all-in-one developer container
    running ES 7.10 (9200), Qdrant (6333), and Flight SQL (50051).
  - `benostreamdb/search:latest`: Standalone production search microservice.
  - `benostreamdb/flight:latest`: Standalone production Arrow Flight SQL
    microservice.
  - `docker/docker-compose.quickstart.yml`: Single-command full stack with
    RustFS (S3), Project Nessie catalog, and BenoDB.
  - `docker-compose.production.yml`: Production multi-container configuration
    with health checks and resource limits.
- Okapi BM25 keyword scoring (tunable `k1`/`b`) with an English analyzer in the
  core engine; public `keyword_search_index` API.
- Smart hybrid trigger fusing keyword (BM25) and vector (HNSW) results via
  reciprocal rank fusion (RRF, k=60).
- Background segment index builds with `wait_for_background_tasks_async` for
  deterministic refresh semantics.

## [0.5.3] - 2026-06-21

### Added
- Unified catalog table loading logic (`load_from_catalog`) across Glue, Hive,
  Nessie, and REST catalog wrappers in python bindings.
- Explicit commit-time flushing and background synchronization in integration
  tests (`test_turboquant_integration.py` and `test_wikipedia.py`).

### Changed
- Fixed remote path routing in `flush_async` to correctly construct relative
  remote paths for staged files instead of using local staging paths.
- Upload data files synchronously relative to commit operation to avoid
  read-after-write race conditions in remote catalogs.
- Fixed a missing file upload call in the background indexing task for vector
  indexes.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Clippy compiler warnings and errors in HNSW/PQ modules.

---

## [0.5.2] - 2026-06-15

### Changed
- Bumped version to 0.5.2.
- Resolved write buffer schema alignment & list array indexing bugs.

---

## [0.5.1] - 2026-06-07

### Changed
- Optimized vector search.
- Fixed WAL tests.

---

## [0.5.0] - 2026-06-03

### Added
- Comprehensive unit test suites for Spark and Trino connectors
- Thread-local GPU context for concurrent query safety
- Structured error types and fallback chain for production readiness
- Query configuration API
- Metrics instrumentation for observability
- Release profiles (`release` and `release-lto`) in Cargo.toml
- `WriteAheadLog::append_fire_and_forget` — non-blocking WAL append that hands
  off batches to the WAL worker without blocking on `fdatasync`, eliminating
  ~800 ms write latency per call

### Changed
- CUDA is now an optional feature (no longer required for CI builds)
- FFI bounds hardened with panic safety guarantees
- Public APIs documented with rustdoc
- **`Table(index_all=False)` is now the default** (previously `True`). Automatic
  HNSW/BM25 index building on commit is now opt-in. This eliminates a silent
  15–18 s background build that previously fired on every `commit()` for any
  table containing a vector column. To restore the old behaviour: `Table(uri,
  index_all=True)` or `table.index_all = True`.
- **`Table(autocommit=False)` is now the default** (previously `True`). Writes
  accumulate in an in-memory buffer and must be explicitly committed with
  `table.commit()`. This eliminates unexpected auto-flush overhead during
  ingestion loops.
- `write_async` no longer auto-detects columns named `"embedding"` as implicit
  HNSW index targets. Only columns explicitly registered via `add_index()` or
  `set_index_columns()` are indexed.
- `manifest_manager.load_latest_full` replaced with `load_latest` in the
  `flush_async` hot path, eliminating two unnecessary full manifest scans per
  commit.
- Primary key uniqueness check upgraded from O(N²) to O(N) using `HashSet`.

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Rustdoc warnings across the codebase
- PyO3 API compatibility issues
- Compilation errors in core modules
- Critical broken functionality items

---

## [0.4.0] - 2026-05-10

### Added
- Tiered manifests with 8MB dynamic chunking for large-scale deployments
- File-based distributed locking for concurrent write safety
- OTLP (OpenTelemetry) tracing integration
- FFI panic safety boundaries
- Chaos and concurrent writers test suites
- HNSW SIMD indexing (stabilized, replaced legacy simdeez dependency)

### Changed
- Modularized query execution engine
- Refactored monolithic `reader.rs` into modular files
- Refactored monolithic `manifest.rs` into `manager.rs` and `types.rs`
- Extracted segment indexing logic into separate builder modules
- Replaced `std::sync` primitives with `parking_lot` for better concurrency
- Feature-gated `opencl3` and `wgpu` for binary size reduction
- Upgraded `hashbrown` dependency and trimmed `sqlx` features
- Eliminated panicking `unwrap()` calls in core library code

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Filter fallback to Iceberg manifests when no index exists on the column
- Hybrid search stability and correctness
- GPU test fallback when CPU-only environment detected
- Vector search schema compatibility

---

## [0.3.3] - 2026-04-25

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Vector search schema alignment

---

## [0.3.2] - 2026-04-23

### Changed
- Stabilized streaming architecture
- Switched documentation deployment to GitHub Actions

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Streaming read and Python bindings

---

## [0.3.1] - 2026-04-15

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- TQ8/blob_type index load dispatch

---

## [0.3.0] - 2026-04-14

### Added
- **High-Density Storage Milestone**: TQ4 (4-bit) and TQ8 (8-bit) TurboQuant
  quantization
- Global runtime support
- Schema evolution infrastructure
- Finalized indexing infrastructure

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Multiple stability fixes across storage and query layers

---

## [0.2.6] - 2026-04-12

### Changed
- Stabilized parallel execution
- Modernized logging infrastructure
- Updated GPU installation guidance

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Categorical column handling
- Metal backend type mismatch on macOS

---

## [0.2.3] - 2026-04-11

### Changed
- Modernized GPU acceleration
- Aligned with PyTorch standards for device detection

---

## [0.2.1] - 2026-04-10

### Changed
- Auto-sync pyproject version from Cargo.toml
- Made cudarc optional for non-CUDA CI builds

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- CUDA and MPS device recognition
- PK validation memory and schema merge logic

---

## [0.2.0] - 2026-04-09

### Added
- Core engine refactor
- WAL deduplication
- Thread-safe GPU context
- Hardware-agnostic compute dispatch with thread-local context management

### Changed
- Extracted read, write, builder, schema, and fluent APIs from monolithic table
  module
- Introduced `TableBuilder` to streamline initialization
- Eliminated implicit tokio runtime creation

---

## [0.1.12] - 2026-04-05

### Added
- Dynamic GPU backend detection (PyTorch-style `build.rs`)
- Single-source version management

### Changed
- Unified version across all metadata files
- Removed non-standard extra-features mapping
- Removed native Windows target (WSL2 recommended)
- Updated PyPI classifiers for Python 3.13 and 3.14 support
- Optimized CI matrix for universal Python 3.10 abi3 wheels

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Missing library `ImportError` on Linux wheels
- PyPI trailing data wheel rejection on macOS
- Manifest manager Rust compiler error

---

## [0.1.9] - 2026-04-04

### Added
- Partitioned tables support
- SQL aggregation fixes

### Changed
- Standardized Table API across Python integration tests
- Increased floating-point tolerance for GPU distance kernels

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Inverted index row ID encoding
- Integration test stability

---

## [0.1.8] - 2026-04-04

### Changed
- Transitioned to explicit Device API
- Broadened Intel GPU detection
- Standardized Intel GPU backend naming

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- PyArrow schema interoperability
- Mutability errors in `python_gpu_context.rs`

---

## [0.1.7] - 2026-04-03

### Added
- **10x ingestion speedup** via Async HNSW and Iceberg v3 ZSTD optimizations

### Changed
- Release stabilization and documentation improvements

---

## [0.1.6] - 2026-04-02

### Added
- Strict primary key uniqueness enforcement with inverted index lookups

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- PK uniqueness for upsert operations
- macOS build compatibility

---

## [0.1.5] - 2026-04-02

### Added
- HNSW-IVF stabilization
- Python extras hardware mapping (`all_gpu`, `intel_cpu`)

### Changed
- Fully internalized `hnsw_rs` to `src/core/index/hnsw_rs` for crates.io
  compatibility
- Resolved `unexpected_cfgs` warnings

---

## [0.1.3] - 2026-04-01

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- HNSW crate patch compatibility

---

## [0.1.2] - 2026-03-31

### Added
- Vector search parameter tuning
- Enhanced diagnostics and query optimization
- Python API improvements
- Explain plan enhancements

### Changed
- Improved API design and explain output
- Stabilized hybrid search pipeline and RAG demo
- CI: gated FFI and connector tests behind `java` feature
- CI: removed Linux aarch64 from release matrix
- CI: switched to Zig-based cross-compilation
- CI: added Rust caching for faster builds

### Changed

- **Auto cluster index is now opt-in (`src/core/config.rs`)**:
  `BDB_AUTO_CLUSTER_INDEX` now defaults **off** so bulk ingest commits never
  trigger unexpected multi-minute cluster index rebuilds. Set
  `BDB_AUTO_CLUSTER_INDEX=1` (`on` / `true` / `yes`) to opt in, or build
  indexes explicitly after bulk ingest completes.

### Fixed
- Restored `add_index_columns` method for Python/Rust bindings
- OpenCL linker errors and cross-compilation issues
- Manylinux compatibility for both architectures

---

## [0.1.1] - 2026-03-30

### Added
- Vector UDFs and aggregates registered in SQL context
- Hybrid search stabilization
- Initial RAG demo support

### Changed
- Aligned development guidelines with pragmatic programmer principles
- Registered vector operators with DataFusion for hybrid queries

---

## [0.1.0] - 2026-03-30

### Added
- Initial release of BenoDB
- Serverless index-streaming database with overlay indexing
- Apache Iceberg V2/V3 compliance
- Persistent scalar (RoaringBitmap) and vector (HNSW) indexes
- Native SQL support via DataFusion
- Python bindings via PyO3
- Multi-backend GPU acceleration (CUDA, ROCm, Metal, Intel XPU)
- Fluent query API with method chaining
- pgvector-compatible SQL operators

---

[Unreleased]: https://github.com/benolabsai/benostreamdb/compare/v0.14.0...HEAD
[0.14.0]: https://github.com/benolabsai/benostreamdb/compare/v0.13.1...v0.14.0
[0.13.1]: https://github.com/benolabsai/benostreamdb/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/benolabsai/benostreamdb/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/benolabsai/benostreamdb/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/benolabsai/benostreamdb/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/benolabsai/benostreamdb/compare/v0.9.0...v0.11.0
[0.9.0]: https://github.com/benolabsai/benostreamdb/compare/v0.8.1...v0.9.0
[0.5.3]: https://github.com/benolabsai/benostreamdb/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/benolabsai/benostreamdb/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/benolabsai/benostreamdb/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/benolabsai/benostreamdb/compare/v0.4.1...v0.5.0
[0.4.0]: https://github.com/benolabsai/benostreamdb/compare/v0.3.3...v0.4.0
[0.3.3]: https://github.com/benolabsai/benostreamdb/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/benolabsai/benostreamdb/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/benolabsai/benostreamdb/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/benolabsai/benostreamdb/compare/v0.2.6...v0.3.0
[0.2.6]: https://github.com/benolabsai/benostreamdb/compare/v0.2.3...v0.2.6
[0.2.3]: https://github.com/benolabsai/benostreamdb/compare/v0.2.1...v0.2.3
[0.2.1]: https://github.com/benolabsai/benostreamdb/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/benolabsai/benostreamdb/compare/v0.1.12...v0.2.0
[0.1.12]: https://github.com/benolabsai/benostreamdb/compare/v0.1.9...v0.1.12
[0.1.9]: https://github.com/benolabsai/benostreamdb/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/benolabsai/benostreamdb/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/benolabsai/benostreamdb/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/benolabsai/benostreamdb/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/benolabsai/benostreamdb/compare/v0.1.3...v0.1.5
[0.1.3]: https://github.com/benolabsai/benostreamdb/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/benolabsai/benostreamdb/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/benolabsai/benostreamdb/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/benolabsai/benostreamdb/releases/tag/v0.1.0
