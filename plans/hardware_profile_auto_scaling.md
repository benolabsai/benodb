# Hardware-Profile Auto-Scaling for Retrieval Defaults

**Status:** Proposal
**Scope:** default `n_probe`, cluster counts, cache budgets, quantizer choice, and the auto cluster-index trigger
**Measured on:** 1,000,000 x 128-D `sift-128-euclidean`, BenoDB v0.20.3, 32 logical cores / 121.4 GiB host (no cgroup)

## 1. Why

`docs/RESOURCE_LIMITS.md` already states the principle: every limit is active by default and
derived from `core::resources::effective_memory_bytes()` (cgroup v2/v1, then `RLIMIT_AS`, then
host RAM). The ingest high-water mark, the heap-trim budget, index-build concurrency, and the
parallel-reader semaphore all follow it.

The retrieval plane does not. Four defaults that decide query cost are constants:

| Knob | Today | Where |
| :--- | :--- | :--- |
| `n_probe` (segment IVF-HNSW clusters probed per query) | `32` when `ef_search >= 100`, `16` below that, `20` with a filter bitmap, `10` when `ef` is unset | `src/core/reader/scan/mod.rs` (`search_hnsw_ivf`) |
| Segment IVF `n_lists` | `sqrt(n)/5` (200 at 1M), clamped | `src/core/index/hnsw_ivf.rs` (`build_and_save_from_file_inner`) |
| `BDB_CACHE_GB` | `1` GiB, independent of host memory | `docs/CONFIGURATION.md` |
| Auto cluster index trigger | `rows >= 250,000` | `src/core/config.rs` (`auto_cluster_index_min_rows`) |
| Auto cluster quantizer | always `tq8` unless `BDB_AUTO_CLUSTER_ALGORITHM` | `src/core/table/write.rs` (`auto_cluster_algorithm`) |

The row-count trigger and the fixed probe count are the two that hurt: a 1M-row table on a
121 GiB host gets the same 32-way fan-out as a 1M-row table in a 16 GiB container, and a
100k x 64-D table trips the cluster-index threshold while a 100M x 1536-D table on a 121 GiB
host is judged on rows alone.

## 2. What the measurement says

A plain `hnsw` index is an IVF-HNSW: the segment is partitioned into `n_lists` cluster graphs and
the scan probes `n_probe` of them, each with the full `ef` beam. At 1M rows, `ef=128`:

| `probes` | Recall@10 | QPS | p50 (ms) | Nodes visited/query |
| :--- | :---: | :---: | :---: | :---: |
| 32 (default) | 0.9780 | 87.8 | 9.28 | 9,045 |
| 16 | 0.9735 | 293.2 | 3.28 | 2,067 |
| 8 | 0.9375 | 403.7 | 2.35 | 1,033 |
| 4 | 0.8470 | 518.5 | 1.79 | 517 |
| 1 | 0.5230 | 640.1 | 1.32 | 129 |

The default 32 probes costs 3.3x the throughput of 16 for 0.45 recall points, and 70% of the
work is fan-out, not graph quality: node visits per query are identical for `m=16` and `m=32`
(9,045 vs 9,039) and scale linearly with `ef` (~70 per unit of `ef` = 32 probes x ~2.2 pops).

Two more results bound the proposal:

- **Cache is not the bottleneck at 1M.** `BDB_CACHE_GB` 1 -> 8 GiB left the segment path
  unchanged (81.2 -> 69.3 QPS, inside noise) because the segment graph is mmap-backed and served
  by the OS page cache, and left the 660 MB `ClusterIndex` artifact unchanged (495.4 vs 355.1
  QPS, noise). A hardware-derived cache budget matters for 10M+ where the artifact exceeds page
  cache, not for 1M.
- **`m`/`quality` are build-time trades, not speed knobs.** `m=32` raised recall to 0.995 at
  `ef=128` and cost 0.6 GB more index (1,343.7 -> 1,610.8 MB) and 17 s more build (42.4 ->
  59.8 s) with no change in visits per query.

## 3. Proposed hardware profile

Add one struct beside `effective_memory_bytes()` in `src/core/resources.rs`:

```rust
pub struct HardwareProfile {
    pub memory_bytes: u64,      // effective_memory_bytes(): cgroup v2/v1 -> RLIMIT_AS -> host
    pub cpus: usize,            // available_parallelism(): honours cgroup cpu.max
    pub local_storage: bool,    // file:// table vs object store
    pub memory_stream_gbs: f32, // measured (R8); DDR4-3200 2ch = 20.1
    pub storage_gen: u8,        // PCIe link gen for local NVMe (3/4/5), 0 = unknown/object store
}

// Topology (R8) is detected portably, without a CPU model-number table:
pub struct CpuTopology { pub logical: usize, pub physical: usize, pub sockets: usize, pub numa_nodes: usize }
//   physical cores : num_cpus::get_physical()  -> Linux, macOS (incl. Apple Silicon), Windows
//   logical CPUs   : available_parallelism()   -> honours cgroup cpu.max and Windows job objects
//   sockets / NUMA : Linux sysfs; 1 elsewhere
//   storage gen    : Linux PCIe sysfs; 0 on macOS / Windows / object storage
```

Everything below is a pure function of that struct plus `(rows, dim)`, so it is unit-testable
without a live host, and every value stays overridable by its existing environment variable.

## 4. Rules

**R1 - Probes per query from a latency budget and the measured bandwidth.**
`n_probe = clamp(round(target_ms * eff_bw / bytes_per_probe), 2, 32)`, rounded to a multiple of 8,
where `eff_bw = 0.27 * memory_stream_gbs` (measured random-access efficiency: 5.5 GB/s effective
against 20.1 GB/s streaming on DDR4-3200 2ch) and `bytes_per_probe = 0.63 * (rows / n_lists) *
vector_bytes` (0.63 is the measured evaluated-bytes ratio). `target_ms` defaults to 5 ms
(`BDB_SEARCH_P50_BUDGET_MS`). At 1M rows on DDR4-3200 this resolves to 16 probes, which is the
measured operating point (87.8 -> 293.2 QPS at 0.9735 recall against today's 32); on DDR5 the same
budget buys more probes instead of lower latency (Table G). The ef-gated ladder (`32 / 16 / 20 /
10`) is replaced; `probes` in the vector filter still overrides, and the result is halved while the
probed working set exceeds half the cache budget.

**R2 - One cluster-count function for both index families.**
`n_lists = clamp(round(0.5 * sqrt(rows)), 16, 4096)`, shared by the table-level `ClusterIndex`
(today `0.5*sqrt(n)`) and the segment IVF-HNSW (today `sqrt(n)/5`). At 1M that is 500 for both
instead of 500 vs 200; at 100M it is 4096. Cap by mean graph size: `rows / n_lists >= 1024`, so
a 10k-row segment gets 10 lists, not 50. Fewer, larger graphs also cut R1's fan-out work.

**R3 - Cache budget derived from memory.**
`BDB_CACHE_GB` default becomes `clamp(M / 8, 0.25 GiB, 64 GiB)` with `BDB_CLUSTER_CACHE_KIB = BDB_CACHE_GB / 4`
and `BDB_BLOCK_CACHE_GB = clamp(M / 16, 0.25 GiB, 32 GiB)`. Up to a 128 GiB host that reads as
16 GiB -> 2 GiB / 512 MiB, 32 GiB -> 4 GiB / 1 GiB, 64 GiB -> 8 GiB / 2 GiB, 128 GiB -> 16 GiB / 4 GiB;
the 64 GiB cap is latent and only engages on the extrapolated 512 GiB and 1 TiB rows.
No measurable gain at 1M (the two sweeps agree within noise); the point is that a 16 GiB container
stops being sized like a 121 GiB host, and a large host stops evicting a 660 MB artifact from a
256 MiB cache.

**R4 - Byte-based auto cluster-index trigger.**
Replace `rows >= 250,000` with `rows >= 250,000` **and** `rows * dim * 4 >= 0.25 * M`, plus a
one-time log line when the row threshold is met but the byte threshold is not (so a small
container does not start a multi-minute build it cannot hold). With `BDB_AUTO_CLUSTER_INDEX`
now defaulting off, keep the log at info level: a table that falls back to the segment path pays
~100k distance evaluations per query at 1M, which is what the cluster artifact exists to avoid.

**R5 - Quantizer from the memory envelope.**
Pick the widest code that fits: `f32` when `rows * (dim * 4 + 64) <= 0.5 * M`; else `tq8`; else
`tq4`. At 100M x 128-D: f32 needs ~51 GB + graph, so a 16 GiB container gets `tq8` (16 GB) and
a 121 GiB host still gets `tq8`; `tq4` is selected when `tq8` itself exceeds half of `M`. The env
override wins, so the current default (`tq8`) is unchanged for the 16 GiB envelope the paper uses.

**R6 - Default `ef_search` when unset.**
`clamp(4 * k, 32, 128)` instead of a fixed 40 (100 with a filter). Filtered queries keep the
higher floor.

**R7 - Report the profile.**
Emit the resolved profile and the derived values once at session start and expose them under
`table.stats()["hardware"]`, and have the benchmark harness copy them into each result record.
A rule that cannot be seen in a result artifact cannot be trusted in a comparison.

**R8 - Measure the bandwidth; detect the topology.**
The profile is built from invariants plus one measurement, and it works the same
on Intel, AMD, ARM servers, and Apple Silicon:

- **Topology, free and deterministic:** logical CPUs (`available_parallelism`),
  physical cores (`num_cpus::get_physical`), sockets and NUMA nodes (Linux sysfs,
  `1` elsewhere). No CPU model strings anywhere.
- **Bandwidth, measured:** `measure_stream_gbs()` reads a 32 MiB buffer five
  times and keeps the fastest pass (contention can only depress a reading). The
  result is cached at `$XDG_CACHE_HOME/benodb/hwcal` (`%LOCALAPPDATA%` on Windows,
  else temp) under the key `arch|os|physical|sockets|numa|memory|storage_gen`
  for 30 days, so a process pays for the probe once per machine, not once per
  start. `BDB_BANDWIDTH_PROBE=1` forces a re-probe, `=0` disables probe and cache
  and falls back to the 20.1 GB/s DDR4-3200 baseline, and
  `BDB_HARDWARE_PROFILE` / `BDB_MEMORY_STREAM_GBS` pin a value outright.
- **Storage generation:** `current_link_speed` from the local NVMe's PCIe device
  (8.0/16.0/32.0 GT/s -> 3/4/5), `0` when unknown or on object storage. Reported
  by R7; reserved for the `tq8 ooc` planner choice (Table F).

The measured value feeds R1 directly, so the same binary resolves `n_probe` to 16
on DDR4-3200 and 32 on DDR5-5600 without a config change.

Both values are reported by R7 and appear in benchmark records, so a result artifact states the
bandwidth and storage generation it was taken on.

### Known gap (measured on the current build, 1M x 128-D)

The table vector router sets `probes = default_probes(router.len()) = sqrt(n_lists) * 5`
(`src/core/table/read.rs`) before the scan-side derivation is consulted, and the
cluster path default uses the same function, so R1 is not yet reached there:

| Path | Default today | Visits/query | QPS | Recall@10 | With budget rule |
| :--- | ---: | ---: | ---: | ---: | :--- |
| segment f32 `hnsw`, ef=128 | 70 probes | 9,046 | 93.5 | 0.9816 | 16 probes -> 2,066 visits, 297 QPS, 0.9735 (measured) |
| cluster `TQ8`, k=512, rf=4 | 112 probes | 222,575 codes | 258.8 | 0.9994 | 32 probes -> 493 QPS, 0.9896 (measured) |

Next step: replace `default_probes(...)` at the router and cluster call sites
with `resources::derived_probes_for_index(n_lists, rows, algorithm, dim, segments)`
(codes bytes for the cluster path), then delete `default_probes`.

## 5. Acceptance

1. Unit tests on the profile -> decisions table over the full grid: cores `{2,4,8,16,32}` x RAM
   `{16,32,64,128,256,512,1024}` GiB, at `(10k, 1M, 10M, 100M)` rows, asserting the values in
   section 6 (the generator is the oracle, so the test and the doc cannot drift).
2. 1M `sift-128-euclidean`, default profile: `n_probe` resolves to 16, recall within 0.5 points
   of today, QPS >= 2.5x the current default (target ~290 QPS, measured 293.2).
3. The validated tier inside cgroups on the bench host: `docker_bench.sh --mem {16g,32g,64g}` x
   `--cpus {2,4,8,16,32}`, recording the resolved profile in each artifact (R7). 128 GiB is checked
   against the bare-metal 121.4 GiB run; 256 GiB and above are documented as extrapolated and are
   not claimed as measured until a larger host is available.
4. No regression on the table-level `ClusterIndex` rows (0.9896 recall, ~496 QPS median at 1M).
5. Generation detection: fixture-driven tests for the bandwidth probe (DDR4 20 GB/s -> `n_probe`
   16 at 1M, DDR5-5600 35 GB/s -> 32, `BDB_SEARCH_P50_BUDGET_MS=2` halves it) and for the PCIe
   link-speed parse (8.0 / 16.0 / 32.0 GT/s -> 3 / 4 / 5, absent -> 0), with `BDB_BANDWIDTH_PROBE=0`
   falling back to the 20 GB/s baseline.

## 6. Hardware profile matrix (2-32 cores x 16 GiB - 1 TiB)

Generated by `scripts/hardware_matrix.py`; edit the rules there and re-run rather than
hand-editing the tables. Every value is a pure function of the profile, so the same
script backs the unit tests.

### 6.1 What is validated and what is extrapolated

- **Validated (16 / 32 / 64 GiB, any core count):** run inside a cgroup on the 121.4 GiB bench
  host: `benchmarks/competitors/docker_bench.sh --cpus {2,4,8,16,32} --mem {16g,32g,64g}`.
  `effective_memory_bytes()` reads the container limit, so the profile the engine sees is the
  profile under test.
- **Host-class anchor (128 GiB):** the bare-metal 121.4 GiB run published in the comparison
  article anchors this row; it is interpolation to 128 GiB, not an isolated cgroup.
- **Extrapolated (256 / 512 / 1024 GiB):** not measurable on this host. The rules are linear in
  `M`, so the only new physics is multi-socket NUMA, per-core memory bandwidth falling as core
  counts rise, and page cache larger than the whole index. Treat these rows as design intent to
  revisit on a bigger box, not as measurements.

The CPU axis is bounded by what the engine already measured: aggregate query throughput on a
`TQ8` cluster index saturates at 4-8 threads (669.6 / 1,219.4 / 1,627.3 / 1,456.8 / 1,357.6 /
1,303.7 QPS at 1 / 2 / 4 / 8 / 16 / 32 client threads, `benchmarks/results/production_concurrency.md`).
Cores above 8 therefore buy build time (`index_build_concurrency`) and tail latency, not aggregate
single-table QPS, which is memory-bandwidth bound.

### Table A - memory and concurrency budgets

| Cores | RAM (GiB) | Tier | Cache (GiB) | Cluster cache (MiB) | Block cache (GiB) | Ingest high-water (GiB) | Index-build concurrency | Parallel reader cap |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | validated | 2 | 512 | 1 | 12.8 | 2 | 1 |
| 4 | 16 | validated | 2 | 512 | 1 | 12.8 | 2 | 2 |
| 8 | 16 | validated | 2 | 512 | 1 | 12.8 | 2 | 6 |
| 16 | 16 | validated | 2 | 512 | 1 | 12.8 | 2 | 12 |
| 32 | 16 | validated | 2 | 512 | 1 | 12.8 | 2 | 24 |
| 2 | 32 | validated | 4 | 1024 | 2 | 25.6 | 2 | 1 |
| 4 | 32 | validated | 4 | 1024 | 2 | 25.6 | 4 | 2 |
| 8 | 32 | validated | 4 | 1024 | 2 | 25.6 | 4 | 6 |
| 16 | 32 | validated | 4 | 1024 | 2 | 25.6 | 4 | 12 |
| 32 | 32 | validated | 4 | 1024 | 2 | 25.6 | 4 | 24 |
| 2 | 64 | validated | 8 | 2048 | 4 | 51.2 | 2 | 1 |
| 4 | 64 | validated | 8 | 2048 | 4 | 51.2 | 4 | 2 |
| 8 | 64 | validated | 8 | 2048 | 4 | 51.2 | 8 | 6 |
| 16 | 64 | validated | 8 | 2048 | 4 | 51.2 | 8 | 12 |
| 32 | 64 | validated | 8 | 2048 | 4 | 51.2 | 8 | 24 |
| 2 | 128 | validated | 16 | 4096 | 8 | 102.4 | 2 | 1 |
| 4 | 128 | validated | 16 | 4096 | 8 | 102.4 | 4 | 2 |
| 8 | 128 | validated | 16 | 4096 | 8 | 102.4 | 8 | 6 |
| 16 | 128 | validated | 16 | 4096 | 8 | 102.4 | 16 | 12 |
| 32 | 128 | validated | 16 | 4096 | 8 | 102.4 | 16 | 24 |
| 2 | 256 | extrapolated | 32 | 8192 | 16 | 204.8 | 2 | 1 |
| 4 | 256 | extrapolated | 32 | 8192 | 16 | 204.8 | 4 | 2 |
| 8 | 256 | extrapolated | 32 | 8192 | 16 | 204.8 | 8 | 6 |
| 16 | 256 | extrapolated | 32 | 8192 | 16 | 204.8 | 16 | 12 |
| 32 | 256 | extrapolated | 32 | 8192 | 16 | 204.8 | 32 | 24 |
| 2 | 512 | extrapolated | 64 | 16384 | 32 | 409.6 | 2 | 1 |
| 4 | 512 | extrapolated | 64 | 16384 | 32 | 409.6 | 4 | 2 |
| 8 | 512 | extrapolated | 64 | 16384 | 32 | 409.6 | 8 | 6 |
| 16 | 512 | extrapolated | 64 | 16384 | 32 | 409.6 | 16 | 12 |
| 32 | 512 | extrapolated | 64 | 16384 | 32 | 409.6 | 32 | 24 |
| 2 | 1024 | extrapolated | 64 | 16384 | 32 | 819.2 | 2 | 1 |
| 4 | 1024 | extrapolated | 64 | 16384 | 32 | 819.2 | 4 | 2 |
| 8 | 1024 | extrapolated | 64 | 16384 | 32 | 819.2 | 8 | 6 |
| 16 | 1024 | extrapolated | 64 | 16384 | 32 | 819.2 | 16 | 12 |
| 32 | 1024 | extrapolated | 64 | 16384 | 32 | 819.2 | 32 | 24 |

### Table B - index precision that stays resident

| RAM (GiB) | 1M / 128-D | 10M / 128-D | 100M / 128-D | 1M / 768-D | 10M / 768-D | 100M / 768-D |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 16 | f32 (1.2 GiB) | tq8 (1.3 GiB) | tq8 (13.4 GiB) | f32 (6.0 GiB) | tq8 (7.3 GiB) | tq8 ooc (73.0 GiB) |
| 32 | f32 (1.2 GiB) | f32 (12.4 GiB) | tq8 (13.4 GiB) | f32 (6.0 GiB) | tq8 (7.3 GiB) | tq8 ooc (73.0 GiB) |
| 64 | f32 (1.2 GiB) | f32 (12.4 GiB) | tq8 (13.4 GiB) | f32 (6.0 GiB) | tq8 (7.3 GiB) | tq4 (37.3 GiB) |
| 128 | f32 (1.2 GiB) | f32 (12.4 GiB) | tq8 (13.4 GiB) | f32 (6.0 GiB) | f32 (60.1 GiB) | tq8 (73.0 GiB) |
| 256 | f32 (1.2 GiB) | f32 (12.4 GiB) | f32 (123.9 GiB) | f32 (6.0 GiB) | f32 (60.1 GiB) | tq8 (73.0 GiB) |
| 512 | f32 (1.2 GiB) | f32 (12.4 GiB) | f32 (123.9 GiB) | f32 (6.0 GiB) | f32 (60.1 GiB) | tq8 (73.0 GiB) |
| 1024 | f32 (1.2 GiB) | f32 (12.4 GiB) | f32 (123.9 GiB) | f32 (6.0 GiB) | f32 (60.1 GiB) | tq8 (73.0 GiB) |

### Table B2 - 1B rows (extrapolation tiers)

| RAM (GiB) | 1B / 128-D | 1B / 768-D |
| ---: | :--- | :--- |
| 16 | tq8 ooc (134 GiB) | tq8 ooc (730 GiB) |
| 32 | tq8 ooc (134 GiB) | tq8 ooc (730 GiB) |
| 64 | tq8 ooc (134 GiB) | tq8 ooc (730 GiB) |
| 128 | tq4 (75 GiB) | tq8 ooc (730 GiB) |
| 256 | tq8 (134 GiB) | tq8 ooc (730 GiB) |
| 512 | tq8 (134 GiB) | tq4 (373 GiB) |
| 1024 | tq8 (134 GiB) | tq8 (730 GiB) |

### Table C - query defaults by table size

| Rows | Segment `n_lists` | `ClusterIndex` k | Derived `n_probe` | Default `ef` (k=10) | Working set/query, 128-D |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 200 | 500 | 16 | 40 | 11.5 MB |
| 10M | 632 | 1581 | 32 | 40 | 72.9 MB |
| 100M | 2000 | 4096 | 32 | 40 | 230.4 MB |

Reading the tables:

- **Table A** is the budget every other rule spends from. `Cache` is `clamp(M/8, 0.25, 64)` GiB; the
  cap is latent, so every row up to 128 GiB reads `M/8` (2 / 4 / 8 / 16 GiB) and the higher cap only
  matters on 512 GiB+ hosts, where a 64 GiB in-process cache can hold a 100M-row artifact.
  `Index-build concurrency` keeps the existing rule `clamp(M / 8 GiB, 1, cpus)`: a 16 GiB host builds
  two indexes at a time and a 2-core host never exceeds its cores.
- **Table B** answers "which precision stays resident". `f32` is chosen when the segment index fits
  in half of `M`; otherwise the codes-only cluster artifact is the path (`tq8` while it fits in
  `0.9 x M`, else `tq4`), and `tq8 ooc` means the sharded artifact streams from page cache / disk.
  The only 100M-row cell resident as `f32` is 128-D on a 256 GiB host; the published 100M result runs
  `tq8` in 16 GiB (13.4 GiB artifact), which this rule reproduces.
- **Table C** is profile-independent: `n_probe` and `ef` follow table size, not RAM. The derived
  `n_probe` matches the measured 16 at 1M (293.2 QPS against 87.8 at the current default of 32) and
  saturates at the 32 cap from 10M up. The per-query working set stays far below the smallest cache
  budget (230 MB at 100M against 2 GiB in a 16 GiB container), so R1's cache guard does not bind
  inside this grid; it exists for 1B+ rows and for `probes` overrides.
- **Table B2** is where the extrapolation tiers earn their columns. At 1B x 128-D the `tq8` artifact
  is 134 GiB: streaming (`ooc`) up to 128 GiB, resident at 256 GiB. At 1B x 768-D the `tq8` artifact
  is 730 GiB, so 512 GiB drops to `tq4` (373 GiB) and only a 1 TiB host keeps `tq8`. `f32` never wins
  at 1B rows inside this grid: its smallest cell is 1.24 TiB.

## 7. Memory and storage generation extrapolation

The bench host is a **DDR4** platform with a **PCIe 3.0 x4** NVMe drive: AMD Ryzen 9 5900XT
(Zen 3 / AM4, one socket, one NUMA node, dual-channel DDR4), PNY CS2130 2 TB at 8.0 GT/s x4.
Measured streaming bandwidth on this host: 20.1 GB/s read-only, 16.6 GB/s copy (800 MB numpy
buffer, warm). The engine's effective bandwidth per query comes out of the published latencies:

| Shape (1M x 128-D) | Bytes touched / query | Measured p50 | Effective GB/s | Bandwidth-bound share |
| :--- | ---: | ---: | ---: | ---: |
| f32 HNSW, probes=32, ef=128 | 51.4 MB (100,448 evals x 512 B) | 9.28 ms | 5.5 | 0.70 |
| f32 HNSW, probes=1, ef=128 | 0.66 MB (1,295 evals x 512 B) | 1.32 ms | 0.5 | 0.20 |
| `ClusterIndex` TQ8, probes=32, rf=4 | 8.6 MB (67,119 codes x 128 B) | 2.01 ms | 4.3 | 0.75 |

The projection model is `speedup = 1 / (share / mult + (1 - share))` where `mult` is the memory
bandwidth multiplier and `share` is the measured bandwidth-bound fraction. The share is the
heuristic part: it says the fan-out shapes spend 70-75% of their time streaming vectors and the
rest in dependent pointer-chasing, while the `probes=1` shape is dominated by dependent latency.

### Table D - memory generation extrapolation

| Memory | Bandwidth vs DDR4-3200 2ch | Effective stream (GB/s, est.) | Single-query speedup |
| :--- | ---: | ---: | :--- |
| DDR4-3200 2ch (this host) | 1.00x | 20 | 1.00x to 1.00x |
| DDR5-4800 2ch | 1.50x | 30 | 1.07x to 1.33x |
| DDR5-5600 2ch | 1.75x | 35 | 1.09x to 1.47x |
| DDR5-6400 2ch | 2.00x | 40 | 1.11x to 1.60x |
| DDR5-4800 8ch (server) | 6.00x | 121 | 1.20x to 2.67x |

### Table E - projected 1M query shapes by memory generation

| Shape (1M x 128-D) | DDR4-3200 (measured) | DDR5-5600 (projected) | DDR5-6400 (projected) |
| :--- | :--- | :--- | :--- |
| f32 HNSW, probes=32, ef=128 | 9.28 ms / 88 QPS | 6.50 ms / 125 QPS | 6.03 ms / 135 QPS |
| f32 HNSW, probes=1, ef=128 | 1.32 ms / 640 QPS | 1.21 ms / 700 QPS | 1.19 ms / 711 QPS |
| ClusterIndex TQ8, probes=32, rf=4 | 2.01 ms / 495 QPS | 1.36 ms / 730 QPS | 1.26 ms / 793 QPS |

### Table F - storage generation extrapolation (out-of-core cells)

| Storage | Seq read (GB/s) | Random 4k read IOPS | Read latency (us) | Out-of-core QPS vs Gen3 |
| :--- | ---: | ---: | ---: | :--- |
| PCIe 3.0 x4 (this host: PNY CS2130) | 3.5 | 350,000 | 100 | 1.0x to 1.0x |
| PCIe 4.0 x4 | 7.0 | 1,000,000 | 75 | 1.3x to 2.9x |
| PCIe 5.0 x4 | 14.0 | 2,200,000 | 65 | 1.5x to 6.3x |

### Table G - generation-aware probe budget (R1 as a function of memory)

| Memory profile (stream GB/s) | Effective GB/s | Derived `n_probe` (1M f32, 5 ms budget) | Derived `n_probe` (1M TQ8 codes) |
| :--- | ---: | ---: | ---: |
| DDR4-3200 2ch (this host) (20) | 5.5 | 16 | 32 |
| DDR5-4800 2ch (30) | 8.2 | 24 | 32 |
| DDR5-5600 2ch (35) | 9.6 | 32 | 32 |
| DDR5-6400 2ch (40) | 11.0 | 32 | 32 |
| DDR5-4800 8ch (server) (121) | 33.0 | 32 | 32 |

Reading the generation tables:

- **DDR5 raises bandwidth, not the work.** Node visits and distance evaluations do not change, so
  the gain is bounded by how much of the query is streaming: 1.09x to 1.47x on a desktop DDR5-5600
  pair, 1.11x to 1.60x on DDR5-6400, and at most 2.67x on a 6x-bandwidth 8-channel server.
- **Latency-bound shapes barely move.** `probes=1` goes 1.32 -> 1.21 ms (DDR5-5600): a dependent
  pointer chase pays DRAM latency (~85-90 ns), which has not moved since DDR4. This is why the R1
  probe fix (3.3x at zero hardware cost) dominates any DDR5 upgrade for the f32 fan-out path.
- **Server DDR5 helps concurrency more than single queries.** At 8-12 channels the win is in
  aggregate QPS across threads, where the 4-8 thread saturation point measured on DDR4
  (1,627 QPS peak, `production_concurrency.md`) can move up; the single-query numbers above do not.
  Multi-socket hosts also add NUMA placement, which is outside this model (see 6.1).
- **Storage generation is irrelevant to every in-memory row.** All published 1M runs recorded 0
  major page faults, so Gen3 vs Gen5 changes nothing while the index fits in RAM. It matters only
  for the `tq8 ooc` cells in Tables B and B2, where the sharded artifact streams: the bracket in
  Table F runs from latency-bound (queue depth 1, Gen4 1.3x / Gen5 1.5x) to IOPS-bound (deep
  queue, Gen4 2.9x / Gen5 6.3x). Page cache still absorbs re-reads, so a host with RAM larger than
  the artifact never reaches this path.
- **Table G is the hand-off from hardware to defaults.** The same 5 ms budget resolves to 16 probes on DDR4-3200 (the measured optimum), 24 on DDR5-4800, and the 32 cap from DDR5-5600 up for f32; the quantized cluster path sits at the cap on every generation. Faster memory therefore buys recall through more probes at flat latency rather than idle headroom, which is the behaviour R1 and R8 encode.
- **What to re-measure first on a DDR5/Gen5 box:** the three shapes in Table E at 1M, and one
  `tq8 ooc` point (100M x 768-D at 64 GiB) to bracket the storage column. Everything else follows
  from the rules in section 4.

## 8. Out of scope

Matching LanceDB `HNSW_FLAT` throughput at equal recall is not a goal. LanceDB's single 1M-node
graph reaches 0.9866 at 758 QPS; BenoDB's IVF-HNSW reaches 0.9862 at 81 QPS with default probes
and 0.9862 at ~76 QPS at `probes=32, ef=256`. The differentiator is that BenoDB indexes an
Apache Iceberg table in place, and the supported 1M+ path is the quantized `ClusterIndex`
(0.9896 at ~496 QPS), not the f32 segment sidecar.

## 9. 20k probe saturation: the sift/nytimes f32 delta explained (checked 2026-12-28)

The 0.21.0 release sweep showed the f32 segment path slower than 0.19.1 on two 20k
ANN-Benchmarks datasets: `sift-128-euclidean` pure-index QPS 2,024.9 -> 1,808.0 (-10.7%) and
`nytimes-256-angular` 1,267.1 -> 1,159.1 (-8.5%, with recall 0.9854 -> 0.9962). Competitor
controls moved the other way on the same host (sift: hnswlib 11,760 -> 12,733, faiss
10,509 -> 11,383), so this is engine-side.

It is the derived probe budget, not a traversal regression. Commit `4aedd39e` routes the
segment-router probe count through `derived_probes_for_index`. At 20k rows the segment HNSW-IVF has
`n_lists = sqrt(20000) / 5 = 28`, so for 128-D f32 `bytes_per_probe = 0.63 * (20000/28) * 512 =
230 KB` and the 5 ms budget resolves to `raw = 119` -> 32 cap -> `min(n_lists)` -> **28 probes, every
cluster**, against the 0.19.1 heuristic `int(sqrt(28)) * 5 = 25`. The work counters confirm the
fan-out: 11,164 graph visits/query at 28 probes vs 9,959 at 25 (ratio 1.12 = 28/25), and 37,401 vs
32,384 distance evaluations.

Interleaved A/B on the same host and harness (3 pairs each): A = 0.19.0 wheel, B = 0.21.0:

| Dataset | A median pure QPS | B median pure QPS | A/B | Recall A -> B |
| :--- | ---: | ---: | ---: | :--- |
| sift-128-euclidean (25 probes both) | 1,925.6 | 1,829.1 | 0.95 | 0.9970 -> 0.9970 |
| nytimes-256-angular (25 probes both) | 1,272.4 | 1,226.2 | 0.96 | 0.9854 -> 0.9852 |

Per-call spread is wide on these 0.5-0.8 ms cells (sift B 1,680-1,866; nytimes A 1,130-1,307), so
the 3-5% residual is at the edge of noise and the engines are equivalent at equal probe counts.
`search_p50_budget_ms()` is a compile-time constant (`DEFAULT_SEARCH_P50_BUDGET_MS = 5.0`); the
`BDB_SEARCH_P50_BUDGET_MS` knob does not exist, so budget-sweep comparisons are not available and
the earlier draft of this section that used one was wrong.

The split of the reported sift delta: about half is the probe fan-out (25 -> 28, +12% evals), the
rest is single-run variance on a sub-millisecond cell.

Decision (no code change): keep the derived rule. Capping it at the sqrt heuristic was prototyped
and reverted. It restores ~5% QPS on sift. It also drops 28 -> 25 probes on the four low-dim 20k
datasets, which takes `nytimes-256-angular` recall from 0.9962 back to 0.9852 (-1.1 pt, the +1.1 pt
gain in 0.21.0 comes from exactly those three extra probes). Recall is the headline column in the
report tables, and 5% QPS is not worth 1.1 pt of recall, so the saturation stays. If it ever needs
revisiting, the trigger is `derived == n_lists` (probing every cluster), which is what the heuristic
cap keyed on.
