# Benchmark runbook

Every command line that produced a number in the paper, the design documents, or the
session record, with the switches explained and the results logged. Keep this file current
when a run is added; a result without a recorded command line is not reproducible.

Board: one host, 32 cores, 121 GiB RAM, `nvme0n1` = PNY CS2130 2TB SSD on ext4 (PCIe Gen 3
x4). Datasets under `/home/ralbright/data/datasets`.

## Environment, once per checkout

```zsh
# engine + harness dependencies
uv pip install --python /home/ralbright/projects/benodb/.venv/bin/python psutil boto3

# build the Python extension from the current tree, and install it in place
cd /home/ralbright/.roo/worktrees/benodb-40t48
VIRTUAL_ENV=/home/ralbright/projects/benodb/.venv \
  /home/ralbright/projects/benodb/.venv/bin/maturin develop --release
```

The harness reads the Python `benodb` module from that venv, so a stale extension means a
stale measurement.

## Switch reference: `run_neurips_bigann.py`

Positional `command` is one of `ingest`, `query`, `compact`.

| Switch | Meaning | Notes |
|---|---|---|
| `--dataset {10m,100m,cohere,cohere-10m}` | corpus | `cohere` and `cohere-10m` are both 10M at 768-D, inner product |
| `--limit N` | index only the first N vectors | **invalidates official ground truth**: `load_ground_truth` returns None unless `n == dataset_count`, so recall becomes null |
| `--modes` | quantizer arms, comma separated (`sq8`, `tq8`, `f32`, `pq`, ...) | one index per mode |
| `--db-dir` | persistent table directory | ingest once, then reindex per mode |
| `--data-dir` | where `base.*.u8bin`, `query.*.u8bin`, `GT.*` live | `/home/ralbright/data/datasets/bigann` |
| `--out` | results directory | one JSON per run |
| `--profile` | machine envelope, e.g. `d8lds` | omitted means `hardware=auto`, which derives from the cgroup |
| `--grid ef/np,...` | operating points, e.g. `32/4,64/8,64/16` | `ef_search`/`n_probe` pairs |
| `--queries` | queries per operating point | default 10,000 |
| `--k` | top-k | default 10 |
| `--repeat` | repeats per operating point, median reported | dispersion only where the harness captures it |
| `--threads` | concurrent queries | single threaded intraquery; `8` matches the paper's serving mode |
| `--allow-dirty` | permit a result from a modified tree | also used to bypass the strict preflight on a non envelope host |
| `--reindex` | rebuild the index before measuring | required when `.index_mode.json` is absent |
| `--compaction-k` | cluster count `k` | **the residency lever**; does not change total codes size, only per cluster |
| `--compaction-m`, `--compaction-ef-construction` | per cluster graph build | irrelevant to the codes path, which scans whole clusters; low values make builds fast |
| `--refine-factor` | two stage exact F32 rescore factor | Stage 2, unrelated to codes |
| `--dim`, `--metric`, `--gt-k` | overrides | normally taken from the dataset |

## Switch reference: environment

| Variable | Effect |
|---|---|
| `BDB_CACHE_GB` | master cache cap. Cluster cache gets a quarter of it. Default derived as half of the envelope |
> **Note:** As of v0.21.0, internal ablation env vars (`BDB_CLUSTER_CACHE_KIB`, `BDB_CLUSTER_PREFETCH`, `BDB_CLUSTER_SELECTIVE_META`, `BDB_CLUSTER_SEARCH_MODE`, `BDB_CLUSTER_STREAMING`, `BDB_INDEX_RESIDENCY_PROBE`, `BDB_INDEX_TARGET_SHARD_BYTES`, `BDB_CLUSTER_BUILD_TMPDIR`) were removed from the engine. Use `BDB_CACHE_GB` (cluster cache = `BDB_CACHE_GB / 4`), standard `TMPDIR`, and the Rust `ClusterIndex::search_with_mode` / `search_with_options` APIs instead. The table below is kept for historical context.

| `BDB_CLUSTER_CACHE_KIB` *(removed)* | cluster cache budget (now `BDB_CACHE_GB / 4`) |
| `BDB_CLUSTER_PREFETCH=0` *(removed)* | always enabled |
| `BDB_CLUSTER_SELECTIVE_META=0` *(removed)* | always enabled |
| `BDB_CLUSTER_SEARCH_MODE` *(removed)* | default `Auto`; use `search_with_mode` in Rust |
| `BDB_CLUSTER_STREAMING=1` *(removed)* | always enabled |
| `BDB_INDEX_RESIDENCY_PROBE=1` *(removed)* | disabled by default |
| `BDB_INDEX_TARGET_SHARD_BYTES` *(removed)* | fixed 512 MiB default |
| `BDB_ALLOW_UNVERIFIED=1` | let the harness write an artifact without a proven cgroup envelope |
| `BDB_SSRF_ALLOW_HOSTS=localhost` | permit a loopback object store endpoint; the SSRF guard rejects it otherwise |
| `AWS_ENDPOINT` | endpoint for the script's `boto3` client |
| `AWS_ENDPOINT_URL` | endpoint for the engine; it also sets `allow_http` and path style |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | credentials for a local object store |

## Switch reference: the measurement scripts added this session

| Script | Arguments / env |
|---|---|
| `thrash_cell.py` | `db query_file dim probes nqueries [threads] [warmup]` |
| `step1_thrash.sh` | env `MEM` (scope memory), `PROBES`, `NQ`, `THREADS`, `WARMUP`, `SKIP_REBUILD`, `DIM`, `K` |
| `id_equality.py` | `db query_file dim probes nqueries out.json`, then `--compare left.json right.json` |
| `warm_twice.py` | `db query_file dim probes [k] [--no-rebuild]` |
| `cluster_reuse.py` | `db query_file dim probes nqueries k_clusters [capacity]` |
| `ksweep.sh` | env `MODE=smoke\|full`, `K_LIST`, `MEM_LIST`, `GRID`, `QUERIES`, `REPEAT`, `THREADS` |
| `s3_arm.py` | `build\|measure\|sweep\|compare`, `--uri`, `--container`, `--queries`, `--probes` |

`thrash_cell.py` evicts the artifact with `posix_fadvise(POSIX_FADV_DONTNEED)` and runs
`sync` first, which gives a cold start without root. It reports bytes per query from
`/proc/self/io`, which counts fault driven reads that `syscr` does not.

## Run history

Every prior run this session, with the command that produced it and the result. All cells
below used the 20M subset at 128-D SQ8, `k=2048`, on `scratch_thrash/db`.

### 20M ingest and index

```zsh
# ingest 20M at SQ8: 236.6 s, 84,527 vec/s, 10,035 MB of Parquet
run_neurips_bigann.py ingest --dataset 100m --limit 20000000 --allow-dirty \
  --modes sq8 --db-dir $OUT/db --out $OUT/results \
  --data-dir /home/ralbright/data/datasets/bigann

# cluster artifact: 275.1 s. m=4 and ef=10 because the codes path never reads a
# per cluster graph, so graph quality cannot affect the measurement
python -c "import benodb as b,time; t=b.Table('$OUT/db'); \
  s=time.perf_counter(); print(t.rebuild_cluster_index(column='embedding', k=2048, \
  m=4, ef_construction=10), time.perf_counter()-s)"
```

### The four measured arms

```zsh
# A. baseline, mmap faults, single query
SKIP_REBUILD=1 PROBES=64 NQ=40 THREADS=1 ./step1_thrash.sh
# 1.83 QPS, p50 292 ms, p99 3,782 ms, 44.3 MB/q, 1.6% via syscalls, 4.66 KB requests

# B. residency probe only, to size the win
SKIP_REBUILD=1 PROBES=64 NQ=40 BDB_INDEX_RESIDENCY_PROBE=1 ./step1_thrash.sh
# 45% resident (31.8 MB/q), 55% demand (38.9 MB/q); predicted matches measured within 14%

# C. explicit reads, single query
SKIP_REBUILD=1 PROBES=64 NQ=40 BDB_INDEX_RESIDENCY_PROBE=1 BDB_CLUSTER_STREAMING=1 \
  ./step1_thrash.sh
# 5.43 QPS, p50 174 ms, p99 336 ms, 96% issued, 1.28 MB requests, 0 fallbacks

# D. explicit reads, eight concurrent queries
SKIP_REBUILD=1 PROBES=64 NQ=40 THREADS=8 BDB_INDEX_RESIDENCY_PROBE=1 \
  BDB_CLUSTER_STREAMING=1 ./step1_thrash.sh
# 26.66 QPS, p50 243 ms, p99 503 ms, aqu-sz 4.96, device ~966 MB/s
```

### The gates

```zsh
# result ids must not depend on the access strategy: 0 mismatched of 20 (PASS)
BDB_CLUSTER_STREAMING=0 python id_equality.py $OUT/db $QF 128 64 20 /tmp/ids_0.json
BDB_CLUSTER_STREAMING=1 python id_equality.py $OUT/db $QF 128 64 20 /tmp/ids_1.json
python id_equality.py --compare /tmp/ids_0.json /tmp/ids_1.json

# resident non regression. WITHOUT WARMUP this measures cold start, not residency.
SKIP_REBUILD=1 MEM=16G WARMUP=80 NQ=100 PROBES=16 THREADS=8 ./step1_thrash.sh
#   streaming off: 45.06 QPS, p50  99.1 ms, p99 841.7 ms, 1.78 MB/q
#   streaming on : 76.17 QPS, p50 100.9 ms, p99 131.9 ms, 1.79 MB/q
```

### Object store arm, 200k x 64-D on RustFS

```zsh
docker run -d --name rustfs -p 9000:9000 \
  -e RUSTFS_ACCESS_KEY=benodb -e RUSTFS_SECRET_KEY=benodb123 rustfs/rustfs:latest
# the bucket must exist first; s3_arm checks before creating one
export AWS_ENDPOINT=http://localhost:9000 AWS_ENDPOINT_URL=http://localhost:9000 \
       AWS_ACCESS_KEY_ID=benodb AWS_SECRET_ACCESS_KEY=benodb123 \
       BDB_SSRF_ALLOW_HOSTS=localhost
python s3_arm.py build && python s3_arm.py measure --queries 50
# probes=8: 48.8 KiB fetched per 14.5 KiB cluster, a 3.4x over fetch caused by
# PREFETCH_MERGE_GAP = 256 KiB; zero span cover skips once the counter was corrected
```

### Cluster reuse

```zsh
BDB_CLUSTER_CACHE_KIB=8192 python cluster_reuse.py $OUT/db $QF 128 16 200 512 32
# measured 10.66% hit rate against a 4.50% uniform draw LRU null at capacity 32
```

## The 100M run

Purpose: replace Table 8 with steady state measurements on both arms. That table was
produced on 0.17.3 era code with the request size defect present, so its 0.2 to 2.0 QPS
rows understate the engine.

Configuration, chosen to match Table 8 where it matters:

| Choice | Value | Why |
|---|---|---|
| Dataset | 100M full, no `--limit` | `--limit` invalidates `GT.100M` and recall becomes null |
| Mode | `sq8` | 128 B per vector, so 12.8 GB of codes, matching the paper footprint |
| `k` | 512 | Table 8's config. Note a cluster is then 195,312 vectors, 25 MB of codes |
| `m`, `ef_construction` | 4, 10 | build speed only; the codes path never reads the per cluster graph |
| `n_p` | 16 | Table 8's probe count |
| threads | 8 | serving mode |
| Warm up | 30 queries | distinguishes steady state from cold start |
| Queries | 100 per cell | 200 at low QPS is slow; 100 gives a stable median |
| Cells | 16, 12, 8, 4 GiB x streaming off/on | 16 GiB resident, the other three thrash |

```zsh
# 1. ingest, about 20 min and 48 GB of Parquet
run_neurips_bigann.py ingest --dataset 100m --allow-dirty --modes sq8 \
  --db-dir $BIG/db --out $BIG/results --data-dir /home/ralbright/data/datasets/bigann

# 2. cluster artifact at k=512
python -c "import benodb as b; b.Table('$BIG/db').rebuild_cluster_index(\
  column='embedding', k=512, m=4, ef_construction=10)"

# 3. both arms across the four limits
for mem in 16G 12G 8G 4G; do for arm in 0 1; do
  MEM=$mem SKIP_REBUILD=1 PROBES=16 WARMUP=30 NQ=100 THREADS=8 \
    BDB_CLUSTER_STREAMING=$arm BDB_INDEX_RESIDENCY_PROBE=1 ./step1_thrash.sh
done; done
```

Orchestrated by `benchmarks/run100m.sh`, which runs all three steps plus the sweep:
`SKIP_INGEST=1` and `SKIP_REBUILD_100M=1` resume at either stage. Options are held
identical to the 20M gate protocol (`WARMUP=80`, `NQ=100`, `THREADS=8`, `PROBES=16`,
residency probe on, artifact evicted, `sync` before each pass). Deviations from the 20M
runs are only the table, the memory limits, and one extra pair at `PROBES=64` on 8 GiB
that matches the 20M thrash arms exactly.

**Before launching, two housekeeping steps that cost runs otherwise:**

```zsh
# 20.3 GB reclaimed: 6.4 containers, 11.9 volumes, 2.0 build cache
docker container prune -f; docker volume prune -f; docker image prune -f; docker builder prune -f

# a partial table from an aborted launch is worse than none: the ingest stage
# reuses it and the run then measures an incomplete corpus
rm -rf benchmarks/scratch_100m
```

### What to look for

| Expectation | Reading |
|---|---|
| 16 GiB resident, both arms similar p50 | non regression reproduces at full scale |
| 12, 8, 4 GiB collapse on the off arm to roughly 4.3 QPS or less | confirms 406 MB per query against the sequential rate |
| 12, 8, 4 GiB on arm is several times the off arm | the defect mattered at scale, not only in the 20M cell |
| `cluster_span_fault_bytes` per query near 400 MB | the bytes per query arithmetic holds at 100M |
| `aqu-sz` rising on the on arm at c=8 | the device, not the CPU, is the wall at serving concurrency |

## Regenerating `BENCHMARK_REPORT.md` for a release

`benchmarks/generate_summary.py` scans the artifacts under `benchmarks/**/results/` and
rewrites `benchmarks/results/BENCHMARK_REPORT.md`, stamping the engine version and a
session id. `session_provenance.py verify` fails on a report that mixes sessions, so a
release report means re-running the whole sweep on an idle host — not splicing single
sections:

1. competitor envelope: `benchmarks/competitors/docker_bench.sh --cpus 8 --mem 16g`
   (add `--gpu` on the GPU host)
2. published envelopes: `benchmarks/rerun_all_envelopes.sh all` (BigANN 10M, Cohere 10M,
   MuSiQue parity; `--hardware d8lds --strict-hardware` refuses to run unconstrained)
3. single-host suites: `benchmarks/ann_benchmarks/run.py`, `benchmarks/graph/`,
   `benchmarks/sql/`, BEIR, production concurrency + soak
4. `python3 benchmarks/generate_summary.py` then
   `python3 benchmarks/session_provenance.py verify`

Release delta against the previous generation (baseline read out of git, so no copy of
the old report is needed):

```zsh
python3 benchmarks/report_delta.py \
  --baseline git:<previous-release-rev>:benchmarks/results/BENCHMARK_REPORT.md \
  --new benchmarks/results/BENCHMARK_REPORT.md \
  --out benchmarks/results/BENCHMARK_DELTA_v0.19.1_to_v0.21.0.md \
  --json benchmarks/results/BENCHMARK_DELTA_v0.19.1_to_v0.21.0.json
```

The delta pairs tables by `(section, header tuple)` and rows by the cells before the first
metric column, so rows that share a quantizer but differ in `ef_search`/`n_probe`/`rf`
stay distinct. A baseline table whose headers changed is listed under "Baseline tables
with no matching table in the new report" rather than silently reporting zeros.

## Gotchas that cost time

- **`/tmp` is tmpfs here (61 GB), and a 100M cluster build spills about 112 GB.** The
  build fails fast with a shortage message rather than thrashing, but the cells will then
  run without an artifact and silently fall back to brute force scans, which look like a
  stall. Always set `TMPDIR` to a directory on the real filesystem:
  `export TMPDIR=$BIG/tmp`. This cost 33 minutes of a brute force cell
  before it was noticed.

- **The image is not the engine.** `docker-compose.neurips.yml` mounts `${WHEEL_DIR:-../dist}`
  and installs from it, so the engine comes from a host built wheel, not the baked image.
- **A stale `cargo-fuzz` tree holds the cargo build lock** and can deadlock two concurrent
  runs. Check `pgrep -af cargo` before launching.
- **`~/.config/Code/User/mcp.json` may carry macOS paths** if the editor config was synced.
- **The venv can be a dangling symlink.** `~/projects/benodb/.venv` was one, which made the
  Python gate step fail with a bare ImportError.
- **Wall clock barely advances between agent polls**, so launch long runs detached with a
  log file and read it in later calls rather than waiting inline.
- **`BDB_CACHE_GB` is a master cap across five consumers**, not one cache. Cluster cache is
  a quarter of it, so 2 GiB at 100M inside a 16 GiB envelope, which holds about 80 of 512
  clusters.
- **`--limit` and recall do not mix.** `load_ground_truth` returns None unless
  `n == dataset_count`, so a subset run reports null recall.


