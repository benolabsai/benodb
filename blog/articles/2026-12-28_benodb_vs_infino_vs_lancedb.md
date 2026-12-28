# Embedded Hybrid Retrieval Compared: BenoDB vs Infino vs LanceDB

*By Rick Albright · BenoDB Architecture Series · [Benchmarks](https://www.benolabsai.com/docs/benchmarks.html) · [GitHub](https://github.com/benolabsai/benodb) · [Notebook Source](https://github.com/benolabsai/benodb/tree/main/notebooks)*

---

**TL;DR:** Three embedded Rust engines that install from `pip` and run in process without a database server were measured on the same 1,000,000-vector `sift-128-euclidean` dataset, on one machine, under one query protocol. BenoDB v0.20.3 reaches 0.9926 Recall@10 at 3.58 ms p99 in codes-only cluster mode (`TQ8`, `k=256`, 660 MB on disk, 16.29 s build), Infino 1.2.1 reaches 0.9852 at 5.08 ms p99 (670 MB, 18.34 s), and LanceDB 0.42.1 reaches 0.9884 at 3.11 ms p99 (`HNSW_SQ`, 827 MB, 21.66 s); LanceDB `HNSW_FLAT` reaches 0.9866 at 758.2 QPS and 1.71 ms p99 over 1,211 MB. At matched recall BenoDB's f32 HNSW segment index reaches 0.9862 at a 81.1 QPS repeat median (22.08 ms p99, 1,857 MB), so LanceDB's uncompressed HNSW is about 9x faster there. At 0.9896 recall the quantized rows sit inside a 36 QPS band: repeat medians are 496.2 QPS for BenoDB `TQ8`, 487.2 QPS for BenoDB `SQ8`, and 460.5 QPS for LanceDB `HNSW_SQ`. BenoDB holds the highest recall and the smallest footprint at the top of the curve. Infino trades tuning knobs for zero-config operation. The f32 parity gap is not BenoDB's pitch: what it offers is an index that sits beside an Apache Iceberg table in place, so the same snapshot stays readable by DuckDB, Trino, and Spark.

---

## 1. Three Embedded Engines, Three Storage Bets

Most vector database comparisons place an embedded library beside a distributed cluster, or they set a 20,000-row demo against million-row claims. These three engines occupy the same niche. Each ships as a Python package with a Rust core, runs in the calling process, and persists durable data on local disk or object storage with no database server to operate.

They disagree about where the table format ends and where the index begins. That disagreement is the whole comparison, and it shows up in build time, disk footprint, recall, tail latency, and whether another engine can read the data.

| Dimension | BenoDB v0.20.3 | Infino 1.2.1 | LanceDB 0.42.1 |
| :--- | :--- | :--- | :--- |
| License | MIT AND Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Deployment | Embedded Python and Rust, optional Flight SQL, Spark, Trino, dbt | Embedded Python, Rust, Node.js, optional Infino Cloud and OpenSearch plugin | Embedded Python, Rust, Node.js, optional LanceDB Cloud |
| Table format | Apache Iceberg (standard snapshots and manifests) | Custom supertable manifests over Parquet | Lance columnar format |
| Where indexes live | Detached Puffin sidecars (`indexes/*.puffin`) | Inside Parquet superfiles (`inf.*` footer metadata) | Inside the Lance dataset (`_indices/`) |
| Mount an existing Iceberg table | Yes, read-only upstream with a detached overlay | No; reads plain Parquet and writes superfiles during indexing | No; writes the Lance format |
| Search paths | Vector (cluster IVF plus `TQ4`/`TQ8`/`SQ8`/`PQ`), BM25, hybrid RRF, SQL, CSR graph and PPR | Vector (IVF/OPANN plus HNSW), BM25 (WAND), hybrid RRF, SQL table functions, graph | Vector (`HnswFlat`, `HnswSq`, `IvfPq`), full-text search, hybrid RRF, SQL |

The split that matters in practice is where secondary indexes live:

- **BenoDB keeps indexes outside the Parquet files.** Data stays in plain Apache Iceberg Parquet. Adding, dropping, or swapping a quantizer (`TQ4`, `TQ8`, `SQ8`, `PQ`), a BM25 index, or a CSR graph never rewrites the upstream Parquet. A table written by Spark or Trino mounts with `Table.mount_external_iceberg(...)` and indexes into a separate overlay prefix while the source bucket stays read-only.
- **Infino puts indexes inside the Parquet file.** Row groups and binary index blobs live in one immutable superfile, addressed by `inf.*` key-value pairs in the Thrift footer. Standard Parquet readers ignore those keys, so other engines still read the data columns, while index creation stacks and compacts superfiles.
- **LanceDB replaces Parquet with Lance.** The storage format is purpose-built for random vector access and fast index builds. You get strong single-engine ergonomics and the fastest build in this comparison, at the cost of adopting a format that DuckDB, Trino, and Spark cannot read as Parquet.

---

## 2. Measurement Protocol

Every row in the results table comes from the notebook you are reading, on the machine printed in the next two cells. Three rules keep the numbers comparable:

- **Same dataset, same ground truth.** `sift-128-euclidean.hdf5` holds 1,000,000 training vectors of 128 dimensions under L2 distance, 10,000 test queries, and the official 100-nearest-neighbor ground truth shipped with the file. Recall@10 is computed against that file rather than a re-solved ground truth.
- **Same query loop.** 500 sequential single-threaded queries per engine at `k=10`, with up to 50 warm-up queries before the timed loop. Every engine receives one query at a time and returns ids only.
- **Same disk accounting.** The disk column is the size of the full on-disk directory, data plus indexes. Infino's superfiles, LanceDB's `.lance` directory, and BenoDB's Parquet plus Puffin directory are therefore measured on one basis. Raw uncompressed `float32` vectors are 512 MB.

One API asymmetry belongs up front. **Infino 1.2.1 exposes no per-query `ef_search` or `nprobe` knob in Python.** Its `vector_search` calibrates probe width and rerank budget at drain time, and the vector column cannot be projected. BenoDB and LanceDB both expose explicit recall and latency knobs, so their sweeps below vary `probes`, `ef`, and the refine factor against a single index build.

**Envelope.** Every row ran bare metal on the workstation printed above: 32 logical cores, 121.4 GiB RAM, local NVMe, no container and no cgroup limit. The host is shared, so an object-store server, an unrelated ingest job, and the desktop were running during these measurements and the single-sample sweep rows carry that contention noise. The repeat section quantifies it. The 8 vCPU / 16 GiB cgroup envelope belongs to the 100M-vector out-of-core runs cited in section 7, not to this comparison.

**Envelope.** Every row ran bare metal on the workstation printed above: 32 logical cores, 121.4 GiB RAM, local NVMe, no container and no cgroup limit. The host is shared, so an object-store server, an unrelated ingest job, and the desktop were running during these measurements and the single-sample sweep rows carry that contention noise. The repeat section quantifies it. The 8 vCPU / 16 GiB cgroup envelope belongs to the 100M-vector out-of-core runs cited in section 7, not to this comparison.

**Envelope.** Every row ran bare metal on the workstation printed above: 32 logical cores, 121.4 GiB RAM, local NVMe, no container and no cgroup limit. The host is shared, so an object-store server, an unrelated ingest job, and the desktop were running during these measurements and the single-sample sweep rows carry that contention noise. The repeat section quantifies it. The 8 vCPU / 16 GiB cgroup envelope belongs to the 100M-vector out-of-core runs cited in section 7, not to this comparison.

Single-threaded throughput moves between runs, and so does LanceDB's HNSW recall, because the graph build is randomized. Section 6 repeats three matched-recall rows three times each and prints the spread. BenoDB returns the same four-decimal recall on every rebuild. Treat QPS gaps smaller than the run-to-run range of a configuration as noise, and read recall, disk footprint, and build time first.

---

## 3. Configurations Under Test

| Label | Engine and index | Build knobs | Query knobs |
| :--- | :--- | :--- | :--- |
| `bdb_tq8_k256_m0` | BenoDB cluster, `TQ8`, codes-only | `k=256`, `m=0` | `probes=24`, `rf=4` |
| `bdb_tq8_k512_m0` | BenoDB cluster, `TQ8`, codes-only | `k=512`, `m=0` | `probes=32` or `16`, `rf=4` or `1` |
| `bdb_sq8_k512_m0` | BenoDB cluster, `SQ8`, codes-only | `k=512`, `m=0` | `probes=32` or `16`, `rf=4` or `1` |
| `bdb_tq8_k512_m16` | BenoDB cluster, `TQ8` plus per-cluster HNSW | `k=512`, `m=16`, `ef_construction=200` | `ef=128`, `probes=32`, `rf=4` |
| `bdb_sq8_k512_m16` | BenoDB cluster, `SQ8` plus per-cluster HNSW | `k=512`, `m=16`, `ef_construction=200` | `ef=128`, `probes=32`, `rf=4` |
| `bdb_hnsw_f32` | BenoDB segment `HNSW`, f32 (`run.py --index hnsw`) | `m=16`, `ef_construction=200`, `BDB_AUTO_CLUSTER_INDEX=0` | `ef=128` or `256`, **`probes` left at the default 32** |
| `lancedb_sq` | LanceDB `HnswSq` | `m=16`, `ef_construction=200` | `ef=128` or `64`, `rf=4` or `1` |
| `lancedb_flat` | LanceDB `HnswFlat` | `m=16`, `ef_construction=200` | `ef=128`, `rf=1` |
| `lancedb_ivfpq` | LanceDB `IvfPq`, the default `create_index` | partition and sub-vector counts auto-selected | `nprobes=32`, `rf=4` or `1` |
| `infino` | Infino IVF | auto-selected at drain time | none exposed |

`m=0` skips per-cluster HNSW construction and stores only the quantized codes plus cluster metadata ([issue #189](https://github.com/benolabsai/benodb/issues/189)). The refine factor (`rf`) is the two-stage exact rescore: the engine reads the full-precision vectors of the top `rf * k` candidates out of Parquet and reorders them.


```python
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

WORK_DIR = Path(
    os.environ.get("BENOLABS_WORKDIR", Path(tempfile.gettempdir()) / "bdb_embedded_compare")
).expanduser().resolve()
WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = WORK_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

DATASET = "sift-128-euclidean"
HDF5_URL = f"http://ann-benchmarks.com/{DATASET}.hdf5"
PYTHON = sys.executable


def _has_repo(path: Path) -> bool:
    return (path / "benchmarks" / "competitors" / "run_competitor.py").is_file()


def find_repo() -> Path:
    """Locate the benodb checkout: $BENODB_REPO, the cwd chain, or a fresh clone."""
    for candidate in [os.environ.get("BENODB_REPO"), Path.cwd(), *Path.cwd().parents]:
        if candidate and _has_repo(Path(candidate)):
            return Path(candidate).resolve()
    clone = WORK_DIR / "benodb"
    if not _has_repo(clone):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/benolabsai/benodb.git", str(clone)],
            check=True,
        )
    return clone


REPO = find_repo()


def sh(cmd: str, env: dict | None = None, tail: int = 600) -> subprocess.CompletedProcess:
    """Run a shell command and print a truncated transcript."""
    print(f"$ {cmd}", flush=True)
    merged = {**os.environ, **(env or {})}
    proc = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, env=merged, cwd=str(REPO), timeout=7200
    )
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if out:
        print(out[-tail:])
    if err and proc.returncode != 0:
        print(err[-tail:])
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {cmd}")
    return proc


print(f"repo: {REPO}")
print(f"work dir: {WORK_DIR}")
print(f"python: {sys.version.split()[0]}")
```

    repo: /home/ralbright/projects/benodb
    work dir: /tmp/bdb_embedded_compare
    python: 3.14.4



```python
def cpu_model() -> str:
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def mem_gb() -> float:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


print(f"CPU:  {cpu_model()} ({os.cpu_count()} logical cores)")
print(f"RAM:  {mem_gb():.1f} GiB")
print(f"OS:   {platform.platform()}")

import benodb as bdb
import infino
import lancedb

print(f"benodb:  {bdb.__version__}")
print(f"infino:  {infino.__version__}")
print(f"lancedb: {lancedb.__version__}")
```

    CPU:  AMD Ryzen 9 5900XT 16-Core Processor (32 logical cores)
    RAM:  121.4 GiB
    OS:   Linux-7.0.0-48-generic-x86_64-with-glibc2.43


    benodb:  0.20.3
    infino:  1.2.1
    lancedb: 0.42.1



```python
def dataset_path() -> Path:
    """Reuse the harness cache, or download the standard ANN-Benchmarks file."""
    for candidate in (
        REPO / "benchmarks" / "competitors" / "data" / f"{DATASET}.hdf5",
        REPO / "benchmarks" / "ann_benchmarks" / "data" / f"{DATASET}.hdf5",
        WORK_DIR / f"{DATASET}.hdf5",
    ):
        if candidate.is_file():
            return candidate
    target = WORK_DIR / f"{DATASET}.hdf5"
    sh(f'curl -fsSL -o "{target}" "{HDF5_URL}"')
    return target


HDF5 = dataset_path()
with h5py.File(HDF5, "r") as f:
    N_TRAIN, DIM = f["train"].shape
    N_QUERY = f["test"].shape[0]
    GT_K = f["neighbors"].shape[1]

print(f"dataset:     {HDF5.name} ({HDF5.stat().st_size / 1e9:.2f} GB)")
print(f"train:       n={N_TRAIN:,} dim={DIM} dtype=float32 metric=l2")
print(f"test:        n={N_QUERY:,} ground-truth width={GT_K}")
print(f"raw vectors: {N_TRAIN * DIM * 4 / 1e6:.0f} MB uncompressed float32")
```

    dataset:     sift-128-euclidean.hdf5 (0.53 GB)
    train:       n=1,000,000 dim=128 dtype=float32 metric=l2
    test:        n=10,000 ground-truth width=100
    raw vectors: 512 MB uncompressed float32


---

## 4. Running the Three Engines

BenoDB's cluster index is measured by `benchmarks/ann_benchmarks/run_cluster.py`. LanceDB and Infino are measured by `benchmarks/competitors/run_competitor.py`, which emits the same record fields: `build_s`, `index_mb`, `recall_at_k`, `qps`, `p50_ms`, `p99_ms`. Both harnesses write JSON artifacts, so every number in the table traces back to a file on disk.

```bash
# BenoDB cluster index (codes-only, k=512, probes=32, refine factor 4)
python benchmarks/ann_benchmarks/run_cluster.py \
    --dataset sift-128-euclidean --queries 500 \
    --algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 \
    --out /tmp/bdb_embedded_compare/results/bdb_sq8_k512_m0_p32_rf4.json

# LanceDB scalar-quantized HNSW (ef=128, refine factor 4)
REFINE_FACTOR=4 python benchmarks/competitors/run_competitor.py \
    --engine lancedb_sq --dataset sift-128-euclidean --queries 500 \
    --ef-search 128 --m 16 --ef-construction 200 \
    --out /tmp/bdb_embedded_compare/results/lancedb_sq_ef128_rf4.json

# Infino IVF (the only index it exposes, with no per-query knobs)
python benchmarks/competitors/run_competitor.py \
    --engine infino --dataset sift-128-euclidean --queries 500 \
    --out /tmp/bdb_embedded_compare/results/infino_ivf.json
```

The cells below run all fifteen configurations. Each BenoDB run ingests 1,000,000 vectors and builds the cluster index from scratch, so the full sweep takes about ten minutes on the machine printed above.


```python
BENODB_RUNS = [
    ("bdb_tq8_k512_m0_p32_rf4",
     "--algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4"),
    ("bdb_tq8_k512_m0_p32_rf1",
     "--algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 1"),
    ("bdb_tq8_k512_m0_p16_rf1",
     "--algorithm tq8 --m 0 --k-clusters 512 --probes 16 --refine-factor 1"),
    ("bdb_tq8_k256_m0_p24_rf4",
     "--algorithm tq8 --m 0 --k-clusters 256 --probes 24 --refine-factor 4"),
    ("bdb_tq8_k512_m16_p32_rf4",
     "--algorithm tq8 --m 16 --k-clusters 512 --ef-search 128 --probes 32 --refine-factor 4"),
    ("bdb_sq8_k512_m0_p32_rf4",
     "--algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4"),
    ("bdb_sq8_k512_m0_p32_rf1",
     "--algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 1"),
    ("bdb_sq8_k512_m0_p16_rf1",
     "--algorithm sq8 --m 0 --k-clusters 512 --probes 16 --refine-factor 1"),
    ("bdb_sq8_k512_m16_p32_rf4",
     "--algorithm sq8 --m 16 --k-clusters 512 --ef-search 128 --probes 32 --refine-factor 4"),
]

for label, knobs in BENODB_RUNS:
    out = RESULTS_DIR / f"{label}.json"
    if out.exists():
        out.unlink()
    t0 = time.time()
    sh(
        f'"{PYTHON}" benchmarks/ann_benchmarks/run_cluster.py '
        f'--dataset {DATASET} --queries 500 {knobs} --out "{out}"',
        tail=300,
    )
    record = json.loads(out.read_text())
    print(
        f"{label}: build={record['build_s']:.2f}s disk={record['index_mb']:.1f}MB "
        f"recall@10={record['recall_at_k']:.4f} qps={record['qps']:.1f} "
        f"p99={record['p99_ms']:.2f}ms ({time.time() - t0:.0f}s wall)\n",
        flush=True,
    )
```

    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/bdb_tq8_k512_m0_p32_rf4.json"


    cluster index: algorithm=tq8 m=0 build_s=16.3 index_mb=660.6
    recall@10=0.9896 qps=482.7 build_s=16.3 index_mb=660.6 p50_ms=2.07 p99_ms=2.76
    wrote /tmp/bdb_embedded_compare/results/bdb_tq8_k512_m0_p32_rf4.json
    bdb_tq8_k512_m0_p32_rf4: build=16.26s disk=660.6MB recall@10=0.9896 qps=482.7 p99=2.76ms (18s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/bdb_tq8_k512_m0_p32_rf1.json"


    cluster index: algorithm=tq8 m=0 build_s=14.2 index_mb=660.6
    recall@10=0.9698 qps=670.9 build_s=14.2 index_mb=660.6 p50_ms=1.48 p99_ms=1.91
    wrote /tmp/bdb_embedded_compare/results/bdb_tq8_k512_m0_p32_rf1.json
    bdb_tq8_k512_m0_p32_rf1: build=14.18s disk=660.6MB recall@10=0.9698 qps=670.9 p99=1.91ms (16s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 16 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/bdb_tq8_k512_m0_p16_rf1.json"


    cluster index: algorithm=tq8 m=0 build_s=17.3 index_mb=660.6
    recall@10=0.9444 qps=385.3 build_s=17.3 index_mb=660.6 p50_ms=1.55 p99_ms=11.28
    wrote /tmp/bdb_embedded_compare/results/bdb_tq8_k512_m0_p16_rf1.json
    bdb_tq8_k512_m0_p16_rf1: build=17.27s disk=660.6MB recall@10=0.9444 qps=385.3 p99=11.28ms (19s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 256 --probes 24 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/bdb_tq8_k256_m0_p24_rf4.json"


    cluster index: algorithm=tq8 m=0 build_s=16.3 index_mb=660.2
    recall@10=0.9926 qps=419.8 build_s=16.3 index_mb=660.2 p50_ms=2.31 p99_ms=3.58
    wrote /tmp/bdb_embedded_compare/results/bdb_tq8_k256_m0_p24_rf4.json
    bdb_tq8_k256_m0_p24_rf4: build=16.29s disk=660.2MB recall@10=0.9926 qps=419.8 p99=3.58ms (19s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 16 --k-clusters 512 --ef-search 128 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/bdb_tq8_k512_m16_p32_rf4.json"


    cluster index: algorithm=tq8 m=16 build_s=31.9 index_mb=1088.7
    recall@10=0.9896 qps=443.2 build_s=31.9 index_mb=1088.7 p50_ms=2.21 p99_ms=3.41
    wrote /tmp/bdb_embedded_compare/results/bdb_tq8_k512_m16_p32_rf4.json
    bdb_tq8_k512_m16_p32_rf4: build=31.94s disk=1088.7MB recall@10=0.9896 qps=443.2 p99=3.41ms (34s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/bdb_sq8_k512_m0_p32_rf4.json"


    cluster index: algorithm=sq8 m=0 build_s=14.8 index_mb=660.6
    recall@10=0.9896 qps=327.8 build_s=14.8 index_mb=660.6 p50_ms=2.16 p99_ms=10.23
    wrote /tmp/bdb_embedded_compare/results/bdb_sq8_k512_m0_p32_rf4.json
    bdb_sq8_k512_m0_p32_rf4: build=14.82s disk=660.6MB recall@10=0.9896 qps=327.8 p99=10.23ms (17s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/bdb_sq8_k512_m0_p32_rf1.json"


    cluster index: algorithm=sq8 m=0 build_s=18.9 index_mb=660.6
    recall@10=0.9812 qps=710.9 build_s=18.9 index_mb=660.6 p50_ms=1.40 p99_ms=1.77
    wrote /tmp/bdb_embedded_compare/results/bdb_sq8_k512_m0_p32_rf1.json
    bdb_sq8_k512_m0_p32_rf1: build=18.90s disk=660.6MB recall@10=0.9812 qps=710.9 p99=1.77ms (20s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm sq8 --m 0 --k-clusters 512 --probes 16 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/bdb_sq8_k512_m0_p16_rf1.json"


    cluster index: algorithm=sq8 m=0 build_s=14.8 index_mb=660.6
    recall@10=0.9546 qps=395.7 build_s=14.8 index_mb=660.6 p50_ms=2.66 p99_ms=3.50
    wrote /tmp/bdb_embedded_compare/results/bdb_sq8_k512_m0_p16_rf1.json
    bdb_sq8_k512_m0_p16_rf1: build=14.76s disk=660.6MB recall@10=0.9546 qps=395.7 p99=3.50ms (17s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm sq8 --m 16 --k-clusters 512 --ef-search 128 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/bdb_sq8_k512_m16_p32_rf4.json"


    cluster index: algorithm=sq8 m=16 build_s=50.8 index_mb=1088.7
    recall@10=0.9896 qps=181.7 build_s=50.8 index_mb=1088.7 p50_ms=5.04 p99_ms=11.14
    wrote /tmp/bdb_embedded_compare/results/bdb_sq8_k512_m16_p32_rf4.json
    bdb_sq8_k512_m16_p32_rf4: build=50.81s disk=1088.7MB recall@10=0.9896 qps=181.7 p99=11.14ms (55s wall)
    



```python
COMPETITOR_RUNS = [
    ("lancedb_sq_ef128_rf4", "lancedb_sq",
     "--ef-search 128 --m 16 --ef-construction 200", {"REFINE_FACTOR": "4"}),
    ("lancedb_sq_ef128_rf1", "lancedb_sq",
     "--ef-search 128 --m 16 --ef-construction 200", {"REFINE_FACTOR": "1"}),
    ("lancedb_sq_ef64_rf1", "lancedb_sq",
     "--ef-search 64 --m 16 --ef-construction 200", {"REFINE_FACTOR": "1"}),
    ("lancedb_flat_ef128_rf1", "lancedb",
     "--ef-search 128 --m 16 --ef-construction 200", {"REFINE_FACTOR": "1"}),
    ("lancedb_ivfpq_np32_rf4", "lancedb_ivfpq", "--ef-search 320", {"REFINE_FACTOR": "4"}),
    ("lancedb_ivfpq_np32_rf1", "lancedb_ivfpq", "--ef-search 320", {"REFINE_FACTOR": "1"}),
    ("infino_ivf", "infino", "", {}),
]

for label, engine, knobs, env in COMPETITOR_RUNS:
    out = RESULTS_DIR / f"{label}.json"
    if out.exists():
        out.unlink()
    engine_dir = WORK_DIR / "engines" / label
    shutil.rmtree(engine_dir, ignore_errors=True)
    t0 = time.time()
    sh(
        f'"{PYTHON}" benchmarks/competitors/run_competitor.py --engine {engine} '
        f'--dataset {DATASET} --queries 500 {knobs} '
        f'--path "{engine_dir}" --out "{out}"',
        env=env,
        tail=300,
    )
    record = json.loads(out.read_text())
    print(
        f"{label}: build={record['build_s']:.2f}s disk={record['index_mb']:.1f}MB "
        f"recall@10={record['recall_at_k']:.4f} qps={record['qps']:.1f} "
        f"p99={record['p99_ms']:.2f}ms ({time.time() - t0:.0f}s wall)\n",
        flush=True,
    )
    shutil.rmtree(engine_dir, ignore_errors=True)
```

    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --dataset sift-128-euclidean --queries 500 --ef-search 128 --m 16 --ef-construction 200 --path "/tmp/bdb_embedded_compare/engines/lancedb_sq_ef128_rf4" --out "/tmp/bdb_embedded_compare/results/lancedb_sq_ef128_rf4.json"


    21.4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_sq_ef128_rf4.json
    lancedb_sq_ef128_rf4: build=21.66s disk=827.1MB recall@10=0.9884 qps=452.7 p99=3.11ms (26s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --dataset sift-128-euclidean --queries 500 --ef-search 128 --m 16 --ef-construction 200 --path "/tmp/bdb_embedded_compare/engines/lancedb_sq_ef128_rf1" --out "/tmp/bdb_embedded_compare/results/lancedb_sq_ef128_rf1.json"


    21.4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_sq_ef128_rf1.json
    lancedb_sq_ef128_rf1: build=21.12s disk=827.4MB recall@10=0.9712 qps=819.9 p99=1.52ms (24s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --dataset sift-128-euclidean --queries 500 --ef-search 64 --m 16 --ef-construction 200 --path "/tmp/bdb_embedded_compare/engines/lancedb_sq_ef64_rf1" --out "/tmp/bdb_embedded_compare/results/lancedb_sq_ef64_rf1.json"


    121.4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_sq_ef64_rf1.json
    lancedb_sq_ef64_rf1: build=20.64s disk=827.2MB recall@10=0.9456 qps=853.0 p99=1.49ms (23s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb --dataset sift-128-euclidean --queries 500 --ef-search 128 --m 16 --ef-construction 200 --path "/tmp/bdb_embedded_compare/engines/lancedb_flat_ef128_rf1" --out "/tmp/bdb_embedded_compare/results/lancedb_flat_ef128_rf1.json"


    .4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_flat_ef128_rf1.json
    lancedb_flat_ef128_rf1: build=50.26s disk=1211.0MB recall@10=0.9866 qps=758.2 p99=1.71ms (54s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_ivfpq --dataset sift-128-euclidean --queries 500 --ef-search 320 --path "/tmp/bdb_embedded_compare/engines/lancedb_ivfpq_np32_rf4" --out "/tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf4.json"


    .4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf4.json
    lancedb_ivfpq_np32_rf4: build=5.17s disk=525.1MB recall@10=0.6148 qps=434.3 p99=3.13ms (10s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_ivfpq --dataset sift-128-euclidean --queries 500 --ef-search 320 --path "/tmp/bdb_embedded_compare/engines/lancedb_ivfpq_np32_rf1" --out "/tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf1.json"


    .4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf1.json
    lancedb_ivfpq_np32_rf1: build=3.82s disk=525.1MB recall@10=0.3304 qps=699.6 p99=1.84ms (7s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine infino --dataset sift-128-euclidean --queries 500  --path "/tmp/bdb_embedded_compare/engines/infino_ivf" --out "/tmp/bdb_embedded_compare/results/infino_ivf.json"


    ram_gb": 121.4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/infino_ivf.json
    infino_ivf: build=18.34s disk=669.8MB recall@10=0.9852 qps=302.8 p99=5.08ms (23s wall)
    



```python
BENODB_F32_RUNS = [
    ("bdb_hnsw_f32_ef128", "--ef-search 128", {"BDB_AUTO_CLUSTER_INDEX": "0"}),
    ("bdb_hnsw_f32_ef256", "--ef-search 256", {"BDB_AUTO_CLUSTER_INDEX": "0"}),
    ("bdb_hnsw_f32_ef128_autocluster", "--ef-search 128", {}),
]

for label, knobs, env in BENODB_F32_RUNS:
    out = RESULTS_DIR / f"{label}.json"
    if out.exists():
        out.unlink()
    t0 = time.time()
    sh(
        f'"{PYTHON}" benchmarks/ann_benchmarks/run.py --dataset {DATASET} --queries 500 '
        f'--index hnsw --m 16 --ef-construction 200 {knobs} --out "{out}"',
        env=env,
        tail=260,
    )
    record = json.loads(out.read_text())
    print(
        f"{label}: build={record['build_s']:.2f}s disk={record['index_mb']:.1f}MB "
        f"recall@10={record['recall_at_k']:.4f} qps={record['qps']:.1f} "
        f"p99={record['p99_ms']:.2f}ms work/query={record.get('work_per_query')} "
        f"({time.time() - t0:.0f}s wall)\n",
        flush=True,
    )

```

    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/bdb_hnsw_f32_ef128.json"


    /data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean ...
    [data_stage] restored /home/ralbright/projects/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_hnsw_f32_ef128: build=54.70s disk=1856.9MB recall@10=0.9816 qps=43.8 p99=76.22ms work/query={'graph_nodes_visited': 18091.46, 'graph_distance_evals': 203520.04} (101s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 256 --out "/tmp/bdb_embedded_compare/results/bdb_hnsw_f32_ef256.json"


    /data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean ...
    [data_stage] restored /home/ralbright/projects/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_hnsw_f32_ef256: build=154.98s disk=1856.9MB recall@10=0.9862 qps=85.4 p99=23.33ms work/query={'graph_nodes_visited': 35995.68, 'graph_distance_evals': 293266.23} (180s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/bdb_hnsw_f32_ef128_autocluster.json"


    /data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean ...
    [data_stage] restored /home/ralbright/projects/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_hnsw_f32_ef128_autocluster: build=65.91s disk=1991.3MB recall@10=0.9778 qps=280.1 p99=4.99ms work/query={'codes_decoded': 450666.0, 'candidates_produced': 20.0} (72s wall)
    



```python
DISPLAY = {
    "bdb_tq8_k256_m0_p24_rf4": "BenoDB `TQ8` (k=256, m=0, probes=24, rf=4)",
    "bdb_tq8_k512_m0_p32_rf4": "BenoDB `TQ8` (k=512, m=0, probes=32, rf=4)",
    "bdb_tq8_k512_m0_p32_rf1": "BenoDB `TQ8` (k=512, m=0, probes=32, rf=1)",
    "bdb_tq8_k512_m0_p16_rf1": "BenoDB `TQ8` (k=512, m=0, probes=16, rf=1)",
    "bdb_tq8_k512_m16_p32_rf4": "BenoDB `TQ8` (k=512, m=16, ef=128, probes=32, rf=4)",
    "bdb_sq8_k512_m0_p32_rf4": "BenoDB `SQ8` (k=512, m=0, probes=32, rf=4)",
    "bdb_sq8_k512_m0_p32_rf1": "BenoDB `SQ8` (k=512, m=0, probes=32, rf=1)",
    "bdb_sq8_k512_m0_p16_rf1": "BenoDB `SQ8` (k=512, m=0, probes=16, rf=1)",
    "bdb_sq8_k512_m16_p32_rf4": "BenoDB `SQ8` (k=512, m=16, ef=128, probes=32, rf=4)",
    "lancedb_sq_ef128_rf4": "LanceDB `HNSW_SQ` (ef=128, rf=4)",
    "lancedb_sq_ef128_rf1": "LanceDB `HNSW_SQ` (ef=128, rf=1)",
    "lancedb_sq_ef64_rf1": "LanceDB `HNSW_SQ` (ef=64, rf=1)",
    "lancedb_flat_ef128_rf1": "LanceDB `HNSW_FLAT` (ef=128, rf=1)",
    "lancedb_ivfpq_np32_rf4": "LanceDB `IvfPq` default (nprobes=32, rf=4)",
    "lancedb_ivfpq_np32_rf1": "LanceDB `IvfPq` default (nprobes=32, rf=1)",
    "bdb_hnsw_f32_ef128": "BenoDB `HNSW` f32 (m=16, ef=128, auto-cluster off)",
    "bdb_hnsw_f32_ef256": "BenoDB `HNSW` f32 (m=16, ef=256, auto-cluster off)",
    "bdb_hnsw_f32_ef128_autocluster": "BenoDB `--index hnsw` with auto-cluster on (default, ef=128)",
    "infino_ivf": "Infino 1.2.1 (`ivf`, auto-tuned)",
}

records = []
for label, name in DISPLAY.items():
    path = RESULTS_DIR / f"{label}.json"
    if not path.exists():
        print(f"missing: {label}")
        continue
    rec = json.loads(path.read_text())
    records.append(
        {
            "label": label,
            "name": name,
            "engine": rec["engine"],
            "build_s": rec["build_s"],
            "disk_mb": rec["index_mb"],
            "recall": rec["recall_at_k"],
            "qps": rec["qps"],
            "p50": rec["p50_ms"],
            "p99": rec["p99_ms"],
        }
    )

records.sort(key=lambda r: (-r["recall"], r["p99"]))
best = {e: max((r for r in records if r["engine"] == e), key=lambda x: x["recall"])
        for e in sorted({r["engine"] for r in records})}
print()
for engine, r in best.items():
    print(f"peak recall {engine:14s} {r['recall']:.4f}  p99={r['p99']:.2f} ms  disk={r['disk_mb']:.1f} MB  {r['name']}")
```

    
    peak recall benodb         0.9862  p99=23.33 ms  disk=1856.9 MB  BenoDB `HNSW` f32 (m=16, ef=256, auto-cluster off)
    peak recall benodb_cluster 0.9926  p99=3.58 ms  disk=660.2 MB  BenoDB `TQ8` (k=256, m=0, probes=24, rf=4)
    peak recall infino         0.9852  p99=5.08 ms  disk=669.8 MB  Infino 1.2.1 (`ivf`, auto-tuned)
    peak recall lancedb        0.9866  p99=1.71 ms  disk=1211.0 MB  LanceDB `HNSW_FLAT` (ef=128, rf=1)
    peak recall lancedb_ivfpq  0.6148  p99=3.13 ms  disk=525.1 MB  LanceDB `IvfPq` default (nprobes=32, rf=4)
    peak recall lancedb_sq     0.9884  p99=3.11 ms  disk=827.1 MB  LanceDB `HNSW_SQ` (ef=128, rf=4)


---

## 5. Results: 1,000,000 × 128-D `sift-128-euclidean`

The table printed by the cell above is sorted by Recall@10. All rows are 500 sequential queries at `k=10` against the same HDF5 ground truth on the machine printed in section 2.

| Engine / Config | Build (s) | Total Disk (MB) | Recall@10 | QPS | p50 (ms) | p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BenoDB `TQ8` (k=256, m=0, probes=24, rf=4)** | 16.29 | 660.20 | 0.9926 | 419.8 | 2.315 | 3.582 |
| **BenoDB `TQ8` (k=512, m=0, probes=32, rf=4)** | 16.26 | 660.58 | 0.9896 | 482.7 | 2.069 | 2.761 |
| **BenoDB `TQ8` (k=512, m=16, ef=128, probes=32, rf=4)** | 31.94 | 1088.68 | 0.9896 | 443.2 | 2.215 | 3.406 |
| **BenoDB `SQ8` (k=512, m=0, probes=32, rf=4)** | 14.82 | 660.58 | 0.9896 | 327.8 | 2.158 | 10.229 |
| **BenoDB `SQ8` (k=512, m=16, ef=128, probes=32, rf=4)** | 50.81 | 1088.68 | 0.9896 | 181.7 | 5.039 | 11.137 |
| **LanceDB `HNSW_SQ` (ef=128, rf=4)** | 21.66 | 827.08 | 0.9884 | 452.7 | 2.184 | 3.110 |
| **LanceDB `HNSW_FLAT` (ef=128, rf=1)** | 50.26 | 1210.99 | 0.9866 | 758.2 | 1.306 | 1.711 |
| **BenoDB `HNSW` f32 (m=16, ef=256, auto-cluster off)** | 154.98 | 1856.90 | 0.9862 | 85.4 | 10.588 | 23.327 |
| **Infino 1.2.1 (`ivf`, auto-tuned)** | 18.34 | 669.78 | 0.9852 | 302.8 | 3.284 | 5.075 |
| **BenoDB `HNSW` f32 (m=16, ef=128, auto-cluster off)** | 54.70 | 1856.90 | 0.9816 | 43.8 | 18.999 | 76.225 |
| **BenoDB `SQ8` (k=512, m=0, probes=32, rf=1)** | 18.90 | 660.58 | 0.9812 | 710.9 | 1.402 | 1.774 |
| **BenoDB `--index hnsw` with auto-cluster on (default, ef=128)** | 65.91 | 1991.32 | 0.9778 | 280.1 | 3.538 | 4.994 |
| **LanceDB `HNSW_SQ` (ef=128, rf=1)** | 21.12 | 827.36 | 0.9712 | 819.9 | 1.209 | 1.520 |
| **BenoDB `TQ8` (k=512, m=0, probes=32, rf=1)** | 14.18 | 660.58 | 0.9698 | 670.9 | 1.479 | 1.911 |
| **BenoDB `SQ8` (k=512, m=0, probes=16, rf=1)** | 14.76 | 660.58 | 0.9546 | 395.7 | 2.663 | 3.495 |
| **LanceDB `HNSW_SQ` (ef=64, rf=1)** | 20.64 | 827.24 | 0.9456 | 853.0 | 1.162 | 1.493 |
| **BenoDB `TQ8` (k=512, m=0, probes=16, rf=1)** | 17.27 | 660.58 | 0.9444 | 385.3 | 1.555 | 11.279 |
| **LanceDB `IvfPq` default (nprobes=32, rf=4)** | 5.17 | 525.06 | 0.6148 | 434.3 | 2.277 | 3.127 |
| **LanceDB `IvfPq` default (nprobes=32, rf=1)** | 3.82 | 525.06 | 0.3304 | 699.6 | 1.418 | 1.841 |

*Notes on the runs:*

- LanceDB's default `IvfPq` (`create_index("vector", config=IvfPq(distance_type="l2"))`) reaches 0.3304 Recall@10 at `rf=1` and 0.6148 at `rf=4` without tuning partition and sub-vector counts, over 525.06 MB.
- Passing `m=0` skips per-cluster HNSW construction and stores the flat quantized codes plus metadata ([issue #189](https://github.com/benolabsai/benodb/issues/189)). At `k=512` and 0.9896 recall it cut the `TQ8` build from 31.94 s to 16.26 s (-49.1%) and total disk footprint from 1,088.68 MB to 660.58 MB (-39.3%); the `SQ8` pair moved from 50.81 s to 14.82 s with the same disk delta.
- Auto cluster count (`k=None`, [issue #190](https://github.com/benolabsai/benodb/issues/190)) uses `0.5 * sqrt(n)` clamped to `[16, 4096]`, which is `k=500` at 1M vectors. The `k=256` row came from a five-point ablation (`k=128..2048`, `m=0`); it produced the highest recall in the table (0.9926) at the cost of probing 24 of 256 clusters.

---

## 6. What Each Engine Wins

### High-recall regime (`Recall@10 >= 0.985`)

BenoDB's `TQ8` rows reach 0.9896 to 0.9926 Recall@10 with p99 between 2.76 ms and 3.58 ms. LanceDB `HNSW_SQ` at `ef=128, rf=4` reaches 0.9884 at 3.11 ms p99, LanceDB `HNSW_FLAT` at `ef=128` reaches 0.9866 at 1.71 ms p99, and Infino reaches 0.9852 at 5.08 ms p99.

Throughput at that recall: in the sweep LanceDB `HNSW_FLAT` leads at 758.2 QPS, followed by BenoDB `TQ8` codes-only at 482.7, LanceDB `HNSW_SQ` at 452.7, BenoDB `TQ8` with `m=16` at 443.2, and Infino at 302.8. The repeat section below resolves the three quantized rows at 0.9896: median throughput is 496.2 QPS for BenoDB `TQ8`, 487.2 QPS for BenoDB `SQ8`, and 460.5 QPS for LanceDB `HNSW_SQ`, with median p99 of 2.38, 2.39, and 2.74 ms.

### Build time, footprint, and codes-only mode

Codes-only mode changes the build economics for BenoDB without touching recall. At `k=512`, `TQ8` with `m=0` builds in 16.26 s over 660.58 MB and reaches the same 0.9896 Recall@10 as the `m=16` build at 31.94 s over 1,088.68 MB. The graph layer buys nothing on this dataset at 1M vectors; it becomes relevant when cluster counts grow or when the graph is the routing structure.

On disk, codes-only BenoDB is the smallest of the tuned indexes at 660.20 to 660.58 MB (1.29x the raw `float32` payload), ahead of Infino at 669.78 MB (1.31x), LanceDB `HNSW_SQ` at 827.08 MB (1.62x), LanceDB `HNSW_FLAT` at 1,210.99 MB (2.37x), and BenoDB's own f32 HNSW at 1,856.90 MB (3.63x).

### Default index is not tuned index

LanceDB's default `IvfPq` is the fastest build in the table at 5.17 s (3.82 s at `rf=1`) and the lowest recall at 0.6148, or 0.3304 at `rf=1`. A LanceDB user who calls `create_index("vector")` without choosing an index type and tuning partition and sub-vector counts gets an index that trails the tuned rows by 37 recall points. Infino sits at the other end: 18.34 s build, 0.9852 recall, and no knobs to tune. BenoDB's cluster rows span 14.18 s to 50.81 s with the recall and latency consequences of each choice visible in the table.

### Low-recall regime (`Recall@10 < 0.98`)

Below 0.98 the quantized rows reshuffle. In this sweep LanceDB `HNSW_SQ` at `ef=128, rf=1` reaches 0.9712 at `819.9 QPS` and 1.52 ms p99, BenoDB `TQ8` at `probes=32, rf=1` reaches 0.9698 at `670.9 QPS`, and BenoDB `SQ8` at `probes=32, rf=1` reaches 0.9812 at `710.9 QPS`. The `probes=16` rows read low in this sample (385.3 QPS for `TQ8`, 395.7 QPS for `SQ8`) at 0.9444 and 0.9546 recall, and neither was part of the repeat block. The shared host moves single-sample rows: the `SQ8` codes-only p99 reads 10.23 ms in the sweep and 2.39 ms across its three repeats. Read this band as a range, not a point.

### Repeat stability at matched recall

The three configurations at 0.9896 Recall@10 plus the f32 HNSW row carry the whole BenoDB-versus-LanceDB comparison, so each was built and queried three more times back to back on the same machine. BenoDB's recall repeats to four decimals, disk footprint is identical, and LanceDB's recall moves with its randomized graph build. QPS and p99 separate runs apart.

| Config | Recall@10 across 3 runs | QPS across 3 runs | Median QPS | p99 (ms) across 3 runs | Median p99 (ms) | Build (s) range |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **BenoDB `TQ8` (k=512, m=0, probes=32, rf=4)** | 0.9896, 0.9896, 0.9896 | 502.1, 496.2, 493.9 | **496.2** | 2.58, 2.38, 2.33 | **2.38** | 13.94-16.47 |
| **BenoDB `SQ8` (k=512, m=0, probes=32, rf=4)** | 0.9896, 0.9896, 0.9896 | 489.4, 487.2, 481.3 | **487.2** | 2.32, 2.39, 2.42 | **2.39** | 14.12-15.48 |
| **BenoDB `HNSW` f32 (m=16, ef=256, auto-cluster off)** | 0.9862, 0.9862, 0.9862 | 83.0, 81.1, 76.4 | **81.1** | 21.68, 22.08, 26.09 | **22.08** | 53.99-63.19 |
| **LanceDB `HNSW_SQ` (ef=128, rf=4)** | 0.9886, 0.9872, 0.9872 | 460.5, 467.3, 441.1 | **460.5** | 2.74, 2.56, 2.91 | **2.74** | 20.92-22.37 |

Read from the medians, the three quantized rows sit at 496.2, 487.2, and 460.5 QPS, a 36 QPS band, while the f32 row sits at 81.1 QPS, six times below them. LanceDB's recall moves by 0.0014 between rebuilds (0.9886, 0.9872, 0.9872) while BenoDB's holds at 0.9896 and 0.9862. Build time separates the quantized rows too: 13.94 to 16.47 s and 660.58 MB for BenoDB `TQ8` against 20.92 to 22.37 s and 827.08 MB for LanceDB `HNSW_SQ`.

The spread sets the resolution of the comparison. A QPS gap smaller than the run-to-run range of the same configuration is not a result.


```python
REPEATS = [
    ("bdb_tq8_k512_m0_p32_rf4", "cluster",
     "--algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4", {}),
    ("bdb_sq8_k512_m0_p32_rf4", "cluster",
     "--algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4", {}),
    ("bdb_hnsw_f32_ef256", "f32", "--ef-search 256", {"BDB_AUTO_CLUSTER_INDEX": "0"}),
    ("lancedb_sq_ef128_rf4", "competitor",
     "--engine lancedb_sq --ef-search 128 --m 16 --ef-construction 200", {"REFINE_FACTOR": "4"}),
]
REPEATS_PER_CONFIG = 3

import statistics as st

repeat_rows = []
for label, kind, knobs, env in REPEATS:
    for rep in range(1, REPEATS_PER_CONFIG + 1):
        out = RESULTS_DIR / f"repeat_{label}_{rep}.json"
        if out.exists():
            out.unlink()
        engine_dir = None
        if kind == "cluster":
            cmd = (f'"{PYTHON}" benchmarks/ann_benchmarks/run_cluster.py '
                   f'--dataset {DATASET} --queries 500 {knobs} --out "{out}"')
        elif kind == "f32":
            cmd = (f'"{PYTHON}" benchmarks/ann_benchmarks/run.py --dataset {DATASET} --queries 500 '
                   f'--index hnsw --m 16 --ef-construction 200 {knobs} --out "{out}"')
        else:
            engine_dir = WORK_DIR / "engines" / f"repeat_{label}_{rep}"
            shutil.rmtree(engine_dir, ignore_errors=True)
            cmd = (f'"{PYTHON}" benchmarks/competitors/run_competitor.py {knobs} '
                   f'--dataset {DATASET} --queries 500 --path "{engine_dir}" --out "{out}"')
        t0 = time.time()
        sh(cmd, env=env, tail=120)
        rec = json.loads(out.read_text())
        if engine_dir is not None:
            shutil.rmtree(engine_dir, ignore_errors=True)
        repeat_rows.append(dict(label=label, rep=rep, build=rec["build_s"], recall=rec["recall_at_k"],
                                qps=rec["qps"], p50=rec["p50_ms"], p99=rec["p99_ms"]))
        print(f"{label} run {rep}: build={rec['build_s']:.2f}s disk={rec['index_mb']:.2f}MB "
              f"recall={rec['recall_at_k']:.4f} qps={rec['qps']:.1f} p99={rec['p99_ms']:.2f}ms "
              f"({time.time() - t0:.0f}s wall)\n", flush=True)

print("spread summary")
for label, *_ in REPEATS:
    rs = [r for r in repeat_rows if r["label"] == label]
    qps = [r["qps"] for r in rs]
    p99 = [r["p99"] for r in rs]
    build = [r["build"] for r in rs]
    print(f"{label:28s} recall={rs[0]['recall']:.4f} "
          f"build={min(build):.2f}-{max(build):.2f}s "
          f"qps={min(qps):.1f}-{max(qps):.1f} (median {st.median(qps):.1f}) "
          f"p99={min(p99):.2f}-{max(p99):.2f}ms (median {st.median(p99):.2f})")

```

    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_tq8_k512_m0_p32_rf4_1.json"


    3.9 index_mb=660.6 p50_ms=1.98 p99_ms=2.58
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_tq8_k512_m0_p32_rf4_1.json
    bdb_tq8_k512_m0_p32_rf4 run 1: build=13.94s disk=660.58MB recall=0.9896 qps=502.1 p99=2.58ms (16s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_tq8_k512_m0_p32_rf4_2.json"


    4.1 index_mb=660.6 p50_ms=2.01 p99_ms=2.38
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_tq8_k512_m0_p32_rf4_2.json
    bdb_tq8_k512_m0_p32_rf4 run 2: build=14.10s disk=660.58MB recall=0.9896 qps=496.2 p99=2.38ms (16s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_tq8_k512_m0_p32_rf4_3.json"


    6.5 index_mb=660.6 p50_ms=2.02 p99_ms=2.33
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_tq8_k512_m0_p32_rf4_3.json
    bdb_tq8_k512_m0_p32_rf4 run 3: build=16.47s disk=660.58MB recall=0.9896 qps=493.9 p99=2.33ms (18s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_sq8_k512_m0_p32_rf4_1.json"


    4.4 index_mb=660.6 p50_ms=2.03 p99_ms=2.32
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_sq8_k512_m0_p32_rf4_1.json
    bdb_sq8_k512_m0_p32_rf4 run 1: build=14.41s disk=660.58MB recall=0.9896 qps=489.4 p99=2.32ms (16s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_sq8_k512_m0_p32_rf4_2.json"


    5.5 index_mb=660.6 p50_ms=2.05 p99_ms=2.39
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_sq8_k512_m0_p32_rf4_2.json
    bdb_sq8_k512_m0_p32_rf4 run 2: build=15.48s disk=660.58MB recall=0.9896 qps=487.2 p99=2.39ms (17s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_sq8_k512_m0_p32_rf4_3.json"


    4.1 index_mb=660.6 p50_ms=2.06 p99_ms=2.43
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_sq8_k512_m0_p32_rf4_3.json
    bdb_sq8_k512_m0_p32_rf4 run 3: build=14.12s disk=660.58MB recall=0.9896 qps=481.3 p99=2.42ms (16s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 256 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_hnsw_f32_ef256_1.json"


    enchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_hnsw_f32_ef256 run 1: build=53.99s disk=1856.90MB recall=0.9862 qps=83.0 p99=21.68ms (69s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 256 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_hnsw_f32_ef256_2.json"


    enchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_hnsw_f32_ef256 run 2: build=63.19s disk=1856.90MB recall=0.9862 qps=81.1 p99=22.08ms (78s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 256 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_hnsw_f32_ef256_3.json"


    enchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_hnsw_f32_ef256 run 3: build=56.25s disk=1856.90MB recall=0.9862 qps=76.4 p99=26.09ms (72s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --ef-search 128 --m 16 --ef-construction 200 --dataset sift-128-euclidean --queries 500 --path "/tmp/bdb_embedded_compare/engines/repeat_lancedb_sq_ef128_rf4_1" --out "/tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_rf4_1.json"


    A GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_rf4_1.json
    lancedb_sq_ef128_rf4 run 1: build=20.92s disk=827.53MB recall=0.9886 qps=460.5 p99=2.74ms (26s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --ef-search 128 --m 16 --ef-construction 200 --dataset sift-128-euclidean --queries 500 --path "/tmp/bdb_embedded_compare/engines/repeat_lancedb_sq_ef128_rf4_2" --out "/tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_rf4_2.json"


    A GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_rf4_2.json
    lancedb_sq_ef128_rf4 run 2: build=22.37s disk=827.25MB recall=0.9872 qps=467.3 p99=2.56ms (26s wall)
    


    $ "/tmp/bdb0203-venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --ef-search 128 --m 16 --ef-construction 200 --dataset sift-128-euclidean --queries 500 --path "/tmp/bdb_embedded_compare/engines/repeat_lancedb_sq_ef128_rf4_3" --out "/tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_rf4_3.json"


    A GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_rf4_3.json
    lancedb_sq_ef128_rf4 run 3: build=22.12s disk=827.26MB recall=0.9872 qps=441.1 p99=2.91ms (26s wall)
    


    spread summary
    bdb_tq8_k512_m0_p32_rf4      recall=0.9896 build=13.94-16.47s qps=493.9-502.1 (median 496.2) p99=2.33-2.58ms (median 2.38)
    bdb_sq8_k512_m0_p32_rf4      recall=0.9896 build=14.12-15.48s qps=481.3-489.4 (median 487.2) p99=2.32-2.42ms (median 2.39)
    bdb_hnsw_f32_ef256           recall=0.9862 build=53.99-63.19s qps=76.4-83.0 (median 81.1) p99=21.68-26.09ms (median 22.08)
    lancedb_sq_ef128_rf4         recall=0.9886 build=20.92-22.37s qps=441.1-467.3 (median 460.5) p99=2.56-2.91ms (median 2.74)


### Same precision: f32 HNSW against `HNSW_FLAT`

LanceDB's fastest high-recall row is `HNSW_FLAT`, an uncompressed float32 index, while every BenoDB row above it is a quantized cluster index. To close that precision gap, the same harness ran BenoDB's f32 segment-level HNSW index (`benchmarks/ann_benchmarks/run.py --index hnsw --m 16 --ef-construction 200`) against `HNSW_FLAT` at the same `m` and `ef_construction`.

One trap sits in the way. At 1M rows BenoDB builds a table-level cluster index automatically (`BDB_AUTO_CLUSTER_INDEX`, on by default above `BDB_AUTO_CLUSTER_MIN_ROWS`), and with it enabled `--index hnsw` answers from the cluster codes instead of the graph: recall reads 0.9778 at `ef=128`, `ef=256`, and `ef=384` alike, the work counter reports 450,666 decoded codes per query instead of graph hops, and the directory grows to 1,991.32 MB. With `BDB_AUTO_CLUSTER_INDEX=0` the segment HNSW answers for itself: `ef=128` returns 0.9816 at 43.8 QPS, and `ef=256` returns 0.9862 at a 81.1 QPS repeat median, 22.08 ms p99, 1,856.90 MB on disk.

At matched recall the f32 HNSW runs about nine times slower than LanceDB's, and neither engine is paging. `/usr/bin/time -v` on both reports zero major page faults, so the gap is not disk I/O. BenoDB's traversal evaluates 293,266 full-precision distances per query at `ef=256` (35,996 nodes visited), while LanceDB answers in 1.29 ms p50 at `ef=128`. Raising BenoDB's in-process cache from the 1 GiB default to 8 GiB (`BDB_CACHE_GB=8`) moves nothing: 81.2 QPS becomes 69.3 QPS, inside the noise. Both indexes fit in RAM on a 121 GiB host; the difference is how much memory each traversal touches, not whether the engine can hold the index.

| Run | Recall@10 | QPS | p50 (ms) | p99 (ms) | Peak RSS (GB) | Major faults |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BenoDB `HNSW` f32, ef=256, default cache (1 GiB) | 0.9862 | 81.2 | 11.00 | 22.71 | 6.66 | 0 |
| BenoDB `HNSW` f32, ef=256, `BDB_CACHE_GB=8` | 0.9862 | 69.3 | 12.02 | 50.23 | 6.43 | 0 |
| LanceDB `HNSW_FLAT`, ef=128 | 0.9852 | 766.2 | 1.29 | 1.66 | 3.84 | 0 |

Peak RSS covers the whole process (ingest, build, and queries) and comes from `/usr/bin/time -v` on the three runs, which are stored alongside the sweep records as `mem_f32_cache1.json`, `mem_f32_cache8.json`, and `mem_flat.json`.

One real knob was left at its default, and it is the biggest single lever on this path. A plain `hnsw` index in BenoDB is an IVF-HNSW: the build partitions the segment into `sqrt(n)/5` cluster graphs (200 at 1M rows), and the scan probes 32 of them whenever `ef_search` is 100 or more (`src/core/reader/scan/mod.rs`), searching each cluster with the full beam. That fan-out, not the graph, sets the cost: 9,045 nodes and 100,448 distance evaluations per query at `ef=128` is 32 cluster searches of about 283 nodes each. The `probes` key in the vector filter changes it, and `benchmarks/ann_benchmarks/run.py` does not expose it.

| `probes` | Recall@10 | QPS | p50 (ms) | p99 (ms) | Nodes visited/query | Distance evals/query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 32 (default) | 0.9780 | 87.8 | 9.28 | 20.78 | 9,045 | 100,448 |
| 16 | 0.9735 | 293.2 | 3.28 | 6.07 | 2,067 | 21,893 |
| 8 | 0.9375 | 403.7 | 2.35 | 4.82 | 1,033 | 10,770 |
| 4 | 0.8470 | 518.5 | 1.79 | 3.73 | 517 | 5,256 |
| 2 | 0.6950 | 573.0 | 1.51 | 3.94 | 258 | 2,593 |
| 1 | 0.5230 | 640.1 | 1.32 | 4.55 | 129 | 1,295 |

`probes=16` returns 0.9735 at 293.2 QPS, 3.3x the default for 0.45 recall points; `probes=8` returns 0.9375 at 403.7 QPS. At `probes=1` the p50 drops to 1.32 ms, within noise of LanceDB `HNSW_FLAT`, which shows the cluster search itself is fine and the 32-way fan-out is the cost. What does not respond is the rest of the knob surface: `complexity` 16 to 32, `quality` 200 to 400, `BDB_CACHE_GB` up to 8 GiB, and `table.preload_indexes(8 GiB)` all leave default-probe cost where it is, and a single-segment write matches a ten-chunk write (77.5 against 77.7 QPS). At matched recall the f32 path still trails: `probes=32` with `ef=256` returns 0.9840 at 75.9 QPS and `ef=512` returns 0.9910 at 62.2 QPS against LanceDB's 0.9866 at 758.2 QPS from a single graph with `ef=128`. The table-level `ClusterIndex` remains the engine's fast path at 0.9896 and a 496.2 QPS repeat median.

---

## 7. Beyond One Million Single-Threaded Queries

A 1M `SIFT-128` run measures one slice of what these systems are built for. Several axes were left outside this comparison:

- **Out-of-core scale under a RAM cap (10M to 100M+).** Infino documents an OPANN (`Sq16` plus IVF) object-storage tier for 100M to 1B+ vectors. LanceDB documents disk-backed IVF and HNSW. BenoDB runs `ClusterIndex` against Parquet plus Puffin sidecars under an 8 vCPU / 16 GiB cgroup cap, with published 100M-vector results at 0.9570 Recall@10 and 34.4 QPS. Running all three under the identical 16 GiB cgroup cap is the natural follow-up.
- **Concurrent queries and cold cache.** The numbers above are single-threaded with a warm page cache. They measure per-query path cost, not NVMe or S3 saturation under concurrency.
- **Hybrid workloads.** All three support BM25 plus vector fusion. BenoDB adds native CSR graph traversal, Personalized PageRank, snapshot-pinned `DataLoader` iteration over the same Iceberg table, and SQL over the same snapshot, which the other two do not.

---

## 8. Which One Should You Pick

**Pick BenoDB** when your data already lives in Apache Iceberg, or when it needs to stay readable by DuckDB, Trino, and Spark. The detached Puffin overlay indexes an existing table without rewriting upstream Parquet, and the same engine serves vector, BM25, graph, and SQL over one snapshot. In this comparison it holds the highest recall (0.9926), the smallest disk footprint at that recall (660.20 MB), the fastest build at 0.9896 recall (14.82 s), and repeat medians of 496.2 QPS (`TQ8`) and 487.2 QPS (`SQ8`) at 2.38 and 2.39 ms p99. Its f32 HNSW segment index is the slow path at 1M (81.1 QPS median at 0.9862), which is a trade the Iceberg-native design accepts: the index overlays an open table instead of replacing its storage format, and the quantized cluster path is the one meant for 1M and beyond.

**Pick LanceDB** for a greenfield ML or AI application that does not need Iceberg or Parquet compatibility. `HNSW_FLAT` leads the high-recall group on throughput (758.2 QPS) and tail latency (1.71 ms p99) at 0.9866 recall, and it is nine times faster than BenoDB's f32 HNSW at matched recall; `HNSW_SQ` reaches 0.9884 over 827.08 MB (repeat median 460.5 QPS, 2.74 ms p99). The cost is a storage format outside the lakehouse stack, a 1,210.99 MB footprint for the flat index, and a default `IvfPq` index that returns 0.6148 recall before tuning.

**Pick Infino** when you want a compact Parquet-backed embedded library with no index tuning knobs and a Node.js SDK, or when you need a drop-in OpenSearch plugin to replace Lucene. The 18.34 s build and 669.78 MB footprint are respectable, and 0.9852 Recall@10 arrives with zero configuration. The trade is in the tail: 5.08 ms p99 and 302.8 QPS sit behind the tuned rows from both competitors.

---

## 9. Reproducibility

Every number in this article came from the two harnesses in the [benodb repository](https://github.com/benolabsai/benodb):

- `benchmarks/ann_benchmarks/run_cluster.py` for the BenoDB cluster rows.
- `benchmarks/competitors/run_competitor.py` for the LanceDB and Infino rows (`--engine lancedb_sq`, `lancedb`, `lancedb_ivfpq`, `infino`). The `lancedb_ivfpq` key was added so the default `IvfPq` index is reachable from the CLI.
- Raw JSON records for every row are written to `$BENOLABS_WORKDIR/results/` (default `$TMPDIR/bdb_embedded_compare/results/`) by the cells in section 4. Copies of the records from the run published here are in [`benchmarks/competitors/results/embedded_compare_1m/`](https://github.com/benolabsai/benodb/tree/main/benchmarks/competitors/results/embedded_compare_1m).

BenoDB `m=0` codes-only shards require v0.20.1 or later, and every row here was measured on the **v0.20.3** release, so `pip install "benodb==0.20.3"` reproduces the run. The library versions are printed in section 2. This comparison ran without a cgroup; `benchmarks/competitors/docker_bench.sh --cpus 8 --mem 16g` runs the same harness inside the 8 vCPU / 16 GiB envelope used for the 100M-vector results.

## The BenoDB Architecture Series

- **Article 1 (Published):** *Building Hybrid Retrieval on Your Existing Iceberg Data*. [Read it here](https://www.benolabsai.com/blog/rag-graph-howto/).
- **Article 2 (Published):** *Bring Your Own Iceberg: Zero-ETL Lakehouse Search over Existing Tables*. [Read it here](https://www.benolabsai.com/blog/bring-your-own-iceberg-zero-etl-lakehouse-search-over-existing-tables/).
- **Article 3 (Published):** *Why Your AI Stack Needs One Database, Not Three*. [Read it here](https://www.benolabsai.com/blog/one-database-not-three/).

Source, documentation, and benchmark harnesses are on [GitHub](https://github.com/benolabsai/benodb); subscribe at the [BenoLabs landing page](https://www.benolabsai.com/#contact).

---

*BenoDB is an open-source (MIT AND Apache-2.0) index-overlay engine for Apache Iceberg, Delta Lake, and Apache Hudi (v0.20.3).*
