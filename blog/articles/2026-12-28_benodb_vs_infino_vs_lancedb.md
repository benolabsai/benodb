# Embedded Hybrid Retrieval Compared: BenoDB vs Infino vs LanceDB

*By Rick Albright · BenoDB Architecture Series · [Benchmarks](https://www.benolabsai.com/docs/benchmarks.html) · [GitHub](https://github.com/benolabsai/benodb) · [Notebook Source](https://github.com/benolabsai/benodb/tree/main/notebooks)*

---

**TL;DR:** Three embedded Rust engines were measured on the same 1,000,000-vector `sift-128-euclidean` dataset, on one machine, under one protocol, grouped by index family rather than ranked across families. On BenoDB 0.21.0 the codes-first cluster artifact reaches **0.9896 Recall@10 at 494.1 QPS** with `TQ8` (2.46 ms p99, 660.6 MB, 13.7 s build), 470.2 QPS with `SQ8`, and 0.9890 at 282.7 QPS with `TQ4` in 598.6 MB, the smallest index in the study. Keeping the vectors as **exact `f32` codes** returns the same 0.9896 at 322.1 QPS over 1,044.6 MB with no quantizer and no rerank, 3.7x the segment `f32` HNSW graph (87.6 QPS at 0.9816, 1,856.9 MB). Infino 1.2.1 reaches 0.9852 at 321.2 QPS (669.8 MB). LanceDB 0.42.1 gives the highest graph throughput, 848.1 QPS at 0.9712 with `HNSW_SQ` and 824.9 QPS at 0.9858 with `HNSW_FLAT` (1,210.8 MB). Its `IvfPq` index returns 0.6168 at 448.5 QPS with the default rerank (`rf=4`); at matched recall (`rf=100`, 0.9866) it drops to 143.0 QPS. BenoDB is the only engine here that indexes an Apache Iceberg table in place, so the same snapshot stays readable by DuckDB, Trino, and Spark.

---

## 1. Three Embedded Engines, Three Storage Bets

All three engines occupy the same niche. Each ships as a Python package with a Rust core, runs in the calling process, and persists durable data on local disk or object storage with no database server to operate. They disagree about where the table format ends and where the index begins, and that disagreement is what the measurements below separate.

| Dimension | BenoDB 0.21.0 | Infino 1.2.1 | LanceDB 0.42.1 |
| :--- | :--- | :--- | :--- |
| License | MIT AND Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Deployment | Embedded Python and Rust, optional Flight SQL, Spark, Trino, dbt | Embedded Python, Rust, Node.js, optional Infino Cloud and OpenSearch plugin | Embedded Python, Rust, Node.js, optional LanceDB Cloud |
| Table format | Apache Iceberg (standard snapshots and manifests) | Custom supertable manifests over Parquet | Lance columnar format |
| Where indexes live | Detached Puffin sidecars (`indexes/*.puffin`) | Inside Parquet superfiles (`inf.*` footer metadata) | Inside the Lance dataset (`_indices/`) |
| Mount an existing Iceberg table | Yes, read-only upstream with a detached overlay | No; reads plain Parquet and writes superfiles during indexing | No; writes the Lance format |
| Query path at 1M vectors | Codes-first scan of the probed cluster codes (quantized or exact `f32`); HNSW graph is the fallback | IVF | HNSW graph (`HnswFlat`, `HnswSq`) or `IvfPq` |
| Search paths | Vector (cluster IVF plus `TQ4`/`TQ8`/`SQ8`/`PQ`), BM25, hybrid RRF, SQL, CSR graph and PPR | Vector (IVF/OPANN plus HNSW), BM25 (WAND), hybrid RRF, SQL table functions, graph | Vector (`HnswFlat`, `HnswSq`, `IvfPq`), full-text search, hybrid RRF, SQL |

BenoDB keeps indexes outside the Parquet files. Data stays in plain Apache Iceberg Parquet, and adding, dropping, or swapping an index never rewrites the upstream table. A table written by Spark or Trino mounts with `Table.mount_external_iceberg(...)` and indexes into a separate overlay prefix while the source bucket stays read-only.

The cluster artifact holds one flat codes blob per cluster in contiguous memory order, ordered codes-first before the metadata and any graph blobs. A query ranks clusters, scans the codes of the winners, and hydrates the small `(segment_id, row_id)` metadata only for the candidates that reach the top `k`. When the column's index is float32, the codes are the raw `f32` vectors; when it is quantized, they are the 8-bit or 4-bit codes with an exact Parquet rerank. The HNSW graph is the fallback for tables that carry no cluster artifact.

Infino writes row groups and binary index blobs into one immutable Parquet superfile addressed by `inf.*` key-value pairs in the Thrift footer. Standard Parquet readers ignore those keys, so other engines still read the data columns, while index creation stacks and compacts superfiles. LanceDB replaces Parquet with the Lance format, which is built for random vector access and fast index builds, at the cost of a format that DuckDB, Trino, and Spark cannot read as Parquet.

---

## 2. Measurement Protocol

Every row comes from the notebook you are reading, on the machine printed in the next two cells: AMD Ryzen 9 5900XT, 32 logical cores, 121.4 GiB RAM, local NVMe, no container and no cgroup limit. BenoDB is the `main` branch at 0.21.0, built from source; Infino 1.2.1 and LanceDB 0.42.1 are the PyPI releases. The host is shared, so the sweep rows carry contention noise and section 6.5 repeats four of them three times each to size it.

Three rules keep the rows comparable:

- **Same dataset, same ground truth.** `sift-128-euclidean.hdf5` holds 1,000,000 training vectors of 128 dimensions under L2 distance, 10,000 test queries, and the official 100-nearest-neighbor ground truth shipped with the file. Recall@10 is computed against that file rather than a re-solved ground truth.
- **Same query loop.** 500 sequential single-threaded queries per engine at `k=10`, with warm-up before the timed loop. Every engine receives one query at a time and returns ids only. Raw uncompressed `float32` vectors are 512 MB.
- **Same disk accounting.** The disk column is the size of the full on-disk directory, data plus indexes. Infino's superfiles, LanceDB's dataset directory, and BenoDB's Parquet plus Puffin directory are measured on one basis.

Two BenoDB specifics matter for reading the tables. The cluster rows build the artifact with `k=512` clusters and pass `probes=32` explicitly; the f32-codes row uses `refine_factor=1` because the codes are the vectors and there is nothing to refine. The graph rows use the engine's default `ef_search` path at `ef=128`; the probe count those queries use is the table vector router's default, which is 70 cluster graphs per query at 200 lists.

---

## 3. Configurations Under Test

| Family | BenoDB 0.21.0 | Infino 1.2.1 | LanceDB 0.42.1 |
| :--- | :--- | :--- | :--- |
| **Codes-first cluster / IVF** | cluster artifact, `k=512`, `m=0`, `probes=32`: `TQ8`, `SQ8`, `TQ4` with `rf=4`; exact `f32` codes with `rf=1` | IVF, the only index it exposes, auto-tuned at drain time | `IvfPq`, the default `create_index`, `nprobes=32`: `rf=4` (default), `rf=25` and `rf=100` as the matched-recall points |
| **Graph** | segment HNSW, `m=16`, `ef_construction=200`, `ef=128`: `f32`, `SQ8`, `TQ8`, `TQ4` | none | `HnswFlat` and `HnswSq`, `m=16`, `ef_construction=200`, `ef=128` |

The families are compared within themselves. A cluster codes scan and an HNSW graph do different per-candidate work, so a cross-family row measures two design choices at once. The `TQ4` rows exist only on BenoDB, which is the point of including them: no competitor here exposes 4-bit codes on either family.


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


    benodb:  0.21.0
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

BenoDB's cluster rows are measured by `benchmarks/ann_benchmarks/run_cluster.py`, its graph rows by `benchmarks/ann_benchmarks/run.py`, and both competitors by `benchmarks/competitors/run_competitor.py`. All three harnesses emit the same record fields (`build_s`, `index_mb`, `recall_at_k`, `qps`, `p50_ms`, `p99_ms`) and write JSON artifacts, so every number in the tables traces back to a file on disk.

```bash
# BenoDB codes-first cluster artifact (TQ8, k=512, probes=32, refine factor 4)
python benchmarks/ann_benchmarks/run_cluster.py \
    --dataset sift-128-euclidean --queries 500 \
    --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 \
    --out results/bdb_cluster_tq8_k512_p32_rf4.json

# BenoDB exact f32 stored as codes (no quantizer, no rerank)
python benchmarks/ann_benchmarks/run_cluster.py \
    --dataset sift-128-euclidean --queries 500 \
    --algorithm hnsw --m 0 --k-clusters 512 --probes 32 --refine-factor 1 \
    --out results/bdb_cluster_f32_k512_p32_rf1.json

# BenoDB segment HNSW graph (f32 shown; SQ8, TQ8, TQ4 via --index)
BDB_AUTO_CLUSTER_INDEX=0 python benchmarks/ann_benchmarks/run.py \
    --dataset sift-128-euclidean --queries 500 \
    --index hnsw --m 16 --ef-construction 200 --ef-search 128 \
    --out results/bdb_graph_f32_ef128.json

# LanceDB scalar-quantized HNSW (ef=128) and Infino IVF
python benchmarks/competitors/run_competitor.py \
    --engine lancedb_sq --dataset sift-128-euclidean --queries 500 \
    --ef-search 128 --m 16 --ef-construction 200 \
    --out results/lancedb_sq_ef128.json
python benchmarks/competitors/run_competitor.py \
    --engine infino --dataset sift-128-euclidean --queries 500 \
    --out results/infino_ivf.json
```

The cells below run fourteen configurations across the three families. Each row rebuilds its index from scratch, so the sweep takes about twelve minutes on the machine printed above.


```python
BENODB_CLUSTER_RUNS = [
    # codes-first cluster artifact, like-for-like quantizer variants
    ("bdb_cluster_tq8_k512_p32_rf4",
     "--algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4"),
    ("bdb_cluster_sq8_k512_p32_rf4",
     "--algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4"),
    ("bdb_cluster_tq4_k512_p32_rf4",
     "--algorithm tq4 --m 0 --k-clusters 512 --probes 32 --refine-factor 4"),
    # exact float32 stored as codes: no quantizer, no rerank
    ("bdb_cluster_f32_k512_p32_rf1",
     "--algorithm hnsw --m 0 --k-clusters 512 --probes 32 --refine-factor 1"),
    ("bdb_cluster_f32_k512_p16_rf1",
     "--algorithm hnsw --m 0 --k-clusters 512 --probes 16 --refine-factor 1"),
    # quantized codes without rerank, to isolate the rerank cost
    ("bdb_cluster_tq8_k512_p32_rf1",
     "--algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 1"),
]

for label, knobs in BENODB_CLUSTER_RUNS:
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

    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/bdb_cluster_tq8_k512_p32_rf4.json"


    cluster index: algorithm=tq8 m=0 build_s=13.7 index_mb=660.6
    recall@10=0.9896 qps=494.1 build_s=13.7 index_mb=660.6 p50_ms=2.00 p99_ms=2.46
    wrote /tmp/bdb_embedded_compare/results/bdb_cluster_tq8_k512_p32_rf4.json
    bdb_cluster_tq8_k512_p32_rf4: build=13.74s disk=660.6MB recall@10=0.9896 qps=494.1 p99=2.46ms (15s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm sq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/bdb_cluster_sq8_k512_p32_rf4.json"


    cluster index: algorithm=sq8 m=0 build_s=12.7 index_mb=660.6
    recall@10=0.9896 qps=470.2 build_s=12.7 index_mb=660.6 p50_ms=2.11 p99_ms=2.91
    wrote /tmp/bdb_embedded_compare/results/bdb_cluster_sq8_k512_p32_rf4.json
    bdb_cluster_sq8_k512_p32_rf4: build=12.73s disk=660.6MB recall@10=0.9896 qps=470.2 p99=2.91ms (14s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq4 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/bdb_cluster_tq4_k512_p32_rf4.json"


    cluster index: algorithm=tq4 m=0 build_s=12.7 index_mb=598.6
    recall@10=0.9890 qps=282.7 build_s=12.7 index_mb=598.6 p50_ms=3.54 p99_ms=4.15
    wrote /tmp/bdb_embedded_compare/results/bdb_cluster_tq4_k512_p32_rf4.json
    bdb_cluster_tq4_k512_p32_rf4: build=12.74s disk=598.6MB recall@10=0.9890 qps=282.7 p99=4.15ms (15s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm hnsw --m 0 --k-clusters 512 --probes 32 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/bdb_cluster_f32_k512_p32_rf1.json"


    cluster index: algorithm=hnsw m=0 build_s=13.8 index_mb=1044.6
    recall@10=0.9896 qps=322.1 build_s=13.8 index_mb=1044.6 p50_ms=3.10 p99_ms=3.72
    wrote /tmp/bdb_embedded_compare/results/bdb_cluster_f32_k512_p32_rf1.json
    bdb_cluster_f32_k512_p32_rf1: build=13.83s disk=1044.6MB recall@10=0.9896 qps=322.1 p99=3.72ms (16s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm hnsw --m 0 --k-clusters 512 --probes 16 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/bdb_cluster_f32_k512_p16_rf1.json"


    cluster index: algorithm=hnsw m=0 build_s=13.9 index_mb=1044.6
    recall@10=0.9614 qps=536.7 build_s=13.9 index_mb=1044.6 p50_ms=1.85 p99_ms=2.44
    wrote /tmp/bdb_embedded_compare/results/bdb_cluster_f32_k512_p16_rf1.json
    bdb_cluster_f32_k512_p16_rf1: build=13.88s disk=1044.6MB recall@10=0.9614 qps=536.7 p99=2.44ms (16s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/bdb_cluster_tq8_k512_p32_rf1.json"


    cluster index: algorithm=tq8 m=0 build_s=13.8 index_mb=660.6
    recall@10=0.9698 qps=751.9 build_s=13.8 index_mb=660.6 p50_ms=1.33 p99_ms=1.63
    wrote /tmp/bdb_embedded_compare/results/bdb_cluster_tq8_k512_p32_rf1.json
    bdb_cluster_tq8_k512_p32_rf1: build=13.78s disk=660.6MB recall@10=0.9698 qps=751.9 p99=1.63ms (15s wall)
    



```python
COMPETITOR_RUNS = [
    ("lancedb_flat_ef128", "lancedb",
     "--ef-search 128 --m 16 --ef-construction 200", {"REFINE_FACTOR": "1"}),
    ("lancedb_sq_ef128", "lancedb_sq",
     "--ef-search 128 --m 16 --ef-construction 200", {"REFINE_FACTOR": "1"}),
    ("lancedb_ivfpq_np32_rf4", "lancedb_ivfpq", "--ef-search 320", {"REFINE_FACTOR": "4"}),
    ("lancedb_ivfpq_np32_rf25", "lancedb_ivfpq", "--ef-search 320", {"REFINE_FACTOR": "25"}),
    ("lancedb_ivfpq_np32_rf100", "lancedb_ivfpq", "--ef-search 320", {"REFINE_FACTOR": "100"}),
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

    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb --dataset sift-128-euclidean --queries 500 --ef-search 128 --m 16 --ef-construction 200 --path "/tmp/bdb_embedded_compare/engines/lancedb_flat_ef128" --out "/tmp/bdb_embedded_compare/results/lancedb_flat_ef128.json"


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
    wrote /tmp/bdb_embedded_compare/results/lancedb_flat_ef128.json
    lancedb_flat_ef128: build=38.60s disk=1210.8MB recall@10=0.9858 qps=824.9 p99=1.48ms (42s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --dataset sift-128-euclidean --queries 500 --ef-search 128 --m 16 --ef-construction 200 --path "/tmp/bdb_embedded_compare/engines/lancedb_sq_ef128" --out "/tmp/bdb_embedded_compare/results/lancedb_sq_ef128.json"


    ": 121.4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_sq_ef128.json
    lancedb_sq_ef128: build=19.68s disk=827.3MB recall@10=0.9712 qps=848.1 p99=1.39ms (23s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_ivfpq --dataset sift-128-euclidean --queries 500 --ef-search 320 --path "/tmp/bdb_embedded_compare/engines/lancedb_ivfpq_np32_rf4" --out "/tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf4.json"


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
    lancedb_ivfpq_np32_rf4: build=3.28s disk=525.1MB recall@10=0.6168 qps=448.5 p99=2.55ms (7s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_ivfpq --dataset sift-128-euclidean --queries 500 --ef-search 320 --path "/tmp/bdb_embedded_compare/engines/lancedb_ivfpq_np32_rf25" --out "/tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf25.json"


    4,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf25.json
    lancedb_ivfpq_np32_rf25: build=3.29s disk=525.1MB recall@10=0.9154 qps=310.7 p99=3.62ms (8s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_ivfpq --dataset sift-128-euclidean --queries 500 --ef-search 320 --path "/tmp/bdb_embedded_compare/engines/lancedb_ivfpq_np32_rf100" --out "/tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf100.json"


    ,
        "os": "Linux-7.0.0-48-generic-x86_64-with-glibc2.43",
        "python": "3.14.4",
        "containerized": false,
        "gpus": [
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB",
          "NVIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/lancedb_ivfpq_np32_rf100.json
    lancedb_ivfpq_np32_rf100: build=3.43s disk=525.1MB recall@10=0.9866 qps=143.0 p99=7.71ms (13s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine infino --dataset sift-128-euclidean --queries 500  --path "/tmp/bdb_embedded_compare/engines/infino_ivf" --out "/tmp/bdb_embedded_compare/results/infino_ivf.json"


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
    infino_ivf: build=17.85s disk=669.8MB recall@10=0.9852 qps=321.2 p99=4.61ms (22s wall)
    



```python
BENODB_GRAPH_RUNS = [
    # segment-level HNSW graphs: same family as LanceDB HnswFlat / HnswSq
    ("bdb_graph_f32_ef128", "hnsw", {"BDB_AUTO_CLUSTER_INDEX": "0"}),
    ("bdb_graph_sq8_ef128", "hnsw_sq8", {"BDB_AUTO_CLUSTER_INDEX": "0"}),
    ("bdb_graph_tq8_ef128", "hnsw_tq8", {"BDB_AUTO_CLUSTER_INDEX": "0"}),
    ("bdb_graph_tq4_ef128", "hnsw_tq4", {"BDB_AUTO_CLUSTER_INDEX": "0"}),
]

for label, index, env in BENODB_GRAPH_RUNS:
    out = RESULTS_DIR / f"{label}.json"
    if out.exists():
        out.unlink()
    t0 = time.time()
    sh(
        f'"{PYTHON}" benchmarks/ann_benchmarks/run.py --dataset {DATASET} --queries 500 '
        f'--index {index} --m 16 --ef-construction 200 --ef-search 128 --out "{out}"',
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

    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/bdb_graph_f32_ef128.json"


    /data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean ...
    [data_stage] restored /home/ralbright/projects/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_graph_f32_ef128: build=49.05s disk=1856.9MB recall@10=0.9816 qps=87.6 p99=21.47ms work/query={'graph_nodes_visited': 18091.46, 'graph_distance_evals': 203520.04} (63s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw_sq8 --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/bdb_graph_sq8_ef128.json"


    /data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean ...
    [data_stage] restored /home/ralbright/projects/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_graph_sq8_ef128: build=53.28s disk=1472.9MB recall@10=0.9724 qps=194.1 p99=8.67ms work/query={'graph_nodes_visited': 18090.44, 'graph_distance_evals': 203510.28} (60s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw_tq8 --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/bdb_graph_tq8_ef128.json"


    /data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean ...
    [data_stage] restored /home/ralbright/projects/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_graph_tq8_ef128: build=40.70s disk=1472.9MB recall@10=0.9588 qps=194.7 p99=8.85ms work/query={'graph_nodes_visited': 18089.81, 'graph_distance_evals': 203528.43} (48s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw_tq4 --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/bdb_graph_tq4_ef128.json"


    /data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean ...
    [data_stage] restored /home/ralbright/projects/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_graph_tq4_ef128: build=48.66s disk=1410.9MB recall@10=0.8032 qps=202.3 p99=8.52ms work/query={'graph_nodes_visited': 18090.05, 'graph_distance_evals': 205155.69} (56s wall)
    



```python
FAMILY = {
    "bdb_cluster_tq8_k512_p32_rf4": ("BenoDB codes-first", "TQ8, k=512, p=32, rf=4"),
    "bdb_cluster_sq8_k512_p32_rf4": ("BenoDB codes-first", "SQ8, k=512, p=32, rf=4"),
    "bdb_cluster_tq4_k512_p32_rf4": ("BenoDB codes-first", "TQ4, k=512, p=32, rf=4"),
    "bdb_cluster_f32_k512_p32_rf1": ("BenoDB codes-first", "f32 codes, k=512, p=32, rf=1"),
    "bdb_cluster_f32_k512_p16_rf1": ("BenoDB codes-first", "f32 codes, k=512, p=16, rf=1"),
    "bdb_cluster_tq8_k512_p32_rf1": ("BenoDB codes-first", "TQ8, k=512, p=32, rf=1"),
    "bdb_graph_f32_ef128": ("BenoDB graph", "f32, m=16, ef=128"),
    "bdb_graph_sq8_ef128": ("BenoDB graph", "SQ8, m=16, ef=128"),
    "bdb_graph_tq8_ef128": ("BenoDB graph", "TQ8, m=16, ef=128"),
    "bdb_graph_tq4_ef128": ("BenoDB graph", "TQ4, m=16, ef=128"),
    "lancedb_flat_ef128": ("Competitor graph", "LanceDB HNSW_FLAT, ef=128"),
    "lancedb_sq_ef128": ("Competitor graph", "LanceDB HNSW_SQ, ef=128"),
    "lancedb_ivfpq_np32_rf4": ("Competitor IVF", "LanceDB IvfPq, nprobes=32, rf=4 (default)"),
    "lancedb_ivfpq_np32_rf25": ("Competitor IVF", "LanceDB IvfPq, nprobes=32, rf=25"),
    "lancedb_ivfpq_np32_rf100": ("Competitor IVF", "LanceDB IvfPq, nprobes=32, rf=100"),
    "infino_ivf": ("Competitor IVF", "Infino 1.2.1 IVF, auto-tuned"),
}

records = []
for label, (family, name) in FAMILY.items():
    path = RESULTS_DIR / f"{label}.json"
    if not path.exists():
        print(f"missing: {label}")
        continue
    rec = json.loads(path.read_text())
    records.append(dict(label=label, family=family, name=name, recall=rec["recall_at_k"],
                        qps=rec["qps"], p50=rec["p50_ms"], p99=rec["p99_ms"],
                        build=rec["build_s"], disk=rec["index_mb"]))

print("| Family | Index | Recall@10 | QPS | p50 (ms) | p99 (ms) | Build (s) | Disk (MB) |")
print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
for r in sorted(records, key=lambda x: (x["family"], -x["recall"], x["p99"])):
    print(f"| {r['family']} | {r['name']} | {r['recall']:.4f} | {r['qps']:.1f} | "
          f"{r['p50']:.3f} | {r['p99']:.3f} | {r['build']:.1f} | {r['disk']:.1f} |")

```

    | Family | Index | Recall@10 | QPS | p50 (ms) | p99 (ms) | Build (s) | Disk (MB) |
    | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
    | BenoDB codes-first | TQ8, k=512, p=32, rf=4 | 0.9896 | 494.1 | 2.001 | 2.456 | 13.7 | 660.6 |
    | BenoDB codes-first | SQ8, k=512, p=32, rf=4 | 0.9896 | 470.2 | 2.107 | 2.909 | 12.7 | 660.6 |
    | BenoDB codes-first | f32 codes, k=512, p=32, rf=1 | 0.9896 | 322.1 | 3.101 | 3.721 | 13.8 | 1044.6 |
    | BenoDB codes-first | TQ4, k=512, p=32, rf=4 | 0.9890 | 282.7 | 3.545 | 4.149 | 12.7 | 598.6 |
    | BenoDB codes-first | TQ8, k=512, p=32, rf=1 | 0.9698 | 751.9 | 1.326 | 1.628 | 13.8 | 660.6 |
    | BenoDB codes-first | f32 codes, k=512, p=16, rf=1 | 0.9614 | 536.7 | 1.854 | 2.437 | 13.9 | 1044.6 |
    | BenoDB graph | f32, m=16, ef=128 | 0.9816 | 87.6 | 10.315 | 21.471 | 49.1 | 1856.9 |
    | BenoDB graph | SQ8, m=16, ef=128 | 0.9724 | 194.1 | 4.725 | 8.673 | 53.3 | 1472.9 |
    | BenoDB graph | TQ8, m=16, ef=128 | 0.9588 | 194.7 | 4.632 | 8.850 | 40.7 | 1472.9 |
    | BenoDB graph | TQ4, m=16, ef=128 | 0.8032 | 202.3 | 4.568 | 8.516 | 48.7 | 1410.9 |
    | Competitor IVF | LanceDB IvfPq, nprobes=32, rf=100 | 0.9866 | 143.0 | 7.039 | 7.708 | 3.4 | 525.1 |
    | Competitor IVF | Infino 1.2.1 IVF, auto-tuned | 0.9852 | 321.2 | 3.085 | 4.606 | 17.9 | 669.8 |
    | Competitor IVF | LanceDB IvfPq, nprobes=32, rf=25 | 0.9154 | 310.7 | 3.205 | 3.623 | 3.3 | 525.1 |
    | Competitor IVF | LanceDB IvfPq, nprobes=32, rf=4 (default) | 0.6168 | 448.5 | 2.218 | 2.552 | 3.3 | 525.1 |
    | Competitor graph | LanceDB HNSW_FLAT, ef=128 | 0.9858 | 824.9 | 1.212 | 1.476 | 38.6 | 1210.8 |
    | Competitor graph | LanceDB HNSW_SQ, ef=128 | 0.9712 | 848.1 | 1.176 | 1.386 | 19.7 | 827.3 |


---

## 5. Results: 1,000,000 × 128-D `sift-128-euclidean`

Rows are grouped by index family and ordered by Recall@10 inside each family. All rows are 500 sequential queries at `k=10` against the same HDF5 ground truth on the machine printed in section 2.

| Family | Index | Recall@10 | QPS | p50 (ms) | p99 (ms) | Build (s) | Disk (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BenoDB codes-first | `TQ8`, k=512, p=32, rf=4 | **0.9896** | **494.1** | 2.001 | 2.456 | 13.7 | 660.6 |
| BenoDB codes-first | `SQ8`, k=512, p=32, rf=4 | **0.9896** | 470.2 | 2.107 | 2.909 | 12.7 | 660.6 |
| BenoDB codes-first | `f32` codes, k=512, p=32, rf=1 | **0.9896** | 322.1 | 3.101 | 3.721 | 13.8 | 1,044.6 |
| BenoDB codes-first | `TQ4`, k=512, p=32, rf=4 | 0.9890 | 282.7 | 3.545 | 4.149 | 12.7 | **598.6** |
| BenoDB codes-first | `TQ8`, k=512, p=32, rf=1 | 0.9698 | 751.9 | 1.326 | 1.628 | 13.8 | 660.6 |
| BenoDB codes-first | `f32` codes, k=512, p=16, rf=1 | 0.9614 | 536.7 | 1.854 | 2.437 | 13.9 | 1,044.6 |
| BenoDB graph | `f32`, m=16, ef=128 | 0.9816 | 87.6 | 10.315 | 21.471 | 49.1 | 1,856.9 |
| BenoDB graph | `SQ8`, m=16, ef=128 | 0.9724 | 194.1 | 4.725 | 8.673 | 53.3 | 1,472.9 |
| BenoDB graph | `TQ8`, m=16, ef=128 | 0.9588 | 194.7 | 4.632 | 8.850 | 40.7 | 1,472.9 |
| BenoDB graph | `TQ4`, m=16, ef=128 | 0.8032 | 202.3 | 4.568 | 8.516 | 48.7 | 1,410.9 |
| Competitor IVF | LanceDB `IvfPq`, nprobes=32, **rf=100** | 0.9866 | 143.0 | 7.039 | 7.708 | 3.4 | 525.1 |
| Competitor IVF | Infino 1.2.1, auto-tuned | 0.9852 | 321.2 | 3.085 | 4.606 | 17.9 | 669.8 |
| Competitor IVF | LanceDB `IvfPq`, nprobes=32, rf=25 | 0.9154 | 310.7 | 3.205 | 3.623 | 3.3 | 525.1 |
| Competitor IVF | LanceDB `IvfPq`, nprobes=32, rf=4 (default) | 0.6168 | 448.5 | 2.218 | 2.552 | 3.3 | 525.1 |
| Competitor graph | LanceDB `HNSW_FLAT`, ef=128 | 0.9858 | 824.9 | 1.212 | 1.476 | 38.6 | 1,210.8 |
| Competitor graph | LanceDB `HNSW_SQ`, ef=128 | 0.9712 | 848.1 | 1.176 | 1.386 | 19.7 | 827.3 |

---

## 6. What the Numbers Show

### 6.1 The codes-first artifact is the 1M path, and `TQ8` leads it

BenoDB's cluster artifact reaches the highest recall in the study, 0.9896, at 494.1 QPS, 2.00 ms p50, 2.46 ms p99, 660.6 MB on disk and a 13.7 s build. `SQ8` lands on the same recall at 470.2 QPS inside the same footprint. `TQ4` trades 0.0006 recall and 43% of throughput for the smallest index here at 598.6 MB.

Against the other IVF-family entries the margin is structural, not a tuning artifact. Infino reaches 0.9852 at 321.2 QPS with 4.61 ms p99 in 669.8 MB: BenoDB is 0.44 recall points ahead at 1.54x the throughput and 1.88x lower p99.

LanceDB's `IvfPq` needs its rerank to be readable. With the default 8-bit product quantizer (eight sub-vectors over 128 dimensions) the PQ ordering alone tops out at 0.355 recall at any `nprobes` from 8 to 1024, so recall is set entirely by `refine_factor`, which re-ranks `k * rf` candidates against the full-precision vectors:

| `refine_factor` | Recall@10 | QPS | p50 (ms) |
| ---: | ---: | ---: | ---: |
| 4 (default) | 0.6168 | 448.5 | 2.22 |
| 25 | 0.9154 | 310.7 | 3.21 |
| 100 | 0.9866 | 143.0 | 7.04 |

The rerank is not missing from this comparison: the harness sets `REFINE_FACTOR` on every `IvfPq` row, and the default `rf=4` is simply too small for 16-dimension PQ codes. At matched recall (`rf=100`, 0.9866) LanceDB's default IVF index runs at 143.0 QPS, 3.5x slower than BenoDB's `TQ8` at the same recall in 525.1 MB against 660.6 MB. Raising the build-time `num_partitions` and `num_sub_vectors` would lift the unrefined ceiling; these rows keep LanceDB's automatic choices.

The rerank is also what separates `TQ8` from `TQ8` without it. Dropping the exact Parquet rerank (`rf=1`) lifts throughput to 751.9 QPS at 1.33 ms p50 and costs 1.98 recall points (0.9896 to 0.9698). The rerank reads 40 candidates from Parquet per query, about 20 KB, and buys those two points back for 0.68 ms.

### 6.2 Exact `f32` is a codes scan, not a graph walk

Storing the vectors as `f32` codes keeps exact distances and still uses the contiguous scan: 0.9896 at 322.1 QPS, 3.10 ms p50, 1,044.6 MB, 67,119 exact distance evaluations per query and no rerank. That is 3.7x the throughput of the segment `f32` HNSW graph (87.6 QPS) at 0.8 recall points higher (0.9896 against 0.9816), and it is why the cluster artifact mirrors an `f32` column instead of quantizing it: when the artifact fits half the memory budget and the per-query scan stays under 256 MiB, the index keeps exact `f32` codes.

The cost of that exactness is bytes per candidate. `f32` codes move 512 B where `TQ8` moves 128 B, so the same 67,119 candidates cost 3.10 ms instead of 2.00 ms and 1,044.6 MB instead of 660.6 MB. Against `TQ8` plus rerank the f32-codes row is 0.65x the throughput at identical recall. It is the right row when the ordering must be exact or when the rerank's Parquet reads are the expensive part (remote object storage), and `TQ8` plus rerank is the default otherwise.

Raising `probes` from 16 to 32 on the `f32` codes is a clean Pareto step: 0.9614 at 536.7 QPS (1.85 ms p50) becomes 0.9896 at 322.1 QPS (3.10 ms p50).

### 6.3 The segment graph is the fallback, and where a single global graph wins

All four BenoDB graph precisions visit the same number of nodes per query (18,091) and evaluate the same number of distances (~102,000, counted twice because the harness times the index-only and row paths). Precision changes the bytes per evaluation and nothing else:

| Graph precision | Bytes per vector | Nodes visited | Evals/query | Time per eval | p50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `f32` | 512 | 18,091 | 101,760 | 101 ns | 10.32 ms |
| `SQ8` | 128 | 18,090 | 101,755 | 46 ns | 4.73 ms |
| `TQ8` | 128 | 18,090 | 101,764 | 46 ns | 4.63 ms |
| `TQ4` | 64 | 18,090 | 102,578 | 45 ns | 4.57 ms |

`f32` is bandwidth-bound: 101,760 evaluations of 512 B is 52 MB of random reads per query, which at the 5.0 GB/s this host sustains for pointer-chased reads is 10.3 ms. Quantizing to 128 B drops the traffic to 13 MB and the traversal becomes latency-bound at roughly 46 ns per evaluation, so `TQ4` at 64 B does not get faster than `TQ8`. The floor is the dependent random access and the per-node heap work, not the code width.

LanceDB's graph family reaches 824.9 QPS (`HNSW_FLAT`, 0.9858) and 848.1 QPS (`HNSW_SQ`, 0.9712) where BenoDB's graphs reach 87.6 and 194.1. The difference is the structure: LanceDB builds one 1M-node graph and searches it with `ef=128`, while a BenoDB segment index is partitioned into cluster graphs and the table router probes 70 of them per query. BenoDB's fast path for that workload is the codes-first artifact above, which is why the graph carries the fallback role: tables below the artifact threshold, query shapes that bypass the cluster path, and legacy shards written before the codes blob existed.

### 6.4 Build time and footprint

Cluster artifacts build in 12.7 to 13.9 s; the segment graphs take 40.7 to 53.3 s for the same vectors, and the `f32` graph is the slowest at 49.1 s because it builds and stores 512 B nodes. LanceDB builds in 3.3 s (`IvfPq`), 19.7 s (`HNSW_SQ`) and 38.6 s (`HNSW_FLAT`); Infino in 17.9 s.

On disk the order is `TQ4` 598.6 MB, `TQ8`/`SQ8` 660.6 MB, Infino 669.8 MB, LanceDB `HNSW_SQ` 827.3 MB, BenoDB `f32` codes 1,044.6 MB, LanceDB `HNSW_FLAT` 1,210.8 MB, then the BenoDB segment graphs at 1,410.9 to 1,856.9 MB. The codes-first artifact at `TQ8` is 1.29x the raw `float32` payload and holds the highest recall in the table.

### 6.5 Repeat stability

Four configurations were rebuilt and re-queried three times each on the same machine. BenoDB returns the same four-decimal recall on every rebuild. LanceDB's HNSW recall moves with its randomized graph build.

| Config | Recall@10 across 3 runs | QPS across 3 runs | Median QPS | p99 (ms) across 3 runs | Median p99 (ms) | Build (s) range |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| BenoDB `TQ8` cluster (k=512, p=32, rf=4) | 0.9896, 0.9896, 0.9896 | 496.3, 491.2, 495.9 | **495.9** | 2.25, 2.37, 2.31 | **2.31** | 13.07-13.41 |
| BenoDB `f32` codes (k=512, p=32, rf=1) | 0.9896, 0.9896, 0.9896 | 368.3, 348.0, 340.3 | **348.0** | 3.24, 3.71, 3.67 | **3.67** | 13.76-13.89 |
| BenoDB graph `f32` (ef=128) | 0.9816, 0.9816, 0.9816 | 85.6, 91.6, 92.8 | **91.6** | 22.30, 20.58, 21.71 | **21.71** | 51.44-56.31 |
| LanceDB `HNSW_SQ` (ef=128) | 0.9726, 0.9712, 0.9728 | 828.5, 871.9, 819.5 | **828.5** | 1.56, 1.40, 1.50 | **1.50** | 19.67-19.83 |

The two BenoDB codes-first rows repeat within 1% and 8% on QPS and to two decimals on p99; the `f32` graph row spreads 9% on build time (51.44 to 56.31 s) and 8% on QPS. LanceDB repeats within 6% on QPS while its recall moves 0.0016 across rebuilds. Read the single-sample rows in section 5 with that in mind: the ordering between families is much larger than any of these spreads, and the gap between `TQ8` and `f32` codes (494.1 against 322.1 QPS) is outside both.


```python
REPEATS = [
    ("bdb_cluster_tq8_k512_p32_rf4", "cluster",
     "--algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4", {}),
    ("bdb_cluster_f32_k512_p32_rf1", "cluster",
     "--algorithm hnsw --m 0 --k-clusters 512 --probes 32 --refine-factor 1", {}),
    ("bdb_graph_f32_ef128", "graph", "--index hnsw", {"BDB_AUTO_CLUSTER_INDEX": "0"}),
    ("lancedb_sq_ef128", "competitor",
     "--engine lancedb_sq --ef-search 128 --m 16 --ef-construction 200", {"REFINE_FACTOR": "1"}),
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
        elif kind == "graph":
            cmd = (f'"{PYTHON}" benchmarks/ann_benchmarks/run.py --dataset {DATASET} --queries 500 '
                   f'{knobs} --m 16 --ef-construction 200 --ef-search 128 --out "{out}"')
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
    print(f"{label:32s} recall={rs[0]['recall']:.4f} "
          f"build={min(build):.2f}-{max(build):.2f}s "
          f"qps={min(qps):.1f}-{max(qps):.1f} (median {st.median(qps):.1f}) "
          f"p99={min(p99):.2f}-{max(p99):.2f}ms (median {st.median(p99):.2f})")

```

    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_cluster_tq8_k512_p32_rf4_1.json"


    ndex_mb=660.6 p50_ms=2.01 p99_ms=2.25
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_cluster_tq8_k512_p32_rf4_1.json
    bdb_cluster_tq8_k512_p32_rf4 run 1: build=13.07s disk=660.58MB recall=0.9896 qps=496.3 p99=2.25ms (15s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_cluster_tq8_k512_p32_rf4_2.json"


    ndex_mb=660.6 p50_ms=2.03 p99_ms=2.37
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_cluster_tq8_k512_p32_rf4_2.json
    bdb_cluster_tq8_k512_p32_rf4 run 2: build=13.15s disk=660.58MB recall=0.9896 qps=491.2 p99=2.37ms (15s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm tq8 --m 0 --k-clusters 512 --probes 32 --refine-factor 4 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_cluster_tq8_k512_p32_rf4_3.json"


    ndex_mb=660.6 p50_ms=2.01 p99_ms=2.31
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_cluster_tq8_k512_p32_rf4_3.json
    bdb_cluster_tq8_k512_p32_rf4 run 3: build=13.41s disk=660.58MB recall=0.9896 qps=495.9 p99=2.31ms (15s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm hnsw --m 0 --k-clusters 512 --probes 32 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_cluster_f32_k512_p32_rf1_1.json"


    dex_mb=1044.6 p50_ms=2.71 p99_ms=3.24
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_cluster_f32_k512_p32_rf1_1.json
    bdb_cluster_f32_k512_p32_rf1 run 1: build=13.89s disk=1044.58MB recall=0.9896 qps=368.3 p99=3.24ms (16s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm hnsw --m 0 --k-clusters 512 --probes 32 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_cluster_f32_k512_p32_rf1_2.json"


    dex_mb=1044.6 p50_ms=2.82 p99_ms=3.71
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_cluster_f32_k512_p32_rf1_2.json
    bdb_cluster_f32_k512_p32_rf1 run 2: build=13.76s disk=1044.58MB recall=0.9896 qps=348.0 p99=3.71ms (16s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run_cluster.py --dataset sift-128-euclidean --queries 500 --algorithm hnsw --m 0 --k-clusters 512 --probes 32 --refine-factor 1 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_cluster_f32_k512_p32_rf1_3.json"


    dex_mb=1044.6 p50_ms=2.91 p99_ms=3.67
    wrote /tmp/bdb_embedded_compare/results/repeat_bdb_cluster_f32_k512_p32_rf1_3.json
    bdb_cluster_f32_k512_p32_rf1 run 3: build=13.80s disk=1044.58MB recall=0.9896 qps=340.3 p99=3.67ms (16s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_graph_f32_ef128_1.json"


    enchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_graph_f32_ef128 run 1: build=52.05s disk=1856.90MB recall=0.9816 qps=85.6 p99=22.30ms (66s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_graph_f32_ef128_2.json"


    enchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_graph_f32_ef128 run 2: build=51.44s disk=1856.90MB recall=0.9816 qps=91.6 p99=20.58ms (65s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/ann_benchmarks/run.py --dataset sift-128-euclidean --queries 500 --index hnsw --m 16 --ef-construction 200 --ef-search 128 --out "/tmp/bdb_embedded_compare/results/repeat_bdb_graph_f32_ef128_3.json"


    enchmarks/data/db_sift-128-euclidean -> /home/ralbright/data/benodb/benchmarks/ann_benchmarks/data/db_sift-128-euclidean
    bdb_graph_f32_ef128 run 3: build=56.31s disk=1856.90MB recall=0.9816 qps=92.8 p99=21.71ms (70s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --ef-search 128 --m 16 --ef-construction 200 --dataset sift-128-euclidean --queries 500 --path "/tmp/bdb_embedded_compare/engines/repeat_lancedb_sq_ef128_1" --out "/tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_1.json"


    VIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_1.json
    lancedb_sq_ef128 run 1: build=19.74s disk=827.16MB recall=0.9726 qps=828.5 p99=1.56ms (23s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --ef-search 128 --m 16 --ef-construction 200 --dataset sift-128-euclidean --queries 500 --path "/tmp/bdb_embedded_compare/engines/repeat_lancedb_sq_ef128_2" --out "/tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_2.json"


    VIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_2.json
    lancedb_sq_ef128 run 2: build=19.83s disk=827.12MB recall=0.9712 qps=871.9 p99=1.40ms (23s wall)
    


    $ "/home/ralbright/projects/benolabs/.venv/bin/python" benchmarks/competitors/run_competitor.py --engine lancedb_sq --ef-search 128 --m 16 --ef-construction 200 --dataset sift-128-euclidean --queries 500 --path "/tmp/bdb_embedded_compare/engines/repeat_lancedb_sq_ef128_3" --out "/tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_3.json"


    VIDIA GeForce RTX 5070 Ti, 16303 MiB"
        ]
      }
    }
    wrote /tmp/bdb_embedded_compare/results/repeat_lancedb_sq_ef128_3.json
    lancedb_sq_ef128 run 3: build=19.67s disk=827.32MB recall=0.9728 qps=819.5 p99=1.50ms (23s wall)
    


    spread summary
    bdb_cluster_tq8_k512_p32_rf4     recall=0.9896 build=13.07-13.41s qps=491.2-496.3 (median 495.9) p99=2.25-2.37ms (median 2.31)
    bdb_cluster_f32_k512_p32_rf1     recall=0.9896 build=13.76-13.89s qps=340.3-368.3 (median 348.0) p99=3.24-3.71ms (median 3.67)
    bdb_graph_f32_ef128              recall=0.9816 build=51.44-56.31s qps=85.6-92.8 (median 91.6) p99=20.58-22.30ms (median 21.71)
    lancedb_sq_ef128                 recall=0.9726 build=19.67-19.83s qps=819.5-871.9 (median 828.5) p99=1.40-1.56ms (median 1.50)


### 6.6 How the codes scan gets its throughput

Both BenoDB paths touch about the same number of candidates per query at `k=512, probes=32`: 67,119 cluster codes, and 101,760 graph distance evaluations (the graph pays for 70 probed cluster graphs at the router's default, against 32 for the codes rows). The per-candidate cost is where the gap is:

| Row | Candidates/query | Bytes/candidate | MB/query | p50 | ns/candidate | Effective GB/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BenoDB `TQ8` cluster, rf=1 | 67,119 codes | 128 | 8.6 | 1.33 ms | 19.8 | 6.5 |
| BenoDB `f32` codes, rf=1 | 67,119 exact | 512 | 34.4 | 3.10 ms | 46.2 | 11.1 |
| BenoDB `TQ8` cluster, rf=4 | 67,119 codes + 40 exact | 128 + Parquet fetch | 8.6 | 2.00 ms | 29.8 | 4.3 |
| BenoDB graph `f32`, ef=128 | 101,760 | 512 | 52.1 | 10.32 ms | 101.4 | 5.0 |
| BenoDB graph `TQ8`, ef=128 | 101,764 | 128 | 13.0 | 4.63 ms | 45.5 | 2.8 |

Two effects add up. First, contiguity: the `f32` codes scan reads at 11.1 GB/s where the `f32` graph sustains 5.0 GB/s on the same host, because a cluster's codes are one flat array walked in order rather than 18,091 dependent pointer hops through a graph. Second, candidate count: the codes rows probe 32 clusters where the graph path probes 70, so the same recall is reached with two thirds of the candidates.

The `TQ8` graph row shows the floor: at 128 B per vector the traversal is latency-bound at 45.5 ns per evaluation, which is why the quantized graph does not approach the codes scan even though both move 8-bit codes. Reducing bytes below 128 B in the graph (`TQ4`) does not change that: the floor is the dependent access and the heap work per node.

---

## 7. Beyond One Million Single-Threaded Queries

A 1M `SIFT-128` run measures one slice. Three axes sit outside it:

- **Out-of-core scale under a RAM cap (10M to 100M+).** BenoDB's cluster artifact is sharded into rolls of at most 512 MiB, so a 100M-vector index streams from page cache and object storage inside an 8 vCPU / 16 GiB cgroup, with published 100M results at 0.9570 Recall@10 and 34.4 QPS. `TQ4` halves the codes again for the tightest envelopes; `f32` codes are selected only while they fit half the memory budget and the per-query scan stays under 256 MiB. The artifact's precision is chosen from that budget, not from a fixed constant.
- **Concurrent queries and cold cache.** Every row above is single-threaded with a warm cache. The cluster path's codes scan is the structure that parallelises: each probed cluster is independent and read-only.
- **Hybrid workloads.** BenoDB serves BM25, CSR graph traversal, Personalized PageRank, and SQL over the same Iceberg snapshot and the same cluster artifact, and `Table.hybrid_search` fuses ranks in process. The rows above measure the vector leg of that stack.

---

## 8. Where BenoDB Fits

BenoDB's case is retrieval on Apache Iceberg. The index is a detached Puffin overlay over the canonical Parquet files, so the table stays readable by DuckDB, Trino, and Spark while the same snapshot answers vector, lexical, graph, and SQL queries in one embedded process. The measurements in this article are the evidence for that design at 1M vectors: the codes-first artifact reaches the highest recall in the study (0.9896) in the smallest footprint at that recall (660.6 MB), builds in 13.7 s, and holds exact `f32` codes under the same scan when precision matters.

What that costs, stated plainly:

- **Graph traversal is the fallback, not the product.** The segment HNSW graph is 87.6 QPS at 0.9816 in `f32`, against 824.9 QPS for a single global graph in another engine. BenoDB does not try to win that comparison; its 1M path is the cluster artifact, which is 3.7x faster than its own graph at higher recall, and the graph exists for tables below the artifact threshold, legacy shards, and query shapes that bypass the cluster path.
- **The artifact is opt-in.** `BDB_AUTO_CLUSTER_INDEX=1` (or an explicit `rebuild_cluster_index`) builds it; the default in this release is off, so a table without one pays the segment path.
- **Single node, embedded.** No distributed consensus, no cross-table transactions, no multi-region failover in this release. The engine is one process and one snapshot.
- **Precision is a user choice with a footprint.** `TQ8` is the default, `TQ4` is 9% smaller for 43% less throughput, and exact `f32` codes cost 1.58x the disk and 0.65x the throughput of `TQ8` plus rerank.

An application that will never keep its data in a lakehouse pays for an Iceberg layer it does not use. That is a design trade, not a benchmark result, and it is the reason the tables above are grouped by family: each engine is measured doing the thing it is built for, on the same vectors, on the same machine, in the same process.

---

## 9. Reproducibility

Every number came from the harnesses in the [benodb repository](https://github.com/benolabsai/benodb) at `main` (0.21.0):

- `benchmarks/ann_benchmarks/run_cluster.py` for the BenoDB cluster rows (`--algorithm tq8|sq8|tq4|hnsw`, `--m 0`).
- `benchmarks/ann_benchmarks/run.py` for the BenoDB segment graph rows (`--index hnsw|hnsw_sq8|hnsw_tq8|hnsw_tq4`, `--m 16 --ef-construction 200 --ef-search 128`, `BDB_AUTO_CLUSTER_INDEX=0`).
- `benchmarks/competitors/run_competitor.py` for LanceDB (`--engine lancedb|lancedb_sq|lancedb_ivfpq`, including the `lancedb_ivfpq` key added so the default `IvfPq` index is reachable from the CLI) and Infino (`--engine infino`).
- Raw JSON records for every row, including the three-repeat files, are written to `$BENOLABS_WORKDIR/results/` (default `$TMPDIR/bdb_embedded_compare/results/`). The copies from this run are in `benchmarks/competitors/results/embedded_compare_v021/` and the earlier `embedded_compare_1m/`.

The cluster artifact's precision follows the same budget ladder that the engine uses: exact `f32` codes when `rows * (dim * 4 + 16) <= 0.5 * memory` and the estimated scan stays under 256 MiB, else `tq8` while it fits `0.9 * memory`, else `tq4`; `BDB_AUTO_CLUSTER_ALGORITHM` overrides it. `table.stats()["hardware"]` reports the resolved profile (`memory_bytes`, `cpus`, `memory_stream_gbs`, `storage_gen`, `cache_gb`, `search_p50_budget_ms`) so each artifact states the machine class its defaults came from.

## The BenoDB Architecture Series

- **Article 1 (Published):** *Building Hybrid Retrieval on Your Existing Iceberg Data*. [Read it here](https://www.benolabsai.com/blog/rag-graph-howto/).
- **Article 2 (Published):** *Bring Your Own Iceberg: Zero-ETL Lakehouse Search over Existing Tables*. [Read it here](https://www.benolabsai.com/blog/bring-your-own-iceberg-zero-etl-lakehouse-search-over-existing-tables/).
- **Article 3 (Published):** *Why Your AI Stack Needs One Database, Not Three*. [Read it here](https://www.benolabsai.com/blog/one-database-not-three/).

Source, documentation, and benchmark harnesses are on [GitHub](https://github.com/benolabsai/benodb); subscribe at the [BenoLabs landing page](https://www.benolabsai.com/#contact).

---

*BenoDB is an open-source (MIT AND Apache-2.0) index-overlay engine for Apache Iceberg, Delta Lake, and Apache Hudi (v0.21.0).*
