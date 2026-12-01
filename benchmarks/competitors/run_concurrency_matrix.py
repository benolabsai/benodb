#!/usr/bin/env python3
"""Fair single-query vs. concurrency scaling matrix (c = 1, 2, 4, 8) inside 16-GiB cgroups.

Measures:
  - Single-query in-flight latency (c=1) with full CPU budget vs. 1-thread per query.
  - Concurrent query throughput & latency at c in {1, 2, 4, 8} concurrent client threads.
  - Separated memory metrics: peak RSS, cgroup memory.peak, cgroup file/anon bytes,
    on-disk index footprint, and raw corpus footprint.

Supports:
  - diskann : Microsoft DiskANN StaticDiskIndex over existing disk index dir
  - faiss   : Faiss IVF-SQ8 (nlist=1024) over BigANN 10M
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from typing import Any, Dict, List

import numpy as np


def _read_cgroup_memory() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, fname in (
        ("cgroup_peak_bytes", "/sys/fs/cgroup/memory.peak"),
        ("cgroup_current_bytes", "/sys/fs/cgroup/memory.current"),
        ("cgroup_limit_bytes", "/sys/fs/cgroup/memory.max"),
    ):
        try:
            raw = open(fname).read().strip()
            out[key] = None if raw == "max" else int(raw)
        except Exception:
            out[key] = None
    try:
        for line in open("/sys/fs/cgroup/memory.stat"):
            parts = line.split()
            if len(parts) == 2 and parts[0] in ("anon", "file", "file_mapped"):
                out[f"cgroup_{parts[0]}_bytes"] = int(parts[1])
    except Exception:
        pass
    return out


def _peak_rss_mb() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _dir_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total


def _load_bigann_queries_gt(data_dir: str, n_queries: int):
    q_path = os.path.join(data_dir, "query.public.10K.u8bin")
    gt_path = os.path.join(data_dir, "GT.10M")
    with open(q_path, "rb") as f:
        qc, dim = np.fromfile(f, dtype=np.int32, count=2)
    queries = np.memmap(q_path, dtype=np.uint8, mode="r", offset=8, shape=(qc, dim))[:n_queries]
    with open(gt_path, "rb") as f:
        gqc, gk = np.fromfile(f, dtype=np.int32, count=2)
    gt = np.memmap(gt_path, dtype=np.int32, mode="r", offset=8, shape=(gqc, gk))[:n_queries]
    return np.ascontiguousarray(queries), np.ascontiguousarray(gt)


def _measure_concurrent_loop(fn, n_queries: int, threads: int, repeats: int) -> Dict[str, Any]:
    qps_runs: List[float] = []
    p50_runs: List[float] = []
    p99_runs: List[float] = []
    rec_runs: List[float] = []

    for _ in range(repeats):
        t0 = time.perf_counter()
        if threads <= 1:
            res = [fn(i) for i in range(n_queries)]
        else:
            with ThreadPoolExecutor(max_workers=threads) as ex:
                res = list(ex.map(fn, range(n_queries)))
        wall = max(time.perf_counter() - t0, 1e-6)
        lats = [r[0] for r in res]
        recs = [r[1] for r in res]
        qps_runs.append(n_queries / wall)
        p50_runs.append(float(np.percentile(lats, 50)) * 1000.0)
        p99_runs.append(float(np.percentile(lats, 99)) * 1000.0)
        rec_runs.append(float(np.mean(recs)))

    def _iqr(vals: List[float]) -> float:
        return round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4)

    return {
        "qps_median": round(float(np.median(qps_runs)), 1),
        "qps_iqr": _iqr(qps_runs),
        "p50_ms_median": round(float(np.median(p50_runs)), 2),
        "p50_ms_iqr": _iqr(p50_runs),
        "p99_ms_median": round(float(np.median(p99_runs)), 2),
        "p99_ms_iqr": _iqr(p99_runs),
        "recall_at_k_median": round(float(np.median(rec_runs)), 4),
        "recall_at_k_iqr": _iqr(rec_runs),
    }


def run_diskann(args: argparse.Namespace) -> Dict[str, Any]:
    import diskannpy as dap

    queries, gt = _load_bigann_queries_gt(args.data_dir, args.queries)
    truth_sets = [set(int(x) for x in gt[i][: args.k]) for i in range(len(queries))]
    idx = dap.StaticDiskIndex(
        index_directory=args.index_dir,
        num_threads=max(1, args.cpus),
        num_nodes_to_cache=1000,
        distance_metric="l2",
        vector_dtype=np.uint8,
        dimensions=queries.shape[1],
    )
    index_bytes = _dir_bytes(args.index_dir)

    # Warmup
    for i in range(min(50, len(queries))):
        idx.search(queries[i], k_neighbors=args.k, complexity=args.ef_search, beam_width=2)

    records: List[Dict[str, Any]] = []

    # 1. Single query in flight using batch_search (intra-query parallelism with cpus threads)
    def _single_flight_batch(i: int):
        t0 = time.perf_counter()
        res = idx.batch_search(
            queries[i : i + 1],
            k_neighbors=args.k,
            complexity=args.ef_search,
            num_threads=args.cpus,
            beam_width=2,
        )
        lat = time.perf_counter() - t0
        ids = set(int(x) for x in np.asarray(res.identifiers)[0].tolist())
        return lat, len(ids & truth_sets[i]) / args.k

    m_batch = _measure_concurrent_loop(_single_flight_batch, len(queries), 1, args.repeats)
    m_batch.update(
        {
            "system": "diskann",
            "mode": "single_flight_intra_parallel",
            "concurrency": 1,
            "intra_threads": args.cpus,
            "ef_search": args.ef_search,
            "index_gb": round(index_bytes / 1e9, 3),
            "peak_rss_mb": _peak_rss_mb(),
            **_read_cgroup_memory(),
        }
    )
    records.append(m_batch)

    # 2. Native C++ batch_search thread scaling (c = 1, 2, 4, 8 threads in C++, avoiding Python GIL)
    for c in args.concurrency:
        def _batch_chunk():
            t0 = time.perf_counter()
            res = idx.batch_search(
                queries,
                k_neighbors=args.k,
                complexity=args.ef_search,
                num_threads=c,
                beam_width=2,
            )
            wall = max(time.perf_counter() - t0, 1e-6)
            ids_mat = np.asarray(res.identifiers)
            rec = float(
                np.mean(
                    [
                        len(set(int(x) for x in ids_mat[i].tolist()) & truth_sets[i]) / args.k
                        for i in range(len(queries))
                    ]
                )
            )
            return len(queries) / wall, rec

        qps_runs, rec_runs = [], []
        for _ in range(args.repeats):
            qps_v, rec_v = _batch_chunk()
            qps_runs.append(qps_v)
            rec_runs.append(rec_v)
        records.append(
            {
                "system": "diskann",
                "mode": "cpp_batch_search_threads",
                "concurrency": c,
                "intra_threads": c,
                "ef_search": args.ef_search,
                "qps_median": round(float(np.median(qps_runs)), 1),
                "qps_iqr": round(float(np.percentile(qps_runs, 75) - np.percentile(qps_runs, 25)), 4),
                "recall_at_k_median": round(float(np.median(rec_runs)), 4),
                "recall_at_k_iqr": round(float(np.percentile(rec_runs, 75) - np.percentile(rec_runs, 25)), 4),
                "index_gb": round(index_bytes / 1e9, 3),
                "peak_rss_mb": _peak_rss_mb(),
                **_read_cgroup_memory(),
            }
        )

    # 3. Concurrent Python client threads c in concurrency list using per-request idx.search(...)
    for c in args.concurrency:
        def _worker(i: int):
            t0 = time.perf_counter()
            res = idx.search(
                queries[i],
                k_neighbors=args.k,
                complexity=args.ef_search,
                beam_width=2,
            )
            lat = time.perf_counter() - t0
            ids = set(int(x) for x in np.asarray(res.identifiers).tolist())
            return lat, len(ids & truth_sets[i]) / args.k

        mc = _measure_concurrent_loop(_worker, len(queries), c, args.repeats)
        mc.update(
            {
                "system": "diskann",
                "mode": "concurrent_clients",
                "concurrency": c,
                "intra_threads": 1,
                "ef_search": args.ef_search,
                "index_gb": round(index_bytes / 1e9, 3),
                "peak_rss_mb": _peak_rss_mb(),
                **_read_cgroup_memory(),
            }
        )
        records.append(mc)

    return {"system": "diskann", "queries": len(queries), "repeats": args.repeats, "records": records}


def run_faiss(args: argparse.Namespace) -> Dict[str, Any]:
    import faiss

    queries, gt = _load_bigann_queries_gt(args.data_dir, args.queries)
    truth_sets = [set(int(x) for x in gt[i][: args.k]) for i in range(len(queries))]

    base_path = os.path.join(args.data_dir, "base.10M.u8bin")
    with open(base_path, "rb") as f:
        n_base_raw, dim_raw = np.fromfile(f, dtype=np.int32, count=2)
    n_base, dim = int(n_base_raw), int(dim_raw)
    base = np.memmap(base_path, dtype=np.uint8, mode="r", offset=8, shape=(n_base, dim))

    nlist = args.nlist
    quantizer = faiss.IndexFlatL2(dim)
    index = faiss.IndexIVFScalarQuantizer(
        quantizer, dim, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2
    )
    rng = np.random.RandomState(1234)
    sample_idx = rng.choice(n_base, 1_000_000, replace=False)
    sample_idx.sort()
    index.train(np.ascontiguousarray(base[sample_idx], dtype=np.float32))
    for start in range(0, n_base, 1_000_000):
        chunk = np.ascontiguousarray(base[start : min(n_base, start + 1_000_000)], dtype=np.float32)
        index.add(chunk)
        del chunk
    index.nprobe = args.nprobe

    idx_tmp = "/tmp/faiss_ivfsq8_size.idx"
    faiss.write_index(index, idx_tmp)
    index_bytes = os.path.getsize(idx_tmp)
    os.remove(idx_tmp)

    q_f32 = np.ascontiguousarray(queries, dtype=np.float32)
    for i in range(min(50, len(q_f32))):
        index.search(q_f32[i : i + 1], args.k)

    records: List[Dict[str, Any]] = []

    # 1. Single query in flight with full CPU budget (c=1, omp=cpus)
    faiss.omp_set_num_threads(args.cpus)

    def _single_flight_omp(i: int):
        t0 = time.perf_counter()
        _, ids = index.search(q_f32[i : i + 1], args.k)
        lat = time.perf_counter() - t0
        got = set(int(x) for x in ids[0].tolist())
        return lat, len(got & truth_sets[i]) / args.k

    m_sf = _measure_concurrent_loop(_single_flight_omp, len(q_f32), 1, args.repeats)
    m_sf.update(
        {
            "system": "faiss_ivfsq8",
            "mode": "single_flight_intra_parallel",
            "concurrency": 1,
            "intra_threads": args.cpus,
            "nlist": nlist,
            "nprobe": args.nprobe,
            "index_gb": round(index_bytes / 1e9, 3),
            "peak_rss_mb": _peak_rss_mb(),
            **_read_cgroup_memory(),
        }
    )
    records.append(m_sf)

    # 2. Concurrent client threads c in concurrency list with omp=max(1, cpus // c)
    for c in args.concurrency:
        intra = max(1, args.cpus // c)
        faiss.omp_set_num_threads(intra)

        def _worker(i: int):
            t0 = time.perf_counter()
            _, ids = index.search(q_f32[i : i + 1], args.k)
            lat = time.perf_counter() - t0
            got = set(int(x) for x in ids[0].tolist())
            return lat, len(got & truth_sets[i]) / args.k

        mc = _measure_concurrent_loop(_worker, len(q_f32), c, args.repeats)
        mc.update(
            {
                "system": "faiss_ivfsq8",
                "mode": "concurrent_clients",
                "concurrency": c,
                "intra_threads": intra,
                "nlist": nlist,
                "nprobe": args.nprobe,
                "index_gb": round(index_bytes / 1e9, 3),
                "peak_rss_mb": _peak_rss_mb(),
                **_read_cgroup_memory(),
            }
        )
        records.append(mc)

    return {"system": "faiss_ivfsq8", "queries": len(q_f32), "repeats": args.repeats, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=["diskann", "faiss"], required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--index-dir", default="")
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-search", type=int, default=128)
    parser.add_argument("--nlist", type=int, default=1024)
    parser.add_argument("--nprobe", type=int, default=32)
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--concurrency", type=str, default="1,2,4,8")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    args.concurrency = [int(x) for x in args.concurrency.split(",") if x.strip()]

    res = run_diskann(args) if args.system == "diskann" else run_faiss(args)
    payload = json.dumps(res, indent=2)
    print(payload)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(payload + "\n")


if __name__ == "__main__":
    main()
