#!/usr/bin/env python3
"""Cluster-index (IVF-family) vector benchmark.

`run.py` measures a segment-level index added with ``add_index``. This script
measures the table-level cluster artifact built with
``Table.rebuild_cluster_index``: probe the nearest Voronoi clusters, scan their
quantized codes, optionally rerank from Parquet. It reuses ``run.py``'s dataset
download/load, exact ground truth, record schema and query-work counters so the
numbers compare directly with the segment-level records.

    python benchmarks/ann_benchmarks/run_cluster.py \
        --dataset sift-128-euclidean --limit 1000000 --queries 500 \
        --algorithm tq8 --m 0 --probes 32 --out /tmp/cluster_sift_1m.json
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pyarrow as pa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as ann  # noqa: E402  (dataset helpers, CACHE_DIR, DATASET_METRIC)

WORK_KEYS = (
    "graph_nodes_visited",
    "graph_distance_evals",
    "codes_decoded",
    "candidates_produced",
    "exact_distance_evals",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sift-128-euclidean")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--algorithm", default="tq8", help="cluster quantizer (tq4, tq8, sq8, pq)")
    ap.add_argument("--m", type=int, default=0, help="per-cluster HNSW degree (0 = codes-only)")
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--k-clusters", type=int, default=0, help="cluster count (0 = auto)")
    ap.add_argument("--probes", type=int, default=0, help="clusters probed (0 = engine default)")
    ap.add_argument("--ef-search", type=int, default=0)
    ap.add_argument("--refine-factor", type=int, default=0)
    ap.add_argument("--metric", default=None)
    ap.add_argument("--cores", type=int, default=0)
    ap.add_argument("--ram-gb", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep-table", action="store_true")
    args = ap.parse_args()

    if args.cores > 0 or args.ram_gb > 0:
        cores = args.cores if args.cores > 0 else (os.cpu_count() or 1)
        ram_gb = args.ram_gb if args.ram_gb > 0 else 8.0
        ann.configure_env(cores, ram_gb)
        print(f"resource envelope: cores={cores} ram_gb={ram_gb}", flush=True)

    import benodb as bdb

    device = bdb.Device(args.device)
    device.activate()
    metric = args.metric or ann.DATASET_METRIC.get(args.dataset, "l2")

    path = ann.download(args.dataset)
    train, test, neighbors = ann.load(path)
    if args.limit and args.limit < len(train):
        train = train[: args.limit]
        neighbors = None
    n, dim = train.shape
    q = min(args.queries, len(test))
    k = args.k
    if neighbors is None:
        neighbors = ann.ground_truth(train, test, q, k, metric)

    db_path = os.path.join(ann.CACHE_DIR, f"db_{args.dataset}_cluster")
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    t0 = time.time()
    table = bdb.Table(db_path)
    chunk = 100_000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        # Write float32: a pandas frame of Python floats becomes float64, which
        # doubles the stored vectors (no declared vector index to coerce it).
        vec = pa.FixedSizeListArray.from_arrays(
            pa.array(np.ascontiguousarray(train[start:end], dtype=np.float32).reshape(-1)),
            int(dim),
        )
        batch = pa.table(
            {
                "id": pa.array(np.arange(start, end, dtype=np.int64)),
                "embedding": vec,
            }
        )
        table.write(batch)
    table.commit()
    table.wait_for_background_tasks()
    # The cluster build defaults to L2 when no vector index spec exists and the
    # algorithm arg names no metric; pass the dataset metric explicitly.
    algo = {"type": args.algorithm, "metric": metric}
    table.rebuild_cluster_index(
        "embedding",
        k=(args.k_clusters or None),
        m=args.m,
        ef_construction=args.ef_construction,
        algorithm=algo,
    )
    table.wait_for_background_tasks()
    build_s = time.time() - t0
    index_bytes = ann.dir_size_bytes(db_path)
    print(
        f"cluster index: algorithm={args.algorithm} m={args.m} "
        f"build_s={build_s:.1f} index_mb={index_bytes / 1e6:.1f}",
        flush=True,
    )

    def _vector_filter(i: int) -> dict:
        vf = {
            "column": "embedding",
            "query": test[i].tolist(),
            "k": k,
            "metric": metric,
        }
        if args.ef_search:
            vf["ef_search"] = int(args.ef_search)
        if args.probes:
            vf["probes"] = int(args.probes)
        if args.refine_factor:
            vf["refine_factor"] = int(args.refine_factor)
        return vf

    projection = ["id", "embedding"]
    for i in range(min(50, q)):
        table.to_arrow(vector_filter=_vector_filter(i), columns=projection)

    if hasattr(bdb, "reset_reader_stats"):
        bdb.reset_reader_stats()

    latencies = []
    hits = 0.0
    for i in range(q):
        t1 = time.perf_counter()
        res = table.to_arrow(vector_filter=_vector_filter(i), columns=projection)
        latencies.append(time.perf_counter() - t1)
        got = set(res.column("id").to_pylist()) if "id" in res.column_names else set()
        hits += len(got & set(neighbors[i][:k].tolist())) / k

    recall = hits / q
    total_s = sum(latencies)
    qps = q / total_s if total_s > 0 else 0.0
    p50 = float(np.percentile(latencies, 50) * 1000)
    p99 = float(np.percentile(latencies, 99) * 1000)

    work = {}
    try:
        rs = bdb.reader_stats()
    except Exception:  # noqa: BLE001
        rs = {}
    for key in WORK_KEYS:
        value = rs.get(key)
        if value:
            work[key] = round(float(value) / max(q, 1), 2)

    print(
        f"recall@{k}={recall:.4f} qps={qps:.1f} build_s={build_s:.1f} "
        f"index_mb={index_bytes / 1e6:.1f} p50_ms={p50:.2f} p99_ms={p99:.2f}",
        flush=True,
    )

    record = {
        "engine": "benodb_cluster",
        "index_type": "cluster",
        "dataset": args.dataset,
        "workload": "vector_ann",
        "device": device.backend,
        "requested_device": args.device,
        "n": int(n),
        "dim": int(dim),
        "index": {
            "type": "cluster",
            "algorithm": args.algorithm,
            "m": args.m,
            "ef_construction": args.ef_construction,
            "k_clusters": args.k_clusters or "auto",
            "probes": args.probes or "default",
            "ef_search": args.ef_search or None,
            "refine_factor": args.refine_factor or "default",
            "metric": metric,
        },
        "queries": q,
        "k": k,
        "build_s": round(build_s, 3),
        "index_mb": round(index_bytes / 1e6, 2),
        "recall_at_k": round(recall, 4),
        "qps": round(qps, 1),
        "p50_ms": round(p50, 3),
        "p99_ms": round(p99, 3),
        "work_per_query": work,
        "env": ann._env(),
    }

    if args.out:
        json_path = args.out if args.out.endswith(".json") else args.out + ".json"
        md_path = json_path[:-5] + ".md"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# Cluster index: {args.dataset}\n\n| Metric | Value |\n|---|---|\n")
            for key in (
                "n", "dim", "queries", "k", "build_s", "index_mb",
                "recall_at_k", "qps", "p50_ms", "p99_ms",
            ):
                f.write(f"| {key} | {record[key]} |\n")
            for key, value in work.items():
                f.write(f"| {key} / query | {value} |\n")
        print(f"wrote {json_path}", flush=True)

    if not args.keep_table and os.path.exists(db_path):
        shutil.rmtree(db_path)


if __name__ == "__main__":
    main()

