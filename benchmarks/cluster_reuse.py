#!/usr/bin/env python3
"""Measure whether a query workload reuses clusters, or probes the index flat.

The question this answers: with `k` clusters and `n_p` probes per query, does the
cluster cache have anything to reuse between queries? If probe sets are drawn
uniformly from the index, the expected overlap between consecutive queries is
`n_p^2 / k`, which at k=512, n_p=16 is half a cluster out of sixteen.

Run it with a cache deliberately smaller than the index (set `BDB_CACHE_GB` in
the environment; the cluster cache receives `BDB_CACHE_GB / 4`), otherwise every
cluster fits, the hit rate approaches 100 percent, and the number measures
capacity rather than reuse.

The comparison is against an LRU simulation over uniform probe draws with the
same capacity the cache reports, so the measured hit rate is checked against the
no-reuse null hypothesis rather than against intuition.
"""
import json
import os
import random
import sys

import numpy as np

import benodb as bdb

DB = sys.argv[1]
QUERY_FILE = sys.argv[2]
DIM = int(sys.argv[3]) if len(sys.argv) > 3 else 128
PROBES = int(sys.argv[4]) if len(sys.argv) > 4 else 16
N_QUERIES = int(sys.argv[5]) if len(sys.argv) > 5 else 200
K_CLUSTERS = int(sys.argv[6]) if len(sys.argv) > 6 else 512

with open(QUERY_FILE, "rb") as f:
    n, d = np.fromfile(f, dtype=np.int32, count=2)
    raw = np.fromfile(f, dtype=np.uint8, count=n * d).reshape(n, d)
queries = raw[:N_QUERIES].astype(np.float32)

table = bdb.Table(DB)
vf = {"k": 10, "ef_search": 64, "probes": PROBES}

# One untimed query so the artifact and mapping are open.
table.to_arrow(vector_filter={**vf, "query": queries[0].tolist()}, columns=["id"])

bdb.reset_reader_stats()
per_query = []
for q in queries:
    bdb.reset_reader_stats()
    table.to_arrow(vector_filter={**vf, "query": q.tolist()}, columns=["id"])
    st = bdb.reader_stats()
    per_query.append(
        (int(st.get("cluster_cache_hits", 0)), int(st.get("cluster_codes_fills", 0)))
    )

hits = sum(h for h, _ in per_query)
fills = sum(f for _, f in per_query)
probes = hits + fills
gauge = int(bdb.reader_stats().get("cluster_cache_entries", 0)) or 0
# The entries gauge is maintained on the hydration path only, so a local table
# reports 0 even while the cache holds clusters. Take an explicit capacity when
# one is given, otherwise assume a small cache and say so.
capacity = int(sys.argv[7]) if len(sys.argv) > 7 else gauge
if capacity == 0:
    capacity = 32
    print(
        "note: cache entries gauge is 0 (hydration path only), simulating at"
        f" capacity={capacity}; set BDB_CACHE_GB small to match",
        file=sys.stderr,
    )
measured = hits / probes if probes else float("nan")

# Null hypothesis: uniform probe draws, LRU of the observed capacity.
random.seed(1234)
lru = []
sim_hits = sim_total = 0
for _ in range(N_QUERIES):
    draw = random.sample(range(K_CLUSTERS), PROBES)
    for c in draw:
        sim_total += 1
        if c in lru:
            sim_hits += 1
            lru.remove(c)
            lru.append(c)
        else:
            lru.append(c)
            if len(lru) > capacity:
                lru.pop(0)
simulated = sim_hits / sim_total if sim_total else float("nan")

print(
    json.dumps(
        {
            "db": DB,
            "probes_per_query": PROBES,
            "queries": N_QUERIES,
            "k_clusters": K_CLUSTERS,
            "cache_capacity_clusters": capacity,
            "cache_gb_env": os.environ.get("BDB_CACHE_GB"),
            "hits": hits,
            "fills": fills,
            "measured_hit_rate": round(measured, 4),
            "uniform_lru_hit_rate": round(simulated, 4),
            "expected_pairwise_overlap_clusters": round(PROBES * PROBES / K_CLUSTERS, 2),
        }
    )
)

if probes == 0:
    print("INCONCLUSIVE: no probes recorded, the query did not reach the index.")
    sys.exit(2)
if capacity == 0:
    print("INCONCLUSIVE: cache reports zero resident clusters; shrink or raise")
    print("  BDB_CACHE_GB so capacity is observable.")
    sys.exit(2)
if measured > simulated * 1.5 + 0.02:
    print("REUSE: measured hit rate is well above the uniform-draw null, so the")
    print("  workload revisits clusters and caching has something to exploit.")
elif measured < simulated * 0.5 and simulated > 0.05:
    print("UNDER-RETAINED: measured hit rate is well below the uniform null with")
    print("  the same capacity, so the cache is evicting more than LRU would.")
else:
    print("FLAT: measured hit rate matches uniform draws, so there is little")
    print("  cluster reuse and cache budget is not the lever.")
