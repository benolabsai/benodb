#!/usr/bin/env python3
"""Warm-twice check for the cluster codes cache.

Oracle: a repeated identical query must not re-read the shard, and the cache
must actually be populated on the first pass. If `cluster_range_bytes` stays
nonzero on repeat, or `cluster_codes_fill_skips` is nonzero, the cache is not
filling and every later query pays for the same bytes again.

Also asserts result invariance: the same ids must come back every time.
"""
import json
import sys

import numpy as np

import benodb as bdb

DB = sys.argv[1]
QUERY_FILE = sys.argv[2]
DIM = int(sys.argv[3]) if len(sys.argv) > 3 else 128
PROBES = int(sys.argv[4]) if len(sys.argv) > 4 else 8

# query.public.10K.u8bin: 8-byte header (n, dim), then uint8 vectors
with open(QUERY_FILE, "rb") as f:
    n, d = np.fromfile(f, dtype=np.int32, count=2)
    q = np.fromfile(f, dtype=np.uint8, count=d).astype(np.float32)

KEYS = [
    "cluster_range_gets",
    "cluster_range_bytes",
    "cluster_cache_hits",
    "cluster_codes_fills",
    "cluster_codes_fill_skips",
    "cluster_cache_entries",
    "cluster_cache_weighted_kib",
]

table = bdb.Table(DB)

# Build the cluster artifact directly instead of going through the harness
# compact stage, which also runs an unspecified query pass and refuses to write
# artifacts without a proven cgroup envelope.
K = int(sys.argv[5]) if len(sys.argv) > 5 else 512
if "--no-rebuild" not in sys.argv:
    t0 = __import__("time").perf_counter()
    table.rebuild_cluster_index(column="embedding", k=K, m=16, ef_construction=200)
    print(f"rebuild k={K} in {__import__('time').perf_counter() - t0:.1f}s")

vf = {"query": q.tolist(), "k": 10, "ef_search": 64, "probes": PROBES}

prev = None
fails = []
rows = []
print(f"db={DB} probes={PROBES} dim={d}")
for i in (1, 2, 3):
    bdb.reset_reader_stats()
    res = table.to_arrow(vector_filter=vf, columns=["id"])
    ids = [int(x) for x in res.column("id").to_pylist()]
    st = bdb.reader_stats()
    row = {k: st.get(k) for k in KEYS}
    print(json.dumps({"pass": i, "n_ids": len(ids), "first_ids": ids[:5], **row}))
    rows.append(row)

    if prev is not None and sorted(ids) != prev:
        fails.append(f"pass {i}: result ids differ from the previous pass")
    prev = sorted(ids)

    if i > 1 and row["cluster_range_bytes"] != 0:
        fails.append(
            f"pass {i}: cluster_range_bytes={row['cluster_range_bytes']} on a warm repeat"
        )
    if row.get("cluster_codes_fill_skips"):
        fails.append(
            f"pass {i}: cluster_codes_fill_skips={row['cluster_codes_fill_skips']}"
            " (span did not cover the codes blob)"
        )

print()
if fails:
    print("FAIL")
    for f in fails:
        print("  -", f)
    sys.exit(1)

# A pass where the measured path never ran is not a pass. Both read paths now
# report fills and hits, so a run where nothing moved means the query never
# reached the cluster index, and the assertions above proved nothing.
total_fills = sum((r.get("cluster_codes_fills") or 0) for r in rows)
total_hits = sum((r.get("cluster_cache_hits") or 0) for r in rows)
if total_fills == 0 and total_hits == 0:
    print("INCONCLUSIVE: no fills and no hits across every pass.")
    print("  The query did not reach the cluster index (is one built?), so the")
    print("  warm-repeat and invariance checks above prove nothing.")
    sys.exit(2)

if total_fills == 0:
    print("FAIL: cache hits without a single fill, so whoever reported a hit")
    print("  filled the cache somewhere the fill counter does not see.")
    sys.exit(1)

late_hits = sum((rows[i].get("cluster_cache_hits") or 0) for i in range(1, len(rows)))
if late_hits == 0:
    print("FAIL: the cache filled but every repeat still missed, so nothing was")
    print("  retained between passes (budget too small for one blob set?).")
    sys.exit(1)

print(
    f"PASS: fills {total_fills}, hits {total_hits} ({late_hits} on repeats), "
    "warm repeat read 0 bytes, results identical"
)
