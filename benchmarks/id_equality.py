#!/usr/bin/env python3
"""Dump per query result ids so two access strategies can be compared.

Run twice with identical arguments, once with `BDB_CLUSTER_STREAMING=0` and once
with `1`, then compare the two JSON files. The streaming path is only admissible
if the ids are identical: the candidate set is a union over probed clusters, so
the storage access mechanism must not change which rows win.

    BDB_CLUSTER_STREAMING=0 python id_equality.py db queries.u8bin 128 64 20 off.json
    BDB_CLUSTER_STREAMING=1 python id_equality.py db queries.u8bin 128 64 20 on.json
    python id_equality.py --compare off.json on.json
"""
import json
import os
import sys

import numpy as np

import benodb as bdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thrash_cell import evict_puffin  # noqa: E402


def compare(left_path: str, right_path: str) -> int:
    left = json.load(open(left_path))
    right = json.load(open(right_path))
    if left["queries"] != right["queries"]:
        print(f"FAIL: different query counts {left['queries']} versus {right['queries']}")
        return 1
    mismatched = [
        (i, a, b)
        for i, (a, b) in enumerate(zip(left["ids"], right["ids"]))
        if a != b
    ]
    print(
        json.dumps(
            {
                "queries": left["queries"],
                "probes": left["probes"],
                "mismatched_queries": len(mismatched),
                "streaming_left": left.get("streaming"),
                "streaming_right": right.get("streaming"),
            }
        )
    )
    for i, a, b in mismatched[:3]:
        print(f"  query {i}: {a[:5]} versus {b[:5]}")
    if mismatched:
        print("FAIL: the access strategy changed the result set")
        return 1
    print("PASS: identical ids on every query")
    return 0


def dump(db: str, qf: str, dim: int, probes: int, nq: int, out: str) -> int:
    with open(qf, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
        raw = np.fromfile(f, dtype=np.uint8, count=n * d).reshape(n, d)
    queries = raw[:nq, :dim].astype(np.float32)

    table = bdb.Table(db)
    # Start both arms from the same cache state, otherwise a warm first arm and a
    # cold second arm would differ for reasons that have nothing to do with the
    # access strategy.
    evict_puffin(db)

    vf = {"k": 10, "ef_search": 32, "probes": probes}
    ids = []
    for q in queries:
        res = table.to_arrow(vector_filter={**vf, "query": q.tolist()}, columns=["id"])
        ids.append([int(x) for x in res.column("id").to_pylist()])

    payload = {
        "db": db,
        "queries": nq,
        "probes": probes,
        "streaming": os.environ.get("BDB_CLUSTER_STREAMING", "0"),
        "ids": ids,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(json.dumps({k: payload[k] for k in ("queries", "probes", "streaming")}) + f" -> {out}")
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        return compare(sys.argv[2], sys.argv[3])
    db, qf = sys.argv[1], sys.argv[2]
    dim = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    probes = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    nq = int(sys.argv[5]) if len(sys.argv) > 5 else 20
    out = sys.argv[6] if len(sys.argv) > 6 else "/tmp/ids.json"
    return dump(db, qf, dim, probes, nq, out)


if __name__ == "__main__":
    sys.exit(main())
