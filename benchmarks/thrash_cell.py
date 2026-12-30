#!/usr/bin/env python3
"""One instrumented out of core query cell.

Answers the two questions that decide whether a streaming reader is worth
building: is the thrash regime bandwidth bound or latency bound, and how many
bytes does a query actually re-read.

Reads `/proc/self/io` around the pass. `read_bytes` counts storage the process
caused to be fetched, including fault driven reads, which is why it is the right
counter for an mmap path where no read syscalls are issued. `syscr` counts read
syscalls, so a near zero count alongside a large `read_bytes` is itself evidence
that the I/O is fault driven rather than issued.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import benodb as bdb


def io_counters():
    out = {}
    with open("/proc/self/io", encoding="ascii") as f:
        for line in f:
            key, _, value = line.partition(":")
            out[key.strip()] = int(value)
    return out


def meminfo():
    """Dirty and Writeback, so a busy device cannot be mistaken for query I/O."""
    out = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in ("Dirty", "Writeback"):
                out[key] = rest.strip()
    return out


def evict_puffin(db: str) -> int:
    """Drop the artifact's clean page cache so the pass starts genuinely cold.

    `sync` first, otherwise the pages are dirty and `POSIX_FADV_DONTNEED` cannot
    release them. This is the eviction mechanism that needs no root, unlike
    writing to `/proc/sys/vm/drop_caches`.
    """
    import os

    os.sync()
    dropped = 0
    for root, _, files in os.walk(db):
        for name in files:
            if not name.endswith(".puffin"):
                continue
            path = os.path.join(root, name)
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                dropped += 1
            except (AttributeError, OSError):
                pass
            finally:
                os.close(fd)
    return dropped


def main() -> int:
    parser = argparse.ArgumentParser(description="One instrumented out-of-core query cell.")
    parser.add_argument("db")
    parser.add_argument("qf")
    parser.add_argument("dim", nargs="?", type=int, default=128)
    parser.add_argument("probes", nargs="?", type=int, default=16)
    parser.add_argument("nq", nargs="?", type=int, default=50)
    parser.add_argument("threads", nargs="?", type=int, default=1)
    parser.add_argument("warmup", nargs="?", type=int, default=0)
    parser.add_argument("--cluster-cache-kib", type=int, default=None)
    parser.add_argument("--search-mode", choices=["auto", "codes", "graph"], default=None)
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--no-selective-meta", action="store_true")
    parser.add_argument("--no-streaming", action="store_true")
    parser.add_argument("--residency-probe", action="store_true")
    args = parser.parse_args()

    db, qf = args.db, args.qf
    dim, probes, nq, threads, warmup = args.dim, args.probes, args.nq, args.threads, args.warmup

    with open(qf, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
        raw = np.fromfile(f, dtype=np.uint8, count=n * d).reshape(n, d)
    queries = raw[:nq].astype(np.float32)

    table = bdb.Table(db)
    if args.cluster_cache_kib is not None and hasattr(table, "set_cluster_cache_kib"):
        table.set_cluster_cache_kib(args.cluster_cache_kib)
    if (
        args.search_mode is not None
        or args.no_prefetch
        or args.no_selective_meta
        or args.no_streaming
        or args.residency_probe
    ) and hasattr(table, "set_cluster_search_options"):
        table.set_cluster_search_options(
            mode=args.search_mode,
            prefetch=False if args.no_prefetch else None,
            selective_meta=False if args.no_selective_meta else None,
            streaming=False if args.no_streaming else None,
            residency_probe=True if args.residency_probe else None,
        )
    vf = {"k": 10, "ef_search": 32, "probes": probes}

    dropped = evict_puffin(db)
    before_mem = meminfo()

    # Untimed warm up. Without this the measured pass at a roomy cgroup is really
    # a cold start, because the artifact was just evicted: the run then measures
    # faulting the codes in rather than serving them. Cycling over the same query
    # set in order keeps the touched set equal to the measured set.
    if warmup > 0:
        for i in range(warmup):
            table.to_arrow(
                vector_filter={**vf, "query": queries[i % len(queries)].tolist()},
                columns=["id"],
            )
    after_warmup_mem = meminfo()

    bdb.reset_reader_stats()
    i0 = io_counters()
    t0 = time.perf_counter()

    def one(q):
        s = time.perf_counter()
        table.to_arrow(vector_filter={**vf, "query": q.tolist()}, columns=["id"])
        return time.perf_counter() - s

    if threads > 1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            lat = list(pool.map(one, queries))
    else:
        lat = [one(q) for q in queries]

    elapsed = time.perf_counter() - t0
    i1 = io_counters()
    st = bdb.reader_stats()

    lat.sort()
    read_bytes = i1["read_bytes"] - i0["read_bytes"]
    rchar = i1["rchar"] - i0["rchar"]
    syscr = i1["syscr"] - i0["syscr"]

    res = {
        "queries": nq,
        "probes": probes,
        "dim": dim,
        "threads": threads,
        "warmup_queries": warmup,
        "puffin_files_evicted": dropped,
        "meminfo_before": before_mem,
        "meminfo_after_warmup": after_warmup_mem,
        "meminfo_after": meminfo(),
        "qps": round(nq / elapsed, 2),
        "p50_ms": round(1000 * lat[len(lat) // 2], 1),
        "p99_ms": round(1000 * lat[min(len(lat) - 1, int(len(lat) * 0.99))], 1),
        "bytes_per_query": round(read_bytes / nq),
        "rchar_per_query": round(rchar / nq),
        "read_syscalls": syscr,
        "syscalls_per_query": round(syscr / nq, 2),
        "avg_syscall_bytes": round(rchar / syscr) if syscr else None,
        "cluster_cache_hits": st.get("cluster_cache_hits"),
        "cluster_codes_fills": st.get("cluster_codes_fills"),
        "cluster_corpus_rows": st.get("cluster_corpus_rows"),
        "cluster_span_resident_bytes": st.get("cluster_span_resident_bytes"),
        "cluster_span_fault_bytes": st.get("cluster_span_fault_bytes"),
        "cluster_stream_reads": st.get("cluster_stream_reads"),
        "cluster_stream_bytes": st.get("cluster_stream_bytes"),
        "cluster_stream_resident_skips": st.get("cluster_stream_resident_skips"),
        "cluster_stream_fallbacks": st.get("cluster_stream_fallbacks"),
    }
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
