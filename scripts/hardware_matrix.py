#!/usr/bin/env python3
"""Derive the hardware-profile matrix (cores x RAM -> engine defaults).

Pure arithmetic over the rules in plans/hardware_profile_auto_scaling.md. No
engine build required; every constant is annotated with the measurement it came
from (1M x 128-D sift-128-euclidean, BenoDB v0.20.3 unless stated).

Usage:
    python scripts/hardware_matrix.py
"""
from __future__ import annotations

GIB = 1024 ** 3
MIB = 1024 ** 2

# Validated tier: 16/32/64 GiB fit a cgroup on the 121.4 GiB bench host; 128 GiB is the
# host-class anchor (bare-metal 121.4 GiB run). 256/512/1024 are extrapolated only.
CPUS = (2, 4, 8, 16, 32)
VALIDATED_RAM_GIB = (16, 32, 64, 128)
EXTRAPOLATED_RAM_GIB = (256, 512, 1024)
RAM_GIB = VALIDATED_RAM_GIB + EXTRAPOLATED_RAM_GIB

# Measured per-vector overheads (bytes) for an m=16 graph on 128-D:
#   f32 segment index: data 512 + index vectors 512 + links 306  (measured 1343.7 MB / 1M)
#   tq8 segment index: data 512 + codes 128 + links 306          (measured  959.7 MB / 1M)
#   tq8 codes-only cluster artifact: codes 128 + meta 16         (measured  660.6 - 526 MB / 1M)
#   tq4 cluster artifact: nibble codes 64 + meta 16
LINK_BYTES = 306
CLUSTER_META_BYTES = 16


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def cache_gib(mem_gib: float) -> float:
    """R3: BDB_CACHE_GB = clamp(M/8, 0.25, 64). Latent: 16 GiB holds for <= 128 GiB hosts."""
    return clamp(mem_gib / 8.0, 0.25, 64.0)


def cluster_cache_mib(mem_gib: float) -> float:
    """R3: BDB_CLUSTER_CACHE_KIB = BDB_CACHE_GB / 4."""
    return cache_gib(mem_gib) * 1024.0 / 4.0


def block_cache_gib(mem_gib: float) -> float:
    """R3: BDB_BLOCK_CACHE_GB = clamp(M/16, 0.25, 32)."""
    return clamp(mem_gib / 16.0, 0.25, 32.0)


def ingest_budget_gib(mem_gib: float) -> float:
    """Existing: BDB_MAX_INGEST_RAM_GB = 0.8 * M (RESOURCE_LIMITS.md)."""
    return 0.8 * mem_gib


def build_concurrency(mem_gib: float, cpus: int) -> int:
    """Existing: clamp(M / 8 GiB, 1, cpus) (table::index_build_concurrency_for)."""
    return int(clamp(mem_gib // 8, 1, max(1, cpus)))


def reader_cap(cpus: int) -> int:
    """Existing: cpus - max(cpus // 4, 2) (query::auto_detect_parallel_readers)."""
    return max(1, cpus - max(cpus // 4, 2))


def segment_lists(rows: int) -> int:
    """R2: clamp(sqrt(rows)/5, 16, min(4096, rows/1024))."""
    return int(clamp(int(rows ** 0.5) // 5, 16, min(4096, max(1, rows // 1024))))


def cluster_count(rows: int) -> int:
    """Existing ClusterIndex rule: clamp(0.5*sqrt(rows), 16, 4096)."""
    return int(clamp(int(0.5 * rows ** 0.5), 16, 4096))


def n_probe(rows: int) -> int:
    """R1: clamp(ceil(sqrt(n_lists)) rounded up to a multiple of 8, 2, 32).

    n_lists = 200 -> sqrt = 14.1 -> 16 (the measured operating point: 87.8 -> 293.2 QPS
    at 0.9735 recall against the current default of 32).
    """
    raw = int(-(-(segment_lists(rows) ** 0.5) // 8) * 8)
    return int(clamp(raw, 2, 32))


def query_workset_mb(rows: int, dim: int, probes: int) -> float:
    """Bytes touched per query: probes x rows/cluster x cluster code bytes."""
    per_cluster_rows = rows / segment_lists(rows)
    return probes * per_cluster_rows * (dim + CLUSTER_META_BYTES) / 1e6


def index_bytes(rows: int, dim: int, kind: str) -> float:
    if kind == "f32":
        return rows * (dim * 4 + dim * 4 + LINK_BYTES) / GIB
    if kind == "tq8-graph":
        return rows * (dim + LINK_BYTES) / GIB
    if kind == "tq8-codes":
        return rows * (dim + CLUSTER_META_BYTES) / GIB
    if kind == "tq4-codes":
        return rows * (dim / 2 + CLUSTER_META_BYTES) / GIB
    raise ValueError(kind)


def table_a() -> str:
    out = ["| Cores | RAM (GiB) | Tier | Cache (GiB) | Cluster cache (MiB) | Block cache (GiB) | "
           "Ingest high-water (GiB) | Index-build concurrency | Parallel reader cap |",
           "| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mem in RAM_GIB:
        tier = "validated" if mem in VALIDATED_RAM_GIB else "extrapolated"
        for cpus in CPUS:
            out.append(
                f"| {cpus} | {mem} | {tier} | {cache_gib(mem):g} | {cluster_cache_mib(mem):.0f} | "
                f"{block_cache_gib(mem):g} | {ingest_budget_gib(mem):g} | "
                f"{build_concurrency(mem, cpus)} | {reader_cap(cpus)} |"
            )
    return "\n".join(out)


def table_b() -> str:
    out = ["| RAM (GiB) | 1M / 128-D | 10M / 128-D | 100M / 128-D | 1M / 768-D | 10M / 768-D | 100M / 768-D |",
           "| ---: | :--- | :--- | :--- | :--- | :--- | :--- |"]
    for mem in RAM_GIB:
        cells = []
        for rows in (1_000_000, 10_000_000, 100_000_000):
            for dim in (128, 768):
                f32 = index_bytes(rows, dim, "f32")
                tq8 = index_bytes(rows, dim, "tq8-codes")
                tq4 = index_bytes(rows, dim, "tq4-codes")
                if f32 <= 0.5 * mem:
                    cells.append(("f32", f32))
                elif tq8 <= 0.9 * mem:
                    cells.append(("tq8", tq8))
                elif tq4 <= 0.9 * mem:
                    cells.append(("tq4", tq4))
                else:
                    cells.append(("tq8 ooc", tq8))
        out.append(
            "| " + str(mem) + " | " + " | ".join(
                f"{cells[i][0]} ({cells[i][1]:.1f} GiB)" for i in (0, 2, 4, 1, 3, 5)
            ) + " |"
        )
    return "\n".join(out)


def table_b_large() -> str:
    """1B rows: where the 512 GiB and 1 TiB tiers start to matter."""
    out = ["| RAM (GiB) | 1B / 128-D | 1B / 768-D |",
           "| ---: | :--- | :--- |"]
    rows = 1_000_000_000
    for mem in RAM_GIB:
        cells = []
        for dim in (128, 768):
            f32 = index_bytes(rows, dim, "f32")
            tq8 = index_bytes(rows, dim, "tq8-codes")
            tq4 = index_bytes(rows, dim, "tq4-codes")
            if f32 <= 0.5 * mem:
                cells.append(("f32", f32))
            elif tq8 <= 0.9 * mem:
                cells.append(("tq8", tq8))
            elif tq4 <= 0.9 * mem:
                cells.append(("tq4", tq4))
            else:
                cells.append(("tq8 ooc", tq8))
        out.append(f"| {mem} | " + " | ".join(f"{k} ({v:,.0f} GiB)" for k, v in cells) + " |")
    return "\n".join(out)


def table_c() -> str:
    out = ["| Rows | Segment `n_lists` | `ClusterIndex` k | Derived `n_probe` | Default `ef` (k=10) | "
           "Working set/query, 128-D |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for rows in (1_000_000, 10_000_000, 100_000_000):
        probes = n_probe(rows)
        out.append(
            f"| {rows // 1_000_000}M | {segment_lists(rows)} | {cluster_count(rows)} | {probes} | "
            f"{int(clamp(4 * 10, 32, 128))} | {query_workset_mb(rows, 128, probes):.1f} MB |"
        )
    return "\n".join(out)



# --------------------------------------------------------------------------- #
# Memory and storage generation extrapolation (1M x 128-D shapes, measured on
# DDR4-3200 dual channel + PCIe 3.0 x4 NVMe; see plans section 7).
# --------------------------------------------------------------------------- #

# Measured on the bench host (AMD Ryzen 9 5900XT, AM5-less AM4 -> DDR4-3200 2ch):
STREAM_READ_GBS = 20.1          # numpy 800 MB read-only sum, warm
QUERY_SHAPES = {
    # name: (p50_ms, qps, bytes_per_query, bandwidth_share)
    "f32 HNSW, probes=32, ef=128": (9.28, 87.8, 100_448 * 512, 0.70),
    "f32 HNSW, probes=1, ef=128": (1.32, 640.1, 1_295 * 512, 0.20),
    "ClusterIndex TQ8, probes=32, rf=4": (2.01, 495.4, 67_119 * 128, 0.75),
}

MEM_GENS = [
    # label, bandwidth multiplier vs DDR4-3200 2ch
    ("DDR4-3200 2ch (this host)", 1.00),
    ("DDR5-4800 2ch", 1.50),
    ("DDR5-5600 2ch", 1.75),
    ("DDR5-6400 2ch", 2.00),
    ("DDR5-4800 8ch (server)", 6.00),
]


def projected(mult: float, share: float) -> float:
    """Speedup = 1 / (share / mult + (1 - share)); share is the bandwidth-bound fraction."""
    return 1.0 / (share / mult + (1.0 - share))


def table_d() -> str:
    out = ["| Memory | Bandwidth vs DDR4-3200 2ch | Effective stream (GB/s, est.) | "
           "Single-query speedup |", "| :--- | ---: | ---: | :--- |"]
    for label, mult in MEM_GENS:
        shares = [shape[3] for shape in QUERY_SHAPES.values()]
        lo, hi = min(projected(mult, sh) for sh in shares), max(projected(mult, sh) for sh in shares)
        out.append(f"| {label} | {mult:.2f}x | {STREAM_READ_GBS * mult:.0f} | {lo:.2f}x to {hi:.2f}x |")
    return "\n".join(out)


def table_e() -> str:
    out = ["| Shape (1M x 128-D) | DDR4-3200 (measured) | DDR5-5600 (projected) | DDR5-6400 (projected) |",
           "| :--- | :--- | :--- | :--- |"]
    for name, (p50, qps, nbytes, share) in QUERY_SHAPES.items():
        cells = [f"{p50:.2f} ms / {qps:.0f} QPS"]
        for mult in (1.75, 2.00):
            g = projected(mult, share)
            cells.append(f"{p50 / g:.2f} ms / {qps * g:.0f} QPS")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


STORAGE_GENS = [
    ("PCIe 3.0 x4 (this host: PNY CS2130)", 3.5, 350_000, 100),
    ("PCIe 4.0 x4", 7.0, 1_000_000, 75),
    ("PCIe 5.0 x4", 14.0, 2_200_000, 65),
]


def table_f() -> str:
    out = ["| Storage | Seq read (GB/s) | Random 4k read IOPS | Read latency (us) | "
           "Out-of-core QPS vs Gen3 |", "| :--- | ---: | ---: | ---: | :--- |"]
    base_iops, base_lat = STORAGE_GENS[0][2], STORAGE_GENS[0][3]
    for label, seq, iops, lat in STORAGE_GENS:
        # A latency-bound reader with QD=1 scales with latency; a queue-depth-limited
        # reader scales with IOPS. Show the bracket between the two.
        lo = base_lat / lat
        hi = iops / base_iops
        out.append(f"| {label} | {seq:.1f} | {iops:,} | {lat} | {lo:.1f}x to {hi:.1f}x |")
    return "\n".join(out)



# --------------------------------------------------------------------------- #
# Generation-aware probe budget (R1 as a function of the memory profile).
# --------------------------------------------------------------------------- #

# Measured on 1M x 128-D: 32 probes touch 51.4 MB and take 9.28 ms on DDR4-3200 2ch
# (20.1 GB/s streaming). Random-access efficiency = 5.5 / 20.1; the 0.63 factor is the
# measured ratio of bytes actually evaluated to probes x cluster rows x vector bytes.
RANDOM_EFFICIENCY = 5.5 / 20.1
EVAL_FRACTION = 0.63
TARGET_P50_MS = 5.0   # default per-query latency budget; BDB_SEARCH_P50_BUDGET_MS


def eff_bw_gbs(stream_gbs: float) -> float:
    return stream_gbs * RANDOM_EFFICIENCY


def bytes_per_probe(rows: int, dim: int, vector_bytes: int) -> float:
    return EVAL_FRACTION * (rows / segment_lists(rows)) * vector_bytes


def n_probe_for_budget(rows: int, dim: int, stream_gbs: float, vector_bytes: int = 512,
                       target_ms: float = TARGET_P50_MS) -> int:
    budget_bytes = target_ms * 1e-3 * eff_bw_gbs(stream_gbs) * 1e9
    raw = budget_bytes / bytes_per_probe(rows, dim, vector_bytes)
    return int(clamp(round(raw / 8) * 8, 2, 32))


def table_g() -> str:
    out = ["| Memory profile (stream GB/s) | Effective GB/s | Derived `n_probe` (1M f32, 5 ms budget) | "
           "Derived `n_probe` (1M TQ8 codes) |", "| :--- | ---: | ---: | ---: |"]
    for label, mult in MEM_GENS:
        stream = STREAM_READ_GBS * mult
        out.append(
            f"| {label} ({stream:.0f}) | {eff_bw_gbs(stream):.1f} | "
            f"{n_probe_for_budget(1_000_000, 128, stream, 512)} | "
            f"{n_probe_for_budget(1_000_000, 128, stream, 128)} |"
        )
    return "\n".join(out)


if __name__ == "__main__":
    print("### Table A - memory and concurrency budgets\n")
    print(table_a())
    print("\n### Table B - index precision that stays resident (<= 0.5 x RAM)\n")
    print(table_b())
    print("\n### Table B2 - 1B rows (extrapolation tiers)\n")
    print(table_b_large())
    print("\n### Table C - query defaults by table size\n")
    print(table_c())
    print("\n### Table D - memory generation extrapolation\n")
    print(table_d())
    print("\n### Table E - projected 1M query shapes by memory generation\n")
    print(table_e())
    print("\n### Table F - storage generation extrapolation (out-of-core cells)\n")
    print(table_f())
    print("\n### Table G - generation-aware probe budget (R1 as a function of memory)\n")
    print(table_g())
