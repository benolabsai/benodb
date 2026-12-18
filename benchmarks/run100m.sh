#!/bin/bash
# 100M Table 8 re-measurement, both access arms.
#
# Options are held identical to the 20M runs recorded in RUNBOOK.md so the two
# scales are comparable:
#   WARMUP=80, NQ=100, THREADS=8   (the resident gate protocol)
#   PROBES=16                      Table 8's probe count, and also the gate's
#   streaming off/on, residency probe on, artifact evicted, sync before pass
# The only deviations are the table, the memory limits, and one extra pair at
# PROBES=64 on 8 GiB, which matches the 20M thrash arms exactly.
set -uo pipefail

PY=/home/ralbright/projects/benodb/.venv/bin/python
B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BIG=${BIG:-$B/scratch_100m}
DB_DIR=${DB_DIR:-$BIG/db}
UPSTREAM=${UPSTREAM:-}
MODE=${MODE:-sq8}
K=${K:-512}
PROBES=${PROBES:-16}
DATA=/home/ralbright/data/datasets/bigann
mkdir -p "$BIG"

# Tables moved to the archive disk sit behind symlinks. Stage this run's table
# back to local disk and restore the archive symlink when the run exits.
source "$B/data_stage.sh"
bdb_stage_data_dir "$DB_DIR"
bdb_install_stage_trap

# The cluster build spills buckets and shards through a temp directory. /tmp here
# is tmpfs (RAM backed, 61 GB), and a 100M build needs about 112 GB of spill, so
# the default fails fast with a clear shortage message. Point it at the real
# filesystem, where the scratch tree already lives.
export BDB_CLUSTER_BUILD_TMPDIR=${BDB_CLUSTER_BUILD_TMPDIR:-$BIG/tmp}
mkdir -p "$BDB_CLUSTER_BUILD_TMPDIR"

export BDB_ALLOW_UNVERIFIED=1
export OUT_DIR=$BIG

say() { echo "[$(date -Is)] $*"; }

say "cluster build tmpdir: $BDB_CLUSTER_BUILD_TMPDIR ($(df -h "$BDB_CLUSTER_BUILD_TMPDIR" | tail -1 | awk '{print $4}') available)"
say "target db: $DB_DIR  mode: $MODE  k: $K  upstream: ${UPSTREAM:-none}"

if [ "${SKIP_INGEST:-0}" != "1" ]; then
  say "=== ingest 100M Parquet (about 20 min, 48 GB Parquet) ==="
  "$PY" "$B/run_neurips_bigann.py" ingest --dataset 100m --allow-dirty --modes "$MODE" \
    --db-dir "$DB_DIR" --out "$BIG/results" --data-dir "$DATA" 2>&1 | tail -20
  say "ingest exit=$?"
else
  say "SKIP_INGEST=1, reusing $DB_DIR (upstream=${UPSTREAM:-none})"
fi

if [ "${SKIP_REBUILD_100M:-0}" != "1" ]; then
  say "=== rebuild cluster artifact mode=$MODE k=$K, m=4, ef=10 ==="
  "$PY" - "$DB_DIR" "$MODE" "$K" "$UPSTREAM" <<'PY'
import sys
import time

import benodb as b

db, mode, k, upstream = sys.argv[1], sys.argv[2].strip().lower(), int(sys.argv[3]), sys.argv[4].strip()
mode_map = {
    "f32": "hnsw",
    "sq8": "hnsw_sq8",
    "tq8": "hnsw_tq8",
    "tq4": "hnsw_tq4",
    "pq": "hnsw_pq",
}
idx_type = mode_map.get(mode, mode)
table = b.Table.mount_external_iceberg(upstream, db) if upstream else b.Table(db)
start = time.perf_counter()
result = table.rebuild_cluster_index(
    column="embedding",
    k=k,
    m=4,
    ef_construction=10,
    algorithm=idx_type,
)
print("rebuild:", idx_type, result, "secs", round(time.perf_counter() - start, 1))
PY
  say "rebuild exit=$?"
else
  say "SKIP_REBUILD_100M=1, reusing the existing artifact"
fi

cell() { # $1=mem $2=arm $3=probes
  say "--- cell mem=$1 streaming=$2 probes=$3 ---"
  DB_DIR="$DB_DIR" MEM="$1" PROBES="$3" SKIP_REBUILD=1 WARMUP=80 NQ=100 THREADS=8 \
    BDB_CLUSTER_STREAMING="$2" BDB_INDEX_RESIDENCY_PROBE=1 \
    "$B/step1_thrash.sh" 2>&1 \
    | grep -E '"qps"|"p50_ms"|"p99_ms"|"bytes_per_query"|"rchar_per_query"|"syscalls_per_query"|"stream_|"cluster_span_|"warmup_queries"|"threads"'
}

say "=== Table 8 parity: n_p=$PROBES across the four limits, both arms ==="
for mem in 16G 12G 8G 4G; do
  for arm in 0 1; do
    cell "$mem" "$arm" "$PROBES"
  done
done

say "=== scaling pair: n_p=64 on 8 GiB, matching the 20M thrash arms ==="
for arm in 0 1; do
  cell 8G "$arm" 64
done

say "=== 100M run complete ==="
