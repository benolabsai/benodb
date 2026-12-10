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
B=/home/ralbright/.roo/worktrees/benodb-40t48/benchmarks
BIG=$B/scratch_100m
DATA=/home/ralbright/data/datasets/bigann
mkdir -p "$BIG"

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

if [ "${SKIP_INGEST:-0}" != "1" ]; then
  say "=== ingest 100M at SQ8 (about 20 min, 48 GB Parquet) ==="
  "$PY" "$B/run_neurips_bigann.py" ingest --dataset 100m --allow-dirty --modes sq8 \
    --db-dir "$BIG/db" --out "$BIG/results" --data-dir "$DATA" 2>&1 | tail -20
  say "ingest exit=$?"
else
  say "SKIP_INGEST=1, reusing $BIG/db"
fi

if [ "${SKIP_REBUILD_100M:-0}" != "1" ]; then
  say "=== rebuild cluster artifact k=512, m=4, ef=10 ==="
  "$PY" - "$BIG/db" <<'PY'
import sys
import time

import benodb as b

db = sys.argv[1]
table = b.Table(db)
start = time.perf_counter()
result = table.rebuild_cluster_index(column="embedding", k=512, m=4, ef_construction=10)
print("rebuild:", result, "secs", round(time.perf_counter() - start, 1))
PY
  say "rebuild exit=$?"
else
  say "SKIP_REBUILD_100M=1, reusing the existing artifact"
fi

cell() { # $1=mem $2=arm $3=probes
  say "--- cell mem=$1 streaming=$2 probes=$3 ---"
  MEM="$1" PROBES="$3" SKIP_REBUILD=1 WARMUP=80 NQ=100 THREADS=8 \
    BDB_CLUSTER_STREAMING="$2" BDB_INDEX_RESIDENCY_PROBE=1 \
    "$B/step1_thrash.sh" 2>&1 \
    | grep -E '"qps"|"p50_ms"|"p99_ms"|"bytes_per_query"|"rchar_per_query"|"syscalls_per_query"|"stream_|"cluster_span_|"warmup_queries"|"threads"'
}

say "=== Table 8 parity: n_p=16 across the four limits, both arms ==="
for mem in 16G 12G 8G 4G; do
  for arm in 0 1; do
    cell "$mem" "$arm" 16
  done
done

say "=== scaling pair: n_p=64 on 8 GiB, matching the 20M thrash arms ==="
for arm in 0 1; do
  cell 8G "$arm" 64
done

say "=== 100M run complete ==="
