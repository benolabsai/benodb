#!/bin/bash
# Step 1 of the streaming decision: measure the I/O regime in the thrash cell.
#
# Answers three things at once:
#   1. Is the out of core regime bandwidth bound or latency bound (aqu-sz, %util)
#   2. How many bytes does a query actually re-read (bytes per query vs geometry)
#   3. Does the engine issue read syscalls at all, or is all I/O fault driven
#
# Rebuilds the cluster artifact with minimal graph parameters first, because the
# codes path scans whole clusters exhaustively and never consults a per cluster
# graph. That turns a 40 to 65 minute build into minutes without changing what
# the codes scan costs.
set -uo pipefail

PY=${PY:-/home/ralbright/projects/benolabs/.venv/bin/python}
BENCH=/home/ralbright/projects/benodb/benchmarks
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
OUT=${OUT_DIR:-$BENCH/scratch_thrash}
DB=${DB_DIR:-$OUT/db}
QF=${QF:-/home/ralbright/data/datasets/bigann/query.public.10K.u8bin}
MEM=${MEM:-2G}
PROBES=${PROBES:-16}
NQ=${NQ:-50}
K=${K:-2048}
DIM=${DIM:-128}
MODE=${MODE:-}

# Tables moved to the archive disk sit behind symlinks. Stage this run's table
# back to local disk and restore the archive symlink when the run exits.
source "$BENCH/data_stage.sh"
bdb_stage_data_dir "$DB"
bdb_install_stage_trap

say() { echo "[$(date -Is)] $*"; }

say "=== step 1: rebuild cluster artifact k=$K mode=${MODE:-manifest} (m=4, ef=10) ==="
if [ "${SKIP_REBUILD:-0}" = "1" ]; then
  say "SKIP_REBUILD=1, reusing the existing artifact"
else
"$PY" - "$DB" "$K" "$MODE" <<'PY'
import sys
import time

import benodb as b

db, k, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3].strip().lower()
mode_map = {
    "f32": "hnsw",
    "sq8": "hnsw_sq8",
    "tq8": "hnsw_tq8",
    "tq4": "hnsw_tq4",
    "pq": "hnsw_pq",
}
algo = mode_map.get(mode, mode) if mode else None
table = b.Table(db)
start = time.perf_counter()
result = table.rebuild_cluster_index(
    column="embedding", k=k, m=4, ef_construction=10, algorithm=algo
)
print("rebuild:", algo or "manifest", result, "secs", round(time.perf_counter() - start, 1))
PY
say "rebuild exit=$?"
fi

say "=== artifact files ==="
find "$DB" -name '*.puffin' | wc -l

say "=== cache budget under ${MEM} (default derivation; cluster cache = BDB_CACHE_GB / 4) ==="
echo "BDB_CACHE_GB=${BDB_CACHE_GB:-unset}"

say "=== thrash cell inside scope MemoryMax=$MEM probes=$PROBES queries=$NQ ==="
sync
iostat -x 1 600 > /tmp/step1_iostat.log 2>&1 &
IOSTAT_PID=$!
THRASH_FLAGS=()
[ "${STREAMING:-1}" = "0" ] && THRASH_FLAGS+=(--no-streaming)
[ "${RESIDENCY_PROBE:-0}" = "1" ] && THRASH_FLAGS+=(--residency-probe)
[ "${PREFETCH:-1}" = "0" ] && THRASH_FLAGS+=(--no-prefetch)
[ "${SELECTIVE_META:-1}" = "0" ] && THRASH_FLAGS+=(--no-selective-meta)
[ -n "${SEARCH_MODE:-}" ] && THRASH_FLAGS+=(--search-mode "$SEARCH_MODE")
[ -n "${CLUSTER_CACHE_KIB:-}" ] && THRASH_FLAGS+=(--cluster-cache-kib "$CLUSTER_CACHE_KIB")
systemd-run --user --scope --unit=bdb-step1-$$ \
  -p MemoryMax="$MEM" -p MemorySwapMax=0 -p CPUQuota=800% --quiet \
  env -u PYTHONPATH \
  "$PY" "$BENCH/thrash_cell.py" "$DB" "$QF" "$DIM" "$PROBES" "$NQ" "${THREADS:-1}" "${WARMUP:-0}" "${THRASH_FLAGS[@]}"
RC=$?
kill "$IOSTAT_PID" 2>/dev/null
sleep 1

say "=== iostat (Device, r/s, rkB/s, r_await, aqu-sz, %util) ==="
grep -E '^Device|nvme' /tmp/step1_iostat.log | tail -12

say "=== device counters from /proc/diskstats ==="
grep -w nvme0n1 /proc/diskstats

say "=== done rc=$RC ==="
