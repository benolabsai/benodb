#!/bin/bash
# Warm measurement for the Table 8 arms, one cell per harness invocation so the
# untimed warmup applies to that cell's own probe count.
#
# BDB_CLUSTER_STREAMING is deliberately left at its default, which is enabled.
# The A/B ablation arm (streaming off, the 4-KiB page fault path) is not what
# Table 8 measures; those rows are warmed page cache serving.
set -uo pipefail

PY=${PY:-/tmp/venv-t8/bin/python}
B=/home/ralbright/projects/benodb/benchmarks
BIG=${BIG:-$B/scratch_100m}
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
OUT=$BIG/results
LOGS=$BIG/logs
ARMS=${ARMS:-"sq8 tq8 tq4"}
CELLS=${CELLS:-"32/4 32/8 32/16 128/32"}
WARMUP=${WARMUP:-1000}
QUERIES=${QUERIES:-200}
REPEAT=${REPEAT:-3}
MEM=${MEM:-16G}
TQ4_REFINE_FACTOR=${TQ4_REFINE_FACTOR:-4}
DATA=${DATA:-/home/ralbright/data/datasets/bigann}

mkdir -p "$OUT" "$LOGS"
say() { echo "[$(date -Is)] $*"; }

db_for() {
  case "$1" in
    sq8) echo "$BIG/db" ;;
    *)   echo "$BIG/db_$1" ;;
  esac
}

# Tables moved to the archive disk sit behind symlinks. Stage the arm tables
# back to local disk and restore the archive symlinks when the run exits.
source "$B/data_stage.sh"
for arm in $ARMS; do bdb_stage_data_dir "$(db_for "$arm")"; done
bdb_install_stage_trap

for arm in $ARMS; do
  db=$(db_for "$arm")
  if [ ! -d "$db/indexes" ]; then
    say "skip $arm: no indexes at $db"
    continue
  fi
  refine_args=()
  if [ "$arm" = "tq4" ] && [ "${TQ4_REFINE_FACTOR}" -gt 1 ]; then
    refine_args=(--refine-factor "$TQ4_REFINE_FACTOR")
  fi
  for cell in $CELLS; do
    tag=$(echo "$cell" | tr '/' '_')
    log=$LOGS/warm_${arm}_${tag}.log
    say "=== warm cell $arm grid=$cell warmup=$WARMUP ==="
    systemd-run --user --scope --unit="bdb-warm-$arm-$tag-$$" \
      -p MemoryMax="$MEM" -p MemorySwapMax=0 -p CPUQuota=800% --quiet \
      env PYTHONPATH="/home/ralbright/projects/benodb/python${PYTHONPATH:+:$PYTHONPATH}" BDB_BENCH_WARMUP_QUERIES="$WARMUP" "$PY" \
      "$B/run_neurips_bigann.py" query --dataset 100m --profile d8lds --allow-dirty \
      --db-dir "$db" --out "$OUT" --data-dir "$DATA" \
      --queries "$QUERIES" --repeat "$REPEAT" --threads 8 --grid "$cell" --modes "$arm" \
      "${refine_args[@]}" \
      >>"$log" 2>&1
    say "cell exit=$? (log $log)"
  done
done
say "warm measurement complete"
