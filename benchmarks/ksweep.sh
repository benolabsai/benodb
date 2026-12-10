#!/bin/bash
# k sweep for the out of core bottleneck hypothesis.
#
# Hypothesis under test: bytes per query, not mmap fault granularity, sets the
# out of core ceiling. bytes/query = n_probe * (N / k) * bytes_per_vector, so
# raising k reduces bytes per query at fixed n_probe.
#
# Each query cell runs inside a systemd user scope with a memory limit, and the
# scope's own cgroup io.stat is sampled before and after so bytes per query and
# average request size can be derived without touching the engine.
#
# Usage:
#   ./ksweep.sh smoke   # 5M vectors, fast pipeline check
#   ./ksweep.sh full    # 10M vectors, the real sweep
set -uo pipefail

MODE=${1:-smoke}
PY=/home/ralbright/projects/benodb/.venv/bin/python
BENCH=/home/ralbright/.roo/worktrees/benodb-40t48/benchmarks
DATA=/home/ralbright/data/datasets/bigann
OUT=$BENCH/scratch_ksweep_$MODE
LOG=$OUT/ksweep.log
H=$BENCH/run_neurips_bigann.py
MODES=${MODES:-tq8}
K_LIST=${K_LIST:-"512 2048 8192"}
MEM_LIST=${MEM_LIST:-"16G 8G 1G"}
GRID=${GRID:-"32/4,64/8,64/16"}
QUERIES=${QUERIES:-500}
REPEAT=${REPEAT:-3}
THREADS=${THREADS:-8}
CPU_QUOTA=${CPU_QUOTA:-800%}

case "$MODE" in
  smoke) LIMIT=${LIMIT:-1000000} ;;
  full)  LIMIT=${LIMIT:-0} ;;
  *) echo "usage: $0 [smoke|full]"; exit 2 ;;
esac

mkdir -p "$OUT" "$OUT/tmp" "$OUT/results"
say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# Inner worker, executed inside the scope. Records its own cgroup io.stat
# around the query so the delta is attributable to this cell only.
cat > "$OUT/_cell.sh" <<'EOS'
set -uo pipefail
label=$1; shift
cg=$(awk -F: '{print $3}' /proc/self/cgroup)
base=/sys/fs/cgroup
before=$(cat "$base$cg/io.stat" 2>/dev/null)
"$@"
rc=$?
after=$(cat "$base$cg/io.stat" 2>/dev/null)
{
  echo "== $label before"
  echo "$before"
  echo "== $label after"
  echo "$after"
  echo "== $label rc=$rc"
} >> "${IO_LOG:-/dev/null}"
exit $rc
EOS
chmod +x "$OUT/_cell.sh"

common=(--dataset 10m --allow-dirty --modes "$MODES" --db-dir "$OUT/db" \
        --out "$OUT/results" --data-dir "$DATA")

say "=== $MODE sweep, limit=${LIMIT:-0} (0 = all), modes=$MODES, k=[$K_LIST], mem=[$MEM_LIST] ==="

say "--- ingest ---"
"$PY" "$H" ingest "${common[@]}" ${LIMIT:+--limit "$LIMIT"} 2>&1 | tee -a "$LOG"
say "ingest rc=$?"

for k in $K_LIST; do
  say "--- compact k=$k ---"
  "$PY" "$H" compact "${common[@]}" --reindex --compaction-k "$k" 2>&1 | tee -a "$LOG"
  say "compact k=$k rc=$?"

  for mem in $MEM_LIST; do
    label="k${k}_${mem}"
    say "--- query $label ---"
    IO_LOG="$OUT/io.stat.$label" \
    systemd-run --user --scope --unit="bdb-$label-$$" \
      -p MemoryMax="$mem" -p MemorySwapMax=0 -p CPUQuota="$CPU_QUOTA" --quiet \
      bash "$OUT/_cell.sh" "$label" \
        "$PY" "$H" query "${common[@]}" --threads "$THREADS" \
        --grid "$GRID" --queries "$QUERIES" --repeat "$REPEAT" >>"$LOG" 2>&1
    say "query $label rc=$?"
  done
done

say "=== $MODE sweep complete ==="
say "results: $OUT/results"
say "io.stat: $OUT/io.stat.*"
