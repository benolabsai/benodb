#!/bin/bash
# Rebuild Table 8 for the three quantizer arms: SQ8, TQ8, TQ4.
#
# Each arm gets its own table directory, an explicitly requested cluster
# algorithm, a hard gate on code width, and a warmed 16-GiB measurement over the
# Table 8 operating points. The gate exists because the cluster builder used to
# fall back to TQ8 when the column carried no in-process index config, which
# produced a 130 byte code for every arm and mislabeled the result. Measured
# widths at 128 dimensions: SQ8 128, TQ8 130 (128 + f16 scalar), TQ4 66.
#
#   ARMS="sq8 tq8 tq4" ./table8_three_arms.sh
#
# Resumable: an arm whose artifact already passes the width gate goes straight
# to the measurement stage. FORCE=1 rebuilds regardless.
set -uo pipefail

PY=${PY:-/tmp/venv-t8/bin/python}
B=/home/ralbright/projects/benodb/benchmarks
BIG=${BIG:-$B/scratch_100m}
export PYTHONPATH="/home/ralbright/projects/benodb/python${PYTHONPATH:+:$PYTHONPATH}"
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
DATA=${DATA:-/home/ralbright/data/datasets/bigann}
OUT=$BIG/results
LOGS=$BIG/logs
ARMS=${ARMS:-"sq8 tq8 tq4"}
GRID=${GRID:-"32/4,32/8,32/16,128/32"}
QUERIES=${QUERIES:-200}
REPEAT=${REPEAT:-3}
MEM=${MEM:-16G}
K=${K:-512}
TQ4_REFINE_FACTOR=${TQ4_REFINE_FACTOR:-4}
FORCE=${FORCE:-0}

export BDB_CLUSTER_BUILD_TMPDIR=${BDB_CLUSTER_BUILD_TMPDIR:-$BIG/tmp}
export BDB_ALLOW_UNVERIFIED=1
mkdir -p "$BIG" "$OUT" "$LOGS" "$BDB_CLUSTER_BUILD_TMPDIR"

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

want_width() {
  case "$1" in
    sq8) echo 128 ;;
    tq8) echo 130 ;;
    tq4) echo 66 ;;
    *)   echo 0 ;;
  esac
}

# Bytes per vector across every shard of the cluster artifact.
measure_width() {
  "$PY" - "$1" <<'PY'
import glob, json, os, re, sys
MAGIC = b"PFA1"
db, rows = sys.argv[1], 100_000_000
def footer(path):
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(-4, os.SEEK_END)
        if fh.read(4) != MAGIC:
            return None
        for tail in (12, 9, 8):
            fh.seek(size - tail)
            flen = int.from_bytes(fh.read(4), "little")
            start = size - tail - flen
            if 0 < flen < size and start >= 0:
                fh.seek(start)
                raw = fh.read(flen)
                if raw.lstrip()[:1] == b"{" and raw.rstrip()[-1:] == b"}":
                    return json.loads(raw)
    return None
total = 0
files = glob.glob(os.path.join(db, "indexes", "*.puffin"))
# A rebuild writes a new artifact generation and leaves the previous one on disk
# until garbage collection runs, so measure only the newest generation:
# cluster_embedding_<generation>_shard_<n>.puffin.
groups = {}
for p in files:
    m = re.search(r"_(\d+)_shard_\d+\.puffin$", p)
    groups.setdefault(int(m.group(1)) if m else 0, []).append(p)
use = groups[max(groups)] if groups else []
for p in use:
    f = footer(p)
    if not f:
        continue
    for b in f["blobs"]:
        if b["type"].endswith("cluster-codes"):
            total += b["length"]
print(f"{total / rows:.2f}")
PY
}

scoped() {
  systemd-run --user --scope --unit="bdb-t8-$1-$$" \
    -p MemoryMax="$MEM" -p MemorySwapMax=0 -p CPUQuota=800% --quiet "${@:2}"
}

run_arm() {
  local arm=$1 db=$2 log=$LOGS/t8_$1.log
  say "=== arm $arm: $db (log $log) ==="

  local parquets
  parquets=$(ls "$db"/*.parquet 2>/dev/null | wc -l)
  if [ "$parquets" -lt 20 ]; then
    say "ingest 100M for $arm ($parquets/20 parquet segments present; writes about 49 GB)"
    "$PY" "$B/run_neurips_bigann.py" ingest --dataset 100m --allow-dirty --modes "$arm" \
      --db-dir "$db" --out "$OUT" --data-dir "$DATA" >>"$log" 2>&1
    say "ingest exit=$?"
  fi

  local want got
  want=$(want_width "$arm")
  got=$(measure_width "$db")
  say "pre-run width $arm = $got B/vector (want $want)"

  local refine_args=()
  if [ "$arm" = "tq4" ] && [ "${TQ4_REFINE_FACTOR}" -gt 1 ]; then
    refine_args=(--refine-factor "$TQ4_REFINE_FACTOR")
  fi

  if [ "$FORCE" = "1" ] || [ "$got" != "$want.00" ]; then
    say "compact: build the cluster artifact, then measure $arm under MemoryMax=$MEM"
    scoped "$arm" env BDB_BENCH_CLUSTER_ONLY=1 BDB_CLUSTER_STREAMING=0 "$PY" \
      "$B/run_neurips_bigann.py" compact --reindex --dataset 100m --profile d8lds \
      --allow-dirty --db-dir "$db" --out "$OUT" \
      --queries "$QUERIES" --repeat "$REPEAT" --threads 8 --grid "$GRID" --modes "$arm" \
      --compaction-k "$K" --compaction-m 4 --compaction-ef-construction 10 "${refine_args[@]}" >>"$log" 2>&1
    say "compact exit=$?"
  else
    say "artifact already $want B/vector, measuring only with the query stage"
    scoped "$arm" env BDB_CLUSTER_STREAMING=0 "$PY" \
      "$B/run_neurips_bigann.py" query --dataset 100m --profile d8lds \
      --allow-dirty --db-dir "$db" --out "$OUT" \
      --queries "$QUERIES" --repeat "$REPEAT" --threads 8 --grid "$GRID" --modes "$arm" \
      "${refine_args[@]}" \
      >>"$log" 2>&1
    say "query exit=$?"
  fi

  got=$(measure_width "$db")
  say "post-run width $arm = $got B/vector"
  if [ "$got" = "$want.00" ]; then
    say "GATE PASS $arm ($got B/vector)" | tee -a "$LOGS/summary.txt"
    return 0
  fi
  say "GATE FAIL $arm ($got B/vector, want $want.00)" | tee -a "$LOGS/summary.txt"
  return 1
}

status=0
for arm in $ARMS; do
  if ! run_arm "$arm" "$(db_for "$arm")"; then
    status=1
    say "stopping after $arm"
    break
  fi
done
say "all arms done (status=$status)"
