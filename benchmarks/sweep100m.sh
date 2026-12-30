#!/bin/bash
# Measure one 100M index directory across the memory limits (for demand-paged
# vs streaming ablation, pass STREAMING=0 RESIDENCY_PROBE=1).
#
# The index lives in its own directory per encoding, so a TQ4 arm and an SQ8 arm
# can sit side by side and neither rebuild disturbs the other:
#
#   DB_DIR=scratch_100m/db       ./sweep100m.sh    # SQ8, about 128 B per vector
#   DB_DIR=scratch_100m/db_tq4   ./sweep100m.sh    # TQ4, about 64 B per vector
#
# Measurement options are held fixed so the two arms are comparable, and match
# the 20M gate protocol: WARMUP=80, NQ=100, THREADS=8, PROBES=16, artifact
# evicted and sync'd before each pass.
set -uo pipefail

B=/home/ralbright/projects/benodb/benchmarks
DB_DIR=${DB_DIR:?set DB_DIR to the index directory to measure}
LABEL=${LABEL:-$(basename "$DB_DIR")}
MEM_LIST=${MEM_LIST:-"16G 12G 8G 4G"}
PROBES=${PROBES:-16}
WARMUP=${WARMUP:-80}
NQ=${NQ:-100}
THREADS=${THREADS:-8}

export DB_DIR OUT_DIR
OUT_DIR=$(dirname "$DB_DIR")

# Tables moved to the archive disk sit behind symlinks. Stage this run's table
# back to local disk and restore the archive symlink when the run exits.
source "$B/data_stage.sh"
bdb_stage_data_dir "$DB_DIR"
bdb_install_stage_trap

say() { echo "[$(date -Is)] $*"; }

say "=== sweep $LABEL ($DB_DIR) ==="
if [ ! -d "$DB_DIR" ]; then
  say "ERROR: $DB_DIR does not exist"; exit 1
fi
say "artifacts: $(find "$DB_DIR" -name '*.puffin' | wc -l), segments: $(find "$DB_DIR" -name '*.parquet' | wc -l)"

for mem in $MEM_LIST; do
  say "--- $LABEL mem=$mem streaming=${STREAMING:-1} probes=$PROBES ---"
  MEM="$mem" SKIP_REBUILD=1 PROBES="$PROBES" WARMUP="$WARMUP" NQ="$NQ" THREADS="$THREADS" \
    STREAMING="${STREAMING:-1}" RESIDENCY_PROBE="${RESIDENCY_PROBE:-0}" \
    "$B/step1_thrash.sh" 2>&1 \
    | grep -E '"qps"|"p50_ms"|"p99_ms"|"bytes_per_query"|"rchar_per_query"|"syscalls_per_query"|"stream_reads"|"stream_bytes"|"stream_resident_skips"|"cluster_span_resident_bytes"|"cluster_span_fault_bytes"|"warmup_queries"|"threads"'
done
say "=== $LABEL sweep complete ==="
