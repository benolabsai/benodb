#!/bin/bash
# Reproducible rerun suite for every benchmark table in paper_benodb.tex.
#
# One script, one entry point, stages in table order. Each stage writes raw
# JSON/MD results and logs under RESULTS_ROOT and can be run alone or together:
#
#   STAGES="table4" ./benchmarks/run_paper_tables.sh
#   STAGES="table1 table2 table3" ./benchmarks/run_paper_tables.sh
#   ./benchmarks/run_paper_tables.sh            # everything, in table order
#
# Stages (build, index, and query steps included per table):
#   table1     BigANN 10M seven point Parquet page size sweep (4 KB .. 1 MB);
#              per arm: ingest (Parquet at that page size) -> cluster index
#              build (k=512) -> Stage 2 rerank query pass with per query eviction
#   table2     BigANN 10M ClusterIndex component ablation (cold + warm blocks);
#              shares one ingest + index build with table3
#   table3     BigANN 10M concurrency scaling c=1,2,4,8 (BenoDB rows)
#   table4     Cohere 10M under the Euclidean ground truth; ingest (reused if
#              present) -> L2 overlay rebuild for SQ8/TQ8/TQ4 -> 13-cell pass
#   table5     MuSiQue multi-hop evidence retrieval, F32 vs TQ8 (the engine
#              default 8-bit quantizer), five strategies (the runner builds
#              its table, embeddings, and index)
#   build100m  from-scratch BigANN 100M artifact build for table7/table8
#              (ingest + cluster index per encoding, ~6 h per arm; guarded,
#              reuses existing artifacts, not in the default stage list)
#   table7     BigANN 100M cgroup-limit scaling sweep, SQ8 + TQ4, 16/12/8/4 GiB
#   table8     BigANN 100M warmed head-to-head, BenoDB rows (SQ8/TQ8/TQ4 grids)
#
# Envelope: every measurement runs inside a systemd-run user scope capped at
# 8 vCPU / 16 GiB, no swap, matching the paper's evaluation envelope.
set -uo pipefail

export PYTHONPATH=/home/ralbright/projects/benodb/python
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
export BDB_ALLOW_UNVERIFIED=1

PY=${PY:-/home/ralbright/projects/benodb/.venv/bin/python}
B=/home/ralbright/projects/benodb/benchmarks
HARNESS=$B/run_neurips_bigann.py
DATA_BIGANN=/home/ralbright/data/datasets/bigann
DATA_COHERE=/home/ralbright/data/datasets/cohere
DATA_MUSIQUE=/home/ralbright/data/datasets/musique
RESULTS_ROOT=${RESULTS_ROOT:-/home/ralbright/data/benchmarks/table_rerun}
STAGES=${STAGES:-"table1 table2 table3 table4 table5 table7 table8"}

mkdir -p "$RESULTS_ROOT"

# Tables moved to the archive disk sit behind symlinks. Before each stage, bring
# the tables it reads back to local disk; the EXIT trap restores the archive
# symlinks when the suite finishes (or is interrupted).
source "$B/data_stage.sh"
bdb_install_stage_trap

stage_tables_for_stage() {
  local stage=$1 d
  case "$stage" in
    table2|table3)
      bdb_stage_data_dir "$B/scratch_table23/db"
      ;;
    table4)
      for d in "$B/scratch_cohere10m/db" "$B/scratch_cohere10m/db_tq8" "$B/scratch_cohere10m/db_tq4"; do
        bdb_stage_data_dir "$d"
      done
      ;;
    table5)
      for d in "$B/scratch_musique_rerun/musique_corpus" \
               "$B/scratch_musique_rerun/musique_edges" \
               "$B/scratch_musique_rerun/entity_rag_passages" \
               "$B/scratch_musique_rerun/entity_rag_entities" \
               "$B/scratch_musique_rerun/entity_rag_relations" \
               "$B/scratch_musique_rerun/entity_rag_mentions"; do
        bdb_stage_data_dir "$d"
      done
      ;;
    build100m|table8)
      for d in "$B/scratch_100m/db" "$B/scratch_100m/db_tq8" "$B/scratch_100m/db_tq4"; do
        bdb_stage_data_dir "$d"
      done
      ;;
    table7)
      for d in "$B/scratch_100m/db" "$B/scratch_100m/db_tq4"; do
        bdb_stage_data_dir "$d"
      done
      ;;
  esac
}

say() { echo "[$(date -Is)] $*"; }

# run_scoped NAME LOG -- command... : run one measurement inside the envelope.
run_scoped() {
  local name=$1 log=$2; shift 2
  systemd-run --user --scope --unit="bdb-$name-$$" \
    -p MemoryMax=16G -p MemorySwapMax=0 -p CPUQuota=800% --quiet \
    env PYTHONPATH="$PYTHONPATH" BDB_ALLOW_UNVERIFIED=1 "$@"
}

# ---------------------------------------------------------------------------
# Table 1: BigANN 10M seven point Parquet page size sweep.
# Each page size writes its own Parquet, so each arm ingests, builds the
# cluster artifact (k=512), measures Stage 2 rerank with per query eviction,
# and is deleted before the next arm.
# ---------------------------------------------------------------------------
table1() {
  say "=== table1: seven point page size sweep ==="
  local out=$RESULTS_ROOT/table1
  local scratch=$B/scratch_table1
  mkdir -p "$out" "$scratch/tmp"
  local pages=${T1_PAGES:-"4096 8192 16384 32768 65536 262144 1048576"}

  for page in $pages; do
    local db=$scratch/db_$page
    rm -rf "$db"
    say "table1 page=$page ingest"
    run_scoped "t1-ingest-$page" "$out/ingest_$page.log" \
      env BDB_PARQUET_PAGE_BYTES="$page" BDB_PARQUET_ROW_GROUP_ROWS=1048576 \
        BDB_READER_SKIP=1 BDB_CLUSTER_BUILD_TMPDIR="$scratch/tmp" \
      "$PY" "$HARNESS" ingest --dataset 10m --profile d8lds --allow-dirty \
        --data-dir "$DATA_BIGANN" --db-dir "$db" --out "$out" \
        --modes tq8 --threads 8 > "$out/ingest_$page.log" 2>&1
    say "ingest exit=$?"

    say "table1 page=$page compact"
    run_scoped "t1-compact-$page" "$out/compact_$page.log" \
      env BDB_PARQUET_PAGE_BYTES="$page" BDB_PARQUET_ROW_GROUP_ROWS=1048576 \
        BDB_READER_SKIP=1 BDB_BENCH_CLUSTER_ONLY=1 BDB_CLUSTER_BUILD_TMPDIR="$scratch/tmp" \
      "$PY" "$HARNESS" compact --reindex --dataset 10m --profile d8lds --allow-dirty \
        --data-dir "$DATA_BIGANN" --db-dir "$db" --out "$out" \
        --modes tq8 --threads 8 \
        --compaction-k 512 --compaction-m 4 --compaction-ef-construction 10 \
        > "$out/compact_$page.log" 2>&1
    say "compact exit=$?"

    say "table1 page=$page measure"
    run_scoped "t1-query-$page" "$out/query_$page.log" \
      env BDB_PARQUET_PAGE_BYTES="$page" BDB_PARQUET_ROW_GROUP_ROWS=1048576 \
        BDB_READER_SKIP=1 BDB_BENCH_EVICT=query BDB_BENCH_WARMUP_QUERIES=0 \
      "$PY" "$HARNESS" query --dataset 10m --profile d8lds --allow-dirty \
        --data-dir "$DATA_BIGANN" --db-dir "$db" --out "$out" \
        --modes tq8 --grid 64/8 --refine-factor 4 \
        --queries 50 --repeat 3 --threads 8 > "$out/query_$page.log" 2>&1
    say "query exit=$?"

    rm -rf "$db"
  done
  say "table1 complete"
}

# ---------------------------------------------------------------------------
# Tables 2 + 3 share one BigANN 10M TQ8 artifact (32-KB pages, k=512).
# ---------------------------------------------------------------------------
build_table23_db() {
  local db=$B/scratch_table23/db
  if [ -d "$db/_manifest" ]; then say "table23 db present, reusing"; return 0; fi
  mkdir -p "$B/scratch_table23/tmp" "$RESULTS_ROOT/table2"
  say "table23 ingest"
  run_scoped "t23-ingest" "$RESULTS_ROOT/table2/ingest.log" \
    env BDB_PARQUET_PAGE_BYTES=32768 BDB_PARQUET_ROW_GROUP_ROWS=1048576 \
      BDB_READER_SKIP=1 BDB_CLUSTER_BUILD_TMPDIR="$B/scratch_table23/tmp" \
    "$PY" "$HARNESS" ingest --dataset 10m --profile d8lds --allow-dirty \
      --data-dir "$DATA_BIGANN" --db-dir "$db" --out "$RESULTS_ROOT/table2" \
      --modes tq8 --threads 8 > "$RESULTS_ROOT/table2/ingest.log" 2>&1
  say "ingest exit=$?"
  say "table23 compact"
  run_scoped "t23-compact" "$RESULTS_ROOT/table2/compact.log" \
    env BDB_PARQUET_PAGE_BYTES=32768 BDB_PARQUET_ROW_GROUP_ROWS=1048576 \
      BDB_READER_SKIP=1 BDB_BENCH_CLUSTER_ONLY=1 BDB_CLUSTER_BUILD_TMPDIR="$B/scratch_table23/tmp" \
    "$PY" "$HARNESS" compact --reindex --dataset 10m --profile d8lds --allow-dirty \
      --data-dir "$DATA_BIGANN" --db-dir "$db" --out "$RESULTS_ROOT/table2" \
      --modes tq8 --threads 8 \
      --compaction-k 512 --compaction-m 16 --compaction-ef-construction 200 \
      > "$RESULTS_ROOT/table2/compact.log" 2>&1
  say "compact exit=$?"
}

# Table 2: component ablation. Cold block: 50 queries x 5 repeats, 1 thread,
# 1-KiB Moka, Puffin evicted per query. Warm block: 500 warmup + 500 timed
# queries x 5 repeats, 8 threads, 8-GiB cache.
table2() {
  say "=== table2: component ablation ==="
  local out=$RESULTS_ROOT/table2
  mkdir -p "$out"
  build_table23_db
  local db=$B/scratch_table23/db

  cold_cell() {
    local name=$1; shift
    say "table2 cold $name"
    run_scoped "t2-cold-$name" "$out/cold_$name.log" \
      env BDB_BENCH_EVICT=puffin BDB_BENCH_WARMUP_QUERIES=0 \
        BDB_CLUSTER_CACHE_KIB=1 "$@" \
      "$PY" "$HARNESS" query --dataset 10m --profile d8lds --allow-dirty \
        --data-dir "$DATA_BIGANN" --db-dir "$db" --out "$out" \
        --modes tq8 --grid 64/16 --refine-factor 1 \
        --queries 500 --repeat 5 --threads 1 > "$out/cold_$name.log" 2>&1
    say "cold $name exit=$?"
  }
  cold_cell full
  cold_cell no_fadvise      BDB_CLUSTER_PREFETCH=0
  cold_cell no_selmeta      BDB_CLUSTER_SELECTIVE_META=0
  cold_cell no_pref_selmeta BDB_CLUSTER_PREFETCH=0 BDB_CLUSTER_SELECTIVE_META=0
  cold_cell graph           BDB_CLUSTER_SEARCH_MODE=graph

  warm_cell() {
    local name=$1; shift
    say "table2 warm $name"
    run_scoped "t2-warm-$name" "$out/warm_$name.log" \
      env BDB_BENCH_WARMUP_QUERIES=500 BDB_CACHE_GB=8 "$@" \
      "$PY" "$HARNESS" query --dataset 10m --profile d8lds --allow-dirty \
        --data-dir "$DATA_BIGANN" --db-dir "$db" --out "$out" \
        --modes tq8 --grid 64/16 --refine-factor 1 \
        --queries 500 --repeat 5 --threads 8 > "$out/warm_$name.log" 2>&1
    say "warm $name exit=$?"
  }
  warm_cell full
  warm_cell no_selmeta      BDB_CLUSTER_SELECTIVE_META=0
  warm_cell no_fadvise      BDB_CLUSTER_PREFETCH=0
  say "table2 complete"
}

# Table 3: concurrency scaling c=1,2,4,8 on the shared artifact, warmed,
# 1,000 queries x 3 repeats, grids n_p=16/ef_s=64 and n_p=32/ef_s=128.
table3() {
  say "=== table3: concurrency scaling ==="
  local out=$RESULTS_ROOT/table3
  mkdir -p "$out"
  build_table23_db
  local db=$B/scratch_table23/db
  for c in 1 2 4 8; do
    for cell in "64/16" "128/32"; do
      local tag="c${c}_$(echo "$cell" | tr '/' '_')"
      say "table3 c=$c grid=$cell"
      run_scoped "t3-c$c-$tag" "$out/conc_$tag.log" \
        env BDB_BENCH_WARMUP_QUERIES=1000 BDB_CACHE_GB=8 \
        "$PY" "$HARNESS" query --dataset 10m --profile d8lds --allow-dirty \
          --data-dir "$DATA_BIGANN" --db-dir "$db" --out "$out" \
          --modes tq8 --grid "$cell" --refine-factor 1 \
          --queries 1000 --repeat 3 --threads "$c" > "$out/conc_$tag.log" 2>&1
      say "c=$c $cell exit=$?"
    done
  done
  say "table3 complete"
}

# ---------------------------------------------------------------------------
# Table 4: Cohere 10M under the Euclidean ground truth.
# The official gt_100.fbin ranks by L2 on the raw vectors, so the overlays are
# rebuilt with --metric l2 and the verification pass queries in L2.
# ---------------------------------------------------------------------------
table4() {
  say "=== table4: Cohere 10M L2 rebuild + verification pass ==="
  local out=$RESULTS_ROOT/table4
  local BIG=$B/scratch_cohere10m
  mkdir -p "$out" "$BIG/logs" "$BIG/results" "$BIG/tmp"

  # Build stage: the base Parquet is metric independent, so one ingest serves
  # all three overlays. Reused when the table already exists.
  if [ ! -d "$BIG/db/_manifest" ]; then
    say "table4 ingest (base Parquet, ~30 min)"
    run_scoped "t4-ingest" "$out/ingest.log" \
      env BDB_CLUSTER_BUILD_TMPDIR="$BIG/tmp" \
      "$PY" "$HARNESS" ingest --dataset cohere-10m --profile d8lds --allow-dirty \
        --db-dir "$BIG/db" --data-dir "$DATA_COHERE" --out "$BIG/results" \
        --modes sq8 --threads 8 > "$out/ingest.log" 2>&1
    say "ingest exit=$?"
  else
    say "table4 base table present, reusing"
  fi

  # Index stage: rebuild each overlay in L2.
  for arm in sq8 tq8 tq4; do
    local db=$BIG/db; [ "$arm" != "sq8" ] && db=$BIG/db_$arm
    local rf_args=""; [ "$arm" = "tq4" ] && rf_args="--refine-factor 4"
    say "table4 compact $arm metric=l2"
    run_scoped "t4-compact-$arm" "$out/compact_$arm.log" \
      env BDB_BENCH_CLUSTER_ONLY=1 BDB_CLUSTER_BUILD_TMPDIR="$BIG/tmp" \
      "$PY" "$HARNESS" compact --reindex --dataset cohere-10m --profile d8lds \
        --allow-dirty --db-dir "$db" --data-dir "$DATA_COHERE" --out "$BIG/results" \
        --queries 1000 --repeat 1 --threads 8 --grid "32/16" --modes "$arm" \
        --compaction-k 512 --compaction-m 4 --compaction-ef-construction 10 \
        $rf_args --metric l2 > "$out/compact_$arm.log" 2>&1
    say "compact $arm exit=$?"
  done

  # Query stage: 13 verification cells.
  run_cell() {
    local arm=$1 rf=$2 cell=$3
    local db=$BIG/db; [ "$arm" != "sq8" ] && db=$BIG/db_$arm
    local tag="rf${rf}_$(echo "$cell" | tr '/' '_')"
    say "table4 query arm=$arm rf=$rf grid=$cell"
    run_scoped "t4-query-$arm-$tag" "$out/query_${arm}_${tag}.log" \
      env BDB_BENCH_WARMUP_QUERIES=1000 \
      "$PY" "$HARNESS" query --dataset cohere-10m --profile d8lds \
        --allow-dirty --db-dir "$db" --data-dir "$DATA_COHERE" --out "$BIG/results" \
        --queries 1000 --repeat 3 --threads 8 --grid "$cell" --modes "$arm" \
        --refine-factor "$rf" --metric l2 > "$out/query_${arm}_${tag}.log" 2>&1
    say "query $arm rf=$rf $cell exit=$?"
  }
  for cell in "32/8" "32/16" "128/32"; do run_cell sq8 1 "$cell"; done
  for cell in "32/8" "32/16" "128/32"; do run_cell tq8 1 "$cell"; done
  for cell in "32/8" "32/16" "128/32"; do run_cell tq4 4 "$cell"; done
  run_cell tq4 1 "32/8"
  for cell in "32/8" "64/16" "64/32"; do run_cell sq8 4 "$cell"; done
  say "table4 complete"
}

# ---------------------------------------------------------------------------
# Table 5: MuSiQue multi-hop evidence retrieval, F32 vs TQ8, five strategies.
# TQ8 is the engine default 8-bit quantizer: v0.20.2 gives the 8-bit quantizers
# a default refine factor of 2, and the automatic table-level cluster index
# builds TQ8 codes. The research preset emits vector_only, sql_recursive_join,
# topological_ppr, two_stage_{minilm,bge} and ppr_rerank_{minilm,bge}; the paper
# reports the BGE variants. Encoding runs on the first CUDA device when present.
# ---------------------------------------------------------------------------
table5() {
  say "=== table5: MuSiQue evidence retrieval ==="
  local out=$RESULTS_ROOT/table5
  local scratch=$B/scratch_musique_rerun
  mkdir -p "$out" "$scratch/tmp"
  local embed_device=auto
  command -v nvidia-smi >/dev/null 2>&1 && embed_device=cuda

  for mode in f32 tq8; do
    say "table5 mode=$mode preset=research"
    run_scoped "t5-$mode" "$out/graphrag_$mode.log" \
      "$PY" "$B/run_musique_graphrag.py" \
        --data-dir "$DATA_MUSIQUE" --scratch-dir "$scratch" \
        --corpus-json "$B/musique_corpus.json" \
        --triplets-json "$B/hippo_openie.json" \
        --sample-manifest "$B/zilliz_manifest.json" \
        --max-questions 1000 --top-k 5 --preset research \
        --mode "$mode" --hardware d8lds --threads 8 --cache-gb 8 \
        --embed-device "$embed_device" \
        --out-dir "$out/$mode" > "$out/graphrag_$mode.log" 2>&1
    say "mode=$mode exit=$?"
  done

  # Entity-centric graph arms (reported as an omitted footnote in the paper).
  # The auxiliary arms below also run at the engine default TQ8 quantizer.
  say "table5 entity arms"
  run_scoped "t5-entity" "$out/entity_rag.log" \
    "$PY" "$B/run_musique_entity_rag.py" \
      --data-dir "$DATA_MUSIQUE" --scratch-dir "$scratch" \
      --corpus-json "$B/musique_corpus.json" \
      --triplets-json "$B/hippo_openie.json" \
      --sample-manifest "$B/zilliz_manifest.json" \
      --max-questions 1000 --top-k 5 --reranker bge \
      --mode tq8 --hardware d8lds --threads 8 --cache-gb 8 \
      --embed-device "$embed_device" \
      --out-dir "$out/entity" > "$out/entity_rag.log" 2>&1
  say "entity arms exit=$?"

  # Optional Jev comparison row (OpenRouter Decisions API, same manifest).
  if [ -n "${OPENROUTER_API_KEY:-}" ]; then
    say "table5 jev comparison"
    run_scoped "t5-jev" "$out/parity_jev.log" \
      "$PY" "$B/run_musique_parity.py" \
        --data-dir "$DATA_MUSIQUE" --scratch-dir "$scratch" \
        --corpus-json "$B/musique_corpus.json" \
        --triplets-json "$B/hippo_openie.json" \
        --sample-manifest "$B/zilliz_manifest.json" \
        --max-questions 1000 --top-k 5 --reranker jev \
        --mode tq8 --hardware d8lds --threads 8 --cache-gb 8 \
        --out-dir "$out/jev" > "$out/parity_jev.log" 2>&1
    say "jev exit=$?"
  else
    say "table5 jev comparison skipped (OPENROUTER_API_KEY not set)"
  fi

  # Optional local Qwen3-Reranker comparison rows (0.6B + 4B via llama-server).
  if [ "${RUN_QWEN3:-1}" = "1" ]; then
    say "table5 qwen3 comparison"
    run_scoped "t5-qwen3" "$out/parity_qwen3.log" \
      "$PY" "$B/run_musique_parity.py" \
        --data-dir "$DATA_MUSIQUE" --scratch-dir "$scratch" \
        --corpus-json "$B/musique_corpus.json" \
        --triplets-json "$B/hippo_openie.json" \
        --sample-manifest "$B/zilliz_manifest.json" \
        --max-questions 1000 --top-k 5 --reranker qwen3-both \
        --mode tq8 --hardware d8lds --threads 8 --cache-gb 8 \
        --out-dir "$out/qwen3" > "$out/parity_qwen3.log" 2>&1
    say "qwen3 exit=$?"
  else
    say "table5 qwen3 comparison skipped (RUN_QWEN3=0)"
  fi
  say "table5 complete"
}

# ---------------------------------------------------------------------------
# build100m: from-scratch BigANN 100M artifact build (ingest + cluster index)
# for the three encodings table7/table8 measure. Each arm takes roughly six
# hours (backfill plus compaction), so this stage is guarded: it reuses any
# existing index directory and is not part of the default stage list.
# ---------------------------------------------------------------------------
build100m() {
  say "=== build100m: 100M artifact build (guarded) ==="
  local out=$RESULTS_ROOT/build100m
  local BIG=$B/scratch_100m
  mkdir -p "$out" "$BIG/tmp"
  for arm in sq8 tq8 tq4; do
    local db=$BIG/db; [ "$arm" != "sq8" ] && db=$BIG/db_$arm
    local rf_args=""; [ "$arm" = "tq4" ] && rf_args="--refine-factor 4"
    if [ ! -d "$db/_manifest" ]; then
      say "build100m $arm ingest"
      run_scoped "b100-ingest-$arm" "$out/ingest_$arm.log" \
        env BDB_CLUSTER_BUILD_TMPDIR="$BIG/tmp" \
        "$PY" "$HARNESS" ingest --dataset 100m --profile d8lds --allow-dirty \
          --db-dir "$db" --data-dir "$DATA_BIGANN" --out "$out" \
          --modes "$arm" --threads 8 $rf_args > "$out/ingest_$arm.log" 2>&1
      say "ingest $arm exit=$?"
    else
      say "build100m $arm table present, reusing"
    fi
    say "build100m $arm compact"
    run_scoped "b100-compact-$arm" "$out/compact_$arm.log" \
      env BDB_BENCH_CLUSTER_ONLY=1 BDB_CLUSTER_BUILD_TMPDIR="$BIG/tmp" \
      "$PY" "$HARNESS" compact --reindex --dataset 100m --profile d8lds --allow-dirty \
        --db-dir "$db" --data-dir "$DATA_BIGANN" --out "$out" \
        --modes "$arm" --threads 8 \
        --compaction-k 512 --compaction-m 4 --compaction-ef-construction 10 \
        $rf_args > "$out/compact_$arm.log" 2>&1
    say "compact $arm exit=$?"
  done
  say "build100m complete"
}

# ---------------------------------------------------------------------------
# Table 7: BigANN 100M cgroup-limit scaling sweep (SQ8 then TQ4).
# ---------------------------------------------------------------------------
table7() {
  say "=== table7: 100M cgroup scaling sweep ==="
  local out=$RESULTS_ROOT/table7
  mkdir -p "$out"
  DB_DIR=$B/scratch_100m/db OUT_DIR="$out" \
    bash "$B/sweep100m.sh" > "$out/sweep_sq8.log" 2>&1
  say "sq8 sweep exit=$?"
  DB_DIR=$B/scratch_100m/db_tq4 OUT_DIR="$out" \
    bash "$B/sweep100m.sh" > "$out/sweep_tq4.log" 2>&1
  say "tq4 sweep exit=$?"
}

# ---------------------------------------------------------------------------
# Table 8: BigANN 100M warmed head-to-head (BenoDB rows).
# Requires the three 100M index directories under benchmarks/scratch_100m.
# ---------------------------------------------------------------------------
table8() {
  say "=== table8: BigANN 100M warmed head-to-head ==="
  local out=$RESULTS_ROOT/table8
  mkdir -p "$out"
  ( cd "$B" && ARMS=${T8_ARMS:-sq8 tq8 tq4} CELLS=${T8_CELLS:-32/4 32/8 32/16 128/32} \
    OUT_DIR="$out" bash "$B/table8_warm.sh" ) > "$out/run.log" 2>&1
  say "table8 exit=$? (log $out/run.log)"
}

for stage in $STAGES; do
  stage_tables_for_stage "$stage"
  case "$stage" in
    table1) table1 ;;
    table2) table2 ;;
    table3) table3 ;;
    table4) table4 ;;
    table5) table5 ;;
    build100m) build100m ;;
    table7) table7 ;;
    table8) table8 ;;
    *) say "unknown stage: $stage" ;;
  esac
done
say "rerun suite complete: $RESULTS_ROOT"
