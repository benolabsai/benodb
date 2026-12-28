#!/bin/bash
# MuSiQue Pareto sweep: parity track + open-weights Pareto track.
#
# Runs the exact commands behind the rows in
# benchmarks/results/musique_parity/ and benchmarks/MUSIQUE_RESULTS.md. Each run
# writes its own JSON + Markdown report named by (embedder, width, index mode,
# stage-1 generator, candidate pool, hops, reranker, corpus encode time), so the
# tracks and the sweep axes never overwrite each other.
#
# Requirements:
#   * a Python env with torch, sentence-transformers, transformers, pyarrow,
#     psutil, and benodb (benchmarks/Dockerfile.musique pins the set)
#   * the HF cache holding BAAI/bge-large-en-v1.5 and Qwen/Qwen3-Embedding-*
#   * the Qwen3-Reranker GGUFs (0.6B Q8_0 and 4B Q4_K_M)
#   * a llama-server with --reranking. Set BDB_LLAMA_SERVER to a CUDA 12+ build
#     for the GPU rows: the Bionic bundle ships CUDA 11 libraries, which list
#     the devices on a Blackwell card but fall back to CPU for the weights.
#
# Usage:
#   ./run_musique_pareto_sweep.sh parity    # bge-large rows (GPU + CPU rerank)
#   ./run_musique_pareto_sweep.sh open      # Qwen3-Embedding rows
#   ./run_musique_pareto_sweep.sh stage1    # pool / hops / hybrid / tq8 sweeps
#   ./run_musique_pareto_sweep.sh all
#
# Every stage can also be run by hand; the commands below are the source of
# truth and are what the published numbers were measured with.

set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
DATA_DIR="${DATA_DIR:-/home/ralbright/data/datasets/musique}"
SCRATCH_DIR="${SCRATCH_DIR:-$BENCH_DIR/scratch_musique_rerun}"
OUT_DIR="${OUT_DIR:-$BENCH_DIR/results/musique_parity}"
export PYTHONPATH="${PYTHONPATH:-$(cd "$BENCH_DIR/.." && pwd)/python}"
export BDB_LLAMA_SERVER="${BDB_LLAMA_SERVER:-/home/ralbright/projects/llamacpp/llama-b12211/llama-server}"

COMMON=(
    --data-dir "$DATA_DIR"
    --scratch-dir "$SCRATCH_DIR"
    --corpus-json "$BENCH_DIR/musique_corpus.json"
    --triplets-json "$BENCH_DIR/hippo_openie.json"
    --sample-manifest "$BENCH_DIR/zilliz_manifest.json"
    --top-k 5
    --no-baselines
    --pool-recall-ks 24,48,64,96
    --out-dir "$OUT_DIR"
)
EMBED_4B=(--embed-model qwen3-embedding-4b --embed-device cuda:1 --encode-batch-size 16)
# 8B needs int8 on a 16 GiB card: bf16 weights are 15.2 GiB before activations.
EMBED_8B=(--embed-model qwen3-embedding-8b --embed-dtype int8 --embed-device cuda:1 --encode-batch-size 8)
# 8B at native bfloat16 needs both 16 GiB cards (--embed-multi-gpu shards by layer).
EMBED_8B_BF16=(--embed-model qwen3-embedding-8b --embed-dtype bfloat16 --embed-multi-gpu --embed-device cuda:0 --encode-batch-size 4)
# NV-Embed-v2 is 7.2B (14.6 GiB at bf16), needs sharding, a query batch of 4, and a
# transformers 4.46 environment (its remote code uses the 4.x Mistral APIs). It is
# CC-BY-NC-4.0. Run these two lines with PY pointing at that environment.
EMBED_NV=(--embed-model nvembed --embed-dtype bfloat16 --embed-multi-gpu --embed-device cuda:0 --encode-batch-size 4 --query-batch-size 4)
RERANK_06=(--reranker qwen3-0.6b --qwen3-rerank-device cuda)
RERANK_4B=(--reranker qwen3-4b --qwen3-rerank-device cuda)

run_parity() {
    # Track A: bge-large-en-v1.5 (1024-d), apples-to-apples vs Zilliz Naive RAG.
    # A1: Qwen3-Reranker-0.6B, GPU
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        --embed-model bge-large --embed-device cuda "${RERANK_06[@]}"
    # A2: Qwen3-Reranker-4B, GPU
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        --embed-model bge-large --embed-device cuda "${RERANK_4B[@]}"
    # A3: Qwen3-Reranker-4B, CPU-only (8 vCPU llama.cpp), the matched CPU row
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        --embed-model bge-large --embed-device cuda "${RERANK_4B[@]}" \
        --qwen3-rerank-device cpu
}

run_open() {
    # Track B: open-weights embedders + local rerankers, $0/query.
    # B1/B2: Qwen3-Embedding-0.6B (1024-d, same index width as bge-large)
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        --embed-model qwen3-embedding-0.6b --embed-device cuda "${RERANK_06[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        --embed-model qwen3-embedding-0.6b --embed-device cuda "${RERANK_4B[@]}"
    # B3/B4: Qwen3-Embedding-4B (2560-d)
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" "${RERANK_06[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" "${RERANK_4B[@]}"
    # B5: Qwen3-Embedding-4B truncated to 1024-d (MRL), flat index width
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" --embed-dim 1024 "${RERANK_4B[@]}"
    # B6/B7: Qwen3-Embedding-8B at int8 (the 16 GiB card ceiling)
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_8B[@]}" "${RERANK_06[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_8B[@]}" "${RERANK_4B[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_8B[@]}" "${RERANK_4B[@]}" --candidates 48
    # B8: 8B at native bfloat16, sharded across both 16 GiB cards
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_8B_BF16[@]}" "${RERANK_06[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_8B_BF16[@]}" "${RERANK_4B[@]}"
    # B9: NV-Embed-v2 (7.2B, 4096-d), sharded bf16 across both cards
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_NV[@]}" "${RERANK_06[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_NV[@]}" "${RERANK_4B[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_NV[@]}" "${RERANK_4B[@]}" --candidates 48
}

run_stage1() {
    # Track C: close the Stage-1 candidate-pool ceiling on Qwen3-Embedding-4B.
    # The pool, hop, and hybrid sweeps use the fast 0.6B reranker so the wall
    # clock stays in minutes; the tq8 row is measured with both rerankers.
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" "${RERANK_06[@]}" --candidates 48
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" "${RERANK_06[@]}" --candidates 64
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" "${RERANK_06[@]}" --expand-hops 1
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" "${RERANK_06[@]}" --stage1 hybrid_rrf
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" "${RERANK_06[@]}" --stage1 hybrid_rrf --candidates 48
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode tq8 \
        "${EMBED_4B[@]}" "${RERANK_06[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode tq8 \
        "${EMBED_4B[@]}" "${RERANK_4B[@]}"
    "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
        "${EMBED_4B[@]}" "${RERANK_4B[@]}" --candidates 48
    # Optional slow arm: PPR proposes, reranker disposes (~25 min per 1,000 q).
    # "$PY" "$BENCH_DIR/run_musique_parity.py" "${COMMON[@]}" --mode f32 \
    #     "${EMBED_4B[@]}" "${RERANK_06[@]}" --ppr-rerank
}

case "${1:-all}" in
    parity) run_parity ;;
    open)   run_open ;;
    stage1) run_stage1 ;;
    all)    run_parity; run_open; run_stage1 ;;
    *) echo "usage: $0 {parity|open|stage1|all}" >&2; exit 2 ;;
esac
