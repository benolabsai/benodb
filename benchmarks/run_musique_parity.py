#!/usr/bin/env python3
"""Focused MuSiQue parity benchmark.

Runs the four engine-native strategies in the Zilliz/HippoRAG comparison:

    vector_only, sql_recursive_join, topological_ppr, two_stage_{reranker}

The full harness (nvembed, multi-GPU encode, PPR-rerank, ensemble rerankers,
research presets) lives in run_musique_graphrag.py. This wrapper keeps the
parity path small and stable; it reuses the tested functions from that module.

Two tracks share this script and never overwrite each other's outputs:

* Parity track (``--embed-model bge-large``, the default): apples-to-apples
  against Zilliz's published Naive RAG number (0.5803) on the same 1,000
  question manifest, same 11,656-passage corpus, same HippoRAG OpenIE graph.
* Open-weights Pareto track (``--embed-model qwen3-embedding-0.6b`` / ``-4b`` /
  ``-8b``, optionally with ``--embed-dim`` for Matryoshka truncation): a local
  embedder plus a local reranker, still $0/query and no hosted API.

The output stem carries the embedder, width, index mode, pool size, hop count,
reranker, and corpus encode time, so a sweep never clobbers an earlier row.

`--reranker bge` is the headline parity configuration: it reaches 0.5943
Recall@5 on the 1,000-question manifest, clearing Zilliz's Naive RAG baseline
(0.5803) with no hosted LLM in the retrieval loop. MiniLM is the faster default
(0.5739).

Examples:

    # Exact 1,000-question Zilliz manifest (parity headline)
    python3 benchmarks/run_musique_parity.py --mode f32 --reranker bge --rebuild \
        --corpus-json benchmarks/musique_corpus.json \
        --triplets-json benchmarks/hippo_openie.json \
        --sample-manifest benchmarks/zilliz_manifest.json

    # Open-weights Pareto row with a GPU reranker and Stage-1 pool recall
    python3 benchmarks/run_musique_parity.py --mode f32 \
        --embed-model qwen3-embedding-4b --embed-dtype bfloat16 --embed-device cuda \
        --reranker qwen3-4b --qwen3-rerank-device cuda --no-baselines \
        --pool-recall-ks 24,48,64,96 \
        --corpus-json benchmarks/musique_corpus.json \
        --triplets-json benchmarks/hippo_openie.json \
        --sample-manifest benchmarks/zilliz_manifest.json

    # Full-corpus parity (all questions with gold in the 11,656-passage corpus)
    python3 benchmarks/run_musique_parity.py --mode f32 --reranker bge --rebuild \
        --corpus-json benchmarks/musique_corpus.json \
        --triplets-json benchmarks/hippo_openie.json

Host runs need a host-writable --scratch-dir (benchmarks/scratch_musique is
root-owned by the Docker container); pass --scratch-dir benchmarks/scratch_musique_parity.
"""

import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_musique_graphrag as m  # noqa: E402


def _apply_qwen3_device(choice: str) -> None:
    """Pin the Qwen3 llama-server reranker to CPU or GPU for a matched row.

    llama-server reads its offload depth from BDB_QWEN3_RERANKER_NGL. Setting it
    to 0 makes the CPU-only row reproducible regardless of what cards the host
    exposes; leaving the device unset with offload on lets the harness pick the
    card with the most free memory at launch time.
    """
    if choice == "cpu":
        os.environ["BDB_QWEN3_RERANKER_NGL"] = "0"
        os.environ.pop("BDB_QWEN3_RERANKER_DEVICE", None)
        os.environ.setdefault("BDB_QWEN3_RERANKER_THREADS", "8")
    elif choice == "cuda":
        os.environ.setdefault("BDB_QWEN3_RERANKER_NGL", "99")
        os.environ.pop("BDB_QWEN3_RERANKER_THREADS", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=m.DEFAULT_DATA_DIR)
    parser.add_argument("--scratch-dir", default=m.DEFAULT_SCRATCH_DIR)
    parser.add_argument("--corpus-json", default="",
                        help="External deduplicated corpus (JSON list of {title, text}).")
    parser.add_argument("--triplets-json", default="",
                        help="HippoRAG OpenIE file (docs[].extracted_entities).")
    parser.add_argument("--sample-manifest", default="",
                        help="Zilliz/HippoRAG manifest.json (samples.<dataset>).")
    parser.add_argument("--manifest-dataset", default="musique")
    parser.add_argument("--mode", choices=["f32", "tq8", "tq4"], default="f32",
                        help="f32 for quality, tq8/tq4 for compressed index modes.")
    parser.add_argument("--embed-model", choices=list(m.EMBED_MODEL_PROFILES),
                        default="bge-large",
                        help="Retrieval embedder profile (default: bge-large, the parity track). "
                             "qwen3-embedding-0.6b / -4b / -8b select the open-weights Pareto track.")
    parser.add_argument("--embed-device", type=m.parse_device, default="auto",
                        help="Device for the retrieval embedder: auto, cpu, cuda, or cuda:N "
                             "(default: auto). Use cuda:N to pin a multi-GPU host's card.")
    parser.add_argument("--embed-dtype",
                        choices=["auto", "float32", "float16", "bfloat16", "int8"], default="auto",
                        help="Weight dtype for the retrieval embedder (default: profile default).")
    parser.add_argument("--embed-max-seq-len", "--embed-max-seq", dest="embed_max_seq_len",
                        type=int, default=0,
                        help="Override the profile max sequence length (0 = profile default).")
    parser.add_argument("--embed-dim", type=int, default=0,
                        help="MRL output width for a Matryoshka embedder (0 = native width).")
    parser.add_argument("--embed-multi-gpu", action="store_true",
                        help="Shard a decoder embedder by layer across all visible CUDA cards "
                             "when it does not fit one card (e.g. Qwen3-Embedding-8B at bfloat16 "
                             "on two 16 GiB cards).")
    parser.add_argument("--encode-batch-size", type=int, default=32,
                        help="Passages per forward pass during corpus encoding (default: 32). "
                             "Lower it when a large embedder is tight on VRAM.")
    parser.add_argument("--encode-chunk", type=int, default=1024,
                        help="Passages per checkpointed corpus-encode chunk (default: 1024).")
    parser.add_argument("--query-batch-size", type=int, default=32,
                        help="Batch size for pre-encoding evaluation queries (default: 32). Lower it "
                             "for a large embedder whose attention peaks on a wide query batch.")
    parser.add_argument("--qwen3-rerank-device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Where the local Qwen3 llama-server reranker runs. 'cpu' forces "
                             "full CPU inference (-ngl 0) so the CPU-only row is reproducible; "
                             "'cuda' offloads all layers to the freest card; 'auto' leaves the "
                             "harness defaults (default: auto).")
    parser.add_argument("--reranker",
                        choices=["minilm", "bge", "both", "ensemble", "jev",
                                 "qwen3-0.6b", "qwen3-4b", "qwen3-both"],
                        default="minilm",
                        help="Stage-2 reranker: minilm (fast), bge (stronger), "
                             "both/ensemble (all three variants), jev (OpenRouter Decisions API), "
                             "qwen3-0.6b / qwen3-4b (local Qwen3-Reranker via llama-server; "
                             "qwen3-both runs both).")
    parser.add_argument("--jev-model", type=str, default=m.DEFAULT_JEV_MODEL,
                        help=f"OpenRouter Decisions model when --reranker jev (default: {m.DEFAULT_JEV_MODEL}).")
    parser.add_argument("--jev-workers", type=int, default=8,
                        help="Concurrent OpenRouter requests per query when --reranker jev (default: 8).")
    parser.add_argument("--openrouter-api-key", type=str, default="",
                        help="OpenRouter API key override (defaults to OPENROUTER_API_KEY env var).")
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=24,
                        help="Stage-2 candidate pool cap (default: 24).")
    parser.add_argument("--expand-hops", type=int, default=2,
                        help="Graph expansion hops for the two-stage pool (default: 2).")
    parser.add_argument("--ef-search", type=int, default=m.DEFAULT_EF_SEARCH,
                        help=f"HNSW ef_search (default: {m.DEFAULT_EF_SEARCH}).")
    parser.add_argument("--ppr-rerank", action="store_true",
                        help="Also run the PPR-proposes/cross-encoder-reranks strategies.")
    parser.add_argument("--stage1", choices=["graph", "hybrid_rrf"], default="graph",
                        help="Two-stage candidate generator: graph (dense seeds + entity edges, "
                             "default) or hybrid_rrf (dense + BM25 + entity edges, RRF-fused).")
    parser.add_argument("--rrf-k", type=int, default=60,
                        help="RRF constant when --stage1 hybrid_rrf (default: 60).")
    parser.add_argument("--pool-recall-ks", type=str, default="",
                        help="Comma-separated K values (e.g. '24,48,64,96') at which to measure "
                             "Stage-1 candidate-pool recall before reranking.")
    parser.add_argument("--no-baselines", dest="baselines", action="store_false",
                        help="Skip vector_only / sql_recursive_join / topological_ppr rows during "
                             "reranker and candidate-pool sweeps.")
    parser.set_defaults(baselines=True)
    parser.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results", "musique_parity"))
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--hardware", choices=["d8lds", "d8s", "e8ds", "local", "auto"],
                        default="d8s")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cache-gb", type=int, default=16)
    args = parser.parse_args()

    # Tables moved to the archive disk sit behind symlinks; stage them back to
    # local disk for the run (restored to the archive on exit).
    from data_stage import stage_data_dir
    for _table in ("musique_corpus", "musique_edges"):
        stage_data_dir(os.path.join(args.scratch_dir, _table))

    # apply_hardware only needs the envelope fields; the parity path fixes the
    # reranker family so the rest of the full harness's knobs are absent.
    hw = SimpleNamespace(
        hardware=args.hardware,
        strict_hardware=False,
        threads=args.threads,
        cache_gb=args.cache_gb,
        preload_gb=0.0,
        embed_model=args.embed_model,
        embed_device=args.embed_device,
    )
    m.apply_hardware(hw)
    m.configure_rerank_device("auto")
    if args.reranker == "jev":
        jev_id = m.configure_jev_reranker(
            model=args.jev_model,
            api_key=args.openrouter_api_key,
            workers=args.jev_workers,
        )
        print(f"[parity] Jev reranker configured via OpenRouter: {jev_id} (workers={args.jev_workers})",
              flush=True)
    if args.reranker in m.QWEN3_RERANKER_CHOICES:
        _apply_qwen3_device(args.qwen3_rerank_device)
    backend = m.configure_embedding(
        args.embed_model,
        device=args.embed_device,
        dtype=args.embed_dtype,
        max_seq_length=args.embed_max_seq_len,
        embed_dim=args.embed_dim,
        multi_gpu=args.embed_multi_gpu,
    )
    print(f"[parity] Retrieval embedder: {backend.describe()}", flush=True)

    import benodb as bdb

    dataset_path = m.ensure_dataset(args.data_dir)
    # A sample manifest selects from the whole split; first-N truncation before the
    # manifest filter would silently drop most of the manifest's questions.
    records = m.load_musique_records(dataset_path, 0 if args.sample_manifest else args.max_questions)
    print(f"[parity] Loaded {len(records):,} MuSiQue questions.", flush=True)

    if args.sample_manifest:
        with open(args.sample_manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        samples = manifest.get("samples", {}).get(args.manifest_dataset, [])
        by_id = {str(r.get("id")): r for r in records}
        selected = []
        for row in samples:
            rec = by_id.get(str(row.get("id")))
            if rec is not None and (not row.get("query") or rec.get("question") == row["query"]):
                selected.append(rec)
        records = selected
        print(f"[parity] Manifest: {len(records):,}/{len(samples):,} questions matched.", flush=True)

    corpus_dir = os.path.join(args.scratch_dir, "musique_corpus")
    edge_dir = os.path.join(args.scratch_dir, "musique_edges")

    mismatch = m.corpus_embedding_mismatch(args.scratch_dir, backend)
    if mismatch and not args.rebuild:
        print(f"[parity] {mismatch}; rebuilding the corpus with {backend.hf_id} "
              f"({backend.dim}-d).", flush=True)
        args.rebuild = True

    mode_mismatch = m.index_mode_mismatch(args.scratch_dir, args.mode)
    if mode_mismatch and not args.rebuild:
        print(f"[parity] {mode_mismatch}; rebuilding the corpus index.", flush=True)
        args.rebuild = True

    if args.rebuild or not os.path.exists(corpus_dir) or not os.path.exists(edge_dir):
        corpus_table, edge_table, unique_passages = m.build_tables(
            bdb, args.scratch_dir, records, mode=args.mode, backend=backend,
            corpus_json=args.corpus_json, triplets_json=args.triplets_json,
            encode_batch_size=args.encode_batch_size,
            encode_chunk=args.encode_chunk,
        )
    else:
        print(f"[parity] Reusing tables at {args.scratch_dir}...", flush=True)
        corpus_table = bdb.Table(corpus_dir)
        edge_table = bdb.Table(edge_dir)
        unique_passages = {}
        tbl = corpus_table.to_arrow(columns=["id", "doc_key", "title"])
        for pid, pkey, ptitle in zip(
            tbl.column("id").to_pylist(),
            tbl.column("doc_key").to_pylist(),
            tbl.column("title").to_pylist(),
        ):
            unique_passages[pkey] = {"id": int(pid), "key": pkey, "title": ptitle}

    # Start the local reranker servers only after the corpus build: a 4B
    # embedder's weights plus its activations occupy most of a 16 GiB card, and
    # a co-resident llama-server would push the encode into an OOM. Starting
    # here also lets the server pick the card with the most free memory, which
    # is the one the embedder is not holding.
    if args.reranker in m.QWEN3_RERANKER_CHOICES:
        m.configure_qwen3_rerankers(args.reranker)

    corpus_meta = m.read_embedding_metadata(args.scratch_dir)
    corpus_hash = m.corpus_content_hash(unique_passages)
    encode_seconds = float(corpus_meta.get("encode_seconds", 0.0) or 0.0)
    if encode_seconds <= 0.0:
        encode_seconds = m.cached_encode_seconds(args.scratch_dir, backend, corpus_hash)
        if encode_seconds > 0.0:
            corpus_meta = dict(corpus_meta)
            corpus_meta["encode_seconds"] = encode_seconds
    reranker_tag = args.reranker.replace("+", "_")
    stage_tag = "" if args.stage1 == "graph" else f"_{args.stage1}"
    ppr_tag = "_ppr_rerank" if args.ppr_rerank else ""
    stem = (
        f"musique_parity_{m.embedding_cache_stem(args.embed_model)}_{backend.dim}d"
        f"_{args.mode}{stage_tag}{ppr_tag}_c{args.candidates}_h{args.expand_hops}"
        f"_{reranker_tag}_enc{int(round(encode_seconds))}s"
    )

    results = m.run_evaluation(
        corpus_table, edge_table, unique_passages, records,
        top_k=args.top_k,
        reranker=args.reranker,
        seed_k=2,
        candidates=args.candidates,
        expand_hops=args.expand_hops,
        query_batch_size=args.query_batch_size,
        ppr_seeds=5,
        ppr_hops=3,
        ppr_pool=30,
        ppr_max_degree=25,
        ppr_rerank=args.ppr_rerank,
        dedupe_title=False,
        ef_search=args.ef_search,
        stage1=args.stage1,
        pool_recall_ks=m.parse_int_list(args.pool_recall_ks),
        baselines=args.baselines,
        rrf_k=args.rrf_k,
        query_cache_dir=args.scratch_dir,
        corpus_hash=corpus_hash,
    )
    print(f"[parity] Output stem: {stem}", flush=True)
    m.save_report(
        results, args.top_k, args.out_dir,
        corpus_meta=corpus_meta,
        graph_source=("HippoRAG OpenIE triplets" if args.triplets_json
                      else "proper-noun co-occurrence"),
        stem=stem,
    )


if __name__ == "__main__":
    main()
