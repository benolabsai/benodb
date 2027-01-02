#!/usr/bin/env python3
# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""EnterpriseRAG-Bench retrieval evaluation (LLM-free) inside the bench envelope.

Protocol (doc-level, no LLM in the loop):
- corpus: 511,963 EnterpriseRAG-Bench documents, one bge-large-en-v1.5
  embedding per document (L2-normalized, so inner product == cosine);
- queries: the 500 benchmark questions, embedded with the BGE query prefix;
- ground truth: ``expected_doc_ids`` per question (470 of 500 questions carry
  gold documents; the 30 ``high_level``/``info_not_found`` questions are
  excluded from scoring, matching the dataset's retrieval-focused core);
- metrics: doc-level Recall@5 / Recall@10 / MRR@10 / nDCG@10 over the gold
  questions, plus per-question-category Recall@10, QPS, p50/p99 latency,
  build seconds, and index bytes on disk.

Engines:
- ``benodb``        dense HNSW (f32) via the BenoDB Python API;
- ``benodb_hybrid`` BM25 + dense hybrid (RRF) over the same table;
- every vector adapter registered in ``benchmarks/competitors/run_competitor.py``
  (faiss, hnswlib, lancedb, duckdb, infino, pgvector, qdrant, weaviate, milvus,
  opensearch, diskann). Server-side adapters require their compose services,
  which docker_bench.sh brings up under the same 8-vCPU/16-GiB envelope.

Adapter ``search`` returns row indices into the corpus matrix; row i maps to
line i of ``docs.jsonl``, which carries the ``dsid_*`` document id scored
against ``expected_doc_ids``.

Inside the bench-runner container (WORKLOAD=enterpriserag) the dataset is
mounted read-only at /opt/bench/enterpriserag_data and results land in
/results/enterpriserag. On the host, pass --data-dir/--out explicitly.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONTAINER_DATA = "/opt/bench/enterpriserag_data"
HOST_DATA = "/home/ralbright/data/datasets/enterpriserag"
GOLD_EXCLUDED_TYPES = {"high_level", "info_not_found"}


def default_data_dir() -> str:
    if os.path.isdir(os.path.join(CONTAINER_DATA, "embeddings_bge_large")):
        return CONTAINER_DATA
    return HOST_DATA


# --------------------------------------------------------------------------- #
# Competitor harness import (adapters + envelope). The runner container mounts
# run_competitor.py at /opt/bench/run_competitor.py (flattened layout); a repo
# checkout keeps it at ../competitors/run_competitor.py.
# --------------------------------------------------------------------------- #
def _load_competitor_module():
    for path in (
        "/opt/bench/run_competitor.py",
        os.path.join(HERE, "..", "competitors", "run_competitor.py"),
    ):
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("run_competitor", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["run_competitor"] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("run_competitor.py not found (container or repo layout)")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_data(data_dir: str) -> Dict[str, Any]:
    emb_dir = os.path.join(data_dir, "embeddings_bge_large")
    docs = [json.loads(line) for line in open(os.path.join(emb_dir, "docs.jsonl"))]
    doc_emb = np.load(os.path.join(emb_dir, "doc_emb.f32.npy"), mmap_mode="r")
    assert len(docs) == doc_emb.shape[0], "docs.jsonl / doc_emb row mismatch"
    query_emb = np.ascontiguousarray(
        np.load(os.path.join(emb_dir, "query_emb.f32.npy"))
    )
    questions = [
        json.loads(line) for line in open(os.path.join(emb_dir, "questions.jsonl"))
    ]
    assert len(questions) == query_emb.shape[0], "questions/query_emb row mismatch"

    qrels: Dict[str, Dict[str, int]] = {}
    categories: Dict[str, str] = {}
    for q in questions:
        categories[q["question_id"]] = q["question_type"]
        gold = q.get("expected_doc_ids") or []
        if q["question_type"] in GOLD_EXCLUDED_TYPES or not gold:
            continue
        qrels[q["question_id"]] = {d: 1 for d in gold}

    doc_ids = [d["doc_id"] for d in docs]
    id_to_row = {d: i for i, d in enumerate(doc_ids)}
    # Every gold doc must exist in the corpus; a miss means the embedding pass
    # skipped a file and every recall number below would be silently wrong.
    missing = [d for rel in qrels.values() for d in rel if d not in id_to_row]
    if missing:
        raise SystemExit(f"gold doc ids missing from corpus: {missing[:5]}")

    return {
        "docs": docs,
        "doc_ids": doc_ids,
        "id_to_row": id_to_row,
        "doc_emb": doc_emb,
        "query_emb": query_emb,
        "questions": questions,
        "qrels": qrels,
        "categories": categories,
        "corpus_dir": os.path.join(data_dir, "corpus"),
    }


# --------------------------------------------------------------------------- #
# Metrics (doc-level, qrels all-1)
# --------------------------------------------------------------------------- #
def metrics_for(
    retrieved: Dict[str, List[str]],
    qrels: Dict[str, Dict[str, int]],
    categories: Dict[str, str],
    ks: Tuple[int, ...] = (5, 10),
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    kmax = max(ks)
    recalls = {k: [] for k in ks}
    mrrs: List[float] = []
    ndcgs: List[float] = []
    per_cat: Dict[str, List[float]] = {}

    for qid, rel in qrels.items():
        hits = retrieved.get(qid, [])[:kmax]
        for k in ks:
            hits_k = hits[:k]
            recalls[k].append(sum(1 for d in hits_k if d in rel) / len(rel))
        mrr = 0.0
        for rank, d in enumerate(hits, start=1):
            if d in rel:
                mrr = 1.0 / rank
                break
        mrrs.append(mrr)
        dcg = sum(1.0 / math.log2(r + 1) for r, d in enumerate(hits, start=1) if d in rel)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel), kmax) + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        per_cat.setdefault(categories[qid], []).append(
            sum(1 for d in hits[:10] if d in rel) / len(rel)
        )

    for k in ks:
        out[f"recall@{k}"] = float(np.mean(recalls[k])) if recalls[k] else 0.0
    out["mrr@10"] = float(np.mean(mrrs)) if mrrs else 0.0
    out["ndcg@10"] = float(np.mean(ndcgs)) if ndcgs else 0.0
    out["recall@10_by_category"] = {
        c: float(np.mean(v)) for c, v in sorted(per_cat.items()) if v
    }
    out["scored_questions"] = len(qrels)
    return out


def _dir_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


# --------------------------------------------------------------------------- #
# BenoDB (dense + hybrid), batched ingest to bound memory
# --------------------------------------------------------------------------- #
def run_benodb(
    data: Dict[str, Any],
    k: int,
    ef_search: int,
    hybrid: bool,
    rrf_k: int = 60,
    index_type: str = "hnsw",
    engine_name: str = "benodb",
) -> Dict[str, Any]:
    import benodb as bdb
    import pyarrow as pa

    docs = data["docs"]
    doc_emb = data["doc_emb"]
    dim = int(doc_emb.shape[1])
    corpus_dir = data["corpus_dir"]
    tmpdir = tempfile.mkdtemp(prefix="erag_benodb_")

    t0 = time.perf_counter()
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("text", pa.string()),
            ("embedding", pa.list_(pa.float32(), dim)),
        ]
    )
    table = bdb.Table.create(tmpdir, schema)
    table.add_index(
        "embedding",
        {"type": index_type, "m": 32, "ef_construction": 200, "ef_search": ef_search},
    )
    if hybrid:
        table.add_index("text", {"type": "bm25", "k1": 1.2, "b": 0.75})

    BATCH = 10_000
    n = len(docs)
    for start in range(0, n, BATCH):
        stop = min(start + BATCH, n)
        ids = pa.array([d["doc_id"] for d in docs[start:stop]], type=pa.string())
        texts = []
        for d in docs[start:stop]:
            with open(os.path.join(corpus_dir, d["rel_path"]), "r", errors="ignore") as fh:
                texts.append(fh.read())
        arr_text = pa.array(texts, type=pa.string())
        flat = np.asarray(doc_emb[start:stop], dtype=np.float32).reshape(-1)
        arr_emb = pa.FixedSizeListArray.from_arrays(pa.array(flat), dim)
        table.insert(
            pa.Table.from_arrays(
                [ids, arr_text, arr_emb], names=["id", "text", "embedding"]
            )
        )
        print(f"  benodb ingest {stop}/{n}", flush=True)
    table.commit()
    table.wait_for_background_tasks()
    build_s = time.perf_counter() - t0

    queries = data["questions"]
    qvecs = data["query_emb"]

    def search_fn(q: Dict[str, Any], i: int) -> List[str]:
        if hybrid:
            res = table.hybrid_search(
                "text", q["question"], "embedding", qvecs[i].tolist(), k=k, rrf_k=rrf_k
            )
        else:
            res = table.vector_search("embedding", qvecs[i].tolist(), k=k)
        return [str(x) for x in res["id"].tolist()] if len(res) > 0 else []

    for i in range(min(5, len(queries))):
        search_fn(queries[i], i)

    retrieved: Dict[str, List[str]] = {}
    lats: List[float] = []
    t0 = time.perf_counter()
    for i, q in enumerate(queries):
        tq = time.perf_counter()
        retrieved[q["question_id"]] = search_fn(q, i)
        lats.append((time.perf_counter() - tq) * 1000.0)
    total = time.perf_counter() - t0

    m = metrics_for(retrieved, data["qrels"], data["categories"])
    m.update(
        {
            "engine": "benodb_hybrid" if hybrid else engine_name,
            "mode": "hybrid_rrf" if hybrid else f"dense_{index_type}",
            "build_s": build_s,
            "qps": len(queries) / total if total > 0 else 0.0,
            "p50_ms": float(np.percentile(lats, 50)),
            "p99_ms": float(np.percentile(lats, 99)),
            "index_bytes": _dir_bytes(tmpdir),
        }
    )
    return m


# --------------------------------------------------------------------------- #
# Engine-native hybrid (RRF) lanes
# --------------------------------------------------------------------------- #
def run_hybrid_weaviate(data: Dict[str, Any], k: int) -> Dict[str, Any]:
    """Weaviate native hybrid: BM25 + dense fused with RANKED fusion (RRF).

    The only engine in this deployment whose native RRF accepts a
    precomputed query vector: `collection.query.hybrid(query, vector,
    fusion_type=HybridFusion.RANKED)`. OpenSearch 2.19.1 here exposes
    neither the `rank` query nor the `phase_results_processor` pipeline,
    and LanceDB 0.42.1's hybrid builder requires a table-configured
    embedding function to vectorize the text query (its
    `RRFReranker.merge_results` is a dedup-concat, not RRF scoring).
    """
    import weaviate
    from weaviate.classes.config import Configure, DataType, Property
    from weaviate.classes.query import HybridFusion

    client = weaviate.connect_to_local(host="weaviate", port=8080, grpc_port=50051)
    try:
        name = "erag_hybrid"
        if client.collections.exists(name):
            client.collections.delete(name)
        t0 = time.perf_counter()
        col = client.collections.create(
            name=name,
            properties=[
                Property(name="doc_id", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="text", data_type=DataType.TEXT, skip_vectorization=True),
            ],
            vector_config=Configure.Vectors.self_provided(),
        )
        docs = data["docs"]
        emb = data["doc_emb"]
        corpus = data["corpus_dir"]
        n = len(docs)
        with col.batch.fixed_size(batch_size=512) as batch:
            for i, d in enumerate(docs):
                with open(os.path.join(corpus, d["rel_path"]), "r", errors="ignore") as fh:
                    text = fh.read()
                batch.add_object(
                    properties={"doc_id": d["doc_id"], "text": text},
                    vector=np.asarray(emb[i], dtype=np.float32).tolist(),
                )
                if (i + 1) % 50000 == 0:
                    print(f"  weaviate_hybrid ingest {i + 1}/{n}", flush=True)
        build_s = time.perf_counter() - t0

        queries = data["questions"]
        qvecs = data["query_emb"]

        def search_fn(q: Dict[str, Any], i: int) -> List[str]:
            res = col.query.hybrid(
                query=q["question"],
                vector=qvecs[i].tolist(),
                alpha=0.5,
                fusion_type=HybridFusion.RANKED,
                limit=k,
                return_properties=["doc_id"],
            )
            return [o.properties["doc_id"] for o in res.objects]

        for i in range(min(5, len(queries))):
            search_fn(queries[i], i)

        retrieved: Dict[str, List[str]] = {}
        lats: List[float] = []
        t0 = time.perf_counter()
        for i, q in enumerate(queries):
            tq = time.perf_counter()
            retrieved[q["question_id"]] = search_fn(q, i)
            lats.append((time.perf_counter() - tq) * 1000.0)
        total = time.perf_counter() - t0

        m = metrics_for(retrieved, data["qrels"], data["categories"])
        m.update(
            {
                "engine": "weaviate_hybrid",
                "mode": "bm25+dense RANKED fusion (RRF), alpha=0.5",
                "build_s": build_s,
                "qps": len(queries) / total if total > 0 else 0.0,
                "p50_ms": float(np.percentile(lats, 50)),
                "p99_ms": float(np.percentile(lats, 99)),
                "index_bytes": 0,
            }
        )
        return m
    finally:
        try:
            client.collections.delete("erag_hybrid")
        except Exception:
            pass
        client.close()


# --------------------------------------------------------------------------- #
# Competitor adapters
# --------------------------------------------------------------------------- #
# Registry aliases: engines are named by their common name here while
# run_competitor.py registers some by their index variant (DuckDB's vss
# extension lane is `duckdb_vss`).
_ADAPTER_ALIASES = {"duckdb": "duckdb_vss", "faiss_ivfpq4": "faiss_ivfpq"}


def run_adapter(
    comp_mod, name: str, data: Dict[str, Any], k: int, ef_search: int
) -> Dict[str, Any]:
    adapters = comp_mod.vector_adapters()
    adapter = adapters.get(_ADAPTER_ALIASES.get(name, name))
    if adapter is None:
        return {"engine": name, "error": "unknown adapter"}
    if not adapter.available():
        return {"engine": name, "error": f"module {adapter.module} not installed"}

    # Materialize a writable copy of the corpus matrix. `doc_emb` is a
    # read-only memmap of the mounted dataset, and the faiss adapters
    # normalize in place (`faiss.normalize_L2`) — an in-place write to
    # read-only mmap'd pages is the SIGSEGV that killed both faiss lanes.
    train = np.array(data["doc_emb"], dtype=np.float32)
    params = {
        "metric": "cosine",
        "m": 32,
        "ef_construction": 200,
        "ef_search": ef_search,
        "nlist": 1024,
        "nprobe": max(1, ef_search // 10),
        "k": k,
    }
    # faiss's 4-bit lane is product quantization with 4-bit codes.
    if name == "faiss_ivfpq4":
        params["pq_nbits"] = 4
    tmpdir = tempfile.mkdtemp(prefix=f"erag_{name}_")
    t0 = time.perf_counter()
    try:
        handle = adapter.build(
            train, params, {"path": tmpdir, "dataset": "enterpriserag"}
        )
    except Exception as exc:
        return {"engine": name, "error": f"build failed: {exc}"}
    build_s = time.perf_counter() - t0

    queries = data["query_emb"]
    doc_ids = data["doc_ids"]
    t0 = time.perf_counter()
    try:
        ids = adapter.search(handle, queries, k, ef_search, "cosine")
    except Exception as exc:
        return {"engine": name, "error": f"search failed: {exc}", "build_s": build_s}
    total = time.perf_counter() - t0
    ids = np.asarray(ids)

    retrieved: Dict[str, List[str]] = {}
    qids = [q["question_id"] for q in data["questions"]]
    if ids.ndim == 2 and ids.shape[0] == len(qids):
        for i, qid in enumerate(qids):
            retrieved[qid] = [
                doc_ids[int(r)] for r in ids[i] if 0 <= int(r) < len(doc_ids)
            ]
    else:
        return {
            "engine": name,
            "error": f"unexpected search result shape {ids.shape}",
            "build_s": build_s,
        }

    m = metrics_for(retrieved, data["qrels"], data["categories"])
    try:
        index_bytes = adapter.index_bytes(handle)
    except Exception:
        index_bytes = _dir_bytes(tmpdir)
    m.update(
        {
            "engine": name,
            "mode": adapter.index_family or adapter.name,
            "build_s": build_s,
            "qps": len(qids) / total if total > 0 else 0.0,
            "index_bytes": int(index_bytes),
        }
    )
    return m


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_report(
    results: List[Dict[str, Any]], out_dir: str, args: argparse.Namespace
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    json_path = os.path.join(out_dir, f"enterpriserag_{stamp}.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "benchmark": "enterpriserag-bench",
                "protocol": "doc-level bge-large-en-v1.5, cosine, LLM-free",
                "k": args.k,
                "ef_search": args.ef_search,
                "engines": args.engines,
                "results": results,
            },
            f,
            indent=2,
        )

    md_path = os.path.join(out_dir, f"enterpriserag_{stamp}.md")
    with open(md_path, "w") as f:
        f.write("# EnterpriseRAG-Bench Retrieval (LLM-free)\n\n")
        f.write(
            f"Doc-level bge-large-en-v1.5 (cosine), k={args.k}, "
            f"ef_search={args.ef_search}, 470 gold questions.\n\n"
        )
        f.write(
            "| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |\n"
            "|---|---|---|---|---|---|---|---|\n"
        )
        for r in results:
            if "error" in r:
                f.write(f"| {r['engine']} | - | - | - | - | - | - | {r['error']} |\n")
                continue
            f.write(
                f"| {r['engine']} | {r.get('mode','')} "
                f"| {r['recall@5']:.4f} | {r['recall@10']:.4f} | {r['mrr@10']:.4f} "
                f"| {r['qps']:.1f} | {r['build_s']:.1f} "
                f"| {r.get('index_bytes',0)/1e6:.1f} |\n"
            )
        f.write("\n## Recall@10 by question category\n\n")
        cats = sorted(
            {
                c
                for r in results
                if "recall@10_by_category" in r
                for c in r["recall@10_by_category"]
            }
        )
        f.write("| Engine | " + " | ".join(cats) + " |\n")
        f.write("|---" * (len(cats) + 1) + "|\n")
        for r in results:
            if "recall@10_by_category" not in r:
                continue
            row = [r["engine"]] + [
                f"{r['recall@10_by_category'].get(c, float('nan')):.3f}" for c in cats
            ]
            f.write("| " + " | ".join(row) + " |\n")
    print(f"wrote {json_path}\nwrote {md_path}", flush=True)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=default_data_dir())
    ap.add_argument(
        "--engines",
        default=(
            "benodb,benodb_hybrid,faiss,hnswlib,lancedb,duckdb,infino,"
            "pgvector,qdrant,weaviate,milvus,opensearch,diskann"
        ),
    )
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ef-search", type=int, default=100)
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--ram-gb", type=float, default=16.0)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    comp_mod = _load_competitor_module()
    # Thread caps only. The Docker cgroup enforces the physical memory bound;
    # RLIMIT_AS is a *virtual address* cap, and it aborted VA-reserving
    # engines before real memory was at risk (infino failed a 1 GB allocation
    # with the 16 GB RLIMIT_AS set by the default envelope).
    comp_mod.apply_envelope(args.cores, 0)

    data = load_data(args.data_dir)
    print(
        f"corpus={len(data['docs'])} dim={data['doc_emb'].shape[1]} "
        f"queries={len(data['questions'])} gold={len(data['qrels'])}",
        flush=True,
    )

    results: List[Dict[str, Any]] = []
    for name in [e.strip() for e in args.engines.split(",") if e.strip()]:
        print(f"=== {name} ===", flush=True)
        t0 = time.perf_counter()
        try:
            if name == "benodb":
                r = run_benodb(data, args.k, args.ef_search, hybrid=False)
            elif name == "benodb_hybrid":
                r = run_benodb(data, args.k, args.ef_search, hybrid=True)
            elif name == "weaviate_hybrid":
                r = run_hybrid_weaviate(data, args.k)
            elif name in ("benodb_sq8", "benodb_tq8", "benodb_tq4"):
                idx = {
                    "benodb_sq8": "hnsw_sq8",
                    "benodb_tq8": "hnsw_tq8",
                    "benodb_tq4": "hnsw_tq4",
                }[name]
                r = run_benodb(
                    data, args.k, args.ef_search, hybrid=False, index_type=idx, engine_name=name
                )
            else:
                r = run_adapter(comp_mod, name, data, args.k, args.ef_search)
        except Exception as exc:
            r = {"engine": name, "error": str(exc)}
        r["wall_s"] = time.perf_counter() - t0
        results.append(r)
        print(
            json.dumps(
                {k2: v for k2, v in r.items() if k2 != "recall@10_by_category"},
                indent=2,
            ),
            flush=True,
        )

    write_report(results, args.out, args)


if __name__ == "__main__":
    main()
