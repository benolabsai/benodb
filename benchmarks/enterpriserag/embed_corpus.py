#!/usr/bin/env python3
# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""Embed the EnterpriseRAG-Bench corpus and questions with BAAI/bge-large-en-v1.5.

Doc-level protocol (LLM-free retrieval axis):
- one embedding per document; ``doc_id`` is the ``dsid_<hex>`` filename prefix,
  ``source_type`` is the top-level corpus directory (slack, gmail, ...);
- texts are truncated to the model's 512-token context;
- embeddings are L2-normalized, so inner product == cosine;
- queries carry the BGE retrieval instruction prefix.

Outputs (under ``embeddings_bge_large/`` next to the dataset):
- ``docs.jsonl``       one line per document, corpus order;
- ``doc_emb.f32.npy``  (N, 1024) float32; row i matches docs.jsonl line i;
- ``questions.jsonl``  question metadata in file order;
- ``query_emb.f32.npy`` (Q, 1024) float32 matching questions.jsonl order.

Run with a Python that has sentence-transformers + CUDA torch, e.g.:
  /home/ralbright/projects/benolabs/.venv/bin/python benchmarks/enterpriserag/embed_corpus.py
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CORPUS = "/home/ralbright/data/datasets/enterpriserag/corpus"
QUESTIONS = "/home/ralbright/data/datasets/enterpriserag/questions.jsonl"
OUT = "/home/ralbright/data/datasets/enterpriserag/embeddings_bge_large"
MODEL = "BAAI/bge-large-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH = 256


def load_model():
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(MODEL, model_kwargs={"torch_dtype": "float16"})
    except TypeError:
        return SentenceTransformer(MODEL)


def read_batch(paths, i, j):
    texts = []
    for p in paths[i:j]:
        with open(p, "r", errors="ignore") as fh:
            texts.append(fh.read())
    return texts


def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    paths = []
    for root, _, files in os.walk(CORPUS):
        for fn in files:
            paths.append(os.path.join(root, fn))
    paths.sort()
    print(f"docs: {len(paths)}", flush=True)

    with open(os.path.join(OUT, "docs.jsonl"), "w") as f:
        for p in paths:
            doc_id = os.path.basename(p).split("__", 1)[0]
            rel = os.path.relpath(p, CORPUS)
            source_type = rel.split(os.sep, 1)[0]
            f.write(
                json.dumps({"doc_id": doc_id, "source_type": source_type, "rel_path": rel})
                + "\n"
            )

    model = load_model()
    model.max_seq_length = 512
    dim = model.get_sentence_embedding_dimension()

    emb = np.zeros((len(paths), dim), dtype=np.float32)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        i = 0
        fut = pool.submit(read_batch, paths, 0, min(BATCH, len(paths)))
        while i < len(paths):
            texts = fut.result()
            j = i + len(texts)
            if j < len(paths):
                fut = pool.submit(read_batch, paths, j, min(j + BATCH, len(paths)))
            v = model.encode(
                texts,
                batch_size=len(texts),
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            emb[i:j] = np.asarray(v, dtype=np.float32)
            i = j
            if (i // BATCH) % 100 == 0:
                rate = i / max(time.time() - t0, 1e-9)
                print(f"embedded {i}/{len(paths)} ({rate:.0f}/s)", flush=True)
    np.save(os.path.join(OUT, "doc_emb.f32.npy"), emb)
    print(f"corpus done in {time.time() - t0:.0f}s", flush=True)

    qrows = [json.loads(line) for line in open(QUESTIONS)]
    qtexts = [QUERY_PREFIX + r["question"] for r in qrows]
    qemb = model.encode(
        qtexts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    np.save(os.path.join(OUT, "query_emb.f32.npy"), np.asarray(qemb, dtype=np.float32))
    with open(os.path.join(OUT, "questions.jsonl"), "w") as f:
        for r in qrows:
            f.write(
                json.dumps(
                    {
                        k: r.get(k)
                        for k in (
                            "question_id",
                            "question_type",
                            "source_types",
                            "expected_doc_ids",
                            "question",
                        )
                    }
                )
                + "\n"
            )
    print(f"questions: {len(qrows)}", flush=True)


if __name__ == "__main__":
    main()
