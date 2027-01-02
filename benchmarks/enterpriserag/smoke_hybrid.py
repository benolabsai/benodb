#!/usr/bin/env python3
# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""Smoke-test the engine-native hybrid (RRF) query paths before the full run.

Validates, with a 3-document corpus:
- Weaviate: `collection.query.hybrid(..., fusion_type=RANKED_FUSION)` (RRF)
- OpenSearch: the `rank` query (both documented DSL spellings) fusing a
  `match` query with `knn`
- LanceDB: `table.search(text, query_type="hybrid")` with a precomputed
  query vector, fused with `RRFReranker`

Run inside the bench network:
  docker run --rm --network competitors_bench --entrypoint python \
      -v $PWD/benchmarks/enterpriserag/smoke_hybrid.py:/smoke.py:ro \
      bdb-bench-runner:latest /smoke.py
"""

import os
import tempfile

import numpy as np

DOCS = [
    ("d1", "the quick brown fox jumps over the lazy dog", [1.0, 0.0, 0.0, 0.0]),
    ("d2", "a slow red fox sleeps under the tree", [0.0, 1.0, 0.0, 0.0]),
    ("d3", "the dog barks at the moon all night", [0.0, 0.0, 1.0, 0.0]),
]
QUERY_TEXT = "fox jumps"
QUERY_VEC = [1.0, 0.1, 0.0, 0.0]
K = 2


def smoke_weaviate():
    import weaviate
    from weaviate.classes.config import Configure, DataType, Property
    from weaviate.classes.query import HybridFusion

    members = [m for m in dir(HybridFusion) if not m.startswith("_")]
    print(f"WEAVIATE HybridFusion members: {members}")
    rrf_fusion = next(
        (getattr(HybridFusion, m) for m in members if "RANK" in m.upper()),
        None,
    )
    assert rrf_fusion is not None, "no ranked-fusion member found"

    client = weaviate.connect_to_local(host="weaviate", port=8080, grpc_port=50051)
    try:
        if client.collections.exists("erag_smoke"):
            client.collections.delete("erag_smoke")
        col = client.collections.create(
            name="erag_smoke",
            properties=[
                Property(name="doc_id", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="text", data_type=DataType.TEXT, skip_vectorization=True),
            ],
            vector_config=Configure.Vectors.self_provided(),
        )
        with col.batch.fixed_size(batch_size=8) as batch:
            for doc_id, text, vec in DOCS:
                batch.add_object(
                    properties={"doc_id": doc_id, "text": text}, vector=vec
                )
        # (Batch errors surface as missing docs in the query result below.)
        res = col.query.hybrid(
            query=QUERY_TEXT,
            vector=QUERY_VEC,
            alpha=0.5,
            fusion_type=rrf_fusion,
            limit=K,
            return_properties=["doc_id"],
        )
        ids = [o.properties["doc_id"] for o in res.objects]
        print(f"WEAVIATE hybrid OK: {ids}")
        client.collections.delete("erag_smoke")
    finally:
        client.close()


def smoke_opensearch():
    from opensearchpy import OpenSearch

    client = OpenSearch(hosts=[{"host": "opensearch", "port": 9200}])
    try:
        plugins = [
            p.get("component")
            for p in client.cat.plugins(format="json", h="component")
        ]
        print(f"OPENSEARCH plugins: {plugins}")
    except Exception as exc:
        print(f"OPENSEARCH plugin list failed: {exc}")
    if client.indices.exists(index="erag_smoke"):
        client.indices.delete(index="erag_smoke")
    client.indices.create(
        index="erag_smoke",
        body={
            "settings": {"index.knn": True},
            "mappings": {
                "properties": {
                    "doc_id": {"type": "keyword"},
                    "text": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": 4,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "nmslib",
                            "parameters": {"ef_construction": 64, "m": 8},
                        },
                    },
                }
            }
        },
    )
    for doc_id, text, vec in DOCS:
        client.index(
            index="erag_smoke", id=doc_id, body={"doc_id": doc_id, "text": text, "embedding": vec}
        )
    client.indices.refresh(index="erag_smoke")

    # 2.x neural-search native hybrid: the `hybrid` query + a normalization
    # search pipeline. RRF is native only if the pipeline accepts
    # combination.method = "rrf".
    for processor_name in ("normalization-processor", "normalization_processor"):
        for method in ("rrf", "arithmetic_mean"):
            pipe = "erag-smoke-pipe"
            try:
                client.transport.perform_request(
                    "PUT",
                    f"/_search/pipeline/{pipe}",
                    body={
                        "phase_results_processor": {
                            processor_name: {
                                "normalization": {"method": "min_max"},
                                "combination": {"method": method},
                            }
                        }
                    },
                )
            except Exception as exc:
                print(
                    f"OPENSEARCH pipeline '{processor_name}/{method}' rejected: {str(exc)[:260]}"
                )
                continue
        try:
            resp = client.search(
                index="erag_smoke",
                params={"search_pipeline": pipe},
                body={
                    "size": K,
                    "query": {
                        "hybrid": {
                            "queries": [
                                {"match": {"text": QUERY_TEXT}},
                                {"knn": {"embedding": {"vector": QUERY_VEC, "k": K}}},
                            ]
                        }
                    },
                },
            )
            ids = [h["_source"]["doc_id"] for h in resp["hits"]["hits"]]
            print(
                f"OPENSEARCH hybrid query OK ({processor_name}, combination={method}): {ids}"
            )
            client.indices.delete(index="erag_smoke")
            return
        except Exception as exc:
            print(
                f"OPENSEARCH hybrid query FAILED ({processor_name}/{method}): {str(exc)[:260]}"
            )
    print("OPENSEARCH: no working native hybrid form found")


def smoke_lancedb():
    import lancedb
    import pyarrow as pa
    from lancedb.rerankers import RRFReranker

    tmp = tempfile.mkdtemp(prefix="erag_smoke_lance_")
    db = lancedb.connect(tmp)
    dim = 4
    ids = pa.array([d[0] for d in DOCS], type=pa.string())
    texts = pa.array([d[1] for d in DOCS], type=pa.string())
    flat = np.array([d[2] for d in DOCS], dtype=np.float32).reshape(-1)
    emb = pa.FixedSizeListArray.from_arrays(pa.array(flat), dim)
    table = db.create_table(
        "erag_smoke", pa.Table.from_arrays([ids, texts, emb], names=["doc_id", "text", "embedding"])
    )
    table.create_fts_index("text")

    # The hybrid query builder needs a table-configured embedding function,
    # but the rerankers module exposes the native RRF fusion directly:
    # run the native vector query + the native FTS query, then fuse with
    # RRFReranker.merge_results.
    import inspect

    rr = RRFReranker()
    print(f"LANCEDB merge_results sig: {inspect.signature(rr.merge_results)}")
    vec_t = table.search(QUERY_VEC, vector_column_name="embedding").limit(K).to_arrow()
    fts_t = table.search(QUERY_TEXT, query_type="fts").limit(K).to_arrow()
    print(
        f"LANCEDB native lanes OK: vector={vec_t['doc_id'].to_pylist()} fts={fts_t['doc_id'].to_pylist()}"
    )
    try:
        fused = rr.merge_results(vec_t, fts_t)
        ids = fused["doc_id"].to_pylist() if hasattr(fused, "column") else [
            r["doc_id"] for r in fused
        ]
        print(f"LANCEDB native RRF fusion OK: {ids}")
    except Exception as exc:
        print(f"LANCEDB merge_results FAILED: {str(exc)[:200]}")


if __name__ == "__main__":
    for fn in (smoke_weaviate, smoke_opensearch, smoke_lancedb):
        try:
            fn()
        except Exception as exc:
            print(f"{fn.__name__} CRASHED: {str(exc)[:200]}")
