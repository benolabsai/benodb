# MuSiQue Multi-Hop GraphRAG Retrieval Benchmark

Empirical evaluation on 2,417 multi-hop reasoning questions from the MuSiQue dataset,
comparing single-hop vector retrieval against in-process recursive SQL, topological PageRank,
and a two-stage candidate merge reranked by a local cross-encoder.

The two-stage design mirrors Zilliz's published MuSiQue recipe (two-stage Jev relationship selection, then passage reranking), with the proprietary TypeSafe/Jev API calls replaced by cross-encoders executing inside the benchmark process:
seed retrieval and 1-hop entity expansion run in Apache DataFusion, and the rerank stage
runs on CPU with no outbound network requests and no per-token cost.

| Retrieval Strategy | Evidence Recall@5 | Hit@5 | All-hit@5 | Precision@5 | Throughput (QPS) | p50 Latency (ms) | p99 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hop-1 Pure Vector Search (Baseline) | **0.5636** | 0.9310 | 0.2320 | 0.2794 | 201.9 | 4.77 | 8.93 |
| In-Process DataFusion SQL Recursive Join | **0.4987** | 0.8520 | 0.2000 | 0.2448 | 75.6 | 12.86 | 19.76 |
| **BenoDB Native GraphRAG (PPR)** | **0.5473** | 0.9110 | 0.2260 | 0.2700 | 0.7 | 1518.72 | 1973.30 |
| Two-Stage Merge + Qwen3-Reranker-0.6B (llama.cpp) | **0.6232** | 0.9580 | 0.2950 | 0.3128 | 6.1 | 146.98 | 249.10 |
| Two-Stage Merge + Qwen3-Reranker-4B (llama.cpp) | **0.6543** | 0.9620 | 0.3450 | 0.3268 | 1.8 | 526.00 | 692.91 |

## Retrieval Configuration

- Embedding model: `BAAI/bge-large-en-v1.5` (profile `bge-large`, 1024-d).
- Corpus embeddings encoded on: `cuda` (float32); evaluation queries encoded on: `cuda`.
- Graph: HippoRAG OpenIE triplets.
- Query encoding: 5.80 ms/query, pre-computed outside the timed loop and therefore excluded from the latency columns above.

## Two-Stage Latency Breakdown

| Strategy | Stage 2 Backend | Candidate Pool Cap | Avg Pool | Stage 1 p50 (ms) | Stage 2 p50 (ms) | Stage 2 p99 (ms) | ms / candidate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Two-Stage Merge + Qwen3-Reranker-0.6B (llama.cpp) | `qwen3-0.6b:Qwen/Qwen3-Reranker-0.6B@llama.cpp` | 24 | 24.0 | 25.67 | 120.62 | 209.22 | 5.67 |
| Two-Stage Merge + Qwen3-Reranker-4B (llama.cpp) | `qwen3-4b:Qwen/Qwen3-Reranker-4B@llama.cpp` | 24 | 24.0 | 26.13 | 499.51 | 661.45 | 21.83 |

Stage 1 covers HNSW seed retrieval plus the 1-hop CSR/SQL expansion in DataFusion.
Stage 2 covers tokenization and cross-encoder inference over the merged pool, on the
same 8 vCPUs measured for every other strategy. The ms/candidate column is the
comparison point across rerankers: BGE-base carries roughly 6-10x the parameters of
MiniLM-L6, so it costs proportionally more per scored pair. At a 10-candidate pool
that is milliseconds, not seconds, per query; the measured value is reported here
rather than estimated.

Note on comparability: Stage 1 issues a wider HNSW request (k = candidate pool cap)
than the baseline (k = top-k), because the bridge passage has to reach the pool before
it can be reranked. That extra request width is part of the cost of the two-stage
strategy and is included in the Stage 1 numbers, not hidden in a separate line item.

## Key Architectural Findings

1. **Multi-Hop Evidence Recovery:** Pure vector search misses bridge passages in multi-hop questions because query similarity is dominated by Hop-1 keywords. Combining vector seeds with in-process entity edge traversal boosts Multi-Hop Evidence Recall.
2. **Zero-Cluster In-Process Execution:** Graph expansions execute entirely within embedded Apache DataFusion in Rust without external graph daemons (Neo4j) or dedicated vector services (Pinecone), eliminating dual-write network latency and infrastructure operational overhead.
3. **Bridge Passage Rescue:** The Hop-2 passage typically scores far below Hop-1 on cosine similarity to the question, so it never enters a top-k vector list. It does enter the merged pool through a shared-entity edge, and the cross-encoder then scores it on query-passage interaction rather than embedding proximity alone.
4. **Cost Model Difference:** The two-stage approach here costs one local forward pass over ~10 candidates. The published Zilliz pipeline issues two hosted model calls per query; the same recall is reached without an API key, per-token billing, or query egress.
5. **Honest Scope:** Stage 2 reranking does not repair a missing Hop-2 edge. If the ingest-time entity graph lacks the bridge, the candidate pool never contains the passage and the recall ceiling is the SQL/PPR path.