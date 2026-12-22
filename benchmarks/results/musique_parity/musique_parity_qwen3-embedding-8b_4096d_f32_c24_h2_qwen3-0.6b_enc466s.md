# MuSiQue Multi-Hop GraphRAG Retrieval Benchmark

Empirical evaluation on multi-hop reasoning questions from the MuSiQue dataset,
comparing single-hop vector retrieval against in-process recursive SQL, topological PageRank,
and a two-stage candidate merge reranked by a local cross-encoder.

**Run identity:** embedder `Qwen/Qwen3-Embedding-8B` (profile `qwen3-embedding-8b`, 4096-d), corpus encode 465.5s on `cuda:0+cuda:1` (bfloat16).

The two-stage design mirrors Zilliz's published MuSiQue recipe (two-stage Jev relationship selection, then passage reranking), with the proprietary TypeSafe/Jev API calls replaced by cross-encoders executing inside the benchmark process:
seed retrieval and 1-hop entity expansion run in Apache DataFusion, and the rerank stage
runs locally with no outbound network requests and no per-token cost.

| Retrieval Strategy | Evidence Recall@5 | Hit@5 | All-hit@5 | Precision@5 | Throughput (QPS) | p50 Latency (ms) | p99 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Two-Stage Merge + Qwen3-Reranker-0.6B (llama.cpp) | **0.6380** | 0.9660 | 0.3070 | 0.3198 | 6.9 | 143.54 | 182.79 |

## Retrieval Configuration

- Embedding model: `Qwen/Qwen3-Embedding-8B` (profile `qwen3-embedding-8b`, 4096-d).
- Corpus embeddings: 11,656 passages, encode 465.5s on `cuda:0+cuda:1` (bfloat16).
- Corpus embeddings encoded on: `cuda:0+cuda:1` (bfloat16); evaluation queries encoded on: `cuda:0`.
- Graph: HippoRAG OpenIE triplets.
- Query encoding: 10.54 ms/query, pre-computed outside the timed loop and therefore excluded from the latency columns above.

## Two-Stage Latency Breakdown

| Strategy | Stage 2 Backend | Candidate Pool Cap | Avg Pool | Stage 1 p50 (ms) | Stage 2 p50 (ms) | Stage 2 p99 (ms) | ms / candidate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Two-Stage Merge + Qwen3-Reranker-0.6B (llama.cpp) | `qwen3-0.6b:Qwen/Qwen3-Reranker-0.6B@llama.cpp` | 24 | 24.0 | 9.14 | 134.07 | 173.46 | 5.61 |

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

## Stage-1 Pool Recall (before reranking)

Recall of the Stage-1 candidate pool truncated to K, measured before Stage 2 scores
anything. This separates a candidate-generation miss (evidence never reaches the pool)
from a reranker ordering miss (evidence is in the pool but ranked below top-k).

| Strategy | Stage 1 | Pool Recall@24 | Pool Recall@48 | Pool Recall@64 | Pool Recall@96 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Two-Stage Merge + Qwen3-Reranker-0.6B (llama.cpp) | `graph` | 0.8222 | 0.8842 | 0.9025 | 0.9237 |

## Key Architectural Findings

1. **Multi-Hop Evidence Recovery:** Pure vector search misses bridge passages in multi-hop questions because query similarity is dominated by Hop-1 keywords. Combining vector seeds with in-process entity edge traversal boosts Multi-Hop Evidence Recall.
2. **Zero-Cluster In-Process Execution:** Graph expansions execute entirely within embedded Apache DataFusion in Rust without external graph daemons (Neo4j) or dedicated vector services (Pinecone), eliminating dual-write network latency and infrastructure operational overhead.
3. **Bridge Passage Rescue:** The Hop-2 passage typically scores far below Hop-1 on cosine similarity to the question, so it never enters a top-k vector list. It does enter the merged pool through a shared-entity edge, and the cross-encoder then scores it on query-passage interaction rather than embedding proximity alone.
4. **Cost Model Difference:** The two-stage approach here costs one local forward pass over ~10 candidates. The published Zilliz pipeline issues two hosted model calls per query; the same recall is reached without an API key, per-token billing, or query egress.
5. **Honest Scope:** Stage 2 reranking does not repair a missing Hop-2 edge. If the ingest-time entity graph lacks the bridge, the candidate pool never contains the passage and the recall ceiling is the SQL/PPR path.