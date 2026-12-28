# MuSiQue GraphRAG: Reported Results

Two tracks, measured on the same inputs Zilliz and HippoRAG publish: the
11,656-passage `musique_corpus.json`, the HippoRAG OpenIE graph (64,982
entities, 122,809 passage edges after hub pruning), and the identical
1,000-question manifest. Every row runs locally with no hosted API call, so
the cost per query is $0 on both tracks.

| Track | Embedder | Reranker | Question it answers |
| :--- | :--- | :--- | :--- |
| Parity | `BAAI/bge-large-en-v1.5` (1024-d, f32) | local cross-encoder or Qwen3-Reranker | Does the engine clear Zilliz Naive RAG (0.5803) on the same embedder? |
| Open-weights Pareto | `Qwen/Qwen3-Embedding-0.6B` (1024-d) / `-4B` (2560-d) | `Qwen/Qwen3-Reranker-0.6B` / `-4B` | How far does a fully local stack go at $0/query? |

Each run writes its own JSON and Markdown report under
`benchmarks/results/musique_parity/`, named by embedder, width, index mode,
Stage-1 generator, candidate pool, hop count, reranker, and corpus encode time,
so the tracks and the sweep axes cannot overwrite each other.

---

## Track 1: Parity (`BAAI/bge-large-en-v1.5`, 1024-d, f32)

Same 1,000-question manifest, same corpus, same graph. This is the
apples-to-apples column against Zilliz Naive RAG (0.5803) and the earlier
0.5943 headline.

| Strategy | Evidence R@5 | Hit@5 | All-hit@5 | p50 (ms) | Runtime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Hop-1 vector search | 0.5636 | 0.9310 | 0.2320 | 4.77 | HNSW f32, 8 vCPU |
| In-process DataFusion SQL recursive join | 0.4987 | 0.8520 | 0.2000 | 12.86 | 8 vCPU |
| BenoDB native GraphRAG (personalized PageRank) | 0.5473 | 0.9110 | 0.2260 | 1518.72 | 8 vCPU |
| Two-stage merge + BGE cross-encoder | 0.5943 | n/a | n/a | n/a | 8 vCPU |
| Two-stage merge + Qwen3-Reranker-0.6B | 0.6252 | 0.9600 | 0.2970 | 139.75 | 1 GPU, llama.cpp |
| Two-stage merge + Qwen3-Reranker-4B | **0.6554** | **0.9650** | **0.3450** | 522.96 | 1 GPU, llama.cpp |
| Two-stage merge + Qwen3-Reranker-4B | 0.6554 | 0.9650 | 0.3450 | 524.48 | 8 vCPU, llama.cpp |

Zilliz Naive RAG with the same embedder is 0.5803. The prior CPU-only reranker
run measured 0.6232 (0.6B) and 0.6543 (4B) at 146.98 ms and 526.00 ms; the
one-point difference on the 4B row is the llama.cpp build change (CUDA 12
server) on a 1,000-question sample, not a pipeline change.

---

## Track 2: Open-weights Pareto (local embedder + local reranker, $0/query)

Stage-1 is dense seeds plus 2-hop entity expansion into a 24-candidate pool
(unless a sweep row says otherwise); Stage 2 is the local Qwen3-Reranker.

| Embedder | Dim | Index | Reranker | Evidence R@5 | Hit@5 | All-hit@5 | Pool R@24 | Pool R@96 | p50 (ms) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-Embedding-0.6B` | 1024 | f32 | Qwen3-Reranker-0.6B | 0.6292 | 0.9580 | 0.3020 | 0.7756 | 0.8876 | 133.62 |
| `Qwen3-Embedding-0.6B` | 1024 | f32 | Qwen3-Reranker-4B | 0.6604 | 0.9640 | 0.3460 | 0.7756 | 0.8876 | 528.32 |
| `Qwen3-Embedding-4B` | 2560 | f32 | Qwen3-Reranker-0.6B | 0.6362 | 0.9640 | 0.3060 | 0.8027 | 0.9199 | 151.51 |
| `Qwen3-Embedding-4B` | 2560 | f32 | Qwen3-Reranker-4B | **0.6717** | **0.9740** | **0.3620** | 0.8027 | 0.9199 | 540.91 |
| `Qwen3-Embedding-4B` | 2560 | tq8 | Qwen3-Reranker-4B | **0.6721** | **0.9740** | 0.3610 | 0.8030 | 0.9202 | 538.39 |
| `Qwen3-Embedding-4B` (MRL) | 1024 | f32 | Qwen3-Reranker-4B | 0.6683 | 0.9740 | 0.3540 | 0.7902 | 0.9117 | 561.26 |
| `Qwen3-Embedding-8B` (int8) | 4096 | f32 | Qwen3-Reranker-0.6B | 0.6430 | 0.9650 | 0.3170 | 0.8247 | 0.9277 | 150.64 |
| `Qwen3-Embedding-8B` (int8) | 4096 | f32 | Qwen3-Reranker-4B | **0.6815** | **0.9770** | **0.3720** | 0.8247 | 0.9277 | 536.68 |
| `Qwen3-Embedding-8B` (bf16, 2-GPU shard) | 4096 | f32 | Qwen3-Reranker-0.6B | 0.6380 | 0.9660 | 0.3070 | 0.8222 | 0.9237 | 143.54 |
| `Qwen3-Embedding-8B` (bf16, 2-GPU shard) | 4096 | f32 | Qwen3-Reranker-4B | 0.6775 | 0.9760 | 0.3660 | 0.8222 | 0.9237 | 543.85 |
| `NV-Embed-v2` (bf16, 2-GPU shard) | 4096 | f32 | Qwen3-Reranker-0.6B | 0.6604 | 0.9730 | 0.3340 | 0.8672 | 0.9458 | 149.87 |
| `NV-Embed-v2` (bf16, 2-GPU shard) | 4096 | f32 | Qwen3-Reranker-4B | **0.7017** | **0.9830** | **0.3920** | 0.8672 | 0.9458 | 532.16 |

The 0.6B embedder is the same 1024-d width as `bge-large`, so its index
footprint is identical (47.7 MB raw matrix) and the +0.005 to +0.010 recall
delta isolates embedder quality. The 4B embedder carries a 119.4 MB raw matrix
at 2560-d and lifts Stage-1 pool recall by 2.3 points at K=24. The 8B embedder
needs int8 on a single 16 GiB card (bf16 weights are 15.2 GiB before
activations, and the harness refuses that load rather than OOMing) and lifts
Stage-1 pool recall by a further 2.2 points at K=24 to 0.8247.

The bf16 8B rows run with `--embed-multi-gpu`, which shards the model by layer
across both 16 GiB cards (20 layers on `cuda:0`, 16 on `cuda:1`). On the same
manifest bf16 lands 0.4 points below int8 with the 4B reranker (0.6775 versus
0.6815) and 0.5 points below with the 0.6B reranker (0.6380 versus 0.6430),
with Pool R@24 0.8222 versus 0.8247. That is inside the sampling noise of
1,000 questions, so int8 is the practical 16 GiB choice: it fits one card,
encodes at 26.4 passages/s against 25.0 for the sharded bf16 (440 s versus
466 s), and answers a query at 9.01 ms of query encoding against 10.54 ms.

`NV-Embed-v2` (7.2B parameters, 4096-d) leads every Stage-1 metric: Pool R@24
0.8672 and Pool R@96 0.9458, and 0.7017 with the 4B reranker at a 24-candidate
pool. Widening its pool to 48 candidates drops the reranked score to 0.6943 at
twice the latency, so the extra candidates dilute the reranker instead of
helping it. It needs the same
`--embed-multi-gpu` sharding (latent attention plus layers 0-16 on `cuda:0`,
layers 17-31 on `cuda:1`) and a transformers 4.46 environment, because its
remote code uses the 4.x Mistral attention and cache APIs. Corpus encode is
859 s (13.6 passages/s) and query encode is 42.98 ms at a batch of 4; a batch
of 32 exhausts a 16 GiB card during the latent-attention reshape, so
`--query-batch-size 4` is required. The model is CC-BY-NC-4.0 (non-commercial),
so the Apache-2.0 Qwen3 rows remain the commercial-friendly frontier.

At a 48-candidate pool the 4B embedder plus 4B reranker reaches **0.6811**
(Hit@5 0.9780, All-hit@5 0.3670) at 1,066.26 ms p50; the 8B embedder reaches
**0.6815** (Hit@5 0.9770, All-hit@5 0.3720) at 536.68 ms with the standard
24-candidate pool. Widening the 8B pool to 48 candidates adds 0.0001 (0.6816)
for twice the latency, so the 8B embedder saturates the pool benefit at 24.
All rows are in the sweep table below.

### Stage-1 pool recall (before reranking)

Pool recall is the fraction of supporting passages present in the Stage-1
candidate pool, measured before Stage 2 scores anything. It separates a
candidate-generation miss from a reranker ordering miss.

| Embedder | Dim | Pool R@24 | Pool R@48 | Pool R@64 | Pool R@96 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bge-large-en-v1.5` | 1024 | 0.7797 | 0.8511 | 0.8742 | 0.8945 |
| `Qwen3-Embedding-0.6B` | 1024 | 0.7756 | 0.8444 | 0.8651 | 0.8876 |
| `Qwen3-Embedding-4B` | 2560 | 0.8027 | 0.8782 | 0.8993 | 0.9199 |
| `Qwen3-Embedding-8B` (int8) | 4096 | 0.8247 | 0.8856 | 0.9093 | 0.9277 |
| `NV-Embed-v2` (bf16) | 4096 | 0.8672 | 0.9179 | 0.9306 | 0.9458 |

### Stage-1 and index sweep (`Qwen3-Embedding-4B`, reranker noted per row)

| Change from baseline | Reranker | Evidence R@5 | p50 (ms) | Pool R@24 | Pool R@48 | Pool R@96 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| baseline: graph, c24, h2, f32 | 0.6B | 0.6362 | 151.51 | 0.8027 | 0.8782 | 0.9199 |
| candidates 48 | 0.6B | 0.6405 | 271.73 | 0.8027 | 0.8782 | 0.9199 |
| candidates 64 | 0.6B | 0.6375 | 362.71 | 0.8027 | 0.8782 | 0.9199 |
| expand-hops 1 | 0.6B | 0.6357 | 140.32 | 0.8071 | 0.8833 | 0.9242 |
| hybrid RRF Stage 1, c24 | 0.6B | 0.6378 | 166.90 | 0.8107 | 0.8727 | 0.9223 |
| hybrid RRF Stage 1, c48 | 0.6B | 0.6358 | 295.52 | 0.8107 | 0.8727 | 0.9223 |
| tq8 index, c24 | 0.6B | 0.6367 | 137.17 | 0.8030 | 0.8785 | 0.9202 |
| baseline: graph, c24, h2, f32 | 4B | 0.6717 | 540.91 | 0.8027 | 0.8782 | 0.9199 |
| tq8 index, c24 | 4B | 0.6721 | 538.39 | 0.8030 | 0.8785 | 0.9202 |
| candidates 48 | 4B | **0.6811** | 1066.26 | 0.8027 | 0.8782 | 0.9199 |
| MRL 1024-d embedder (vs 2560-d) | 4B | 0.6683 | 561.26 | 0.7902 | 0.8682 | 0.9117 |
| PPR proposes, reranker disposes (pool 29.7) | 0.6B | 0.6343 | 495.77 | n/a | n/a | n/a |
| 8B embedder (int8), c24 | 0.6B | 0.6430 | 150.64 | 0.8247 | 0.8856 | 0.9277 |
| 8B embedder (int8), c24 | 4B | **0.6815** | 536.68 | 0.8247 | 0.8856 | 0.9277 |
| 8B embedder (int8), c48 | 4B | 0.6816 | 1070.40 | 0.8247 | 0.8856 | 0.9277 |
| NV-Embed-v2 (bf16, 2-GPU), c24 | 0.6B | 0.6604 | 149.87 | 0.8672 | 0.9179 | 0.9458 |
| NV-Embed-v2 (bf16, 2-GPU), c24 | 4B | **0.7017** | 532.16 | 0.8672 | 0.9179 | 0.9458 |
| NV-Embed-v2 (bf16, 2-GPU), c48 | 4B | 0.6943 | 1051.00 | 0.8672 | 0.9179 | 0.9458 |

The PPR-proposes arm scores below the graph-expansion Stage 1 (0.6343 versus 0.6362) and costs 323.94 ms of Stage 1 p50 against 6.80 ms, because the PageRank subgraph is materialized per query.

Index footprint at 2560-d: the f32 corpus directory is 239 MB (126 MB Parquet
data plus a 113 MB HNSW sidecar); the tq8 directory is 153 MB (126 MB Parquet
plus a 33.8 MB sidecar). Quantization shrinks the index sidecar 3.3 times and
moves Evidence R@5 by +0.0004, which is inside the sampling noise of 1,000
questions. At 4096-d the 8B embedder needs a 376 MB corpus directory (181 MB
Parquet plus a 195 MB HNSW sidecar) and a 191 MB raw vector matrix, which is
why the MRL and tq8 levers matter for this model. NV-Embed-v2 at 4096-d has
the same footprint: a 376 MB corpus directory, a 195 MB HNSW sidecar, and a
191 MB raw vector matrix.

---


## Latency: CPU-only and single-GPU rows

The Qwen3 rerankers run in a local llama-server process, so the GPU row and the
CPU row differ only in offload depth (`-ngl 99` versus `-ngl 0`).

| Reranker | Device | p50 (ms) | Stage-2 p50 (ms) | ms per scored candidate |
| :--- | :--- | :---: | :---: | :---: |
| Qwen3-Reranker-0.6B | 1 GPU (RTX 5070 Ti) | 139.75 | 133.84 | 5.70 |
| Qwen3-Reranker-0.6B | 8 vCPU (prior run) | 146.98 | 120.62 | 5.67 |
| Qwen3-Reranker-4B | 1 GPU (RTX 5070 Ti) | 522.96 | 517.58 | 21.81 |
| Qwen3-Reranker-4B | 8 vCPU | 524.48 | 519.05 | 21.89 |

The 4B row lands within 1.5 ms of itself on the two devices. At this pool size
the reranker is scheduling-bound: the server processes roughly two
(query, passage) pairs at a time and each pair is a short prefill, so the
per-candidate cost is 21.8 ms regardless of whether the weights sit in VRAM.
The GPU becomes the deciding factor only when the pool or the model grows.

For reference, the hosted Jev two-stage row measured 0.6404 at 592.91 ms p50
with per-token billing; the local 4B reranker on the open-weights embedder
reaches 0.6717 at 540.91 ms with no API call, and 0.6811 at 1,066.26 ms with a
48-candidate pool.

---

## Where the remaining gap is

The HippoRAG/Zilliz band near 0.73 is bought by an application-layer LLM that
selects relationships at query time. The local stack reaches 0.7017 on
NV-Embed-v2 at a 24-candidate pool (0.6815 on the Apache-2.0 Qwen3-Embedding-8B)
without it, and the pool-recall measurements show where the remaining 2.8
points live:

1. **Candidate generation:** 13.3 points of supporting evidence is absent from
   the 24-candidate pool on NV-Embed-v2 (Pool R@24 0.8672) and 5.4 points from
   a 96-candidate pool (Pool R@96 0.9458). On the 8B Qwen3 embedder the K=24
   shortfall is 17.5 points and on the 4B embedder it is 19.7 points; widening
   the 4B pool to 48 candidates adds 0.94 points with the 4B reranker at twice
   the latency.
2. **Reranker ordering:** at 24 candidates the NV-Embed-v2 pool holds 0.8672 of
   the evidence and top-5 returns 0.7017, so 16.6 points are lost to ordering.
   On the 8B Qwen3 embedder the ordering loss is 14.3 points. Ordering, not
   pool membership, is the binding constraint once the pool is past 24.
3. **Graph reach:** 5.4 points of evidence never reaches even a 96-candidate
   pool on NV-Embed-v2, which is the ingest-time graph limit rather than a
   reranker limit.

Entity-level Vector Graph RAG (four native Iceberg tables: passages, entities,
relations, mentions) is reported in
[`MUSIQUE_PARITY.md`](MUSIQUE_PARITY.md). Naive OpenIE triple traversal scores
0.2140; the entity-name seed is noisy and untyped edges flood hubs. That is the
same LLM relationship-selection gap seen from the entity side.

---

## Reproduce

```bash
# Parity track: bge-large + Qwen3-Reranker-4B, GPU, with Stage-1 pool recall
python3 benchmarks/run_musique_parity.py --mode f32 \
  --embed-model bge-large --embed-device cuda --reranker qwen3-4b \
  --qwen3-rerank-device cuda --no-baselines --pool-recall-ks 24,48,64,96 \
  --corpus-json benchmarks/musique_corpus.json \
  --triplets-json benchmarks/hippo_openie.json \
  --sample-manifest benchmarks/zilliz_manifest.json \
  --out-dir benchmarks/results/musique_parity

# Open-weights Pareto track: Qwen3-Embedding-4B + Qwen3-Reranker-4B
python3 benchmarks/run_musique_parity.py --mode f32 \
  --embed-model qwen3-embedding-4b --embed-device cuda:1 \
  --encode-batch-size 16 --reranker qwen3-4b --qwen3-rerank-device cuda \
  --no-baselines --pool-recall-ks 24,48,64,96 \
  --corpus-json benchmarks/musique_corpus.json \
  --triplets-json benchmarks/hippo_openie.json \
  --sample-manifest benchmarks/zilliz_manifest.json \
  --out-dir benchmarks/results/musique_parity

# Pareto table and scatter from the measured JSONs
python3 benchmarks/musique_pareto.py \
  --results-dir benchmarks/results/musique_parity \
  --md benchmarks/results/musique_parity/PARETO.md \
  --svg benchmarks/results/musique_parity/pareto.svg \
  --csv benchmarks/results/musique_parity/pareto.csv
```

The full sweep matrix (both tracks, the candidate/hop/hybrid/tq8 axes, and the
CPU reranker rows) is `benchmarks/run_musique_pareto_sweep.sh`. Host runs need
a host-writable `--scratch-dir` (`benchmarks/scratch_musique` is root-owned by
the Docker container). Encoded corpus and query vectors are cached per
`(embed_model, corpus_hash)` in that scratch directory, so reranker and
candidate-pool sweeps reuse the vectors instead of re-encoding.

## Positioning

- **Parity:** engine-native two-stage with a local reranker reaches 0.6554 on
  the same `bge-large-en-v1.5` embedder where Zilliz Naive RAG publishes
  0.5803, with no hosted LLM and no per-token cost.
- **Open-weights Pareto:** a local `NV-Embed-v2` (bf16, sharded across two
  cards) plus `Qwen3-Reranker-4B` stack reaches **0.7017** (Hit@5 0.9830,
  All-hit@5 0.3920) at 532.16 ms p50 and $0/query, with Pool R@24 0.8672; the
  model is CC-BY-NC-4.0. The commercial-friendly Apache-2.0 frontier is
  `Qwen3-Embedding-8B` (int8) plus `Qwen3-Reranker-4B` at **0.6815** (Hit@5
  0.9770) and 536.68 ms, with `Qwen3-Embedding-4B` at 0.6721 (24-candidate
  pool) and 0.6811 (48 candidates) and 153 MB of tq8 index storage. MRL
  truncation to 1024-d keeps 0.6683 for a 47.7 MB vector matrix.
- **Honest scope:** the gap to the 0.73 HippoRAG/Zilliz band is an
  application-layer LLM relationship-selection step above the storage engine,
  plus reranker ordering inside the candidate pool.

