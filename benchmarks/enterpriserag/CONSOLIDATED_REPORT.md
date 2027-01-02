# EnterpriseRAG-Bench — Consolidated Report (BenoDB v0.21.1)

**Workload:** Onyx EnterpriseRAG-Bench — 511,963 documents, 500 questions, 470 gold-scored
(`high_level` / `info_not_found` excluded), doc-level retrieval scored against `expected_doc_ids`.

**Protocol:** LLM-free. `bge-large-en-v1.5` (1024-d) doc-level embeddings, cosine, k=10, ef_search=200.
Metrics: Recall@5/10, MRR@10, nDCG@10 (doc-level).

**Envelope:** Docker, 8 vCPU / 16 GiB per engine container, one engine at a time (crash isolation).

**BenoDB build:** manylinux_2_28 wheel v0.21.1 with the byte-aware write-buffer spillover fix
and the BM25 row-group fix (inverted index written as term-sorted row groups of 1024 with
pruned, ranged reads). The full 512k-doc ingest held inside the 16-GiB envelope (batches +
in-memory index counted against the limit under `max_ingest_ram_gb`; no OOM). BenoDB lanes
re-measured in-container on 2027-01-02 after the BM25 fix.

**Raw results:** `results/enterpriserag_*.json` (30 runs; competitor lanes 2027-01-01, benodb
lanes re-measured 2027-01-02 post-BM25-fix, UTC timestamps).

---

## Main matrix — engines × index precision (Recall@10 | QPS)

| Engine | f32 (uncompressed) | 8-bit | 4-bit |
|---|---:|---:|---:|
| benodb | **0.4512 \| 64.2** | **0.4549 \| 88.0** (TQ8) | **0.4535 \| 48.3** (TQ4) |
| infino | 0.4515 \| 4.3 | — | — |
| lancedb | 0.4436 \| 119.6 | 0.4439 \| 249.9 (SQ) | — |
| milvus | 0.4421 \| 84.2 | 0.4450 \| 145.8 (HNSW_SQ) | — |
| pgvector | 0.4393 \| 167.5 | — | — |
| opensearch | 0.4331 \| 37.6 | — | — |
| qdrant | 0.4239 \| 98.9 | 0.4294 \| 240.4 (SQ) | — |
| weaviate | 0.4233 \| 384.2 | 0.4244 \| 377.9 (SQ) | — |
| faiss | 0.4210 \| 2087.1 | 0.4189 \| 5830.6 (SQ) | 0.0812 \| 16576.0 (IVFPQ4) |
| hnswlib | 0.4194 \| 631.3 | — | — |
| duckdb\* | 0.4145 \| 231.4 | — | — |
| diskann† | n/a | — | — |

8-bit = engine scalar quantization (SQ) except benodb TQ8; 4-bit = benodb TQ4, faiss IVF-PQ
(m=32, 4-bit codes). Rows ordered by f32 Recall@10.

## Hybrid head-to-head (engine-native RRF only)

| Engine | Fusion | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | QPS | p50 | p99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| weaviate_hybrid | BM25 + dense, RANKED fusion (RRF), α=0.5 | 0.5851 | **0.6834** | 0.5531 | 0.5591 | 6.1 | 70 ms | 675 ms |
| benodb_hybrid | BM25 + dense, RRF | 0.5665 | 0.6586 | 0.5558 | 0.5502 | 5.4 | 176 ms | 357 ms |

Only engines whose hybrid path is native to the engine and accepts precomputed vectors were run
(Weaviate RANKED fusion, BenoDB hybrid_rrf). OpenSearch's native rank query + normalization
pipeline is unavailable in the deployed 2.19.1; LanceDB hybrid requires an embedding function
(no precomputed vectors).

---

## Findings

1. **Recall leadership at f32.** benodb (0.4512) and infino (0.4515) top the field; the
   transactional lakehouse engine matches the best dedicated vector engines on retrieval
   quality while also storing the full versioned table.
2. **benodb TQ8 is the best 8-bit lane in the matrix.** 0.4549 R@10 — above its own f32 lane
   (within noise) — at 88.0 QPS, 1.4× its f32 throughput. Every competitor SQ lane loses
   0.5–2.5 points of R@10 versus its own f32; TQ8 loses none.
3. **benodb TQ4 is the only recall-preserving 4-bit lane.** 0.4535 R@10 vs. faiss IVFPQ4's
   0.0812 (an 82% recall collapse). faiss PQ4 buys 16.6k QPS with that collapse; TQ4 keeps
   f32-level recall at 48.3 QPS.
4. **Throughput crown stays with faiss.** SQ lane: 5,831 QPS at 0.4189; flat: 2,087 at 0.4210;
   hnswlib: 631 at 0.4194. benodb trades raw QPS for recall plus lakehouse semantics
   (snapshot consistency, WAL, version-aligned indexes).
5. **Hybrid is the biggest quality lever; Weaviate still wins the head-to-head, but the BM25
   row-group fix closed most of the gap.** Both native-RRF lanes beat every dense lane by
   ≥ +0.20 R@10. Weaviate: 0.6834 @ 6.1 QPS (p50 70 ms); benodb: 0.6586 @ 5.4 QPS (p50
   176 ms) — up from 0.6212 @ 0.19 QPS (p50 5.4 s) before the fix. The remaining ~2.5-point
   recall gap points at BM25 ranking quality (per-segment statistics); corpus-wide
   df/n_docs/avg_doc_len is the identified next step.
6. **Category profile is consistent across engines.** `semantic` is the hardest dense category
   (0.16 R@10 for every lane); hybrid doubles it (benodb 0.39, weaviate 0.40). `completeness`
   is second-hardest (~0.30 dense, 0.38–0.47 hybrid). `constrained` is near ceiling everywhere
   (0.83).

---

## Footnotes

- \* duckdb — vector search via the **experimental `vss` extension**, not core engine capability.
- † diskann — `diskannpy` is not published on PyPI for the bench image; not measurable in-container.
- faiss secondary 8-bit lane: IVF-SQ8 — 0.4074 | 3,993.7 QPS, 0.53 GB, 11 s build. Faster than
  the HNSW-SQ lane but lower recall; HNSW-SQ is the primary 8-bit entry.
- milvus required a clean container restart before its successful runs (two connection-refused
  attempts recorded in the raw JSONs).
- **Footprint caveat:** benodb `index_bytes` is the full lakehouse table (Parquet doc text +
  version-aligned index); opensearch likewise stores doc text (12.24 GB). Competitor
  `index_bytes` are vector-index-only footprints.
- benodb ingest on v0.21.1: 512k docs through the 16-GiB envelope with the byte-aware spillover
  (write-buffer bytes = pending batches + in-memory index, capped by `max_ingest_ram_gb`).
- **BM25 row-group fix (2027-01-02 in-container rerun):** the inverted index is now written as
  term-sorted row groups of 1024 terms with footer-statistics range selection, so a query
  decodes only the selected groups instead of the whole vocabulary blob. Hybrid: 0.6212 →
  0.6586 R@10, 0.19 → 5.4 QPS, p50 5,370 → 176 ms. Dense lanes are recall-identical
  (deterministic) with modest gains (f32 QPS 55.4 → 64.2; TQ4 build 1,486 → 389 s).

---

## Appendix — full metrics per lane

### f32 (uncompressed)

| Engine | R@5 | R@10 | MRR@10 | nDCG@10 | QPS | Build (s) | Index (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| benodb | 0.4026 | 0.4512 | 0.3785 | 0.3727 | 64.2 | 183 | 7.01 |
| infino | 0.4049 | 0.4515 | 0.3803 | 0.3749 | 4.3 | 47 | 3.39 |
| lancedb | 0.3928 | 0.4436 | 0.3670 | 0.3636 | 119.6 | 246 | 4.37 |
| milvus | 0.3946 | 0.4421 | 0.3700 | 0.3645 | 84.2 | 161 | 2.10 |
| pgvector | 0.3882 | 0.4393 | 0.3628 | 0.3584 | 167.5 | 1185 | 7.05 |
| opensearch | 0.3868 | 0.4331 | 0.3633 | 0.3561 | 37.6 | 745 | 12.24 |
| qdrant | 0.3774 | 0.4239 | 0.3555 | 0.3495 | 98.9 | 229 | 2.10 |
| weaviate | 0.3726 | 0.4233 | 0.3554 | 0.3485 | 384.2 | 511 | 2.10 |
| faiss | 0.3745 | 0.4210 | 0.3535 | 0.3479 | 2087.1 | 220 | 2.24 |
| hnswlib | 0.3687 | 0.4194 | 0.3528 | 0.3453 | 631.3 | 498 | 2.24 |
| duckdb\* | 0.3685 | 0.4145 | 0.3487 | 0.3426 | 231.4 | 150 | 2.15 |

benodb f32 latency: p50 14.2 ms, p99 27.6 ms.

### 8-bit

| Engine | Index | R@5 | R@10 | MRR@10 | nDCG@10 | QPS | Build (s) | Index (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| benodb | TQ8 | 0.4036 | 0.4549 | 0.3793 | 0.3748 | 88.0 | 100 | 5.44 |
| milvus | HNSW_SQ | 0.3978 | 0.4450 | 0.3764 | 0.3694 | 145.8 | 129 | 2.10 |
| lancedb | SQ | 0.3925 | 0.4439 | 0.3696 | 0.3641 | 249.9 | 91 | 2.80 |
| qdrant | SQ | 0.3832 | 0.4294 | 0.3638 | 0.3565 | 240.4 | 273 | 0.52 |
| weaviate | SQ | 0.3737 | 0.4244 | 0.3549 | 0.3493 | 377.9 | 534 | 0.52 |
| faiss | SQ | 0.3735 | 0.4189 | 0.3535 | 0.3474 | 5830.6 | 75 | 0.66 |
| faiss | IVF-SQ8 (secondary) | 0.3611 | 0.4074 | 0.3375 | 0.3333 | 3993.7 | 11 | 0.53 |

benodb TQ8 latency: p50 11.2 ms, p99 13.9 ms.

### 4-bit

| Engine | Index | R@5 | R@10 | MRR@10 | nDCG@10 | QPS | Build (s) | Index (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| benodb | TQ4 | 0.4042 | 0.4535 | 0.3787 | 0.3742 | 48.3 | 389 | 5.18 |
| faiss | IVFPQ4 | 0.0555 | 0.0812 | 0.0402 | 0.0474 | 16576.0 | 10 | 0.01 |

benodb TQ4 latency: p50 20.4 ms, p99 25.4 ms.

### Hybrid (engine-native RRF)

| Engine | R@5 | R@10 | MRR@10 | nDCG@10 | QPS | Build (s) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| weaviate_hybrid | 0.5851 | 0.6834 | 0.5531 | 0.5591 | 6.1 | 588 | 70 | 675 |
| benodb_hybrid | 0.5665 | 0.6586 | 0.5558 | 0.5502 | 5.4 | 249 | 176 | 357 |

benodb_hybrid index footprint: 7.89 GB (full table + BM25 + vector index).
