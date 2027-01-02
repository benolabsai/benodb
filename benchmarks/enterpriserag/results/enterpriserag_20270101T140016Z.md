# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| milvus_hnsw_sq | HNSW | 0.3978 | 0.4450 | 0.3764 | 145.8 | 129.2 | 2097.0 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| milvus_hnsw_sq | 0.497 | 0.315 | 0.500 | 0.833 | 0.650 | 0.900 | 0.421 | 0.160 |
