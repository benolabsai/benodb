# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| benodb_tq8 | dense_hnsw_tq8 | 0.4036 | 0.4549 | 0.3793 | 87.6 | 133.5 | 5440.8 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| benodb_tq8 | 0.509 | 0.298 | 0.600 | 0.833 | 0.625 | 1.000 | 0.421 | 0.160 |
