# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| benodb_tq4 | dense_hnsw_tq4 | 0.4042 | 0.4535 | 0.3787 | 41.7 | 1486.3 | 5179.7 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| benodb_tq4 | 0.503 | 0.315 | 0.600 | 0.833 | 0.625 | 1.000 | 0.421 | 0.160 |
