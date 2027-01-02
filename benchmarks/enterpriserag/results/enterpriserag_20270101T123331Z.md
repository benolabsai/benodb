# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| duckdb | hnsw | 0.3685 | 0.4145 | 0.3487 | 231.4 | 149.6 | 2147.5 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| duckdb | 0.469 | 0.298 | 0.575 | 0.833 | 0.625 | 0.550 | 0.383 | 0.152 |
