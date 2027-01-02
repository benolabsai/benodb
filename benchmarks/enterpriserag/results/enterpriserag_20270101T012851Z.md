# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| weaviate | weaviate | 0.3726 | 0.4233 | 0.3554 | 384.2 | 511.5 | 2097.0 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| weaviate | 0.486 | 0.298 | 0.475 | 0.833 | 0.625 | 0.600 | 0.412 | 0.160 |
