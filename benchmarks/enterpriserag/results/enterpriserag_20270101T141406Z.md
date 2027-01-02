# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| weaviate_sq | weaviate_sq | 0.3737 | 0.4244 | 0.3549 | 377.9 | 533.8 | 524.3 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| weaviate_sq | 0.486 | 0.298 | 0.550 | 0.833 | 0.625 | 0.550 | 0.412 | 0.160 |
