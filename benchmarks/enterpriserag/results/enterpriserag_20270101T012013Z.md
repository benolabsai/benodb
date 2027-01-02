# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| qdrant | qdrant | 0.3774 | 0.4239 | 0.3555 | 98.9 | 228.5 | 2097.0 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| qdrant | 0.491 | 0.298 | 0.575 | 0.833 | 0.625 | 0.500 | 0.394 | 0.160 |
