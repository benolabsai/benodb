# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| qdrant_sq | qdrant_sq | 0.3832 | 0.4294 | 0.3638 | 240.4 | 272.8 | 524.3 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| qdrant_sq | 0.474 | 0.304 | 0.550 | 0.833 | 0.650 | 0.750 | 0.393 | 0.160 |
