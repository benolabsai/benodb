# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| hnswlib | hnswlib | 0.3687 | 0.4194 | 0.3528 | 631.3 | 497.5 | 2238.5 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| hnswlib | 0.486 | 0.282 | 0.450 | 0.833 | 0.625 | 0.550 | 0.412 | 0.160 |
