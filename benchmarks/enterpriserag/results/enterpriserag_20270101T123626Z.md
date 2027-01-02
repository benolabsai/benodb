# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| infino | infino | 0.4049 | 0.4515 | 0.3803 | 4.3 | 47.0 | 3393.4 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| infino | 0.497 | 0.307 | 0.600 | 0.833 | 0.625 | 1.000 | 0.427 | 0.160 |
