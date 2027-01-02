# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| lancedb | lancedb | 0.3928 | 0.4436 | 0.3670 | 119.6 | 245.7 | 4367.9 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| lancedb | 0.497 | 0.298 | 0.575 | 0.833 | 0.625 | 0.900 | 0.400 | 0.160 |
