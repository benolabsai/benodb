# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| lancedb_sq | lancedb_sq | 0.3925 | 0.4439 | 0.3696 | 249.9 | 90.8 | 2795.3 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| lancedb_sq | 0.503 | 0.315 | 0.525 | 0.833 | 0.600 | 0.900 | 0.421 | 0.160 |
