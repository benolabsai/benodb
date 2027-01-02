# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| benodb | dense_hnsw_f32 | 0.4026 | 0.4512 | 0.3785 | 55.4 | 203.6 | 7013.5 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| benodb | 0.503 | 0.298 | 0.600 | 0.817 | 0.625 | 1.000 | 0.415 | 0.160 |
