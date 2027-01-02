# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| faiss_sq | faiss_sq | 0.3735 | 0.4189 | 0.3535 | 5830.6 | 74.7 | 663.6 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| faiss_sq | 0.474 | 0.298 | 0.600 | 0.833 | 0.600 | 0.550 | 0.398 | 0.160 |
