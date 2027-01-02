# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| faiss_ivfpq4 | faiss_ivfpq | 0.0555 | 0.0812 | 0.0402 | 16576.0 | 10.5 | 12.5 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| faiss_ivfpq4 | 0.114 | 0.020 | 0.050 | 0.067 | 0.100 | 0.250 | 0.044 | 0.032 |
