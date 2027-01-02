# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| faiss_ivfsq8 | faiss_ivfsq8 | 0.3611 | 0.4074 | 0.3375 | 3993.7 | 10.8 | 532.6 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| faiss_ivfsq8 | 0.480 | 0.280 | 0.425 | 0.767 | 0.550 | 0.700 | 0.334 | 0.168 |
