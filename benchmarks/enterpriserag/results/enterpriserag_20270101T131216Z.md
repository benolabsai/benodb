# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| faiss | faiss | 0.3745 | 0.4210 | 0.3535 | 2087.1 | 219.5 | 2236.3 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| faiss | 0.480 | 0.298 | 0.600 | 0.833 | 0.600 | 0.550 | 0.398 | 0.160 |
