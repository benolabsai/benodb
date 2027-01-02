# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| milvus | HNSW | 0.3946 | 0.4421 | 0.3700 | 84.2 | 160.6 | 2097.0 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| milvus | 0.503 | 0.298 | 0.550 | 0.833 | 0.650 | 0.750 | 0.421 | 0.160 |
