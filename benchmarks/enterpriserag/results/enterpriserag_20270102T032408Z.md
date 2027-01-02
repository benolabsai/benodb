# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| benodb_hybrid | hybrid_rrf | 0.5665 | 0.6586 | 0.5558 | 5.4 | 249.3 | 7890.4 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| benodb_hybrid | 0.749 | 0.396 | 0.800 | 0.867 | 0.900 | 1.000 | 0.591 | 0.392 |
