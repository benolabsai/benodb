# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| benodb_hybrid | hybrid_rrf | 0.5322 | 0.6212 | 0.5206 | 0.2 | 263.6 | 7956.1 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| benodb_hybrid | 0.743 | 0.379 | 0.775 | 0.850 | 0.800 | 1.000 | 0.534 | 0.320 |
