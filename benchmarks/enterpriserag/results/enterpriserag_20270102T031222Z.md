# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| benodb_hybrid | hybrid_rrf | 0.5926 | 0.6828 | 0.5651 | 5.5 | 290.0 | 8290.8 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| benodb_hybrid | 0.771 | 0.416 | 0.825 | 0.900 | 0.950 | 1.000 | 0.627 | 0.408 |
