# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| pgvector | pgvector | 0.3882 | 0.4393 | 0.3628 | 167.5 | 1185.2 | 7047.1 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| pgvector | 0.491 | 0.307 | 0.575 | 0.833 | 0.650 | 0.750 | 0.421 | 0.160 |
