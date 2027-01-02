# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| opensearch | opensearch | 0.3868 | 0.4331 | 0.3633 | 37.6 | 744.7 | 12236.7 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| opensearch | 0.503 | 0.295 | 0.450 | 0.833 | 0.650 | 0.650 | 0.417 | 0.160 |
