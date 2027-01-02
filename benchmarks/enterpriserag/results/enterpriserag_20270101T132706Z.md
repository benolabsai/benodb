# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| weaviate_hybrid | bm25+dense RANKED fusion (RRF), alpha=0.5 | 0.5851 | 0.6834 | 0.5531 | 6.1 | 588.2 | 0.0 |

## Recall@10 by question category

| Engine | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
|---|---|---|---|---|---|---|---|---|
| weaviate_hybrid | 0.800 | 0.467 | 0.800 | 0.883 | 0.975 | 0.800 | 0.608 | 0.400 |
