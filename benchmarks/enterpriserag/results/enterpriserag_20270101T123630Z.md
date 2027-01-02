# EnterpriseRAG-Bench Retrieval (LLM-free)

Doc-level bge-large-en-v1.5 (cosine), k=10, ef_search=200, 470 gold questions.

| Engine | Mode | Recall@5 | Recall@10 | MRR@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|
| milvus | - | - | - | - | - | - | build failed: <MilvusException: (code=2, message=Fail connecting to server on milvus:19530, illegal connection params or server unavailable)> |

## Recall@10 by question category

| Engine |  |
|---|
