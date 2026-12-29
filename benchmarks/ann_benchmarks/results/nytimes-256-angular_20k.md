# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9992 |
| QPS | 1043.5 |
| Build time | 2.9s |
| Index size | 47.5 MB |
| p50 latency | 0.95 ms |
| p99 latency | 1.17 ms |
| Pure Index QPS | 1266.3 |
| Pure Index p50 latency | 0.78 ms |
| Pure Index p99 latency | 0.99 ms |
| graph_nodes_visited / query | 11257.59 |
| graph_distance_evals / query | 41766.84 |
