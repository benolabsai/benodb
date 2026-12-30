# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9918 |
| QPS | 1350.2 |
| Build time | 7.9s |
| Index size | 32.1 MB |
| p50 latency | 0.74 ms |
| p99 latency | 0.83 ms |
| Pure Index QPS | 1763.8 |
| Pure Index p50 latency | 0.56 ms |
| Pure Index p99 latency | 0.63 ms |
| graph_nodes_visited / query | 11257.56 |
| graph_distance_evals / query | 41785.98 |
