# ANN-Benchmarks: mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9998 |
| QPS | 1356.2 |
| Build time | 11.4s |
| Index size | 85.1 MB |
| p50 latency | 0.73 ms |
| p99 latency | 0.94 ms |
| Pure Index QPS | 1804.0 |
| Pure Index p50 latency | 0.55 ms |
| Pure Index p99 latency | 0.69 ms |
| graph_nodes_visited / query | 10014.75 |
| graph_distance_evals / query | 30791.0 |
