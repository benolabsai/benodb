# ANN-Benchmarks: fashion-mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | fashion-mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9976 |
| QPS | 737.9 |
| Build time | 4.0s |
| Index size | 85.1 MB |
| p50 latency | 1.33 ms |
| p99 latency | 1.78 ms |
| Pure Index QPS | 1642.1 |
| Pure Index p50 latency | 0.60 ms |
| Pure Index p99 latency | 0.82 ms |
| graph_nodes_visited / query | 9441.19 |
| graph_distance_evals / query | 24650.0 |
