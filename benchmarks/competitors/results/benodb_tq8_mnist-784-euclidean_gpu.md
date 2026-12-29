# ANN-Benchmarks: mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9766 |
| QPS | 1349.1 |
| Build time | 1.6s |
| Index size | 85.0 MB |
| p50 latency | 0.74 ms |
| p99 latency | 0.87 ms |
| Pure Index QPS | 1745.0 |
| Pure Index p50 latency | 0.55 ms |
| Pure Index p99 latency | 0.72 ms |
| graph_nodes_visited / query | 10016.74 |
| graph_distance_evals / query | 28857.25 |
