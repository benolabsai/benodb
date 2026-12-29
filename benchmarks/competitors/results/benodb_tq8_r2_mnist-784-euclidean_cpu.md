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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9888 |
| QPS | 763.5 |
| Build time | 1.7s |
| Index size | 85.0 MB |
| p50 latency | 1.28 ms |
| p99 latency | 1.67 ms |
| Pure Index QPS | 1677.4 |
| Pure Index p50 latency | 0.58 ms |
| Pure Index p99 latency | 0.74 ms |
| graph_nodes_visited / query | 10016.74 |
| graph_distance_evals / query | 28857.25 |
