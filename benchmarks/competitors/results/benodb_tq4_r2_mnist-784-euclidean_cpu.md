# ANN-Benchmarks: mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9886 |
| QPS | 580.4 |
| Build time | 3.0s |
| Index size | 140.1 MB |
| p50 latency | 1.71 ms |
| p99 latency | 2.08 ms |
| Pure Index QPS | 1130.1 |
| Pure Index p50 latency | 0.87 ms |
| Pure Index p99 latency | 1.12 ms |
| graph_nodes_visited / query | 11211.97 |
| graph_distance_evals / query | 31953.57 |
