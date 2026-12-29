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
| QPS | 661.8 |
| Build time | 4.5s |
| Index size | 147.9 MB |
| p50 latency | 1.50 ms |
| p99 latency | 1.85 ms |
| Pure Index QPS | 1619.8 |
| Pure Index p50 latency | 0.60 ms |
| Pure Index p99 latency | 0.94 ms |
| graph_nodes_visited / query | 10491.13 |
| graph_distance_evals / query | 27432.4 |
