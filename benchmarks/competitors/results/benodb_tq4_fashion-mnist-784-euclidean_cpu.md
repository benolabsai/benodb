# ANN-Benchmarks: fashion-mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | fashion-mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.8902 |
| QPS | 1103.8 |
| Build time | 2.0s |
| Index size | 77.3 MB |
| p50 latency | 0.90 ms |
| p99 latency | 1.03 ms |
| Pure Index QPS | 1362.0 |
| Pure Index p50 latency | 0.73 ms |
| Pure Index p99 latency | 0.87 ms |
| graph_nodes_visited / query | 9363.64 |
| graph_distance_evals / query | 24471.15 |
