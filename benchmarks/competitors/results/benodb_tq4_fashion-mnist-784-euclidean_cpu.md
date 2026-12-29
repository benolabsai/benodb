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
| recall@10 | 0.8924 |
| QPS | 1061.9 |
| Build time | 5.0s |
| Index size | 77.3 MB |
| p50 latency | 0.93 ms |
| p99 latency | 1.12 ms |
| Pure Index QPS | 1299.2 |
| Pure Index p50 latency | 0.76 ms |
| Pure Index p99 latency | 0.98 ms |
| graph_nodes_visited / query | 9363.31 |
| graph_distance_evals / query | 27121.05 |
