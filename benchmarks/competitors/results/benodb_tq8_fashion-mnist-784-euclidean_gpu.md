# ANN-Benchmarks: fashion-mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | fashion-mnist-784-euclidean |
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
| recall@10 | 0.9876 |
| QPS | 1459.9 |
| Build time | 1.7s |
| Index size | 85.1 MB |
| p50 latency | 0.68 ms |
| p99 latency | 0.78 ms |
| Pure Index QPS | 1979.7 |
| Pure Index p50 latency | 0.50 ms |
| Pure Index p99 latency | 0.58 ms |
| graph_nodes_visited / query | 9363.28 |
| graph_distance_evals / query | 27168.89 |
