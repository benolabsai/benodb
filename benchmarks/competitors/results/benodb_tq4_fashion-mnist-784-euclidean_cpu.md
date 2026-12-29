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
| QPS | 999.0 |
| Build time | 1.9s |
| Index size | 77.3 MB |
| p50 latency | 0.98 ms |
| p99 latency | 1.28 ms |
| Pure Index QPS | 1232.4 |
| Pure Index p50 latency | 0.79 ms |
| Pure Index p99 latency | 1.09 ms |
| graph_nodes_visited / query | 9363.64 |
| graph_distance_evals / query | 24471.15 |
