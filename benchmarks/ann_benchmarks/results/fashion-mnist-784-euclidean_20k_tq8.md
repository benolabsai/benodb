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
| recall@10 | 0.9876 |
| QPS | 1292.1 |
| Build time | 2.1s |
| Index size | 85.1 MB |
| p50 latency | 0.77 ms |
| p99 latency | 0.94 ms |
| Pure Index QPS | 1648.7 |
| Pure Index p50 latency | 0.60 ms |
| Pure Index p99 latency | 0.77 ms |
| graph_nodes_visited / query | 9363.28 |
| graph_distance_evals / query | 27168.89 |
