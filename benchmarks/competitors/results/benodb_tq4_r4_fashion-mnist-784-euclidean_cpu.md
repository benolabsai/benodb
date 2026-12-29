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
| refine_factor | 4 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9968 |
| QPS | 504.1 |
| Build time | 2.3s |
| Index size | 77.3 MB |
| p50 latency | 1.95 ms |
| p99 latency | 2.61 ms |
| Pure Index QPS | 1151.6 |
| Pure Index p50 latency | 0.86 ms |
| Pure Index p99 latency | 1.10 ms |
| graph_nodes_visited / query | 9500.29 |
| graph_distance_evals / query | 24480.57 |
