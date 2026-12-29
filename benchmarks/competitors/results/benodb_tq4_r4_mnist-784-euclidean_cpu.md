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
| refine_factor | 4 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 1.0000 |
| QPS | 536.5 |
| Build time | 4.1s |
| Index size | 77.2 MB |
| p50 latency | 1.85 ms |
| p99 latency | 2.15 ms |
| Pure Index QPS | 1196.6 |
| Pure Index p50 latency | 0.83 ms |
| Pure Index p99 latency | 1.01 ms |
| graph_nodes_visited / query | 10032.49 |
| graph_distance_evals / query | 30840.24 |
