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
| refine_factor | 1 |
| recall@10 | 0.9766 |
| QPS | 979.1 |
| Build time | 2.7s |
| Index size | 147.9 MB |
| p50 latency | 1.01 ms |
| p99 latency | 1.23 ms |
| Pure Index QPS | 1587.4 |
| Pure Index p50 latency | 0.62 ms |
| Pure Index p99 latency | 0.78 ms |
| graph_nodes_visited / query | 11212.52 |
| graph_distance_evals / query | 31963.49 |
