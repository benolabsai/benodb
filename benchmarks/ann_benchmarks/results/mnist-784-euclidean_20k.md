# ANN-Benchmarks: mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9894 |
| QPS | 634.7 |
| Build time | 2.9s |
| Index size | 194.9 MB |
| p50 latency | 1.57 ms |
| p99 latency | 1.92 ms |
| Pure Index QPS | 903.5 |
| Pure Index p50 latency | 1.09 ms |
| Pure Index p99 latency | 1.44 ms |
| graph_nodes_visited / query | 9618.6 |
| graph_distance_evals / query | 27880.79 |
