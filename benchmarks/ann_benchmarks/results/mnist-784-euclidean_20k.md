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
| recall@10 | 0.9998 |
| QPS | 741.0 |
| Build time | 2.6s |
| Index size | 132.1 MB |
| p50 latency | 1.34 ms |
| p99 latency | 1.67 ms |
| Pure Index QPS | 869.9 |
| Pure Index p50 latency | 1.15 ms |
| Pure Index p99 latency | 1.45 ms |
| graph_nodes_visited / query | 9616.79 |
| graph_distance_evals / query | 29755.0 |
