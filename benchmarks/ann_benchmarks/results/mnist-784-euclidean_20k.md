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
| QPS | 672.9 |
| Build time | 2.1s |
| Index size | 132.1 MB |
| p50 latency | 1.47 ms |
| p99 latency | 1.93 ms |
| Pure Index QPS | 799.6 |
| Pure Index p50 latency | 1.23 ms |
| Pure Index p99 latency | 1.60 ms |
| graph_nodes_visited / query | 9618.6 |
| graph_distance_evals / query | 27880.79 |
