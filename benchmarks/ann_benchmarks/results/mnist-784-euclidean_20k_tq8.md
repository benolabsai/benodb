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
| recall@10 | 0.9864 |
| QPS | 1300.8 |
| Build time | 2.0s |
| Index size | 85.0 MB |
| p50 latency | 0.76 ms |
| p99 latency | 0.92 ms |
| Pure Index QPS | 1649.9 |
| Pure Index p50 latency | 0.60 ms |
| Pure Index p99 latency | 0.78 ms |
| graph_nodes_visited / query | 10014.82 |
| graph_distance_evals / query | 30794.25 |
