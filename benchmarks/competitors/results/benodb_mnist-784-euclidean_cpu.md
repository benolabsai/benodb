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
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9996 |
| QPS | 959.9 |
| Build time | 2.4s |
| Index size | 132.1 MB |
| p50 latency | 1.03 ms |
| p99 latency | 1.33 ms |
| Pure Index QPS | 1230.1 |
| Pure Index p50 latency | 0.80 ms |
| Pure Index p99 latency | 1.10 ms |
| graph_nodes_visited / query | 6416.99 |
| graph_distance_evals / query | 20819.5 |
