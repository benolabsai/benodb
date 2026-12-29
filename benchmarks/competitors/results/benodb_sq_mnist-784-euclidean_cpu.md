# ANN-Benchmarks: mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9894 |
| QPS | 1397.3 |
| Build time | 4.1s |
| Index size | 85.1 MB |
| p50 latency | 0.71 ms |
| p99 latency | 0.84 ms |
| Pure Index QPS | 1832.8 |
| Pure Index p50 latency | 0.54 ms |
| Pure Index p99 latency | 0.65 ms |
| graph_nodes_visited / query | 10016.55 |
| graph_distance_evals / query | 28867.37 |
