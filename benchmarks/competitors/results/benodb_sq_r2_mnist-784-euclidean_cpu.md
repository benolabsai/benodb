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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9998 |
| QPS | 803.3 |
| Build time | 10.3s |
| Index size | 85.1 MB |
| p50 latency | 1.24 ms |
| p99 latency | 1.45 ms |
| Pure Index QPS | 1672.6 |
| Pure Index p50 latency | 0.60 ms |
| Pure Index p99 latency | 0.72 ms |
| graph_nodes_visited / query | 10014.75 |
| graph_distance_evals / query | 30791.0 |
