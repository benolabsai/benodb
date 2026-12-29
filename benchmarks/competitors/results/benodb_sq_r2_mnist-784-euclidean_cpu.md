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
| recall@10 | 0.9894 |
| QPS | 796.1 |
| Build time | 3.2s |
| Index size | 85.1 MB |
| p50 latency | 1.24 ms |
| p99 latency | 1.54 ms |
| Pure Index QPS | 1649.5 |
| Pure Index p50 latency | 0.59 ms |
| Pure Index p99 latency | 0.81 ms |
| graph_nodes_visited / query | 10016.55 |
| graph_distance_evals / query | 28867.37 |
