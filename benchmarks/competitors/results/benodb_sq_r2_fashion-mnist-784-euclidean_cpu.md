# ANN-Benchmarks: fashion-mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | fashion-mnist-784-euclidean |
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
| recall@10 | 0.9976 |
| QPS | 721.0 |
| Build time | 3.9s |
| Index size | 147.9 MB |
| p50 latency | 1.38 ms |
| p99 latency | 1.52 ms |
| Pure Index QPS | 1793.8 |
| Pure Index p50 latency | 0.55 ms |
| Pure Index p99 latency | 0.63 ms |
| graph_nodes_visited / query | 10491.13 |
| graph_distance_evals / query | 27432.4 |
