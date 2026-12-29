# ANN-Benchmarks: fashion-mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | fashion-mnist-784-euclidean |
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
| recall@10 | 0.9976 |
| QPS | 1156.0 |
| Build time | 1.8s |
| Index size | 132.1 MB |
| p50 latency | 0.85 ms |
| p99 latency | 1.13 ms |
| Pure Index QPS | 1505.8 |
| Pure Index p50 latency | 0.65 ms |
| Pure Index p99 latency | 0.97 ms |
| graph_nodes_visited / query | 5941.86 |
| graph_distance_evals / query | 15485.62 |
