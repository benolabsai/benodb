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
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9974 |
| QPS | 1039.3 |
| Build time | 4.8s |
| Index size | 147.9 MB |
| p50 latency | 0.95 ms |
| p99 latency | 1.13 ms |
| Pure Index QPS | 1791.6 |
| Pure Index p50 latency | 0.55 ms |
| Pure Index p99 latency | 0.66 ms |
| graph_nodes_visited / query | 10409.73 |
| graph_distance_evals / query | 27423.98 |
