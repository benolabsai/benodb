# ANN-Benchmarks: fashion-mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | fashion-mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9852 |
| QPS | 1538.3 |
| Build time | 1.4s |
| Index size | 85.1 MB |
| p50 latency | 0.65 ms |
| p99 latency | 0.74 ms |
| Pure Index QPS | 2076.8 |
| Pure Index p50 latency | 0.48 ms |
| Pure Index p99 latency | 0.57 ms |
| graph_nodes_visited / query | 9363.22 |
| graph_distance_evals / query | 24636.44 |
