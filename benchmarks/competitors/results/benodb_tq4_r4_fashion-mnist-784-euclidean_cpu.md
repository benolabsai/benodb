# ANN-Benchmarks: fashion-mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | fashion-mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 4 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9968 |
| QPS | 504.8 |
| Build time | 3.1s |
| Index size | 140.1 MB |
| p50 latency | 1.96 ms |
| p99 latency | 2.48 ms |
| Pure Index QPS | 1194.6 |
| Pure Index p50 latency | 0.83 ms |
| Pure Index p99 latency | 1.02 ms |
| graph_nodes_visited / query | 10559.11 |
| graph_distance_evals / query | 27219.42 |
