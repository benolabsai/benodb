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
| QPS | 518.9 |
| Build time | 2.8s |
| Index size | 140.1 MB |
| p50 latency | 1.91 ms |
| p99 latency | 2.27 ms |
| Pure Index QPS | 1233.1 |
| Pure Index p50 latency | 0.80 ms |
| Pure Index p99 latency | 0.99 ms |
| graph_nodes_visited / query | 10559.11 |
| graph_distance_evals / query | 27219.42 |
