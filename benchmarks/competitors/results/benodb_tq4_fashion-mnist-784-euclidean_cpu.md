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
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.8902 |
| QPS | 821.7 |
| Build time | 3.1s |
| Index size | 140.1 MB |
| p50 latency | 1.21 ms |
| p99 latency | 1.45 ms |
| Pure Index QPS | 1223.8 |
| Pure Index p50 latency | 0.81 ms |
| Pure Index p99 latency | 1.00 ms |
| graph_nodes_visited / query | 10410.03 |
| graph_distance_evals / query | 27209.57 |
