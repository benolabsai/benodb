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
| recall@10 | 0.9998 |
| QPS | 545.8 |
| Build time | 4.7s |
| Index size | 77.3 MB |
| p50 latency | 1.82 ms |
| p99 latency | 2.07 ms |
| Pure Index QPS | 1223.5 |
| Pure Index p50 latency | 0.81 ms |
| Pure Index p99 latency | 0.97 ms |
| graph_nodes_visited / query | 9513.93 |
| graph_distance_evals / query | 27122.69 |
