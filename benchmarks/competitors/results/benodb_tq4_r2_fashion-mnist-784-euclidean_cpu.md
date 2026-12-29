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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9922 |
| QPS | 701.3 |
| Build time | 2.4s |
| Index size | 77.3 MB |
| p50 latency | 1.41 ms |
| p99 latency | 1.78 ms |
| Pure Index QPS | 1301.6 |
| Pure Index p50 latency | 0.76 ms |
| Pure Index p99 latency | 0.92 ms |
| graph_nodes_visited / query | 9441.23 |
| graph_distance_evals / query | 24478.4 |
