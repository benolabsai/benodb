# ANN-Benchmarks: mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | mnist-784-euclidean |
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
| recall@10 | 0.9896 |
| QPS | 473.0 |
| Build time | 2.9s |
| Index size | 140.1 MB |
| p50 latency | 2.09 ms |
| p99 latency | 2.57 ms |
| Pure Index QPS | 1082.9 |
| Pure Index p50 latency | 0.92 ms |
| Pure Index p99 latency | 1.12 ms |
| graph_nodes_visited / query | 11234.96 |
| graph_distance_evals / query | 31956.14 |
