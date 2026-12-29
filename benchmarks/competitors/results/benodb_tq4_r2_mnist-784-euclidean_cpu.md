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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9990 |
| QPS | 666.9 |
| Build time | 4.0s |
| Index size | 77.2 MB |
| p50 latency | 1.48 ms |
| p99 latency | 1.81 ms |
| Pure Index QPS | 1208.3 |
| Pure Index p50 latency | 0.82 ms |
| Pure Index p99 latency | 0.99 ms |
| graph_nodes_visited / query | 10014.78 |
| graph_distance_evals / query | 30839.57 |
