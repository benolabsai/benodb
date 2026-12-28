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
| refine_factor | 1 |
| recall@10 | 0.9002 |
| QPS | 845.3 |
| Build time | 2.9s |
| Index size | 140.1 MB |
| p50 latency | 1.15 ms |
| p99 latency | 1.53 ms |
| Pure Index QPS | 1256.5 |
| Pure Index p50 latency | 0.77 ms |
| Pure Index p99 latency | 1.09 ms |
| graph_nodes_visited / query | 11211.97 |
| graph_distance_evals / query | 31953.57 |
