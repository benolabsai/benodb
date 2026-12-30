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
| recall@10 | 0.9950 |
| QPS | 676.2 |
| Build time | 4.3s |
| Index size | 77.3 MB |
| p50 latency | 1.47 ms |
| p99 latency | 1.79 ms |
| Pure Index QPS | 1216.2 |
| Pure Index p50 latency | 0.81 ms |
| Pure Index p99 latency | 1.03 ms |
| graph_nodes_visited / query | 9451.78 |
| graph_distance_evals / query | 27122.18 |
