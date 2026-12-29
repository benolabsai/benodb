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
| QPS | 1362.4 |
| Build time | 1.6s |
| Index size | 85.1 MB |
| p50 latency | 0.72 ms |
| p99 latency | 0.88 ms |
| Pure Index QPS | 1826.5 |
| Pure Index p50 latency | 0.53 ms |
| Pure Index p99 latency | 0.67 ms |
| graph_nodes_visited / query | 9363.22 |
| graph_distance_evals / query | 24636.44 |
