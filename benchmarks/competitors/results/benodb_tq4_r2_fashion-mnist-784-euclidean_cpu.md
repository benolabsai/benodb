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
| QPS | 616.2 |
| Build time | 3.0s |
| Index size | 140.1 MB |
| p50 latency | 1.61 ms |
| p99 latency | 1.90 ms |
| Pure Index QPS | 1231.1 |
| Pure Index p50 latency | 0.81 ms |
| Pure Index p99 latency | 0.97 ms |
| graph_nodes_visited / query | 10491.13 |
| graph_distance_evals / query | 27217.1 |
