# ANN-Benchmarks: fashion-mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | fashion-mnist-784-euclidean |
| Train | 20000 x 784 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9976 |
| QPS | 744.1 |
| Build time | 2.0s |
| Index size | 132.1 MB |
| p50 latency | 1.33 ms |
| p99 latency | 1.96 ms |
| Pure Index QPS | 882.5 |
| Pure Index p50 latency | 1.11 ms |
| Pure Index p99 latency | 1.87 ms |
| graph_nodes_visited / query | 8980.68 |
| graph_distance_evals / query | 23540.86 |
