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
| QPS | 1124.9 |
| Build time | 2.2s |
| Index size | 147.9 MB |
| p50 latency | 0.88 ms |
| p99 latency | 1.02 ms |
| Pure Index QPS | 1953.9 |
| Pure Index p50 latency | 0.50 ms |
| Pure Index p99 latency | 0.59 ms |
| graph_nodes_visited / query | 10409.64 |
| graph_distance_evals / query | 27420.48 |
