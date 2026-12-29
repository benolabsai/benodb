# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 20000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.8550 |
| QPS | 1470.3 |
| Build time | 1.0s |
| Index size | 28.3 MB |
| p50 latency | 0.68 ms |
| p99 latency | 0.75 ms |
| Pure Index QPS | 1938.6 |
| Pure Index p50 latency | 0.51 ms |
| Pure Index p99 latency | 0.57 ms |
| graph_nodes_visited / query | 11163.52 |
| graph_distance_evals / query | 37455.94 |
