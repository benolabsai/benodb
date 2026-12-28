# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 20000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9906 |
| QPS | 1496.8 |
| Build time | 1.3s |
| Index size | 29.6 MB |
| p50 latency | 0.66 ms |
| p99 latency | 0.84 ms |
| Pure Index QPS | 2022.8 |
| Pure Index p50 latency | 0.49 ms |
| Pure Index p99 latency | 0.60 ms |
| graph_nodes_visited / query | 11163.69 |
| graph_distance_evals / query | 37394.69 |
