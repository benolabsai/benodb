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
| QPS | 1661.8 |
| Build time | 1.3s |
| Index size | 29.6 MB |
| p50 latency | 0.60 ms |
| p99 latency | 0.67 ms |
| Pure Index QPS | 2260.5 |
| Pure Index p50 latency | 0.44 ms |
| Pure Index p99 latency | 0.50 ms |
| graph_nodes_visited / query | 11163.69 |
| graph_distance_evals / query | 37394.69 |
