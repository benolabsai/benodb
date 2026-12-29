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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9924 |
| QPS | 912.8 |
| Build time | 1.4s |
| Index size | 18.1 MB |
| p50 latency | 1.10 ms |
| p99 latency | 1.27 ms |
| Pure Index QPS | 1814.3 |
| Pure Index p50 latency | 0.55 ms |
| Pure Index p99 latency | 0.63 ms |
| graph_nodes_visited / query | 11169.44 |
| graph_distance_evals / query | 39404.64 |
