# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 1000000 x 128 |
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
| recall@10 | 0.9710 |
| QPS | 262.6 |
| Build time | 69.9s |
| Index size | 1156.9 MB |
| p50 latency | 3.46 ms |
| p99 latency | 8.83 ms |
| Pure Index QPS | 317.9 |
| Pure Index p50 latency | 2.82 ms |
| Pure Index p99 latency | 7.27 ms |
| graph_nodes_visited / query | 15029.34 |
| graph_distance_evals / query | 155848.37 |
