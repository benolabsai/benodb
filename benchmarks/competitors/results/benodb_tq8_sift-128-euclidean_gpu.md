# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 20000 x 128 |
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
| recall@10 | 0.9814 |
| QPS | 1556.9 |
| Build time | 0.9s |
| Index size | 29.6 MB |
| p50 latency | 0.63 ms |
| p99 latency | 0.81 ms |
| Pure Index QPS | 2154.4 |
| Pure Index p50 latency | 0.46 ms |
| Pure Index p99 latency | 0.55 ms |
| graph_nodes_visited / query | 11163.72 |
| graph_distance_evals / query | 37383.65 |
