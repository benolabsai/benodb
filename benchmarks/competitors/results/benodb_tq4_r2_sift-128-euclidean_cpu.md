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
| recall@10 | 0.9900 |
| QPS | 971.8 |
| Build time | 1.1s |
| Index size | 28.3 MB |
| p50 latency | 1.01 ms |
| p99 latency | 1.37 ms |
| Pure Index QPS | 1832.0 |
| Pure Index p50 latency | 0.53 ms |
| Pure Index p99 latency | 0.66 ms |
| graph_nodes_visited / query | 11170.53 |
| graph_distance_evals / query | 37456.16 |
