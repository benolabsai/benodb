# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 1000000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9992 |
| QPS | 156.8 |
| Build time | 116.0s |
| Index size | 1715.9 MB |
| p50 latency | 5.28 ms |
| p99 latency | 20.20 ms |
| Pure Index QPS | 173.6 |
| Pure Index p50 latency | 4.79 ms |
| Pure Index p99 latency | 19.34 ms |
| graph_nodes_visited / query | 11841.47 |
| graph_distance_evals / query | 145347.09 |
