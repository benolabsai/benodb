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
| recall@10 | 0.9942 |
| QPS | 161.3 |
| Build time | 94.8s |
| Index size | 1715.9 MB |
| p50 latency | 5.18 ms |
| p99 latency | 20.35 ms |
| Pure Index QPS | 179.4 |
| Pure Index p50 latency | 4.53 ms |
| Pure Index p99 latency | 18.78 ms |
| graph_nodes_visited / query | 11844.92 |
| graph_distance_evals / query | 123762.6 |
