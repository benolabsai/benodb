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
| ef_search | 128 |
| refine_factor | 1 |
| recall@10 | 0.9816 |
| QPS | 94.6 |
| Build time | 47.4s |
| Index size | 1856.9 MB |
| p50 latency | 9.59 ms |
| p99 latency | 20.51 ms |
| Pure Index QPS | 103.4 |
| Pure Index p50 latency | 8.70 ms |
| Pure Index p99 latency | 19.55 ms |
| graph_nodes_visited / query | 18091.46 |
| graph_distance_evals / query | 203520.04 |
