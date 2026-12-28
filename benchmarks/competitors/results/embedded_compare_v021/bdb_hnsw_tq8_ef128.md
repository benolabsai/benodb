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
| ef_search | 128 |
| refine_factor | 1 |
| recall@10 | 0.9588 |
| QPS | 209.1 |
| Build time | 50.4s |
| Index size | 1472.9 MB |
| p50 latency | 4.33 ms |
| p99 latency | 8.39 ms |
| Pure Index QPS | 242.2 |
| Pure Index p50 latency | 3.62 ms |
| Pure Index p99 latency | 7.59 ms |
| graph_nodes_visited / query | 18089.81 |
| graph_distance_evals / query | 203528.43 |
