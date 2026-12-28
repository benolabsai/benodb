# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 1000000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 128 |
| refine_factor | 1 |
| recall@10 | 0.9724 |
| QPS | 200.2 |
| Build time | 57.2s |
| Index size | 1472.9 MB |
| p50 latency | 4.51 ms |
| p99 latency | 8.92 ms |
| Pure Index QPS | 232.6 |
| Pure Index p50 latency | 3.80 ms |
| Pure Index p99 latency | 8.19 ms |
| graph_nodes_visited / query | 18090.44 |
| graph_distance_evals / query | 203510.28 |
