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
| recall@10 | 0.9836 |
| QPS | 1594.6 |
| Build time | 0.9s |
| Index size | 19.3 MB |
| p50 latency | 0.62 ms |
| p99 latency | 0.70 ms |
| Pure Index QPS | 2206.5 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.52 ms |
| graph_nodes_visited / query | 11162.58 |
| graph_distance_evals / query | 39332.8 |
