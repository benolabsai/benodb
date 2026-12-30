# ANN-Benchmarks: lastfm-64-dot

| Metric | Value |
|---|---|
| Dataset | lastfm-64-dot |
| Train | 20000 x 65 |
| Queries | 500 |
| k | 10 |
| Metric | inner_product |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9996 |
| QPS | 1069.7 |
| Build time | 11.3s |
| Index size | 13.0 MB |
| p50 latency | 0.93 ms |
| p99 latency | 1.05 ms |
| Pure Index QPS | 2362.5 |
| Pure Index p50 latency | 0.42 ms |
| Pure Index p99 latency | 0.50 ms |
| graph_nodes_visited / query | 3626.2 |
| graph_distance_evals / query | 10996.37 |
