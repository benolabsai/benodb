# ANN-Benchmarks: lastfm-64-dot

| Metric | Value |
|---|---|
| Dataset | lastfm-64-dot |
| Train | 20000 x 65 |
| Queries | 500 |
| k | 10 |
| Metric | inner_product |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9556 |
| QPS | 1033.6 |
| Build time | 3.6s |
| Index size | 13.1 MB |
| p50 latency | 0.96 ms |
| p99 latency | 1.20 ms |
| Pure Index QPS | 2334.7 |
| Pure Index p50 latency | 0.43 ms |
| Pure Index p99 latency | 0.50 ms |
| graph_nodes_visited / query | 3605.52 |
| graph_distance_evals / query | 9381.91 |
