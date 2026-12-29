# ANN-Benchmarks: lastfm-64-dot

| Metric | Value |
|---|---|
| Dataset | lastfm-64-dot |
| Train | 20000 x 65 |
| Queries | 500 |
| k | 10 |
| Metric | inner_product |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.7158 |
| QPS | 1209.7 |
| Build time | 3.0s |
| Index size | 12.4 MB |
| p50 latency | 0.81 ms |
| p99 latency | 1.07 ms |
| Pure Index QPS | 1502.2 |
| Pure Index p50 latency | 0.65 ms |
| Pure Index p99 latency | 0.86 ms |
| graph_nodes_visited / query | 3469.9 |
| graph_distance_evals / query | 6823.32 |
