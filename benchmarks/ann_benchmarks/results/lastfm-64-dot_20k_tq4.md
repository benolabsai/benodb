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
| QPS | 1282.4 |
| Build time | 3.0s |
| Index size | 17.6 MB |
| p50 latency | 0.77 ms |
| p99 latency | 0.96 ms |
| Pure Index QPS | 1559.6 |
| Pure Index p50 latency | 0.62 ms |
| Pure Index p99 latency | 0.78 ms |
| graph_nodes_visited / query | 3469.9 |
| graph_distance_evals / query | 6823.32 |
