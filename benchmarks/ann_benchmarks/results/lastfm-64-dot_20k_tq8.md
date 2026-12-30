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
| refine_factor | 1 |
| recall@10 | 0.9268 |
| QPS | 1303.1 |
| Build time | 5.4s |
| Index size | 13.1 MB |
| p50 latency | 0.76 ms |
| p99 latency | 0.93 ms |
| Pure Index QPS | 1609.0 |
| Pure Index p50 latency | 0.62 ms |
| Pure Index p99 latency | 0.77 ms |
| graph_nodes_visited / query | 3571.76 |
| graph_distance_evals / query | 12183.56 |
