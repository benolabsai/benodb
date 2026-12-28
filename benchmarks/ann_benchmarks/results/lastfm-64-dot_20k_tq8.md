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
| recall@10 | 0.9194 |
| QPS | 1292.7 |
| Build time | 4.0s |
| Index size | 18.3 MB |
| p50 latency | 0.76 ms |
| p99 latency | 0.95 ms |
| Pure Index QPS | 1602.4 |
| Pure Index p50 latency | 0.61 ms |
| Pure Index p99 latency | 0.75 ms |
| graph_nodes_visited / query | 3561.44 |
| graph_distance_evals / query | 9247.8 |
