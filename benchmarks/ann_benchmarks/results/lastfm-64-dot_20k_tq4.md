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
| recall@10 | 0.7254 |
| QPS | 1253.9 |
| Build time | 6.5s |
| Index size | 12.4 MB |
| p50 latency | 0.79 ms |
| p99 latency | 0.99 ms |
| Pure Index QPS | 1555.2 |
| Pure Index p50 latency | 0.64 ms |
| Pure Index p99 latency | 0.81 ms |
| graph_nodes_visited / query | 3572.22 |
| graph_distance_evals / query | 9343.36 |
