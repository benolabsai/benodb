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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.8994 |
| QPS | 1007.3 |
| Build time | 6.0s |
| Index size | 12.4 MB |
| p50 latency | 0.99 ms |
| p99 latency | 1.18 ms |
| Pure Index QPS | 2198.7 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.54 ms |
| graph_nodes_visited / query | 3619.88 |
| graph_distance_evals / query | 9069.15 |
