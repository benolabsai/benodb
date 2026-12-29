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
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9194 |
| QPS | 1640.9 |
| Build time | 3.4s |
| Index size | 13.1 MB |
| p50 latency | 0.60 ms |
| p99 latency | 0.73 ms |
| Pure Index QPS | 2310.2 |
| Pure Index p50 latency | 0.43 ms |
| Pure Index p99 latency | 0.53 ms |
| graph_nodes_visited / query | 3561.44 |
| graph_distance_evals / query | 9247.8 |
