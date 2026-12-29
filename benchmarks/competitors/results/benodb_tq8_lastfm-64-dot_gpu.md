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
| QPS | 1741.8 |
| Build time | 3.3s |
| Index size | 13.1 MB |
| p50 latency | 0.57 ms |
| p99 latency | 0.67 ms |
| Pure Index QPS | 2401.8 |
| Pure Index p50 latency | 0.42 ms |
| Pure Index p99 latency | 0.48 ms |
| graph_nodes_visited / query | 3561.44 |
| graph_distance_evals / query | 9247.8 |
