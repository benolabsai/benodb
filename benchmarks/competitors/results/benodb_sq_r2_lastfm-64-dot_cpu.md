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
| recall@10 | 0.9922 |
| QPS | 1097.8 |
| Build time | 5.0s |
| Index size | 18.2 MB |
| p50 latency | 0.91 ms |
| p99 latency | 1.06 ms |
| Pure Index QPS | 2288.1 |
| Pure Index p50 latency | 0.43 ms |
| Pure Index p99 latency | 0.52 ms |
| graph_nodes_visited / query | 3640.67 |
| graph_distance_evals / query | 9323.82 |
