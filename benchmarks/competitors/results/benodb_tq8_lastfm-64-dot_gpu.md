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
| recall@10 | 0.9268 |
| QPS | 1677.3 |
| Build time | 5.3s |
| Index size | 13.1 MB |
| p50 latency | 0.59 ms |
| p99 latency | 0.70 ms |
| Pure Index QPS | 2260.8 |
| Pure Index p50 latency | 0.44 ms |
| Pure Index p99 latency | 0.53 ms |
| graph_nodes_visited / query | 3571.76 |
| graph_distance_evals / query | 12183.56 |
