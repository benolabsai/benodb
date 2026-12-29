# ANN-Benchmarks: lastfm-64-dot

| Metric | Value |
|---|---|
| Dataset | lastfm-64-dot |
| Train | 20000 x 65 |
| Queries | 500 |
| k | 10 |
| Metric | inner_product |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 1.0000 |
| QPS | 1228.9 |
| Build time | 8.4s |
| Index size | 16.9 MB |
| p50 latency | 0.80 ms |
| p99 latency | 1.00 ms |
| Pure Index QPS | 1496.6 |
| Pure Index p50 latency | 0.66 ms |
| Pure Index p99 latency | 0.83 ms |
| graph_nodes_visited / query | 3576.13 |
| graph_distance_evals / query | 10943.38 |
