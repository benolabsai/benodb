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
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9832 |
| QPS | 1745.4 |
| Build time | 4.8s |
| Index size | 13.0 MB |
| p50 latency | 0.57 ms |
| p99 latency | 0.68 ms |
| Pure Index QPS | 2459.0 |
| Pure Index p50 latency | 0.40 ms |
| Pure Index p99 latency | 0.52 ms |
| graph_nodes_visited / query | 3570.72 |
| graph_distance_evals / query | 9322.94 |
