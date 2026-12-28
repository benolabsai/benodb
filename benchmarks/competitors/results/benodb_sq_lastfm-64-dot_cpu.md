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
| QPS | 1733.2 |
| Build time | 4.9s |
| Index size | 18.2 MB |
| p50 latency | 0.57 ms |
| p99 latency | 0.67 ms |
| Pure Index QPS | 2428.7 |
| Pure Index p50 latency | 0.41 ms |
| Pure Index p99 latency | 0.51 ms |
| graph_nodes_visited / query | 3570.72 |
| graph_distance_evals / query | 9322.94 |
