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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9556 |
| QPS | 1037.3 |
| Build time | 3.6s |
| Index size | 18.3 MB |
| p50 latency | 0.94 ms |
| p99 latency | 1.33 ms |
| Pure Index QPS | 2175.1 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.59 ms |
| graph_nodes_visited / query | 3605.52 |
| graph_distance_evals / query | 9381.91 |
