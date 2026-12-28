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
| QPS | 1703.5 |
| Build time | 3.6s |
| Index size | 18.3 MB |
| p50 latency | 0.58 ms |
| p99 latency | 0.68 ms |
| Pure Index QPS | 2366.6 |
| Pure Index p50 latency | 0.42 ms |
| Pure Index p99 latency | 0.49 ms |
| graph_nodes_visited / query | 3561.44 |
| graph_distance_evals / query | 9247.8 |
