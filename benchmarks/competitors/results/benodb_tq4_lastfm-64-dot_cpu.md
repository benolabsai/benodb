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
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.7248 |
| QPS | 1570.8 |
| Build time | 6.3s |
| Index size | 12.4 MB |
| p50 latency | 0.63 ms |
| p99 latency | 0.76 ms |
| Pure Index QPS | 2161.7 |
| Pure Index p50 latency | 0.46 ms |
| Pure Index p99 latency | 0.56 ms |
| graph_nodes_visited / query | 3547.88 |
| graph_distance_evals / query | 9069.13 |
