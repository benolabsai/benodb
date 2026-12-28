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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.8832 |
| QPS | 1035.8 |
| Build time | 2.5s |
| Index size | 17.6 MB |
| p50 latency | 0.96 ms |
| p99 latency | 1.10 ms |
| Pure Index QPS | 2187.4 |
| Pure Index p50 latency | 0.46 ms |
| Pure Index p99 latency | 0.54 ms |
| graph_nodes_visited / query | 3478.23 |
| graph_distance_evals / query | 6408.55 |
