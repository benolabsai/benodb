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
| recall@10 | 0.9208 |
| QPS | 1741.0 |
| Build time | 3.5s |
| Index size | 18.3 MB |
| p50 latency | 0.57 ms |
| p99 latency | 0.67 ms |
| Pure Index QPS | 2338.1 |
| Pure Index p50 latency | 0.42 ms |
| Pure Index p99 latency | 0.51 ms |
| graph_nodes_visited / query | 3536.5 |
| graph_distance_evals / query | 9381.3 |
