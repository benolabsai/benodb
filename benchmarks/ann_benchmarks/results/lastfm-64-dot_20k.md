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
| recall@10 | 0.9914 |
| QPS | 1283.0 |
| Build time | 4.4s |
| Index size | 16.9 MB |
| p50 latency | 0.77 ms |
| p99 latency | 0.93 ms |
| Pure Index QPS | 1595.4 |
| Pure Index p50 latency | 0.62 ms |
| Pure Index p99 latency | 0.79 ms |
| graph_nodes_visited / query | 3583.12 |
| graph_distance_evals / query | 9218.58 |
