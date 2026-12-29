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
| QPS | 1179.7 |
| Build time | 4.7s |
| Index size | 16.9 MB |
| p50 latency | 0.83 ms |
| p99 latency | 1.08 ms |
| Pure Index QPS | 1468.1 |
| Pure Index p50 latency | 0.67 ms |
| Pure Index p99 latency | 0.89 ms |
| graph_nodes_visited / query | 3583.12 |
| graph_distance_evals / query | 9218.58 |
