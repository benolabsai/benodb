# ANN-Benchmarks: glove-200-angular

| Metric | Value |
|---|---|
| Dataset | glove-200-angular |
| Train | 20000 x 200 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9778 |
| QPS | 1292.8 |
| Build time | 5.2s |
| Index size | 26.5 MB |
| p50 latency | 0.77 ms |
| p99 latency | 0.92 ms |
| Pure Index QPS | 1591.6 |
| Pure Index p50 latency | 0.63 ms |
| Pure Index p99 latency | 0.78 ms |
| graph_nodes_visited / query | 6191.81 |
| graph_distance_evals / query | 25143.74 |
