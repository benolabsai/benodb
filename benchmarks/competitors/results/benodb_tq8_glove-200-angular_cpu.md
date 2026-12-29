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
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9778 |
| QPS | 1535.0 |
| Build time | 4.8s |
| Index size | 26.5 MB |
| p50 latency | 0.65 ms |
| p99 latency | 0.77 ms |
| Pure Index QPS | 2116.4 |
| Pure Index p50 latency | 0.47 ms |
| Pure Index p99 latency | 0.58 ms |
| graph_nodes_visited / query | 6191.81 |
| graph_distance_evals / query | 25143.74 |
