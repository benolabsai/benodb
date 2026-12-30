# ANN-Benchmarks: glove-200-angular

| Metric | Value |
|---|---|
| Dataset | glove-200-angular |
| Train | 20000 x 200 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9880 |
| QPS | 985.3 |
| Build time | 40.1s |
| Index size | 26.5 MB |
| p50 latency | 1.01 ms |
| p99 latency | 1.13 ms |
| Pure Index QPS | 2055.9 |
| Pure Index p50 latency | 0.48 ms |
| Pure Index p99 latency | 0.59 ms |
| graph_nodes_visited / query | 6693.7 |
| graph_distance_evals / query | 25144.15 |
