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
| recall@10 | 0.9516 |
| QPS | 1619.3 |
| Build time | 3.8s |
| Index size | 42.6 MB |
| p50 latency | 0.61 ms |
| p99 latency | 0.73 ms |
| Pure Index QPS | 2209.0 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.55 ms |
| graph_nodes_visited / query | 6190.96 |
| graph_distance_evals / query | 22329.29 |
