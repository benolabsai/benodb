# ANN-Benchmarks: glove-200-angular

| Metric | Value |
|---|---|
| Dataset | glove-200-angular |
| Train | 20000 x 200 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9828 |
| QPS | 871.0 |
| Build time | 13.9s |
| Index size | 24.6 MB |
| p50 latency | 1.14 ms |
| p99 latency | 1.33 ms |
| Pure Index QPS | 1665.0 |
| Pure Index p50 latency | 0.60 ms |
| Pure Index p99 latency | 0.75 ms |
| graph_nodes_visited / query | 6693.56 |
| graph_distance_evals / query | 25190.79 |
