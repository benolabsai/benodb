# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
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
| recall@10 | 0.9964 |
| QPS | 781.8 |
| Build time | 3.3s |
| Index size | 29.6 MB |
| p50 latency | 1.27 ms |
| p99 latency | 1.53 ms |
| Pure Index QPS | 1426.9 |
| Pure Index p50 latency | 0.70 ms |
| Pure Index p99 latency | 0.80 ms |
| graph_nodes_visited / query | 11257.36 |
| graph_distance_evals / query | 41789.2 |
