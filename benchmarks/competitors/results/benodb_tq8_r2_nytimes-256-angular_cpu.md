# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9964 |
| QPS | 783.4 |
| Build time | 1.0s |
| Index size | 32.1 MB |
| p50 latency | 1.24 ms |
| p99 latency | 2.06 ms |
| Pure Index QPS | 1665.0 |
| Pure Index p50 latency | 0.59 ms |
| Pure Index p99 latency | 0.85 ms |
| graph_nodes_visited / query | 11258.33 |
| graph_distance_evals / query | 40886.84 |
