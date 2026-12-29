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
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9114 |
| QPS | 1070.8 |
| Build time | 2.0s |
| Index size | 50.2 MB |
| p50 latency | 0.92 ms |
| p99 latency | 1.10 ms |
| Pure Index QPS | 1341.5 |
| Pure Index p50 latency | 0.74 ms |
| Pure Index p99 latency | 0.90 ms |
| graph_nodes_visited / query | 11258.13 |
| graph_distance_evals / query | 40897.67 |
