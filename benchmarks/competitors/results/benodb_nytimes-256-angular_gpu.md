# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9960 |
| QPS | 932.8 |
| Build time | 1.3s |
| Index size | 47.5 MB |
| p50 latency | 1.06 ms |
| p99 latency | 1.33 ms |
| Pure Index QPS | 1163.2 |
| Pure Index p50 latency | 0.85 ms |
| Pure Index p99 latency | 1.06 ms |
| graph_nodes_visited / query | 11258.14 |
| graph_distance_evals / query | 40864.18 |
