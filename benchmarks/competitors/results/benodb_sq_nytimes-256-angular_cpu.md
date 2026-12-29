# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9892 |
| QPS | 1312.5 |
| Build time | 2.4s |
| Index size | 32.1 MB |
| p50 latency | 0.75 ms |
| p99 latency | 0.91 ms |
| Pure Index QPS | 1700.9 |
| Pure Index p50 latency | 0.58 ms |
| Pure Index p99 latency | 0.68 ms |
| graph_nodes_visited / query | 11258.15 |
| graph_distance_evals / query | 40884.17 |
