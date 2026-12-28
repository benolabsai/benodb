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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9962 |
| QPS | 894.0 |
| Build time | 3.0s |
| Index size | 52.7 MB |
| p50 latency | 1.11 ms |
| p99 latency | 1.26 ms |
| Pure Index QPS | 1693.5 |
| Pure Index p50 latency | 0.59 ms |
| Pure Index p99 latency | 0.67 ms |
| graph_nodes_visited / query | 11258.15 |
| graph_distance_evals / query | 40884.17 |
