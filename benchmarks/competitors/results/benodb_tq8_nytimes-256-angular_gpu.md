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
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9890 |
| QPS | 1376.8 |
| Build time | 1.1s |
| Index size | 32.1 MB |
| p50 latency | 0.72 ms |
| p99 latency | 0.80 ms |
| Pure Index QPS | 1800.3 |
| Pure Index p50 latency | 0.55 ms |
| Pure Index p99 latency | 0.62 ms |
| graph_nodes_visited / query | 11257.57 |
| graph_distance_evals / query | 41782.92 |
