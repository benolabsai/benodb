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
| recall@10 | 0.9132 |
| QPS | 1176.0 |
| Build time | 3.3s |
| Index size | 29.6 MB |
| p50 latency | 0.84 ms |
| p99 latency | 1.06 ms |
| Pure Index QPS | 1438.7 |
| Pure Index p50 latency | 0.69 ms |
| Pure Index p99 latency | 0.87 ms |
| graph_nodes_visited / query | 11257.36 |
| graph_distance_evals / query | 41791.72 |
