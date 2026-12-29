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
| recall@10 | 0.9112 |
| QPS | 1190.3 |
| Build time | 1.6s |
| Index size | 29.6 MB |
| p50 latency | 0.83 ms |
| p99 latency | 1.08 ms |
| Pure Index QPS | 1456.9 |
| Pure Index p50 latency | 0.67 ms |
| Pure Index p99 latency | 0.91 ms |
| graph_nodes_visited / query | 11258.11 |
| graph_distance_evals / query | 40902.4 |
