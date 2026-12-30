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
| recall@10 | 0.9890 |
| QPS | 1284.6 |
| Build time | 1.5s |
| Index size | 32.1 MB |
| p50 latency | 0.77 ms |
| p99 latency | 0.99 ms |
| Pure Index QPS | 1620.1 |
| Pure Index p50 latency | 0.61 ms |
| Pure Index p99 latency | 0.77 ms |
| graph_nodes_visited / query | 11257.57 |
| graph_distance_evals / query | 41782.92 |
