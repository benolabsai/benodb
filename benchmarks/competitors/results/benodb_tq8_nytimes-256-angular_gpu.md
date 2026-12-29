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
| recall@10 | 0.9866 |
| QPS | 1326.1 |
| Build time | 0.9s |
| Index size | 32.1 MB |
| p50 latency | 0.75 ms |
| p99 latency | 0.88 ms |
| Pure Index QPS | 1761.4 |
| Pure Index p50 latency | 0.56 ms |
| Pure Index p99 latency | 0.67 ms |
| graph_nodes_visited / query | 11258.24 |
| graph_distance_evals / query | 40888.19 |
