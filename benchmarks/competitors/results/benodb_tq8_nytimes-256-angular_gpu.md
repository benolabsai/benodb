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
| QPS | 1356.3 |
| Build time | 1.4s |
| Index size | 52.7 MB |
| p50 latency | 0.73 ms |
| p99 latency | 0.82 ms |
| Pure Index QPS | 1746.5 |
| Pure Index p50 latency | 0.57 ms |
| Pure Index p99 latency | 0.64 ms |
| graph_nodes_visited / query | 11258.24 |
| graph_distance_evals / query | 40888.19 |
