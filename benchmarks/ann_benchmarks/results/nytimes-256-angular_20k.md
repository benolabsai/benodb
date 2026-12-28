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
| recall@10 | 0.9960 |
| QPS | 1054.6 |
| Build time | 1.9s |
| Index size | 68.0 MB |
| p50 latency | 0.93 ms |
| p99 latency | 1.21 ms |
| Pure Index QPS | 1267.8 |
| Pure Index p50 latency | 0.77 ms |
| Pure Index p99 latency | 1.03 ms |
| graph_nodes_visited / query | 11258.14 |
| graph_distance_evals / query | 40864.18 |
