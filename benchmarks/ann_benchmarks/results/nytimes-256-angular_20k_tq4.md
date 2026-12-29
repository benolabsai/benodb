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
| QPS | 1085.6 |
| Build time | 2.3s |
| Index size | 50.2 MB |
| p50 latency | 0.90 ms |
| p99 latency | 1.29 ms |
| Pure Index QPS | 1327.2 |
| Pure Index p50 latency | 0.73 ms |
| Pure Index p99 latency | 1.11 ms |
| graph_nodes_visited / query | 11258.11 |
| graph_distance_evals / query | 40902.4 |
