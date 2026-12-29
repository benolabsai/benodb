# ANN-Benchmarks: glove-200-angular

| Metric | Value |
|---|---|
| Dataset | glove-200-angular |
| Train | 20000 x 200 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.8642 |
| QPS | 1011.2 |
| Build time | 5.6s |
| Index size | 24.6 MB |
| p50 latency | 0.93 ms |
| p99 latency | 2.23 ms |
| Pure Index QPS | 1198.1 |
| Pure Index p50 latency | 0.76 ms |
| Pure Index p99 latency | 2.14 ms |
| graph_nodes_visited / query | 6190.55 |
| graph_distance_evals / query | 22435.9 |
