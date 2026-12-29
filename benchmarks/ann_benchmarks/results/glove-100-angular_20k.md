# ANN-Benchmarks: glove-100-angular

| Metric | Value |
|---|---|
| Dataset | glove-100-angular |
| Train | 20000 x 100 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9914 |
| QPS | 1224.1 |
| Build time | 1.6s |
| Index size | 22.5 MB |
| p50 latency | 0.80 ms |
| p99 latency | 1.03 ms |
| Pure Index QPS | 1539.4 |
| Pure Index p50 latency | 0.64 ms |
| Pure Index p99 latency | 0.83 ms |
| graph_nodes_visited / query | 7996.06 |
| graph_distance_evals / query | 32848.07 |
