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
| QPS | 1137.9 |
| Build time | 1.6s |
| Index size | 22.5 MB |
| p50 latency | 0.85 ms |
| p99 latency | 1.27 ms |
| Pure Index QPS | 1411.7 |
| Pure Index p50 latency | 0.69 ms |
| Pure Index p99 latency | 0.94 ms |
| graph_nodes_visited / query | 7996.06 |
| graph_distance_evals / query | 32848.07 |
