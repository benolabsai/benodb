# ANN-Benchmarks: glove-200-angular

| Metric | Value |
|---|---|
| Dataset | glove-200-angular |
| Train | 20000 x 200 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9516 |
| QPS | 1260.4 |
| Build time | 3.8s |
| Index size | 26.5 MB |
| p50 latency | 0.78 ms |
| p99 latency | 1.06 ms |
| Pure Index QPS | 1572.7 |
| Pure Index p50 latency | 0.62 ms |
| Pure Index p99 latency | 0.82 ms |
| graph_nodes_visited / query | 6190.96 |
| graph_distance_evals / query | 22329.29 |
