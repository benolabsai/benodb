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
| QPS | 1211.1 |
| Build time | 4.3s |
| Index size | 26.5 MB |
| p50 latency | 0.80 ms |
| p99 latency | 1.21 ms |
| Pure Index QPS | 1518.0 |
| Pure Index p50 latency | 0.65 ms |
| Pure Index p99 latency | 0.92 ms |
| graph_nodes_visited / query | 6190.96 |
| graph_distance_evals / query | 22329.29 |
