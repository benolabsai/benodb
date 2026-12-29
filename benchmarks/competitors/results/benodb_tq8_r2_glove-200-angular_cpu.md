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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9594 |
| QPS | 997.5 |
| Build time | 3.3s |
| Index size | 26.5 MB |
| p50 latency | 0.99 ms |
| p99 latency | 1.21 ms |
| Pure Index QPS | 2184.9 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.55 ms |
| graph_nodes_visited / query | 6684.53 |
| graph_distance_evals / query | 22330.26 |
