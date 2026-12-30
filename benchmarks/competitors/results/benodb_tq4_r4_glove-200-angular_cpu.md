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
| refine_factor | 4 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9864 |
| QPS | 712.5 |
| Build time | 13.6s |
| Index size | 24.6 MB |
| p50 latency | 1.40 ms |
| p99 latency | 1.57 ms |
| Pure Index QPS | 1627.1 |
| Pure Index p50 latency | 0.61 ms |
| Pure Index p99 latency | 0.76 ms |
| graph_nodes_visited / query | 6707.56 |
| graph_distance_evals / query | 25190.79 |
