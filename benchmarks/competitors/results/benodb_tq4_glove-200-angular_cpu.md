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
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.8798 |
| QPS | 1301.5 |
| Build time | 13.6s |
| Index size | 24.6 MB |
| p50 latency | 0.77 ms |
| p99 latency | 0.90 ms |
| Pure Index QPS | 1683.8 |
| Pure Index p50 latency | 0.59 ms |
| Pure Index p99 latency | 0.71 ms |
| graph_nodes_visited / query | 6191.56 |
| graph_distance_evals / query | 25190.78 |
