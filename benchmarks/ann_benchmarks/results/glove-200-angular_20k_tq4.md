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
| recall@10 | 0.8798 |
| QPS | 1074.4 |
| Build time | 14.2s |
| Index size | 24.6 MB |
| p50 latency | 0.91 ms |
| p99 latency | 1.22 ms |
| Pure Index QPS | 1261.8 |
| Pure Index p50 latency | 0.75 ms |
| Pure Index p99 latency | 1.61 ms |
| graph_nodes_visited / query | 6191.56 |
| graph_distance_evals / query | 25190.78 |
