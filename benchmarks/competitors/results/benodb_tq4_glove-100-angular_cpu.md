# ANN-Benchmarks: glove-100-angular

| Metric | Value |
|---|---|
| Dataset | glove-100-angular |
| Train | 20000 x 100 |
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
| recall@10 | 0.8702 |
| QPS | 1465.5 |
| Build time | 1.2s |
| Index size | 23.6 MB |
| p50 latency | 0.68 ms |
| p99 latency | 0.78 ms |
| Pure Index QPS | 1933.7 |
| Pure Index p50 latency | 0.52 ms |
| Pure Index p99 latency | 0.59 ms |
| graph_nodes_visited / query | 7996.38 |
| graph_distance_evals / query | 32939.87 |
