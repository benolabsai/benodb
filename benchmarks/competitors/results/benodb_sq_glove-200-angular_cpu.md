# ANN-Benchmarks: glove-200-angular

| Metric | Value |
|---|---|
| Dataset | glove-200-angular |
| Train | 20000 x 200 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9528 |
| QPS | 1596.7 |
| Build time | 11.1s |
| Index size | 42.6 MB |
| p50 latency | 0.62 ms |
| p99 latency | 0.76 ms |
| Pure Index QPS | 2180.8 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.55 ms |
| graph_nodes_visited / query | 6191.16 |
| graph_distance_evals / query | 22336.37 |
