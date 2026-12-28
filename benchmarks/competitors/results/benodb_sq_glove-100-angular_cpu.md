# ANN-Benchmarks: glove-100-angular

| Metric | Value |
|---|---|
| Dataset | glove-100-angular |
| Train | 20000 x 100 |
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
| recall@10 | 0.9796 |
| QPS | 1583.6 |
| Build time | 1.9s |
| Index size | 24.5 MB |
| p50 latency | 0.63 ms |
| p99 latency | 0.72 ms |
| Pure Index QPS | 2168.4 |
| Pure Index p50 latency | 0.46 ms |
| Pure Index p99 latency | 0.54 ms |
| graph_nodes_visited / query | 7996.18 |
| graph_distance_evals / query | 32841.52 |
