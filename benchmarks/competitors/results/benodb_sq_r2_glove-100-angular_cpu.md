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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9910 |
| QPS | 1024.6 |
| Build time | 1.7s |
| Index size | 24.5 MB |
| p50 latency | 0.97 ms |
| p99 latency | 1.17 ms |
| Pure Index QPS | 2162.2 |
| Pure Index p50 latency | 0.46 ms |
| Pure Index p99 latency | 0.55 ms |
| graph_nodes_visited / query | 8103.18 |
| graph_distance_evals / query | 32841.61 |
