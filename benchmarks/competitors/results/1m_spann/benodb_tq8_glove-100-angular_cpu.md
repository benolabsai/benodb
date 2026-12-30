# ANN-Benchmarks: glove-100-angular

| Metric | Value |
|---|---|
| Dataset | glove-100-angular |
| Train | 1183514 x 100 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9708 |
| QPS | 199.4 |
| Build time | 118.7s |
| Index size | 1165.9 MB |
| p50 latency | 4.37 ms |
| p99 latency | 9.39 ms |
| Pure Index QPS | 231.9 |
| Pure Index p50 latency | 3.70 ms |
| Pure Index p99 latency | 8.54 ms |
| graph_nodes_visited / query | 17755.36 |
| graph_distance_evals / query | 303205.75 |
