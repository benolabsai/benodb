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
| recall@10 | 0.9586 |
| QPS | 780.7 |
| Build time | 5.2s |
| Index size | 40.6 MB |
| p50 latency | 1.27 ms |
| p99 latency | 1.44 ms |
| Pure Index QPS | 1744.2 |
| Pure Index p50 latency | 0.57 ms |
| Pure Index p99 latency | 0.71 ms |
| graph_nodes_visited / query | 6698.8 |
| graph_distance_evals / query | 22436.47 |
