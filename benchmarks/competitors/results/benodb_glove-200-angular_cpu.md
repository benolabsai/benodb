# ANN-Benchmarks: glove-200-angular

| Metric | Value |
|---|---|
| Dataset | glove-200-angular |
| Train | 20000 x 200 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9592 |
| QPS | 1242.1 |
| Build time | 5.1s |
| Index size | 54.6 MB |
| p50 latency | 0.80 ms |
| p99 latency | 0.99 ms |
| Pure Index QPS | 1582.9 |
| Pure Index p50 latency | 0.63 ms |
| Pure Index p99 latency | 0.82 ms |
| graph_nodes_visited / query | 6191.07 |
| graph_distance_evals / query | 22336.52 |
