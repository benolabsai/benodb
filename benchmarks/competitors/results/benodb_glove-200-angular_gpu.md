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
| QPS | 1220.0 |
| Build time | 5.7s |
| Index size | 54.6 MB |
| p50 latency | 0.81 ms |
| p99 latency | 1.25 ms |
| Pure Index QPS | 1557.0 |
| Pure Index p50 latency | 0.63 ms |
| Pure Index p99 latency | 0.98 ms |
| graph_nodes_visited / query | 6191.07 |
| graph_distance_evals / query | 22336.52 |
