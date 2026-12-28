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
| recall@10 | 0.8642 |
| QPS | 1367.3 |
| Build time | 5.7s |
| Index size | 40.6 MB |
| p50 latency | 0.73 ms |
| p99 latency | 0.87 ms |
| Pure Index QPS | 1760.9 |
| Pure Index p50 latency | 0.57 ms |
| Pure Index p99 latency | 0.68 ms |
| graph_nodes_visited / query | 6190.55 |
| graph_distance_evals / query | 22435.9 |
