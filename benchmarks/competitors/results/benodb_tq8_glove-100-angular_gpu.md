# ANN-Benchmarks: glove-100-angular

| Metric | Value |
|---|---|
| Dataset | glove-100-angular |
| Train | 20000 x 100 |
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
| recall@10 | 0.9770 |
| QPS | 1591.7 |
| Build time | 1.1s |
| Index size | 16.6 MB |
| p50 latency | 0.62 ms |
| p99 latency | 0.75 ms |
| Pure Index QPS | 2186.9 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.55 ms |
| graph_nodes_visited / query | 7996.05 |
| graph_distance_evals / query | 32843.94 |
