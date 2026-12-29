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
| recall@10 | 0.9878 |
| QPS | 1582.7 |
| Build time | 4.5s |
| Index size | 16.5 MB |
| p50 latency | 0.63 ms |
| p99 latency | 0.72 ms |
| Pure Index QPS | 2208.1 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.52 ms |
| graph_nodes_visited / query | 7996.42 |
| graph_distance_evals / query | 37124.54 |
