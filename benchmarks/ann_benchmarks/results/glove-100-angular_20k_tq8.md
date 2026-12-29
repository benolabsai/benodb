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
| recall@10 | 0.9844 |
| QPS | 1355.3 |
| Build time | 1.7s |
| Index size | 16.6 MB |
| p50 latency | 0.73 ms |
| p99 latency | 0.94 ms |
| Pure Index QPS | 1707.9 |
| Pure Index p50 latency | 0.57 ms |
| Pure Index p99 latency | 0.72 ms |
| graph_nodes_visited / query | 7996.4 |
| graph_distance_evals / query | 37129.48 |
