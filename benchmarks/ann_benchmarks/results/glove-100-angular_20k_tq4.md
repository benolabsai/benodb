# ANN-Benchmarks: glove-100-angular

| Metric | Value |
|---|---|
| Dataset | glove-100-angular |
| Train | 20000 x 100 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.8748 |
| QPS | 1272.2 |
| Build time | 2.7s |
| Index size | 15.6 MB |
| p50 latency | 0.76 ms |
| p99 latency | 1.02 ms |
| Pure Index QPS | 1598.4 |
| Pure Index p50 latency | 0.62 ms |
| Pure Index p99 latency | 0.79 ms |
| graph_nodes_visited / query | 7996.44 |
| graph_distance_evals / query | 37180.8 |
