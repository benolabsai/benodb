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
| recall@10 | 0.9770 |
| QPS | 1290.2 |
| Build time | 1.5s |
| Index size | 24.6 MB |
| p50 latency | 0.76 ms |
| p99 latency | 1.09 ms |
| Pure Index QPS | 1626.2 |
| Pure Index p50 latency | 0.60 ms |
| Pure Index p99 latency | 0.83 ms |
| graph_nodes_visited / query | 7996.05 |
| graph_distance_evals / query | 32843.94 |
