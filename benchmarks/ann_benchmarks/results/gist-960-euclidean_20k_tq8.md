# ANN-Benchmarks: gist-960-euclidean

| Metric | Value |
|---|---|
| Dataset | gist-960-euclidean |
| Train | 20000 x 960 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9352 |
| QPS | 878.7 |
| Build time | 3.7s |
| Index size | 179.7 MB |
| p50 latency | 1.11 ms |
| p99 latency | 1.50 ms |
| Pure Index QPS | 1451.3 |
| Pure Index p50 latency | 0.67 ms |
| Pure Index p99 latency | 0.93 ms |
| graph_nodes_visited / query | 8468.4 |
| graph_distance_evals / query | 24176.67 |
