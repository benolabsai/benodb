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
| QPS | 938.5 |
| Build time | 3.1s |
| Index size | 179.7 MB |
| p50 latency | 1.06 ms |
| p99 latency | 1.28 ms |
| Pure Index QPS | 1535.8 |
| Pure Index p50 latency | 0.64 ms |
| Pure Index p99 latency | 0.83 ms |
| graph_nodes_visited / query | 8468.4 |
| graph_distance_evals / query | 24176.67 |
