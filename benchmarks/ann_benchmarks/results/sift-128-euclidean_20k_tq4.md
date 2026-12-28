# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 20000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.8550 |
| QPS | 1247.5 |
| Build time | 1.2s |
| Index size | 28.3 MB |
| p50 latency | 0.75 ms |
| p99 latency | 1.58 ms |
| Pure Index QPS | 1546.3 |
| Pure Index p50 latency | 0.61 ms |
| Pure Index p99 latency | 1.21 ms |
| graph_nodes_visited / query | 11163.52 |
| graph_distance_evals / query | 37455.94 |
