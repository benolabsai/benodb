# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 20000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9970 |
| QPS | 1124.0 |
| Build time | 1.1s |
| Index size | 27.0 MB |
| p50 latency | 0.83 ms |
| p99 latency | 2.87 ms |
| Pure Index QPS | 1401.2 |
| Pure Index p50 latency | 0.65 ms |
| Pure Index p99 latency | 2.03 ms |
| graph_nodes_visited / query | 11163.84 |
| graph_distance_evals / query | 37400.73 |
