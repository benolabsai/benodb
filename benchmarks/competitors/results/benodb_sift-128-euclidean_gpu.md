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
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9970 |
| QPS | 1527.8 |
| Build time | 0.8s |
| Index size | 27.0 MB |
| p50 latency | 0.65 ms |
| p99 latency | 0.75 ms |
| Pure Index QPS | 2027.2 |
| Pure Index p50 latency | 0.49 ms |
| Pure Index p99 latency | 0.57 ms |
| graph_nodes_visited / query | 11163.84 |
| graph_distance_evals / query | 37400.73 |
