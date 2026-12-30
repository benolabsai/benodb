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
| recall@10 | 1.0000 |
| QPS | 1428.4 |
| Build time | 1.2s |
| Index size | 27.0 MB |
| p50 latency | 0.69 ms |
| p99 latency | 0.85 ms |
| Pure Index QPS | 1832.7 |
| Pure Index p50 latency | 0.54 ms |
| Pure Index p99 latency | 0.67 ms |
| graph_nodes_visited / query | 11162.78 |
| graph_distance_evals / query | 39322.37 |
