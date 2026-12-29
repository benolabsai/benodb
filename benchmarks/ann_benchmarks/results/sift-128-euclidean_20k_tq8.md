# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 20000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9836 |
| QPS | 1514.5 |
| Build time | 1.1s |
| Index size | 19.3 MB |
| p50 latency | 0.65 ms |
| p99 latency | 0.84 ms |
| Pure Index QPS | 1965.9 |
| Pure Index p50 latency | 0.50 ms |
| Pure Index p99 latency | 0.65 ms |
| graph_nodes_visited / query | 11162.58 |
| graph_distance_evals / query | 39332.8 |
