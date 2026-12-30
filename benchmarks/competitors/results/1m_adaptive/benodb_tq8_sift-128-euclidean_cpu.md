# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 1000000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9616 |
| QPS | 333.1 |
| Build time | 45.6s |
| Index size | 959.7 MB |
| p50 latency | 2.82 ms |
| p99 latency | 5.91 ms |
| Pure Index QPS | 428.0 |
| Pure Index p50 latency | 2.12 ms |
| Pure Index p99 latency | 4.87 ms |
| Peak RSS HWM | 3643 MB |
| graph_nodes_visited / query | 15026.77 |
| graph_distance_evals / query | 137513.4 |
