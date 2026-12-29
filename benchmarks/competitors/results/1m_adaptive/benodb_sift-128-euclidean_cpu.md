# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 1000000 x 128 |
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
| recall@10 | 0.9844 |
| QPS | 215.9 |
| Build time | 59.3s |
| Index size | 1343.7 MB |
| p50 latency | 4.05 ms |
| p99 latency | 12.60 ms |
| Pure Index QPS | 252.3 |
| Pure Index p50 latency | 3.36 ms |
| Pure Index p99 latency | 11.41 ms |
| Peak RSS HWM | 3614 MB |
| graph_nodes_visited / query | 11843.27 |
| graph_distance_evals / query | 109073.81 |
