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
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9814 |
| QPS | 1530.0 |
| Build time | 1.1s |
| Index size | 29.6 MB |
| p50 latency | 0.65 ms |
| p99 latency | 0.80 ms |
| Pure Index QPS | 2081.5 |
| Pure Index p50 latency | 0.48 ms |
| Pure Index p99 latency | 0.59 ms |
| graph_nodes_visited / query | 11163.72 |
| graph_distance_evals / query | 37383.65 |
