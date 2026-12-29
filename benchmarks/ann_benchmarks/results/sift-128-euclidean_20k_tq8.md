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
| recall@10 | 0.9814 |
| QPS | 1308.6 |
| Build time | 1.2s |
| Index size | 19.3 MB |
| p50 latency | 0.76 ms |
| p99 latency | 0.96 ms |
| Pure Index QPS | 1668.4 |
| Pure Index p50 latency | 0.58 ms |
| Pure Index p99 latency | 0.81 ms |
| graph_nodes_visited / query | 11163.72 |
| graph_distance_evals / query | 37383.65 |
