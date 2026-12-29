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
| refine_factor | 4 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9974 |
| QPS | 735.8 |
| Build time | 0.8s |
| Index size | 18.1 MB |
| p50 latency | 1.35 ms |
| p99 latency | 1.57 ms |
| Pure Index QPS | 1829.5 |
| Pure Index p50 latency | 0.54 ms |
| Pure Index p99 latency | 0.63 ms |
| graph_nodes_visited / query | 11210.51 |
| graph_distance_evals / query | 37456.72 |
