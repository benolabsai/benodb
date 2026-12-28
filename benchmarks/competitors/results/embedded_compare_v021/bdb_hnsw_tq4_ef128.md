# ANN-Benchmarks: sift-128-euclidean

| Metric | Value |
|---|---|
| Dataset | sift-128-euclidean |
| Train | 1000000 x 128 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 128 |
| refine_factor | 1 |
| recall@10 | 0.8032 |
| QPS | 205.4 |
| Build time | 44.6s |
| Index size | 1410.9 MB |
| p50 latency | 4.24 ms |
| p99 latency | 8.60 ms |
| Pure Index QPS | 241.4 |
| Pure Index p50 latency | 3.75 ms |
| Pure Index p99 latency | 7.78 ms |
| graph_nodes_visited / query | 18090.05 |
| graph_distance_evals / query | 205155.69 |
