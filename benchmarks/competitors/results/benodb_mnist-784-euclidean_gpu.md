# ANN-Benchmarks: mnist-784-euclidean

| Metric | Value |
|---|---|
| Dataset | mnist-784-euclidean |
| Train | 20000 x 784 |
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
| recall@10 | 0.9892 |
| QPS | 770.8 |
| Build time | 2.5s |
| Index size | 194.9 MB |
| p50 latency | 1.30 ms |
| p99 latency | 1.55 ms |
| Pure Index QPS | 1238.1 |
| Pure Index p50 latency | 0.81 ms |
| Pure Index p99 latency | 1.00 ms |
| graph_nodes_visited / query | 6418.08 |
| graph_distance_evals / query | 19413.57 |
