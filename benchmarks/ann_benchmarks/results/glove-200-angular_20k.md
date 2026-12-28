# ANN-Benchmarks: glove-200-angular

| Metric | Value |
|---|---|
| Dataset | glove-200-angular |
| Train | 20000 x 200 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9592 |
| QPS | 1031.5 |
| Build time | 5.7s |
| Index size | 54.6 MB |
| p50 latency | 0.96 ms |
| p99 latency | 1.23 ms |
| Pure Index QPS | 1232.7 |
| Pure Index p50 latency | 0.80 ms |
| Pure Index p99 latency | 1.06 ms |
| graph_nodes_visited / query | 6191.07 |
| graph_distance_evals / query | 22336.52 |
