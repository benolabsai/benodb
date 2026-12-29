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
| recall@10 | 0.9890 |
| QPS | 974.8 |
| Build time | 13.1s |
| Index size | 38.5 MB |
| p50 latency | 1.01 ms |
| p99 latency | 1.31 ms |
| Pure Index QPS | 1156.5 |
| Pure Index p50 latency | 0.85 ms |
| Pure Index p99 latency | 1.11 ms |
| graph_nodes_visited / query | 6191.7 |
| graph_distance_evals / query | 25144.29 |
