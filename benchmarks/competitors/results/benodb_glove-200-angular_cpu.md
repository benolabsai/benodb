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
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9890 |
| QPS | 1140.9 |
| Build time | 12.6s |
| Index size | 38.5 MB |
| p50 latency | 0.87 ms |
| p99 latency | 1.06 ms |
| Pure Index QPS | 1446.1 |
| Pure Index p50 latency | 0.69 ms |
| Pure Index p99 latency | 0.88 ms |
| graph_nodes_visited / query | 6191.7 |
| graph_distance_evals / query | 25144.29 |
