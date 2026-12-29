# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 4 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9958 |
| QPS | 589.3 |
| Build time | 1.6s |
| Index size | 29.6 MB |
| p50 latency | 1.68 ms |
| p99 latency | 2.06 ms |
| Pure Index QPS | 1313.9 |
| Pure Index p50 latency | 0.75 ms |
| Pure Index p99 latency | 0.90 ms |
| graph_nodes_visited / query | 11258.13 |
| graph_distance_evals / query | 40897.67 |
