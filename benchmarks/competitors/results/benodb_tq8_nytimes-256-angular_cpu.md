# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9768 |
| QPS | 1393.8 |
| Build time | 1.3s |
| Index size | 52.7 MB |
| p50 latency | 0.71 ms |
| p99 latency | 0.82 ms |
| Pure Index QPS | 1834.6 |
| Pure Index p50 latency | 0.54 ms |
| Pure Index p99 latency | 0.63 ms |
