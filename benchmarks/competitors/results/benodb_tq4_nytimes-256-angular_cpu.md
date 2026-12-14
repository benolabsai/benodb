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
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9052 |
| QPS | 1183.3 |
| Build time | 1.7s |
| Index size | 50.2 MB |
| p50 latency | 0.84 ms |
| p99 latency | 0.96 ms |
| Pure Index QPS | 1482.4 |
| Pure Index p50 latency | 0.66 ms |
| Pure Index p99 latency | 0.81 ms |
