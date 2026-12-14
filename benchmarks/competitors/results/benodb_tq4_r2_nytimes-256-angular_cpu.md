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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9828 |
| QPS | 813.9 |
| Build time | 1.8s |
| Index size | 50.2 MB |
| p50 latency | 1.21 ms |
| p99 latency | 1.55 ms |
| Pure Index QPS | 1439.8 |
| Pure Index p50 latency | 0.68 ms |
| Pure Index p99 latency | 0.97 ms |
