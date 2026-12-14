# ANN-Benchmarks: nytimes-256-angular

| Metric | Value |
|---|---|
| Dataset | nytimes-256-angular |
| Train | 20000 x 256 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9788 |
| QPS | 1366.0 |
| Build time | 2.5s |
| Index size | 52.7 MB |
| p50 latency | 0.73 ms |
| p99 latency | 0.85 ms |
| Pure Index QPS | 1823.2 |
| Pure Index p50 latency | 0.55 ms |
| Pure Index p99 latency | 0.65 ms |
