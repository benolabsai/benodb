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
| recall@10 | 0.9768 |
| QPS | 1178.0 |
| Build time | 1.6s |
| Index size | 52.7 MB |
| p50 latency | 0.80 ms |
| p99 latency | 1.72 ms |
| Pure Index QPS | 1440.5 |
| Pure Index p50 latency | 0.64 ms |
| Pure Index p99 latency | 2.29 ms |
