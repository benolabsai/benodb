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
| recall@10 | 0.9050 |
| QPS | 1183.7 |
| Build time | 1.9s |
| Index size | 50.2 MB |
| p50 latency | 0.83 ms |
| p99 latency | 1.08 ms |
| Pure Index QPS | 1468.9 |
| Pure Index p50 latency | 0.67 ms |
| Pure Index p99 latency | 0.88 ms |
