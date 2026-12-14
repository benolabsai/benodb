# ANN-Benchmarks: lastfm-64-dot

| Metric | Value |
|---|---|
| Dataset | lastfm-64-dot |
| Train | 20000 x 65 |
| Queries | 500 |
| k | 10 |
| Metric | inner_product |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.9718 |
| QPS | 1168.1 |
| Build time | 4.6s |
| Index size | 22.1 MB |
| p50 latency | 0.82 ms |
| p99 latency | 1.47 ms |
| Pure Index QPS | 1438.7 |
| Pure Index p50 latency | 0.67 ms |
| Pure Index p99 latency | 1.16 ms |
