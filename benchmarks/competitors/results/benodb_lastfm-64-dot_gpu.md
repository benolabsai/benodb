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
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9718 |
| QPS | 1596.9 |
| Build time | 4.7s |
| Index size | 22.1 MB |
| p50 latency | 0.62 ms |
| p99 latency | 0.75 ms |
| Pure Index QPS | 2211.3 |
| Pure Index p50 latency | 0.45 ms |
| Pure Index p99 latency | 0.57 ms |
