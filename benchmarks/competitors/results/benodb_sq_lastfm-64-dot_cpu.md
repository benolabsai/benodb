# ANN-Benchmarks: lastfm-64-dot

| Metric | Value |
|---|---|
| Dataset | lastfm-64-dot |
| Train | 20000 x 65 |
| Queries | 500 |
| k | 10 |
| Metric | inner_product |
| Index | hnsw_sq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9128 |
| QPS | 1787.9 |
| Build time | 5.2s |
| Index size | 18.2 MB |
| p50 latency | 0.55 ms |
| p99 latency | 0.65 ms |
| Pure Index QPS | 2524.5 |
| Pure Index p50 latency | 0.39 ms |
| Pure Index p99 latency | 0.46 ms |
