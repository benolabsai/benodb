# ANN-Benchmarks: lastfm-64-dot

| Metric | Value |
|---|---|
| Dataset | lastfm-64-dot |
| Train | 20000 x 65 |
| Queries | 500 |
| k | 10 |
| Metric | inner_product |
| Index | hnsw_tq8 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9360 |
| QPS | 1114.1 |
| Build time | 3.8s |
| Index size | 18.3 MB |
| p50 latency | 0.90 ms |
| p99 latency | 1.00 ms |
| Pure Index QPS | 2287.1 |
| Pure Index p50 latency | 0.44 ms |
| Pure Index p99 latency | 0.51 ms |
