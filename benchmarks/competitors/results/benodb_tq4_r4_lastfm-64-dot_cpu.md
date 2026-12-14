# ANN-Benchmarks: lastfm-64-dot

| Metric | Value |
|---|---|
| Dataset | lastfm-64-dot |
| Train | 20000 x 65 |
| Queries | 500 |
| k | 10 |
| Metric | inner_product |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 4 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9108 |
| QPS | 873.3 |
| Build time | 2.7s |
| Index size | 17.6 MB |
| p50 latency | 1.12 ms |
| p99 latency | 1.53 ms |
| Pure Index QPS | 2198.5 |
| Pure Index p50 latency | 0.44 ms |
| Pure Index p99 latency | 0.58 ms |
