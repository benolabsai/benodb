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
| refine_factor | 2 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.8674 |
| QPS | 1040.5 |
| Build time | 2.6s |
| Index size | 17.6 MB |
| p50 latency | 0.95 ms |
| p99 latency | 1.21 ms |
| Pure Index QPS | 2218.3 |
| Pure Index p50 latency | 0.44 ms |
| Pure Index p99 latency | 0.57 ms |
