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
| refine_factor | 1 |
| recall@10 | 0.7064 |
| QPS | 1291.4 |
| Build time | 3.4s |
| Index size | 17.6 MB |
| p50 latency | 0.76 ms |
| p99 latency | 0.99 ms |
| Pure Index QPS | 1622.8 |
| Pure Index p50 latency | 0.61 ms |
| Pure Index p99 latency | 0.79 ms |
