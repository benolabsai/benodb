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
| refine_factor | 1 |
| recall@10 | 0.9016 |
| QPS | 1310.1 |
| Build time | 4.2s |
| Index size | 18.3 MB |
| p50 latency | 0.76 ms |
| p99 latency | 0.97 ms |
| Pure Index QPS | 1615.3 |
| Pure Index p50 latency | 0.61 ms |
| Pure Index p99 latency | 0.84 ms |
