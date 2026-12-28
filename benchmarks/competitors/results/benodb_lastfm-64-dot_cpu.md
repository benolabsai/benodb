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
| recall@10 | 0.9918 |
| QPS | 1560.1 |
| Build time | 4.6s |
| Index size | 22.1 MB |
| p50 latency | 0.63 ms |
| p99 latency | 0.78 ms |
| Pure Index QPS | 2117.8 |
| Pure Index p50 latency | 0.47 ms |
| Pure Index p99 latency | 0.59 ms |
| graph_nodes_visited / query | 3566.83 |
| graph_distance_evals / query | 9291.23 |
