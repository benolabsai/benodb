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
| recall@10 | 1.0000 |
| QPS | 1526.2 |
| Build time | 8.1s |
| Index size | 16.9 MB |
| p50 latency | 0.65 ms |
| p99 latency | 0.76 ms |
| Pure Index QPS | 2067.2 |
| Pure Index p50 latency | 0.48 ms |
| Pure Index p99 latency | 0.59 ms |
| graph_nodes_visited / query | 3554.98 |
| graph_distance_evals / query | 10977.28 |
