# ANN-Benchmarks: gist-960-euclidean

| Metric | Value |
|---|---|
| Dataset | gist-960-euclidean |
| Train | 20000 x 960 |
| Queries | 500 |
| k | 10 |
| Metric | l2 |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| recall@10 | 0.8322 |
| QPS | 792.4 |
| Build time | 2.7s |
| Index size | 93.2 MB |
| p50 latency | 1.24 ms |
| p99 latency | 1.55 ms |
| Pure Index QPS | 1192.7 |
| Pure Index p50 latency | 0.83 ms |
| Pure Index p99 latency | 1.09 ms |
| graph_nodes_visited / query | 8236.44 |
| graph_distance_evals / query | 23737.25 |
