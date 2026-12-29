# ANN-Benchmarks: glove-100-angular

| Metric | Value |
|---|---|
| Dataset | glove-100-angular |
| Train | 20000 x 100 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw_tq4 |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 4 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9908 |
| QPS | 756.6 |
| Build time | 1.4s |
| Index size | 23.6 MB |
| p50 latency | 1.30 ms |
| p99 latency | 1.69 ms |
| Pure Index QPS | 1809.3 |
| Pure Index p50 latency | 0.54 ms |
| Pure Index p99 latency | 0.72 ms |
| graph_nodes_visited / query | 8173.53 |
| graph_distance_evals / query | 32940.28 |
