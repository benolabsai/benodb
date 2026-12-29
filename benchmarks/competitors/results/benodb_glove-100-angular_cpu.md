# ANN-Benchmarks: glove-100-angular

| Metric | Value |
|---|---|
| Dataset | glove-100-angular |
| Train | 20000 x 100 |
| Queries | 500 |
| k | 10 |
| Metric | cosine |
| Index | hnsw |
| M (complexity) | 16 |
| ef_construction (quality) | 200 |
| ef_search | 200 |
| refine_factor | 1 |
| Cores | 8 |
| RAM (GB) | 16.0 |
| recall@10 | 0.9916 |
| QPS | 1334.7 |
| Build time | 1.2s |
| Index size | 22.5 MB |
| p50 latency | 0.74 ms |
| p99 latency | 0.87 ms |
| Pure Index QPS | 1753.4 |
| Pure Index p50 latency | 0.57 ms |
| Pure Index p99 latency | 0.66 ms |
| graph_nodes_visited / query | 7996.15 |
| graph_distance_evals / query | 32837.93 |
