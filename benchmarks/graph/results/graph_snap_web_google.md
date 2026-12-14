# Graph Benchmark Results

- **Graph Nodes**: 875,713
- **Graph Edges**: 5,105,039
- **Source Dataset**: `snap-web-google.tsv`

| Algorithm | Engine | Status | Build (s) | Execution Latency (ms) | Result Size | Speedup vs NetworkX |
|---|---|---|---|---|---|---|
| pagerank | benodb | ✅ Pass | 14.461s | 1583.15 ms | 875713 | 1.88x |
| pagerank | networkx | ✅ Pass | 8.472s | 2981.65 ms | 875713 | 1.00x (baseline) |
| pagerank | neo4j | ✅ Pass | 101.650s | 14479.99 ms | 875713 | 5× slower |
| connected_components | benodb | ✅ Pass | 14.202s | 547.05 ms | 2746 | 2.11x |
| connected_components | networkx | ✅ Pass | 7.464s | 1155.02 ms | 2746 | 1.00x (baseline) |
| connected_components | neo4j | ✅ Pass | 101.650s | 14646.38 ms | 875713 | 13× slower |
| shortest_path | benodb | ✅ Pass | 14.072s | 3.86 ms | 14 | 1.39x |
| shortest_path | networkx | ✅ Pass | 7.321s | 5.36 ms | 14 | 1.00x (baseline) |
| shortest_path | neo4j | ✅ Pass | 101.650s | 309.89 ms | 1 | 58× slower |
