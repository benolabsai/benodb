# Graph Benchmark Results

- **Graph Nodes**: 1,965,206
- **Graph Edges**: 5,533,214
- **Source Dataset**: `snap-roadnet-ca.tsv`

| Algorithm | Engine | Status | Build (s) | Execution Latency (ms) | Result Size | Speedup vs NetworkX |
|---|---|---|---|---|---|---|
| pagerank | benodb | ✅ Pass | 14.769s | 2754.86 ms | 1965206 | 1.41x |
| pagerank | networkx | ✅ Pass | 7.645s | 3897.51 ms | 1965206 | 1.00x (baseline) |
| pagerank | neo4j | ✅ Pass | 82.235s | 31737.13 ms | 1965206 | 8× slower |
| connected_components | benodb | ✅ Pass | 14.966s | 589.89 ms | 2638 | 1.75x |
| connected_components | networkx | ✅ Pass | 6.606s | 1034.97 ms | 2638 | 1.00x (baseline) |
| connected_components | neo4j | ✅ Pass | 82.235s | 32128.07 ms | 1965206 | 31× slower |
| shortest_path | benodb | ✅ Pass | 14.905s | 0.07 ms | 13 | 5.52x |
| shortest_path | networkx | ✅ Pass | 8.136s | 0.39 ms | 13 | 1.00x (baseline) |
| shortest_path | neo4j | ✅ Pass | 82.235s | 15.37 ms | 1 | 39× slower |
