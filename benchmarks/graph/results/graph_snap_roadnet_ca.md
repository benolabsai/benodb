# Graph Benchmark Results

- **Graph Nodes**: 1,965,206
- **Graph Edges**: 5,533,214
- **Source Dataset**: `snap-roadnet-ca.tsv`

| Algorithm | Engine | Status | Build (s) | Execution Latency (ms) | Result Size | Speedup vs NetworkX |
|---|---|---|---|---|---|---|
| pagerank | benodb | ✅ Pass | 15.377s | 2488.61 ms | 1965206 | 1.42x |
| pagerank | networkx | ✅ Pass | 8.155s | 3531.53 ms | 1965206 | 1.00x (baseline) |
| pagerank | neo4j | ✅ Pass | 81.253s | 30530.07 ms | 1965206 | 9× slower |
| connected_components | benodb | ✅ Pass | 15.020s | 636.86 ms | 2638 | 1.54x |
| connected_components | networkx | ✅ Pass | 6.889s | 982.10 ms | 2638 | 1.00x (baseline) |
| connected_components | neo4j | ✅ Pass | 81.253s | 31093.62 ms | 1965206 | 32× slower |
| shortest_path | benodb | ✅ Pass | 15.036s | 0.07 ms | 13 | 5.11x |
| shortest_path | networkx | ✅ Pass | 8.272s | 0.37 ms | 13 | 1.00x (baseline) |
| shortest_path | neo4j | ✅ Pass | 81.253s | 52.55 ms | 1 | 143× slower |
