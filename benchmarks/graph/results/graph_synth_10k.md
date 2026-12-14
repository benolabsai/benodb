# Graph Benchmark Results

- **Graph Nodes**: 10,000
- **Graph Edges**: 49,975
- **Source Dataset**: `synth_graph_n10000_e50000_s42.txt`

| Algorithm | Engine | Status | Build (s) | Execution Latency (ms) | Result Size | Speedup vs NetworkX |
|---|---|---|---|---|---|---|
| pagerank | benodb | ✅ Pass | 0.160s | 10.38 ms | 10000 | 7.23x |
| pagerank | networkx | ✅ Pass | 0.070s | 75.07 ms | 10000 | 1.00x (baseline) |
| pagerank | neo4j | ✅ Pass | 3.117s | 338.44 ms | 10000 | 5× slower |
| connected_components | benodb | ✅ Pass | 0.151s | 2.32 ms | 1 | 2.27x |
| connected_components | networkx | ✅ Pass | 0.060s | 5.28 ms | 1 | 1.00x (baseline) |
| connected_components | neo4j | ✅ Pass | 3.117s | 232.65 ms | 10000 | 44× slower |
| shortest_path | benodb | ✅ Pass | 0.151s | 0.04 ms | 3 | 8.56x |
| shortest_path | networkx | ✅ Pass | 0.069s | 0.37 ms | 3 | 1.00x (baseline) |
| shortest_path | neo4j | ✅ Pass | 3.117s | 185.80 ms | 1 | 500× slower |
