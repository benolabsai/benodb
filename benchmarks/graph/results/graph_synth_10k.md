# Graph Benchmark Results

- **Graph Nodes**: 10,000
- **Graph Edges**: 49,975
- **Source Dataset**: `synth_graph_n10000_e50000_s42.txt`

| Algorithm | Engine | Status | Build (s) | Execution Latency (ms) | Result Size | Speedup vs NetworkX |
|---|---|---|---|---|---|---|
| pagerank | benodb | ✅ Pass | 0.160s | 10.66 ms | 10000 | 6.80x |
| pagerank | networkx | ✅ Pass | 0.079s | 72.49 ms | 10000 | 1.00x (baseline) |
| pagerank | neo4j | ✅ Pass | 2.688s | 365.93 ms | 10000 | 5× slower |
| connected_components | benodb | ✅ Pass | 0.158s | 2.18 ms | 1 | 2.20x |
| connected_components | networkx | ✅ Pass | 0.069s | 4.78 ms | 1 | 1.00x (baseline) |
| connected_components | neo4j | ✅ Pass | 2.688s | 229.68 ms | 10000 | 48× slower |
| shortest_path | benodb | ✅ Pass | 0.156s | 0.04 ms | 3 | 9.13x |
| shortest_path | networkx | ✅ Pass | 0.071s | 0.33 ms | 3 | 1.00x (baseline) |
| shortest_path | neo4j | ✅ Pass | 2.688s | 188.25 ms | 1 | 576× slower |
