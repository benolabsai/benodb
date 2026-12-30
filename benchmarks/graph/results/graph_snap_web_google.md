# Graph Benchmark Results

- **Graph Nodes**: 875,713
- **Graph Edges**: 5,105,039
- **Source Dataset**: `snap-web-google.tsv`

| Algorithm | Engine | Status | Build (s) | Execution Latency (ms) | Result Size | Speedup vs NetworkX |
|---|---|---|---|---|---|---|
| pagerank | benodb | ✅ Pass | 14.530s | 1521.67 ms | 875713 | 1.91x |
| pagerank | networkx | ✅ Pass | 7.963s | 2904.53 ms | 875713 | 1.00x (baseline) |
| pagerank | neo4j | ✅ Pass | 95.193s | 13970.64 ms | 875713 | 5× slower |
| connected_components | benodb | ✅ Pass | 14.198s | 462.66 ms | 2746 | 2.28x |
| connected_components | networkx | ✅ Pass | 7.636s | 1054.87 ms | 2746 | 1.00x (baseline) |
| connected_components | neo4j | ✅ Pass | 95.193s | 13749.26 ms | 875713 | 13× slower |
| shortest_path | benodb | ✅ Pass | 14.250s | 2.98 ms | 14 | 1.81x |
| shortest_path | networkx | ✅ Pass | 7.852s | 5.40 ms | 14 | 1.00x (baseline) |
| shortest_path | neo4j | ✅ Pass | 95.193s | 242.23 ms | 1 | 45× slower |
