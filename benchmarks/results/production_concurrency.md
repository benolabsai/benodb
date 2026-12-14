# Multi-Client Concurrency Scaling Benchmark

- **Engine**: BenoDB
- **Host**: x86_64 (Linux)
- **Workload**: Concurrent ANN Vector Queries (HNSW-TQ8, Top-10)
- **Queries per Concurrency Tier**: 1,000

| Concurrency (Threads) | Throughput (QPS) | Scaling Speedup | p50 Latency | p90 Latency | p99 Latency |
|---|---|---|---|---|---|
| **1** | **669.6** | **1.00x** | 1.42 ms | 1.62 ms | 2.60 ms |
| **2** | **1219.4** | **1.82x** | 1.57 ms | 1.82 ms | 2.40 ms |
| **4** | **1627.3** | **2.43x** | 2.39 ms | 2.80 ms | 3.46 ms |
| **8** | **1456.8** | **2.18x** | 5.23 ms | 6.91 ms | 8.40 ms |
| **16** | **1357.6** | **2.03x** | 10.94 ms | 15.23 ms | 20.11 ms |
| **32** | **1303.7** | **1.95x** | 7.78 ms | 15.02 ms | 31.41 ms |
