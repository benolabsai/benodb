# Multi-Client Concurrency Scaling Benchmark

- **Engine**: BenoDB
- **Host**: x86_64 (Linux)
- **Workload**: Concurrent ANN Vector Queries (HNSW-TQ8, Top-10)
- **Queries per Concurrency Tier**: 1,000

| Concurrency (Threads) | Throughput (QPS) | Scaling Speedup | p50 Latency | p90 Latency | p99 Latency |
|---|---|---|---|---|---|
| **1** | **667.6** | **1.00x** | 1.45 ms | 1.58 ms | 1.89 ms |
| **2** | **1145.5** | **1.72x** | 1.61 ms | 2.03 ms | 3.47 ms |
| **4** | **1613.4** | **2.42x** | 2.40 ms | 2.87 ms | 3.51 ms |
| **8** | **1486.7** | **2.23x** | 5.14 ms | 6.73 ms | 8.50 ms |
| **16** | **1407.7** | **2.11x** | 10.52 ms | 14.64 ms | 18.03 ms |
| **32** | **1325.0** | **1.98x** | 8.43 ms | 23.70 ms | 36.35 ms |
