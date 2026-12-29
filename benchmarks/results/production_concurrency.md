# Multi-Client Concurrency Scaling Benchmark

- **Engine**: BenoDB
- **Host**: x86_64 (Linux)
- **Workload**: Concurrent ANN Vector Queries (HNSW-TQ8, Top-10)
- **Queries per Concurrency Tier**: 1,000

| Concurrency (Threads) | Throughput (QPS) | Scaling Speedup | p50 Latency | p90 Latency | p99 Latency |
|---|---|---|---|---|---|
| **1** | **666.0** | **1.00x** | 1.44 ms | 1.63 ms | 1.94 ms |
| **2** | **1096.0** | **1.65x** | 1.74 ms | 2.11 ms | 2.73 ms |
| **4** | **1574.2** | **2.36x** | 2.44 ms | 2.95 ms | 3.80 ms |
| **8** | **1355.3** | **2.03x** | 5.67 ms | 7.59 ms | 9.26 ms |
| **16** | **1315.3** | **1.97x** | 8.99 ms | 14.07 ms | 18.24 ms |
| **32** | **1274.5** | **1.91x** | 8.50 ms | 24.81 ms | 38.26 ms |
