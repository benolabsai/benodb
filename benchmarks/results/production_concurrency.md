# Multi-Client Concurrency Scaling Benchmark

- **Engine**: BenoDB
- **Host**: x86_64 (Linux)
- **Workload**: Concurrent ANN Vector Queries (HNSW-TQ8, Top-10)
- **Queries per Concurrency Tier**: 1,000

| Concurrency (Threads) | Throughput (QPS) | Scaling Speedup | p50 Latency | p90 Latency | p99 Latency |
|---|---|---|---|---|---|
| **1** | **677.4** | **1.00x** | 1.43 ms | 1.57 ms | 1.88 ms |
| **2** | **1229.2** | **1.81x** | 1.58 ms | 1.79 ms | 2.06 ms |
| **4** | **1633.1** | **2.41x** | 2.37 ms | 2.78 ms | 3.30 ms |
| **8** | **1472.3** | **2.17x** | 5.19 ms | 6.78 ms | 8.62 ms |
| **16** | **1390.5** | **2.05x** | 10.25 ms | 15.14 ms | 20.03 ms |
| **32** | **1347.8** | **1.99x** | 7.39 ms | 13.11 ms | 33.43 ms |
