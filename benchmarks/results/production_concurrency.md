# Multi-Client Concurrency Scaling Benchmark

- **Engine**: BenoDB
- **Host**: x86_64 (Linux)
- **Workload**: Concurrent ANN Vector Queries (HNSW-TQ8, Top-10)
- **Queries per Concurrency Tier**: 1,000

| Concurrency (Threads) | Throughput (QPS) | Scaling Speedup | p50 Latency | p90 Latency | p99 Latency |
|---|---|---|---|---|---|
| **1** | **657.9** | **1.00x** | 1.47 ms | 1.66 ms | 1.93 ms |
| **2** | **1193.7** | **1.81x** | 1.61 ms | 1.84 ms | 2.42 ms |
| **4** | **1564.6** | **2.38x** | 2.48 ms | 2.92 ms | 3.56 ms |
| **8** | **1431.1** | **2.18x** | 5.38 ms | 7.02 ms | 8.52 ms |
| **16** | **1340.9** | **2.04x** | 10.53 ms | 14.90 ms | 19.10 ms |
| **32** | **1296.3** | **1.97x** | 13.16 ms | 28.85 ms | 38.95 ms |
