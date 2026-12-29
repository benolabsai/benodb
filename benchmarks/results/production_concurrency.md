# Multi-Client Concurrency Scaling Benchmark

- **Engine**: BenoDB
- **Host**: x86_64 (Linux)
- **Workload**: Concurrent ANN Vector Queries (HNSW-TQ8, Top-10)
- **Queries per Concurrency Tier**: 1,000

| Concurrency (Threads) | Throughput (QPS) | Scaling Speedup | p50 Latency | p90 Latency | p99 Latency |
|---|---|---|---|---|---|
| **1** | **696.1** | **1.00x** | 1.40 ms | 1.51 ms | 1.77 ms |
| **2** | **1245.0** | **1.79x** | 1.55 ms | 1.76 ms | 2.02 ms |
| **4** | **1682.3** | **2.42x** | 2.29 ms | 2.73 ms | 3.27 ms |
| **8** | **1483.6** | **2.13x** | 5.20 ms | 6.81 ms | 8.38 ms |
| **16** | **1430.1** | **2.05x** | 10.24 ms | 14.26 ms | 18.81 ms |
| **32** | **1326.0** | **1.90x** | 8.08 ms | 22.35 ms | 35.75 ms |
