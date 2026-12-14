# ClickBench SQL Benchmark Results

- **Rows**: 500,000
- **Dataset File**: `synth_hits_500000_s42.parquet` (6.5 MB)
- **Warm Iterations**: 2

### Warm Query Latency (ms) — Median

| Query | benodb | duckdb | datafusion |
|---| --- | --- | --- |
| **Q0 (count)** | 1.5 ms | 0.6 ms | 0.5 ms |
| **Q1 (filter count)** | 7.2 ms | 3.3 ms | 2.8 ms |
| **Q2 (multi-agg)** | 11.2 ms | 3.4 ms | 3.4 ms |
| **Q3 (avg int)** | 4.7 ms | 4.8 ms | 3.7 ms |
| **Q4 (distinct user)** | 11.1 ms | 19.1 ms | 12.2 ms |
| **Q5 (distinct phrase)** | 16.4 ms | 4.6 ms | 10.9 ms |
| **Q6 (min/max date)** | 4.6 ms | 0.5 ms | 0.4 ms |
| **Q7 (group by agg)** | 7.4 ms | 4.0 ms | 4.9 ms |
| **Q8 (group by distinct)** | 15.4 ms | 22.1 ms | 15.6 ms |
| **Q9 (string filter group)** | 23.9 ms | 32.2 ms | 22.5 ms |

### Ingestion & Total Execution Time

| Engine | Ingestion (s) | Total Warm SQL Time (ms) | Status |
|---|---|---|---|
| benodb | 0.17s | 103.5 ms | ✅ Pass |
| duckdb | Direct Parquet Scan | 94.6 ms | ✅ Pass |
| datafusion | Direct Parquet Scan | 76.9 ms | ✅ Pass |
