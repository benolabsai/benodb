# ClickBench SQL Benchmark Results

- **Rows**: 500,000
- **Dataset File**: `synth_hits_500000_s42.parquet` (6.5 MB)
- **Warm Iterations**: 2

### Warm Query Latency (ms) — Median

| Query | benodb | duckdb | datafusion |
|---| --- | --- | --- |
| **Q0 (count)** | 1.3 ms | 0.6 ms | N/A |
| **Q1 (filter count)** | 5.0 ms | 2.8 ms | N/A |
| **Q2 (multi-agg)** | 10.7 ms | 3.4 ms | N/A |
| **Q3 (avg int)** | 6.1 ms | 4.7 ms | N/A |
| **Q4 (distinct user)** | 11.0 ms | 19.4 ms | N/A |
| **Q5 (distinct phrase)** | 15.3 ms | 4.1 ms | N/A |
| **Q6 (min/max date)** | 5.4 ms | 0.5 ms | N/A |
| **Q7 (group by agg)** | 6.5 ms | 3.7 ms | N/A |
| **Q8 (group by distinct)** | 14.2 ms | 21.6 ms | N/A |
| **Q9 (string filter group)** | 22.3 ms | 30.8 ms | N/A |

### Ingestion & Total Execution Time

| Engine | Ingestion (s) | Total Warm SQL Time (ms) | Status |
|---|---|---|---|
| benodb | 0.19s | 97.9 ms | ✅ Pass |
| duckdb | Direct Parquet Scan | 91.7 ms | ✅ Pass |
| datafusion | - | - | ❌ datafusion not installed |
