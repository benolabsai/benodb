# BEIR Lexical / BM25 Benchmark Results

- **Dataset**: `nfcorpus`
- **Corpus Documents**: 3,633
- **Evaluated Queries**: 323
- **Top-K**: 10
- **Host**: x86_64 (Linux)
- **Resource Envelope**: 8 CPUs, 16g RAM (containerized)
- **GPUs**: none (CPU-only host)
- **Methodology**: every engine runs in a Docker container under the same `--cpus`/`--memory` envelope (see `benchmarks/competitors/docker_bench.sh --workload beir`), so no participant gets more cores or RAM than another.

| Engine | Backend | Status | Build Time | Index Size | QPS | p50 Latency | p99 Latency | Recall@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|---|
| **benodb** | `cpu` | ✅ Pass | 0.45s | 2.0 MB | **1170.0** | **0.75 ms** | 1.11 ms | 0.1517 | 0.3079 |
| **tantivy** | `cpu` | ✅ Pass | 1.49s | 5.8 MB | **10665.6** | **0.04 ms** | 0.17 ms | 0.1441 | 0.2997 |
| **opensearch** | `cpu` | ✅ Pass | 1.81s | 5.0 MB | **1115.3** | **0.86 ms** | 1.49 ms | 0.1532 | 0.3215 |

### Differential Oracle & Result Agreement

- **Top-10 Jaccard Overlap vs tantivy**: **87.8%**.
- **Top-10 Jaccard Overlap vs opensearch**: **62.5%**.
- High ranking agreement validates correct Okapi BM25 implementation across vocabulary, inverted postings, and document length normalization sidecars.
