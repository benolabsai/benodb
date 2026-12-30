# BEIR Lexical / BM25 Benchmark Results

- **Dataset**: `scifact`
- **Corpus Documents**: 5,183
- **Evaluated Queries**: 300
- **Top-K**: 10
- **Host**: x86_64 (Linux)
- **Resource Envelope**: 8 CPUs, 16g RAM (containerized)
- **GPUs**: none (CPU-only host)
- **Methodology**: every engine runs in a Docker container under the same `--cpus`/`--memory` envelope (see `benchmarks/competitors/docker_bench.sh --workload beir`), so no participant gets more cores or RAM than another.

| Engine | Backend | Status | Build Time | Index Size | QPS | p50 Latency | p99 Latency | Recall@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|---|
| **benodb** | `cpu` | ✅ Pass | 0.44s | 2.7 MB | **932.6** | **0.99 ms** | 1.40 ms | 0.7856 | 0.6643 |
| **tantivy** | `cpu` | ✅ Pass | 0.24s | 8.3 MB | **3535.5** | **0.22 ms** | 0.57 ms | 0.7812 | 0.6517 |
| **opensearch** | `cpu` | ✅ Pass | 0.85s | 6.6 MB | **786.1** | **1.14 ms** | 2.92 ms | 0.8196 | 0.6821 |

### Differential Oracle & Result Agreement

- **Top-10 Jaccard Overlap vs tantivy**: **75.2%**.
- **Top-10 Jaccard Overlap vs opensearch**: **53.8%**.
- High ranking agreement validates correct Okapi BM25 implementation across vocabulary, inverted postings, and document length normalization sidecars.
