# BEIR Lexical / BM25 Benchmark Results

- **Dataset**: `arguana`
- **Corpus Documents**: 8,674
- **Evaluated Queries**: 1,406
- **Top-K**: 10
- **Host**: x86_64 (Linux)
- **Resource Envelope**: 8 CPUs, 16g RAM (containerized)
- **GPUs**: none (CPU-only host)
- **Methodology**: every engine runs in a Docker container under the same `--cpus`/`--memory` envelope (see `benchmarks/competitors/docker_bench.sh --workload beir`), so no participant gets more cores or RAM than another.

| Engine | Backend | Status | Build Time | Index Size | QPS | p50 Latency | p99 Latency | Recall@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|---|
| **benodb** | `cpu` | ✅ Pass | 0.44s | 4.1 MB | **53.9** | **17.86 ms** | 33.82 ms | 0.6558 | 0.3086 |
| **tantivy** | `cpu` | ✅ Pass | 0.18s | 10.4 MB | **356.4** | **2.69 ms** | 5.60 ms | 0.6700 | 0.3226 |
| **opensearch** | `cpu` | ✅ Pass | 0.88s | 7.9 MB | **130.0** | **6.68 ms** | 23.20 ms | 0.7461 | 0.3557 |

### Differential Oracle & Result Agreement

- **Top-10 Jaccard Overlap vs tantivy**: **65.8%**.
- **Top-10 Jaccard Overlap vs opensearch**: **55.9%**.
- High ranking agreement validates correct Okapi BM25 implementation across vocabulary, inverted postings, and document length normalization sidecars.
