# Installation

```bash
# Install from PyPI
pip install benodb

# Or install from source
git clone https://github.com/benolabsai/benodb
cd benodb

# Build Python bindings (CPU + AMD/Intel/Apple GPU backends)
pip install maturin
maturin develop

# Build with NVIDIA CUDA support (requires NVIDIA driver)
maturin develop --features cuda

# Windows Users
# BenoDB is optimized for Linux/POSIX environments.
# Windows users should use WSL2 (Windows Subsystem for Linux).
```

## ⚠️ Deployment Security

**BenoDB's network servers are not hardened for untrusted networks.**
The network servers (`benodb-flight`, `bdb-search`, and `contrib/benodb-mcp`)
ship with **no native TLS**. While they support **stateless authentication** (via
`BDB_API_KEY` or JWT tokens), they should be deployed on a **trusted internal network**
or bound to `127.0.0.1` behind a reverse proxy that terminates TLS. Do **not** expose
them directly to the public internet without an authenticating, TLS-terminating gateway.

Recommended topology:

```text
Untrusted clients ──► Gateway / reverse proxy (TLS + authn) ──► internal network
                                                                   │
                                          ┌────────────────────────┼────────────────────────┐
                                          ▼                        ▼                        ▼
                                   benodb-flight      bdb-search              gateway / iceberg_rest
                                          │                        │                        │
                                          └────────────────────────┴────────────────────────┘
                                                                   ▼
                                                          Object storage (S3/GCS/Azure)
```

The embedded library (Python/Rust) is in-process and inherits the trust boundary
of the host application. See [SECURITY.md](https://github.com/benolabsai/benodb/blob/main/SECURITY.md) for the full posture.

## GPU Acceleration (Optional)

For GPU-accelerated vector operations, install the appropriate backend:

**GPU Support (NVIDIA/AMD/Intel/Apple):**
Hardware acceleration is now part of the base package.
```bash
pip install benodb
# Verify: nvidia-smi / rocm-smi / clinfo
```

**AMD ROCm:**
```bash
# Ubuntu
wget https://repo.radeon.com/amdgpu-install/latest/ubuntu/jammy/amdgpu-install_5.7.50700-1_all.deb
sudo apt-get install ./amdgpu-install_5.7.50700-1_all.deb
sudo amdgpu-install --usecase=rocm
# Verify: rocm-smi
```

**Apple Metal:**
- Included with macOS 12.3+ on Apple Silicon (M1, M2, M3, M4, M5)
- No additional installation required

**Intel XPU / Graphics:**
Intel Arc, Data Center GPUs, and Iris Xe graphics are supported natively on Linux via WGPU.
```bash
# Verify Vulkan/WGPU support
vulkaninfo | grep vendor
```

See [Python Vector API Documentation](PYTHON_VECTOR_API.md) for detailed GPU setup instructions.

## Optional Python extras

| Extra | Installs | For |
|:---|:---|:---|
| `torch` | `torch>=2.0,<3`, `safetensors>=0.4` | Python PyTorch interop: `Table.write(torch.Tensor)` / `Table.search(torch.Tensor)` / `Table.to_torch()` (DLPack, zero copy) and `benodb.torch.IcebergIterableDataset`; `safetensors` is the checkpoint format shared with Candle and tch |
| `dev` | pytest, boto3, duckdb, pyiceberg, … | running the test suite |
| `src` | `maturin` | building from source |

### PyTorch

```bash
pip install "benodb[torch]"
```

The extra installs the `torch` Python package. PyPI's Linux `torch` wheel is the
CUDA build (several GB with the `nvidia-*` dependencies); for a CPU-only
environment install `torch` from the PyTorch CPU index first — `benodb[torch]`
is then already satisfied:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install "benodb[torch]"
```

The extra covers the **Python** interop only. The optional **Rust** `tch`
adapter is a Cargo feature (`--features torch`) that links LibTorch at compile
time: it is never part of the published wheels and a pip extra cannot switch it
on. To build from source with it, fetch the pinned **LibTorch 2.15.0** CPU
archive published as the `libtorch-2.15.0` release asset on `benolabsai/benodb`:

```bash
gh release download libtorch-2.15.0 --repo benolabsai/benodb \
    --pattern 'libtorch-shared-with-deps-2.15.0+cpu.zip*'
sha256sum -c libtorch-shared-with-deps-2.15.0+cpu.zip.sha256
unzip -q libtorch-shared-with-deps-2.15.0+cpu.zip
export LIBTORCH="$PWD/libtorch" LD_LIBRARY_PATH="$PWD/libtorch/lib"
maturin develop --features torch        # or: cargo build --features torch
```

Apple Silicon (MPS), AMD ROCm and CUDA tensors use the same adapter on a
matching LibTorch distribution: `candle-metal` enables Candle's Metal backend,
and `to_torch(device="mps" | "cuda" | "rocm")` moves exported Python tensors
(copies; the DLPack capsules are CPU). The macOS arm64 archive
(`libtorch-macos-arm64-2.15.0.zip`) is a second asset of the same release.

See [Tensor Interoperability](TENSOR_INTEROP.md) for the interop contract and the
decision guide (when the Rust `tch` adapter is worth it vs. the Python extra /
Candle / DLPack), and `docs/governance/DEPENDENCY_RISK.md` for the optional
native runtime notes.

## pgvector SQL Compatibility

BenoDB provides full pgvector-compatible SQL syntax for vector operations:

```sql
-- Use familiar pgvector operators
SELECT id, content, 
       embedding <-> '[0.1, 0.2, 0.3]'::vector AS l2_distance,
       embedding <=> '[0.1, 0.2, 0.3]'::vector AS cosine_distance
FROM documents
WHERE category = 'science'
ORDER BY l2_distance
LIMIT 10;

-- All six distance operators supported
-- <->  L2 (Euclidean)
-- <=>  Cosine  
-- <#>  Inner Product
-- <+>  L1 (Manhattan)
-- <~>  Hamming
-- <%>  Jaccard
```

See [pgvector SQL Guide](PGVECTOR_SQL_GUIDE.md) for complete documentation.

## Basic Usage

```python
import benodb as bdb

# Create table
table = bdb.Table("s3://bucket/my-table")

# Write data (Pandas/PyArrow)
import pandas as pd
df = pd.DataFrame({
    "id": [1, 2, 3],
    "text": ["hello", "world", "test"],
    "embedding": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
})
table.write_pandas(df)

# Query with filters (uses indexes!) - Fluent API
results = table.query().filter("id > 1").execute()

# Vector search - Fluent API
query_vec = [0.15, 0.25]
results = table.query().vector_search(query_vec, column="embedding", k=10).execute()

# Hybrid query (scalar + vector) - Fluent API
results = (table.query()
                .filter("category = 'science'")
                .vector_search(query_vec, column="embedding", k=10)
                .execute())

# Alternative: Traditional API still supported
results = table.to_pandas(
    filter="category = 'science'",
    vector_filter={"embedding": query_vec, "k": 10}
)
```

# 🔄 Fluent Query API

BenoDB features a modern fluent query API that supports method chaining for both Python and Rust:

### Python Fluent API

```python
import benodb as bdb

table = bdb.Table("s3://bucket/my-table")

# Method chaining with filters
results = (table.query()
                .filter("age > 25")
                .filter("status = 'active'")  # Automatically combines with AND
                .execute())

# Vector search with fluent API
query_embedding = [0.1, 0.2, 0.3, 0.4]
results = (table.query()
                .vector_search(query_embedding, column="embedding", k=10)
                .execute())

# Combine scalar filtering with vector search
results = (table.query()
                .filter("category = 'documents'")
                .vector_search(query_embedding, column="content_vec", k=5)
                .select(['title', 'score'])
                .execute())

# Complex hybrid queries
results = (table.query()
                .filter("published_date > '2024-01-01'")
                .filter("author IN ('smith', 'jones')")
                .vector_search(query_embedding, column="embedding", k=20)
                .select(['title', 'author', 'score'])
                .execute())
```

### Rust Fluent API

The same fluent interface is available in native Rust:

```rust
use benodb::{Table, VectorValue};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let table = Table::new("s3://bucket/my-table")?;
    
    // Method chaining
    let results = table
        .query()
        .filter("age > 25")
        .vector_search("embedding", VectorValue::Float32(query_vec), 10)
        .select(vec!["name".to_string(), "score".to_string()])
        .to_batches()
        .await?;
    
    println!("Found {} result batches", results.len());
    Ok(())
}
```

### Benefits

- **Method Chaining**: Intuitive, readable query construction  
- **Type Safe**: Compile-time validation in Rust, runtime validation in Python
- **Performance**: Same underlying optimized execution as traditional APIs
- **Interoperable**: Mix with SQL queries and traditional `to_pandas()` calls
- **GPU Acceleration**: Automatic GPU context propagation for vector operations

### Python Vector Distance API with GPU Acceleration

BenoDB provides a comprehensive Python API for vector distance computations with GPU acceleration:

```python
import benodb as bdb
import numpy as np

# GPU-accelerated batch distance computation
ctx = bdb.ComputeContext.auto_detect()  # Auto-detect CUDA/ROCm/Metal/XPU
print(f"Using GPU backend: {ctx.backend}")

# Create query and database vectors
query = np.random.randn(768).astype(np.float32)
database = np.random.randn(100000, 768).astype(np.float32)

# Compute distances with batch GPU acceleration (CPU SIMD recommended for single queries)
distances = bdb.l2_batch(query, database, device=ctx)

# Find top-k nearest neighbors
k = 10
top_k_indices = np.argsort(distances)[:k]

# Single-pair distance computation (1-D float32 arrays)
vec1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
vec2 = np.array([4.0, 5.0, 6.0], dtype=np.float32)
distance = bdb.cosine(vec1, vec2)

# Sparse vector support for high-dimensional sparse data
sparse1 = bdb.SparseVector(
    indices=np.array([0, 5, 100], dtype=np.int32),
    values=np.array([1.0, 2.5, 0.8], dtype=np.float32),
    dim=1000
)
sparse2 = bdb.SparseVector(
    indices=np.array([5, 50, 100], dtype=np.int32),
    values=np.array([2.0, 1.5, 0.9], dtype=np.float32),
    dim=1000
)
distance = bdb.l2_sparse(sparse1, sparse2)

# Binary vector operations (bit-packed for efficiency)
binary1 = np.packbits(np.random.randint(0, 2, 128))
binary2 = np.packbits(np.random.randint(0, 2, 128))
distance = bdb.hamming_packed(binary1, binary2)
```

**Supported GPU Backends:**
- **CUDA** - NVIDIA GPUs (Linux, Windows via WSL2)
- **ROCm** - AMD GPUs (Linux)
- **Metal (MPS)** - Apple Silicon (macOS)
- **Intel XPU** - Intel Graphics (Native Linux via WGPU)
- **CPU** - Fallback for all platforms

**Supported Distance Metrics:**
- L2 (Euclidean), Cosine, Inner Product, L1 (Manhattan), Hamming, Jaccard

See [Python Vector API Documentation](PYTHON_VECTOR_API.md) for complete API reference and GPU installation instructions

```python
# SQL queries (full DataFusion support with pgvector syntax)
import benodb as bdb
session = bdb.Session()
session.register("users", table)

# Optional: pin the process to a GPU so SQL queries use it too
bdb.set_gpu_device("auto")

# Simple SQL
results = table.sql("SELECT * FROM t WHERE id > 100")

# Vector similarity search with pgvector operators (GPU-accelerated)
results = session.sql("""
    SELECT id, content,
           embedding <-> '[0.1, 0.2, 0.3]'::vector AS distance
    FROM documents
    WHERE category = 'science'
    ORDER BY distance
    LIMIT 10
""")

# Joins (uses Index Nested Loop Join optimization)
results = session.sql("""
    SELECT u.name, o.amount
    FROM users u
    JOIN orders o ON u.id = o.user_id
    WHERE u.category = 'premium'
""")

# Maintenance
table.compact()
table.vacuum(retention_versions=10)
```

## 📊 Real-World Testing Plan

The Phase-1 synthetic datasets, their generators, and the associated
micro-benchmark harnesses have been removed from the repository. The maintained,
measured end-to-end workload is the full-site Wikipedia Graph RAG demo — see
[`examples/web_ui/README.md`](https://github.com/benolabsai/benodb/blob/main/examples/web_ui/README.md) and
[`docs/BENCHMARKING.md`](BENCHMARKING.md).

## Phase 2: Nessie Integration (Next)

**Catalog Strategy:**
- ✅ Use Nessie REST v2 (don't build custom catalog)
- Implement Rust client for Iceberg REST Catalog API
- Support Git-like branching for tables

**Why Nessie?**
- Iceberg-standard protocol
- Multi-table transactions
- Battle-tested (Netflix, Apple, Dremio)

## Phase 3: Production Hardening ✅ COMPLETE

- [x] Schema evolution support
- [x] Partition evolution
- [x] Cloud-agnostic distributed locking (`FileBasedLock` via object store CAS)
- [x] CLI tools (`benostream compact`, `vacuum`, REPL SQL)
- [x] Prometheus metrics & tracing
- [x] Error handling & retries

## 🏗️ Architecture

### Overlay Indexing

BenoDB stores indexes as **sidecar files** alongside Parquet data:

```
s3://bucket/table/
├── data/
│   ├── segment_001.parquet                   # Main Data (Parquet)
│   ├── segment_001.id.inv.parquet           # Scalar index (Inverted Parquet)
│   ├── segment_001.emb.centroids.parquet    # Vector index centroids
│   └── segment_001.emb.cluster_0.hnsw.graph # Vector index graph (HNSW)
├── _manifest/
│   ├── v1.avro                              # Manifest (Iceberg/Avro)
│   └── v2.avro
└── _metadata/
    └── v1.metadata.json
```

### Manifest Format

**Apache Iceberg V2 and bounded V3** (Avro encoding; defaults to V3, see [`ICEBERG_COMPATIBILITY.md`](ICEBERG_COMPATIBILITY.md)):

```json
{
  "version": 2,
  "timestamp_ms": 1705512000000,
  "entries": [
    {
      "file_path": "segment_001.parquet",
      "file_size_bytes": 104857600,
      "record_count": 1000000,
      "index_files": [
        {
          "file_path": "segment_001.id.inv.parquet",
          "index_type": "scalar",
          "column_name": "id"
        },
        {
          "file_path": "segment_001.embedding.cluster_0.hnsw.graph",
          "index_type": "vector",
          "column_name": "embedding"
        }
      ]
    }
  ],
  "prev_version": 1
}
```

## 🔌 Connectors

### Spark
```scala
// Read
val df = spark.read
  .format("benodb")
  .option("path", "s3://bucket/table")
  .load()

// Write
df.write
  .format("benodb")
  .option("path", "s3://bucket/table")
  .save()
```

### Trino
```sql
SELECT * FROM benostream.default.my_table
WHERE id > 100;  -- Uses scalar index
```

### Python (Direct)
```python
# No Spark needed for local/notebook work
import benodb as bdb
df = bdb.Table("s3://bucket/table").query().execute()
# Or using traditional API: df = bdb.Table("s3://bucket/table").to_pandas()
```

## 🔨 Building Connectors

The Spark and Trino connectors require building shaded "fat" JARs that bundle the native Rust core.

### Matrix Build
We provide a script to build Spark 3.5 on Java 17/21, Spark 4.0 on Java 17/21, Spark 4.2 on Java 25, and Trino on Java 25:
```bash
./build-connectors.sh
```

### Hardware Acceleration
- **Standard**: Build with CPU + Intel Graphics/XPU support (default on Linux/Windows).
- **Apple Metal (MPS)**: Supported out-of-the-box on macOS / Apple Silicon (M1/M2/M3/M4/M5). Running `./build-connectors.sh` on Apple Silicon automatically compiles and bundles native Metal shading kernels (`libbenodb.dylib`) without requiring extra flags. Configure at runtime via `spark.benostream.gpu.device=mps` in Spark or `benostream.gpu-device=mps` in Trino.
- **CUDA**: Build for NVIDIA GPUs:
  ```bash
  ./build-connectors.sh --cuda
  ```

### Portable Toolchain
The build script automatically downloads project-local Maven, JDK 21, and JDK 25 when missing. Java 25 is used with Spark 4.2 and Trino; the older Spark profiles retain their supported JDK lanes.

### Artifacts
Final JARs and ZIPs are collected in the `connector-artifacts/` directory.

## 🧪 Development

### Build & Test

```bash
# Build Rust library
cargo build --release

# Run tests
cargo test

# Run benchmarks
cargo bench

# Build Python bindings
maturin develop

# Python tests
pytest tests/
```

### Project Structure

```
benodb/
├── src/
│   ├── lib.rs              # Main library
│   ├── segment.rs          # Hybrid segment writer
│   ├── reader.rs           # Index-aware reader
│   ├── manifest.rs         # Manifest management
│   ├── compaction.rs       # Compaction engine
│   ├── maintenance.rs      # Vacuum/GC
│   ├── python_binding.rs   # PyO3 bindings
│   └── storage.rs          # Multi-cloud storage
├── spark-benodb/      # Spark connector (Java)
├── trino-benodb/      # Trino connector (Java)
├── tests/
│   ├── data/               # Test datasets
│   ├── integration/        # Integration tests
│   └── benchmarks/         # Performance tests
└── benches/                # Criterion benchmarks
```

## 📈 Roadmap

### ✅ Completed
- [x] Hybrid segment format (Parquet + indexes)
- [x] Manifest management (Iceberg-like)
- [x] Compaction engine
- [x] Maintenance (expire_snapshots, remove_orphan_files)
- [x] Python bindings (Pandas-compatible)
- [x] Native SQL support (DataFusion integration)
- [x] pgvector-compatible SQL operators and syntax
- [x] Index Nested Loop Join optimization
- [x] Boolean column indexing
- [x] Multi-table JOIN support
- [x] Real-world testing (NYC Taxi, Wikipedia, embeddings)
- [x] Nessie catalog integration
- [x] Iceberg V2 features (Sort Orders, Partition Evolution, Statistics)
- [x] Bounded Iceberg V3 features (default `format-version = 3`, coalesced `deletion-vector-v1` Puffin blobs, OCC staged writes with commit-time `first_row_id`, physical row-lineage preservation on compaction, metadata-only `upgrade_format_version(3)`, and `initial-default`/`write-default` metadata round-trip; `variant`, `geometry`/`geography`, `encryption`, multi-arg transforms, and runtime default materialization are not yet implemented)
- [x] Standard Iceberg API (`update_spec`, `replace_sort_order`, `rewrite_data_files`, `rollback_to_snapshot`)
- [x] Python Vector Distance API with GPU acceleration
- [x] Multi-backend GPU support (CUDA, ROCm, Metal, XPU)
- [x] Sparse and binary vector operations

### 🔄 In Progress
- [ ] 100k / 1M doc competitive benchmarks vs Elasticsearch 7.10
- [ ] Apache Polaris REST catalog integration (OAuth2 client credentials)

### 📋 Planned
- [ ] Trino connector sidecar index predicate pushdown
- [ ] Multi-vector search
- [ ] Universal GPU PyPI wheel and automated CUDA CI

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](https://github.com/benolabsai/benodb/blob/main/CONTRIBUTING.md) for guidelines.

## 📄 License

The Python wrapper is licensed under the **MIT License**.
The underlying Rust engine and core database logic is licensed under the **Apache License 2.0**.

This project contains modified source code from various upstream open-source projects (including `hnsw_rs` for pre-filtering support), which were originally licensed under Apache 2.0. BenoDB maintains compliance by retaining all original copyright notices and providing prominent notice of modifications in the relevant source files.

## 🙏 Acknowledgments

- **Apache Iceberg** - Inspiration for manifest design
- **Apache Arrow** - Columnar format
- **hnsw_rs** - Vector indexing
- **RoaringBitmap** - Scalar indexing



---

## Quickstart

_(merged from the former `INSTALLATION.md`)_


This guide covers two ways to use BenoDB:

1. **The `bdb-search` REST server** — an OpenSearch / Elasticsearch 7.10-compatible
   API (plus a Qdrant v1.x-compatible API; see
   [QDRANT_COMPATIBILITY.md](https://github.com/benolabsai/benodb/blob/main/contrib/benodb-search/docs/QDRANT_COMPATIBILITY.md)) served on top of the
   BenoDB engine.
2. **The Python client** — direct, in-process access to the engine via `pyo3` bindings.

---

## 1. The `bdb-search` REST server

`bdb-search` is an optional add-on crate (`benodb-search`) that exposes an
Elasticsearch/OpenSearch 7.10 wire-compatible REST API. It is ideal for website
search, document catalogs, and knowledge bases where a 50–200 ms query latency
envelope is acceptable and object-storage-native, scale-to-zero hosting is desired.

### Build

```bash
# From the repository root (the workspace builds both the core and the add-on):
cargo build --release -p benodb-search --bin bdb-search
```

The binary is produced at `target/release/bdb-search`.

### Run

```bash
# Defaults: bind 127.0.0.1:9200, store indexes under file://~/.benodb/search
# Recommended: require authentication even on loopback
BDB_AUTH_REQUIRED=1 \
BDB_JWT_PUBLIC_KEY="$(cat /etc/benodb/secrets/jwt_pub.pem)" \
./target/release/bdb-search

# Non-loopback bind REQUIRES credentials (refuses to start otherwise)
# and must sit behind a TLS-terminating reverse proxy:
BDB_AUTH_REQUIRED=1 \
BDB_API_KEY="$(cat /run/secrets/bdb_api_key)" \
BDB_SEARCH_BIND=0.0.0.0 \
BDB_SEARCH_PORT=9200 \
BDB_SEARCH_STORAGE_URI=file:///data/search \
./target/release/bdb-search
```

### Configuration (environment variables)

| Variable | Default | Purpose |
|----------|---------|---------|
| `BDB_SEARCH_STORAGE_URI` | `file://~/.benodb/search` | Index root. Each index `<name>` is a table at `{root}/{name}`. Supports `file://`, `s3://`, `gs://`, `az://`, `http(s)://`. |
| `BDB_SEARCH_BIND` | `127.0.0.1` | OpenSearch/ES API bind address. |
| `BDB_SEARCH_PORT` | `9200` | OpenSearch/ES API port. |
| `BDB_SEARCH_AUTO_REFRESH_SECS` | `0` (off) | Periodically flush every index so new docs become searchable without an explicit `_refresh`. |
| `BDB_SEARCH_RRF_K` | `60` | Default RRF fusion constant for hybrid (BM25 + HNSW) search. Overridable per-request with `rrf_k`. |
| `BDB_QDRANT_BIND` | `127.0.0.1` | Qdrant-compatible API bind address. |
| `BDB_QDRANT_PORT` | `6333` | Qdrant-compatible API port. |
| `BDB_CACHE_GB` | — | (inherited) read-cache size in GB. |
| `BDB_WAL_DURABILITY` | `sync` | WAL flush durability (`sync` or `async`). |

> **Security note:** `bdb-search` supports stateless authentication (`BDB_API_KEY`, `BDB_JWT_SECRET`, `BDB_JWT_PUBLIC_KEY`, `BDB_AUTH_REQUIRED=1`), binds to `127.0.0.1` by default, and **refuses to bind to a non-loopback address without credentials**. It does not terminate TLS natively — place it behind a TLS-terminating reverse proxy for any shared or untrusted network. Note that `BDB_API_KEY` grants `admin` access (`subject: "api-key"`); prefer JWTs with distinct subjects/roles for multi-user deployments, and restart the gateway after updating `.benodb-policy.json` (resolved once at startup).

### Smoke test

```bash
# Cluster info (reports ES 7.10.2 wire format)
curl -s localhost:9200/ | jq

# Index a document (auto-creates the index on first write)
curl -s -X POST localhost:9200/articles/_doc -H 'content-type: application/json' \
  -d '{"title":"Hello","body":"Welcome to BenoDB"}' | jq

# Make it searchable
curl -s -X POST localhost:9200/articles/_refresh | jq

# Lexical (BM25) search
curl -s -X POST localhost:9200/articles/_search -H 'content-type: application/json' \
  -d '{"query":{"match":{"body":"BenoDB"}}}' | jq

# Vector (HNSW) search
curl -s -X POST localhost:9200/articles/_search -H 'content-type: application/json' \
  -d '{"knn":{"field":"vec","vector":[0.1,0.2,0.3],"k":5}}' | jq

# Prometheus metrics
curl -s localhost:9200/metrics
```

### Supported endpoints (OpenSearch / ES 7.10)

| Area | Endpoints |
|------|-----------|
| Cluster | `GET /`, `GET /_health`, `GET /_cluster/health`, `GET /_cluster/stats`, `GET /_cat/indices` |
| Index CRUD | `PUT /{index}`, `GET /{index}`, `DELETE /{index}` |
| Mapping | `GET /{index}/_mapping`, `PUT /{index}/_mapping` |
| Documents | `POST /{index}/_doc[/{id}]`, `DELETE /{index}/_doc/{id}` (501 — append-only) |
| Bulk | `POST /_bulk`, `POST /{index}/_bulk` |
| Search | `POST /{index}/_search`, `GET /{index}/_search?q=`, `POST /{index}/_count` |
| Refresh | `POST /{index}/_refresh`, `POST /_refresh` |
| Metrics | `GET /metrics` (Prometheus text format) |

See [OPENSEARCH_COMPATIBILITY.md](https://github.com/benolabsai/benodb/blob/main/contrib/benodb-search/docs/OPENSEARCH_COMPATIBILITY.md) for the full
supported / unsupported matrix.

---

## 2. The Python client

The core engine ships `pyo3` bindings so you can use BenoDB in-process
without the REST server.

### Install

```bash
# Build and install the Python bindings (requires a Rust toolchain):
pip install -e .
# or, from the python/ directory:
cd python && pip install -e .
```

### Quickstart

```python
import benodb as bdb

# Open (or create) a table on local disk or object storage.
table = bdb.Table("file:///tmp/my_table")

# Write rows (schema-on-write; columns are inferred and evolved).
table.write([
    {"title": "alpha", "body": "quick brown fox", "vec": [0.1, 0.2]},
    {"title": "beta",  "body": "lazy dog sleeps", "vec": [0.9, 0.1]},
])

# Commit so the data is durable and indexed.
table.commit()

# Vector search.
results = table.vector_search("vec", [0.1, 0.2], k=2)

# Scalar / SQL search.
rows = table.read(filter="body LIKE '%fox%'")
```

### Vector Quantization with TurboQuant (TQ8 / TQ4)

BenoDB includes **TurboQuant™** out-of-the-box in the free community core engine. TurboQuant uses Fast Walsh-Hadamard Transform (FWHT) followed by scalar quantization to deliver outlier-robust compression with high recall retention:

- **TQ8 (8-bit)**: 4x RAM and disk compression with >99% recall retention. Ideal default for production RAG and semantic search.
- **TQ4 (4-bit)**: 8x RAM and disk compression for massive datasets.

```python
import benodb as bdb

table = bdb.Table("file:///tmp/my_rag_table")

# High-Performance Default: HNSW with TurboQuant 8-bit (4x compression)
table.add_index("embedding", "hnsw_tq8")

# Maximum Compression: HNSW with TurboQuant 4-bit (8x compression)
table.add_index("embedding", "hnsw_tq4")

# Or use the explicit quantize() API with tuning knobs
table.quantize(
    column="embedding",
    type_="TQ8",           # "TQ8", "TQ4", or "PQ"
    metric="l2",           # "l2", "cosine", or "dot"
    complexity=16,         # HNSW M connections
    quality=200            # HNSW ef_construction
)

# Search transparently leverages Asymmetric Distance Calculation (ADC)
results = table.vector_search("embedding", [0.1, 0.2], k=10)
```

### Running the test suites

```bash
# Rust unit + integration tests (workspace):
cargo test --workspace

# Python test suite:
pytest tests/

# bdb-search REST conformance suite:
pytest benodb-search/tests/test_search_api.py
```

---

## Next steps

- [OPENSEARCH_COMPATIBILITY.md](https://github.com/benolabsai/benodb/blob/main/contrib/benodb-search/docs/OPENSEARCH_COMPATIBILITY.md) — full API compatibility matrix.
- [OPENSEARCH_COMPATIBILITY.md](https://github.com/benolabsai/benodb/blob/main/contrib/benodb-search/docs/OPENSEARCH_COMPATIBILITY.md) — design and positioning.
- [README.md](https://github.com/benolabsai/benodb/blob/main/README.md) — core engine features, Iceberg compliance, and query engines.
