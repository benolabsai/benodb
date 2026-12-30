# Configuration Guide

BenoDB is designed to be highly configurable through environment variables, runtime options, and a centralized configuration file.

## Environment Variables

### Core Engine & Memory Management

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_CACHE_GB` | Single memory cache limit (GB) for vector (HNSW-IVF), inverted, byte, decoded RecordBatch block cache (default `clamp(M / 16 GiB, 1, 32)`), and `ClusterIndex` cache (`BDB_CACHE_GB / 4`). | Auto (`clamp(M / 16 GiB, 1, 16)`) |
| `BDB_DISK_CACHE_GB` | On-disk budget (GB) for the secondary remote-object disk cache. Set `0` to disable. | `16` |
| `BDB_DISK_CACHE_DIR` | Local disk directory used for caching remote index files. | `/tmp/hdb_cache` |
| `BDB_CACHE_DIR` | Local directory for the layered-index cache when reading external (REST-catalog) tables. | `$TMPDIR/benostream_cache` |
| `BDB_STORAGE_URI` | Default table/storage URI for the gateway and Iceberg REST binaries. | `file:///tmp` |
| `BDB_CONFIG` | Path to a centralized `benostream.toml` configuration file. | None |
| `RAYON_NUM_THREADS` | Global Rayon worker pool thread count for parallel index construction. | Auto (50% of CPU cores) |
| `BDB_INDEX_BUILD_CONCURRENCY` | Maximum concurrent background index builds. Non-positive values are ignored. | One build per ~8 GB RAM, capped at CPU count, min 1 |
| `BDB_AUTO_CLUSTER_INDEX` | Opt-in process-wide switch (`1`/`true`/`on`/`yes`) for automatic table-level cluster index builds on commit. Per-table override: `Table::set_auto_cluster_index(bool)` / `Table::set_auto_cluster_min_rows(u64)`. | Off (`false`) |

### Hardware Profile and Derived Retrieval Defaults

BenoDB detects a small hardware profile at startup and derives the retrieval-plane defaults from it, so the same binary sizes itself for a 16 GiB container and a 1 TiB host. Nothing needs to be configured for this to work. The full matrix (2–32 cores × 16 GiB–1 TiB) is in [`plans/hardware_profile_auto_scaling.md`](https://github.com/benolabsai/benodb/blob/main/plans/hardware_profile_auto_scaling.md).

| Fact | Source | Platforms |
| :--- | :--- | :--- |
| Effective memory `M` | `core::resources::effective_memory_bytes()`: cgroup v2/v1 ancestor limits → `RLIMIT_AS` → host available memory | Linux, macOS, Windows |
| Logical CPUs | `std::thread::available_parallelism()` (honours cgroup `cpu.max` and Windows job objects) | Linux, macOS, Windows |
| Physical cores | `num_cpus::get_physical()` (includes Apple Silicon performance + efficiency cores) | Linux, macOS, Windows |
| Sockets and NUMA nodes | `/sys/devices/system/cpu`, `/sys/devices/system/node` | Linux; other platforms report `1` |
| Streaming memory bandwidth | Cached calibration entry at `$XDG_CACHE_HOME/benodb/hwcal` (30-day TTL), else DDR4-3200 baseline (`20.1 GB/s`) | portable; no CPU model-number table |
| NVMe link generation | PCIe `current_link_speed` of the storage device | Linux sysfs; `0` (unknown) on macOS, Windows, and object storage |

**What the profile derives:**

- **Segment IVF-HNSW probe count (`n_probe`).** Derived from the `5.0 ms` default latency budget and index shape:
  `n_probe = clamp(round(budget_ms · 1e-3 · eff_bw · 1e9 / bytes_per_probe), 2, 32)`, snapped to the nearest multiple of 8, where `eff_bw = 0.2736 · memory_stream_gbs` and `bytes_per_probe = 0.63 · (rows / n_lists) · vector_bytes` (`vector_bytes` = 4·dim for `f32`, dim for `tq8`/`sq8`/`pq`, dim/2 for `tq4`). Halved while the probed working set exceeds half of `BDB_CACHE_GB`. `probes` in `vector_filter` overrides per query; filtered queries floor at 20. Two refinements apply on top: when the derived value saturates to `n_lists` and `dim >= 512`, the probe count falls back to the pre-0.21 heuristic `round(5 · sqrt(n_lists))` (`cap_saturated_high_dim_probes`), and adaptive expansion expands between that derived minimum and `adaptive_max_probes(n_lists)` (`round(5 · sqrt(n_lists))`, tracked to the nearest-cluster distance ratio), with the minimum floored at `16.min(n_lists)` so wide-vector `f32` segments are never starved (`adaptive_min_probes`).
- **Default `ef_search`.** `clamp(4 · k, 32, 256).max(k)` when unset, with a floor of 100 for filtered queries.
- **Auto cluster-artifact quantizer.** `f32` (`m=0`, capped at 256 MiB scan bytes) when `rows · (dim · 4 + 16) ≤ 0.5 · M`, else `tq8` when `rows · (dim + 16) ≤ 0.9 · M`, else `tq4`.
- **Cache & memory budgets.** `BDB_CACHE_GB` and block cache derive from `M`; `ClusterIndex` cache is `BDB_CACHE_GB / 4`; DataFusion memory is `0.5 · M`; minimum free disk guard is `1.0 GiB`; cluster build spill honors standard `TMPDIR` (3 parallel buckets, 256 MiB auto-sized buckets, 512 MiB target shards).
- **Auto cluster count (`DEFAULT_CLUSTER_MAX_COUNT = 65,536`).** `auto_cluster_count(rows)` uses `clamp(round(0.5 · sqrt(rows)), 16, 65_536)` (or `rows.max(1)` for `<= 16` rows). It saturates at **~17.2B rows**:
  - **1M rows:** `500` clusters (~2,000 rows/cluster)
  - **10M rows:** `1,581` clusters (~6,325 rows/cluster)
  - **100M rows:** `5,000` clusters (~20,000 rows/cluster)
  - **1B rows:** `15,811` clusters (~63,247 rows/cluster)
  - **10B rows:** `50,000` clusters (~200,000 rows/cluster)
  - **20B+ rows:** capped at `65,536`
  - **Centroid routing:** For `k >= 1,024` (`CENTROID_GRAPH_MIN_CLUSTERS`), `ClusterIndex::rank_probes` lazily builds an in-memory navigable centroid graph (`OnceLock`, zero on-disk format change) when `n_probe * 4 < k`.
  - **Override:** Pass an explicit `k` to `table.rebuild_cluster_index(column=..., k=...)` whenever you want a fixed cluster count independent of `auto_cluster_count`.

**Inspecting the profile:** `table.stats()["hardware"]` reports `memory_bytes`, `cpus`, `memory_stream_gbs`, `storage_gen`, `cache_gb`, and `search_p50_budget_ms`.

#### Detailed Usage Guidance: Core Runtime Variables

- **`BDB_CACHE_GB`** *(positive integer, default `clamp(M / 16 GiB, 1, 16)`)* — Master in-memory cache ceiling. Controls the `ClusterIndex` cache (`BDB_CACHE_GB / 4`), vector/inverted/byte caches, and (when set explicitly) bounds overall resident cache usage. Leave unset on standard hosts; set explicitly in shared containers where you want a predictable cap below cgroup limits.
- **`BDB_DISK_CACHE_GB`** *(integer `>= 0`, default `16`)* — On-disk cache cap for remote object-store index blobs (`s3://`, `gs://`, `az://`). Local `file://` tables are always served in place without copying. Set `0` to disable disk caching on ephemeral/stateless nodes or small disks.
- **`BDB_DISK_CACHE_DIR`** *(path, default `/tmp/hdb_cache`)* — Location for `BDB_DISK_CACHE_GB`. Point this at local NVMe scratch when `/tmp` is RAM-backed `tmpfs`.
- **`BDB_CACHE_DIR`** *(path, default `$TMPDIR/benostream_cache`)* — Layered-index cache directory for external REST-catalog tables. Point at fast local disk (not `tmpfs`) for large remote catalogs.
- **`BDB_STORAGE_URI`** *(URI, default `file:///tmp`)* — Default table/storage root read by the `gateway`, `iceberg_rest`, and `setup_test_data` binaries when no URI is passed explicitly.
- **`BDB_CONFIG`** *(path, default unset)* — Explicit path to `benostream.toml`, overriding `./benostream.toml` and `~/.benostream/config.toml`.
- **`BDB_INDEX_BUILD_CONCURRENCY`** *(positive integer, default `clamp(M / 8 GiB, 1, cpus)`)* — Caps concurrent background index builds (non-positive or invalid values are ignored). Lower to `1`–`2` during heavy ingest to reserve RAM and I/O for writers.
- **`BDB_AUTO_CLUSTER_INDEX`** *(`1`/`true`/`on`/`yes`, default off)* — Process-wide opt-in for building a table-level `ClusterIndex` automatically on commit once a table reaches `auto_cluster_min_rows` (default `250,000`). Keep off during bulk backfills; prefer per-table `Table::set_auto_cluster_index(true)` / `table.auto_cluster_index = True` for targeted tables.
- **`TMPDIR`** *(standard OS env var)* — Used by cluster index builds and Puffin extraction for spill files. On Linux hosts where `/tmp` is `tmpfs`, set `TMPDIR` to a real disk before building 10M+–100M+ vector artifacts.

#### Concurrency Tuning (`RAYON_NUM_THREADS`)

* **`RAYON_NUM_THREADS` (CPU-Bound Data Parallelism)**:
  * Governs Rayon's worker threadpool for compute-intensive tasks: AVX-512/NEON SIMD vector distance calculations, HNSW graph construction and deserialization, and Product Quantization (PQ) training.
  * **Rule**: Keep $\le$ physical CPU cores (typically `cores / 2` or `cores - 1`). Setting it higher causes OS thread context switching and CPU cache thrashing.
* Async segment-reader I/O concurrency is auto-sized by `auto_detect_parallel_readers` (`core::query`) based on available parallelism and does not require an environment variable.

##### Sizing & Tuning Matrix

| Deployment Profile | Machine Specs | `RAYON_NUM_THREADS` | Notes |
|:---|:---|:---|:---|
| **Benchmark / Container** | 4 Cores, 4 GB RAM | `2` – `4` | Stable profile used in 100k & 1M OpenSearch benchmark. |
| **Production Server** | 16 Cores, 32 GB RAM | `8` – `14` | High throughput for mixed scalar + vector queries. |
| **Cloud Object Store (S3/GCS)** | 8 Cores, 32 GB RAM | `6` | Leaves headroom for Tokio async I/O on cloud storage. |

### Security

#### Authentication (search gateway + Flight SQL)

Stateless auth — no user database. Identity is delegated to a shared secret or
an external IdP's signing key. The same credentials protect the OpenSearch/ES
API, the Qdrant API, and the Flight SQL gRPC service.

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_API_KEY` | Shared secret. HTTP: `Authorization: Bearer <key>`, `Authorization: ApiKey <key>`, or `api-key: <key>` (Qdrant). Flight: `authorization: Bearer <key>`. | unset |
| `BDB_JWT_SECRET` | HS256 shared secret for JWT verification. | unset |
| `BDB_JWT_PUBLIC_KEY` | RS256 public key (PEM) for JWT verification — the "delegate to your IdP" path. | unset |
| `BDB_JWT_AUDIENCE` | Required `aud` claim (if set). | unset |
| `BDB_JWT_ISSUER` | Required `iss` claim (if set). | unset |
| `BDB_AUTH_REQUIRED` | Fail closed (`401`/`UNAUTHENTICATED`) when no credential is configured. | `false` |
| `BDB_METRICS_PUBLIC` | Exempt `/metrics` from auth (for an internal Prometheus scraper). | `false` |

Keep the secret in a secret manager (Vault, AWS/GCP/Azure Secrets Manager) or a
`0600` file mounted at `/run/secrets/` (Docker/K8s) or
`/etc/benodb/secrets/`, loaded via systemd `LoadCredential=` /
`EnvironmentFile=` (mode `0600`). Never commit it or place it in a
world-readable env file.

#### SSRF guard

The guard is **always on**. It rejects external URIs and custom object-store
endpoints (`AWS_ENDPOINT_URL`, `AZURE_STORAGE_ENDPOINT`, `AZURE_ENDPOINT`,
`GOOGLE_STORAGE_ENDPOINT`, `GOOGLE_ENDPOINT`, `GCS_ENDPOINT`) whose host is
loopback, private, or link-local. It runs at both trust boundaries: catalog
creation (`create_catalog_async` in `src/core/catalog/mod.rs`) and object-store
construction (`create_object_store` in `src/core/storage.rs`). `file://` and
`memory://` are always allowed.

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_SSRF_ALLOW_HOSTS` | Test-only escape hatch: comma-separated list of **loopback** hosts the guard may reach, e.g. `127.0.0.1,localhost,::1`. An entry that is not loopback (a private, link-local, or public address) is ignored, so the override can never reach an internal network. Every accepted host logs a warning naming this variable. Intended for integration tests that point a client at a local container. | unset |
| `BDB_RESIDENCY_ALLOWLIST` | Comma-separated, case-insensitive region tokens (e.g. `us-east-1,us-west-2` or `eu-`). When set, **fails closed** on any remote object-store or catalog endpoint whose host does not contain one of the listed tokens (or cannot be parsed). Set an explicit regional `AWS_ENDPOINT_URL` so the pin has a concrete host to check. | unset (no pin) |

```bash
# Point the Glue client at the AWS Emulator on loopback (test only).
export BDB_SSRF_ALLOW_HOSTS=127.0.0.1
export AWS_ENDPOINT_URL=https://127.0.0.1:9297
```

Do not set `BDB_SSRF_ALLOW_HOSTS` in production: it exists so the conformance
suite in `tests/python/test_catalog_real_services.py` can talk to a container,
and it is scoped to loopback for that reason.

### Embeddings

Embedding provenance is a core table property (`benostream.embedding.*`, see the main README's
"Embedding Provenance" section). These variables configure the embedding generator used by the MCP
server and the Python helpers.

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_VALIDATE_EMBEDDINGS` | `strict` (also `1`/`true`/`on`) scans every `List`/stringified vector row against the table's declared dimension. By default only `FixedSizeList` columns are checked, at schema level; model identity is never inferred from values. | off (schema checks only) |
| `BDB_EMBEDDING_PROVIDER` | `local` (in-process Candle), `http`, or `none`. | `local` unless `BDB_EMBEDDING_URL` is set |
| `BDB_EMBEDDING_MODEL` | Hugging Face BERT-family model id that publishes `model.safetensors`. | `BAAI/bge-small-en-v1.5` |
| `BDB_EMBEDDING_CACHE_DIR` | Private model cache; reused after the first download. | `<data-dir>/models` |
| `BDB_EMBEDDING_URL` | Ollama / OpenAI-compatible / TEI embedding endpoint. | None |
| `BDB_EMBEDDING_API_KEY` | Bearer token for the HTTP endpoint. | None |
| `BDB_EMBEDDING_BATCH_SIZE` | Candle inference batch size. | `16` |
| `BDB_EMBEDDING_MAX_LENGTH` | Tokenizer truncation length. | `512` |
| `BDB_EMBEDDING_DIM` | Optional dimension override for MRL truncation. Known models supply it from the id map, and loaded models supply it from `config.json` (`hidden_size`). | Model default |
| `BDB_EMBEDDING_QUERY_PREFIX` | Override the query instruction prefix. Empty string disables it. | Model default |
| `BDB_EMBEDDING_DOCUMENT_PREFIX` | Override the document instruction prefix. Empty string disables it. | Model default |

The Candle loader runs on CPU in the published build. The legacy `model_path`, `device`,
`quantized`, `intra_threads`, `pooling`, and `show_download_progress` JSON keys are accepted for
backward compatibility but ignored.

### Write-Ahead Log (WAL) & Ingestion

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_WAL_DIR` | Local WAL staging directory. On `file://` tables, this overrides `<table>/_wal`. On remote object-store tables (`s3://`, `gs://`, `az://`, `abfs://`), every batch is mirrored to immutable `<table>/_wal/<segment>/part-<seq>.arrow` objects before `WalDurability::Sync` acknowledges it, so `BDB_WAL_DIR` affects only local staging I/O and how much is re-downloaded on restart — not host-loss durability. | `<table>/_wal` (local); `/tmp/benodb_wal_staging/…` (remote staging) |
| `BDB_WAL_DURABILITY` | WAL flush durability policy: `sync` (default — `fdatasync`/`fsync` per batch before ack) or `async` (background worker syncs every 10 batches or 100 ms; higher throughput, but un-synced tail batches can be lost on crash). Segments compact at 1024 MiB; lease TTL is 120 s. | `sync` |
| `BDB_MAX_INGEST_RAM_GB` | Positive float/int high-water mark and heap-trim budget in GB (read once per process). Writers pause above it (60 s fail-open grace) and trim freed heap pages after each committed unit until RSS drops. Lower this on shared hosts or during multi-worker Python ingest (e.g. `--workers 4`) to prevent OOM kills. | 80% of effective memory `M` |
| `BDB_VACUUM_MIN_FILE_AGE_SECS` | Non-negative integer grace period (seconds) before `vacuum` deletes an unreferenced file. Keep `>= 60` in production so concurrent readers/writers are not raced; set `0` only in single-process tests or offline cleanup. | `60` |
| `BDB_ALLOW_NON_CAS_COORDINATION` | Set `1` or `true` to allow `ObjectStoreCoordinator` to fall back to unconditional lease release when the backing store lacks conditional update (CAS). Safe **only** for a single process coordinating against itself; never enable across independent hosts sharing storage. | off (`false`, fails closed) |

### Vector Index, Quantization & Voronoi Sharding

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_GPU_DEVICE` | Device or comma-separated pool for vector index builds and distance kernels: `auto`, `cpu`, `cuda[:N]`, `mps`, or `cuda:0,cuda:1`. A pool assigns one device per worker thread round-robin; a single HNSW search still runs on one device. Force `cpu` to avoid GPU init/memory overhead in short-lived CLI jobs or CPU-only containers. | unset (`auto`) |
| `BDB_NVRTC_PATH` | Explicit `libnvrtc` shared library file or directory used to compile CUDA kernels when auto-discovery (`CUDA_HOME`, Python site-packages, `LD_LIBRARY_PATH`) cannot locate it. Leave unset on standard CUDA or CPU installs. | Auto-discovery |

#### Out-of-Core Memory Management & Sharding APIs

For massive datasets exceeding RAM (such as 10M–100M+ vectors):

* **`Table.compact_indexes(column: str, target_shard_bytes: int = 536870912)`**: Builds the table level Voronoi artifact at the requested shard size (512 MiB default), reading every vector once and writing shards that hold complete cluster graphs, so a deep query streams whole clusters instead of fanning out across segment sidecars. Returns the shard count, the bytes on disk, and the manifest version the build read. Per segment sidecars are left in place; `retire_covered_vector_indexes` removes them.
* **`Table.preload_indexes(max_memory_bytes: int, spill_to_disk: bool = False)`**: Preloads Voronoi centroids and top-layer graphs up to an advisory RAM budget, keeping inverted lists on disk.
* **`benodb.clear_cache(all: bool = False)`**: Programmatically invalidates all engine index, metadata, block, and byte caches.

### Catalog

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_CATALOG_TYPE` | Catalog implementation: `rest`, `glue`, `hive`, `jdbc`, `nessie`, or `unity`. | Inferred from the URI scheme or `BDB_CONFIG` |
| `BDB_CATALOG_URI` / `BDB_CATALOG_URL` | Catalog endpoint. | None |
| `BDB_CATALOG_NAME` | Warehouse / catalog name to register. | None |
| `BDB_CATALOG_NAMESPACE` | Default namespace for unqualified tables. | None |
| `BDB_CATALOG_CREDENTIAL` | Vendor credential (`client_id:client_secret`, or the provider's equivalent). | None |
| `BDB_CATALOG_TOKEN` | Bearer token for catalog requests. | None |
| `BDB_CATALOG_TIMEOUT_SECS` | Positive integer HTTP request timeout (seconds) for catalog clients; connect timeout is capped at `min(timeout, 10)` s. Raise on high-latency or heavily loaded remote catalogs; invalid/zero values fall back to `30`. | `30` |

See [Catalog Usage](CATALOG_USAGE.md) and `benostream.toml` below for the full
catalog configuration surface.

### MCP Server (`benodb-mcp`)

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_WAREHOUSE` | Local warehouse path exposed to the agent. | System temp dir |
| `BDB_READWRITE_SCHEMAS` | Comma-separated or JSON array of schemas that allow writes. | `["scratch"]` |
| `BDB_READONLY_SCHEMAS` | Comma-separated or JSON array of schemas locked read-only. | `["default", "public"]` |
| `BDB_DEFAULT_WRITE_SCHEMA` | Schema for unqualified table creation. | `scratch` |
| `BDB_EPHEMERAL` | Use a temporary warehouse for this session (`1`/`true`). | `false` |
| `BDB_MCP_CONFIG` | Full JSON configuration string. | None |
| `BDB_EMBEDDING_*` | Embedding generator settings (see [Embeddings](#embeddings)). | See above |

See [`contrib/benodb-mcp/README.md`](https://github.com/benolabsai/benodb/blob/main/contrib/benodb-mcp/README.md)
for the full CLI/JSON mapping.

### Search Gateway (`benodb-search`)

The OpenSearch/Qdrant gateway is a separate component with its own
configuration surface (`BDB_SEARCH_*`, `BDB_QDRANT_BIND`, `BDB_QDRANT_PORT`).
See the
[search gateway README](https://github.com/benolabsai/benodb/blob/main/contrib/benodb-search/README.md)
for the full table.

### Server binaries

The Iceberg REST catalog (`iceberg_rest`) and development PoC gateway (`gateway`) read these variables:

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_ICEBERG_REST_BIND` | Socket address (`ip:port`) for `iceberg_rest` (if unset, binds `127.0.0.1:$PORT`, default port `8181`). Non-loopback binds **require** `BDB_API_KEY` or `BDB_JWT_SECRET`, or the binary exits with status `2`. | `127.0.0.1:8181` |
| `BDB_GATEWAY_ALLOW_DEV` | Explicit opt-in (`1`, `true`, or `yes`) required to start the unauthenticated development PoC `gateway` binary. Without it, `gateway` exits with status `2`. Use `benodb-search` or `benodb-flight` in production. | off (refuses to start) |
| `BDB_GATEWAY_BIND` | Loopback socket address (`ip:port`) for the dev `gateway` binary. Non-loopback addresses are rejected (exit `2`). | `127.0.0.1:3000` |

The Flight SQL server (`benodb-flight`) has its own variables:

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_FLIGHT_BIND` | gRPC bind address. | `127.0.0.1` |
| `BDB_FLIGHT_PORT` | gRPC port. | `50051` |
| `BDB_FLIGHT_MAX_ROWS` | Row cap applied to Arrow Flight results. | `100000` |
| `BDB_FLIGHT_READ_ONLY` | Refuse DDL, DML, and ingest. Set to `1`/`true`. | off |
| `BDB_WAREHOUSE` | Warehouse root for the server. | `./data` |
| `BDB_CATALOG_NAME` | Catalog name to expose. | From `benostream.toml` |

See the [Flight SQL README](https://github.com/benolabsai/benodb/blob/main/server/flight_sql/README.md).


### Cloud Storage & Telemetry

| Variable | Description | Default |
|:---|:---|:---|
| `AWS_ENDPOINT_URL` | Custom S3 endpoint URL (used for RustFS, LocalStack, Ceph). | AWS default |
| `JAEGER_ENABLED` | Enable distributed OpenTelemetry tracing via Jaeger / OTLP. | `false` |
| `BDB_METRICS_BIND` | Bind address for the embedded/Flight metrics HTTP listener (keep `127.0.0.1` unless scraped from a trusted private network or behind auth). | `127.0.0.1` |
| `BDB_METRICS_PORT` | Port for the embedded/Flight metrics HTTP listener. | `9090` |
| `BDB_METRICS_PUBLIC` | Exempt `/metrics` from auth (for an internal Prometheus scraper). | `false` |
| `BDB_OTLP_ENDPOINT` | OTLP/HTTP metrics endpoint (e.g. `http://localhost:4318`). The pusher appends `/v1/metrics` and is disabled when unset. | None |
| `BDB_OTLP_HEADERS` | Comma-separated `key=value` headers for the OTLP push (e.g. `Authorization=Bearer <token>`). | None |
| `BDB_OTLP_INTERVAL_SECS` | OTLP push interval in seconds. Tune higher (e.g. `60`) to lower collector load or lower (e.g. `5`) for short-lived jobs. | `15` |
| `BDB_SERVICE_NAME` | `service.name` resource attribute attached to exported metrics (useful for distinguishing ingest workers from query servers). | `benodb` |

### Development, Test & Benchmark Variables

These are not engine runtime settings. They are read by scripts, tests, or
packaging workflows in this repository.

| Variable | Used by | Description |
|:---|:---|:---|
| `BDB_ALLOW_DEBUG` | `scripts/bench_csr_subgraph.py` | Allow the CSR benchmark to run against a debug build (`1`). |
| `BDB_MAX_DEGREE` | `scripts/bench_csr_subgraph.py` | Degree cap for the generated subgraph. |
| `BDB_DATA` | `scripts/prepare_demo.py`, `scripts/build_three_tier.py`, `scripts/build_demo_dataset.py` | Input directory for downloaded Wikipedia/demo dumps. |
| `BDB_INDEX` | `benchmarks/competitors/run_bench.sh` | Index type selected by the competitor benchmark harness (`hnsw`, `hnsw_tq8`, `hnsw_pq`, ...). |
| `BDB_TABLE_DIR` | `scripts/build_three_tier.py` | Output table directory. |
| `BDB_THREE_TIER_OUT` | `scripts/build_three_tier.py` | Root output directory for the three-tier build. |
| `BDB_EMBED_SHARD_ROWS` | `scripts/prepare_demo.py` | Rows per embedding shard. |
| `BDB_LOAD_CHUNK_ROWS` | `scripts/prepare_demo.py` | Rows per load chunk. |
| `BDB_DEMO_DB` | `examples/web_ui/` | Demo database path for the Streamlit/Dash UIs. |
| `BDB_SKIP_GPU_PROBE` | `python/benodb/__init__.py` | Internal guard that stops the GPU-probe child from recursing. |
| `BDB_SOAK_RSS_CEILING_GB` | `tests/soak.rs` | RSS ceiling for the soak test (default 8 GiB). |
| `BDB_TEST_S3_BUCKET` | S3 multi-writer tests | Bucket used by the concurrency tests. |
| `BDB_WORKLOAD_SEED` | randomized workload tests | LCG seed (default `12345`). |
| `BDB_WORKLOAD_STEPS` | randomized workload tests | Number of randomized steps (default `400` for Rust, `100` for the Flight Python test). |
| `BDB_RELEASE_VERSION` | release workflow / dbt adapter | Forced version string for packaging. |
| `BDB_VERSION` | `docker-compose.production.yml` | Image tag for the search/Flight containers (`latest` by default). |

See [Monitoring & Operations](MONITORING.md) for the full metric catalog and the
per-deployment-mode endpoints.

---

## The benostream.toml File

You can use a TOML file to manage complex configurations, especially for catalogs and multi-cloud storage.

BenoDB looks for this file in the following order:
1. Environment variable `BDB_CONFIG`
2. `./benostream.toml` (current directory)
3. `~/.benostream/config.toml`

### Example Configuration

```toml
[storage]
type = "s3"
bucket = "my-data-lake"
region = "us-east-1"
endpoint = "http://rustfs:9000"

[cache]
memory_limit_gb = 8
block_cache_gb = 8
disk_cache_enabled = true
disk_cache_path = "/mnt/fast-ssd/hdb_cache"

[wal]
durability = "adaptive"

[catalog]
type = "rest"
url = "https://polaris.example.com/api/catalog/v1"
warehouse = "main_warehouse"
credential = "CLIENT_ID:CLIENT_SECRET"
scope = "PRINCIPAL_ROLE:ALL"
token_refresh_interval_secs = 300
```

---

## Storage Credentials

BenoDB uses the standard `object-store` crate, which automatically picks up credentials from:
- **AWS**: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, or IAM Roles.
- **GCP**: `GOOGLE_APPLICATION_CREDENTIALS` (JSON key file path).
- **Azure**: `AZURE_STORAGE_ACCOUNT`, `AZURE_STORAGE_KEY`.

---

## Query Configuration (QueryConfig)

Query-level options are set via the `QueryConfig` struct (Rust). The Python binding exposes the same SQL execution surface through `Table.sql()` and `Session.sql()`.

| Option | Description | Default |
|:---|:---|:---|
| `query_timeout_secs` | Maximum duration before a query is cancelled. Set to `0` for no timeout. | `0` (no timeout) |
| `max_result_rows` | Hard cap on rows returned. Prevents unbounded result sets from exhausting memory. | `10,000,000` |
| `max_concurrency` | Maximum parallel segment readers. Capped at **64** to prevent oversubscription. | Auto-detected (`available_parallelism()`, max 64) |

### Python Example

```python
import benodb as bdb

table = bdb.Table("s3://bucket/my-table")

# The table is registered as 't' for the duration of the query
results = table.sql(
    "SELECT * FROM t WHERE embedding <-> '[0.1, 0.2]'::vector"
)
```

> Query timeouts, result-row caps, and reader concurrency are `QueryConfig`
> fields on the Rust surface; they are not keyword arguments on the Python
> `Table.sql()` method.

### Rust Example

```rust
use benodb::{Table, QueryConfig};

let table = Table::new("s3://bucket/my-table")?;
let config = QueryConfig::default()
    .query_timeout_secs(30)
    .max_result_rows(100_000);

let batches = table.query_with_config("SELECT * FROM documents", config).await?;
```


---

## Vector index configuration

_(merged from the former `CONFIGURATION.md`)_


This guide covers configuration parameters for tuning vector search performance in BenoDB.

## Configuration Parameters

### HNSW Parameters

#### `ef_search`

Controls the search beam width for HNSW index queries.

- **Type**: Integer
- **Default**: 64
- **Range**: 1 - 1000
- **Effect**: Higher values increase accuracy but reduce speed

**Usage** (optimizer hint):
```sql
SELECT /*+ INDEX_HINT(ef_search=128) */
       id, embedding <-> '[0.1, 0.2, 0.3]'::vector AS distance
FROM documents
ORDER BY distance
LIMIT 10;
```

**Python API** (per-query vector filter):
```python
import benodb as bdb

table = bdb.Table("s3://bucket/documents")

results = table.to_pandas(
    vector_filter={
        "column": "embedding",
        "query": [0.1, 0.2, 0.3],
        "k": 10,
        "ef_search": 128,
    }
)
```

**Performance Impact**:
- `ef_search = 32`: Fast, ~90% recall
- `ef_search = 64`: Balanced, ~95% recall (default)
- `ef_search = 128`: Accurate, ~98% recall
- `ef_search = 256`: Very accurate, ~99.5% recall

### IVF Parameters

#### `probes`

Controls the number of IVF clusters to search.

- **Type**: Integer
- **Default**: 10
- **Range**: 1 - 1000
- **Effect**: Higher values increase accuracy but reduce speed

**Usage** (optimizer hint):
```sql
SELECT /*+ INDEX_HINT(probes=20) */
       id, embedding <-> '[0.1, 0.2, 0.3]'::vector AS distance
FROM documents
ORDER BY distance
LIMIT 10;
```

**Python API** (per-query vector filter):
```python
import benodb as bdb

table = bdb.Table("s3://bucket/documents")

results = table.to_pandas(
    vector_filter={
        "column": "embedding",
        "query": [0.1, 0.2, 0.3],
        "k": 10,
        "probes": 20,
    }
)
```

**Performance Impact**:
- `probes = 5`: Fast, ~85% recall
- `probes = 10`: Balanced, ~92% recall (default)
- `probes = 20`: Accurate, ~97% recall
- `probes = 50`: Very accurate, ~99% recall

### Index Control

#### `use_index`

Controls whether to use vector indexes or force sequential scan.

- **Type**: Boolean
- **Default**: true
- **Effect**: When false, forces sequential scan (useful for testing)

**Usage** (optimizer hint):
```sql
-- Force a sequential scan (for testing)
SELECT /*+ INDEX_HINT(use_index=false) */
       id, embedding <-> '[0.1, 0.2, 0.3]'::vector AS distance
FROM documents
ORDER BY distance
LIMIT 10;
```

## Tuning Guidelines

### Accuracy vs Speed Tradeoff

| Use Case | ef_search | probes | Expected Recall | Relative Speed |
|----------|-----------|--------|-----------------|----------------|
| Real-time search | 32 | 5 | ~88% | 4x faster |
| Balanced | 64 | 10 | ~94% | 1x (baseline) |
| High accuracy | 128 | 20 | ~98% | 0.5x slower |
| Maximum accuracy | 256 | 50 | ~99.5% | 0.2x slower |

### Dataset Size Recommendations

**Small datasets (< 100K vectors)**:
```sql
SELECT /*+ INDEX_HINT(ef_search=128, probes=20) */
       id, embedding <-> '[0.1, 0.2, 0.3]'::vector AS distance
FROM documents
ORDER BY distance
LIMIT 10;
```

**Medium datasets (100K - 10M vectors)**:
```sql
SELECT /*+ INDEX_HINT(ef_search=64, probes=10) */ ...   -- defaults
```

**Large datasets (> 10M vectors)**:
```sql
SELECT /*+ INDEX_HINT(ef_search=32, probes=5) */ ...
```

### Dimensionality Recommendations

**Low dimensions (< 128)**:
```sql
SELECT /*+ INDEX_HINT(ef_search=64, probes=10) */ ...
```

**Medium dimensions (128 - 768)**:
```sql
SELECT /*+ INDEX_HINT(ef_search=64, probes=10) */ ...
```

**High dimensions (> 768)**:
```sql
SELECT /*+ INDEX_HINT(ef_search=128, probes=20) */ ...
```

## Benchmarking

### Measuring Recall

```python
import benodb as bdb
import numpy as np

table = bdb.Table("s3://bucket/documents")
query_vector = [0.1, 0.2, 0.3]

# High-recall reference run (wide beam)
reference = table.to_pandas(
    vector_filter={
        "column": "embedding",
        "query": query_vector,
        "k": 100,
        "ef_search": 512,
    }
)
reference_ids = set(reference["id"])

# Run under test (default beam)
results = table.to_pandas(
    vector_filter={
        "column": "embedding",
        "query": query_vector,
        "k": 100,
        "ef_search": 64,
    }
)
result_ids = set(results["id"])

# Calculate recall
recall = len(reference_ids & result_ids) / len(reference_ids)
print(f"Recall@100: {recall:.2%}")
```

### Measuring Latency

```python
import time
import numpy as np
import benodb as bdb

table = bdb.Table("s3://bucket/documents")
vector_filter = {
    "column": "embedding",
    "query": [0.1, 0.2, 0.3],
    "k": 10,
    "ef_search": 64,
}

# Warmup
for _ in range(10):
    table.to_pandas(vector_filter=vector_filter)

# Measure
latencies = []
for _ in range(100):
    start = time.time()
    table.to_pandas(vector_filter=vector_filter)
    latencies.append(time.time() - start)

print(f"P50: {np.percentile(latencies, 50)*1000:.2f}ms")
print(f"P95: {np.percentile(latencies, 95)*1000:.2f}ms")
print(f"P99: {np.percentile(latencies, 99)*1000:.2f}ms")
```

## Advanced Configuration

### Per-Query Configuration

Per-query vector-search hints are supported via SQL comments:

```sql
-- Supported: INDEX_HINT(ef_search=..., probes=...)
SELECT /*+ INDEX_HINT(ef_search=128, probes=20) */
    id, embedding <-> '[0.1, 0.2, 0.3]'::vector AS distance
FROM documents
ORDER BY distance
LIMIT 10;
```

Index build parameters are set during index creation using the fluent `add_index` method:

```python
import benodb as bdb

table = bdb.Table("s3://bucket/my-table")

# TurboQuant 8-bit quantization (default for any dimension multiple of 8)
# 4x compression, isotropic variance equalization via Walsh-Hadamard transform
table.add_index("embedding", "hnsw_tq8")  # or shorthand: "tq8"

# Scalar Quantization 8-bit (when build time dominates or no rotation is wanted)
# Native coordinate encoding with no rotation and 2x faster index build
table.add_index("embedding", "hnsw_sq8")  # or shorthand: "sq8"

# TurboQuant 4-bit quantization (Maximum compression for ultra-large datasets)
# 8x compression, nibble packing with a fitted 16 level codebook
table.add_index("embedding", "hnsw_tq4")  # or shorthand: "tq4"

# Custom HNSW parameters (uncompressed Float32)
table.add_index(
    "embedding",
    {
        "type": "hnsw",
        "complexity": 16, # Max connections per node (formerly 'm')
        "quality": 200,    # Construction beam width (formerly 'ef_construction')
    }
)

# Product Quantization (PQ)
table.add_index(
    "embedding",
    {
        "type": "hnsw_pq",
        "compression": 32 # PQ subspaces (formerly 'subspaces')
    }
)
```

### Quantization Architecture: Blocked Rotation and Eight Coordinate Padding

BenoQuant mixes coordinates with a block diagonal Walsh-Hadamard transform
before scalar quantization. Each block holds eight coordinates, so the transform
is exact for any dimension that is a multiple of eight and pads only to the next
multiple of eight. A 768-dimensional vector stays 768 codes; it no longer
becomes 1,024.

The blocked transform is orthogonal up to a factor of eight,
$\|H_8 z\|^2 = 8\|z\|^2$. Distance evaluation rotates the query the same way and
divides by eight, so calibrated L2 distances remain comparable across segments
that were trained on different ranges.

| Dimension | TQ4 bytes/vector before | TQ4 after | TQ8 bytes/vector before | TQ8 after |
| :--- | ---: | ---: | ---: | ---: |
| 384 | 258 | 194 | 512 | 386 |
| 768 | 514 | 386 | 1,024 | 770 |
| 1,536 | 1,026 | 770 | 2,048 | 1,538 |

The after column includes the two byte f16 renormalization scalar, which both
bit widths now carry. At 8 bit the scalar removes the length shrinkage that
uniform quantization introduces. At 4 bit it was already present.

#### Level placement at 4 bit

Uniform levels spread over the global minimum and maximum spend much of the
code space on sparse tails. TQ4 now stores a 16 level Lloyd-Max codebook fitted
to the rotated marginal, which is the same one dimensional distribution in every
coordinate. Encoding picks the nearest level, decoding multiplies that level by
the per vector renormalization scalar, and the graph build distance decodes
through the same codebook. TQ8 keeps uniform levels, where the gap to optimal
placement is small.

#### Measured recall

Setup: the first 6,000 vectors of each ann-benchmarks corpus train the encoder,
the first 200 test vectors are queries, $k = 10$, and the reference ranking is
the exact distance over the same 6,000 vectors. The L2 corpora use L2; glove
uses cosine.

| Corpus | $D$ | TQ4 before | TQ4 after | TQ8 before | TQ8 after |
| :--- | ---: | ---: | ---: | ---: | ---: |
| sift-128-euclidean | 128 | 0.8340 | 0.8775 | 0.9875 | 0.9865 |
| glove-100-angular | 100 | 0.8340 | 0.8710 | 0.9845 | 0.9875 |
| fashion-mnist-784-euclidean | 784 | 0.8135 | 0.9125 | 0.9930 | 0.9905 |

The TQ4 gain comes from the codebook, not from the blocked rotation alone.
Blocked rotation with uniform levels measured 0.8195, 0.8005, and 0.7165 on the
same three corpora. That is why the codebook landed with the format change
instead of after it.

#### Optional per coordinate calibration (TQ4)

`hnsw_tq4` can fit a shift and a scale per rotated coordinate before
quantization. The decode maps back to the rotated space, so the metric is
unchanged and the code width does not move. The pass is off by default. On the
same 6,000 vector slice the measured Recall@10 changes were:

| Corpus | TQ4 uncalibrated | TQ4 calibrated | Delta |
| :--- | ---: | ---: | ---: |
| sift-128-euclidean | 0.8775 | 0.9170 | +0.0395 |
| glove-100-angular | 0.8710 | 0.8850 | +0.0140 |
| fashion-mnist-784-euclidean | 0.9125 | 0.9405 | +0.0280 |

Enable it in Python with `table.quantize("embedding", type_="TQ4", calibrate=True)`
or in Rust with `IndexAlgorithm::hnsw_tq4_calibrated()`. TQ8 does not expose
calibration: a per coordinate rescale removes the shared uniform grid that TQ8
depends on, and the measured result was not consistently positive.

#### Choosing between TQ8, TQ4, and SQ8

`hnsw_tq8` is the default recommendation at every dimension that is a multiple
of eight. `hnsw_tq4` gives up about four recall points on SIFT and GloVe and
about eight on Fashion-MNIST for half the code width. `hnsw_sq8` skips the
rotation and fits one scale and offset per coordinate. It remains the better
choice when index build time dominates, because ingest performs no transform
per vector, or when a column must stay interpretable coordinate by coordinate.
The older argument that SQ8 avoids 25 to 33 percent padding bloat no longer
applies: blocked TQ8 carries no power of two padding at 384, 768, or 1,536.

A dimension that is not a multiple of eight still pads to the next multiple:
100 becomes 104, a 4 percent overhead, and 1,002 becomes 1,008. Two stage
retrieval with `refine_factor` remains the way to push recall above 0.95
regardless of quantizer: the compressed index supplies candidates and exact
Float32 rescoring from Parquet decides the final order.

```python
# Querying with Two-Stage Exact Rescoring in Python:
results = table.to_pandas(
    vector_filter={
        "column": "embedding",
        "query": query_vector,
        "k": 10,
        "ef_search": 128,
        "refine_factor": 4,  # Over-fetch 40 candidates from index, rescore with exact F32 from Parquet
    }
)
```

## Troubleshooting

### Slow Queries

**Symptom**: Queries taking longer than expected

**Solutions**:
1. Reduce `ef_search` or `probes` for faster (but less accurate) results
2. Check if index exists: `SHOW INDEXES FROM table_name`
3. Verify index is being used: Check query plan
4. Consider using binary vectors for 32x speedup

### Low Recall

**Symptom**: Missing relevant results

**Solutions**:
1. Increase `ef_search` or `probes`
2. Verify index quality: Rebuild if necessary
3. Check vector normalization (for cosine distance)
4. Ensure query vector has same preprocessing as indexed vectors

### Out of Memory

**Symptom**: OOM errors during queries

**Solutions**:
1. Reduce `ef_search` to lower memory usage
2. Use binary vectors for 32x memory reduction
3. Use sparse vectors for high-dimensional sparse data
4. Increase available memory

## Best Practices

1. **Start with defaults**: Use default parameters (ef_search=64, probes=10) initially
2. **Measure first**: Benchmark recall and latency before tuning
3. **Tune incrementally**: Adjust one parameter at a time
4. **Monitor production**: Track recall and latency metrics in production
5. **Document settings**: Record configuration choices for reproducibility

## Configuration Reference

| Hint key | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `ef_search` | Integer | 64 | 1-1000 | HNSW search beam width |
| `probes` | Integer | 10 | 1-1000 | IVF clusters to search |
| `use_index` | Boolean | true | true/false | Enable/disable index usage |
