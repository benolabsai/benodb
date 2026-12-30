# BenoDB Documentation

BenoDB is an index-overlay engine for the lakehouse built in Rust. It layers reconstructible, persistent secondary indexes—HNSW vector search, BM25 Okapi full-text, Roaring Bitmaps, JSON path filters, and CSR graphs—directly onto Apache Iceberg tables in object storage.

> **⚠️ Deployment Security Notice:** BenoDB network servers (`benodb-flight`, `bdb-search`, and `benodb-mcp`) do not terminate TLS natively. They support stateless authentication (`BDB_API_KEY` or JWT tokens), but should be deployed on a trusted internal network or bound to `127.0.0.1` behind a reverse proxy that terminates TLS. See [SECURITY.md](https://github.com/benolabsai/benodb/blob/main/SECURITY.md).
>
> **⚠️ Durability Notice:** On remote tables (`s3://`, `gs://`, `az://`, `abfs://`), `WalDurability::Sync` (the default) mirrors every batch to immutable `<table>/_wal/<segment>/part-<seq>.arrow` objects before acknowledging it, so acknowledged writes survive host or container loss (`RPO = 0`). `BDB_WAL_DIR` controls local staging only (affecting restart re-download volume, not durability). See [RECOVERY_RUNBOOK.md](RECOVERY_RUNBOOK.md) and [RELEASING.md](RELEASING.md#durability-model-read-this-before-deploying).

---

## 🔌 Connectors & Integrations

BenoDB provides native connectors and API bridges for data engineering and AI ecosystems:

* **[Python Client & Vector API](https://www.benolabsai.com/docs/integrations/python.html)**: Embedded PyO3 bindings with zero-copy PyArrow integration, `Table` operations, vector search, and SQL sessions.
* **[Apache Spark Connector](https://www.benolabsai.com/docs/integrations/spark.html)**: Native DataSource V2 connector for Spark 3.5 & 4.x with vector UDFs, secondary index pushdown, catalog stored procedures, and row-level operations.
* **[Trino Connector](https://www.benolabsai.com/docs/integrations/trino.html)**: Distributed SQL queries over Iceberg tables with index-accelerated predicate pushdown and graph traversal functions.
* **[dbt Adapter](https://www.benolabsai.com/docs/integrations/dbt.html)**: `dbt-benodb` adapter for analytics engineering, incremental materializations, and vector/graph macros.
* **[Arrow Flight SQL Gateway](https://www.benolabsai.com/docs/integrations/flight_sql.html)**: High-performance single-process gRPC database endpoint for polyglot clients (Go, C++, JDBC/ODBC) and BI tools.
* **[REST Search Gateway](https://www.benolabsai.com/docs/integrations/search_gateway.html)**: Drop-in REST compatibility subset for OpenSearch / Elasticsearch 7.10 (port 9200) and Qdrant v1.x (port 6333).
* **[Model Context Protocol (MCP)](https://www.benolabsai.com/docs/integrations/mcp.html)**: AI agent tool server for LLMs and autonomous agents (Claude Desktop, Cursor, Antigravity).
* **[Java JNI Bridge](https://www.benolabsai.com/docs/integrations/java_jni.html)**: Low-level Arrow C Data Interface bridge powering JVM query engines.

---

## 📚 Topics & Architecture Guides

### 1. Getting Started & Architecture
* **[2-Minute Quickstart](QUICKSTART.md)**: Lightning-fast guide to install, write records, and run vector search and pgvector SQL.
* **[Installation Guide](INSTALLATION.md)**: Hardware acceleration (CUDA/Metal), connectors build, Docker, and security guidelines.
* **[Core Architecture](ARCHITECTURE.md)**: The indexed lakehouse philosophy, storage layout, write path, and overlay invariants.
* **[ADR-001: Tightened Index Overlay Contract](https://www.benolabsai.com/docs/guides/adr_001.html)**: Compound Puffin bundles, artifact lifecycle, and metadata synchronization.
* **[ADR-002: Global Vector Clustering](https://www.benolabsai.com/docs/guides/adr_002.html)**: Cluster-keyed index artifacts, sequential Puffin sharding, and index-only compaction.
* **[ADR-003: Graph RAG Hybrid Memory](https://www.benolabsai.com/docs/guides/adr_003.html)**: O(V) resident state over a mmap'd CSR, with the O(E) edge set kept out-of-core.
* **[ADR-004: Observability Pipeline](https://www.benolabsai.com/docs/guides/adr_004.html)**: Metrics registry, exporters, OTLP push, and health endpoints.
* **[ADR-005: SQL DDL & Maintenance Surface](https://www.benolabsai.com/docs/guides/adr_005.html)**: AST interception for CREATE/ALTER/DROP/OPTIMIZE/TRUNCATE/VACUUM, `ALTER TABLE … EXECUTE` actions, and `SET`/`SHOW benostream.*`.
* **[ADR-006: Trino Table-Function Pushdown](https://www.benolabsai.com/docs/guides/adr_006.html)**: Why vector and graph access goes through table functions rather than `applyTopN`, and the procedures that mirror the Spark maintenance surface.
* **[ADR-007: Native Connector Architecture](https://www.benolabsai.com/docs/guides/adr_007.html)**: Iceberg-free Spark DSv2, UDF exposure through pass-through SQL and table functions, and the Scala/Trino version matrix.
* **[ADR-008: PendingCommit Transaction State Machine](https://www.benolabsai.com/docs/guides/adr_008.html)**: Explicit `Staging -> ManifestCommitted -> IcebergPublished` commit phases, linearizable `buffer_epoch` read double-check, segmented WAL rotation/watermark pruning, and V3/REST CAS convergence.
* **[ADR-009: Catalog Parity & CAS Hardening](https://www.benolabsai.com/docs/guides/adr_009.html)**: Every catalog adapter compare-and-swaps on `metadata_location` and surfaces a lost race as a retryable conflict.
* **[ADR-010: Iceberg V3 & Cross-Engine Conformance](https://www.benolabsai.com/docs/guides/adr_010.html)**: Spec-exact `deletion-vector-v1` writes, published row lineage, and a foreign reader that shares no engine code as the acceptance test.
* **[ADR-011: Iceberg Format Layer as a Standalone Spec-Only Crate](https://www.benolabsai.com/docs/guides/adr_011.html)**: The Iceberg metadata layer lives in `benodb-iceberg`, and its public API speaks only spec concepts.
* **[ADR-012: Standard Primitives Only, No Signing Keys in the Core, Hybrid-PQ Migration](https://www.benolabsai.com/docs/guides/adr_012.html)**: JWT algorithm allow-list (`HS256` / `RS256`), TLS terminated at the proxy (hybrid X25519+ML-KEM target), no private keys in the core, and the NIST IR 8547 migration timeline.

### 2. Table Storage & Catalogs
* **[Apache Iceberg Storage & Zero-Copy Interop](ICEBERG_STORAGE.md)**: Unified architecture guide to native Iceberg V2/V3 storage, PyIceberg validation, metadata specifications, partition/sort evolution, and multi-engine zero-copy reads (DuckDB, Spark, Trino).
* **[Iceberg Format Compatibility](ICEBERG_COMPATIBILITY.md)**: Granular conformance matrix for Apache Iceberg V2 and V3 specifications.
* **[Iceberg V2/V3 APIs & Evolution](ICEBERG_V2_V3_API.md)**: Sort orders, partition spec evolution, row lineage, and statistics.
* **[Catalog Integration Guide](CATALOG_USAGE.md)**: Production catalog configuration for Apache Polaris, Project Nessie, AWS Glue, Hive Metastore, Databricks Unity, and JDBC.

### 3. Query, Search & Vector Processing
* **[pgvector SQL Guide](PGVECTOR_SQL_GUIDE.md)**: ANSI SQL vector search using standard PostgreSQL pgvector operators (`<->`, `<=>`, `<#>`).
* **[Python Vector API Reference](PYTHON_VECTOR_API.md)**: Standalone batch vector distance functions, sparse vectors, and bit-packed Hamming distances.
* **[Tensor Stack: PyTorch, safetensors, and Candle](TENSOR_STACK.md)**: How the four tensor layers relate (Arrow, DLPack, PyTorch/Candle runtimes, the safetensors checkpoint format), which runtime to pick, and install recipes for Python, Candle, tch/LibTorch (CPU, CUDA, MPS, ROCm), and safetensors.
* **[Tensor Interoperability](TENSOR_INTEROP.md)**: Zero copy DLPack for CPU float32, the optional Candle adapter, and the optional PyTorch (`tch`) adapter plus the `benodb[torch]` Python extra and LibTorch 2.15 release asset.
* **[Local Knowledge Base with MCP](BENODB-MCP_SETUP.md)**: Index repositories, issues, and agent sessions into a local hybrid index served to any MCP client.
* **[Hardware Acceleration & GPU Setup](GPU_SETUP_GUIDE.md)**: Setting up NVIDIA CUDA (dynamic NVRTC), Apple Metal, and Vulkan/WGPU for batch operations.

### 4. Graph Analytics & Graph RAG
* **[Graph RAG & Edge Tables](GRAPH_RAG_EDGE_TABLES.md)**: Managing relationship graphs in Iceberg edge tables, automated CSR graph indexing, NetworkX interoperability, and SQL graph table functions.

### 5. Operations, Hardening & Security
* **[Configuration Reference](CONFIGURATION.md)**: Complete reference of all environment variables, memory knobs, and engine thresholds.
* **[Concurrency & Durability](CONCURRENCY.md)**: Write buffers, WAL durability modes, optimistic concurrency control, and compaction barriers.
* **[Resource Limits & Memory Budget](RESOURCE_LIMITS.md)**: Engine memory caps, block cache tuning, and Rayon thread pool scaling.
* **[Admin CLI Reference](ADMIN_CLI.md)**: Command-line utilities for table inspection, index verification, compaction, and diagnostics.
* **[Monitoring & Observability](MONITORING.md)**: Prometheus metrics endpoints, OpenTelemetry traces, and health check probes.
* **[Releasing & Stabilization Policy](RELEASING.md)**: Release-line deferral rules, the pre-tag gate list, and the remote-table WAL durability prerequisite.
* **[Recovery Runbook](RECOVERY_RUNBOOK.md)**: Operational runbook for crash recovery, WAL truncation, and index reconciliation.
* **[Zero-Panic Policy](NO_PANIC_POLICY.md)**: Engineering invariants ensuring production paths fail gracefully with descriptive errors instead of crashing.
* **[Dependency Risk Analysis](https://github.com/benolabsai/benodb/blob/main/docs/governance/DEPENDENCY_RISK.md)**: Supply chain posture, reviewed dependency advisories, and dated resolution tracking.

### 6. Tutorials & Walkthroughs
* **[Tutorial 1: AI Retrieval via MCP](https://www.benolabsai.com/docs/tutorials/01_ai_retrieval_mcp.html)**: Building an agentic retrieval pipeline with MCP tools.
* **[Tutorial 2: JSON Document Retrieval](https://www.benolabsai.com/docs/tutorials/02_json_document_retrieval.html)**: Inverted JSON path indexing and extraction.
* **[Tutorial 3: Graph Traversal](https://www.benolabsai.com/docs/tutorials/03_graph_traversal.html)**: Traversing multi-hop entity relationships with SQL table functions.

### 7. Evaluation & Project Roadmap
* **[Benchmarking Methodology](BENCHMARKING.md)**: Reproducibility contract, test harnesses, and competitive analysis guidelines.
* **[Benchmarking Plan](BENCHMARKING_PLAN.md)**: Workloads, competitor matrices, and evaluation dimensions.
* **[MuSiQue GraphRAG Results](MUSIQUE_GRAPHRAG.md)**: Multi-hop retrieval parity with Zilliz/HippoRAG (engine-native two-stage, no hosted LLM).
* **[Production Readiness Assessment](PRODUCTION_READINESS_ASSESSMENT.md)**: Verification of core invariants and stability milestones.
* **[Supported Surface & Build Matrix](SUPPORT_MATRIX.md)**: Shipped platforms/ABIs, cargo feature gates, trusted vs untrusted surfaces, and known limitations.
* **[API & Surface Parity](API_PARITY.md)**: The parity contract across core, Python (PyO3), JNI (Trino/Spark) and the SQL connectors, enforced by tests, plus the tracked parity gaps.
* **[Project Roadmap](ROADMAP.md)**: Architecture status, shipped milestones, and planned roadmap items.
