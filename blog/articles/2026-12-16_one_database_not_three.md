# Why Your AI Stack Needs One Database, Not Three

*How snapshot-bound retrieval indexes unify vector, lexical, and graph search around open lakehouse tables*

Many production AI stacks do not stay small. They start with an embedded vector store or PostgreSQL with pgvector. Lexical filtering, section hierarchies, and multi-hop evidence paths arrive next. OpenSearch can cover dense k-nearest neighbor (k-NN) search and Okapi BM25 lexical scoring in one cluster, and Qdrant handles dense-sparse hybrid retrieval. Graph traversal usually brings in a dedicated engine such as Neo4j or Amazon Neptune anyway.

Each extra engine adds a storage footprint, a synchronization contract, and a network boundary beside the canonical lakehouse. Engineers end up operating two or three retrieval services that hold overlapping copies of the same documents. BenoDB v0.19.1, a Developer Preview engine, binds derived vector, lexical, scalar, and graph indexes to snapshots of open Apache Iceberg, Delta Lake, and Apache Hudi tables. This article covers the architecture, measured behavior, and the workloads where specialized services remain the better fit.

## 1. The Problem: Multiple Retrieval Systems

Many production stacks pair one search service with one graph database; some carry three engines. Section 3 models both two-system and three-system topologies. Every topology duplicates storage, schedules synchronization, and stitches results across network boundaries:

![The Multi-Service Retrieval Stack](2026-12-16_one_database_not_three_retrieval_stack.svg)

<details>
<summary>View Mermaid Flowchart Source</summary>

```mermaid
flowchart TB
    DS["Document Store<br/>(Iceberg / S3)"]
    VDB["Vector Database<br/>(Pinecone / Qdrant)"]
    FTS["Full-Text Search<br/>(Elastic / OpenSearch)"]
    GDB["Graph Database<br/>(Neo4j / Neptune)"]

    DS -->|"CDC / Streaming Sync"| VDB
    DS -->|"CDC / Streaming Sync"| FTS
    DS -->|"Batch / Stream ETL"| GDB
```

</details>

*Fragmented storage representations, cross-system synchronization, separate query interfaces, and multi-stage retrieval*

### Storage, synchronization, and drift

A three-engine stack keeps chunks and dense vectors in a vector database, inverted lists and payloads in a search cluster, and entities and adjacency lists in a graph store. Each store bills for its own storage footprint and working set. When services cross Availability Zone (AZ) boundaries, replicated data and retrieval calls add inter-AZ transfer charges; cross-region and internet traffic adds egress fees.

Synchronization turns each update into a race. In an illustrative update path, a change reaches the vector index in 500 ms, the search index in 1 to 5 seconds depending on refresh settings, and the graph database on a 15-minute cron batch. Those are example timings, not industry-wide measurements. An agent can retrieve a chunk, fail a keyword check because search lags, then follow a graph edge to a node deleted ten minutes earlier.

Snapshot-bound indexes contain that race within one table. BenoDB binds a table's retrieval sidecars to the snapshot it reads. Cross-table transactions do not exist: `doc_chunks` and `doc_links` commit per table, and application code owns consistency between them. The gain is eliminating cross-database synchronization for each table's retrieval structures.

Embedding drift fails more quietly. Swapping a 1,536-dimensional model for another of the same width, or changing chunk boundaries, passes dimensionality checks while vector distances degrade. Schema changes fan out as well. A compatible Iceberg addition may be metadata-only, yet the same field change must reach search mappings, graph labels and Cypher queries, vector payload schemas, and metadata filters. Each projection adds a contract to test and maintain. Canonical evolution within a table still requires index reconstruction when changes affect indexed columns, embedding representations, or index definitions.

### Retrieval latency across services

Individual lookups can return in 5 to 15 ms, but a Graph Retrieval-Augmented Generation (Graph RAG) query performs more work: dense and lexical candidate discovery, Reciprocal Rank Fusion and chunk hydration, graph expansion, then neighbor passage hydration. Connection pools and HTTP/2 cut handshake cost. Round-trips, serialization, and result reconciliation remain before the large language model (LLM) emits a token.

An in-process engine does not remove that algorithmic work. It removes network boundaries, serialization passes, and independent result sets. That is an architectural simplification; it is not a claim that one embedded engine outruns every tuned distributed service on raw execution time. End-to-end live-network pipeline benchmarks remain future work.

## 2. The Architectural Alternative: The Indexed Lakehouse

Retrieval workloads fit an analytical pattern. Documents are immutable or append-mostly, queries need point-in-time snapshots, and source data already resides in lakehouse tables. When indexes derive from committed canonical data, they can live as sidecar artifacts tied to the table lifecycle instead of separate database replicas.

![The Indexed Lakehouse Architecture](2026-12-16_one_database_not_three_indexed_lakehouse.svg)

<details>
<summary>View Mermaid Flowchart Source</summary>

```mermaid
flowchart TB
    subgraph BDB["BenoDB Engine"]
        direction TB
        subgraph LH["Open Lakehouse Tables (Iceberg / Delta / Hudi)"]
            direction TB
            DC["doc_chunks<br/>text + embedding + metadata"]
            DL["doc_links<br/>source + target + relation + weight"]
        end
        HNSW["HNSW Vector Index<br/>Puffin sidecar"]
        BM25["BM25 Text Index<br/>Puffin sidecar"]
        CSR["CSR Graph Index<br/>Puffin sidecar"]
        DC -->|derive| HNSW
        DC -->|derive| BM25
        DL -->|derive| CSR
    end
```

</details>

*One canonical lakehouse, derived sidecars bound to snapshots, and open Parquet files*

### The lakehouse as integration boundary

Table format commits, snapshots, schema evolution, and interoperable readers already supply the governing lifecycle. BenoDB attaches Hierarchical Navigable Small World (HNSW), BM25, Roaring Bitmap, and Compressed Sparse Row (CSR) sidecars to committed table state. When a sidecar is missing or stale, the query falls back to Parquet scans.

The advantage is not zero index storage. Sidecars consume memory and disk, and building them costs CPU and I/O. What changes is ownership: they become reconstructible artifacts governed by the table lifecycle rather than independently operated database replicas.

Canonical Parquet remains the source of truth. Sidecars record the source snapshot ID, source Parquet SHA-256 checksum, row count, and index checksum. Writes buffer through a write-ahead log (WAL), commit Parquet, then attach indexes; a published manifest may reference only uploaded, verified artifacts. An index is skipped if its recorded source-file checksum or its own artifact checksum fails verification. Unindexed files scan Parquet, and `recover_indexes` rebuilds sidecars for externally rewritten segments.

Fallback preserves correctness at the cost of speed. A missing or stale sidecar triggers an exact flat scan with exact recall and much higher latency. Graph queries can build their view from edge rows instead of CSR sidecars. Scanning 5 million raw 1,024-dimensional float vectors (approximately 20.5 GB) takes seconds per query, so fallback is a safety net, not steady-state serving.

Vector sidecars store float or quantized codes in contiguous buffers sized for distance calculations. BenoQuant block-rotated quantization shrinks each code: `hnsw_tq8` stores 8-bit codes at one quarter of float32 size, and `hnsw_tq4` stores 4-bit codes at one eighth. Native `hnsw_sq8` and product quantization (`hnsw_pq`) trade recall for footprint; optional Stage 2 exact rescoring from Parquet recovers recall.

Detached overlay mode indexes a table another engine owns. It tails the table's metadata pointer with a lightweight request instead of listing the bucket, polls on an interval or on demand, and indexes only newly added or compacted Parquet files. Surviving files keep their sidecars. Cross-database CDC pipelines disappear, while local CPU, temporary spill space, and a memory-scaled build budget remain part of the deployment.

### Embedding provenance: a declared contract, not an audit trail

BenoDB can record an optional embedding contract in Iceberg table properties (`benodb.embedding.model`, `.dim`, `.provider`, `.endpoint`, `.query_prefix`) and mirror it for Spark, Trino, and PyIceberg. Supported writes enforce the declared dimension. A populated table rejects changing or removing the model or dimension, and credentials remain in process environment variables rather than table metadata.

The contract is not full lineage. Vector values do not reveal their source model, so a same-width wrong model or a direct Parquet write can bypass the guard. Snapshot summaries do not record per-commit model revisions or chunker versions. Teams that need that provenance should store model-revision and chunker-version columns or write each revision to a separate table.

## 3. What Consolidation Changes Economically

Cloud infrastructure costs reflect both workload demand and deployment topology. A two-service or three-service stack must provision independent storage, replicas, managers, brokers, and cross-service networking. The Indexed Lakehouse moves retrieval indexes onto the lakehouse lifecycle and leaves one query path for Structured Query Language (SQL), hybrid search, and graph functions:

| Dimension | Multi-Service Stack (Vector + Search + Graph) | The Indexed Lakehouse (BenoDB) |
|---|---|---|
| Services | 2 to 3 independent clusters | One embedded library, optionally exposed through a single-process Flight SQL server |
| Data copies | Engine-specific formats | 1 canonical data representation; sidecars add physical storage |
| Synchronization | CDC and streaming pipelines | No cross-database CDC; snapshot-bound sidecars |
| Schema changes | Propagate and re-index across engines | Per-table schema evolution and targeted index reconstruction |
| Retrieval | Application coordinates parallel and sequential RPCs | One in-process Apache DataFusion engine: SQL with pgvector operators, hybrid search, and graph functions |
| Portability | Proprietary formats | Open Iceberg, Delta Lake, or Hudi on Parquet |
| Failure modes | Split-brain states, dangling IDs, model drift | Per-table atomic commits and Parquet recovery; cross-table consistency is application-managed |

A 5-million-chunk Graph RAG corpus (approximately 5 GB text, 1,024-dimensional embeddings, 10 million edges) needs about 53 GB modeled as canonical Parquet plus derived HNSW, BM25, and CSR sidecars. Roughly 30 GB of that is the hot sidecar working set, which fits on one node with local Non-Volatile Memory Express (NVMe) storage. The separate BigANN 100M experiment is a different 128-dimensional uint8 vector-search workload on a research dataset, not an extrapolation of this 5-million-chunk model; Section 4 reports its 22.33 GiB TQ4 index under a 4 GiB cgroup at 18.59 queries per second (QPS).

Multi-service resilience sets the instance count. The model assumes OpenSearch with 3 managers and 2 data nodes in the two-AZ rows, and 3 managers plus 3 data nodes in the three-AZ row, 2 Neptune instances, 2 self-managed vector nodes, and Amazon Managed Streaming for Apache Kafka (MSK) brokers. The three-AZ row runs 3 MSK brokers with replication factor 3 across three AZs and `min.insync.replicas=2`. In the two-AZ rows, OpenSearch loses manager quorum if the AZ holding two managers fails, and two brokers block writes when one broker is lost. Those rows carry reduced failure tolerance.

**Illustrative infrastructure sizing.** The table models Amazon Web Services (AWS) us-east-1 list prices from Q4 2026 at 730 hours/month.

| Scenario | Footprint | Estimated monthly cost |
|---|---|---|
| Three-system (Vector + Search + Graph), two-AZ reduced tolerance | 11 nodes (5 OpenSearch, 2 vector, 2 Neptune, 2 MSK) | approximately $2,550–$2,800 |
| Three-system (Vector + Search + Graph), three-AZ with two vector nodes | 13 nodes (6 OpenSearch, 2 vector, 2 Neptune, 3 MSK) | approximately $2,830–$3,120 |
| Two-system (Search + Graph), two-AZ reduced tolerance | 9 nodes | approximately $1,960–$2,210 |
| Indexed Lakehouse, single node: 32 GiB or 64 GiB RAM | 1 node | approximately $252 or $315 |

These are capacity-planning estimates, not an AWS quote or benchmark result. They use representative on-demand instance classes; managed services and existing enterprise capacity change the totals. The three-AZ scenario spreads OpenSearch managers and data nodes plus MSK brokers across three AZs, but its two vector nodes form a primary/replica pair rather than a three-AZ distributed vector topology. A single BenoDB node has no automated failover: if it terminates, service pauses until a replacement mounts the table. Under these assumptions, one query node models 60–75% lower monthly cost than the non-HA baseline and 85–90% lower than the modeled replicated tiers. These figures compare infrastructure footprints, not equivalent service availability, operational support, or service-level guarantees. Cost is supporting evidence, not the primary proof. Preview maturity and cold-cache object-store request or egress fees can change the picture.

**Rate inputs for the model (Q4 2026 us-east-1 list snapshot, 730 h/mo).** Option A uses an `i4i.xlarge` at $0.343/hr with its 937 GB local NVMe included; Option B uses an `r7g.2xlarge` at $0.4284/hr. Self-managed vector nodes are modeled as two `r7g.2xlarge`-class 64 GiB EC2 instances with gp3 EBS and one replica. OpenSearch uses 3 `c6g.large.search` managers plus 2 `r6g.xlarge.search` data nodes (3 data nodes in the three-AZ row); Neptune uses 2 `db.r6g.large` instances; MSK uses `kafka.m5.large` brokers. Compute/storage totals include modeled gp3 EBS and managed-service storage allocations and exclude the workload-dependent $160–$410/month inter-AZ traffic and ETL line. A production quote still requires instance-level sizing.

## 4. Does It Actually Work? Evidence and Boundaries

Claims about architectural consolidation need measured behavior, including the workloads where specialized engines win. Published results come from the project's benchmark harnesses. Most vector runs use an 8 vCPU, 16 GiB envelope on research datasets; embedded engines run in process, while client-server engines include an RPC round-trip. The numbers characterize isolated operations, not the 5-million-chunk sizing model, and different host envelopes should not be compared.

### Lexical and vector search

BenoDB is not the fastest pure lexical engine. OpenSearch beats it on BM25 throughput and latency, and BenoDB's BM25 quality is slightly lower on all three Benchmarking Information Retrieval (BEIR) sets:

| BEIR dataset | OpenSearch QPS / median | BenoDB QPS / median | OpenSearch Recall@10 | BenoDB Recall@10 |
|---|---|---|---|---|
| SciFact | 756.1 / 1.15 ms | 344.5 / 2.80 ms | 0.8196 | 0.7909 |
| ArguAna | 130.0 / 6.68 ms | 53.9 / 17.86 ms | 0.7461 | 0.6558 |
| NFCorpus | 1,141.0 / 0.87 ms | 740.4 / 1.12 ms | 0.1532 | 0.1491 |

Tantivy leads all three as well. Workloads needing 10,000 QPS with strict sub-5 ms service-level agreements (SLAs) should retain OpenSearch or Tantivy.

Vector search is more competitive with database engines, though specialized in-memory libraries still lead. On SIFT-128 (20k vectors, 500 queries), FAISS reaches 10,172.3 QPS and HNSWlib 7,180.3 at 1.0 Recall@10. BenoDB f32 reaches 1,485.9 QPS at 0.671 ms median and 0.9970 Recall@10, ahead of pgvector (1,231.9 QPS), Qdrant (959.1), Weaviate (938.7), LanceDB (902.8), Milvus (539.9), and OpenSearch (450.8). Ordering shifts with the dataset: on Fashion-MNIST, pgvector reaches 911.3 QPS at 1.0 recall while BenoDB f32 reaches 670.6 at 0.9976. Engines run at standard parameters, so the rows compare observed QPS at varying recall.

### Out-of-core execution

In the BigANN 100M experiment, BenoDB served 100 million vectors under a 16 GiB cgroup using an out-of-core index whose working set exceeded available RAM. Under that cgroup on BigANN 100M (128-dimensional uint8, L2), BenoQuant TQ4 with exact rescoring (`refine_factor=4`) reaches 0.9870 Recall@10 at 36.6 QPS while peaking at 8,191 MiB and reading 3.76 MiB per query from NVMe. The 8-bit tiers spend about 13.0 to 13.9 GiB: native SQ8 reaches 0.9795 recall at 51.5 QPS, and TQ8 reaches 0.9710 at 53.3 QPS. In a separate 4 GiB cgroup configuration, sequential streaming lets the 22.33 GiB TQ4 index run at 18.59 QPS against 1.65 QPS under demand paging. On Cohere 10M (768-D), TQ4 reaches 0.9884 Recall@10 at 69.1 QPS while peaking at 5,736.5 MiB.

### Hardware acceleration and sparse Parquet reranking

Cold page-cache traffic is a design input, not an afterthought. On BigANN 10M, 32 KiB Parquet pages with Arrow `RowSelection` read 2.51 MiB per query cold versus 49.55 MiB at 1 MB pages; warm codes reach 1,101.3 QPS. Graphics processing unit (GPU) execution targets batch distance matrices, not graph traversal. Single-GPU `bdb.cdist` measures 8.34 to 19.41 times CPU throughput across 512 to 2,048 query batches. The 100M and Cohere rows ran locally on an AMD Ryzen 9 5900XT host with 8 vCPU pinned and a 16 GiB cgroup calibrated to emulate the Azure `Standard_D8lds_v5` envelope, not in a live Azure cloud; the 20k competitor matrix ran on the same host under its own 8-core envelope.

### Graph and hybrid retrieval

On `snap-roadnet-ca` (1.97 million nodes, 5.53 million edges), BenoDB builds its CSR representation in 14.8 s and runs PageRank in 2.75 s. Neo4j 5.26 with Graph Data Science (GDS) takes 82.2 s for the measured edge-list load (`UNWIND ... MERGE`) plus `gds.graph.project` setup, and 31.7 s for execution. On `snap-web-google`, BenoDB runs PageRank in 1.58 s against Neo4j's 14.5 s. Results vary by operation: `shortest_path` follows edge direction, Neo4j returns one GDS Dijkstra path, and Neo4j's dedicated bulk import (`neo4j-admin database import`) is excluded from these timings. NetworkX serves as a correctness oracle, not a performance baseline. These are measured configurations rather than a controlled equivalence study; graph representation, ingestion, and execution paths differ between the systems.

Hybrid retrieval improves quality on SciFact (300 queries, 5,183 documents, all-MiniLM-L6-v2 plus BM25 with Reciprocal Rank Fusion (RRF)). Recall@10 moves from 0.7767 dense-only and 0.7909 BM25-only to 0.8493 hybrid; nDCG@10 reaches 0.6900. LanceDB's hybrid mode reaches 0.8201 Recall@10 and runs faster (about 196 QPS versus 178), while top-10 overlap is only 48%. RRF is established and any engine can implement it. The architectural gain is executing fusion over the same Parquet tables without separate search services.

### Concurrency, reliability, and endurance

The concurrency harness runs 1,000 top-10 HNSW-TQ8 queries per tier. Throughput reaches 1,627.3 QPS at 4 threads, 2.43 times the single-thread tier, with a 2.39 ms median, then plateaus around 1,300 to 1,500 QPS above 8 threads; p99 stays under 32 ms at 32 threads. Optimistic concurrency control holds under 16 concurrent writers running inserts, compaction, and position deletes with zero lost updates.

Crash injection aborts write, commit, delete, compaction, vacuum, and index-build operations at 14 named boundaries. A subprocess test sends a real `SIGKILL` during sustained synchronous writes and verifies every acknowledged row survives. Reopened tables see either the pre-crash or post-commit state with no torn or duplicate rows. Synchronous WAL durability provides that guarantee; asynchronous durability can lose batches accepted since the last WAL sync (under one second by default). The reported 1.32–3.66 ms recovery timing measures reopening a local `file://` table and reading all visible rows (1,000 seed plus a 500-row batch, one run per boundary), including WAL replay. It excludes process restart and does not cover remote object-store or large-table recovery, which takes seconds from manifest load and replay.

Under 10–25 ms injected storage latency and 10–20% HTTP 503 rejections, backoff preserved exact keys with no duplicates. A 60-second release soak holds peak resident set size (RSS) at 678 to 989 MB across three harnesses. A historical 600-second run traced memory growth to retained compacted-file caches and unconfigured jemalloc arenas; cache invalidation, jemalloc background purging, and compiler resource bounds fixed it.

## 5. Where It Fits and Where It Doesn't

BenoDB v0.19.1 is a Developer Preview. The v0.19.1 support matrix classifies the embedded Python and Rust library, single-process Apache Arrow Flight SQL server, Iceberg V2 and bounded V3, read-only Delta Lake and Hudi overlays, float and quantized HNSW, BM25, scalar indexes, in-process CSR graph analytics, dbt adapter, Model Context Protocol (MCP) server, and the OpenSearch and Qdrant Representational State Transfer (REST) gateway as supported core. Experimental or optional: Spark and Trino connectors, batch GPU acceleration, and live Snowflake integration (untested against live accounts). Delta and Hudi are read-only through the overlay, writes are Iceberg only, and there is no distributed failover, horizontal sharding, or cross-table transactions. Cold starts and fallback scans can take seconds until sidecars are built or streamed. Pin versions and keep backups because interfaces and sidecar layouts may change.

**Consider BenoDB when** canonical data already lives in Iceberg, Delta Lake, or Hudi; hybrid retrieval, graph expansion, snapshot-aligned consistency, and eliminating multi-database sync pipelines matter more than matching a dedicated in-memory engine's raw speed; and you accept Preview maturity.

**Retain specialized services when** you need sub-5 ms lexical search at high query volume, multi-region automated failover, enterprise high-availability (HA) service-level agreements, or billion-vertex graph traversals with arbitrary Cypher patterns. Among alternative approaches, LanceDB offers fast embedded approximate nearest neighbor (ANN) search in a separate columnar storage format and lacks integrated CSR graph algorithms; DuckDB and Apache DataFusion accelerate analytical execution but do not manage snapshot-bound retrieval indexes; PostgreSQL with pgvector and Apache AGE follows a transactional database model rather than an open lakehouse index-overlay model. The distinction is architectural: these systems can implement parts of the same functionality.

What separates this architecture is ownership: canonical records stay in open lakehouse tables, derived indexes remain snapshot-bound sidecars, manifests reference only verified artifacts, stale or missing indexes fall back to exact Parquet scans, and detached overlays index tables written by other engines.

## 6. Try It Yourself

- **Quickstart:** `pip install benodb` installs the embedded library, `bsql` opens an interactive SQL terminal over Iceberg, Delta, or Hudi tables, and Docker images start the Flight SQL and search gateway endpoints.
- **Mount an existing table:** `Table.mount_external_table(table_uri, overlay_uri, format)` attaches an existing Iceberg, Delta Lake, or Hudi table in detached overlay mode without writing to the upstream bucket.
- **Run the examples:** `examples/notebooks/02_rag_pipeline.ipynb` builds a RAG pipeline and `examples/tutorials/03_graph_traversal.ipynb` models graph traversal over an ordinary edge table.
- **Reproduce and inspect:** `benchmarks/run_paper_tables.sh` regenerates the tables in the 8 vCPU / 16 GiB envelope, `benchmarks/results/BENCHMARK_REPORT.md` documents each harness, and DuckDB, Trino, or Spark can inspect the output Parquet files.

## The BenoDB Architecture Series

Continue with [Building Hybrid Retrieval on Your Existing Iceberg Data](https://www.benolabsai.com/blog/rag-graph-howto/) and [Bring Your Own Iceberg: Zero-ETL Lakehouse Search over Existing Tables](https://www.benolabsai.com/blog/bring-your-own-iceberg-zero-etl-lakehouse-search-over-existing-tables/). Source, docs, and benchmark harnesses are on [GitHub](https://github.com/benolabsai/benodb); subscribe at the [BenoLabs landing page](https://www.benolabsai.com/#contact).

---

*BenoDB is an open-source (MIT AND Apache-2.0) index-overlay engine for Apache Iceberg, Delta Lake, and Apache Hudi (Developer Preview v0.19.1).*
