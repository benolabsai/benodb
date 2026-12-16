# Why Your AI Stack Needs One Database, Not Three

*Why operating separate retrieval database services beside your lakehouse drains engineering velocity, and how the Indexed Lakehouse architecture consolidates them around open lakehouse tables*

If you are building production AI agents or advanced retrieval systems in 2026, chances are your architectural journey began simply: an embedded vector library or a single vector database managing chunk embeddings.

As real-world production requirements evolve, basic vector similarity is rarely enough. AI applications quickly require exact term matching, lexical filtering, hierarchical document structures, and multi-hop relationship reasoning (Graph RAG).

To be fair, many production AI applications do not start with three systems. Simple semantic search begins with an embedded vector store or a relational database with vector extensions (like PostgreSQL with pgvector). Furthermore, modern search engines like OpenSearch now support k-NN vector search alongside BM25, and vector engines like Qdrant provide native dense-sparse hybrid indexing, consolidating semantic and lexical search into a single system.

However, the operational overhead emerges when retrieval requirements cross into structured relationship reasoning. The moment an enterprise AI system requires Graph RAG (entity knowledge graphs, section-level document hierarchies, citation networks, or multi-hop neighborhood expansion), teams find that vector and search engines cannot efficiently traverse graph topologies. The standard architectural playbook then prescribes deploying a dedicated graph database (such as Neo4j or Amazon Neptune) beside the vector or search cluster and the canonical lakehouse.

The number of retrieval engines varies, but the underlying architectural problem remains: independently maintained database services introduce separate storage, synchronization, and operational boundaries alongside the canonical lakehouse, with distinct storage formats, query protocols, and continuous CDC synchronization pipelines.

On a whiteboard during architecture review, this specialized multi-service stack looks reasonable. Each database is best-of-breed. Each has its own dedicated community, query language, and tuning knobs.

In production, however, maintaining multiple independently synchronized database services beside your source of truth levies a substantial operational toll. The cost compounds whenever an engineering team is forced to run multiple independent retrieval engines and disparate data representations alongside their source of truth: duplicate storage, synchronization pipelines, and schema changes that have to land in several places.

For many AI platform teams, maintaining glue pipelines, reconciling out-of-sync indexes, and debugging distributed consistency issues consumes an outsized share of engineering velocity.

This article examines why traditional CDC and ETL pipelines often shift the complexity of multi-system retrieval rather than eliminate it, and introduces an alternative architectural paradigm: The Indexed Lakehouse, implemented in BenoDB, an open-source retrieval engine that layers vector, lexical, scalar, and graph indexes directly over Apache Iceberg, Delta Lake, and Apache Hudi tables for supported workloads.

## 1. The Four Dimensions of Multi-System Overhead

The baseline is not always three separate databases. Modern search engines such as OpenSearch include dense-vector k-NN alongside BM25, and vector engines such as Qdrant provide native dense-sparse hybrid indexing, so many production stacks consolidate vector and lexical retrieval into one service and pair it with a graph database: two retrieval services, not three. The operational overhead below applies to both the two-system (search + graph) and three-system (vector + search + graph) arrangements, and Section 3's sizing table models both. Each additional independently operated retrieval engine adds storage representation, synchronization, schema contracts, and network boundaries beside the canonical lakehouse:

![The Multi-Service Retrieval Stack](one_database_not_three_retrieval_stack.svg)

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

### 1.1 Storage and Infrastructure Overhead

Your data does not stay in one place. Depending on your retrieval architecture, document chunks, representations, and derived entities are fragmented across separate engine-specific storage formats:

- Full text chunks and dense floating-point vector arrays in the vector database.
- Inverted indices, tokenized term frequencies, and document JSON payloads in the search cluster.
- Extracted entity nodes, properties, and relationship adjacency lists in the graph database.

Beyond paying for multiple separate storage footprints, you pay continuous cross-Availability Zone (AZ) and egress networking fees simply shuttling raw text and floating-point embeddings across VPC boundaries to keep the replicas fed.

### 1.2 Synchronization and Index Drift

This is where production retrieval operations encounter severe friction. Independent distributed databases rarely update at the exact same sub-second commit boundary without complex, high-latency distributed transaction protocols (which conventional retrieval engines do not implement).

When a document updates in your primary lakehouse:

- The vector database ingestion worker may process the change in 500ms.
- The search engine indexer may take 1 to 5 seconds to refresh its search segments (depending on cluster refresh interval settings).
- The graph database ETL worker might run on a 15-minute cron micro-batch.

During that window, your system faces a potential consistency gap when lacking custom distributed coordination mechanisms. An agent query might discover a candidate chunk via vector search, attempt to verify an exact keyword match in Elasticsearch that fails because the index hasn't caught up, and traverse an edge in the graph database pointing to a node deleted ten minutes prior.

That scenario motivates snapshot-bound indexes, but it is worth stating the scope precisely: an Indexed Lakehouse binds each table's retrieval indexes to that table's committed snapshot. It does not provide atomic transactions across separate tables such as `doc_chunks` and `doc_links`; cross-table consistency remains application-managed. The architectural gain is eliminating cross-database synchronization for each table's retrieval structures, not inventing distributed cross-table transactions.

Worse still is vector space drift. If an engineering team upgrades or swaps an embedding model to another model with the same dimensionality (e.g., swapping OpenAI's 1536-dimensional model for another 1536-d provider, or altering chunking strategies and overlap parameters), dimensional checks will not catch the error. If vectors generated by different embedding models coexist in the same index, vector distance metrics quietly degrade without ever throwing a runtime error.

### 1.3 The Schema Migration Cascade

Data models in AI applications are not static. You might start with simple (doc_id, text, vector) tuples, but soon discover you need section-level hierarchy, tenant isolation keys, or regulatory classification tags.

In a unified lakehouse architecture, compatible schema additions in Apache Iceberg are often metadata-only operations, allowing application schema changes to be coordinated in a single place. In a multi-service stack, schema changes cascade across multiple distinct engines:

1. You alter a field in your relational or lakehouse table.
2. You modify index mapping templates and analyzers in Elasticsearch.
3. You alter node labels, relationship schemas, and Cypher queries in Neo4j.
4. You update payload schemas and metadata filtering logic in your vector store.

The projections need not be byte-identical schemas: Elasticsearch mappings, vector payload fields, and graph properties can differ. The stronger cost is that each engine adds an independent contract that must be reviewed, tested, and reconciled whenever the canonical schema, chunking, or embedding configuration changes. Full lockstep migrations are not always required, but the maintenance surface multiplies with every independently maintained projection.

### 1.4 Retrieval Latency Across Services

Specialized in-memory engines like Elasticsearch or Qdrant are exceptionally fast at individual lookups (often returning in 5–15 milliseconds). However, the latency cost of a multi-system retrieval stack is not simply the raw execution time of each database. It also includes inter-service network round-trips, serialization, result merging, and the application-level orchestration required to retrieve and reconcile related data.

Consider the sequential dependencies of a typical Graph-Augmented RAG retrieval loop:

1. **Candidate Discovery (Parallel):** Application queries the vector database for dense Top-k semantic neighbors and concurrently queries the search cluster for BM25 keyword matches.
2. **Result Fusion & Hydration (Sequential):** Application code merges the candidate ID sets (e.g., via Reciprocal Rank Fusion) and fetches full chunk texts from the primary document store.
3. **Graph Expansion (Dependent):** Extracted entity identifiers from candidate chunks are dispatched to the graph database to traverse k-hop relationship neighborhoods.
4. **Neighbor Text Hydration (Sequential):** Application executes an additional read against the document store to hydrate the neighboring graph vertices with supporting passage text.

While persistent connection pools and HTTP/2 multiplexing mitigate connection handshakes (often keeping network round-trips to 5–15 ms per service hop), the sequential dependencies of Graph RAG (candidate discovery, ID set fusion, graph traversal, and passage text hydration) compound retrieval latency across network hops and serialization boundaries before the LLM generates its first token.

A unified engine does not make the algorithmic steps of Graph RAG disappear: candidate fusion, neighborhood expansion, and passage hydration still require computation. What an embedded or colocated lakehouse engine reduces is the number of network boundaries, serialization steps, independent result sets to reconcile, and application-level coordination points. This is an architectural simplification, not a claim that one embedded engine outruns every tuned colocated or distributed service on raw execution time. (Note: The benchmark figures in Section 4 evaluate isolated engine-level operations; end-to-end multi-service pipeline benchmarks under live network conditions remain future work.)

## 2. The Architectural Alternative: The Indexed Lakehouse

The root cause is architectural: we have been treating search, vector similarity, and graph traversal as distinct database categories that require dedicated storage engines.

For transactional workloads, specialized engines made sense. However, many retrieval-augmented AI workloads have analytical characteristics: their source data already lives in a lakehouse, they benefit from snapshot-aware reads, and their retrieval indexes can be derived from canonical data:

- Documents are immutable or append-mostly.
- Retrieval requires point-in-time snapshot consistency.
- Data already lands in open table formats (primarily Apache Iceberg).

What if we inverted the paradigm? What if retrieval indexes could be maintained as derived sidecar artifacts bound to the lakehouse's snapshot lifecycle, rather than copied into three independently operated database services?

This is the Indexed Lakehouse architecture implemented by BenoDB.

![The Indexed Lakehouse Architecture](one_database_not_three_indexed_lakehouse.svg)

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

*One canonical lakehouse, zero cross-database sync pipelines, unified SQL/Python, and open Parquet files*

### The Lakehouse Is the Integration Boundary

The deeper change is not simply removing ETL pipelines; it is moving retrieval index management into the storage format's lifecycle. Apache Iceberg, Delta Lake, and Apache Hudi already provide commit protocols, snapshot metadata, schema evolution, and interoperable readers:

| Concern | Independent retrieval services | Indexed Lakehouse |
|---|---|---|
| Governing lifecycle | One lifecycle per database service | The canonical table's commit and snapshot lifecycle |
| Retrieval structures | Independently populated replicas | HNSW, BM25, bitmap, and CSR sidecars derived from committed table state |
| Synchronization | Application or CDC pipelines | Sidecars bound to snapshots; missing or stale sidecars fall back to Parquet scans |
| Schema changes | Separate mapping, payload, and graph contracts | One canonical catalog schema plus re-indexing when embeddings or chunking change |

The advantage is not eliminating index storage: HNSW, BM25, and CSR structures still consume memory and disk, and building them still costs CPU and I/O. What changes is ownership and consistency. They become reconstructible artifacts governed by the lakehouse table lifecycle rather than independently operated database replicas.

Consider a concrete Graph RAG query over 5M chunks in a three-service stack: the application mints a filter in the search engine, asks the vector service for semantic candidates, merges candidate IDs, expands edges in the graph database, and hydrates passage text from the lakehouse, reconciling result sets between services. In the Indexed Lakehouse, `hybrid_search` and graph operations such as `graph_neighbors` or `subgraph` run in one process against snapshot-bound sidecars over the same lakehouse tables; the application still owns the query plan and any consistency policy across separate tables.

### The Overlay Invariant: Single Source of Truth, Not Zero Index Data

At the core of the Indexed Lakehouse is a single governing principle: the Iceberg table is the canonical source of truth. Its snapshot metadata defines the committed table state, while its Parquet data files hold the canonical records. Index files are derived, reconstructible state: they may be absent, stale, or deleted without compromising snapshot correctness. Queries may degrade to Parquet scanning while a rebuild runs, but they should never return incorrect results.

**Consistency scope is per table, not global across tables:**

| Consistency property | Multi-system stack | BenoDB |
|---|---|---|
| Per-source-table commit | Depends on each source system | Iceberg table snapshot |
| Retrieval index consistency | Asynchronous post-commit synchronization | Sidecars bound to the same snapshot |
| Cross-table atomicity (`doc_chunks` + `doc_links`) | Requires external coordination | Application-managed; each table binds to its own snapshot |
| Index recovery | Engine-specific rebuild | Canonical Parquet fallback and reconstruction |

**Canonical data layout.** Document text, embeddings, and chunk metadata reside in `doc_chunks`; graph relationships reside in `doc_links`, an ordinary edge table with `source`, `target`, `relation`, and `weight` columns. Both are standard Iceberg tables backed by Parquet. BenoDB derives retrieval indexes from that committed state without maintaining separate database replicas. External engines, including Apache Spark, Trino, DuckDB, and other compatible readers, can access the canonical data through standard Iceberg table and catalog interfaces without proprietary drivers or database replicas. (BenoDB implements a subset of Iceberg V2/V3; deviations are listed in the repository's `docs/ICEBERG_COMPATIBILITY.md`.)

Vector indices (HNSW), keyword indices (BM25), scalar indices (Roaring Bitmaps), and graph topologies (Compressed Sparse Row / CSR) are treated as additive accelerator sidecars:

- **Physical structures with performance duplication.** An index is a physical data structure, not magic metadata. An HNSW sidecar duplicates float vector arrays into contiguous buffers to enable fast distance calculations, and a CSR sidecar structures source/target pairs into dense vertex offsets. The architectural advantage is not that indexes occupy zero disk space; it is that these structures are immutable derived artifacts bound directly to the table lifecycle, rather than independently operated database instances requiring continuous ETL. Vector sidecars can also be built with BenoQuant block-rotated scalar quantization (`hnsw_tq8` at 8 bits, 4 times smaller than float32; `hnsw_tq4` at 4 bits, 8 times smaller), native scalar quantization (`hnsw_sq8`), or product quantization (`hnsw_pq`) when a team is willing to trade recall for footprint. The Blocked8 rotation acts on 8-coordinate blocks, so a 768-dimensional vector keeps 768 codes instead of padding to 1,024.
- **Snapshot-bound sidecar references.** Each indexed Parquet file's manifest entry lists its index artifacts (stored as Puffin sidecar files), and each artifact records the Iceberg snapshot ID it was built from, a SHA-256 hash of the source Parquet file (`source_data_checksum`), the source record count, and a SHA-256 hash of the index artifact itself to detect storage corruption. In detached overlay mode, the overlay prefix additionally holds a `manifest.json` (primary key and index definitions) and a `detached_catalog.json` that tracks the upstream snapshot lineage. Index artifacts that are never published remain unreferenced and are reclaimed by vacuuming. Because detached sidecars live in their own overlay prefix, upstream compaction and `remove_orphan_files` on the primary data bucket never delete them.
- **Commit sequence.** Writes through BenoDB are buffered through a write-ahead log, committed as canonical Parquet data files to the Iceberg table, and then indexed. This means source-of-truth records are visible under standard Iceberg snapshots to external engines (DuckDB, Trino, Spark) even if subsequent index operations fail or are delayed. When a query executes, the engine resolves the sidecars registered for the data files in the snapshot it is reading.
- **Prevention of incompatible or partial reads.** The project's publication invariant is that a published manifest may reference only immutable artifacts that have already been successfully uploaded and verified. In the interval between a data commit and index attachment, queries treat the newly committed data files as unindexed and fall back to scanning the canonical Parquet columns directly.
- **Fallback behavior and result differences.** If an index is missing, still being built, or unavailable at query time, the engine falls back to scanning the canonical data. For vector search, fallback is an exact flat scan (100% exact nearest-neighbor recall rather than approximate HNSW results, but with much higher latency). Graph functions can likewise build their view of the graph directly from the edge table rows rather than from memory-mapped CSR sidecars. This preserves a correctness-oriented retrieval path without downtime, though query latency increases until sidecars are attached.
- **Recovery and stale-index prevention.** If sidecar publication fails or the process crashes after the data commit succeeds, the canonical Parquet records remain safe. On the read path, an index whose `source_data_checksum` does not match the data file it claims to index is skipped and the query falls back to a scan. The `recover_indexes` maintenance operation (also available as `ALTER TABLE … EXECUTE recover_indexes` and `MSCK REPAIR TABLE`) rebuilds sidecars for segments that were rewritten externally. The project's recovery runbook describes the durability trade-off explicitly: with synchronous WAL durability, acknowledged writes are fsync'd before the client sees an OK (RPO of zero); with asynchronous WAL durability, a hard crash can lose up to the configured flush window (under one second by default). Restarting reads the latest manifest and replays the WAL, typically in seconds, while index rebuilds take minutes to hours depending on dataset size.
- **External writers and invalidation (detached overlay mode).** When Spark, Flink, or another engine appends to or compacts the upstream table (for example via `rewriteDataFiles`), BenoDB's detached catalog tails the table's root metadata pointer with a single lightweight HTTP GET rather than listing the bucket. The same watcher covers Delta Lake (one HEAD on the next `_delta_log` commit file) and Apache Hudi (the `.hoodie/timeline/` instants). `start_detached_sync_worker` polls on an interval (60 seconds in the project's example), and `sync_detached_overlay` triggers a sync on demand. Only newly added or newly compacted Parquet files are indexed; surviving files keep their existing overlays. Until a new file's sidecar exists, queries over it use canonical Parquet scans.
- **No cross-database synchronization pipelines.** Sidecar construction, background compaction, and index reconciliation are managed locally within the table lifecycle. This eliminates cross-database replication pipelines and multi-system data drift, though local compute is still required to construct and compact derived sidecars, and index builds are gated to a memory-scaled concurrency budget. Furthermore, under continuous ingestion and compaction churn, the engine maintains dynamic heap discipline: `invalidate_file_caches()` proactively evicts obsolete Parquet and delete segments from global caches (`BLOCK_CACHE`, `PARQUET_BYTES_CACHE`, `BYTE_CACHE`) upon compaction or vacuum, while background jemalloc worker threads and explicit `trim_heap()` calls (`arena.4096.purge` and `decay`) decommit dirty pages back to the kernel, eliminating memory creep.
- **Reconstructible state.** Because the indices are derived directly from canonical Parquet columns, losing an index sidecar file never causes permanent data loss. The engine falls back to scanning the Parquet files and can reconstruct missing sidecars on demand.

### Embedding Provenance: An Opt-In Declared Contract, Not an Audit Trail

To make vector-space drift visible, BenoDB lets a table declare its embedding contract as optional Iceberg table properties. The engine enforces the declared dimension and property immutability on supported write and commit paths; tables that do not declare an embedding contract keep working exactly as before:

```sql
CREATE TABLE doc_chunks (
    doc_id        BIGINT,
    section       VARCHAR,
    section_id    VARCHAR,      -- Hierarchical section key (e.g. 'doc_42#sec_3')
    section_node  BIGINT,       -- Integer vertex ID linking to graph edges
    chunk_idx     INT,
    text          VARCHAR,
    embedding     FLOAT[1024]
);

-- Optional: declare the embedding model. The engine derives the dimension (1024)
-- from its known-model catalogue; set benodb.embedding.dim explicitly only
-- for custom models or truncated (MRL) vectors.
ALTER TABLE doc_chunks SET TBLPROPERTIES (
    'benodb.embedding.model' = 'BAAI/bge-large-en-v1.5'
);

CREATE TABLE doc_links (
    source        BIGINT,       -- Source vertex ID (joins to doc_chunks.section_node)
    target        BIGINT,       -- Destination vertex ID (joins to doc_chunks.section_node)
    relation      VARCHAR,      -- e.g. 'CITES', 'FOLLOWS', 'MENTIONS'
    weight        DOUBLE
);

-- Declaring an edge table auto-configures forward and reverse CSR graph indexes.
ALTER TABLE doc_links SET TBLPROPERTIES (
    'table_type' = 'edge', 'src_col' = 'source', 'dst_col' = 'target'
);
```

Embedding generation can also come from an HTTP service. In that case, record the provider and endpoint as part of the same contract:

```sql
ALTER TABLE doc_chunks SET TBLPROPERTIES (
    'benodb.embedding.model'        = 'text-embedding-3-small',
    'benodb.embedding.dim'          = '1536',
    'benodb.embedding.provider'     = 'http',
    'benodb.embedding.endpoint'     = 'https://api.openai.com/v1/embeddings',
    'benodb.embedding.query_prefix' = ''
);
```

The API key is deliberately not stored in table metadata; the MCP server reads it from `BDB_EMBEDDING_API_KEY`. Unknown or custom OpenAI-compatible model ids must declare `.dim` explicitly, as shown above.

The contract is per table, not per row or per column: one model, one dimension, one vector space. Different tables can use different providers. Within a table, `provider` and `endpoint` may change as long as they serve the same model and dimension; the engine treats model + dimension as the space, so endpoint failover is allowed but a model change is not. If you need multiple models, use one table per embedding space (or carry a `model_id` column for application-level provenance and query the tables separately); vectors from different models should not share an index even at the same dimension.

Credentials are per runtime, not per table. The table stores the contract but never the API key; each serving process supplies one key (`BDB_EMBEDDING_API_KEY` for the MCP server), so multiple HTTP providers mean multiple MCP processes or a credential-multiplexing gateway in front. Prefer environment variables over literal keys in config files.

The properties (`benodb.embedding.model`, `.dim`, `.provider`, `.endpoint`, and `.query_prefix`) are mirrored into the table's Iceberg metadata, so Spark, Trino, and PyIceberg see them too. The contract is opt-in, and the guard is deliberately narrow:

- **The engine does not own an embedding model.** Embedding generation lives outside the core engine. The MCP server is the built-in gateway: it can run a BERT-family model in-process with Candle (BGE-small by default, safetensors fetched with `hf-hub`) or call an Ollama, OpenAI-compatible, or Text Embeddings Inference endpoint, and it stamps `benodb.embedding.*` when it creates a table. Since v0.18.1 the MCP binary also carries ingestion subcommands (`ingest-repo`, `ingest-json`, `ingest-session`) that embed through the same configuration the server reads, so stored and query vectors come from one implementation. Other connectors do not ship a model; applications compute vectors themselves and can declare the same properties with SQL or the Python API.
- **Dimension validation on supported writes.** Writes through Python, SQL / Flight SQL, the MCP server, and bulk ingest check vectors against the declared dimension. A `FixedSizeList` vector column is checked from the Arrow schema on every write; `BDB_VALIDATE_EMBEDDINGS=strict` opts into scanning variable-length `List` and stringified vectors row by row. Tables with no declared dimension and no fixed-size vector column are not scanned.
- **A declared model cannot be swapped in place.** Once a non-empty table declares a model or dimension, changing or removing it through the engine or the Iceberg REST `set-properties` action used by Spark and Trino is rejected at the commit point. Tables without provenance may adopt it once; after that the declared vector space is immutable. To change models, re-ingest into a new table.

This makes the intended vector space durable and visible across connectors, and it closes the common accidental drift path from Section 1.2: a team cannot quietly re-point a populated table at a different model by editing a property.

It is not an audit trail, and the project documents the limits plainly. Model identity cannot be inferred from a vector, so the declared property is a contract, not proof. A script that writes vectors from a different model of the same dimensionality, or with different chunking, satisfies the checks and is not detected. Writes that bypass both the engine and the catalog (direct Parquet or object-store mutation) remain outside the guard. BenoDB also does not record per-commit embedding lineage (model revision, chunker version) in Iceberg snapshot summaries, so a table that mixes batches from different pipelines has no built-in row-level or batch-level provenance record; teams that need one should carry a model-revision and chunker-version column, or write each revision to a new table.

## 3. Operational Realities: Architectural Simplicity Over Multi-Service Infrastructure

The primary justification for an Indexed Lakehouse is architectural: eliminating the synchronization drift, schema migration cascades, and reliability risks inherent in operating multiple independent database systems beside your source of truth.

To understand the operational and infrastructure trade-offs, we evaluate how a unified lakehouse retrieval architecture compares to multi-service topologies across operational dimensions and physical infrastructure requirements:

| Architectural Dimension | Multi-Service Stack (Vector + Search + Graph) | The Indexed Lakehouse (BenoDB) |
|---|---|---|
| Services to operate | 2 to 3 independent database clusters | 1 embedded library, or a single-process Flight SQL service |
| Data copies | Multiple engine-specific storage and index formats | 1 canonical lakehouse + reconstructible derived index sidecars |
| Synchronization | Continuous CDC / streaming pipelines (Kafka, Debezium) | No cross-database CDC; sidecars bound to Iceberg table snapshots (detached mode polls upstream metadata) |
| Schema changes | Propagate and re-index across distinct query engines | Single catalog schema evolution; index reconstruction is required when changes affect indexed columns, embedding representations, or index definitions |
| Retrieval orchestration | Application client coordinates parallel and sequential RPCs | One engine: SQL with pgvector operators, hybrid filters, and graph table functions (`graph_neighbors`, `graph_subgraph`, `graph_shortest_path`), plus Python `subgraph`, `personalized_pagerank`, and `connecting_paths`; an MCP server exposes `hybrid_search` and `graph_rag_search` to agents |
| Data portability | Vendor lock-in across proprietary database formats | Standard Apache Iceberg, Delta Lake, or Apache Hudi (Parquet data directly open to Spark, Trino, DuckDB) |
| Failure modes | Split-brain states, dangling IDs, silent model drift | Snapshot-bound indexes with per-table atomic commits and recovery from Parquet; cross-table consistency is application-managed; model drift guarded by a declared-model contract |

### Infrastructure Sizing: The Multi-Service Footprint

While operational simplicity and snapshot-bound consistency are the primary motivations for consolidating retrieval, physical infrastructure requirements illustrate the tangible overhead of maintaining separate distributed database services.

Consider what happens when deploying an illustrative Graph RAG reference corpus: 5 million document chunks (approx. 5 GB of raw text, 1024-dimensional float embeddings, and a derived 10-million-edge relationship graph).

Under a modeled on-disk representation (canonical Parquet plus derived HNSW vector, BM25 text, and CSR graph indices), this entire dataset occupies approximately 53 GB (approximately 23 GB Parquet, 23 GB unquantized HNSW, 5 GB BM25, and 2 GB CSR graph). The roughly 30 GB of derived sidecars is the hot working set; the Parquet data can stay in object storage and is only read for hydration or fallback scans. The quantized tiers shrink the vector payload: block-rotated `hnsw_tq8` cuts the stored codes to a quarter and `hnsw_tq4` to an eighth, while the HNSW graph edges and the BM25 and CSR sidecars are unchanged, so the saving is smaller than the code ratio alone implies. At 100M vectors the engine serves directly from contiguous quantized codes rather than re-deserializing graphs, which is what keeps the resident set inside a 16 GiB cgroup (Section 4).

In a lakehouse architecture, that working set fits on a single NVMe drive or in the memory of a mid-sized node. But in a multi-service architecture, keeping three distributed engines resilient in production requires multi-AZ replica sets, dedicated cluster managers, and streaming brokers, often spanning 9 to 13 instances.

Why do enterprise deployments require multiple instances for modest data volumes? Because distributed high-availability minimums are dictated by quorum rules, master/manager node isolation, multi-AZ replica requirements, and working-set memory sizing, not by average query throughput:

- OpenSearch uses 3 dedicated cluster managers to prevent split-brain elections, plus 2 data nodes carrying primary and replica shards across two AZs. The three-AZ row adds a third data node (6 nodes total) rather than more managers.
- 2 Amazon Neptune instances (primary writer plus read replica) on representative memory-optimized instance classes provide the modeled Multi-AZ failover pair; storage, backup retention, and I/O scale with data and workload.
- 3 Kafka / MSK brokers are required to tolerate one broker or availability-zone loss under `min.insync.replicas=2`. The 2-broker rows below are a minimum-cost configuration with reduced failure tolerance: losing either broker leaves fewer in-sync replicas than the minimum and blocks writes until it returns.
- 2 self-managed vector database nodes (64 GiB RAM each, gp3 EBS, one replica) on memory-optimized EC2 provide failover redundancy and independent working-set RAM. Managed vector services such as Qdrant Cloud or Pinecone bill differently and are not modeled here.

The table below illustrates this infrastructure footprint across deployment tiers, based on an AWS pricing snapshot from Q4 2026 (assuming standard 730 hours/month in AWS us-east-1, N. Virginia). Note that this 5-million-chunk scenario is a capacity-planning and infrastructure sizing model, distinct from the measured microbenchmarks on research datasets reported in Section 4. It is not produced by the BenoDB repository's benchmark harness, and the project's own guidance is to treat figures that are not in its benchmark report as unverified. The **Two-System (Search + Graph)** row is a first-class comparison, not a footnote: even when one OpenSearch cluster serves both dense and lexical retrieval, the separate graph database and its synchronization path remain.

**Illustrative Infrastructure Sizing (AWS us-east-1, Q4 2026 Snapshot, 730 hrs/mo)**

| Deployment Scenario | Topology & Node Footprint | Primary Monthly Cost Drivers | Total Monthly Estimate |
|---|---|---|---|
| **Three-System (Vector + Search + Graph): Two-AZ, Reduced-Failure-Tolerance** (2× self-managed Vector 64 GiB, 5× OpenSearch [3 managers + 2 data], 2× Neptune, 2× MSK) | 11 dedicated nodes (excludes auxiliary ETL) | $2,385 compute/storage; $160–$410 workload-dependent inter-AZ networking & ETL | approx. $2,550–$2,800 / mo (approx. $31k–$34k / yr) |
| **Three-System (Vector + Search + Graph): Three-AZ HA** (2× self-managed Vector 64 GiB, 6× OpenSearch [3 managers + 3 data], 2× Neptune, 3× MSK) | 13 dedicated instances (excludes auxiliary ETL) | $2,670–$2,710 compute/storage; $160–$410 workload-dependent inter-AZ networking & ETL | approx. $2,830–$3,120 / mo (approx. $34k–$37k / yr) |
| **Two-System (Search + Graph): Two-AZ, Reduced-Failure-Tolerance** (OpenSearch [3 managers + 2 data] covering Vector+BM25, 2× Neptune, 2× MSK) | 9 dedicated nodes (excludes auxiliary ETL) | $1,800 compute/storage; $160–$410 workload-dependent inter-AZ networking & ETL | approx. $1,960–$2,210 / mo (approx. $24k–$27k / yr) |
| **Multi-Service Non-HA Developer Baseline** (1× Vector, 1× OpenSearch, 1× Neptune, single broker) | 3–4 single nodes (no multi-AZ redundancy) | $790–$1,030 compute/storage; $50 minimal sync traffic | approx. $840–$1,080 / mo (approx. $10k–$13k / yr) |
| **Indexed Lakehouse: Option A (Storage-Optimized)** (Single AWS i4i.xlarge, 32 GiB RAM, 937 GB local NVMe) | 1 query node (Developer Preview) | $250 compute ($0.343/hr); $2.02 incremental S3 fees | approx. $252 / mo (approx. $3.0k / yr) |
| **Indexed Lakehouse: Option B (Pure In-Memory 64 GiB)** (Single AWS Graviton3 r7g.2xlarge) | 1 query node (Developer Preview) | $313 compute ($0.4284/hr); $2.02 incremental S3 fees | approx. $315 / mo (approx. $3.8k / yr) |

**Modeled unit assumptions (representative AWS us-east-1 on-demand list rates, 730 h/mo; not an AWS quote or benchmark result).** The monthly ranges above are unverified capacity-planning estimates, not instance-level bills. They assume representative instance classes: self-managed Qdrant on memory-optimized EC2 (64 GiB RAM each, gp3 EBS, one replica) for the vector tier; OpenSearch with 3 `c6g.large.search`-class dedicated managers plus 2 `r6g.xlarge.search`-class data nodes (3 data nodes in the three-AZ row); Three managers spread across only two AZs cannot retain manager quorum after losing either AZ, and the 2× MSK rows block writes on broker loss; the two-AZ rows are therefore reduced-failure-tolerance configurations, and only the three-AZ row is a defensible AZ-failure baseline. 2 `db.r6g.large`-class Neptune instances (primary plus read replica); and `kafka.m5.large`-class MSK brokers (2 brokers in the two-AZ rows, 3 in the three-AZ row). Storage allocations, backup retention, and networking vary by workload; a production quote requires instance-level sizing. Swapping instance classes or moving to managed vector/search services changes the totals. The 5M-chunk layout is a capacity model, not a measured latency claim for that corpus; Section 4 reports measured 10M and 100M results on research datasets.

> **Operational guardrails & cost scope**
>
> - **Availability asymmetry:** The BenoDB figures model a right-sized single query node or an embedded library in Developer Preview. It does not provide automated multi-node failover or cross-AZ clustering today, and the project lists distributed execution as future work. A future deployment with a standby query node (e.g. 2× i4i.xlarge sharing S3 storage) would cost approx. $502/mo, but that topology is a projection, not a shipped feature.
> - **Embedded worker execution:** When BenoDB runs as an embedded in-process library within existing application workers, dedicated database compute is $0, requiring only incremental S3 storage and GET request fees (approx. $2.02/mo under local caching assumptions). We omit this from the primary comparison because host workers bear the CPU and memory load.
> - **Inter-AZ traffic derivation:** Across an illustrative workload of 250k–500k queries/day (7.5M–15M queries/mo), multi-service RPCs transfer serialized candidate IDs, scores, graph adjacency lists, and chunk texts across AZ boundaries (approx. 1.5–12.0 TB/mo net inter-AZ traffic). Adding streaming CDC replication (1.5–3.5 TB/mo) yields 3.0–15.5 TB/mo ($60–$310/mo at $0.02/GB effective).

### Architectural & Economic Takeaways

- **Eliminating redundant availability topologies.** The core infrastructure difference is not that an Indexed Lakehouse compresses data to zero: indices still require memory and disk. The difference is that open lakehouse storage (S3) acts as the shared, durable source of truth, eliminating the need to maintain independent, multi-node replication sets, quorum managers, and streaming brokers for each retrieval modality.
- **Infrastructure cost is supporting evidence, not the primary proof.** In the illustrative modeled deployment, a single query node cuts estimated cloud infrastructure spend by 60–75% against the non-HA developer baseline (the cleaner comparison because it does not assume maximum redundancy) and by 85–90% against the modeled fully replicated HA tiers. Those ranges are illustrative, not universal: managed services may share infrastructure, organizations may already operate Kafka, Neptune, or OpenSearch capacity, and a single BenoDB node does not provide equivalent availability. For predictable latency, Option B ($315/mo) is the configuration to compare, since 32 GiB leaves little cache headroom for a 30 GB sidecar set (see Section 4). Engineering productivity gains are qualitative and not monetized here. Established services like OpenSearch and Neptune offer years of operational hardening, vendor SLAs, and deep ecosystem tooling. Adopting an early-stage Developer Preview engine whose APIs and sidecar layouts may still change eliminates glue pipelines, but introduces early-adopter operational risk and learning curves. For platform teams, the primary return is architectural: fewer synchronization and reconciliation surfaces, which is harder to quantify in a monthly infrastructure bill than in engineer-hours spent debugging pipelines.
- **Avoiding object storage traps.** To realize efficient lakehouse retrieval, systems must be engineered around object storage access patterns:
  - **Request amplification storms:** Naive byte-range GETs per vector hop can generate millions of HTTP requests ($0.0004 per 1,000). BenoDB defends against this with bounded in-memory caches (LRU/TinyLFU with time-to-idle eviction), proactive cache invalidation (`invalidate_file_caches`) upon vacuum and compaction to prevent lingering dead segments, jemalloc background page purging (`trim_heap`), a memory-mapped disk-cache tier for out-of-core serving (`BDB_DISK_CACHE_DIR`), consolidation into 128 MB target Parquet file sizes via `compact()`, and `preload_indexes()` to warm HNSW, BM25, CSR, and metadata caches at startup up to a memory budget.
  - **AWS NAT Gateway fees ($0.045/GB):** Routing S3 traffic through a VPC NAT Gateway adds $0.045/GB processing fees. Configuring a free S3 Gateway VPC Endpoint (`com.amazonaws.<region>.s3`) ensures in-region S3 traffic is strictly $0.00/GB.
  - **Public internet / cross-region egress:** Transferring raw partitions across regions or out to clients incurs $0.02–$0.09/GB egress. Colocating compute with the S3 bucket and querying via Apache Arrow Flight SQL ensures only ranked, projected top-k results (kilobytes per query) stream across the wire.

## 4. Scoping Notes & Current Boundaries

To evaluate any emerging database architecture fairly, engineering teams need transparent disclosures about what is ready today and where the technical boundaries lie.

### What the Developer Preview Does and Does Not Guarantee

BenoDB v0.19.1 is a Developer Preview. We separate current implementation guarantees from future roadmap goals.

- **Preview-ready vs. experimental.** The embedded Python and Rust engine; Iceberg V2 and bounded V3 read/write (`format_version = 3` row lineage and `deletion-vector-v1` Puffin delete blobs); read-only Delta Lake and Apache Hudi translation; float32, SQ8, TQ8, TQ4, and PQ vector search; BM25; scalar bitmap indexes; in-process CSR graph analytics (PageRank, shortest path, community detection); DuckDB/DataFusion SQL compatibility; and Puffin sidecar management are the supported core. The Arrow Flight SQL server, the OpenSearch 7.10 and Qdrant REST gateway (which documents known approximations), the Spark and Trino connectors, GPU acceleration, and the tensor adapters are experimental. There is no bespoke Flink connector; Flink users integrate through the Iceberg Flink connector. Windows users should use WSL2.
- **Single-process execution and availability boundaries.** BenoDB runs as an embedded in-process library (Python or Rust) or as a standalone single-process Flight SQL server. A single query node trades away automated distributed failover: if the instance terminates, query availability pauses until a replacement process remounts the table from object storage. Distributed multi-node consensus, horizontal sharding, and automatic failover clustering are not provided. Concurrent writers coordinate through optimistic concurrency control on manifest commits, backed by lease fencing and a WAL mirror for remote tables; the crash harness sweeps 14 named boundaries, and `Table` is `Send + Sync`.
- **Acceleration, GPU kernels, and device pools.** GPU work runs through `cudarc 0.19` with a second stream: a vector set splits into 32,768-vector tiles that alternate streams, so the upload for tile i+1 overlaps compute and download for tile i. The backend also provides VRAM-resident k-means clustering for IVF segments, intra-cluster CAGRA, and a device-routed distance matrix exposed as `bdb.cdist` across CPU and multiple CUDA devices. Multi-GPU pools (`BDB_GPU_DEVICE=cuda:0,cuda:1`) spread concurrent dispatches round-robin, but one large query still runs on one device. The CPU/GPU crossover is measured at context creation rather than assumed; on the project's 768-dimensional host the measured crossover is 1,000,000 vectors, so single-query distance stays on the CPU while the batched entry point uses the device. GPU acceleration therefore targets batch distance matrices, clustering, and dispatch, not interactive graph traversal. L2, dot, packed Hamming, and packed Jaccard kernels dispatch through SimSIMD (AVX2, AVX-512, NEON, SVE) at call time.
- **Security posture.** The embedded core, Flight SQL, Spark, Trino, and dbt are *trusted* surfaces with full authority granted by warehouse credentials; Flight SQL must not be exposed on an untrusted network. The MCP server and the OpenSearch/Qdrant gateway are *untrusted* surfaces governed by a catalog policy (`.benodb-policy.json`) stored beside the warehouse; with no policy they default to read-only. `Action` (Read, Write, Admin) with fixed role bindings answers authorization identically on Flight SQL and the REST gateway. An SSRF guard is always on, and `BDB_RESIDENCY_ALLOWLIST` enforces a fail-closed region check on configured network endpoints. The network servers do not terminate TLS themselves, so deploy them behind a TLS-terminating reverse proxy. Authentication supports static API keys and JWTs with role claims.
- **Per-table atomicity vs. cross-table transactions.** Each table is an independent Iceberg, Delta Lake, or Apache Hudi table. Appending to `doc_chunks` commits atomically to its snapshot; appending to `doc_links` commits atomically to its snapshot. Delta and Hudi tables are read-only through the overlay; writes are Iceberg only. There is no distributed two-phase commit across the chunk and edge tables. Multi-table graph consistency relies on application-level logical alignment, such as coordinating ingestion batch IDs or snapshot timestamps across both tables.
- **Sidecar index construction costs.** Treating indexes as sidecars eliminates external database sync, but building HNSW graphs and inverted term lists is still a compute-intensive operation. Small incremental appends update sidecars quickly; bulk loads of millions to 100 million vectors need dedicated CPU cores, temporary spill space, and a memory-scaled index-build budget. The table-level cluster builder spills to `BDB_CLUSTER_BUILD_TMPDIR` when set, syncs bucket files once per segment to bound the dirty page cache, and refuses up front when the target filesystem cannot hold about twice the raw vector bytes.
- **Cold starts and caching dynamics.** The low-latency performance of an Indexed Lakehouse relies on effective local NVMe and RAM caching. On a completely cold start (such as after node recycling or cache eviction), initial queries incur object-store fetch latencies while active sidecar segments are pulled from storage. Local cluster reads probe residency with `mincore` and warm only the missing page runs (`BDB_CLUSTER_STREAMING`, on by default), and `preload_indexes()` pays the fetch cost up front to a memory budget.
- **Graph scale and specialization.** The graph capabilities in BenoDB suit regional Graph RAG traversals (Personalized PageRank, k-hop neighborhood expansion, shortest and connecting paths, and Louvain or Leiden community detection over document section graphs). For massive web-scale knowledge bases exceeding billions of vertices with deeply nested Cypher pattern-matching queries, specialized distributed graph engines still have a clear role.
- **The flat-scan latency cliff.** When external engines (such as Spark, Delta, or PyIceberg) write directly to the lakehouse, new rows are initially unindexed until background sidecars are generated. Fallback to canonical Parquet ensures exact nearest-neighbor recall and prevents query failure, but scanning 5 million raw 1024-d float vectors (approximately 20.5 GB) takes seconds per query compared to sub-millisecond HNSW traversals. Fallback is an availability safety net, not a viable steady-state retrieval mode.
- **Cache sizing and ephemeral NVMe.** In Option A (i4i.xlarge with 32 GiB RAM and 937 GB local NVMe SSD), caching 30 GB of derived sidecars relies on the Linux page cache and NVMe read throughput. NVMe latencies (approximately 50 to 100 µs) avoid remote S3 GET storms, but 32 GiB RAM leaves minimal headroom under high query concurrency. For predictable sub-millisecond p99 latencies, Option B (64 GiB RAM on r7g.2xlarge) or a larger memory-optimized instance is the configuration to compare. `BDB_CLUSTER_STREAMING` narrows the resident set by warming only the byte ranges a query probes, and AWS instance-store NVMe drives are ephemeral: if an instance terminates, sidecars are re-streamed from S3 on restart.

### Measured Benchmarks & Performance Trade-offs

Our measured competitor benchmarks (published in full with reproducible harnesses in `benchmarks/results/BENCHMARK_REPORT.md`, with commands to reproduce each number in `docs/BENCHMARKING.md`) provide an empirical baseline against specialized engines.

> **Benchmark scope and execution model disclosure.** The benchmark results below evaluate standard academic research datasets (such as SciFact with 5,183 documents, SIFT-128 and other ANN-Benchmarks vector sets, and SNAP graphs up to 5.5 million edges) under controlled single-container resource envelopes (8 vCPU / 16 GiB RAM). The out-of-core runs in this section use a 16 GiB cgroup on BigANN 10M/100M and Cohere 10M. These workloads measure algorithmic efficiency and index latency, and should not be conflated with the 5-million-chunk infrastructure sizing model in Section 3.
>
> Furthermore, in these benchmarks BenoDB was evaluated as an in-process library (Rust / PyO3) within the benchmark container, whereas services like OpenSearch, Qdrant, and Neo4j ran as containerized services communicating over loopback network sockets (HTTP / gRPC / Bolt). In-process execution eliminates socket serialization and context-switching overhead, which benefits embedded engines. For Neo4j, the reported graph latency is server-side GDS algorithm execution, excluding result transfer.

**Raw search latency and quality vs. in-memory engines (when to keep OpenSearch).** BenoDB is not as fast as a dedicated, in-memory Elasticsearch or OpenSearch cluster on pure lexical lookups, and on all three BEIR sets its BM25 retrieval quality is marginally to moderately lower. Under an identical 8-core / 16 GiB container envelope with warm caches:

| BEIR dataset | OpenSearch QPS / p50 | BenoDB QPS / p50 | OpenSearch Recall@10 | BenoDB Recall@10 |
|---|---|---|---|---|
| SciFact | 756.1 / 1.15 ms | 344.5 / 2.80 ms | 0.8196 | 0.7909 |
| ArguAna | 130.0 / 6.68 ms | 53.9 / 17.86 ms | 0.7461 | 0.6558 |
| NFCorpus | 1,141.0 / 0.87 ms | 740.4 / 1.12 ms | 0.1532 | 0.1491 |

Standalone Tantivy leads all three (for example, 3,446.1 QPS at 0.228 ms on SciFact). OpenSearch is roughly 2.2 times faster on SciFact throughput and about 2.7 times faster on ArguAna latency, while on the smaller NFCorpus corpus the two are close at p50. If your primary workload is an e-commerce checkout search bar requiring 10,000 QPS with strict sub-5ms SLAs, keep OpenSearch. BenoDB is designed for analytical lakehouse retrieval, where eliminating external synchronization and simplifying the data path may be more valuable than minimizing raw lexical-search latency. In many single-turn LLM workflows, tens of milliseconds of retrieval overhead are a relatively small fraction of end-to-end response time. In interactive applications, latency-sensitive multi-agent loops, or workflows where retrieval executes repeatedly in sequence, those milliseconds compound quickly and favor specialized in-memory engines.

**Vector ANN: competitive, not leading.** On SIFT-128 (128-d, 20k vectors, 500 queries), dedicated in-memory C++ libraries define the raw-ANN ceiling: HNSWlib returns full rows at 7,180.3 QPS and 0.14 ms p50 (1.0 Recall@10), and FAISS at 10,172.3 QPS and 0.098 ms p50 (1.0). Among database engines, BenoDB (f32, CPU) reaches 1,485.9 row QPS at 0.671 ms p50 (0.9970 Recall@10), ahead of pgvector (1,231.9 QPS / 0.809 ms / 0.9998), Qdrant (959.1 / 1.019 ms / 1.0), Weaviate (938.7 / 1.048 ms), LanceDB (902.8 / 1.097 ms), Milvus (539.9 / 1.834 ms), and OpenSearch (450.8 / 2.10 ms / 0.9998). On the higher-dimensional Fashion-MNIST-784 set the ordering changes: pgvector (911.3 QPS, 1.0 recall) edges out BenoDB f32 (670.6 QPS, 0.9976), while Qdrant (560.4) and OpenSearch (303.4) are slower. Each engine runs at standard default parameters, so the figures compare observed QPS at varying recall rather than an identical fixed-recall curve. The BenoQuant tiers trade code width for footprint and recover recall with two-stage exact rescoring: on SIFT, `hnsw_tq8` (`refine_factor=2`) reaches 0.9974 Recall@10 at 1,036.3 row QPS for a 29.56 MB index, and `hnsw_tq4` (`refine_factor=4`) reaches 0.9974 at 776.6 row QPS for 28.32 MB, against 37.24 MB and 0.9970 for f32. At 20k vectors the graph edges dominate index size, so the compression gap is modest; it widens at 100M (below).

**Graph analytics: strong in-process, but not uniformly the fastest.** On snap-roadnet-ca (1.97 million nodes, 5.53 million edges), BenoDB's embedded CSR engine builds the graph in 14.8 s and executes PageRank in 2.75 s, against Neo4j 5.26 + GDS at 82.2 s build and 31.7 s execution; on snap-web-google (875,713 nodes, 5.11 million edges) it builds in 14.5 s and runs PageRank in 1.58 s against Neo4j's 102 s build and 14.5 s execution. On a 20,000-node synthetic graph, BenoDB is 32.6 times faster at PageRank execution and 19.5 times faster at graph construction than Neo4j. The result is not uniform, however. `shortest_path` follows edge direction, and BenoDB's bidirectional breadth-first search and NetworkX stop when the two frontiers meet, while Neo4j issues one GDS Dijkstra call and returns a single path row, so result sizes are not directly comparable. Neo4j's `neo4j-admin database import` bulk loader is also outside what these ingestion figures measure. NetworkX is kept as a correctness oracle, not a performance baseline.

**Hybrid search quality.** In a fixed characterization harness on SciFact hybrid retrieval (300 queries over 5,183 documents), using dense embeddings generated by all-MiniLM-L6-v2 (384-d) combined with Okapi BM25 (k1=1.2, b=0.75) via Reciprocal Rank Fusion (RRF, k=60). The sparse baseline reproduces the current BM25 sweep at 0.7909:

- Dense (vector only): Recall@10 = 0.7767, nDCG@10 = 0.6383
- Sparse (BM25 only): Recall@10 = 0.7909, nDCG@10 = 0.6617
- Hybrid (Dense + BM25 RRF): Recall@10 = 0.8493 and nDCG@10 = 0.6900, lifting Recall@10 by +7.26 points absolute (+9.3% relative) and nDCG@10 by +8.1% relative over vector-only search.

In the same characterization LanceDB's hybrid mode reached 0.8201 Recall@10 and 0.6626 nDCG@10, so BenoDB is ahead on quality; LanceDB is ahead on speed, at about 196 QPS and 4.74 ms p50 versus 178 QPS and 5.48 ms p50. The two systems' top-10 results overlap only about 48%, which is a reminder that quality metrics on a single small dataset are a limited guide. Reciprocal Rank Fusion is an established technique that any system can implement; the architectural benefit is executing hybrid fusion directly over Parquet data without orchestrating multiple independent search engines.

### Large-Scale Out-of-Core: 100M and Cohere 10M

The 20k-vector matrix measures the index at a size where a monolithic in-memory graph is trivial. Production retrieval is a different problem: the canonical vectors do not fit in RAM, and the index has to stream. Under a 16 GiB cgroup (8 vCPU) on NeurIPS BigANN 100M (100 million 128-D uint8 vectors, L2), the three quantized tiers produce distinct Pareto points. Index footprints are 40.26 GiB for native SQ8, 34.25 GiB for BenoQuant TQ8, and 22.33 GiB for TQ4.

| Quantizer | ef_search / n_probe / rf | Recall@10 | QPS | p50 | NVMe MiB/query | Peak cgroup |
|---|---|---|---|---|---|---|
| Native SQ8 | 32 / 4 / 1 | 0.8600 | 354.7 | 20.98 ms | 14.85 | 13,033.5 MiB |
| BenoQuant TQ8 | 32 / 4 / 1 | 0.8570 | 368.5 | 19.99 ms | 14.52 | 13,042.6 MiB |
| BenoQuant TQ8 | 128 / 32 / 1 | 0.9710 | 53.3 | 143.18 ms | 18.55 | 13,771.4 MiB |
| Native SQ8 | 128 / 32 / 1 | 0.9795 | 51.5 | 149.65 ms | 18.81 | 13,601.9 MiB |
| BenoQuant TQ4 | 128 / 32 / 4 | 0.9870 | 36.6 | 210.79 ms | 3.76 | 8,190.7 MiB |

Two numbers frame the trade. TQ4 with Stage 2 exact rescoring reaches 0.9870 Recall@10 while peaking at 8,191 MiB, about half the container ceiling, and reads 3.76 MiB per query from NVMe. The 8-bit tiers spend about 13.0 to 13.9 GiB for a higher operating point (SQ8 at 0.9795) or a faster one (TQ8 at 0.8570 and 368.5 QPS). The 128-D uint8 source is already compact, which is why SQ8 and TQ8 land close here.

Memory pressure, not raw throughput, is the constraint that separates the designs. When the cgroup is tightened from 16 GiB to 4 GiB, unhinted demand paging collapses: at n_probe=16, SQ8 falls from 13.80 QPS at 16 GiB to 0.84 QPS at 8 GiB and 0.48 QPS at 4 GiB, while sequential code streaming holds 14.60 QPS at 8 GiB and 7.10 QPS at 4 GiB (17.4 and 14.8 times the demand-paging rate). TQ4, whose index is 22.33 GiB, survives to 4 GiB with streaming at 18.59 QPS against 1.65 under demand paging. Sequential streaming (`BDB_CLUSTER_STREAMING`) is what lets the engine run a 100M index in a quarter of its working set.

Cohere 10M (10 million 768-D embeddings, L2 over normalized vectors, 1,000 queries) exercises a non-power-of-two width. Blocked8 rotation keeps all 768 codes, so TQ8 and SQ8 store the same 30.62 GiB index; TQ4 stores 16.39 GiB. Native SQ8 reaches 0.9888 Recall@10 at 83.5 QPS (n_probe 32, ef 128, rf 4) and 0.9833 at 89.7 QPS unrefined; TQ8 reaches 0.9775 at 89.5 QPS; TQ4 reaches 0.9884 at 69.1 QPS while peaking at 5,736.5 MiB.

The Stage 2 rerank path is engineered for cold page cache. On BigANN 10M, 32 KiB Parquet pages return 0.9380 Recall@10 at 82.3 QPS cold and read 2.51 MiB per query, against 49.55 MiB at 1 MB pages (17.2 QPS). A codes-only SIMD scan answers at 50.1 QPS cold from 2.79 MiB per query, where out-of-core graph traversal needs 7.88 MiB and 5.6 QPS. Once the page cache is warm the same codes path returns 1,101.3 QPS at 0.16 MiB per query. The larger cold rerank study in the v0.17.0 line measured the 32 KiB page plus Arrow `RowSelection` path reading 3.80 MB per query against 380.55 MB for 128 MB pages at identical recall, a 100.2 times reduction.

GPU work is a batch accelerator, not a graph-traversal claim. Single-GPU `bdb.cdist` on an RTX 5070 Ti measures 8.34 to 19.41 times the CPU throughput across 512 to 2,048 query batches (for example, 512 queries against 50,000 100-D vectors: 51.32 ms on CUDA against 996.13 ms on CPU). Dual-GPU dispatch on 8,192 by 20,000 (2,048-D) lowers elapsed time from 308.62 ms to 184.79 ms, 1.67 times.

> The 100M and Cohere figures were measured on an Azure `Standard_D8lds_v5` envelope (8 vCPU, 16 GiB cgroup, `oom_kill = 0`); the 20k competitor matrix and the GPU `cdist` rows were measured on the project's Ryzen 9 5900XT host. Do not compare across the two envelopes.

### Production Concurrency, Crash Resilience & Endurance Soak Benchmarks

Beyond isolated query microbenchmarks, evaluating a database for production lakehouse retrieval requires empirical validation under multi-threaded concurrency, crash failure injection, object-store throttling, and prolonged mixed-workload endurance. Full reproducible harnesses are documented in `benchmarks/results/BENCHMARK_REPORT.md` and `benchmarks/results/production_soak.md`.

#### 1. Multi-Client Concurrency Scaling (§5)

To measure query serving under load, the concurrency harness evaluates concurrent top-10 vector queries (HNSW-TQ8) across concurrency tiers up to 32 parallel worker threads (1,000 queries per tier on x86_64 Linux):

| Concurrency (Threads) | Throughput (QPS) | Scaling Speedup | p50 Latency | p90 Latency | p99 Latency |
|---|---|---|---|---|---|
| **1** | **669.6** | **1.00x** | 1.42 ms | 1.62 ms | 2.60 ms |
| **2** | **1,219.4** | **1.82x** | 1.57 ms | 1.82 ms | 2.40 ms |
| **4** | **1,627.3** | **2.43x** | 2.39 ms | 2.80 ms | 3.46 ms |
| **8** | **1,456.8** | **2.18x** | 5.23 ms | 6.91 ms | 8.40 ms |
| **16** | **1,357.6** | **2.03x** | 10.94 ms | 15.23 ms | 20.11 ms |
| **32** | **1,303.7** | **1.95x** | 7.78 ms | 15.02 ms | 31.41 ms |

Throughput scales near-linearly up to 4 threads (1,627.3 QPS at 2.39 ms p50). Above 8 threads, CPU cache and synchronization overhead plateau throughput around 1,300 to 1,500 QPS, with p99 tail latency bounded under 32 ms at 32 threads. The single-thread baseline is 669.6 QPS because each query runs HNSW-TQ8 traversal and hydrates full rows.

#### 2. Production Crash Injection & Recovery (§5)

To verify the write-ahead log (WAL) and snapshot commit boundaries against catastrophic failures (modeling `SIGKILL`), the crash injection harness aborts processes across 14 named execution boundaries:

- **Injection boundaries tested:** `wal_append`, `wal_flush`, `wal_truncate`, `data_upload`, `index_upload`, `manifest_commit`, `manifest_visible`, `compaction_start`, `compaction_manifest_swap`, `vacuum_start`, `vacuum_delete`, plus WAL-mirror upload and the interrupted-compaction orphan sweep. A separate case sends a real subprocess `SIGKILL` under sustained synced writes.
- **Results:**
  - **Atomicity & Zero Data Loss:** 100% of runs passed. Re-opened tables consistently observed either the pre-crash snapshot (clean rollback) or the post-commit snapshot (WAL replayed), with zero torn states or phantom rows.
  - **Fast Recovery:** Average time-to-first-read after crash was **1.32 ms to 3.66 ms** across the failure points in this harness.
  - **Idempotency:** Replaying WAL segments never duplicated already-committed rows.

#### 3. Multi-Writer OCC & Object-Store Fault Resilience (§5, §7.4, §7.7)

To simulate cloud object-store unpredictability and concurrent ingestion:

- **Throttling & 503 fault injection:** The storage layer was subjected to 10–25 ms injected latency across all storage operations (`get`, `put`, `list`, `head`) alongside 10–20% HTTP 503 SlowDown transient rejections. In all scenarios (including 15 ms delay + 10% 503s), the engine cleanly retried with exponential backoff, and deep row verification (`read_all_ids`) confirmed **100% primary key set equivalence** ($0..N-1$) with zero lost keys and zero duplicates.
- **Concurrent multi-writer commits:** Up to 16 concurrent writers competed for the active Iceberg manifest under optimistic concurrency control (OCC), running simultaneous inserts, background compactions, and position deletes. Zero lost updates occurred; manifest swaps during file rewriting never lost in-flight writes or produced duplicate row versions.

#### 4. Mixed Workload Soak & Extended Endurance (§8)

Production databases frequently suffer from silent memory creep under continuous churn. To validate endurance, the engine was subjected to single-writer churn, background vacuuming, index compaction, position deletes, and continuous time-travel queries across 60-second release gates and, historically, 600-second (10-minute) endurance runs:

| Test Harness | Duration | Rounds / Operations | Rows Processed | Peak RSS | Invariant Status |
|---|---|---|---|---|---|
| **`maintenance_churn_soak`** | 60s | 53 rounds | 1,000 | **678 MB** | ✅ 100% match |
| **`mixed_workload_soak`** | 60s | 372 writes | 22,000 | **679 MB** | ✅ 100% match |
| **`multi_writer_soak`** | 60s | 2,227 ops (8 writers) | 44,412 | **989 MB** | ✅ 100% match |

**Memory growth investigation and remediation.** The eviction and allocator fixes were introduced in the v0.13.0 line, and later releases added the large-scale streaming controls. During the original 600-second endurance runs, resident memory climbed to 5.8 to 6.2 GB while correctness invariants held (no panics, zero data loss, exact MVCC snapshots). Two root causes were identified:
1. *Unbounded cache retention on compacted segments:* deleted and compacted Parquet and delete files lingered in `BLOCK_CACHE` (1 GB) and `PARQUET_BYTES_CACHE` (512 MB) until their 10 to 30 minute idle TTL expired.
2. *Jemalloc arena page retention:* background worker threads were unconfigured, and `trim_heap()` was a no-op, leaving dirty pages in thread arenas.

The remediation added:
- **Proactive cache eviction:** `invalidate_file_caches()` across the global caches (`BLOCK_CACHE`, `PARQUET_BYTES_CACHE`, `PARQUET_META_CACHE`, `BYTE_CACHE`, `INDEX_CACHE`, `BLOOM_FILTER_CACHE`, `HNSW_CACHE`, and the delete caches), hooked into vacuum, compaction file rewrites, and row deletions.
- **Jemalloc background workers and heap purge:** four background threads (`background_thread: true`), with `trim_heap()` issuing `arena.4096.purge` and `arena.4096.decay` (`MALLCTL_ARENAS_ALL`) to decommit freed pages.
- **Compiler resource bounds:** `lto = false` and `jobs = 4` in release profiles.

The current 60-second release gate holds peak RSS at 678 to 989 MB across the three harnesses. At scale, the resident set is governed by the streaming controls rather than the soak figure: a 100M index peaks at 13.0 to 13.9 GiB for the 8-bit tiers and 8.19 GiB for TQ4 under a 16 GiB cgroup (above).

#### 5. Differential Oracle & Data Skew Resilience (§6, §7)

- **Differential Oracle against DuckDB (§6):** Tested over 200,000 ClickBench rows across ultra-selective (0.01%), moderate (5%), and low-selectivity (99.5%) filters, high-cardinality `IN` lists (50 items), and string wildcards. BenoDB achieved **100% mathematical equality** against DuckDB's scan results, with a measured DataFusion session and planning overhead of 0.36 ms per query.
- **Power-law graph degree skew (§7.1):** On a scale-free network (20,000 nodes, 99,975 edges, max degree 667), global PageRank executed in **17.6 ms**, and 2-hop neighborhood expansion on high-degree supernodes expanded 5,676 edges at a **30.40 ms p50** (34.64 ms p99) without memory thrashing.
- **Zipfian 80/20 relational filter skew (§7.2):** Across 200,000 rows with Zipf parameter $\alpha=1.2$ (where top 1% hot keys account for 75.1% of all rows), the query workload exhibited bounded tail inflation: p99 latency was **6.76 ms** against **4.79 ms p50** for the 80/20 production mix, a **1.41 times** tail ratio.

### Related Approaches

BenoDB is part of a broader architectural movement toward unifying analytical and retrieval workloads, but takes a distinct path from other modern approaches:

- **Embedded columnar stores (e.g. LanceDB):** LanceDB decouples compute and storage using its custom Lance columnar format on cloud storage, offering fast vector ANN and basic BM25. However, Lance is an engine-specific format rather than open Apache Iceberg / Parquet, and does not provide integrated graph topological indices (CSR) or graph traversal algorithms for Graph RAG.
- **Embedded analytical SQL (e.g. DuckDB with extensions):** DuckDB provides fast in-process vectorized SQL execution directly over Parquet and Iceberg tables, with community vector extensions (`duckdb_vss`). While ideal for relational analytics and exact scans, DuckDB does not maintain snapshot-aligned sidecar HNSW graphs or provide integrated multi-hop graph algorithms. On the project's own ClickBench and TPC-H comparisons, DuckDB and DataFusion are generally faster than BenoDB on pure SQL analytics, so BenoDB is best thought of as an index layer with a SQL interface, not a replacement for a general OLAP engine.
- **Relational multi-model extensions (e.g. PostgreSQL with pgvector and Apache AGE):** PostgreSQL can unify relational data, vector search (pgvector), and graph queries (Apache AGE) in a single database. However, PostgreSQL is a transactional row store with significant storage and indexing overhead at scale, rather than an open lakehouse table format directly interoperable with Spark, Trino, and DuckDB.

### Summary Decision Framework: When to Use Which Architecture

**Consider BenoDB when:** your canonical data already lives in Apache Iceberg, Delta Lake, or Apache Hudi; hybrid retrieval, graph neighborhood expansion, snapshot-aligned consistency, zero-copy DLPack tensor exchange with Candle or PyTorch, and eliminating multi-database synchronization pipelines are central engineering requirements; and you are comfortable adopting a Developer Preview engine. The measured single-node boundary is 100 million vectors under a 16 GiB cgroup at a 4.8 times working-set-to-RAM ratio. Its experimental OpenSearch 7.10 and Qdrant REST gateway can also serve as an evaluation bridge for applications already written against those APIs, though each gateway documents unsupported or approximated behavior.

**Retain specialized services when:** workloads require sub-5ms pure lexical-search latency at high query volumes, distributed multi-region failover out of the box, enterprise HA SLAs, or web-scale knowledge graph traversals across billions of vertices with complex arbitrary Cypher patterns that justify the dedicated operational and synchronization footprint.

### How the Series Fits Together

The three published articles are one argument about a single storage contract.

- **Article 1, hybrid retrieval.** It built vector, BM25, and CSR graph retrieval over tables BenoDB created and showed that Reciprocal Rank Fusion of dense and lexical candidates, plus in-process graph expansion, needs one engine rather than three. That is the storage and infrastructure overhead of Section 1.1 made concrete: one Parquet table, one set of Puffin sidecars, one query path.
- **Article 2, zero-ETL overlay.** It put the same overlay over a table another engine wrote, in detached mode with zero upstream writes, and made the correctness contract explicit: checksum lineage, a Parquet scan fallback when a sidecar is stale, and no cross-engine ETL. That is the synchronization and drift problem of Section 1.2 answered without a CDC pipeline.
- **Article 3, this article.** It closes the argument with the decision framework and the measured boundary: which workloads fit one embedded lakehouse engine across vector, BM25, and graph retrieval, and when a specialized engine is still the right call, with the 100M-vector out-of-core envelope and its cliff measured inside the same 16 GiB ceiling.

Read together, the three address the four overheads this article opened with: one copy of the data (storage), snapshot-bound sidecars instead of CDC (synchronization), single-catalog schema evolution (schema), and one in-process query path instead of multi-hop RPC (latency). The rest of this article is the decision framework for when that trade is right, and when a specialized engine is still the correct call.

## The BenoDB Architecture Series

Continue exploring the architecture, systems mechanics, and connectors of BenoDB:

- **Article 1 (Published):** *Building Hybrid Retrieval on Your Existing Iceberg Data*: End-to-end vector, keyword, and graph traversal in a single in-process engine. [Read it here](https://www.benolabsai.com/blog/rag-graph-howto/).
- **Article 2 (Published):** *Bring Your Own Iceberg: Zero-ETL Lakehouse Search over Existing Tables*: Layer secondary vector, BM25, and CSR indexes onto existing Iceberg tables in detached overlay mode with zero upstream writes. [Read it here](https://www.benolabsai.com/blog/bring-your-own-iceberg-zero-etl-lakehouse-search-over-existing-tables/).
- **Article 3 (This Article):** *Why Your AI Stack Needs One Database, Not Three*: The architectural case for one snapshot-bound retrieval engine over three synchronized services, and when a specialized engine is still the right call.
- **The Connector Series:** Tier 1, Native Embedded Protocols: Arrow Flight SQL, Search REST Gateway, Model Context Protocol (MCP), and dbt-benodb. Tier 2, External Enterprise Federation Bridges: Apache Spark DSv2 and Trino federation bridge for brownfield enterprise lakehouses.

> 📬 **Get Notified:** Subscribe to updates on the [BenoLabs landing page](https://www.benolabsai.com/#contact) or star the repository on [GitHub](https://github.com/benolabsai/benodb).

---

## 5. What to Try Next

The definitive test of any database architecture is whether an engineer can clone the repository, run the code against a real corpus, and verify the claims on their own workstation.

The repository includes runnable material for each part of the pipeline:

- **Quickstart:** a Docker image that starts the OpenSearch-compatible, Qdrant-compatible, and Arrow Flight SQL endpoints with one command, or a compose file that adds an S3-compatible store and an Iceberg catalog. `pip install benodb` installs the embedded library, and `bsql` gives an interactive SQL terminal over Iceberg, Delta, or Hudi tables.
- **Mount an existing table:** `Table.mount_external_table(table_uri, overlay_uri, format)` attaches an Iceberg, Delta Lake, or Apache Hudi table in place; `poll_external_table` and `start_detached_sync_worker` keep the overlay current while the upstream engine compacts.
- **Tensors, not copies:** `Table.to_torch` and the Candle adapter cross the DLPack boundary in native Rust, and `benodb.torch.IcebergIterableDataset` pins one manifest version per worker and shards scan batches to a spawn-based `DataLoader`.
- **Retrieval notebook:** `examples/notebooks/02_rag_pipeline.ipynb` builds a RAG pipeline over a Wikipedia/SQuAD sample with local embeddings and an LLM.
- **Graph tutorial:** `examples/tutorials/03_graph_traversal.ipynb` (SQL form in `docs/tutorials/03_GRAPH_TRAVERSAL.md`) models a graph as an ordinary edge table and traverses it with `graph_neighbors`, `graph_shortest_path`, and `graph_subgraph`; `docs/GRAPH_RAG_EDGE_TABLES.md` covers edge tables, Personalized PageRank grounding, and community summarization.
- **Reproduce the benchmarks:** `benchmarks/run_paper_tables.sh` regenerates Tables 1 through 8 inside the 8 vCPU / 16 GiB envelope, and `docs/BENCHMARKING.md` plus `benchmarks/results/BENCHMARK_REPORT.md` carry every number.
- **Audit your data:** inspect the resulting Parquet files using DuckDB, Trino, or Apache Spark to verify open lakehouse interoperability.

The three articles in the series carry the full argument: hybrid vector, BM25, and CSR graph retrieval on a scientific-abstract corpus (Article 1); a zero-ETL overlay over a Spark-written Iceberg table (Article 2); and this decision framework with the measured 100M-vector out-of-core envelope and its boundaries (Article 3), with the embedding model declared in table properties.

Tell us where the developer ergonomics work and where they create friction on GitHub Discussions.

## Developer Preview at a Glance

- **Unified engine over open table formats:** BenoDB integrates vector ANN (HNSW with BenoQuant block-rotated quantization in `hnsw_tq8` and `hnsw_tq4`, native scalar quantization in `hnsw_sq8`, and product quantization in `hnsw_pq`), BM25 lexical search, Roaring Bitmap scalar indexes, and CSR graph traversal in a single engine. Table-level Voronoi cluster indexes span sequential 512 MiB Puffin shards, and SQL runs through DataFusion with pgvector-compatible operators and a native `MERGE INTO`. Open Parquet data remains the canonical source of truth, while derived retrieval indexes are maintained as immutable sidecar artifacts bound to the table's snapshots, eliminating cross-database CDC pipelines for supported workloads. From v0.18.0 the same overlay attaches to Delta Lake and Apache Hudi tables as well as Iceberg.
- **Index existing tables in place:** In *detached overlay mode*, BenoDB attaches to an Iceberg, Delta Lake, or Apache Hudi table it does not own (written by Spark, Flink, Trino, Snowflake, or Databricks) using read-only credentials, and writes its index sidecars to a separate overlay prefix. Zero bytes are added to the upstream bucket. `Table::mount_external_table` probes the upstream layout (`_delta_log/`, then `.hoodie/`, then Iceberg metadata) or pins a translator, and `poll_external_table` costs one HEAD request on the next Delta commit rather than a bucket listing.
- **Current form factor (v0.19.1):** An embedded library (Python and Rust) is the primary mode. An optional Arrow Flight SQL server provides single-process network access. Spark 3.5/4.0/4.1 plus Spark 4.2 on Java 25, Trino 482 through 484+, dbt, an OpenSearch 7.10 / Qdrant REST gateway, and an MCP server with ingestion subcommands and an optional in-process Candle embedder are also in the repository; the Spark and Trino connectors and the REST gateway are classified as experimental. Interactive `bsql` and short `bdb` command-line clients ship in the workspace. Hardware acceleration covers multi-GPU device pools (`BDB_GPU_DEVICE=cuda:0,cuda:1`), `cudarc 0.19` with a two-stream pipelined batch distance kernel exposed as `bdb.cdist`, CAGRA, and a measured CPU/GPU dispatch crossover. DLPack tensor interop covers Candle and PyTorch. Zero-copy mmap cluster streaming with `mincore` residency probing and dynamic jemalloc heap discipline bound the working set across continuous compaction cycles.
- **Target workloads:** Analytical lakehouse retrieval, Graph RAG, multi-hop entity reasoning, and hybrid search over existing lakehouse data where snapshot-aligned retrieval and operational simplicity take precedence over sub-5ms pure lexical-search latency. 100 million vectors is the measured single-node boundary under a 16 GiB cgroup at a 4.8 times working-set-to-RAM ratio.
- **Current boundaries (what it is not yet):** The Developer Preview is an embedded or single-process engine. Automated multi-node failover, horizontal sharding, and distributed cross-table transactions are not provided. Delta tables with column mapping are rejected fail closed, and Apache Hudi merge-on-read tables read only in builds that carry the opt-in `hudi` feature (the shipped Python wheel enables it). The project says APIs, configuration schemas, and sidecar on-disk layouts may change between preview releases, and that it is not yet recommended for irreplaceable production data or workloads that require enterprise high-availability SLAs. Pin versions and keep backups of authoritative data.


---

*BenoDB is an open-source (MIT AND Apache-2.0) index-overlay engine for Apache Iceberg, Delta Lake, and Apache Hudi (Developer Preview v0.19.1). GitHub Repository | Documentation | Companion Series*
