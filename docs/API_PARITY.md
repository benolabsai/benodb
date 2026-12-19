# API & Surface Parity

Status: living document. Owner: BenoDB core.

This document records the **parity contract** between the Rust core and every
surface that exposes it — Python (PyO3 + the Python `Table` wrapper), the JVM
connectors (Trino / Spark over JNI), and the SQL-based connectors (Arrow
Flight SQL, dbt, MCP, search gateway). The contract is enforced by tests:

| Surface | Test |
|---|---|
| UDF / UDAF / graph table functions | `tests/python/test_function_parity.py` |
| Index algorithms, DDL statements, table actions, Spark procedures, subscribe, GPU context | `tests/python/test_surface_parity.py` |
| JNI native declarations ↔ Rust exports, Trino ↔ Spark JNI operation sets | `tests/python/test_jni_parity.py` |
| MCP tools (declared ↔ handled ↔ documented, policy guard), search-gateway routes ↔ compatibility docs | `tests/python/test_gateway_parity.py` |
| Flight SQL RPC surface, custom actions, `benodb.Subscribe` ticket, write guards, docs | `tests/python/test_flight_parity.py` |
| Iceberg artifact conformance | `tests/test_iceberg_conformance.rs`, `tests/test_manifest_entry_lineage.rs` |

---

## 1. The universal contract is SQL

Every connector can run arbitrary engine SQL: Python `Session.sql`, Flight SQL,
Trino and Spark `openQuery`, MCP `execute_sql`, dbt models. The engine
intercepts a documented SQL surface, so anything reachable there is reachable
from every connector with no per-connector wiring:

- **UDFs / UDAFs / table functions** — `benodb.registered_functions()`, `benodb.registered_table_functions()`
  (graph traversal, `subscribe_events`, and the read-only metadata functions)
- **DDL** — `CREATE/DROP/ALTER TABLE|SCHEMA|DATABASE`, `CREATE INDEX`,
  `OPTIMIZE TABLE`, `TRUNCATE TABLE`, `VACUUM`, `COMPACT`, `MSCK REPAIR TABLE`
- **Table actions** — `ALTER TABLE t EXECUTE <action>` (`benodb.registered_table_actions()`)
- **Snapshot time travel** — `SELECT ... FROM t AS OF <snapshot-id>` (`AT SNAPSHOT`);
  snapshot ids come from `benodb_snapshots('t')`
- **Observability** — `benodb_snapshots('t'[, limit])` and `benodb_table_stats('t')`
  (metadata only: rows, files, bytes, partitions, `needs_compaction`, index coverage)
- **Search** — vector / hybrid / keyword SQL functions, `hybrid_score`, `rrf`

Adding a DDL statement, table action or function to the core without exposing
it in the other surfaces fails the parity tests.

## 2. Native bindings mirror the core

### Python (PyO3)

`python/benodb/Table` wraps the PyO3 `PyTable`: anything not defined by the
wrapper delegates through `__getattr__` to the Rust object, so a new
`#[pymethods]` method is reachable immediately. The wrapper adds only
Python-specific helpers (`from_pandas`/`from_polars`/`to_pandas`/`to_polars`/
`to_torch`, `iter_batches`, `scan`, `bulk_load`, graph exports, …).

Module-level functions registered with `#[pyfunction]` (e.g.
`load_latest_commit_group`, `load_commit_group`, `registered_*`) are exported
by `python/benodb/__init__.py` via `from .benodb import *`.

### JVM connectors (JNI)

JNI symbols are `Java_com_benodb_<package>_<Class>_<method>`; a mismatch is an
`UnsatisfiedLinkError` at runtime. `tests/python/test_jni_parity.py` enforces:

1. every `native` declared in `trino-benodb/**/*.java` or
   `spark-benodb/**/*.scala` has a matching `Java_com_benodb_*` export in
   `src/core/ffi.rs`, and every Rust export is declared by a connector (no dead
   or renamed symbols);
2. the two connectors expose the same JNI operation set, apart from the
   connector-specific paths below.

| Trino-only | Spark-only |
|---|---|
| `hybridSearch`, `openFileSession`, `readFileSessionBatch`, `closeFileSession`, `openQueryMulti` | `writeMode`, `stageDataFiles`, `stageBatch`, `commitStaged`, `commitStagedEntries`, `discardStaged`, `listDataFiles`, `openSession`, `readBatch`, `closeSession` |

(Fixed 2026-12-19: Trino gained `deleteRowsBatch`; Spark gained the
`setGpuDevicePool` native and wires it in `GpuContextResolver` like the Trino
connector; four dead exports were removed — `trino.BenoDBPageSource.openSession`,
`trino.BenoDBPageSource.readBatch`, `trino.BenoDBSplitManager.getSplits`,
`spark.BenoDBScanBuilder.getSplits`.)


## 3. Table operation matrix

| Capability | SQL (all connectors) | Python | JNI Trino | JNI Spark |
|---|---|---|---|---|
| read | `SELECT` | `read`, `to_arrow`, `to_pandas`, `to_polars`, `iter_batches`, `scan` | `openQuery` / `readQueryBatch` | `openQuery` / `readQueryBatch` |
| scan splits | — | `get_splits` | `listSplits`, `openFileSession` | `listSplits`, `listDataFiles`, `openSession` |
| write | `INSERT INTO` | `write`, `write_arrow`, `write_pandas`, `commit`, `bulk_load` | `appendBatch` | `appendBatch`, `writeMode`, `stage*` / `commitStaged*` |
| upsert | `MERGE INTO` | `upsert` | `mergeRows` | `mergeRows` |
| delete | `DELETE FROM … WHERE` | `delete`, `delete_by_keys` | `deleteRows`, `deleteRowsBatch` | `deleteRows`, `deleteRowsBatch` |
| index | `CREATE INDEX`, `DROP INDEX`, `ALTER TABLE EXECUTE compact` | `add_index`, `build_deferred_indexes`, `drop_index`, `compact_indexes` | `addIndex`, `buildIndex`, `dropIndex`, `listIndexes`, `rebuildClusterIndex`, `warmupTable`, `compactTable` | same |
| primary key | via API / procedure | `set_primary_key`, `drop_primary_key`, `get_primary_key` | `setPrimaryKey`, `dropPrimaryKey`, `getPrimaryKey` | same |
| vector search | SQL UDFs / operators | `vector_search`, `vector_search_scored`, `search` | `vectorSearch` | `vectorSearch` |
| hybrid search | `hybrid_score`, `rrf` | `hybrid_search` | `hybridSearch` | SQL path only (native `hybridSearch` not bound) |
| regional drift | — | `drift_search`, `regional_drift_search` | `regionalDriftSearch` | `regionalDriftSearch` |
| maintenance | `ALTER TABLE EXECUTE remove_orphan_files / expire_snapshots / checkpoint / verify_integrity / recover_indexes (MSCK REPAIR) / compact / rewrite_data_files / rollback_to_snapshot / preload_indexes / warmup / rebuild_cluster_index / repair` | `vacuum`, `remove_orphan_files`, `checkpoint`, `repair`, `recover_indexes`, `rewrite_data_files`, `compact`, `warmup`, … | via SQL `ALTER TABLE … EXECUTE` | via SQL `ALTER TABLE … EXECUTE` |
| observability | `benodb_table_stats('t')`, `benodb_snapshots('t')` | `stats()`, `snapshots()`, `statistics` | via SQL (plus `gatherMetrics` Prometheus text) | via SQL (plus `gatherMetrics`) |
| time travel | `AS OF` / `AT SNAPSHOT`, rollback action | `at_version`, `pinned_version`, `snapshots` | via SQL `AS OF` | via SQL `AS OF` |
| subscribe | `subscribe(...)` table function | `subscribe`, `subscribe_filtered` | — (Flight SQL `benodb.Subscribe` ticket) | — |
| GPU | — | `set_default_device` | `setGpuContext`, `setGpuDevicePool` | `setGpuContext`, `setGpuDevicePool` |

## 4. How to add a capability without drifting

1. Add it to the core (`Table` / `Session` / SQL interception layer).
2. If it has an SQL form, every SQL connector gets it for free — add the DDL
   statement / action / function to the core registry so the parity tests
   cover it.
3. If it needs a native binding, add the PyO3 method and the JNI export **and**
   the declaration in both connectors (Trino Java + Spark Scala).
   `test_jni_parity.py` fails if only one side exists.
4. If it is a Python-only convenience, implement it in the `Table` wrapper on
   top of existing primitive calls.
5. Update this document's table when a connector-specific exception is
   introduced.

## 5. Documented connector boundaries (by design)

- **`hybridSearch` is not bound on the Spark bridge** — Spark reaches hybrid
  ranking via SQL (`hybrid_score`, `rrf`), not the native split path Trino has.
- **`delete_by_keys` (keyset delete) is Python-only** — the connectors use
  `deleteRows` / `deleteRowsBatch` (SQL predicates), which re-parses the
  predicate per key set.
- **`register_external` / zero-copy Parquet registration is Python-only.**
- **`commit_group` (cross-table atomic commit group) is core/Python only.**



## 6. Gateway surfaces (MCP + REST search)

Both server-mode gateways are **untrusted connectors**: they read the catalog
policy at startup and enforce it on every write, and they reach engine
capabilities through SQL or the core search APIs, never through a private
code path.

### MCP (`contrib/benodb-mcp`)

`tools/list`, `tools/call` and the `## Exposed MCP Tools` table in
`docs/integrations/MCP.md` must list the same 12 tools
(`tests/python/test_gateway_parity.py`): `execute_sql`, `create_scratch_table`,
`export_table`, `list_graph_tables`, `subscribe_events`,
`list_embedding_models`, `hybrid_search`, `graph_rag_search`, `store_memory`,
`recall_memory`, `ingest_records`, `ingest_file`. Writes pass through
`guard_schema_writes` with the session's `SchemaPermissions`.

### REST search gateway (`contrib/benodb-search`)

Exposes the OpenSearch/ES 7.10 API (port 9200) and the Qdrant v1 API
(port 6333) simultaneously. Every implemented route must be documented in
`docs/OPENSEARCH_COMPATIBILITY.md` / `docs/QDRANT_COMPATIBILITY.md` — the test
extracts the routes from `main.rs` (ES router) and `handlers/qdrant.rs`
(Qdrant router) and matches them against the documented path templates
(including the `/_nodes*` / `/_ingest/pipeline*` wildcards). Core capabilities
wired in: BM25 lexical (`match` / `match_phrase` / `multi_match`, query string),
kNN vector search, hybrid RRF (`match` + `knn`), graph-scoped search
(`/{index}/_graph_search` → `Table::graph_neighborhood()`), snapshots,
cluster-index rebuild (`/{index}/_rebuild_cluster`), warmup (`/{index}/_warmup`),
and the full Qdrant dense/sparse/fusion surface.

(Fixed 2026-12-19: the MCP guide listed only 3 of the 12 tools; the OpenSearch
compatibility matrix omitted `_graph_search`, `_rebuild_cluster`, `_warmup` and
the `DELETE /_search/scroll/{scroll_id}` route.)



## 7. Flight SQL gateway (`server/flight_sql`)

Flight SQL is the network SQL surface, so it inherits the engine SQL contract
(UDFs, DDL, `ALTER TABLE … EXECUTE <action>`, `AS OF` time travel, graph table
functions) by delegating every statement to `BenoDbSession.sql_to_df` — no
private reimplementation. `tests/python/test_flight_parity.py` checks:

- the standard Flight SQL RPC surface is implemented: statement query / do_get,
  prepared statements (create/close/get), metadata (catalogs, schemas, tables,
  table types, sql_info, primary keys, exported/imported keys, cross-reference,
  XDBC type info), transactions (begin/end), and writes (statement update,
  prepared-statement update, statement ingest);
- every mutation goes through `require_write_access` (`BDB_FLIGHT_READ_ONLY` +
  RBAC `Action::Write`);
- the BenoDB extensions are wired: `benodb.Subscribe` change-feed ticket
  (`SubscribeRequest` → `subscribe_events(...)`) and the
  `rebuild_cluster_index` / `warmup` custom actions, plus the ADBC
  `SetAutocommit` action;
- `docs/integrations/FLIGHT_SQL.md` documents the surface (added 2026-12-19:
  the guide had no coverage of the subscription ticket, prepared statements,
  transactions, metadata RPCs, ingest, or the write guards).

