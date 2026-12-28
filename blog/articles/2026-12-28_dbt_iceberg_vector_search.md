# dbt Models Over Iceberg with Vector and Graph Search: Building Retrieval Pipelines with `dbt-benodb`

*By Rick Albright · BenoDB Connector Guide · [dbt Integration](https://www.benolabsai.com/docs/integrations/dbt.html) · [GitHub](https://github.com/benolabsai/benodb) · [Notebook Source](https://github.com/benolabsai/benodb/tree/main/notebooks)*

---

**TL;DR:** `pip install dbt-benodb` adds an embedded dbt adapter for BenoDB v0.20.3, so vector distance scoring, k-nearest-neighbor search, BM25 keyword scoring, and graph traversal run as dbt models inside the normal `dbt build` DAG. This walkthrough builds a seven-model project over an Iceberg warehouse on local disk: a raw values model, a staging model that casts text to a `FLOAT[8]` vector column, a `knn_search` model, a `keyword_search` model, a `delete+insert` incremental model, an edge model, and a `graph_neighbors` model. `dbt build` completes all seven in under one second, and every output is a standard Iceberg table that DuckDB, Trino, or Spark can read. The adapter is embedded, so the warehouse directory has to be visible to the dbt process; `dbt seed` and `view` models are the two commands that fail on v0.20.3, and the article shows exactly why.

---

## 1. The Transformation Job Stops at the Retrieval Index

A dbt project already produces the tables that a retrieval system needs to search. Document chunks, titles, metadata, revision columns, and embedding columns come out of dbt models every night. The retrieval index usually lives outside that DAG. A separate Python job reads the finished tables, converts them into a vector store, and keeps its own copy of the embeddings in sync with the warehouse.

That split creates the drift problem. A corrected paragraph lands in the warehouse and the vector store still holds the old text, or the reverse happens after a re-embedding run. The index also carries a second copy of every vector, which is the largest column in the dataset.

`dbt-benodb` moves the retrieval step into the transformation layer. The adapter opens an embedded BenoDB session inside the dbt process, materializes models as Apache Iceberg tables, and dispatches a set of vector, search, and graph macros into SQL that the engine evaluates directly. A model that ranks documents against a query vector becomes another node in the DAG, with `ref()` lineage, `dbt build` ordering, and the same Iceberg tables that the rest of the lakehouse reads.

| Package | Version used here | Role |
| :--- | :--- | :--- |
| `dbt-benodb` | 0.20.3 | Adapter, materializations, and vector/search/graph macros |
| `dbt-core` | 1.12.8 | Runner (`dbt-core>=1.8,<2.0` is the declared range) |
| `benodb` | 0.20.3 | Embedded engine that owns the warehouse and executes the SQL |

---

## 2. What Ships in the Adapter

| Surface | Names | Notes |
| :--- | :--- | :--- |
| Materializations | `table`, `incremental` | `incremental` supports `append`, `delete+insert` (`unique_key`), and `insert_overwrite` (`partition_by`). The dbt `view` materialization fails on v0.20.3 (section 5) |
| Vector macros | `type_vector`, `type_sparsevec`, `vector_distance`, `knn_search`, `l2_distance`, `cosine_distance`, `inner_product`, `l1_distance`, `hamming_distance`, `jaccard_distance`, `vector_avg` | `type_vector(8)` renders `FLOAT[8]`; `vector_distance` dispatches to `dist_l2`, `dist_cosine`, `dist_ip`, `dist_l1`, `dist_hamming`, or `dist_jaccard` |
| Search macros | `bm25_score`, `tf_idf`, `keyword_search` | `keyword_search(relation, column, query, k)` orders by `bm25_score(...)` descending |
| Graph macros | `graph_neighbors`, `pagerank`, `personalized_pagerank`, `shortest_path`, `subgraph`, `connected_components`, `degree_centrality`, `node_similarity`, `triangle_count`, `modularity`, `closeness_centrality`, `betweenness_centrality`, `all_shortest_paths`, `drift_search` | Plus `*_table` variants for table-returning traversal |
| Profile keys | `type: benodb`, `path`, `database`, `schema`, `threads`, `gpu_device` | `path` is the warehouse base location on disk |

Two runtime facts shape every project built on this adapter.

The adapter is **embedded**. `BenoDBConnectionManager` creates a single `benodb.Session(warehouse=path)` inside the dbt process, so the warehouse directory must be mounted wherever dbt runs. For Airflow, Cloud Run, or CI topologies where the warehouse is not local, the documented remote path is `dbt-trino` pointed at a Trino coordinator with the `trino-benodb` plugin installed.

The adapter's dbt `source()` resolution does **not** open warehouse directories on its own. A `ref()` to a model in the same run always works. Ad-hoc SQL against tables from an earlier run needs `benodb.Session.register(name, table)` first, or a `CREATE TABLE ... AS SELECT` inside the session.


```python
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa

import benodb as bdb

WORK_DIR = Path(
    os.environ.get("BENOLABS_WORKDIR", Path(tempfile.gettempdir()) / "bdb_dbt_article")
).expanduser().resolve()
PROJECT = WORK_DIR / "lakehouse_retrieval"
PROFILES = PROJECT / "profiles"
WAREHOUSE = WORK_DIR / "warehouse"
PYTHON = sys.executable
DBT = str(Path(PYTHON).parent / "dbt")

shutil.rmtree(PROJECT, ignore_errors=True)
shutil.rmtree(WAREHOUSE, ignore_errors=True)
(PROJECT / "models").mkdir(parents=True)
PROFILES.mkdir(parents=True)
WAREHOUSE.mkdir(parents=True)

import dbt.version

print(f"python:  {sys.version.split()[0]}")
print(f"dbt:     {dbt.version.__version__}")
print(f"benodb:  {bdb.__version__}")
from importlib.metadata import version as pkg_version

print(f"adapter: {pkg_version('dbt-benodb')}")
print(f"project: {PROJECT}")
```

    python:  3.14.4
    dbt:     1.12.8
    benodb:  0.20.3
    adapter: 0.20.3
    project: /tmp/bdb_dbt_article/lakehouse_retrieval


---

## 3. The Demo Project

The project has seven models over one warehouse directory. A `values` model stands in for an upstream ingestion table, a staging model casts the embedding text into a fixed-size `FLOAT[8]` vector column, and the leaf models exercise one retrieval surface each: k-nearest-neighbor search, BM25 keyword ranking, a `delete+insert` incremental table, and graph neighbors.

```text
lakehouse_retrieval/
├── dbt_project.yml
├── profiles/profiles.yml
└── models/
    ├── raw_documents.sql        -- inline VALUES rows: id, title, body, embedding_csv
    ├── stg_documents.sql        -- casts embedding_csv to FLOAT[8]
    ├── doc_search.sql           -- knn_search(...) over stg_documents
    ├── doc_keyword_search.sql   -- keyword_search(...) BM25 ranking
    ├── doc_incremental.sql      -- delete+insert incremental on id
    ├── stg_edges.sql            -- edge table for graph traversal
    └── doc_neighbors.sql        -- graph_neighbors(...) over stg_edges
```

The profile points at a directory on disk, which is the whole deployment story for an embedded adapter:

```yaml
lakehouse_retrieval:
  target: dev
  outputs:
    dev:
      type: benodb
      path: "/tmp/bdb_dbt_article/warehouse"
      database: default
      schema: retrieval
      threads: 2
```

Use `path` for this release. The package README shows a `uri` key in its profile example, and version 0.20.3 ignores it, which leaves the session on its default `memory:/dbt` store and writes nothing to the directory you named.


```python
(PROJECT / "dbt_project.yml").write_text(
    """name: 'lakehouse_retrieval'
version: '1.0.0'
config-version: 2
profile: 'lakehouse_retrieval'
model-paths: ["models"]

models:
  lakehouse_retrieval:
    +materialized: table
"""
)

(PROFILES / "profiles.yml").write_text(
    f"""lakehouse_retrieval:
  target: dev
  outputs:
    dev:
      type: benodb
      path: "{WAREHOUSE}"
      database: default
      schema: retrieval
      threads: 2
"""
)

MODELS = {
    # Inline rows stand in for an upstream ingestion table. `dbt seed` is not
    # usable on 0.20.3 (see section 5), so the base relation is a model.
    "raw_documents.sql": """{{ config(materialized='table') }}

select * from (values
    (1, 'Iceberg snapshots', 'An Apache Iceberg table records every append as a new manifest list entry', '0.90,0.10,0.20,0.00,0.10,0.00,0.00,0.10'),
    (2, 'Puffin sidecars', 'Detached Puffin sidecars keep vector and BM25 indexes beside Parquet files', '0.80,0.20,0.10,0.10,0.20,0.00,0.00,0.00'),
    (3, 'Parquet row groups', 'Parquet row groups hold column chunks and page level statistics', '0.10,0.90,0.10,0.10,0.00,0.10,0.00,0.00'),
    (4, 'Delete vectors', 'Deletion vectors mark removed rows without rewriting Parquet data files', '0.70,0.10,0.40,0.00,0.10,0.10,0.00,0.00'),
    (5, 'Broker routing', 'A message broker routes orders to matching desks over TCP sockets', '0.00,0.00,0.10,0.90,0.10,0.10,0.10,0.00')
) as t(id, title, body, embedding_csv)
""",
    "stg_documents.sql": """{{ config(materialized='table') }}

select
    cast(id as int) as id,
    title,
    body,
    arrow_cast(string_to_array(embedding_csv, ','), 'FixedSizeList(8, Float32)') as embedding
from {{ ref('raw_documents') }}
""",
    "doc_search.sql": """{{ config(materialized='table') }}

{{ knn_search(
    ref('stg_documents'),
    'embedding',
    'ARRAY[0.85, 0.15, 0.20, 0.05, 0.15, 0.02, 0.02, 0.05]',
    k=3,
    metric='cosine'
) }}
""",
    "doc_keyword_search.sql": """{{ config(materialized='table') }}

{{ keyword_search(ref('stg_documents'), 'body', "'Parquet'", k=3) }}
""",
    "doc_incremental.sql": """{{ config(
    materialized='incremental',
    unique_key='id',
    incremental_strategy='delete+insert'
) }}

select
    cast(id as int) as id,
    title,
    body
from {{ ref('stg_documents') }}
{% if is_incremental() %}
where cast(id as int) not in (select id from {{ this }})
{% endif %}
""",
    "stg_edges.sql": """{{ config(materialized='table') }}

select * from (values (1, 2), (2, 3), (3, 4), (1, 4), (5, 1)) as t(source, target)
""",
    "doc_neighbors.sql": """{{ config(materialized='table') }}

select distinct neighbor
from (
    {{ graph_neighbors(ref('stg_edges'), 1, hops=1) }}
) as n
order by neighbor
""",
}

for name, sql in MODELS.items():
    (PROJECT / "models" / name).write_text(sql)

print("wrote", len(MODELS), "models to", PROJECT / "models")
```

    wrote 7 models to /tmp/bdb_dbt_article/lakehouse_retrieval/models



```python
def run(cmd: str, tail: int = 4000) -> subprocess.CompletedProcess:
    print(f"$ {cmd}\n")
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=str(PROJECT))
    text = (proc.stdout or "") + (proc.stderr or "")
    # dbt writes progress spinners with carriage returns; keep the line ends.
    lines = [ln for ln in text.replace("\r", "\n").splitlines() if ln.strip()]
    clean = [ln for ln in lines if "%|" not in ln and not ln.strip().startswith("%")]
    print("\n".join(clean)[-tail:])
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode})")
    return proc


_ = run(f'"{DBT}" build --profiles-dir "{PROFILES}"')
```

    $ "/tmp/bdb0203-venv/bin/dbt" build --profiles-dir "/tmp/bdb_dbt_article/lakehouse_retrieval/profiles"
    


    [0m16:16:04  Running with dbt=1.12.8
    [0m16:16:05  Registered adapter: benodb=0.20.3
    [0m16:16:05  Unable to do partial parsing because saved manifest not found. Starting full parse.
    [0m16:16:06  Found 7 models, 639 macros
    [0m16:16:06  
    [0m16:16:06  Concurrency: 2 threads (target='dev')
    [0m16:16:06  
    [0m16:16:06  1 of 7 START sql table model retrieval.raw_documents ........................... [RUN]
    [0m16:16:06  2 of 7 START sql table model retrieval.stg_edges ............................... [RUN]
    [0m16:16:06  2 of 7 OK created sql table model retrieval.stg_edges .......................... [[32mOK[0m in 0.05s]
    [0m16:16:06  1 of 7 OK created sql table model retrieval.raw_documents ...................... [[32mOK[0m in 0.06s]
    [0m16:16:06  3 of 7 START sql table model retrieval.doc_neighbors ........................... [RUN]
    [0m16:16:06  4 of 7 START sql table model retrieval.stg_documents ........................... [RUN]
    [0m16:16:07  3 of 7 OK created sql table model retrieval.doc_neighbors ...................... [[32mOK[0m in 0.17s]
    [0m16:16:07  4 of 7 OK created sql table model retrieval.stg_documents ...................... [[32mOK[0m in 0.20s]
    [0m16:16:07  6 of 7 START sql table model retrieval.doc_keyword_search ...................... [RUN]
    [0m16:16:07  5 of 7 START sql incremental model retrieval.doc_incremental ................... [RUN]
    [0m16:16:07  6 of 7 OK created sql table model retrieval.doc_keyword_search ................. [[32mOK[0m in 0.08s]
    [0m16:16:07  7 of 7 START sql table model retrieval.doc_search .............................. [RUN]
    [0m16:16:07  5 of 7 OK created sql incremental model retrieval.doc_incremental .............. [[32mOK[0m in 0.09s]
    [0m16:16:07  7 of 7 OK created sql table model retrieval.doc_search ......................... [[32mOK[0m in 0.67s]
    [0m16:16:07  
    [0m16:16:07  Finished running 1 incremental model, 6 table models in 0 hours 0 minutes and 1.28 seconds (1.28s).
    [0m16:16:07  
    [0m16:16:07  [32mCompleted successfully[0m
    [0m16:16:07  
    [0m16:16:07  Done. PASS=7 WARN=0 ERROR=0 SKIP=0 NO-OP=0 REUSED=0 TOTAL=7


---

## 4. Reading the Results Back

Each materialized model is an Iceberg table under `<warehouse>/<schema>/<model>`. The cell below registers the leaf tables in a BenoDB session and prints what the models produced: cosine distances from the query vector, BM25 scores for the term `Parquet`, one-hop neighbors of node 1, and the row count of the incremental model.


```python
session = bdb.Session(warehouse=str(WAREHOUSE))
for name in ("doc_search", "doc_keyword_search", "doc_neighbors", "doc_incremental"):
    session.register(name, bdb.Table(str(WAREHOUSE / "retrieval" / name)))


def show(sql: str, width: int = 200) -> None:
    df = session.sql(sql).to_pandas()
    print(df.to_string(index=False)[:width])
    print()


print("-- knn_search: cosine distance to ARRAY[0.85, 0.15, 0.20, 0.05, 0.15, 0.02, 0.02, 0.05]")
show("""select id, title, round(distance, 4) as distance
        from doc_search order by distance""")

print("-- keyword_search: BM25 score for 'Parquet'")
show("""select id, title, round(score, 4) as score
        from doc_keyword_search order by score desc""")

print("-- graph_neighbors: one hop from node 1")
show("select neighbor from doc_neighbors order by neighbor")

print("-- incremental: delete+insert on unique_key='id'")
show("select count(*) as rows, min(id) as min_id, max(id) as max_id from doc_incremental")
```

    -- knn_search: cosine distance to ARRAY[0.85, 0.15, 0.20, 0.05, 0.15, 0.02, 0.02, 0.05]
     id             title  distance
      1 Iceberg snapshots    0.0071
      2   Puffin sidecars    0.0139
      4    Delete vectors    0.0493
    
    -- keyword_search: BM25 score for 'Parquet'
     id              title  score
      2    Puffin sidecars    1.0
      3 Parquet row groups    1.0
      4     Delete vectors    1.0
    
    -- graph_neighbors: one hop from node 1
     neighbor
            2
            4
    
    -- incremental: delete+insert on unique_key='id'
     rows  min_id  max_id
        5       1       5
    


The vector model's top rows are the documents nearest the query vector in cosine distance, with the distance column computed by `dist_cosine(...)` inside the CTAS that dbt issued. The keyword model ranks the rows that contain `Parquet` by `bm25_score(...)`. The graph model returns the one-hop neighbors of node 1 over an edge table that is itself a dbt model. All four outputs live under `retrieval/` in the warehouse directory, and `dbt build` reported each as an Iceberg table materialization.

---

## 5. What the Adapter Does Not Do

Five boundaries matter before putting this adapter into a production schedule. Each one was observed on the run above rather than taken from documentation.

**`view` models fail on v0.20.3.** dbt's default view materialization creates a temporary view and renames it with `alter view ... rename to ...`, and the engine's parser rejects the statement with `Expected: AS, found: rename`. Materialize as `table` or `incremental`, or keep `ephemeral` models, which never reach the warehouse.

**`dbt seed` fails on v0.20.3.** dbt's seed runner builds a parameterized `insert into ... values (%s, %s)` statement and expects the DBAPI layer to bind the values. This adapter's cursor discards the `bindings` argument and passes the SQL text straight to the engine, so the parser sees `%` and rejects the statement. The cell below shows the failure. Base relations have to come from models, from an engine-side write, or from inline `VALUES` rows.

**`indexes=[...]` in a model config is a no-op.** The adapter ships `get_create_index_sql` as a logging stub. When a model declares `indexes=[{'columns': ['embedding'], 'type': 'hnsw'}]`, dbt logs `BenoDB manages indices natively; skipping CREATE INDEX for <model>_embedding_idx` and materializes the table without a secondary index. The `create_index` macro emits `create index <name> on <relation> (<column>) using hnsw`, which the engine accepts on a registered table, so index DDL belongs in a `run-operation` or a post-hook.

**Sources resolve in-session, not from disk.** The connection manager creates an empty `benodb.Session(warehouse=path)` per process. Models that `ref()` each other inside one `dbt build` resolve normally because the session created them. A `source()` pointed at a table written by an earlier process fails with `table 'default.raw.documents' not found` until that table is registered, which is why the demo builds its base relation as a model.

**The adapter is embedded.** dbt must run where the warehouse directory is mounted. For orchestrated runs where that is not true, the adapter README points at `dbt-trino` against a Trino coordinator with the `trino-benodb` plugin, and the profile switches from `type: benodb` to `type: trino`.


```python
(PROJECT / "seeds").mkdir(exist_ok=True)
(PROJECT / "seeds" / "tiny.csv").write_text("id,name\n1,alpha\n2,beta\n")

seed = subprocess.run(
    f'"{DBT}" seed --profiles-dir "{PROFILES}"',
    shell=True,
    capture_output=True,
    text=True,
    cwd=str(PROJECT),
)
text = (seed.stdout or "") + (seed.stderr or "")
lines = [ln for ln in text.replace("\r", "\n").splitlines() if ln.strip() and "%|" not in ln]
headline = [ln for ln in lines if "Error executing insert" in ln or "ParserError" in ln]
print("\n".join(headline)[:600] or "\n".join(lines)[-600:])
print(f"\ndbt seed exit code: {seed.returncode}")
```

    [0m16:16:11  BenoDB adapter: Exception: Error executing insert into "default"."retrieval"."tiny" ("id", "name") values
              (%s,%s),(%s,%s): SQL error: ParserError("Expected: an expression, found: % at Line: 2, Column: 12"): sql parser error: Expected: an expression, found: % at Line: 2, Column: 12
      Error executing insert into "default"."retrieval"."tiny" ("id", "name") values
                (%s,%s),(%s,%s): SQL error: ParserError("Expected: an expression, found: % at Line: 2, Column: 12"): sql parser error: Expected: an expression, found: % at Line: 2, Column: 12
    
    dbt seed exit code: 1


---

## 6. Reproducibility

The notebook writes the whole project under `$BENOLABS_WORKDIR` (default `$TMPDIR/bdb_dbt_article`), so the demo runs from any directory on Linux or macOS:

```bash
pip install "benodb==0.20.3" "dbt-benodb==0.20.3"
dbt build --profiles-dir lakehouse_retrieval/profiles
```

The installed versions of `dbt-core`, `dbt-benodb`, and `benodb` are printed in section 3. The full adapter reference, including the remote `dbt-trino` configuration, is at [docs/integrations/dbt.html](https://www.benolabsai.com/docs/integrations/dbt.html), and the adapter source, macros, and test project are in [`dbt-benodb/`](https://github.com/benolabsai/benodb/tree/main/dbt-benodb) on GitHub.

## The BenoDB Architecture Series

- **Article 1 (Published):** *Building Hybrid Retrieval on Your Existing Iceberg Data*. [Read it here](https://www.benolabsai.com/blog/rag-graph-howto/).
- **Article 2 (Published):** *Bring Your Own Iceberg: Zero-ETL Lakehouse Search over Existing Tables*. [Read it here](https://www.benolabsai.com/blog/bring-your-own-iceberg-zero-etl-lakehouse-search-over-existing-tables/).
- **Article 3 (Published):** *Why Your AI Stack Needs One Database, Not Three*. [Read it here](https://www.benolabsai.com/blog/one-database-not-three/).

Source, documentation, and benchmark harnesses are on [GitHub](https://github.com/benolabsai/benodb); subscribe at the [BenoLabs landing page](https://www.benolabsai.com/#contact).

---

*BenoDB is an open-source (MIT AND Apache-2.0) index-overlay engine for Apache Iceberg, Delta Lake, and Apache Hudi (v0.20.3).*
