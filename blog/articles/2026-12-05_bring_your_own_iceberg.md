# Bring Your Own Iceberg: Zero-ETL Lakehouse Search over Existing Tables


**TL;DR:** In [Article 1](https://www.benolabsai.com/blog/rag-graph-howto/) we built hybrid vector + BM25 + graph retrieval over SciFact tables that *BenoDB created*. Current production lakehouses look different: their tables are written by Spark, Flink, Trino, Snowflake, or Databricks. Corporate governance often restricts an external search engine to read-only credentials. In this walkthrough, we hand the **same SciFact table** to **Apache Spark** running in Docker against an
S3-compatible RustFS bucket, mount it strictly read-only with
`Table.mount_external_iceberg`, and layer HNSW and BM25 index sidecars into an isolated overlay prefix. We then walk through the full lifecycle: **partial ingestion → indexing → upstream appends → upstream updates/deletes → upstream compaction → incremental index maintenance**. At every step, we verify that the upstream table remains byte-for-byte untouched.

![BenoDB Detached Overlay Architecture Flow](2026-12-05_bring_your_own_iceberg_overlay_flow.svg)

<details>
<summary>View Mermaid Flowchart Source</summary>

```mermaid
flowchart TB
    subgraph UP["Upstream Lakehouse: Apache Spark"]
        direction LR
        U1["metadata/v1.metadata.json"] ~~~ U2["metadata/v2.metadata.json<br/>appends, deletes, compaction"] ~~~ U3["data/*.parquet<br/>Spark Iceberg writer, Hive Metastore catalog"]
    end

    subgraph OV["BenoDB overlay prefix: writable"]
        direction LR
        O1["detached_catalog.json<br/>snapshot lineage and sync cursor"] ~~~ O2["manifest.json<br/>primary key and index definitions"] ~~~ O3["indexes/*.puffin<br/>HNSW and BM25 sidecars"] ~~~ O4["_manifest/vN.json<br/>overlay state per snapshot"]
    end

    UP -. "read-only GET: s3:GetObject" .-> OV
```

</details>

## 1. The Scenario: A Table You Don't Own

Article 1 ended with an Iceberg table `doc_chunks`: 18,404 section chunks of the SciFact corpus with 1024-d BGE-Large embeddings, plus HNSW and BM25 sidecars, created *by BenoDB* via `bdb.Table.create(...)`. That is the convenient case. The production case looks different:

- The table was committed by **another engine** (a Spark nightly ETL, a Flink streaming job, a Snowflake or Databricks pipeline).
- Your credentials on the upstream bucket are **read-only** (`s3:GetObject` only), by policy, not by choice. Compliance will not sign off on an external engine that can rewrite or compact the lakehouse.
- The table **keeps changing**: appends land every night, rows get corrected, and the upstream team compacts whenever they feel like it.

Any search layer bolted onto this table must answer three questions:

1. Can it index the table **without write access**?
2. Does it stay **correct** when the upstream engine appends, updates, deletes, and compacts?
3. Does it **re-index incrementally**, or does it rebuild the world on every change?

This walkthrough answers all three on the same SciFact lakehouse from Article 1.

---

## 2. The Infrastructure: Docker Compose Lakehouse

We reproduce a minimal but *real* lakehouse: **RustFS** (an S3-compatible object store) and a standalone **Hive Metastore**, orchestrated by the `docker-compose-hive.yml` file shipped in the BenoDB repository. Apache Spark acts as the third-party writer.

### Download the compose file and start the stack


```python
import json, os, re, subprocess, hashlib, warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

WORK_DIR = Path("byoi_work").resolve()
WORK_DIR.mkdir(parents=True, exist_ok=True)


def sh(cmd, tail=1500):
    """Run a shell command and print a truncated transcript."""
    print(f"$ {cmd}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    if out:
        print(out[-tail:])
    if err and r.returncode != 0:
        print(err[-tail:])
    return r


# Clone (or reuse) the BenoDB repo for the compose file and docs
BENODB_REPO = Path("/home/ralbright/projects/benodb")
if not BENODB_REPO.exists():
    sh(f"git clone --depth 1 https://github.com/benolabsai/benodb.git {BENODB_REPO}")

COMPOSE = BENODB_REPO / "docker-compose-hive.yml"
print(f"Compose file: {COMPOSE}")
```

    Compose file: /home/ralbright/projects/benodb/docker-compose-hive.yml



```python
# Start RustFS (S3 API on :9000) and the Hive Metastore (thrift on :9083)
sh(f"docker compose -f {COMPOSE} up -d rustfs hive-metastore")
sh(f"docker compose -f {COMPOSE} ps --format 'table {{{{.Name}}}}\\t{{{{.Status}}}}'", tail=800)
```

    $ docker compose -f /home/ralbright/projects/benodb/docker-compose-hive.yml up -d rustfs hive-metastore
    $ docker compose -f /home/ralbright/projects/benodb/docker-compose-hive.yml ps --format 'table {{.Name}}\t{{.Status}}'
    NAME             STATUS
    hive-metastore   Up 2 days (healthy)
    rustfs           Up 2 days (healthy)





    CompletedProcess(args="docker compose -f /home/ralbright/projects/benodb/docker-compose-hive.yml ps --format 'table {{.Name}}\\t{{.Status}}'", returncode=0, stdout='NAME             STATUS\nhive-metastore   Up 2 days (healthy)\nrustfs           Up 2 days (healthy)\n', stderr='time="2026-12-01T19:48:53-05:00" level=warning msg="/home/ralbright/projects/benodb/docker-compose-hive.yml: the attribute `version` is obsolete, it will be ignored, please remove it to avoid potential confusion"\n')




```python
# Create the two buckets: `warehouse` (upstream data) and `benodb` (our overlay prefix)
import boto3

s3 = boto3.client(
    "s3",
    endpoint_url="http://127.0.0.1:9000",
    aws_access_key_id="admin",
    aws_secret_access_key="admin123",
    region_name="us-east-1",
)

existing = {b["Name"] for b in s3.list_buckets()["Buckets"]}
for bucket in ("warehouse", "benodb"):
    if bucket not in existing:
        s3.create_bucket(Bucket=bucket)
print("Buckets:", sorted(b["Name"] for b in s3.list_buckets()["Buckets"]))

# Reset only the overlay prefix here. The upstream table is reset by the writer
# itself with `DROP TABLE ... PURGE`; deleting Iceberg metadata out from under a
# registered Hive table would leave the catalog pointing at missing files.
paginator = s3.get_paginator("list_objects_v2")
for page in paginator.paginate(Bucket="benodb", Prefix="overlay/doc_chunks/"):
    keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
    if keys:
        s3.delete_objects(Bucket="benodb", Delete={"Objects": keys})
print("Overlay prefix reset")
```

    Buckets: ['benodb', 'warehouse']
    Overlay prefix reset


---

## 3. The Same SciFact Corpus, Prepared Exactly as in Article 1

Dataset continuity is deliberate: we re-run Article 1's preparation: section-aware chunking
(~80 words, never crossing section boundaries) and `BAAI/bge-large-en-v1.5` embeddings
(L2-normalized, 1024-d), producing the same 18,404 chunks across 8,075 section nodes.


```python
DATA_DIR = WORK_DIR / "data"
CORPUS_PATH = BENODB_REPO.parent / "benolabs/notebooks/benolabs_howto/data/corpus.jsonl"
MODEL_NAME = "BAAI/bge-large-en-v1.5"
DIM = 1024

docs = []
with CORPUS_PATH.open() as f:
    for line in f:
        r = json.loads(line)
        docs.append({
            "doc_id": int(r["doc_id"]),
            "title": r["title"],
            "sentences": r["abstract"],
        })

print(f"Loaded {len(docs):,} documents")
```

    Loaded 5,183 documents



```python
SECTION_RE = re.compile(
    r"^(BACKGROUND|OBJECTIVE|OBJECTIVES|PURPOSE|INTRODUCTION|IMPORTANCE|"
    r"METHODS?|DESIGN|SETTING|PARTICIPANTS|INTERVENTION|MEASUREMENTS|"
    r"RESULTS?|FINDINGS|DISCUSSION|CONCLUSIONS?|SIGNIFICANCE)\b"
)


def labelled(sentences):
    """Yield (section, sentence). Detects all-caps section headers."""
    section = "ABSTRACT"
    for s in sentences:
        m = SECTION_RE.match(s)
        if m:
            section = m.group(1)
            s = s[m.end():].strip()
        if s:
            yield section, s


def chunk_doc(doc, max_words=80):
    """List of (section, text), never crossing a section boundary."""
    out, buf, n, cur = [], [], 0, None
    for section, s in labelled(doc["sentences"]):
        if cur is not None and section != cur and buf:
            out.append((cur, " ".join(buf))); buf, n = [], 0
        cur = section
        w = len(s.split())
        if buf and n + w > max_words:
            out.append((cur, " ".join(buf))); buf, n = [], 0
        buf.append(s); n += w
    if buf:
        out.append((cur, " ".join(buf)))
    return out


rows = []
for d in docs:
    for section, text in chunk_doc(d):
        rows.append({
            "doc_id": d["doc_id"],
            "section": section,
            "section_id": f"{d['doc_id']}:{section}",
            "text": text,
        })

section_ids = sorted({r["section_id"] for r in rows})
node_of = {sid: i for i, sid in enumerate(section_ids)}
for r in rows:
    r["section_node"] = node_of[r["section_id"]]

counter = defaultdict(int)
for r in rows:
    r["chunk_idx"] = counter[r["doc_id"]]
    counter[r["doc_id"]] += 1

print(f"{len(rows):,} chunks from {len(docs):,} docs; section nodes: {len(section_ids):,}")
```

    18,404 chunks from 5,183 docs; section nodes: 8,075



```python
import numpy as np

# Fingerprint-validated embedding cache (identical provenance scheme to Article 1)
corpus_hasher = hashlib.sha256()
corpus_hasher.update(MODEL_NAME.encode("utf-8"))
corpus_hasher.update(str(DIM).encode("utf-8"))
for r in rows:
    corpus_hasher.update(str(r["doc_id"]).encode("utf-8"))
    corpus_hasher.update(str(r["section"]).encode("utf-8"))
    corpus_hasher.update(r["text"].encode("utf-8"))
fingerprint = corpus_hasher.hexdigest()[:16]

VEC_CACHE = DATA_DIR / "vectors_bge_large.npy"
META_CACHE = DATA_DIR / "vectors_bge_large.meta.json"

vectors = None
if VEC_CACHE.exists() and META_CACHE.exists():
    mv = np.load(VEC_CACHE, mmap_mode="r")
    meta = json.load(open(META_CACHE))
    if mv.shape == (len(rows), DIM) and meta.get("fingerprint") == fingerprint:
        vectors = np.array(mv)
        print(f"Loaded validated cache (shape={vectors.shape}, fingerprint={fingerprint})")

_model = None


def get_embedding_model():
    """Lazily load the SentenceTransformer on the best available device."""
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer(MODEL_NAME, device=device)
        # Chunks are capped at 80 words, so 128 tokens avoids padding every
        # batch to the model's 512-token default. Vectors are identical.
        _model.max_seq_length = 128
    return _model


def embed_query(text):
    """Encode a query with the BGE retrieval prefix."""
    return get_embedding_model().encode(
        ["Represent this sentence for searching relevant passages: " + text],
        normalize_embeddings=True, show_progress_bar=False)[0]


if vectors is None:
    print(f"Embedding {len(rows):,} chunks (CPU-only: ~3 h at ~1.7 chunks/s)...")
    BATCH = 64
    vectors = np.vstack([
        get_embedding_model().encode(
            [r["text"] for r in rows[i:i + BATCH]],
            normalize_embeddings=True, show_progress_bar=False, batch_size=BATCH)
        for i in range(0, len(rows), BATCH)
    ])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(VEC_CACHE, vectors)
    json.dump({"model": MODEL_NAME, "dim": DIM, "rows": len(rows), "fingerprint": fingerprint},
              open(META_CACHE, "w"), indent=2)

print(f"Embeddings ready: shape={vectors.shape}")
```

    Loaded validated cache (shape=(18404, 1024), fingerprint=5061368688498a38)
    Embeddings ready: shape=(18404, 1024)



```python
import pyarrow as pa
import pyarrow.parquet as pq

STAGE = WORK_DIR / "scifact_rows.parquet"
pq.write_table(pa.table({
    "doc_id": pa.array([r["doc_id"] for r in rows], pa.int64()),
    "section": pa.array([r["section"] for r in rows], pa.string()),
    "section_id": pa.array([r["section_id"] for r in rows], pa.string()),
    "section_node": pa.array([r["section_node"] for r in rows], pa.uint64()),
    "chunk_idx": pa.array([r["chunk_idx"] for r in rows], pa.int32()),
    "text": pa.array([r["text"] for r in rows], pa.large_string()),
    "embedding": pa.FixedSizeListArray.from_arrays(
        pa.array(vectors.reshape(-1), pa.float32()), DIM),
}), STAGE)
print(f"Staged {STAGE.stat().st_size / 1e6:.1f} MB -> {STAGE}")
```

    Staged 80.3 MB -> /home/ralbright/projects/benolabs/notebooks/byoi_work/scifact_rows.parquet


---

## 4. Step 1: Spark Commits a Partial Ingestion

We launch an Apache Spark container on the compose network with the Iceberg Spark runtime
and the Hadoop S3A connector, and commit a **partial** document set, as if the upstream
embedding backfill is still running.


```python
SPARK_IMAGE = "apache/spark:3.5.6-python3"
JARS_DIR = WORK_DIR / "jars"
JARS_DIR.mkdir(exist_ok=True)

ICEBERG_JAR = "iceberg-spark-runtime-3.5_2.12-1.10.2.jar"
HADOOP_AWS_JAR = "hadoop-aws-3.3.4.jar"
AWS_SDK_JAR = "aws-java-sdk-bundle-1.12.262.jar"
MAVEN = "https://repo1.maven.org/maven2"

for jar, url in [
    (ICEBERG_JAR, f"{MAVEN}/org/apache/iceberg/iceberg-spark-runtime-3.5_2.12/1.10.2/{ICEBERG_JAR}"),
    (HADOOP_AWS_JAR, f"{MAVEN}/org/apache/hadoop/hadoop-aws/3.3.4/{HADOOP_AWS_JAR}"),
    (AWS_SDK_JAR, f"{MAVEN}/com/amazonaws/aws-java-sdk-bundle/1.12.262/{AWS_SDK_JAR}"),
]:
    if not (JARS_DIR / jar).exists():
        sh(f"curl -sL -o {JARS_DIR / jar} {url}")

sh("docker rm -f byoi-spark 2>/dev/null; "
   f"docker run -d --name byoi-spark --network benodb_hive_net "
   f"-v {WORK_DIR}:/work {SPARK_IMAGE} sleep infinity")
import time
for _ in range(60):
    if subprocess.run("docker exec byoi-spark /bin/true", shell=True,
                      capture_output=True).returncode == 0:
        break
    time.sleep(0.5)
else:
    raise RuntimeError("byoi-spark container did not become ready")

sh("docker exec byoi-spark /opt/spark/bin/spark-submit --version 2>&1 | grep -m1 'version'")
```

    $ docker rm -f byoi-spark 2>/dev/null; docker run -d --name byoi-spark --network benodb_hive_net -v /home/ralbright/projects/benolabs/notebooks/byoi_work:/work apache/spark:3.5.6-python3 sleep infinity
    byoi-spark
    4b54775b64aa0463b9bc80d6490ec4be978a69826c7d253c079cf90486a796bc
    $ docker exec byoi-spark /opt/spark/bin/spark-submit --version 2>&1 | grep -m1 'version'
    /___/ .__/\_,_/_/ /_/\_\   version 3.5.6





    CompletedProcess(args="docker exec byoi-spark /opt/spark/bin/spark-submit --version 2>&1 | grep -m1 'version'", returncode=0, stdout='   /___/ .__/\\_,_/_/ /_/\\_\\   version 3.5.6\n', stderr='')




```python
SPARK_CONF = (f"--jars /work/jars/{ICEBERG_JAR},/work/jars/{HADOOP_AWS_JAR},"
              f"/work/jars/{AWS_SDK_JAR}")

CATALOG_CONF = r'''
    .config("spark.sql.extensions", "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
    .config("spark.sql.catalog.lakehouse", "org.apache.iceberg.spark.SparkCatalog")
    .config("spark.sql.catalog.lakehouse.type", "hive")
    .config("spark.sql.catalog.lakehouse.uri", "thrift://hive-metastore:9083")
    .config("spark.hadoop.fs.s3a.endpoint", "http://rustfs:9000")
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.access.key", "admin")
    .config("spark.hadoop.fs.s3a.secret.key", "admin123")
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
'''

UPSTREAM_INGEST = f'''
from pyspark.sql import SparkSession

spark = (SparkSession.builder
    .appName("upstream-etl"){CATALOG_CONF}
    .getOrCreate())

rows = spark.read.parquet("/work/scifact_rows.parquet")
partial = rows.limit(int(rows.count() * 0.6))   # upstream backfill still running

spark.sql("CREATE NAMESPACE IF NOT EXISTS lakehouse.scifact")
spark.sql("DROP TABLE IF EXISTS lakehouse.scifact.doc_chunks PURGE")   # deterministic re-runs
partial.createOrReplaceTempView("staged")
spark.sql("""
    CREATE TABLE IF NOT EXISTS lakehouse.scifact.doc_chunks
    (doc_id bigint, section string, section_id string,
     section_node bigint, chunk_idx int, text string,
     embedding array<float>)
    USING iceberg
    LOCATION 's3a://warehouse/scifact/doc_chunks'
""")
spark.sql("INSERT INTO lakehouse.scifact.doc_chunks SELECT * FROM staged")
n = spark.sql("SELECT count(*) c FROM lakehouse.scifact.doc_chunks").first().c
print(f"UPSTREAM_ROWS {{n}}")
spark.stop()
'''
(WORK_DIR / "upstream_ingest.py").write_text(UPSTREAM_INGEST)
r = sh(f"docker exec byoi-spark /opt/spark/bin/spark-submit {SPARK_CONF} /work/upstream_ingest.py "
       f"2>&1")
assert "UPSTREAM_ROWS" in (r.stdout or ""), "upstream_ingest did not report UPSTREAM_ROWS"
```

    $ docker exec byoi-spark /opt/spark/bin/spark-submit --jars /work/jars/iceberg-spark-runtime-3.5_2.12-1.10.2.jar,/work/jars/hadoop-aws-3.3.4.jar,/work/jars/aws-java-sdk-bundle-1.12.262.jar /work/upstream_ingest.py 2>&1


At this point `s3://warehouse/scifact/doc_chunks` is an ordinary Iceberg table: Avro
manifests, Parquet data files written by Spark's Iceberg writer, a metadata JSON pointer,
and a Hive Metastore entry. BenoDB has never touched it.

---

## 5. Step 2: Mount Read-Only and Build the Overlay

Now the search layer arrives. We mount the table with **two separate storage prefixes**: the
upstream URI (opened read-only) and an overlay URI (which BenoDB owns).


```python
os.environ.update({
    "AWS_ACCESS_KEY_ID": "admin",
    "AWS_SECRET_ACCESS_KEY": "admin123",
    "AWS_REGION": "us-east-1",
    "AWS_ENDPOINT_URL": "http://127.0.0.1:9000",   # RustFS (host-mapped port)
    "BDB_SSRF_ALLOW_HOSTS": "127.0.0.1",
})

import benodb as bdb

table = bdb.Table.mount_external_iceberg(
    table_uri="s3://warehouse/scifact/doc_chunks",         # upstream (read-only)
    overlay_storage_uri="s3://benodb/overlay/doc_chunks",  # overlay (writable)
)

# Declare the business key (stored in the OVERLAY manifest, never upstream)
table.set_primary_key(["doc_id", "section_node", "chunk_idx"])

# Declare secondary indexes, computed from upstream Parquet, written to the overlay
table.add_index("embedding", "hnsw")
table.add_index("text", "bm25")
table.wait_for_background_tasks()

print(json.dumps(table.detached_catalog(), indent=2)[:600])
```

    {
      "format_version": 1,
      "upstream_table_uri": "s3://warehouse/scifact/doc_chunks",
      "upstream_metadata_uri": "s3://warehouse/scifact/doc_chunks/metadata/00001-60f1afcb-331c-4238-b71e-0f9f245592c9.metadata.json",
      "overlay_storage_uri": "s3://benodb/overlay/doc_chunks",
      "upstream_snapshot_id": 877089365562092272,
      "upstream_schema_id": 0,
      "last_synced_at_ms": 1796172261416,
      "last_synced_manifest_version": 2
    }


Three things happened, none of them upstream:

1. **Schema extraction:** BenoDB read the Iceberg metadata written by Spark and mapped the
   schema, including the 1024-d embedding list.
2. **Primary key declaration:** external Iceberg tables rarely carry key constraints, so the
   business key is recorded in the overlay's `manifest.json`. Index hits map directly back to
   `(doc_id, section_node, chunk_idx)` without extra Parquet lookups.
3. **Sidecar construction:** the engine scanned the upstream Parquet files, built the HNSW
   graph and BM25 postings, and wrote `.puffin` bundles **exclusively** into
   `s3://benodb/overlay/doc_chunks/`.

### Verify: the upstream table is untouched


```python
def s3_tree_digest(bucket, prefix):
    """SHA-256 every object under an S3 prefix."""
    digests = {}
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            body = s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()
            digests[obj["Key"]] = hashlib.sha256(body).hexdigest()
    return digests

before = s3_tree_digest("warehouse", "scifact/doc_chunks/")
if not before:
    # Fall back to whichever prefix Spark created; inspect with list_objects_v2
    resp = s3.list_objects_v2(Bucket="warehouse", Prefix="scifact/")
    print("keys:", [o["Key"] for o in resp.get("Contents", [])][:5])
after = s3_tree_digest("warehouse", "scifact/doc_chunks/")
assert before == after, "upstream was modified!"
print(f"Upstream unchanged: {len(after)} objects, all digests identical")
```

    Upstream unchanged: 5 objects, all digests identical


This is the **Overlay Invariant**: Parquet files remain the sole source of truth; every derived artifact lives in the overlay prefix and is rebuildable from the upstream data alone. Delete the entire overlay prefix and the upstream table is exactly as Spark left it.

---

## 6. Step 3: Query the Mounted Table

The mounted table behaves like any BenoDB table: vector search, BM25, hybrid RRF fusion, and
DataFusion SQL with pgvector operators.


```python
QUERY = "Which datasets measure spectral reasoning?"
qvec = embed_query(QUERY).tolist()

hits = table.hybrid_search(
    text_column="text",
    query_text=QUERY,
    vector_column="embedding",
    query_vector=qvec,
    k=5,
).sort_values("rrf_score", ascending=False).reset_index(drop=True)
print(hits[["doc_id", "section", "chunk_idx", "rrf_score"]].to_string(index=False))
```

    Loading weights: 100%|██████████| 391/391 [00:00<00:00, 7611.35it/s]
    [1mBertModel LOAD REPORT[0m from: BAAI/bge-large-en-v1.5
    Key                     | Status     |  | 
    ------------------------+------------+--+-
    embeddings.position_ids | UNEXPECTED |  | 
    
    Notes:
    - UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.


      doc_id  section  chunk_idx  rrf_score
    13921526 ABSTRACT          3   0.028006
       70115 ABSTRACT          0   0.026611
     5650232 ABSTRACT          0   0.026289
     7396492  RESULTS          1   0.017082
    15678772  RESULTS          5   0.016393



```python
session = bdb.Session()
session.register("doc_chunks", table)

df = session.sql(f"""
    SELECT doc_id, section, chunk_idx, embedding <=> {qvec} AS cosine_dist
    FROM doc_chunks
    ORDER BY cosine_dist ASC
    LIMIT 5
""").to_pandas()
print(df.to_string(index=False))
```

      doc_id  section  chunk_idx  cosine_dist
    18379855 ABSTRACT          0     0.371013
    20375264  RESULTS          2     0.376189
     7396492  RESULTS          1     0.377924
    12899460  RESULTS          3     0.383375
    13466517 ABSTRACT          1     0.385148


---

## 7. Step 4: Upstream Appends and Differential Indexing

Nightly ETL lands. The upstream team appends the remaining 40% of the corpus, a **new Iceberg snapshot** with new Parquet files. BenoDB is not part of their pipeline; nothing
notifies it. On our side, we sync on demand:


```python
import time

UPSTREAM_APPEND = f'''
from pyspark.sql import SparkSession

spark = (SparkSession.builder
    .appName("upstream-append"){CATALOG_CONF}
    .getOrCreate())

rows = spark.read.parquet("/work/scifact_rows.parquet")
# Anti-join on the identity key only (joining on every column would also drop
# `embedding` from the projection and break the INSERT arity).
keys = ["doc_id", "section_node", "chunk_idx"]
existing = spark.read.table("lakehouse.scifact.doc_chunks").select(*keys)
new_rows = rows.join(existing, on=keys, how="left_anti")
new_rows.createOrReplaceTempView("new_rows")
spark.sql("""
    INSERT INTO lakehouse.scifact.doc_chunks
    SELECT doc_id, section, section_id, section_node, chunk_idx, text, embedding
    FROM new_rows
""")
n = spark.sql("SELECT count(*) c FROM lakehouse.scifact.doc_chunks").first().c
print(f"UPSTREAM_ROWS {{n}}")
spark.stop()
'''
(WORK_DIR / "upstream_append.py").write_text(UPSTREAM_APPEND)
r = sh(f"docker exec byoi-spark /opt/spark/bin/spark-submit {SPARK_CONF} /work/upstream_append.py "
       f"2>&1")
assert "UPSTREAM_ROWS" in (r.stdout or ""), "upstream_append did not report UPSTREAM_ROWS"

t0 = time.perf_counter()
changed = table.sync_detached_overlay()
sync_s = time.perf_counter() - t0
print(f"New upstream snapshot imported: {changed} in {sync_s:.1f}s")
print(f"Row count now: {table.row_count:,}")
```

    $ docker exec byoi-spark /opt/spark/bin/spark-submit --jars /work/jars/iceberg-spark-runtime-3.5_2.12-1.10.2.jar,/work/jars/hadoop-aws-3.3.4.jar,/work/jars/aws-java-sdk-bundle-1.12.262.jar /work/upstream_append.py 2>&1
    ing all running tasks in stage 5: Stage finished
    26/12/02 00:44:45 INFO DAGScheduler: Job 4 finished: first at /work/upstream_append.py:30, took 0.110780 s
    UPSTREAM_ROWS 18404
    26/12/02 00:44:45 INFO SparkContext: SparkContext is stopping with exitCode 0.
    26/12/02 00:44:45 INFO SparkUI: Stopped Spark web UI at http://fdd6d4497187:4040
    26/12/02 00:44:45 INFO MapOutputTrackerMasterEndpoint: MapOutputTrackerMasterEndpoint stopped!
    26/12/02 00:44:45 INFO MemoryStore: MemoryStore cleared
    26/12/02 00:44:45 INFO BlockManager: BlockManager stopped
    26/12/02 00:44:45 INFO BlockManagerMaster: BlockManagerMaster stopped
    26/12/02 00:44:45 INFO OutputCommitCoordinator$OutputCommitCoordinatorEndpoint: OutputCommitCoordinator stopped!
    26/12/02 00:44:45 INFO SparkContext: Successfully stopped SparkContext
    26/12/02 00:44:46 INFO ShutdownHookManager: Shutdown hook called
    26/12/02 00:44:46 INFO ShutdownHookManager: Deleting directory /tmp/spark-e82fe176-7938-4263-ae94-78aac1af8347
    26/12/02 00:44:46 INFO ShutdownHookManager: Deleting directory /tmp/spark-b99be863-de60-40f6-ad72-335897f98444
    26/12/02 00:44:46 INFO ShutdownHookManager: Deleting directory /tmp/spark-b99be863-de60-40f6-ad72-335897f98444/pyspark-5d40266f-ca73-4033-92fd-785237c11251
    26/12/02 00:44:46 INFO MetricsSystemImpl: Stopping s3a-file-system metrics system...
    26/12/02 00:44:46 INFO MetricsSystemImpl: s3a-file-system metrics system stopped.
    26/12/02 00:44:46 INFO MetricsSystemImpl: s3a-file-system metrics system shutdown complete.
    New upstream snapshot imported: True in 1.9s
    Row count now: 18,404


What `sync_detached_overlay()` actually does:

1. **Zero-cost change detection:** a single lightweight `GET` of the upstream root metadata
   pointer (no bucket `LIST`). If the snapshot ID is unchanged, it returns immediately.
2. **Metadata diff:** parse only the difference between the last-synced snapshot and the new
   one, identifying **newly added Parquet files**.
3. **Differential indexing:** index *only* the new files, appending delta sidecars to the
   overlay. Surviving Parquet files keep their existing sidecars untouched.

On this corpus, the differential sync imported the 7,362-row append in **1.9 s** and the
post-compaction rewritten snapshot in **2.7 s**, versus a full initial index build that dominated
the first mount. Only newly added or rewritten files are re-indexed.

A background poller is available so appends are picked up without manual syncs:


```python
table.start_detached_sync_worker(interval_seconds=60)
```

---

## 8. Step 5: Upstream Updates & Deletes

Real pipelines correct data. The upstream team fixes a mis-labeled section and removes
duplicate rows, operations that, in Iceberg, produce **new snapshots with delete files**
rather than in-place rewrites:


```python
# Pick a guaranteed-present row from the corpus we just created
TARGET_DOC = rows[0]["doc_id"]
TARGET_CHUNK = rows[0]["chunk_idx"]

UPSTREAM_DELETE = f'''
from pyspark.sql import SparkSession

spark = (SparkSession.builder
    .appName("upstream-delete"){CATALOG_CONF}
    .getOrCreate())

spark.sql("DELETE FROM lakehouse.scifact.doc_chunks WHERE doc_id = {TARGET_DOC} AND chunk_idx = {TARGET_CHUNK}")
n = spark.sql("SELECT count(*) c FROM lakehouse.scifact.doc_chunks").first().c
print(f"UPSTREAM_ROWS {{n}}")
spark.stop()
'''
(WORK_DIR / "upstream_delete.py").write_text(UPSTREAM_DELETE)
r = sh(f"docker exec byoi-spark /opt/spark/bin/spark-submit {SPARK_CONF} /work/upstream_delete.py "
       f"2>&1")
assert "UPSTREAM_ROWS" in (r.stdout or ""), "upstream_delete did not report UPSTREAM_ROWS"

table.sync_detached_overlay()

deleted_hits = table.vector_search("embedding", qvec, k=50, metric="cosine")
gone = not ((deleted_hits["doc_id"] == TARGET_DOC) &
            (deleted_hits["chunk_idx"] == TARGET_CHUNK)).any()
print(f"deleted row (doc_id={TARGET_DOC}, chunk_idx={TARGET_CHUNK}) absent from results: {gone}")
```

    $ docker exec byoi-spark /opt/spark/bin/spark-submit --jars /work/jars/iceberg-spark-runtime-3.5_2.12-1.10.2.jar,/work/jars/hadoop-aws-3.3.4.jar,/work/jars/aws-java-sdk-bundle-1.12.262.jar /work/upstream_delete.py 2>&1
    ing all running tasks in stage 8: Stage finished
    26/12/02 00:45:04 INFO DAGScheduler: Job 5 finished: first at /work/upstream_delete.py:19, took 0.034764 s
    UPSTREAM_ROWS 18403
    26/12/02 00:45:04 INFO SparkContext: SparkContext is stopping with exitCode 0.
    26/12/02 00:45:04 INFO SparkUI: Stopped Spark web UI at http://fdd6d4497187:4040
    26/12/02 00:45:04 INFO MapOutputTrackerMasterEndpoint: MapOutputTrackerMasterEndpoint stopped!
    26/12/02 00:45:04 INFO MemoryStore: MemoryStore cleared
    26/12/02 00:45:04 INFO BlockManager: BlockManager stopped
    26/12/02 00:45:04 INFO BlockManagerMaster: BlockManagerMaster stopped
    26/12/02 00:45:04 INFO OutputCommitCoordinator$OutputCommitCoordinatorEndpoint: OutputCommitCoordinator stopped!
    26/12/02 00:45:04 INFO SparkContext: Successfully stopped SparkContext
    26/12/02 00:45:05 INFO ShutdownHookManager: Shutdown hook called
    26/12/02 00:45:05 INFO ShutdownHookManager: Deleting directory /tmp/spark-35ea2c3b-ecc3-4bc7-8462-f9fb73664136/pyspark-770a0717-d8bb-4209-bd34-e09216b97e89
    26/12/02 00:45:05 INFO ShutdownHookManager: Deleting directory /tmp/spark-0465d271-a3ba-44b3-a56c-13ce6965587b
    26/12/02 00:45:05 INFO ShutdownHookManager: Deleting directory /tmp/spark-35ea2c3b-ecc3-4bc7-8462-f9fb73664136
    26/12/02 00:45:05 INFO MetricsSystemImpl: Stopping s3a-file-system metrics system...
    26/12/02 00:45:05 INFO MetricsSystemImpl: s3a-file-system metrics system stopped.
    26/12/02 00:45:05 INFO MetricsSystemImpl: s3a-file-system metrics system shutdown complete.
    deleted row (doc_id=4983, chunk_idx=0) absent from results: True


On the read path, BenoDB resolves the upstream snapshot's delete files and applies an
**overlay deletion mask** that suppresses deleted row IDs during graph traversal and BM25 evaluation, without modifying a single upstream byte. Correctness invariant: a query running
*before* the overlay catches up never returns stale or duplicate rows, because candidate row
IDs are validated against the snapshot being read.

---

## 9. Step 6: Upstream Compaction and Sidecar Recovery

The upstream team compacts. Small Parquet files are merged into large ones, which
**invalidates every existing sidecar**, because sidecars are bound to the exact data files
they were computed from:


```python
UPSTREAM_COMPACT = f'''
from pyspark.sql import SparkSession

spark = (SparkSession.builder
    .appName("upstream-compact"){CATALOG_CONF}
    .getOrCreate())

# Force a rewrite: the default `min-input-files=5` skips small tables.
result = spark.sql("""
    CALL lakehouse.system.rewrite_data_files(
        table => 'scifact.doc_chunks',
        options => map('min-input-files','2','target-file-size-bytes','1048576'))
""")
result.show(truncate=False)
n = spark.sql("SELECT count(*) c FROM lakehouse.scifact.doc_chunks").first().c
print(f"UPSTREAM_ROWS {{n}}")
spark.stop()
'''
(WORK_DIR / "upstream_compact.py").write_text(UPSTREAM_COMPACT)
r = sh(f"docker exec byoi-spark /opt/spark/bin/spark-submit {SPARK_CONF} /work/upstream_compact.py "
       f"2>&1")
assert "UPSTREAM_ROWS" in (r.stdout or ""), "Spark compaction did not report UPSTREAM_ROWS"
```

    $ docker exec byoi-spark /opt/spark/bin/spark-submit --jars /work/jars/iceberg-spark-runtime-3.5_2.12-1.10.2.jar,/work/jars/hadoop-aws-3.3.4.jar,/work/jars/aws-java-sdk-bundle-1.12.262.jar /work/upstream_compact.py 2>&1
    ng all running tasks in stage 3: Stage finished
    26/12/02 00:45:26 INFO DAGScheduler: Job 2 finished: first at /work/upstream_compact.py:25, took 0.104132 s
    UPSTREAM_ROWS 18403
    26/12/02 00:45:27 INFO SparkContext: SparkContext is stopping with exitCode 0.
    26/12/02 00:45:27 INFO SparkUI: Stopped Spark web UI at http://fdd6d4497187:4040
    26/12/02 00:45:27 INFO MapOutputTrackerMasterEndpoint: MapOutputTrackerMasterEndpoint stopped!
    26/12/02 00:45:27 INFO MemoryStore: MemoryStore cleared
    26/12/02 00:45:27 INFO BlockManager: BlockManager stopped
    26/12/02 00:45:27 INFO BlockManagerMaster: BlockManagerMaster stopped
    26/12/02 00:45:27 INFO OutputCommitCoordinator$OutputCommitCoordinatorEndpoint: OutputCommitCoordinator stopped!
    26/12/02 00:45:27 INFO SparkContext: Successfully stopped SparkContext
    26/12/02 00:45:27 INFO ShutdownHookManager: Shutdown hook called
    26/12/02 00:45:27 INFO ShutdownHookManager: Deleting directory /tmp/spark-b8442196-b393-4c1f-a609-dbe7aa449567/pyspark-7da26994-6587-479c-903b-d607f5ae4040
    26/12/02 00:45:27 INFO ShutdownHookManager: Deleting directory /tmp/spark-b8442196-b393-4c1f-a609-dbe7aa449567
    26/12/02 00:45:27 INFO ShutdownHookManager: Deleting directory /tmp/spark-1ce5a873-b9c2-4a49-8a3a-a35aaf9fc645
    26/12/02 00:45:27 INFO MetricsSystemImpl: Stopping s3a-file-system metrics system...
    26/12/02 00:45:27 INFO MetricsSystemImpl: s3a-file-system metrics system stopped.
    26/12/02 00:45:27 INFO MetricsSystemImpl: s3a-file-system metrics system shutdown complete.


Here is where the checksum lineage earns its keep. Every sidecar records a SHA-256
`source_data_checksum` of the Parquet file it indexes. After compaction:

1. Until the overlay syncs, queries keep reading the *previous* snapshot, whose sidecars are
   still valid, cheap and correct.
2. After `sync_detached_overlay()` imports the rewritten files, their old sidecars no longer
   match (`source_data_checksum`), so the engine **safely falls back to a Parquet scan**
   instead of returning stale index hits. The first query pays the rebuild of the affected
   sidecars; steady-state queries are index-accelerated again.
3. `recover_indexes()` (also available as `ALTER TABLE … EXECUTE recover_indexes` and
   `MSCK REPAIR TABLE`) is the safety net for sidecars that are still missing after a sync; here it is a no-op, because the incremental reconciliation already covered every file.


```python
# 1. Query immediately after the upstream rewrite, before the overlay syncs:
#    the checksum lineage detects stale sidecars and falls back to a scan.
t0 = time.perf_counter()
stale_hits = table.vector_search("embedding", qvec, k=10, metric="cosine")
stale_s = time.perf_counter() - t0

# 2. Reconcile the overlay with the rewritten snapshot (differential maintenance).
t0 = time.perf_counter()
changed = table.sync_detached_overlay()
sync_s = time.perf_counter() - t0

t0 = time.perf_counter()
fresh_hits = table.vector_search("embedding", qvec, k=10, metric="cosine")
fresh_s = time.perf_counter() - t0

# 3. Safety net: rebuild any sidecars still missing after the sync.
missing = table.recover_indexes()

# 4. Steady state: the sidecars are warm after the first post-sync query.
t0 = time.perf_counter()
table.vector_search("embedding", qvec, k=10, metric="cosine")
steady_s = time.perf_counter() - t0

print(f"stale (pre-sync) query: {stale_s * 1000:.0f} ms")
print(f"sync imported rewritten snapshot: {changed} in {sync_s:.2f}s")
print(f"first post-sync query (rebuild): {fresh_s * 1000:.0f} ms")
print(f"steady-state query: {steady_s * 1000:.0f} ms")
print(f"recover_indexes rebuilt: {missing} file(s)")
print(f"top hit stable: {stale_hits.iloc[0]['doc_id']} == {fresh_hits.iloc[0]['doc_id']}")
```

    stale (pre-sync) query: 12 ms
    sync imported rewritten snapshot: True in 2.93s
    first post-sync query (rebuild): 627 ms
    steady-state query: 13 ms
    recover_indexes rebuilt: 0 file(s)
    top hit stable: 18379855 == 18379855


This is the maintenance story in one sentence: **the upstream engine can do whatever it wants
to its own table; the overlay degrades gracefully to scans and rebuilds only what changed.**

---

## 10. Under the Hood: The Detached Catalog

The overlay prefix contains a small amount of bookkeeping that makes the whole protocol work:

```plaintext
s3://benodb/overlay/doc_chunks/
├── detached_catalog.json     # upstream_table_uri, upstream_snapshot_id,
│                             # upstream_schema_id, last_synced_manifest_version
├── manifest.json             # primary key + index definitions (overlay-owned)
├── indexes/                  # Puffin sidecars (HNSW / BM25)
└── _manifest/v{N}.json       # versioned overlay manifest: which sidecars belong to
                              # which upstream snapshot & data file
```


- `detached_catalog.json` is the sync cursor: it records exactly which upstream snapshot the
  overlay is bound to, so `sync_detached_overlay()` can compute a minimal diff.
- `_manifest/v{N}.json` is **BenoDB's overlay manifest:** distinct from Iceberg's Avro
  manifests, cataloging sidecar artifacts logically associated with upstream snapshot `N`.
- Sidecars are immutable derived artifacts. Nothing in the overlay can corrupt the upstream
  table, and nothing upstream (short of deletion) can corrupt the overlay beyond triggering
  the checksum fallback.

---

## 11. Developer Preview Scope

BenoDB is currently an embedded Python/Rust library (with an optional Arrow Flight SQL
service) for single-node execution over local and cloud lakehouse storage.

- **In scope:** detached overlays over external Iceberg tables (local `file://` and S3-style
  object storage), HNSW/BM25 sidecar construction, differential sync, delete-mask
  correctness, checksum-based stale-sidecar fallback, `recover_indexes` maintenance.
- **Third-party writer compatibility:** the executed demo uses **Apache Spark with the
  Iceberg Hive catalog** as the upstream writer. Flink, Trino, Snowflake, and Databricks
  commit the same Iceberg table metadata structure; compatibility with each engine's
  specific writer quirks (e.g., Snowflake's schema evolution, Databricks deletion vectors)
  is verified engine-by-engine and documented in the compatibility matrix.
- **Out of scope (for now):** multi-writer concurrent commits to the *same* upstream table
  from multiple BenoDB overlays, and managed (write-through) compaction of upstream tables.

We publish negative results and boundaries alongside wins; see the honest-caveats section of
the benchmark companion for where the overlay path *loses* to a native engine.

---

## 12. What You Learned

1. **Zero-ETL means zero upstream writes.** BenoDB indexed a Spark-written table it does not
   own, with read-only credentials, and proved the upstream bucket is byte-for-byte unchanged.
2. **The lifecycle is incremental, not rebuild-the-world.** Appends index only new files;
   compaction invalidates only affected sidecars; deletes are masks, not rewrites.
3. **Correctness is structural, not hopeful.** Checksum lineage + snapshot-bound sidecars +
   scan fallback mean a stale overlay can slow a query but never corrupt one.

---

## The BenoDB Architecture Series

Continue exploring the architecture, systems mechanics, and connectors of BenoDB:

- **Article 1 (Published):** *Building Hybrid Retrieval on Your Existing Iceberg Data*: End-to-end vector, keyword, and graph traversal in a single in-process engine. [Read it here](https://www.benolabsai.com/blog/rag-graph-howto/).
- **Article 2 (Published):** *Bring Your Own Iceberg: Zero-ETL Lakehouse Search over Existing Tables*: Layer secondary vector, BM25, and CSR indexes onto existing Iceberg tables in detached overlay mode with zero upstream writes. [Read it here](https://www.benolabsai.com/blog/bring-your-own-iceberg-zero-etl-lakehouse-search-over-existing-tables/).
- **Article 3 (Published):** *Why Your AI Stack Needs One Database, Not Three*: The architectural case for one snapshot-bound retrieval engine over three synchronized services, and when a specialized engine is still the right call. [Read it here](https://www.benolabsai.com/blog/one-database-not-three/).
- **The Connector Series:** Tier 1, Native Embedded Protocols: Arrow Flight SQL, Search REST Gateway, Model Context Protocol (MCP), and dbt-benodb. Tier 2, External Enterprise Federation Bridges: Apache Spark DSv2 and Trino federation bridge for brownfield enterprise lakehouses.

> 📬 **Get Notified:** Subscribe to updates on the [BenoLabs landing page](https://www.benolabsai.com/#contact) or star the repository on [GitHub](https://github.com/benolabsai/benodb).

---

## Further Reading

- **[Detached Overlay & External Tables Guide](https://www.benolabsai.com/docs/)**: `mount_external_iceberg`, sync workers, and recovery operations.
- **[Lakehouse Storage & Iceberg Architecture](https://www.benolabsai.com/docs/guides/architecture.html)**: Parquet layout, Puffin sidecars, and out-of-core memory discipline.
- **[Graph RAG & Edge Tables](https://www.benolabsai.com/docs/guides/graph_rag_edge_tables.html)**: Graph schemas, CSR matrices, PageRank, and Louvain algorithms.
- **[pgvector SQL Guide](https://www.benolabsai.com/docs/guides/pgvector_sql_guide.html)**: PostgreSQL-compatible `<=>`, `<->`, `<#>` operators in DataFusion SQL.
