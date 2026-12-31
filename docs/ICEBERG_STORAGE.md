# Apache Iceberg Storage & Zero-Copy Interoperability

BenoDB writes **Apache Iceberg tables stored as Apache Parquet**, defaulting to `format-version = 3` (with full read/write support for existing V2 tables). It implements the bounded V3 subset listed in §4 below; unsupported V3 features (`variant`, `geometry`/`geography`, `unknown` Arrow execution, table encryption, multi-argument partition transforms, and runtime `initial-default`/`write-default` materialization) are documented in [ICEBERG_COMPATIBILITY.md](https://github.com/benolabsai/benodb/blob/main/docs/ICEBERG_COMPATIBILITY.md).

Because the storage format is standard Iceberg Parquet and the secondary index overlays (HNSW, BM25, Roaring Bitmaps) are decoupled into persistent Puffin sidecars, external query engines—such as **Apache Spark, Trino, DuckDB, Polars, and PyIceberg**—can read BenoDB tables directly with **zero copy, zero export, and zero vendor lock-in**.

---

## 1. The Indexed Lakehouse Storage Architecture

In BenoDB, table state is decoupled into three structural layers:

```
                          Iceberg Table Root
                                   │
       ┌───────────────────────────┴───────────────────────────┐
       │                                                       │
1. Authoritative Columnar Data                  2. Advisory Secondary Index Overlays
       │                                                       │
  data/*.parquet                                     metadata/*.puffin
  • Standard ZSTD Parquet                             • Compound Puffin bundles (ADR-001)
  • Explicit field-ids on all columns                 • Roaring Bitmaps (scalar filters)
  • Readable by Spark, Trino, DuckDB                  • HNSW / TurboQuant (TQ8/TQ4) graphs
                                                      • BM25 Okapi term frequencies
                                                               │
                                       3. Snapshot & Catalog Metadata
                                                               │
                                            • metadata/v{N}.metadata.json
                                            • _manifest/snap-*.avro
                                            • _manifest/*-m*.avro (data manifests)
                                            • _manifest/*-d*.avro (delete manifests)
```

### The Zero-Copy Contract
1. **No Data Rewrites for Indexing**: Adding or dropping an index never rewrites the underlying Parquet files. Indexes are advisory mathematical overlays that map queries to row offsets within data files.
2. **The Overlay Invariant**: If an index sidecar is absent, corrupted, or stale, queries safely degrade to Parquet columnar scanning without failing or returning incorrect results.
3. **Full Spec Adherence**: External engines reading via the Iceberg catalog read authoritative data files and ignore advisory Puffin sidecars.

---

## 2. Reading & Writing Iceberg Tables (Python API)

### 2.1 Basic Table Creation and Appends

```python
import pyarrow as pa
import benodb as bdb

# Open or create an Iceberg table on local filesystem or object storage (S3/GCS/Azure)
table = bdb.Table("s3://lakehouse/warehouse/telemetry_events")

# Define an explicit Arrow schema with an embedding column
schema = pa.schema([
    pa.field("id", pa.uint64()),
    pa.field("device_id", pa.string()),
    pa.field("category", pa.string()),
    pa.field("timestamp", pa.timestamp("ns")),
    pa.field("embedding", pa.list_(pa.float32(), 384)),
])

# Write Arrow RecordBatches or Tables
records = pa.Table.from_arrays(
    [
        pa.array([1, 2, 3], type=pa.uint64()),
        pa.array(["dev-01", "dev-02", "dev-03"]),
        pa.array(["edge", "gateway", "edge"]),
        pa.array([1700000000000000000, 1700000001000000000, 1700000002000000000], type=pa.timestamp("ns")),
        pa.FixedSizeListArray.from_arrays(pa.array([0.1] * (3 * 384), type=pa.float32()), 384),
    ],
    schema=schema,
)

table.write(records)
table.commit()
```

---

### 2.2 Physical Layout Control: Sort Orders (V2)

Controlling the physical sort order enables Parquet row-group range pruning, dramatically accelerating scalar filter evaluations.

```python
# Set table sort order applied during writes and compaction
table.replace_sort_order(
    columns=["timestamp", "device_id"],
    ascending=[False, True]  # timestamp DESC, device_id ASC
)

# Convenience alias
table.set_sort_order(["timestamp", "device_id"], [False, True])
```

- **Range Pruning**: External engines and BenoDB evaluate min/max bounds in Parquet file metadata to skip unreferenced row groups.
- **Compression**: Sorted data clusters identical values, maximizing dictionary encoding and ZSTD run-length compression.

---

### 2.3 Partition Spec Evolution (V2)

Evolve table partitioning over time without rewriting historical data:

```python
from benodb import PartitionField

# Initial temporal partitioning
table.update_spec([
    PartitionField(source_ids=[3], name="date", transform="day")
])

# Evolve partition strategy to add region partitioning
table.update_spec([
    PartitionField(source_ids=[3], name="date", transform="day"),
    PartitionField(source_ids=[2], name="category", transform="identity"),
])
```

Supported partition transforms:
- `identity`: Exact value partitioning.
- `year`, `month`, `day`, `hour`: Temporal partitioning on timestamps.
- `bucket(N)`: Consistent hash bucketing into $N$ buckets.
- `truncate(W)`: Truncates string or binary values to length $W$.

---

### 2.4 Column Statistics & NDV (Number of Distinct Values)

BenoDB writes exact column statistics into data manifest files automatically during each commit to accelerate cost-based query planning and row-group pruning:

```python
# Inspect table metrics and index coverage
stats = table.statistics
print(f"Row count: {stats.row_count}")  # logical count: deletes applied
print(f"File count: {stats.file_count}")
print(f"Total size: {stats.total_size_bytes} bytes")
print(f"Index coverage: {stats.index_coverage}")
```

`row_count` is the **logical** row count of the current snapshot: rows hidden by merge-on-read
position deletes, deletion vectors, or equality deletes are excluded, matching what scans and
`SELECT count(*)` return. The physical Parquet row total (`list_data_files()` per-file counts) can
be higher.

Written automatically per field ID in data manifests:
- `null_value_counts`: Null presence per column.
- `lower_bounds` / `upper_bounds`: Min/max values for row-group pruning.
- `distinct_value_counts`: Exact NDV for cost-based join and filter estimation.

#### 2.4.1 Predicate pushdown and EXPLAIN

Scalar predicates are pushed into the scan planner and answered from a column's bitmap/scalar or
inverted Puffin index when one exists:

- Equality (`=`), ranges (`<`, `<=`, `>`, `>=`, `BETWEEN`), and `IN (...)` use the bitmap/scalar
  index. `IS NULL` and `IS NOT NULL` are answered from the same identity-analyzed index by taking
  the complement/union of the non-null postings (a tokenized full-text index falls back to a scan
  because tokenization can drop rows).
- Conjunctions (`AND`) intersect sub-filter bitmaps; a disjunction of ranges on one indexed column
  is pushed down as a union. Other `OR` shapes fall back to residual filtering.
- Equality and `IN` are exact; range/negated predicates may return a superset that is re-filtered
  above the scan. Deletes are subtracted before the candidate bitmap is returned.
- `table.explain(filter)` reports the chosen access path per predicate (`Bitmap Index (Puffin)`,
  `Inverted Index (Parquet)`, `BM25 Inverted Index`, or `Full Scan`), estimated selectivity, and
  any scanned segments the index prunes to zero rows. DataFusion `EXPLAIN` surfaces the same
  partition/statistics pruning breakdown.

---

### 2.5 Row Lineage & V3 Capabilities

BenoDB supports Iceberg V3 metadata primitives:
- `next-row-id`: Monotonically increasing 64-bit row identifier in table metadata.
- `first-row-id` & `added-rows`: Tracked on each snapshot for immutable row lineage.
- `_last_updated_sequence_number`: Tracks which transaction sequence modified each data file.

---

## 3. Zero-Copy External Engine Compatibility

To ensure external readers (Trino, DuckDB, Spark, PyIceberg) load BenoDB tables without modification, the engine strictly enforces Iceberg structural metadata invariants:

| Metadata Component | Requirement for External Readers | Implementation in BenoDB |
| :--- | :--- | :--- |
| `v{N}.metadata.json` | `TableMetadataParser`-compliant JSON | Mandatory kebab-case `schema-id`, non-empty `sort-orders`, and root snapshot IDs. |
| Manifest Lists (`snap-*.avro`) | Absolute URIs & typed Avro entries | Absolute paths to manifests; typed `partitions.element-id` metadata. |
| Data Manifests (`*-m*.avro`) | Field-IDs on every column | Avro user metadata carries `schema`, `partition-spec`, and `format-version`. |
| Parquet Data Files | Column `field_id` metadata | Every Parquet column (including nested elements and vector lists) carries an explicit Iceberg `field_id`. |
| Position Deletes | Reserved delete IDs | `del-pos-*.parquet` files store `file_path` and `pos` naming absolute data-file URIs. |

### Validating with PyIceberg

Verify zero-copy interoperability using `pyiceberg`:

```python
from pyiceberg.catalog import load_catalog

# Point PyIceberg directly at the BenoDB table directory
catalog = load_catalog("default", **{"type": "filesystem"})
iceberg_table = catalog.load_table("s3://lakehouse/warehouse/telemetry_events")

# Read directly into a PyArrow Table via PyIceberg
arrow_data = iceberg_table.scan().to_arrow()
print(f"Successfully loaded {len(arrow_data)} rows via PyIceberg!")
```

---

## 4. Feature Conformance Matrix (Iceberg V2 / V3)

The table below reflects machine-checked verification via `tests/test_iceberg_conformance.rs` and `tests/integration/test_bdb_to_pyiceberg.py` against **PyIceberg 0.12.0** and **PyArrow 25.0.1**:

| Specification Feature | Target Version | Conformance Status | Technical Notes |
| :--- | :---: | :---: | :--- |
| **Table Metadata JSON** (`v{N}.metadata.json`) | V2 | ✅ Conformant | Validated by independent PyIceberg and Trino parser loads. |
| **Manifest List** (`snap-*.avro`) | V2 | ✅ Conformant | All fields carry spec `field-id`s; manifests use absolute URIs. |
| **Data Manifest** (`*-m*.avro`) | V2 | ✅ Conformant | Maps carry `logicalType: map`; arrays carry `element-id`. |
| **Sort Orders** | V2 | ✅ Conformant | Persisted in metadata JSON (`sort-orders`, `default-sort-order-id`). |
| **Partition Spec Evolution** | V2 | ✅ Conformant | Supported via `update_spec`; preserves manifest lists. |
| **Column Statistics (Bounds & Nulls)** | V2 | ⚠️ Partial | `null_value_counts`, `lower_bounds`, and `upper_bounds` per field ID. `column_sizes`, `value_counts`, and `nan_value_counts` are written as `null`. |
| **Nanosecond Timestamps** | V2/V3 | ✅ Conformant | `Timestamp(Nanosecond)` round-trips without precision loss. |
| **Row Lineage** (`next-row-id`) | V3 | ⚠️ Partial (bounded) | Default `format_version = 3`; `next-row-id` in metadata; `first-row-id`/`added-rows` on snapshots; OCC commit-time `first_row_id` on staged writes & `register_parquet_files`; metadata-only `upgrade_format_version(3)`; compaction preserves physical `_row_id`/`_last_updated_sequence_number` when present on all inputs. |
| **Equality / Position Deletes** | V2 | ⚠️ Partial (seq-filtered) | Reads enforce V2 `sequence_number` rules; writes position deletes on V2 and coalesced Puffin DVs on V3. `write_equality_delete` is not wired into write APIs. |
| **Deletion Vectors** | V3 | ✅ Coalesced (format-version 3) | `delete_async`, `delete_by_keys_async`, and MoR `MergePlanner` coalesce prior DVs into one `deletion-vector-v1` Puffin blob per data file per snapshot (fail-closed if unreadable), with `content = 1`, `file_format = "PUFFIN"`, and fields `143–145`. |
| **Compound Puffin Index Blobs** | Spec | ⚠️ Extension | Secondary index overlays (HNSW, BM25, Bitmaps) stored in `.puffin`. Standard readers ignore and fall back to Parquet scans. |
| **Staging & WAL Directories** (`_staging`, `_wal`) | Spec | ⚠️ Extension | Durability artifacts stored alongside table root; ignored by external readers. |

---

## 5. Summary & Related Guides

- **[Catalog Integration Guide](CATALOG_USAGE.md)**: Configuring production catalogs (Apache Polaris, Project Nessie, AWS Glue, Unity).
- **[Concurrency & Durability](CONCURRENCY.md)**: Multi-writer OCC, `_manifest/` commits, and distributed locking.
- **[pgvector SQL Guide](PGVECTOR_SQL_GUIDE.md)**: Querying vector embeddings in Iceberg tables using ANSI SQL and DataFusion.
- **[ADR-001: Tightened Index Overlay Contract](https://www.benolabsai.com/docs/guides/adr_001.html)**: Compound Puffin sidecar architecture.
