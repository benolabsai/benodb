# Iceberg Compatibility Matrix

> **Authoritative Guide:** For the unified guide to Apache Iceberg storage, Python APIs, and zero-copy external engine reads, see [Apache Iceberg Storage & Zero-Copy Interoperability](ICEBERG_STORAGE.md).

This document records which Iceberg V2/V3 features BenoDB writes and reads
conformantly, how that is validated, and the known deviations. It is the
"published compatibility matrix" deliverable of WS4 in
`plans/production_readiness_plan.md`.

## How this is validated

Independently of BenoDB's own reader, tables are validated with
**PyIceberg** (an independent Apache Iceberg implementation) and against the
Iceberg spec's structural requirements.

| Layer | Test | What it proves |
|-------|------|----------------|
| Structural (Rust) | `tests/test_iceberg_conformance.rs` | The metadata JSON, manifest-list Avro, and data-manifest Avro carry the spec-required fields, field-ids, and types. |
| Independent reader (Python) | `tests/integration/test_bdb_to_pyiceberg.py` | PyIceberg loads a BenoDB table and reads its data (schema + values) correctly. |
| Reverse direction (Python) | `tests/integration/test_pyiceberg_compat.py` | BenoDB reads a PyIceberg-written table. |

Run the Python interop tests with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/integration/test_bdb_to_pyiceberg.py -v
```

Validated against **pyiceberg 0.12.0** / **pyarrow 25.0.1**.

## Feature matrix

| Feature | V2/V3 | Status | Notes |
|---------|-------|--------|-------|
| Table metadata JSON (`v{N}.metadata.json`) | V2 | ✅ Conformant | All required fields present; validated by PyIceberg load. |
| Manifest list (`snap-*.avro`) | V2 | ✅ Conformant | All fields carry spec `field-id`s; `manifest_path` and `partitions.element-id` present. |
| Data manifest (`*-m*.avro`) | V2 | ✅ Conformant | `field-id`s on every field; maps annotated `logicalType: map`; arrays carry `element-id`. |
| Absolute artifact paths | V2 | ✅ Conformant | Snapshot `manifest-list`, manifest-list `manifest_path`, and data-manifest `file_path` are absolute URIs (required by external readers). |
| Snapshot log / metadata log | V2 | ✅ Conformant | `snapshot-log` populated; `metadata-log` present. `vacuum` expires snapshots outside the retention window, trims `snapshot-log`/`metadata-log`, and reclaims old `metadata/v{N}.metadata.json` files. |
| Manifest entry lineage (`status`, `snapshot-id`, `sequence-number`) | V2 | ✅ Conformant | Entries carried over a manifest rewrite stay `EXISTING` (0) with the snapshot and sequence numbers that added them; new files are `ADDED` (1) stamped with the adding snapshot (`tests/test_manifest_entry_lineage.rs`). |
| Sort orders | V2 | ✅ Conformant | Persisted in metadata JSON (`sort-orders`, `default-sort-order-id`). |
| Partition specs / evolution | V2 | ✅ Conformant | `partition-specs`, `default-spec-id`; evolution preserves the manifest list (see §2.4 in the plan). |
| Column statistics (bounds & nulls) | V2 | ⚠️ Partial | `null_value_counts`, `lower_bounds`, and `upper_bounds` are written per field id in `write_manifest_chunks` and `write_manifest_file`. `column_sizes`, `value_counts`, and `nan_value_counts` are currently written as `null`. `split_offsets`, `key_metadata`, and `sort_order_id` are omitted from manifest entries. |
| Nanosecond timestamps | V2/V3 | ✅ Conformant | `Timestamp(Nanosecond)` round-trips without precision loss. |
| Manifest entry `DELETED` deltas (`status = 2`) | V2 | ❌ Not emitted | Removed/compacted files are omitted from rewritten manifests rather than marked `DELETED` (affects incremental CDC snapshot readers). |
| Partition transforms | V2 | ⚠️ Partial (fixed) | `identity`, `bucket(N)`, `truncate(W)`, `year`, `month`, `day`, `hour`, and `void`. UTF-8 truncation uses Unicode code points, integer/decimal truncation and pre-1970 temporal transforms use floor semantics, zero widths/counts return `null` instead of dividing by zero, and unsupported `bucket` types return `null` instead of bucket `0`. |
| `uuid` column type | V2/V3 | ✅ Fixed | Maps to `FixedSizeBinary(16)` (matching Iceberg Parquet encoding) rather than `Utf8`. |
| Row lineage (`_row_id`, `_last_updated_sequence_number`) | V3 | ⚠️ Partial (bounded) | `next-row-id` in metadata; `first-row-id`/`added-rows` on snapshots; new tables default to `format_version = 3`; staged writes and `register_parquet_files` assign contiguous `first_row_id` ranges at commit time under OCC; compaction preserves physical `_row_id` and `_last_updated_sequence_number` when present on all bin inputs; `Table::upgrade_format_version(3)` upgrades V2 tables in place (metadata-only). Implicit-lineage compaction after row deletion still logs a warning and leaves lineage metadata-only. |
| Equality / position deletes | V2 | ⚠️ Partial (seq-filtered) | Reads enforce V2 `sequence_number` ordering (`data_seq < del_seq` for equality deletes, `data_seq <= del_seq` for position deletes / DVs). BenoDB writes position deletes on V2 and coalesced Puffin DVs on V3; `write_equality_delete` exists in `benodb-iceberg` but is not wired into write APIs. |
| Deletion vectors | V3 | ✅ Coalesced (format-version 3) | `Table::delete_async`, `Table::delete_by_keys_async`, and MoR `MergePlanner` coalesce prior DVs for each data file into a single `deletion-vector-v1` Puffin blob (`del-dv-<uuid>.puffin`, footer `referenced-data-file` / `cardinality`), and manifest commits enforce at most one live DV per data file per snapshot. `content = 1` (`POSITION_DELETES`), `file_format = "PUFFIN"`, fields `143–145`. Verified against `apache/iceberg-rust` 0.11 in [`tests/iceberg_rust_oracle`](https://github.com/benolabsai/benodb/blob/main/tests/iceberg_rust_oracle/README.md) and [`tests/test_iceberg_v3_conformance.rs`](https://github.com/benolabsai/benodb/blob/main/tests/test_iceberg_v3_conformance.rs). |
| Default values (`initial-default` / `write-default`) | V3 | ⚠️ Metadata only | Parsed and serialized in Iceberg schema JSON, but not yet materialized during Parquet scans or writes. |
| `variant`, `geometry` / `geography`, `unknown` execution, encryption, multi-arg transforms | V3 | ❌ Not implemented | Deferred outside the bounded V3 subset. |
| Puffin index blobs | — | ⚠️ Extension | BenoDB overlay indexes (HNSW/TQ/PQ/BM25/bitmap) ride in Puffin; standard readers ignore them and fall back to full scans. |
| `_staging`, `_wal` directories | — | ⚠️ Extension | BenoDB durability artifacts; standard readers ignore them. |

Legend: ✅ implemented and machine-checked · ⚠️ partial or documented extension · ❌ not implemented.

## Known deviations from the Iceberg spec

1. **BenoDB overlay indexes (Puffin).** Index blobs are an extension. A
   standard Iceberg reader sees the data files and returns correct results via a
   full scan; only BenoDB uses the overlay indexes.
2. **`_staging/` and `_wal/` directories** live beside the table. They are
   ignored by standard readers and excluded from orphan cleanup.
3. **pgvector-style vector types** (`FixedSizeList<Float32>` etc.) are stored as
   standard Iceberg `list<float>` columns. The fixed length rides on a
   `benodb-fixed-size` attribute of the `list` type object: standard readers
   ignore the attribute and read the column as `list<float>`, while BenoDB
   restores `FixedSizeList<float, N>`. Vector distance operators are
   BenoDB SQL extensions (see the README's pgvector notes).

## Bugs found and fixed by this validation

Validating with an independent reader surfaced four conformance bugs that
BenoDB's own round-trip tests did not catch:

1. **Relative `manifest-list` path** — external readers resolve it against the
   process CWD, not the table location. Now written absolute.
2. **Relative `manifest_path` in the manifest list** — same class; now absolute.
3. **Relative `file_path` in the data manifest** — now absolute on write and
   relativized back on read (so internal path handling is unchanged).
4. **Avro schemas missing Iceberg metadata** — added `field-id` on every field,
   `logicalType: map` on map arrays, and `element-id` on list arrays.

See `plans/production_readiness_plan.md` §2.5 for details.
