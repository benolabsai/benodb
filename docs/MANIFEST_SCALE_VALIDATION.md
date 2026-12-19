# Manifest / metadata scaling validation (#157)

Scale soak for the metadata path of a large table: manifest commit cost, latest
manifest load through the manifest list, and planner pruning (partition /
column-stats pruning over the entry set) — plus **manifest-file pruning** by
the Iceberg partition summaries, which is the spec-defined first line of
defence at multi-TB scale.

The table is partitioned by `year` (identity) with 20 partitions, one commit
per year so each manifest file covers exactly one partition. Entries are
fabricated — `file_path`, `record_count`, `column_stats`, `partition_values`,
no data files — so the soak isolates the metadata costs that surface at
hundreds of thousands of Parquet files / multi-TB.

Harness: `tests/manifest_scale_validation.rs`.

```bash
# local filesystem, 4k entries (default)
cargo test --offline --test manifest_scale_validation -- --nocapture

# object store (RustFS or AWS S3) at the multi-TB entry envelope
AWS_ENDPOINT_URL=http://localhost:9100 \
AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_REGION=us-east-1 \
BDB_SSRF_ALLOW_HOSTS=localhost \
BDB_MANIFEST_SCALE_URI=s3://bucket/scratch/manifest_scale \
BDB_MANIFEST_SCALE_ENTRIES=200000 \
  cargo test --offline --test manifest_scale_validation -- --nocapture
```

`BDB_MANIFEST_SCALE_ENTRIES` sets the number of manifest entries (rounded to a
multiple of 20); `BDB_MANIFEST_SCALE_URI` targets a local tempdir or an
object-store URI (RustFS / AWS S3).

## Results

`year = 2012` keeps 1/20 of the entries (one manifest, `entries / 20` rows).
`full decode` = `load_all_entries` (every manifest decoded); `pruned decode` =
`load_all_entries_pruned` (only manifests whose partition summary can match are
decoded); `prune` = the planner prune on the decoded entries.

| entries | target | commit | `load_latest_full` | full decode | pruned decode | prune | kept |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 000 | local `file://` | 1.0 s | 28 ms | 12 ms | **1 ms** | 0 ms | 200 |
| 40 000 | local `file://` | 8.3 s | 244 ms | 142 ms | **7 ms** | 9 ms | 2 000 |
| 200 000 | local `file://` | 43.0 s | 1 488 ms | 682 ms | **28 ms** | 41 ms | 10 000 |
| 40 000 | **RustFS** (S3 API) | 19.5 s | 240 ms | 141 ms | **7 ms** | 8 ms | 2 000 |
| 200 000 | **RustFS** (S3 API) | 62.7 s | 1 271 ms | 643 ms | **28 ms** | 38 ms | 10 000 |

## Manifest-list pruning (implemented as the #157 follow-up)

This is the standard Iceberg optimisation: a manifest-list entry carries a
`partitions` field summary per partition field (`contains_null`, optional
`contains_nan`, `lower_bound`, `upper_bound`), and readers prune manifest files
from those summaries before decoding any entry.

- **Writer** (`benodb-iceberg`): `write_manifest_chunks` aggregates min/max per
  partition field per manifest chunk; `write_manifest_list` emits the summaries
  in **partition-spec field order** with Iceberg's **single-value binary**
  encoding of the bounds (little-endian for numerics, UTF-8 for strings). The
  append-only path decodes carried-forward summaries so previous manifests keep
  theirs across a rewrite.
- **Reader**: `read_manifest_list` parses the summaries; `load_manifest_list_decoded`
  turns them into typed `ColumnStats` per partition field;
  `ManifestManager::load_all_entries_pruned` skips manifest files whose summary
  cannot match the predicate before reading them, and the table read path
  (`read_expr_stream_async`, filtered vector search) uses it whenever a filter
  predicate is present.
- **Backwards compatible**: manifests without summaries (old / foreign /
  unpartitioned) prune nothing and fall back to the previous behaviour.

Result: at 200k entries the `year = 2012` read decodes **1/20 of the entries
(28 ms vs 643 ms on RustFS, ~23×)**; the remaining entry-level prune is then
over 10k entries (38 ms) instead of 200k. The cost is now proportional to the
matching manifests, not to the table size — which is what keeps query planning
flat as a table grows into multi-TB.

## Coverage and limits

Validated at metadata level: manifest commit, manifest-list load, partition /
column-stats pruning, manifest-file pruning from the Iceberg partition
summaries, 4k–200k entries, local disk and the S3 API (RustFS). Not covered by
this harness (needs real data files, an ops run with the same env): actual
Parquet reads at TB scale, partition-scoped delete-file resolution per segment,
and NDV-driven join planning. Non-partition predicates cannot prune at the
manifest-list level (the list format only carries partition summaries); they
still read all entries and prune by per-entry column stats as before.
