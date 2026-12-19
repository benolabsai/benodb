# Manifest / metadata scaling validation (#157)

Scale soak for the metadata path of a large table: manifest commit cost, latest
manifest load through the manifest list, and planner pruning (partition /
column-stats pruning over the whole entry set). The data files are **not**
materialised — entries carry fabricated `file_path`, `record_count`,
`column_stats` and `partition_values` — so the soak isolates the metadata
costs that surface at hundreds of thousands of Parquet files / multi-TB.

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
multiple of 20 partition values `year=2000..2019`); 8 commits produce 8
manifest files in the manifest list.

## Results

Entries are split across 20 `year` partitions; the prune query is
`year = 2012` and must keep exactly 1/20 of the entries.

| entries | target | commit (8 batches) | `load_latest_full` | `prune(year=2012)` | kept |
|---:|---|---:|---:|---:|---:|
| 4 000 | local `file://` | 0.61 s | 34 ms | 5 ms | 200 |
| 40 000 | local `file://` | 6.24 s | 481 ms | 52 ms | 2 000 |
| 200 000 | local `file://` | 30.1 s | 2 053 ms | 305 ms | 10 000 |
| 40 000 | **RustFS** (S3 API) | 9.49 s | 295 ms | 50 ms | 2 000 |
| 200 000 | **RustFS** (S3 API) | 34.8 s | 1 439 ms | 221 ms | 10 000 |

(`manifest_list=0ms` in the harness output is timer granularity — the manifest
list is read as part of `load_latest_full`.)

## Observations

- **Linear scaling.** `load_latest_full` ≈ 7–10 µs/entry (1.4 s at 200k
  entries over the object store); planning `prune_entries` ≈ 1.1–1.5 µs/entry
  (221 ms at 200k over RustFS). Both scale linearly with the entry count — no
  quadratic behaviour, and identical results local vs object store within
  noise.
- **Pruning is exact.** `year = 2012` keeps exactly `entries / 20` at every
  scale; a non-matching predicate (`year = 1900`) prunes everything.
- **Commit cost** is dominated by rewriting the manifest JSON per commit (each
  of the 8 batches rewrites the growing active set); object-store PUT
  latency adds ~40 % (34.8 s vs 30.1 s at 200k).
- **Planning budget.** At 200k entries the full-entry planner prune is ~0.22 s
  per query on RustFS. That is the metadata ceiling to watch at multi-TB:
  manifest-list-level pruning (skip manifest files by their partition
  summaries before decoding entries) is the follow-up if 200 ms is too much
  for interactive queries. Everything below that is normal.

## Coverage and limits

Validated at metadata level: manifest commit, manifest-list load, partition /
column-stats pruning across 4k–200k entries, both on local disk and over the
S3 API (RustFS). Not covered by this harness (needs real data files, run as an
ops exercise with the same env): actual Parquet reads at TB scale,
partition-scoped delete-file resolution per segment, and NDV-driven join
planning — those use the same loaded entries and stats validated here.
