# Semver and API Stability Policy

BenoDB is an embedded library. Host applications tie the library upgrade into
their own release and rollback cycles, so the upgrade decision needs to know
exactly what can break. This document states the policy that governs the
public Rust and Python APIs, what is already stable, and what remains free to
change before `1.0`.

## Versioning scheme

The crate follows Semantic Versioning: `MAJOR.MINOR.PATCH`.

- **MAJOR** changes break a documented guarantee: a public API signature, a
  serialized format a documented reader depends on, or a documented default.
- **MINOR** changes add capability without breaking a documented guarantee.
  Deprecations land in a MINOR release with a replacement named.
- **PATCH** changes fix defects with no API or format change.

The single source of truth for the version is `[workspace.package].version`
in `Cargo.toml`; `scripts/pre_release_check.sh` asserts every connector,
crate, and Python package metadata agrees with it.

## What is stable now

These surfaces are governed by the policy above as of the current release:

- **Rust `Table` lifecycle API**: `Table::new_async`, `write_async`,
  `commit_async`, `read_async`, `execute_sql`, `shutdown_async`, the builder
  (`TableBuilder`), and the maintenance methods (`compact`,
  `rewrite_data_files_async`, `vacuum_async`, `remove_orphan_files_async`,
  `recover_indexes_async`). Signatures change only in a MAJOR release.
- **Python bindings**: `benodb.Table`, `benodb.Session`, and the methods those
  two types expose. The Python package version tracks the workspace version.
- **On-disk engine formats**: the manifest JSON layout, the WAL Arrow IPC
  record framing, and the Iceberg metadata BenoDB writes. A reader from an
  older minor version must be able to open a table written by a newer minor
  version (forward compatibility within the same major).
- **Sidecar negotiation**: `IndexFile.format_version` values 1 and 2 are
  decoded; anything higher is rejected and the query falls back to a Parquet
  scan (see `is_index_valid` in `src/lib.rs` and the test
  `unknown_sidecar_format_version_falls_back_to_scan`). A future MAJOR that
  introduces version 3 ships the decoder and the fallback together, so an
  old binary against new sidecars degrades in speed, never in correctness.

## What may change before `1.0`

The current release line is **Beta (`v0.21.0 Beta`)**. These surfaces are
explicitly not frozen before `1.0`:

- **Configuration surface**: `BDB_*` environment variable names, defaults,
  and the set of recognized keys. A knob may be renamed or re-scoped in a
  MINOR release; the release notes list every rename.
- **Telemetry**: metric and span names (`bdb_*`), label sets, and histogram
  buckets. Dashboards built on them should pin the minor version.
- **Index algorithm identifiers** beyond the documented ones (`hnsw`, `tq4`,
  `tq8`, `pq`, `bm25`): experimental algorithms may appear and disappear.
- **The `graph_v2` CSR layout and Puffin blob property keys** beyond the
  version negotiation contract above.
- **Anything under `benodb::core` not named in the stable list.** The `core`
  module is public for advanced integrations, but only the named surface
  carries the semver guarantee.

## Deprecation mechanics

A deprecated API keeps working for at least one full MINOR release, emits a
compiler warning (`#[deprecated]`) or a Python `DeprecationWarning`, and its
replacement is named in the deprecation note and in `CHANGELOG.md`. Removal
happens in the next MAJOR, or in a MINOR after two releases if the API was
introduced and deprecated within the same preview line.

## Rollback

Because sidecar and manifest formats are forward compatible within a major,
the supported rollback path is: stop writes, let in-flight commits drain
(`wait_for_background_tasks_async`), then downgrade the library. The older
binary reads the newer manifests and ignores sidecar layouts it does not
recognize, falling back to scans. Rolling back across a MAJOR boundary is not
supported; the release notes call out any release that moved the boundary.
