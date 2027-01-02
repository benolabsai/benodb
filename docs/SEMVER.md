# Semver and API Stability Policy

BenoDB is an embedded library. Host applications tie the library upgrade into
their own release and rollback cycles, so the upgrade decision needs to know
exactly what can break. This document states the policy that governs the
public Rust and Python APIs, what is already stable, and what remains free to
change before `1.0`.

## Versioning scheme

The crate follows Semantic Versioning 2.0.0: `MAJOR.MINOR.PATCH`.

### Before `1.0` (`0.Y.Z`)

SemVer 2.0.0 declares `0.y.z` as initial development, where anything may change
at any time, and Cargo's caret rule treats `0.Y` as the compatibility boundary
(`^0.21` accepts `0.21.1`, but not `0.22.0`). So while the major is 0:

- **Y (minor) is the breaking digit.** Any change that breaks a documented
  guarantee — a public API signature, a serialized format a documented reader
  depends on, or a documented default — bumps `0.Y` and resets `Z` to 0.
- **Z (patch) is the compatible digit.** Backwards-compatible changes land
  here: defect fixes, new public functions/methods/optional parameters,
  additive configuration keys, and compatible evolution of on-disk index
  layouts (for example a sidecar gaining a row-group layout or an extra
  column while older readers still decode it and newer readers still decode
  the old layout).

### From `1.0` onwards

- **MAJOR** changes break a documented guarantee: a public API signature, a
  serialized format a documented reader depends on, or a documented default.
- **MINOR** changes add capability in a backwards-compatible way — including
  adding public functions, methods, or optional parameters. Deprecations land
  in a MINOR release with a replacement named.
- **PATCH** changes are backwards-compatible bug fixes that do not alter or
  expand the public API surface.

The single source of truth for the version is `[workspace.package].version`
in `Cargo.toml`; `scripts/pre_release_check.sh` asserts every connector,
crate, and Python package metadata agrees with it.

## What is stable now

These surfaces are governed by the policy above as of the current release:

- **Rust `Table` lifecycle API**: `Table::new_async`, `write_async`,
  `commit_async`, `read_async`, `execute_sql`, `shutdown_async`, the builder
  (`TableBuilder`), and the maintenance methods (`compact`,
  `rewrite_data_files_async`, `vacuum_async`, `remove_orphan_files_async`,
  `recover_indexes_async`). Signatures change only in a breaking release
  (`0.Y` before `1.0`, `MAJOR` afterwards).
- **Python bindings**: `benodb.Table`, `benodb.Session`, and the methods those
  two types expose. The Python package version tracks the workspace version.
- **On-disk engine formats**: the manifest JSON layout, the WAL Arrow IPC
  record framing, and the Iceberg metadata BenoDB writes. A reader from an
  older compatible version must be able to open a table written by a newer
  one (forward compatibility within the same compatibility boundary: the
  same `0.Y` line before `1.0`, the same `MAJOR` afterwards).
- **Sidecar negotiation**: `IndexFile.format_version` values 1 and 2 are
  decoded; anything higher is rejected and the query falls back to a Parquet
  scan (see `is_index_valid` in `src/lib.rs` and the test
  `unknown_sidecar_format_version_falls_back_to_scan`). A future MAJOR that
  introduces version 3 ships the decoder and the fallback together, so an
  old binary against new sidecars degrades in speed, never in correctness.
  Evolution of an existing sidecar version that stays readable in both
  directions (a new row-group layout, an added column) does not bump
  `format_version` and may ship in a patch release.

## What may change before `1.0`

The current release line is **Beta (`v0.21.0 Beta`)**. These surfaces are
explicitly not frozen before `1.0`:

- **Configuration surface**: `BDB_*` environment variable names, defaults,
  and the set of recognized keys. A knob may be renamed or re-scoped in a
  breaking release; the release notes list every rename.
- **Telemetry**: metric and span names (`bdb_*`), label sets, and histogram
  buckets. Dashboards built on them should pin the compatibility line
  (`0.Y` before `1.0`, `MAJOR` afterwards).
- **Index algorithm identifiers** beyond the documented ones (`hnsw`, `tq4`,
  `tq8`, `pq`, `bm25`): experimental algorithms may appear and disappear.
- **The `graph_v2` CSR layout and Puffin blob property keys** beyond the
  version negotiation contract above.
- **Anything under `benodb::core` not named in the stable list.** The `core`
  module is public for advanced integrations, but only the named surface
  carries the semver guarantee.

## Deprecation mechanics

A deprecated API keeps working for at least one full compatible release, emits a
compiler warning (`#[deprecated]`) or a Python `DeprecationWarning`, and its
replacement is named in the deprecation note and in `CHANGELOG.md`. Removal
happens in the next breaking release (`0.Y` before `1.0`, `MAJOR` afterwards),
or after two compatible releases if the API was introduced and deprecated
within the same preview line.

## Rollback

Because sidecar and manifest formats are forward compatible within a
compatibility boundary (`0.Y` before `1.0`, `MAJOR` afterwards), the supported
rollback path is: stop writes, let in-flight commits drain
(`wait_for_background_tasks_async`), then downgrade the library. The older
binary reads the newer manifests and ignores sidecar layouts it does not
recognize, falling back to scans. Rolling back across a breaking boundary
(`0.Y` before `1.0`, `MAJOR` afterwards) is not supported; the release notes
call out any release that moved the boundary.
