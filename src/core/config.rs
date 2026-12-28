// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Process configuration resolution for the hot path environment keys.
//!
//! Environment variables remain the operator facing contract: the names,
//! defaults, and precedence below match the point of use reads they replace,
//! variable by variable. Two things change, both internal to the crate:
//!
//! 1. Parsing lives in pure functions taking `Option<&str>`, so unit tests
//!    assert the fallback ladder without mutating process global state.
//! 2. Each value resolves once per process through `OnceLock` and is reused.
//!    A running process no longer picks up mid flight environment changes for
//!    these keys; set them before process start, as with every other server
//!    database. The per call reads these replace were re parsing (and, for a
//!    malformed `BDB_DISK_CACHE_GB`, re warning) on every cache charge,
//!    session build, or search.
//!
//! Deliberately not here yet: the remaining `BDB_*` keys that are read at
//! startup or at low frequency. They migrate to this module as their call
//! sites need the same treatment.

use std::sync::OnceLock;

const GIB: u64 = 1024 * 1024 * 1024;

/// Default on-disk budget for the secondary disk cache when `BDB_DISK_CACHE_GB`
/// is unset (`0` disables the disk cache).
pub const DEFAULT_DISK_CACHE_BUDGET_GB: u64 = 16;

// ---------------------------------------------------------------------------
// BDB_DISK_CACHE_GB  (consumed by core::cache)
// ---------------------------------------------------------------------------

/// Pure parser for `BDB_DISK_CACHE_GB`. `Ok(bytes)` on a valid value
/// (saturating at `u64::MAX`), `Err(Some(raw))` when set but not a number so
/// the caller can warn, `Err(None)` when unset.
fn parse_disk_cache_budget_bytes(raw: Option<&str>) -> Result<u64, Option<String>> {
    match raw {
        None => Ok(DEFAULT_DISK_CACHE_BUDGET_GB * GIB),
        Some(v) => v
            .trim()
            .parse::<u64>()
            .map(|gb| gb.saturating_mul(GIB))
            .map_err(|_| Some(v.to_string())),
    }
}

/// On-disk budget for the secondary [`DiskCache`], from `BDB_DISK_CACHE_GB`
/// (default 16 GiB). Resolved once per process.
///
/// [`DiskCache`]: crate::core::cache::DiskCache
pub(crate) fn disk_cache_budget_bytes() -> u64 {
    static CACHED: OnceLock<u64> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let raw = std::env::var("BDB_DISK_CACHE_GB").ok();
        match parse_disk_cache_budget_bytes(raw.as_deref()) {
            Ok(bytes) => bytes,
            Err(Some(bad)) => {
                tracing::warn!(
                    value = %bad,
                    "BDB_DISK_CACHE_GB is not a number; using the default budget"
                );
                DEFAULT_DISK_CACHE_BUDGET_GB * GIB
            }
            Err(None) => DEFAULT_DISK_CACHE_BUDGET_GB * GIB,
        }
    })
}

/// Whether the secondary disk cache is enabled (`BDB_DISK_CACHE_GB > 0`).
/// Resolved once per process.
pub(crate) fn disk_cache_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| disk_cache_budget_bytes() > 0)
}

// ---------------------------------------------------------------------------
// DataFusion target partitions (derived from detected CPU parallelism)
// ---------------------------------------------------------------------------

/// Effective DataFusion `target_partitions`: the CPU budget visible to the
/// process (respects cgroup limits via `std::thread::available_parallelism`).
pub(crate) fn target_partitions() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
    })
}

// ---------------------------------------------------------------------------
// BDB_VACUUM_MIN_FILE_AGE_SECS  (consumed by the manifest vacuum)
// ---------------------------------------------------------------------------

/// Pure parser for `BDB_VACUUM_MIN_FILE_AGE_SECS`. A missing, non numeric, or
/// negative value falls back to the 60 second default; `0` is meaningful (it
/// disables the grace period) and is preserved.
fn parse_vacuum_min_file_age_secs(raw: Option<&str>) -> i64 {
    raw.and_then(|v| v.parse::<i64>().ok())
        .filter(|v| *v >= 0)
        .unwrap_or(60)
}

/// Minimum age (seconds) before vacuum will delete an unreferenced file.
///
/// This is the safety margin that closes the GC-vs-writer race: a file uploaded
/// by a concurrent writer is young, so it is never reaped before the writer's
/// commit becomes visible. Override with `BDB_VACUUM_MIN_FILE_AGE_SECS`
/// (default 60s; `0` disables the grace period). Resolved once per process.
pub(crate) fn vacuum_min_file_age_secs() -> i64 {
    static CACHED: OnceLock<i64> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_vacuum_min_file_age_secs(
            std::env::var("BDB_VACUUM_MIN_FILE_AGE_SECS")
                .ok()
                .as_deref(),
        )
    })
}

// ---------------------------------------------------------------------------
// Internal commit / back-pressure constants
// ---------------------------------------------------------------------------

/// Maximum number of manifest files the append-only fast path will accumulate
/// before consolidating with a full rewrite.
pub(crate) fn manifest_max_files_before_consolidation() -> usize {
    32
}

/// Fail-open grace (seconds) for ingest back-pressure.
pub(crate) fn ingest_backpressure_grace_secs() -> f64 {
    60.0
}

// ---------------------------------------------------------------------------
// BDB_AUTO_CLUSTER_INDEX  (consumed by core::table)
// ---------------------------------------------------------------------------

/// Pure parser for the `BDB_AUTO_CLUSTER_INDEX` opt-in switch:
/// "1"/"on"/"true"/"yes" enables automatic table-level cluster index builds.
/// Defaults to **off** so bulk ingest commits never trigger unexpected rebuilds.
fn parse_auto_cluster_enabled(raw: Option<&str>) -> bool {
    raw.map(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
    .unwrap_or(false)
}

/// Whether a vector-indexed table above the row threshold builds the
/// table-level cluster index automatically on commit
/// (docs/ARCHITECTURE.md, "Table-Level Cluster Indexing"). Default **off**
/// (opt-in); set `BDB_AUTO_CLUSTER_INDEX=1` to enable. Resolved once per process.
pub(crate) fn auto_cluster_index_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_auto_cluster_enabled(std::env::var("BDB_AUTO_CLUSTER_INDEX").ok().as_deref())
    })
}

/// Default row threshold at which automatic cluster index builds kick in.
pub(crate) const DEFAULT_AUTO_CLUSTER_MIN_ROWS: u64 = 250_000;

// ---------------------------------------------------------------------------
// BDB_MAX_INGEST_RAM_GB  (consumed by core::memory & core::table::builder)
// ---------------------------------------------------------------------------

/// Pure parser for the `BDB_MAX_INGEST_RAM_GB` override. `None` when
/// unset, non numeric, or non positive.
fn parse_ingest_memory_budget_gb(raw: Option<&str>) -> Option<f64> {
    raw.and_then(|s| s.parse::<f64>().ok()).filter(|g| *g > 0.0)
}

/// Single ingest memory budget override in GiB (`BDB_MAX_INGEST_RAM_GB`), or
/// `None` when unset or invalid, in which case callers apply their derived
/// default. Resolved once per process.
pub(crate) fn ingest_memory_budget_gb_override() -> Option<f64> {
    static CACHED: OnceLock<Option<f64>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_ingest_memory_budget_gb(std::env::var("BDB_MAX_INGEST_RAM_GB").ok().as_deref())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_cache_budget_falls_back_to_default_when_unset() {
        assert_eq!(parse_disk_cache_budget_bytes(None), Ok(16 * GIB));
    }

    #[test]
    fn disk_cache_budget_parses_trims_and_saturates() {
        assert_eq!(parse_disk_cache_budget_bytes(Some(" 32 ")), Ok(32 * GIB));
        assert_eq!(parse_disk_cache_budget_bytes(Some("0")), Ok(0));
        // 2^34 GiB * 2^30 = 2^64 exactly, so saturating_mul pins at u64::MAX.
        assert_eq!(
            parse_disk_cache_budget_bytes(Some("17179869184")),
            Ok(u64::MAX)
        );
        assert_eq!(
            parse_disk_cache_budget_bytes(Some("notanumber")),
            Err(Some("notanumber".to_string()))
        );
        assert_eq!(
            parse_disk_cache_budget_bytes(Some("99999999999999999999")),
            Err(Some("99999999999999999999".to_string()))
        );
    }

    #[test]
    fn vacuum_age_accepts_zero_and_rejects_negative() {
        assert_eq!(parse_vacuum_min_file_age_secs(Some("0")), 0);
        assert_eq!(parse_vacuum_min_file_age_secs(Some("120")), 120);
        assert_eq!(parse_vacuum_min_file_age_secs(Some("-1")), 60);
        assert_eq!(parse_vacuum_min_file_age_secs(Some("bad")), 60);
        assert_eq!(parse_vacuum_min_file_age_secs(None), 60);
    }

    #[test]
    fn ingest_budget_override_requires_positive() {
        assert_eq!(parse_ingest_memory_budget_gb(Some("4.5")), Some(4.5));
        assert_eq!(parse_ingest_memory_budget_gb(Some("0")), None);
        assert_eq!(parse_ingest_memory_budget_gb(Some("-1")), None);
        assert_eq!(parse_ingest_memory_budget_gb(Some("bad")), None);
        assert_eq!(parse_ingest_memory_budget_gb(None), None);
    }

    #[test]
    fn auto_cluster_index_switches() {
        assert!(!parse_auto_cluster_enabled(None));
        assert!(!parse_auto_cluster_enabled(Some("0")));
        assert!(!parse_auto_cluster_enabled(Some("off")));
        assert!(!parse_auto_cluster_enabled(Some(" FALSE ")));
        assert!(parse_auto_cluster_enabled(Some("1")));
        assert!(parse_auto_cluster_enabled(Some("on")));
        assert!(parse_auto_cluster_enabled(Some(" TRUE ")));
        assert!(parse_auto_cluster_enabled(Some("yes")));
    }
}
