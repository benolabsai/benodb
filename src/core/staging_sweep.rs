// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Deterministic cleanup of scratch staging directories left behind by an
//! interrupted segment build or compaction (embedded readiness gap 3).
//!
//! Segment writers stage index artifacts under
//! `<temp>/benodb_staging/<uuid>` and compaction stages rewritten segments
//! under `<temp>/benodb_compact_<uuid>`. Both are deleted on the success path,
//! but a `SIGKILL`, an OOM kill, or a panic between staging and upload leaves
//! the directory behind, and at 100M scale each one can hold tens of GB.
//!
//! [`sweep_stale_staging_dirs`] removes those directories once per process,
//! on the first table open, when their modification time is older than the
//! staleness threshold. The threshold (six hours, matching the cluster-build
//! spill sweep) exists because a live build in another process can legitimately
//! keep a staging directory for hours; age, not liveness, is the signal.
//!
//! Two classes of scratch directory are deliberately out of scope:
//!
//! * `<temp>/benodb_wal_staging/<uri>` holds the durable WAL mirror for remote
//!   tables. Deleting it would discard acknowledged writes, so it is never
//!   swept here; recovery owns that directory.
//! * `<temp>/bdb-cluster-*` build spill directories are swept by
//!   `sweep_stale_spill_dirs` in the cluster index at build time.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

/// Directories younger than this are presumed live and left alone. A 100M
/// cluster build can run for hours, so the threshold must comfortably exceed
/// the longest legitimate staging lifetime.
const STALE_AFTER: Duration = Duration::from_secs(6 * 3600);

static SWEPT: AtomicBool = AtomicBool::new(false);

/// Remove stale `benodb_staging/*` and `benodb_compact_*` scratch directories
/// from the process temp directory.
///
/// Runs at most once per process (subsequent calls return immediately). Errors
/// are swallowed: a sweep failure must never block a table open, and the next
/// process start retries.
pub fn sweep_stale_staging_dirs() {
    if SWEPT.swap(true, Ordering::Relaxed) {
        return;
    }
    sweep_staging_root(&std::env::temp_dir());
}

/// Sweep one root directory. Split from the entry point so tests can drive the
/// same logic against an isolated tempdir.
fn sweep_staging_root(root: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let is_staging = name == "benodb_staging" || name.starts_with("benodb_compact_");
        if !is_staging {
            continue;
        }
        // `benodb_staging` holds one directory per in-flight segment build, so
        // its own mtime moves constantly; age-check the children instead.
        if name == "benodb_staging" {
            sweep_staging_children(&entry.path(), now);
        } else if older_than(&entry.path(), now, STALE_AFTER) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

fn sweep_staging_children(staging_root: &std::path::Path, now: SystemTime) {
    let Ok(children) = std::fs::read_dir(staging_root) else {
        return;
    };
    for child in children.flatten() {
        if older_than(&child.path(), now, STALE_AFTER) {
            let _ = std::fs::remove_dir_all(child.path());
        }
    }
}

fn older_than(path: &std::path::Path, now: SystemTime, max_age: Duration) -> bool {
    path.metadata()
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|m| now.duration_since(m).ok())
        .map(|age| age > max_age)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_removes_only_stale_scratch_directories() {
        let temp = tempfile::tempdir().unwrap();
        let old_staging = temp.path().join("benodb_staging");
        let old_child = old_staging.join("11111111-1111-1111-1111-111111111111");
        let live_child = old_staging.join("22222222-2222-2222-2222-222222222222");
        let old_compact = temp
            .path()
            .join("benodb_compact_33333333-3333-3333-3333-333333333333");
        let wal_staging = temp.path().join("benodb_wal_staging");
        for dir in [&old_child, &live_child, &old_compact, &wal_staging] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(old_child.join("seg.parquet"), b"stale").unwrap();
        std::fs::write(live_child.join("seg.parquet"), b"live").unwrap();
        std::fs::write(wal_staging.join("log_1.arrow"), b"durable wal").unwrap();

        // Backdate the stale artifacts past the threshold.
        let stale = std::fs::FileTimes::new()
            .set_modified(SystemTime::now() - Duration::from_secs(7 * 3600));
        for path in [&old_child, &old_compact] {
            std::fs::set_times(path, stale).unwrap();
        }

        sweep_staging_root(temp.path());

        assert!(!old_child.exists(), "stale staging child must be removed");
        assert!(live_child.exists(), "fresh staging child must be preserved");
        assert!(
            !old_compact.exists(),
            "stale compaction scratch must be removed"
        );
        assert!(
            wal_staging.exists() && wal_staging.join("log_1.arrow").exists(),
            "the durable WAL staging directory must never be swept"
        );
    }
}
