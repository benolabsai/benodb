// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Manifest / metadata scaling soak (#157).
//!
//! Fabricates a large table manifest — manifest entries with column stats and
//! partition values, no data files — and measures the metadata-path costs that
//! surface at multi-TB scale:
//!
//! * commit cost as the manifest grows,
//! * loading the latest manifest through the manifest list,
//! * planner pruning (partition / stats pruning returns only the matching
//!   entries),
//! * per-query planning time over the whole entry set.
//!
//! Scale is controlled by `BDB_MANIFEST_SCALE_ENTRIES` (default 4 000; run with
//! 200 000+ for the multi-TB envelope — see `docs/MANIFEST_SCALE_VALIDATION.md`).

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::manifest::{
    ColumnStats, ManifestEntry, ManifestManager, ManifestValue, PartitionField, PartitionSpec,
};
use benodb::core::planner::{FilterExpr, QueryPlanner};
use benodb::core::table::Table;
use tempfile::tempdir;

const YEARS: i64 = 20;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("year", DataType::Int64, false),
    ]))
}

fn entry(year: i64, i: i64) -> ManifestEntry {
    let mut partition_values = std::collections::HashMap::new();
    partition_values.insert("year".to_string(), serde_json::json!(year));
    let mut column_stats = std::collections::HashMap::new();
    column_stats.insert(
        "id".to_string(),
        ColumnStats {
            min: Some(ManifestValue::Int64(i)),
            max: Some(ManifestValue::Int64(i)),
            null_count: 0,
            distinct_count: Some(1),
            vector_stats: None,
        },
    );
    column_stats.insert(
        "year".to_string(),
        ColumnStats {
            min: Some(ManifestValue::Int64(year)),
            max: Some(ManifestValue::Int64(year)),
            null_count: 0,
            distinct_count: Some(1),
            vector_stats: None,
        },
    );
    ManifestEntry {
        file_path: format!("year={year}/seg_{i:08}.parquet"),
        file_size_bytes: 1024,
        record_count: 1000,
        column_stats,
        partition_values,
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manifest_metadata_scales_and_prunes() -> Result<()> {
    let total: i64 = std::env::var("BDB_MANIFEST_SCALE_ENTRIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &i64| *v >= YEARS)
        .unwrap_or(4_000);
    // Round down to a multiple of the year count so every partition has the
    // same number of entries.
    let per_year = total / YEARS;
    let total = per_year * YEARS;

    // Target location: `BDB_MANIFEST_SCALE_URI` (e.g. `s3://bucket/scratch/soak`
    // backed by RustFS or AWS S3 — the object-store latency is part of the test)
    // or a local tempdir when unset.
    let dir = tempdir()?;
    let uri = match std::env::var("BDB_MANIFEST_SCALE_URI") {
        Ok(u) if !u.trim().is_empty() => u.trim().trim_end_matches('/').to_string(),
        _ => format!("file://{}", dir.path().display()),
    };
    // Partitioned by `year` (identity), one commit per year so each manifest
    // file covers exactly one partition — the shape manifest-list pruning is for.
    let spec = PartitionSpec {
        spec_id: 0,
        fields: vec![PartitionField {
            source_ids: vec![2],
            source_id: Some(2),
            field_id: Some(1000),
            name: "year".to_string(),
            transform: "identity".to_string(),
        }],
    };
    let table = Table::create_partitioned_async(uri.clone(), schema(), spec).await?;

    let t_commit = Instant::now();
    for yidx in 0..YEARS {
        let year = 2000 + yidx;
        let batch: Vec<ManifestEntry> = (0..per_year)
            .map(|k| entry(year, yidx * per_year + k))
            .collect();
        table.commit_staged_entries_async(batch).await?;
    }
    let commit_ms = t_commit.elapsed().as_millis();

    let manager = ManifestManager::new(table.store.clone(), "", &uri);
    let t_load = Instant::now();
    let (manifest, entries, _v) = manager.load_latest_full().await?;
    let load_ms = t_load.elapsed().as_millis();
    assert_eq!(entries.len() as i64, total);

    let list_ms = match &manifest.manifest_list_path {
        Some(p) => {
            let t = Instant::now();
            let list = manager.load_manifest_list(p).await?;
            let ms = t.elapsed().as_millis();
            eprintln!(
                "manifest list: {} manifest file(s)",
                list.manifest_files.len()
            );
            ms
        }
        None => 0,
    };

    // Manifest-file-level pruning (#157 follow-up): decoding the entries with
    // the `year = 2012` predicate must skip the other manifests entirely.
    let planner = QueryPlanner::new();
    let expr = FilterExpr::parse_sql("year = 2012", table.arrow_schema()).await?;
    let t_full_decode = Instant::now();
    let full_entries = manager.load_all_entries(&manifest).await?;
    let full_decode_ms = t_full_decode.elapsed().as_millis();
    assert_eq!(full_entries.len() as i64, total);

    let t_pruned = Instant::now();
    let entries = manager.load_all_entries_pruned(&manifest, &expr).await?;
    let pruned_decode_ms = t_pruned.elapsed().as_millis();
    assert_eq!(
        entries.len() as i64,
        per_year,
        "manifest pruning must decode only the 2012 manifest(s)"
    );

    // ... and the entry-level planner prune on that reduced set keeps the same
    // exact result.
    let t_prune = Instant::now();
    let candidates = planner.prune_entries(&entries, Some(&expr), None);
    let prune_ms = t_prune.elapsed().as_millis();
    assert_eq!(
        candidates.len() as i64,
        per_year,
        "pruning must keep exactly the entries of the selected year"
    );

    // A non-matching predicate prunes everything.
    let none_expr = FilterExpr::parse_sql("year = 1900", table.arrow_schema()).await?;
    assert!(
        planner
            .prune_entries(&entries, Some(&none_expr), None)
            .is_empty()
    );

    eprintln!(
        "manifest scale: entries={total} per_year={per_year} commit={commit_ms}ms load_latest_full={load_ms}ms manifest_list={list_ms}ms full_decode={full_decode_ms}ms pruned_decode={pruned_decode_ms}ms prune(year=2012)={prune_ms}ms kept={}",
        candidates.len()
    );

    // Loose sanity bounds so a pathological regression fails the soak.
    assert!(load_ms < 60_000, "latest manifest load took {load_ms}ms");
    assert!(prune_ms < 30_000, "planning prune took {prune_ms}ms");

    Ok(())
}
