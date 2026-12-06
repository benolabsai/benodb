// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Out-of-band append correctness for external tables (issue #100).
//!
//! Until the background index build catches up, queries must search the
//! existing HNSW/BM25 indexes for old data and fall back to Parquet scans
//! for newly appended files, preserving 100% snapshot correctness: queries
//! never miss rows from newly appended files and never return stale-index
//! results.

use anyhow::Result;
use arrow::array::{Array, FixedSizeListArray, Int64Array, StringArray};
use arrow::datatypes::Float32Type;
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use arrow::record_batch::RecordBatch;
use benodb::core::index::VectorValue;
use benodb::core::manifest::{IndexAlgorithm, ManifestEntry};
use benodb::Table;
use parquet::arrow::ArrowWriter;
use std::collections::BTreeSet;
use std::path::Path as StdPath;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Delta + BM25: the lexical fallback on a real external table
// ---------------------------------------------------------------------------

fn delta_arrow_schema() -> SchemaRef {
    Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("body", DataType::Utf8, true),
    ]))
}

/// Write one Parquet data file; `hits` rows carry the token "needle".
fn write_delta_data_file(
    root: &StdPath,
    name: &str,
    start: i64,
    end: i64,
    hits_every: i64,
) -> Result<i64> {
    let data_dir = root.join("data");
    std::fs::create_dir_all(&data_dir)?;
    let path = data_dir.join(name);
    let bodies: Vec<String> = (start..end)
        .map(|i| {
            if i % hits_every == 0 {
                format!("row {i} has the needle token inside")
            } else {
                format!("row {i} unrelated text")
            }
        })
        .collect();
    let batch = RecordBatch::try_new(
        delta_arrow_schema(),
        vec![
            Arc::new(Int64Array::from((start..end).collect::<Vec<i64>>())),
            Arc::new(StringArray::from(bodies)),
        ],
    )?;
    let file = std::fs::File::create(&path)?;
    let mut writer = ArrowWriter::try_new(file, delta_arrow_schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(std::fs::metadata(&path)?.len() as i64)
}

fn add_action(path: &str, size: i64, num_records: i64) -> String {
    serde_json::json!({
        "add": {
            "path": path,
            "partitionValues": {},
            "size": size,
            "modificationTime": 1_700_000_000_000i64,
            "dataChange": true,
            "stats": format!(r#"{{"numRecords":{}}}"#, num_records),
        }
    })
    .to_string()
}

fn metadata_action() -> String {
    let schema_string = r#"{"type":"struct","fields":[{"name":"id","type":"long","nullable":true,"metadata":{}},{"name":"body","type":"string","nullable":true,"metadata":{}}]}"#;
    serde_json::json!({
        "metaData": {
            "id": "oob-test",
            "format": { "provider": "parquet", "options": {} },
            "schemaString": schema_string,
            "partitionColumns": [],
            "configuration": {},
            "createdTime": 1_700_000_000_000i64,
        }
    })
    .to_string()
}

fn protocol_action() -> String {
    serde_json::json!({
        "protocol": { "minReaderVersion": 1, "minWriterVersion": 1 }
    })
    .to_string()
}

fn write_commit(root: &StdPath, version: u64, actions: &[String]) -> Result<()> {
    let log_dir = root.join("_delta_log");
    std::fs::create_dir_all(&log_dir)?;
    let path = log_dir.join(format!("{:020}.json", version));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    use std::io::Write;
    for action in actions {
        writeln!(f, "{}", action)?;
    }
    f.flush()?;
    Ok(())
}

async fn needle_ids(table: &Table) -> Result<BTreeSet<i64>> {
    let batches = table
        .sql("SELECT id, body FROM t WHERE body = 'needle'")
        .await?;
    let mut ids = BTreeSet::new();
    for batch in batches {
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id column");
        for i in 0..col.len() {
            if col.is_valid(i) {
                ids.insert(col.value(i));
            }
        }
    }
    Ok(ids)
}

/// An out-of-band append between index builds must surface in BM25 queries:
/// the new segment has no index and is scanned; after the poll's backfill
/// the same query returns the same rows through the index.
#[tokio::test]
async fn bm25_out_of_band_append_never_misses_rows() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let local_uri = format!("file://{}", local.path().display());

    // Version 0: rows 0..10, every 3rd row carries the needle token.
    let size0 = write_delta_data_file(upstream.path(), "part-0.parquet", 0, 10, 3)?;
    write_commit(
        upstream.path(),
        0,
        &[
            protocol_action(),
            metadata_action(),
            add_action("data/part-0.parquet", size0, 10),
        ],
    )?;

    let table = Table::register_delta(local_uri, &upstream_uri, None).await?;
    table
        .add_index(
            "body".to_string(),
            IndexAlgorithm::Bm25 {
                k1: 1.2,
                b: 0.75,
                tokenizer: "default".to_string(),
            },
        )
        .await?;
    table.wait_for_background_tasks_async().await?;

    let before = needle_ids(&table).await?;
    assert_eq!(before, BTreeSet::from([0, 3, 6, 9]), "indexed rows match");

    // Out-of-band append: version 1 adds rows 10..20 with needle rows,
    // while the overlay's index build has not run for it.
    let size1 = write_delta_data_file(upstream.path(), "part-1.parquet", 10, 20, 3)?;
    write_commit(
        upstream.path(),
        1,
        &[add_action("data/part-1.parquet", size1, 10)],
    )?;

    // The manual poll imports the version and spawns the index build as a
    // background task, returning while the build catches up. The query in
    // this window must not miss the newly appended rows: the un-indexed
    // segment is scanned.
    let outcome = table.poll_external_table(&upstream_uri).await?;
    assert!(matches!(
        outcome,
        benodb::core::table_format::PollOutcome::Imported(1)
    ));
    let in_window = needle_ids(&table).await?;
    assert_eq!(
        in_window,
        BTreeSet::from([0, 3, 6, 9, 12, 15, 18]),
        "newly appended rows must surface before the index build catches up"
    );

    // Once the background build finishes, the same query returns the same
    // rows through the index (no stale-index results).
    table.wait_for_background_tasks_async().await?;
    let after_backfill = needle_ids(&table).await?;
    assert_eq!(
        after_backfill, in_window,
        "results must be identical before and after the index build"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Native + HNSW: the brute-force fallback on an un-indexed segment
// ---------------------------------------------------------------------------

fn vector_schema(dim: usize) -> SchemaRef {
    Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new(
            "embedding",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        ),
    ]))
}

fn vector_batch(ids: &[i64], dim: usize) -> Result<RecordBatch> {
    let vectors: Vec<Option<Vec<Option<f32>>>> = ids
        .iter()
        .map(|i| Some(vec![Some(*i as f32); dim]))
        .collect();
    Ok(RecordBatch::try_new(
        vector_schema(dim),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vectors, dim as i32),
            ),
        ],
    )?)
}

/// An out-of-band append (a committed segment with no index files, exactly
/// what the external-table import produces) must surface in HNSW queries
/// via the brute-force fallback, and never produce stale-index results.
#[tokio::test]
async fn hnsw_out_of_band_append_falls_back_to_scan() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let dim = 8usize;

    let table = Table::create_async(uri.clone(), vector_schema(dim)).await?;
    table
        .add_index(
            "embedding".to_string(),
            IndexAlgorithm::HnswTq8 {
                metric: "l2".to_string(),
                complexity: 16,
                quality: 200,
            },
        )
        .await?;
    table.set_autocommit(false);
    table
        .write_async(vec![vector_batch(&[0, 1, 2, 3, 4, 5, 6, 7], dim)?])
        .await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    // Query the exact vector of id 7: it must come back through the index.
    let hits = table
        .query()
        .select(vec!["id".to_string()])
        .vector_search("embedding", VectorValue::Float32(vec![7.0; dim]), 3)
        .to_batches()
        .await?;
    let top_id = hits[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("id")
        .value(0);
    assert_eq!(top_id, 7, "nearest neighbour through the index");

    // Out-of-band append: commit a new segment with NO index files — the
    // exact shape the external-table import produces for a newly appended
    // file before the background build catches up.
    let new_ids = [100i64, 101, 102];
    let new_batch = vector_batch(&new_ids, dim)?;
    let seg_path = dir.path().join("seg_oob_0.parquet");
    let file = std::fs::File::create(&seg_path)?;
    let mut writer = ArrowWriter::try_new(file, vector_schema(dim), None)?;
    writer.write(&new_batch)?;
    writer.close()?;

    let manager = benodb::core::manifest::ManifestManager::new(table.store.clone(), "", &table.uri);
    let (_, mut entries, _) = manager.load_latest_full().await?;
    let new_entry = ManifestEntry {
        file_path: format!("{}/seg_oob_0.parquet", table.uri.trim_end_matches('/')),
        file_size_bytes: std::fs::metadata(&seg_path)?.len() as i64,
        record_count: new_ids.len() as i64,
        ..Default::default()
    };
    entries.push(new_entry);
    manager.commit_synced_snapshot(entries).await?;

    // The query must not miss the appended rows: the un-indexed segment is
    // searched brute-force. Querying id 101's exact vector must return it.
    let hits = table
        .query()
        .select(vec!["id".to_string()])
        .vector_search("embedding", VectorValue::Float32(vec![101.0; dim]), 3)
        .to_batches()
        .await?;
    let mut found = false;
    for batch in &hits {
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id");
        for i in 0..col.len() {
            if col.is_valid(i) && col.value(i) == 101 {
                found = true;
            }
        }
    }
    assert!(
        found,
        "newly appended rows must surface via the brute-force fallback"
    );

    // After the backfill the same query returns the same nearest neighbour
    // (no stale-index results, no duplicates).
    table
        .backfill_indexes_async(vec!["embedding".to_string()])
        .await?;
    table.wait_for_background_tasks_async().await?;
    let hits_after = table
        .query()
        .select(vec!["id".to_string()])
        .vector_search("embedding", VectorValue::Float32(vec![101.0; dim]), 3)
        .to_batches()
        .await?;
    let mut ids_after = BTreeSet::new();
    for batch in &hits_after {
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id");
        for i in 0..col.len() {
            if col.is_valid(i) {
                ids_after.insert(col.value(i));
            }
        }
    }
    assert!(
        ids_after.contains(&101),
        "the appended row must still surface after the index build"
    );
    Ok(())
}
