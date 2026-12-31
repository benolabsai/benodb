// Copyright (c) 2026 Richard Albright and BenoDB Contributors.
//
// Iceberg V3 manifest conformance, verified with an **independent** Avro
// object-container reader written here rather than the `apache_avro` crate the
// engine uses to write the file. A test that parses with the same library that
// produced the bytes cannot catch a wrong key name or a wrong header shape.
//
// Covered by this suite (Workstream V3.2):
//   * the Avro `format-version` user-metadata key carries the *table's* version,
//     not a hardcoded "2";
//   * the manifest entry schema declares the V3 deletion-vector fields
//     `referenced_data_file` (143), `content_offset` (144) and
//     `content_size_in_bytes` (145);
//   * a V2 table still declares "2" (no accidental upgrade).

use anyhow::{Context, Result};
use arrow::array::{Float32Array, Int32Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn events_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("title", DataType::Utf8, false),
        Field::new("embedding", DataType::Float32, false),
    ]))
}

fn events_batch() -> Result<RecordBatch> {
    Ok(RecordBatch::try_new(
        events_schema(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"])),
            Arc::new(Float32Array::from(vec![0.1f32, 0.2, 0.3])),
        ],
    )?)
}

// ---------------------------------------------------------------------------
// Minimal Avro object-container header reader (independent of `apache_avro`)
// ---------------------------------------------------------------------------

/// Decode an Avro `long` (zig-zag encoded, variable length).
fn read_long(buf: &[u8], pos: &mut usize) -> Result<i64> {
    let mut acc: u64 = 0;
    let mut shift = 0u32;
    loop {
        let byte = *buf.get(*pos).context("truncated Avro long")?;
        *pos += 1;
        acc |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            break;
        }
        shift += 7;
        anyhow::ensure!(shift < 64, "Avro long overflows 64 bits");
    }
    Ok(((acc >> 1) as i64) ^ -((acc & 1) as i64))
}

/// Decode a length-prefixed byte string.
fn read_sized<'a>(buf: &'a [u8], pos: &mut usize, what: &str) -> Result<&'a [u8]> {
    let len = read_long(buf, pos)?;
    anyhow::ensure!(len >= 0, "negative {what} length {len}");
    let len = len as usize;
    let end = pos.checked_add(len).context("Avro length overflow")?;
    anyhow::ensure!(end <= buf.len(), "truncated Avro {what}");
    let out = &buf[*pos..end];
    *pos = end;
    Ok(out)
}

/// Parse the metadata map out of an Avro object container header.
///
/// Layout: `Obj\x01`, then an Avro map of `string -> bytes`, then the 16-byte
/// sync marker. Map blocks are `(count, entries...)`, terminated by a zero
/// count; a negative count means `(-count, entry-byte-size, entries...)`.
fn read_avro_header_metadata(bytes: &[u8]) -> Result<HashMap<String, Vec<u8>>> {
    anyhow::ensure!(
        bytes.len() >= 4 && &bytes[..4] == b"Obj\x01",
        "not an Avro object container file"
    );
    let mut pos = 4usize;
    let mut meta = HashMap::new();

    loop {
        let mut count = read_long(bytes, &mut pos)?;
        if count == 0 {
            break;
        }
        if count < 0 {
            count = -count;
            // byte size of this block; not needed for a sequential read
            let _ = read_long(bytes, &mut pos)?;
        }
        for _ in 0..count {
            let key = String::from_utf8(read_sized(bytes, &mut pos, "metadata key")?.to_vec())
                .context("Avro metadata key is not UTF-8")?;
            let value = read_sized(bytes, &mut pos, "metadata value")?.to_vec();
            meta.insert(key, value);
        }
    }

    Ok(meta)
}

/// Find the first data manifest (`*-m0.avro`) under the table directory.
fn find_data_manifest(root: &Path) -> Result<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            // `*-m<chunk>.avro` are data manifests; `*-d<n>.avro` are delete
            // manifests and `snap-*.avro` are manifest lists.
            if name.ends_with("-m0.avro") && !name.starts_with("snap-") {
                return Ok(path);
            }
        }
    }
    anyhow::bail!(
        "no data manifest (*-m0.avro) found under {}",
        root.display()
    )
}

fn table_uri(root: &Path) -> String {
    format!("file://{}", root.display())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn v3_manifest_declares_format_version_3_and_dv_fields() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = table_uri(&tmp.path().join("v3_table"));

    let table = benodb::core::table::Table::create_async(uri.clone(), events_schema())
        .await
        .context("create v3 table")?;
    table.set_format_version(3);
    table.write_async(vec![events_batch()?]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    let manifest_path = find_data_manifest(tmp.path())?;
    let bytes = std::fs::read(&manifest_path)?;
    let meta = read_avro_header_metadata(&bytes)?;

    let format_version = meta
        .get("format-version")
        .context("manifest is missing the `format-version` user metadata")?;
    assert_eq!(
        String::from_utf8_lossy(format_version),
        "3",
        "a format-version = 3 table must declare `format-version` = 3 in its manifest \
         Avro metadata; external V3 readers select parsing rules from this key"
    );

    // `content` tells an external reader whether this manifest holds data or deletes.
    assert_eq!(
        String::from_utf8_lossy(
            meta.get("content")
                .context("manifest is missing the `content` user metadata")?
        ),
        "data",
        "the manifest `content` metadata must be the spec word `data`; \
         apache/iceberg-rust rejects `0` with `Invalid manifest content type`"
    );

    // `apache_avro` writes `avro.schema` through `serde_json::to_string`, i.e.
    // compact JSON with no spaces after the colons. Compare against that form.
    let schema_json: String = String::from_utf8_lossy(
        meta.get("avro.schema")
            .context("manifest header has no avro.schema")?,
    )
    .chars()
    .filter(|c| !c.is_whitespace())
    .collect();

    for (field_id, name) in [
        ("143", "referenced_data_file"),
        ("144", "content_offset"),
        ("145", "content_size_in_bytes"),
    ] {
        assert!(
            schema_json.contains(&format!("\"name\":\"{name}\"")),
            "manifest entry schema must declare V3 field `{name}`; schema was: {schema_json}"
        );
        assert!(
            schema_json.contains(&format!("\"field-id\":{field_id}")),
            "manifest entry schema must declare `{name}` with field-id {field_id}; schema was: {schema_json}"
        );
    }

    // The V3 lineage field must still be present; it is what PyIceberg and
    // iceberg-rust use to reconstruct row lineage.
    assert!(
        schema_json.contains("\"field-id\":142"),
        "V3 manifest entry schema must keep first_row_id (field-id 142)"
    );

    Ok(())
}

#[tokio::test]
async fn v2_manifest_still_declares_format_version_2() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = table_uri(&tmp.path().join("v2_table"));

    // Explicitly create a V2 genesis manifest and metadata to confirm existing
    // V2 tables are never silently upgraded to V3 on write.
    let store = benodb::core::storage::create_object_store(&uri)?;
    let manifest_manager = benodb::core::manifest::ManifestManager::new(store.clone(), "", &uri);
    let manifest_schema = benodb::core::manifest::Schema::from_arrow(&events_schema(), 1);
    let mut genesis = benodb::core::manifest::Manifest::new_with_schema(
        1,
        vec![],
        None,
        vec![manifest_schema.clone()],
        1,
    );
    genesis.format_version = 2;
    manifest_manager.commit_manifest(genesis).await?;
    let mut metadata = benodb::core::metadata::TableMetadata::new(
        2,
        uuid::Uuid::new_v4().to_string(),
        uri.clone(),
        manifest_schema,
        benodb::core::manifest::PartitionSpec::default(),
        benodb::core::manifest::SortOrder::default(),
    );
    metadata.save_to_store(store.as_ref(), 1).await?;

    let table = benodb::core::table::TableBuilder::new(uri.clone())
        .with_index_all(false)
        .build_async()
        .await
        .context("open v2 table")?;
    assert_eq!(table.get_format_version(), 2);
    table.write_async(vec![events_batch()?]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    let manifest_path = find_data_manifest(tmp.path())?;
    let bytes = std::fs::read(&manifest_path)?;
    let meta = read_avro_header_metadata(&bytes)?;

    assert_eq!(
        String::from_utf8_lossy(
            meta.get("format-version")
                .context("manifest is missing `format-version`")?
        ),
        "2",
        "a V2 table must not be silently upgraded to V3 in its manifest metadata"
    );

    Ok(())
}

/// Walk `root` for the first file whose name starts with `prefix` and ends with `suffix`.
fn find_file(root: &Path, prefix: &str, suffix: &str) -> Option<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with(prefix) && name.ends_with(suffix) {
                return Some(path);
            }
        }
    }
    None
}

async fn read_ids(table: &benodb::core::table::Table) -> Result<Vec<i32>> {
    let batches = table.sql("SELECT id FROM t ORDER BY id").await?;
    let mut ids = Vec::new();
    for b in &batches {
        if let Some(col) = b.column_by_name("id") {
            let arr = col
                .as_any()
                .downcast_ref::<Int32Array>()
                .context("id must be Int32")?;
            ids.extend(arr.iter().flatten());
        }
    }
    Ok(ids)
}

#[tokio::test]
async fn v3_delete_writes_a_deletion_vector_instead_of_parquet_position_deletes() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = table_uri(&tmp.path().join("v3_del"));

    let table = benodb::core::table::Table::create_async(uri.clone(), events_schema())
        .await
        .context("create v3 table")?;
    table.set_format_version(3);

    let ids: Vec<i32> = (1..=5).collect();
    let batch = RecordBatch::try_new(
        events_schema(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e"])),
            Arc::new(Float32Array::from(vec![0.1f32, 0.2, 0.3, 0.4, 0.5])),
        ],
    )?;
    table.write_async(vec![batch]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    assert_eq!(read_ids(&table).await?, vec![1, 2, 3, 4, 5]);

    table.delete_async("id >= 3").await?;

    // V3 writes a `deletion-vector-v1` Puffin blob...
    let puffin = find_file(tmp.path(), "del-dv-", ".puffin")
        .context("a format-version 3 delete must write a del-dv-*.puffin deletion vector")?;
    let bytes = std::fs::read(&puffin)?;
    assert_eq!(&bytes[..4], &[0x50, 0x46, 0x41, 0x31], "Puffin magic PFA1");

    // ...and no V2 Parquet position-delete file.
    assert!(
        find_file(tmp.path(), "deletes", ".parquet").is_none(),
        "V3 must not emit Parquet position-delete files"
    );

    // The delete manifest declares content = 1 (POSITION_DELETES), per spec.
    let delete_manifest =
        find_file(tmp.path(), "", "-d0.avro").context("expected a delete manifest (*-d0.avro)")?;
    let meta = read_avro_header_metadata(&std::fs::read(&delete_manifest)?)?;
    assert_eq!(
        String::from_utf8_lossy(
            meta.get("content")
                .context("delete manifest is missing `content`")?
        ),
        "deletes",
        "the delete manifest's `content` metadata must be the spec word `deletes`"
    );
    assert_eq!(
        String::from_utf8_lossy(
            meta.get("format-version")
                .context("delete manifest is missing `format-version`")?
        ),
        "3",
        "a V3 table's delete manifest must declare format-version 3"
    );

    // The reader applies the deletion vector: the rows are gone.
    assert_eq!(
        read_ids(&table).await?,
        vec![1, 2],
        "deletion vector must mask positions of ids 3,4,5"
    );

    Ok(())
}

#[tokio::test]
async fn v3_mor_deletes_coalesce_to_single_dv_per_data_file() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = table_uri(&tmp.path().join("v3_dv_coalesce"));

    let table = benodb::core::table::Table::create_async(uri.clone(), events_schema())
        .await
        .context("create default v3 table")?;
    assert_eq!(table.get_format_version(), 3);

    let batch = RecordBatch::try_new(
        events_schema(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])),
            Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e", "f"])),
            Arc::new(Float32Array::from(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6])),
        ],
    )?;
    table.write_async(vec![batch]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    // Three separate deletes targeting the same data file must coalesce into
    // exactly one live DV per data file per snapshot without resurrecting rows.
    table.delete_async("id = 2").await?;
    table.delete_async("id = 4").await?;
    table.delete_async("id = 6").await?;

    let mm = benodb::core::manifest::ManifestManager::new(table.store.clone(), "", &uri);
    let (manifest, entries, _) = mm.load_latest_full().await?;
    assert_eq!(entries.len(), 1, "expected single data file");
    let dv_count = manifest
        .delete_files
        .iter()
        .filter(|df| {
            matches!(
                df.content,
                benodb::core::manifest::DeleteContent::DeletionVector { .. }
            )
        })
        .count();
    assert_eq!(
        dv_count, 1,
        "V3 snapshot must carry at most 1 deletion vector per data file, got {dv_count}"
    );
    assert_eq!(
        read_ids(&table).await?,
        vec![1, 3, 5],
        "coalesced deletion vector must preserve all prior deletes"
    );

    Ok(())
}

#[tokio::test]
async fn v3_staged_writes_assign_non_overlapping_row_ids_under_concurrency() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = table_uri(&tmp.path().join("v3_staged"));

    let t1 = benodb::core::table::Table::create_async(uri.clone(), events_schema())
        .await
        .context("create default v3 table")?;
    assert_eq!(t1.get_format_version(), 3);
    assert_eq!(t1.write_mode(), "files");

    let t2 = benodb::core::table::TableBuilder::new(uri.clone())
        .with_index_all(false)
        .build_async()
        .await
        .context("open second handle")?;
    assert_eq!(t2.get_format_version(), 3);
    assert_eq!(t2.write_mode(), "files");

    let make_batch = |ids: Vec<i32>| -> Result<RecordBatch> {
        let len = ids.len();
        Ok(RecordBatch::try_new(
            events_schema(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(vec!["x"; len])),
                Arc::new(Float32Array::from(vec![0.5f32; len])),
            ],
        )?)
    };

    let e1 = t1
        .stage_data_files_async(vec![make_batch(vec![1, 2, 3])?])
        .await?;
    let e2 = t2
        .stage_data_files_async(vec![make_batch(vec![10, 20])?])
        .await?;
    let e3 = t1
        .stage_data_files_async(vec![make_batch(vec![100, 101, 102, 103])?])
        .await?;

    let (r1, r2, r3) = tokio::join!(
        t1.commit_staged_entries_async(e1),
        t2.commit_staged_entries_async(e2),
        t1.commit_staged_entries_async(e3),
    );
    r1?;
    r2?;
    r3?;

    let mm = benodb::core::manifest::ManifestManager::new(t1.store.clone(), "", &uri);
    let (_manifest, entries, _) = mm.load_latest_full().await?;
    assert_eq!(entries.len(), 3, "expected all 3 staged files committed");

    let mut ranges: Vec<(i64, i64)> = Vec::new();
    let mut total_rows = 0i64;
    for e in &entries {
        let start = e
            .first_row_id
            .context("every V3 staged manifest entry must receive first_row_id at commit")?;
        let end = start + e.record_count;
        ranges.push((start, end));
        total_rows += e.record_count;
    }
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        assert!(
            pair[0].1 <= pair[1].0,
            "V3 staged row-id ranges overlap: {:?} vs {:?}",
            pair[0],
            pair[1]
        );
    }

    let meta = benodb::core::metadata::TableMetadata::load_latest(t1.store.as_ref()).await?;
    assert_eq!(meta.format_version, 3);
    assert_eq!(meta.next_row_id, Some(total_rows));

    assert_eq!(
        read_ids(&t1).await?,
        vec![1, 2, 3, 10, 20, 100, 101, 102, 103]
    );

    Ok(())
}

#[tokio::test]
async fn v3_upgrade_format_version_assigns_row_ids_without_rewrite() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = table_uri(&tmp.path().join("v2_to_v3"));

    let store = benodb::core::storage::create_object_store(&uri)?;
    let mm = benodb::core::manifest::ManifestManager::new(store.clone(), "", &uri);
    let manifest_schema = benodb::core::manifest::Schema::from_arrow(&events_schema(), 1);
    let mut genesis = benodb::core::manifest::Manifest::new_with_schema(
        1,
        vec![],
        None,
        vec![manifest_schema.clone()],
        1,
    );
    genesis.format_version = 2;
    mm.commit_manifest(genesis).await?;
    let mut metadata = benodb::core::metadata::TableMetadata::new(
        2,
        uuid::Uuid::new_v4().to_string(),
        uri.clone(),
        manifest_schema,
        benodb::core::manifest::PartitionSpec::default(),
        benodb::core::manifest::SortOrder::default(),
    );
    metadata.save_to_store(store.as_ref(), 1).await?;

    let table = benodb::core::table::TableBuilder::new(uri.clone())
        .with_index_all(false)
        .build_async()
        .await?;
    assert_eq!(table.get_format_version(), 2);
    table.write_async(vec![events_batch()?]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    let (_m_before, entries_before, _) = mm.load_latest_full().await?;
    assert_eq!(entries_before.len(), 1);
    let orig_file = entries_before[0].file_path.clone();
    assert!(entries_before[0].first_row_id.is_none());

    // Metadata-only upgrade (empty write buffer).
    table.upgrade_format_version_async(3).await?;
    assert_eq!(table.get_format_version(), 3);

    let (m_after, entries_after, _) = mm.load_latest_full().await?;
    assert_eq!(m_after.format_version, 3);
    assert_eq!(entries_after.len(), 1);
    assert_eq!(
        entries_after[0].file_path, orig_file,
        "upgrade_format_version must not rewrite data files"
    );
    assert_eq!(entries_after[0].first_row_id, Some(0));

    let meta = benodb::core::metadata::TableMetadata::load_latest(store.as_ref()).await?;
    assert_eq!(meta.format_version, 3);
    assert_eq!(meta.next_row_id, Some(3));
    assert_eq!(read_ids(&table).await?, vec![1, 2, 3]);

    // Downgrade must be rejected.
    assert!(table.upgrade_format_version_async(2).await.is_err());

    Ok(())
}

#[tokio::test]
async fn v3_compaction_preserves_row_id_and_last_updated_sequence_number() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = table_uri(&tmp.path().join("v3_compact_lineage"));

    let table = benodb::core::table::Table::create_async(uri.clone(), events_schema())
        .await
        .context("create default v3 table")?;
    assert_eq!(table.get_format_version(), 3);

    for (id, name) in [(1, "a"), (2, "b"), (3, "c")] {
        let batch = RecordBatch::try_new(
            events_schema(),
            vec![
                Arc::new(Int32Array::from(vec![id])),
                Arc::new(StringArray::from(vec![name])),
                Arc::new(Float32Array::from(vec![0.1f32])),
            ],
        )?;
        table.write_async(vec![batch]).await?;
        table.commit_async().await?;
    }
    table.wait_for_background_tasks_async().await?;

    // Read physical (id, _row_id, _last_updated_sequence_number) directly from
    // the live Parquet data files (filtering out deleted positions via the
    // table's live delete artifacts).
    async fn read_lineage(
        tbl: &benodb::core::table::Table,
        uri: &str,
        root: &std::path::Path,
    ) -> Result<Vec<(i32, i64, i64)>> {
        let mm = benodb::core::manifest::ManifestManager::new(tbl.store.clone(), "", uri);
        let (_m, entries, _) = mm.load_latest_full().await?;
        let live_ids: std::collections::HashSet<i32> = read_ids(tbl).await?.into_iter().collect();
        let mut out = Vec::new();
        for e in &entries {
            let rel = e
                .file_path
                .strip_prefix(uri.trim_end_matches('/'))
                .unwrap_or(&e.file_path)
                .trim_start_matches('/');
            let full = root.join(rel);
            let file = std::fs::File::open(&full)
                .with_context(|| format!("open parquet {}", full.display()))?;
            let builder =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)?;
            for batch in builder.build()? {
                let b = batch?;
                let ids = b
                    .column_by_name("id")
                    .context("missing id")?
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .context("id Int32")?;
                let rids = b
                    .column_by_name("_row_id")
                    .context("missing _row_id in physical parquet")?
                    .as_any()
                    .downcast_ref::<arrow::array::Int64Array>()
                    .context("_row_id Int64")?;
                let seqs = b
                    .column_by_name("_last_updated_sequence_number")
                    .context("missing _last_updated_sequence_number in physical parquet")?
                    .as_any()
                    .downcast_ref::<arrow::array::Int64Array>()
                    .context("seq Int64")?;
                for i in 0..b.num_rows() {
                    let id = ids.value(i);
                    if live_ids.contains(&id) {
                        out.push((id, rids.value(i), seqs.value(i)));
                    }
                }
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    let tbl_root = tmp.path().join("v3_compact_lineage");
    table.delete_async("id = 2").await?;
    let before = read_lineage(&table, &uri, &tbl_root).await?;
    assert_eq!(before.len(), 2);

    table
        .rewrite_data_files_async(Some(benodb::core::compaction::CompactionOptions {
            min_file_size_bytes: 1024 * 1024,
            ..Default::default()
        }))
        .await?;

    let after = read_lineage(&table, &uri, &tbl_root).await?;
    assert_eq!(
        after, before,
        "compaction must preserve per-row _row_id and _last_updated_sequence_number"
    );

    Ok(())
}

#[tokio::test]
async fn v3_delete_by_keys_and_mor_merge_coalesce_to_single_dv() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = table_uri(&tmp.path().join("v3_dv_merge_keys"));

    let table = benodb::core::table::Table::create_async(uri.clone(), events_schema())
        .await
        .context("create default v3 table")?;
    table.set_primary_key_async(vec!["id".to_string()]).await?;

    let initial = RecordBatch::try_new(
        events_schema(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e"])),
            Arc::new(Float32Array::from(vec![0.1f32, 0.2, 0.3, 0.4, 0.5])),
        ],
    )?;
    table.write_async(vec![initial]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    let mm = benodb::core::manifest::ManifestManager::new(table.store.clone(), "", &uri);
    let (_m0, entries0, _) = mm.load_latest_full().await?;
    let orig_file = entries0[0].file_path.clone();

    // Delete key 2 via `delete_by_keys_async`.
    table.delete_by_keys_async("id", &["2".to_string()]).await?;

    // MoR merge updating key 4 in the same segment.
    let upd = RecordBatch::try_new(
        events_schema(),
        vec![
            Arc::new(Int32Array::from(vec![4])),
            Arc::new(StringArray::from(vec!["d2"])),
            Arc::new(Float32Array::from(vec![0.9f32])),
        ],
    )?;
    let table_for_merge = table.clone();
    tokio::task::spawn_blocking(move || {
        table_for_merge.merge(
            vec![upd],
            "id",
            benodb::core::table::merge::MergeMode::MergeOnRead,
        )
    })
    .await??;

    let (manifest, _entries, _) = mm.load_latest_full().await?;
    let dvs_for_orig = manifest
        .delete_files
        .iter()
        .filter(|df| match &df.content {
            benodb::core::manifest::DeleteContent::DeletionVector {
                referenced_data_file: Some(rf),
                ..
            } => rf.ends_with(orig_file.rsplit('/').next().unwrap_or(orig_file.as_str())),
            _ => false,
        })
        .count();
    assert_eq!(
        dvs_for_orig, 1,
        "delete_by_keys + MoR merge must coalesce to exactly 1 DV for the original file, got {dvs_for_orig}"
    );
    assert_eq!(read_ids(&table).await?, vec![1, 3, 4, 5]);

    Ok(())
}

#[tokio::test]
async fn v3_register_parquet_files_assigns_first_row_id() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let src_uri = table_uri(&tmp.path().join("src"));
    let dst_uri = table_uri(&tmp.path().join("dst"));

    // Stage one compliant Parquet file via `src` (same schema / field IDs).
    let src = benodb::core::table::Table::create_async(src_uri.clone(), events_schema()).await?;
    let staged = src.stage_data_files_async(vec![events_batch()?]).await?;
    assert_eq!(staged.len(), 1);
    let src_file = tmp.path().join("src").join(&staged[0].file_path);

    let dst = benodb::core::table::Table::create_async(dst_uri.clone(), events_schema()).await?;
    assert_eq!(dst.get_format_version(), 3);
    let dst_file = tmp.path().join("dst").join("ext_seg.parquet");
    std::fs::copy(&src_file, &dst_file)?;

    let registered = dst
        .register_parquet_files_async(&["ext_seg.parquet".to_string()])
        .await?;
    assert_eq!(registered.len(), 1);

    let mm = benodb::core::manifest::ManifestManager::new(dst.store.clone(), "", &dst_uri);
    let (_m, entries, _) = mm.load_latest_full().await?;
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].first_row_id, Some(0));

    let meta = benodb::core::metadata::TableMetadata::load_latest(dst.store.as_ref()).await?;
    assert_eq!(meta.next_row_id, Some(3));
    assert_eq!(read_ids(&dst).await?, vec![1, 2, 3]);

    Ok(())
}

#[test]
fn avro_header_reader_round_trips_a_known_header() {
    // Hand-built header: magic, one map block with two string->bytes entries,
    // then a terminating zero count.
    let mut buf = Vec::new();
    buf.extend_from_slice(b"Obj\x01");

    let entry = |buf: &mut Vec<u8>, k: &str, v: &str| {
        // Avro long = zig-zag varint. Small positive values encode as 2 * n.
        buf.push((k.len() as u8) * 2);
        buf.extend_from_slice(k.as_bytes());
        buf.push((v.len() as u8) * 2);
        buf.extend_from_slice(v.as_bytes());
    };

    buf.push(2 * 2); // block count = 2
    entry(&mut buf, "format-version", "3");
    entry(&mut buf, "content", "0");
    buf.push(0); // end of map

    let meta = read_avro_header_metadata(&buf).expect("header should parse");
    assert_eq!(String::from_utf8_lossy(&meta["format-version"]), "3");
    assert_eq!(String::from_utf8_lossy(&meta["content"]), "0");
}
