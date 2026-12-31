// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use arrow::array::StringArray;
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use arrow::record_batch::RecordBatch;
use benodb::core::manifest::{DeleteContent, ManifestManager};
use benodb::core::puffin::{DELETION_VECTOR_TYPE, PuffinReader, read_deletion_vector_from_bytes};
use benodb::core::storage::create_object_store;
// use benodb::core::manifest::Schema; // Unused
use benodb::core::table::Table;
use futures::StreamExt;
use std::io::Cursor;
use std::sync::Arc;

#[tokio::test]
async fn test_delete_correctness_standard_compliance() -> anyhow::Result<()> {
    // 1. Setup Table
    let table_name = "test_delete_correctness";
    let uri = format!("file:///tmp/{}", table_name);
    let _ = std::fs::remove_dir_all(format!("{}/{}", std::env::temp_dir().display(), table_name));

    // We used to define manifest schema here, but create_async takes Arrow schema
    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("data", DataType::Utf8, false),
    ]));

    let table = Table::create_async(uri.clone(), arrow_schema.clone()).await?;

    // 2. Insert Data (100 rows)
    let ids: Vec<i64> = (0..100).collect();
    let data: Vec<String> = ids.iter().map(|i| format!("val_{}", i)).collect();

    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(arrow::array::Int64Array::from(ids)),
            Arc::new(StringArray::from(data)),
        ],
    )?;

    table.write_async(vec![batch]).await?;
    table.commit_async().await?;

    // Verify Initial Count
    let count = scan_count(&table).await?;
    assert_eq!(count, 100, "Initial count should be 100");

    // 3. Perform Delete 1: Delete ID = 10
    println!("Deleting ID = 10...");
    table.delete_async("id = 10").await?;

    // Verify Count
    let count = scan_count(&table).await?;
    assert_eq!(count, 99, "Count should be 99 after deleting 1 row");

    // Verify ID 10 is gone
    let results = scan_all(&table).await?;
    let ids = results
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .unwrap();
    for i in 0..ids.len() {
        if ids.value(i) == 10 {
            panic!("ID 10 should have been deleted!");
        }
    }

    // 4. Verify Physical File Format
    //
    // A format-version 3 table must write the delete the way the Iceberg V3
    // spec defines it: a Puffin file holding one `deletion-vector-v1` blob bound
    // to its data file — not a bare roaring bitmap, and not a V2 position-delete
    // file. See ADR-010 D1.
    let dvs = verify_delete_files_format(&uri, 1).await?;
    let mut masked: Vec<u32> = dvs
        .iter()
        .flat_map(|dv| dv.positions.iter().copied())
        .collect();
    masked.sort_unstable();
    assert_eq!(
        masked,
        vec![10],
        "the deletion vector must mask exactly the row that `id = 10` matched"
    );
    verify_manifest_deletion_vector(&uri, &dvs).await?;

    // 5. Perform Delete 2: Delete IDs 20-29 (Range)
    println!("Deleting IDs 20-29...");
    table.delete_async("id >= 20 AND id < 30").await?;

    // Verify Count
    let count = scan_count(&table).await?;
    assert_eq!(count, 89, "Count should be 89 after deleting 10 more rows");

    // 6. Verify Duplicate Delete (Idempotency)
    // Delete ID 10 again (already deleted)
    // The current implementation scans RAW file, so it WILL find row 10 (at offset 10)
    // and write another delete file for it. This is wasteful but compliant.
    println!("Deleting ID = 10 AGAIN...");
    table.delete_async("id = 10").await?;

    let count = scan_count(&table).await?;
    assert_eq!(count, 89, "Count should still be 89");

    Ok(())
}

async fn scan_count(table: &Table) -> anyhow::Result<usize> {
    let mut stream = table.stream_all(None).await?;
    let mut count = 0;
    while let Some(batch) = stream.next().await {
        let b = batch?;
        count += b.num_rows();
    }
    Ok(count)
}

async fn scan_all(table: &Table) -> anyhow::Result<RecordBatch> {
    let mut stream = table.stream_all(None).await?;
    let mut batches: Vec<RecordBatch> = Vec::new();
    while let Some(batch) = stream.next().await {
        batches.push(batch?);
    }
    if batches.is_empty() {
        // Return empty batch with correct schema if possible, or error?
        // For test, just return empty with hardcoded schema or panic if unexpected empty
        // But deletes might empty the table.
        // We can't easily reconstruction schema from empty vec unless we pass it.
        // Let's assume at least one batch if not empty, or handle gracefully.
        // Actually arrow concat requires at least one batch or schema.
        // We can just return empty Result if expected.
        return Ok(RecordBatch::new_empty(Arc::new(ArrowSchema::empty()))); // Incomplete schema but safe for test check?
    }
    use arrow::compute::concat_batches;
    let schema = batches[0].schema();
    Ok(concat_batches(&schema, &batches)?)
}

async fn verify_delete_files_format(
    uri: &str,
    expected_min_count: usize,
) -> anyhow::Result<Vec<VerifiedDeletionVector>> {
    let path = uri.strip_prefix("file://").unwrap();
    let mut count = 0;
    let mut dvs = Vec::new();

    use std::fs;
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("del-dv-") && name.ends_with(".puffin") {
                count += 1;
                println!("Found valid V3 deletion vector file: {}", name);
                let bytes = std::fs::read(&path)?;
                dvs.push(verify_deletion_vector_puffin(&path, &bytes)?);
            } else if name.starts_with("del-pos-")
                && (name.ends_with(".avro") || name.ends_with(".parquet"))
            {
                count += 1;
                println!("Found valid position delete file: {}", name);

                if name.ends_with(".parquet") {
                    // Parquet is the portable position-delete format (PyIceberg
                    // rejects Avro deletes). Verify the required columns and the
                    // reserved Iceberg field ids.
                    let file = std::fs::File::open(&path)?;
                    let reader =
                        parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
                            file,
                        )?;
                    let schema = reader.schema();
                    let file_path = schema.field_with_name("file_path")?;
                    let pos = schema.field_with_name("pos")?;
                    assert_eq!(
                        file_path
                            .metadata()
                            .get("PARQUET:field_id")
                            .map(String::as_str),
                        Some("2147483546"),
                        "position delete `file_path` needs Iceberg's reserved field id"
                    );
                    assert_eq!(
                        pos.metadata().get("PARQUET:field_id").map(String::as_str),
                        Some("2147483545"),
                        "position delete `pos` needs Iceberg's reserved field id"
                    );
                } else {
                    let file = std::fs::File::open(&path)?;
                    let reader = apache_avro::Reader::new(file)?;
                    let _schema = reader.writer_schema();
                }
            } else if name.ends_with(".roaring") {
                return Err(anyhow::anyhow!(
                    "Found bare RoaringBitmap delete file `{}`: no Iceberg format version \
                     defines one as a delete file (V2 position deletes are Avro, V3 \
                     deletion vectors are Puffin blobs typed `{DELETION_VECTOR_TYPE}`). \
                     This is the private legacy encoding ADR-010 D1 forbids writing.",
                    name
                ));
            } else if name.starts_with("del-") {
                return Err(anyhow::anyhow!(
                    "Found delete artifact `{}` that is neither a V3 `{DELETION_VECTOR_TYPE}` \
                     Puffin file (`del-dv-*.puffin`) nor a position-delete Avro/Parquet file \
                     (`del-pos-*`); a foreign reader would not recognise it",
                    name
                ));
            }
        }
    }

    if count < expected_min_count {
        return Err(anyhow::anyhow!(
            "Found {} delete files, expected at least {}",
            count,
            expected_min_count
        ));
    }
    Ok(dvs)
}

/// What a validated `deletion-vector-v1` Puffin file declares about itself.
struct VerifiedDeletionVector {
    file_name: String,
    referenced_data_file: String,
    blob_offset: i64,
    blob_length: i64,
    positions: Vec<u32>,
}

/// Validate one `del-dv-*.puffin` file against the Iceberg V3 deletion-vector
/// spec, returning what the file declares.
///
/// A foreign reader locates and trusts a deletion vector from these details
/// alone, so each one is load-bearing (ADR-010 D1):
///
/// * the container is a Puffin file (`PFA1` magic + JSON footer);
/// * the blob type is exactly `deletion-vector-v1`;
/// * the blob binds itself to its data file through the `referenced-data-file`
///   footer property, and that file exists next to the vector;
/// * `cardinality` agrees with the decoded bitmap;
/// * the payload envelope is `4B BE length | 4B magic D1 D3 39 64 | portable
///   64-bit roaring bitmap | 4B BE CRC-32`. A bare roaring bitmap in the
///   envelope's place is rejected by `read_deletion_vector_from_bytes`.
fn verify_deletion_vector_puffin(
    path: &std::path::Path,
    bytes: &[u8],
) -> anyhow::Result<VerifiedDeletionVector> {
    assert!(
        bytes.len() >= 4 && &bytes[..4] == b"PFA1",
        "a deletion vector file must be a Puffin container (PFA1 magic)"
    );

    let reader = PuffinReader::new(Cursor::new(bytes))?;
    let footer = reader.footer();
    assert_eq!(
        footer.blobs.len(),
        1,
        "a V3 deletion vector file carries exactly one `deletion-vector-v1` blob"
    );
    let blob = &footer.blobs[0];
    assert_eq!(
        blob.r#type, DELETION_VECTOR_TYPE,
        "the Puffin blob type must be the spec identifier `{DELETION_VECTOR_TYPE}`; \
         a foreign reader looks the vector up by this string alone"
    );

    let referenced_data_file = blob
        .properties
        .get("referenced-data-file")
        .expect("a V3 deletion vector blob must carry the `referenced-data-file` property")
        .clone();
    let referenced_name = referenced_data_file
        .rsplit('/')
        .next()
        .expect("referenced-data-file must name a data file");
    assert!(
        path.with_file_name(referenced_name).exists(),
        "the deletion vector references `{referenced_data_file}`, which is not present \
         next to `{}`",
        path.display()
    );

    let cardinality: u64 = blob
        .properties
        .get("cardinality")
        .expect("a V3 deletion vector blob must carry the `cardinality` property")
        .parse()?;

    // Decode the exact byte range a reader is pointed at, so the envelope
    // checks (length, `D1 D3 39 64` magic, portable bitmap, CRC-32) run over the
    // bytes that are actually fetched.
    let start = usize::try_from(blob.offset)?;
    let end = start + usize::try_from(blob.length)?;
    assert!(
        end <= bytes.len(),
        "Puffin footer declares blob bytes {start}..{end}, past the {} byte file",
        bytes.len()
    );
    let bitmap = read_deletion_vector_from_bytes(&bytes[start..end])?;
    assert_eq!(
        bitmap.len(),
        cardinality,
        "the `cardinality` property must equal the number of positions in the bitmap"
    );

    Ok(VerifiedDeletionVector {
        file_name: path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string(),
        referenced_data_file,
        blob_offset: blob.offset,
        blob_length: blob.length,
        positions: bitmap.iter().collect(),
    })
}

/// Cross-check the committed manifest entry against the Puffin files on disk.
///
/// `content = 1` (`POSITION_DELETES`) with `file_format = "PUFFIN"` is the only
/// encoding an external V3 reader accepts for a deletion vector, and V3 allows
/// at most one vector per data file per snapshot. The entry's
/// `referenced_data_file` (field 143) must equal the data manifest's path
/// verbatim — a reader matches vector to data file on that string — and its
/// `content_offset` / `content_size_in_bytes` (fields 144/145) must be the blob
/// range the Puffin footer declares.
async fn verify_manifest_deletion_vector(
    uri: &str,
    verified: &[VerifiedDeletionVector],
) -> anyhow::Result<()> {
    let store = create_object_store(uri)?;
    let manager = ManifestManager::new(store, "", uri);
    let (_manifest, entries, _version) = manager.load_latest_full().await?;

    let mut matched = 0usize;
    for entry in &entries {
        let dvs: Vec<_> = entry
            .delete_files
            .iter()
            .filter(|f| matches!(f.content, DeleteContent::DeletionVector { .. }))
            .collect();
        assert!(
            dvs.len() <= 1,
            "Iceberg V3 allows at most one deletion vector per data file per snapshot; \
             `{}` carries {}",
            entry.file_path,
            dvs.len()
        );
        for dv in dvs {
            let DeleteContent::DeletionVector {
                puffin_file_path,
                referenced_data_file,
                content_offset,
                content_size_in_bytes,
            } = &dv.content
            else {
                unreachable!("filtered to deletion vectors")
            };
            let manifest_ref = referenced_data_file
                .as_deref()
                .expect("V3 requires `referenced_data_file` (field 143) to be non-null");
            assert!(
                manifest_ref.contains("://"),
                "field 143 must be a fully qualified location so a foreign reader can \
                 resolve it; got `{manifest_ref}`"
            );
            // The engine relativizes data-entry paths in memory on read
            // (`ManifestManager`), while the vector keeps the full URI that is
            // written to the manifest. Compare the resolved locations, which is
            // what a foreign reader matches verbatim against the data manifest.
            let resolve = |p: &str| {
                let p = p.strip_prefix("file://").unwrap_or(p);
                let root = uri
                    .strip_prefix("file://")
                    .unwrap_or(uri)
                    .trim_end_matches('/');
                p.strip_prefix(root)
                    .unwrap_or(p)
                    .trim_start_matches('/')
                    .to_string()
            };
            assert_eq!(
                resolve(manifest_ref),
                resolve(&entry.file_path),
                "the manifest's `referenced_data_file` (field 143) must name the data file \
                 this entry describes; the vector applies to `{}` but names `{manifest_ref}`",
                entry.file_path
            );

            let file_name = puffin_file_path.rsplit('/').next().unwrap_or_default();
            let file = verified
                .iter()
                .find(|v| v.file_name == file_name)
                .unwrap_or_else(|| {
                    panic!(
                        "manifest points at deletion vector `{puffin_file_path}`, which the \
                         directory scan did not validate"
                    )
                });
            assert_eq!(
                file.referenced_data_file, manifest_ref,
                "the Puffin footer's `referenced-data-file` must equal the manifest's \
                 `referenced_data_file` (field 143)"
            );
            assert_eq!(
                *content_offset, file.blob_offset,
                "the manifest's `content_offset` (field 144) must be the Puffin blob offset"
            );
            assert_eq!(
                *content_size_in_bytes, file.blob_length,
                "the manifest's `content_size_in_bytes` (field 145) must be the Puffin blob length"
            );
            assert_eq!(
                dv.record_count as usize,
                file.positions.len(),
                "the delete entry's `record_count` must equal the vector's cardinality"
            );
            matched += 1;
        }
    }

    assert_eq!(
        matched,
        verified.len(),
        "every deletion vector on disk must be referenced by exactly one manifest entry"
    );
    Ok(())
}
