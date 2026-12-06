// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Differential read tests for the Delta Lake translator (issue #97).
//!
//! Each test builds a real Delta table layout on disk (`_delta_log` JSON
//! commits, Parquet data files, RoaringBitmap `.bin` deletion vectors,
//! `.checkpoint.parquet`), reads it through BenoDB's `DeltaFormat` overlay,
//! and compares the rows against a direct Parquet read of the surviving
//! files minus the deletion-vector rows.

use anyhow::Result;
use arrow::array::{Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use parquet::arrow::ArrowWriter;
use roaring::RoaringBitmap;
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path as StdPath;
use std::sync::Arc;

const SCHEMA_STRING: &str = r#"{"type":"struct","fields":[{"name":"id","type":"long","nullable":true,"metadata":{}},{"name":"body","type":"string","nullable":true,"metadata":{}}]}"#;

fn arrow_schema() -> SchemaRef {
    Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("body", DataType::Utf8, true),
    ]))
}

/// Write one Parquet data file with rows `start..end` and return its size.
fn write_data_file(root: &StdPath, name: &str, start: i64, end: i64) -> Result<i64> {
    let data_dir = root.join("data");
    std::fs::create_dir_all(&data_dir)?;
    let path = data_dir.join(name);
    let ids: Vec<i64> = (start..end).collect();
    let bodies: Vec<String> = (start..end).map(|i| format!("row-{}", i)).collect();
    let batch = RecordBatch::try_new(
        arrow_schema(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(bodies)),
        ],
    )?;
    let file = std::fs::File::create(&path)?;
    let mut writer = ArrowWriter::try_new(file, arrow_schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(std::fs::metadata(&path)?.len() as i64)
}

/// Append one commit file with the given action lines.
fn write_commit(root: &StdPath, version: u64, actions: &[String]) -> Result<()> {
    let log_dir = root.join("_delta_log");
    std::fs::create_dir_all(&log_dir)?;
    let path = log_dir.join(format!("{:020}.json", version));
    let mut f = std::fs::File::create(&path)?;
    for action in actions {
        writeln!(f, "{}", action)?;
    }
    Ok(())
}

fn add_action(path: &str, size: i64, num_records: i64, dv: Option<serde_json::Value>) -> String {
    let mut add = serde_json::json!({
        "path": path,
        "partitionValues": {},
        "size": size,
        "modificationTime": 1_700_000_000_000i64,
        "dataChange": true,
        "stats": format!(r#"{{"numRecords":{}}}"#, num_records),
    });
    if let Some(dv) = dv {
        add["deletionVector"] = dv;
    }
    serde_json::json!({ "add": add }).to_string()
}

fn remove_action(path: &str) -> String {
    serde_json::json!({
        "remove": {
            "path": path,
            "deletionTimestamp": 1_700_000_001_000i64,
            "dataChange": true,
        }
    })
    .to_string()
}

fn protocol_action() -> String {
    serde_json::json!({
        "protocol": { "minReaderVersion": 3, "minWriterVersion": 7 }
    })
    .to_string()
}

fn metadata_action() -> Result<String> {
    Ok(serde_json::json!({
        "metaData": {
            "id": "test-table",
            "format": { "provider": "parquet", "options": {} },
            "schemaString": SCHEMA_STRING,
            "partitionColumns": [],
            "configuration": {},
            "createdTime": 1_700_000_000_000i64,
        }
    })
    .to_string())
}

/// Write a standalone RoaringBitmap deletion vector deleting `rows`.
fn write_deletion_vector(root: &StdPath, name: &str, rows: &[u32]) -> Result<i64> {
    let dv_dir = root.join("dvs");
    std::fs::create_dir_all(&dv_dir)?;
    let mut bitmap = RoaringBitmap::new();
    for &r in rows {
        bitmap.insert(r);
    }
    let mut bytes = Vec::with_capacity(bitmap.serialized_size());
    bitmap.serialize_into(&mut bytes)?;
    let path = dv_dir.join(name);
    std::fs::write(&path, &bytes)?;
    Ok(bytes.len() as i64)
}

/// Read the ids of a Parquet data file directly (the "direct Delta read"
/// oracle: a Delta data file is a plain Parquet file).
fn direct_read_ids(root: &StdPath, rel_path: &str) -> Result<BTreeSet<i64>> {
    let bytes = std::fs::read(root.join(rel_path))?;
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
        bytes::Bytes::from(bytes),
    )?
    .build()?;
    let mut ids = BTreeSet::new();
    for batch in reader {
        let batch = batch?;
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

/// Read the table through BenoDB and return the id set.
async fn table_read_ids(table: &Table) -> Result<BTreeSet<i64>> {
    let batches = table.sql("SELECT id, body FROM t").await?;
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

/// Build the append-only fixture: version 0 (protocol + metaData + part-0)
/// and version 1 (part-1). Returns the upstream table URI.
fn build_append_only_fixture(root: &StdPath) -> Result<String> {
    let size0 = write_data_file(root, "part-0.parquet", 0, 10)?;
    let size1 = write_data_file(root, "part-1.parquet", 10, 20)?;
    write_commit(
        root,
        0,
        &[
            protocol_action(),
            metadata_action()?,
            add_action("data/part-0.parquet", size0, 10, None),
        ],
    )?;
    write_commit(
        root,
        1,
        &[add_action("data/part-1.parquet", size1, 10, None)],
    )?;
    Ok(format!("file://{}", root.display()))
}

/// Build the deleted-row fixture: the append-only history plus version 2,
/// which removes part-0 and appends part-2 with a deletion vector covering
/// local rows 2 and 5 (ids 102 and 105).
fn build_deleted_rows_fixture(root: &StdPath) -> Result<String> {
    let uri = build_append_only_fixture(root)?;
    let size2 = write_data_file(root, "part-2.parquet", 100, 110)?;
    let dv_size = write_deletion_vector(root, "dv_part-2.bin", &[2, 5])?;
    let dv = serde_json::json!({
        "storageType": "p",
        "pathOrInlineDv": "dvs/dv_part-2.bin",
        "sizeInBytes": dv_size,
        "cardinality": 2
    });
    write_commit(
        root,
        2,
        &[
            remove_action("data/part-0.parquet"),
            add_action("data/part-2.parquet", size2, 10, Some(dv)),
        ],
    )?;
    Ok(uri)
}

/// Build the checkpoint fixture: the deleted-row history, but with the
/// state at version 1 compacted into a `.checkpoint.parquet` plus
/// `_last_checkpoint`, so the version-2 commit replays on top of it.
fn build_checkpoint_fixture(root: &StdPath) -> Result<String> {
    let size0 = write_data_file(root, "part-0.parquet", 0, 10)?;
    let size1 = write_data_file(root, "part-1.parquet", 10, 20)?;
    let size2 = write_data_file(root, "part-2.parquet", 100, 110)?;
    let dv_size = write_deletion_vector(root, "dv_part-2.bin", &[2, 5])?;

    // Version 2 commit (same as the deleted-row fixture).
    let dv = serde_json::json!({
        "storageType": "p",
        "pathOrInlineDv": "dvs/dv_part-2.bin",
        "sizeInBytes": dv_size,
        "cardinality": 2
    });
    write_commit(
        root,
        2,
        &[
            remove_action("data/part-0.parquet"),
            add_action("data/part-2.parquet", size2, 10, Some(dv)),
        ],
    )?;

    // Checkpoint at version 1: metaData + the two live adds.
    write_checkpoint(
        root,
        1,
        &[
            ("data/part-0.parquet", size0, 10),
            ("data/part-1.parquet", size1, 10),
        ],
    )?;

    let log_dir = root.join("_delta_log");
    std::fs::write(
        log_dir.join("_last_checkpoint"),
        r#"{"version":1,"size":1}"#,
    )?;
    Ok(format!("file://{}", root.display()))
}

/// Write a minimal Delta checkpoint Parquet: `add` structs (path, size,
/// stats), `remove` structs (path), and `metaData` (schemaString,
/// partitionColumns).
fn write_checkpoint(root: &StdPath, version: u64, adds: &[(&str, i64, i64)]) -> Result<()> {
    use arrow::array::{Int64Array, StringArray, StructArray};
    use arrow::buffer::NullBuffer;

    let log_dir = root.join("_delta_log");
    std::fs::create_dir_all(&log_dir)?;

    // add column: struct<path: Utf8, size: Int64, stats: Utf8>
    let paths: Vec<String> = adds.iter().map(|(p, _, _)| p.to_string()).collect();
    let sizes: Vec<i64> = adds.iter().map(|(_, s, _)| *s).collect();
    let stats: Vec<String> = adds
        .iter()
        .map(|(_, _, n)| format!(r#"{{"numRecords":{}}}"#, n))
        .collect();
    let add_fields = vec![
        Arc::new(Field::new("path", DataType::Utf8, true)),
        Arc::new(Field::new("size", DataType::Int64, true)),
        Arc::new(Field::new("stats", DataType::Utf8, true)),
    ];
    let add_struct = StructArray::try_new(
        add_fields.into(),
        vec![
            Arc::new(StringArray::from(paths)),
            Arc::new(Int64Array::from(sizes)),
            Arc::new(StringArray::from(stats)),
        ],
        None,
    )?;

    // remove column: struct<path: Utf8> (all-null rows, same length as add)
    let remove_fields = vec![Arc::new(Field::new("path", DataType::Utf8, true))];
    let remove_struct = StructArray::try_new(
        remove_fields.into(),
        vec![Arc::new(StringArray::from(vec![
            None::<String>;
            adds.len().max(1)
        ]))],
        Some(NullBuffer::new_null(adds.len().max(1))),
    )?;

    // metaData column: struct<schemaString: Utf8, partitionColumns: List<Utf8>>
    // (one row per add so all batch columns share a length)
    let rows = adds.len().max(1);
    let mut list_builder = arrow::array::ListBuilder::new(arrow::array::StringBuilder::new());
    for _ in 0..rows {
        list_builder.append(true); // empty partition columns
    }
    let partition_columns = list_builder.finish();
    let meta_fields = vec![
        Arc::new(Field::new("schemaString", DataType::Utf8, true)),
        Arc::new(Field::new(
            "partitionColumns",
            partition_columns.data_type().clone(),
            true,
        )),
    ];
    let meta_struct = StructArray::try_new(
        meta_fields.into(),
        vec![
            Arc::new(StringArray::from(vec![SCHEMA_STRING.to_string(); rows])),
            Arc::new(partition_columns),
        ],
        None,
    )?;

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("add", add_struct.data_type().clone(), true),
        Field::new("remove", remove_struct.data_type().clone(), true),
        Field::new("metaData", meta_struct.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(add_struct),
            Arc::new(remove_struct),
            Arc::new(meta_struct),
        ],
    )?;

    let path = log_dir.join(format!("{:020}.checkpoint.parquet", version));
    let file = std::fs::File::create(&path)?;
    let mut writer = ArrowWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// The expected id set for the deleted-row state: part-1 ids plus part-2
/// ids minus the deletion-vector rows (102, 105).
fn expected_deleted_rows() -> BTreeSet<i64> {
    let mut expected: BTreeSet<i64> = (10..20).chain(100..110).collect();
    expected.remove(&102);
    expected.remove(&105);
    expected
}

/// Append-only rows match a direct Parquet read of the data files.
#[tokio::test]
async fn delta_append_only_matches_direct_read() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = build_append_only_fixture(upstream.path())?;
    let local_uri = format!("file://{}", local.path().display());

    let table = Table::register_delta(local_uri, &upstream_uri, None).await?;
    let via_benodb = table_read_ids(&table).await?;
    let mut expected = direct_read_ids(upstream.path(), "data/part-0.parquet")?;
    expected.extend(direct_read_ids(upstream.path(), "data/part-1.parquet")?);

    assert_eq!(via_benodb, expected, "append-only rows must match");
    Ok(())
}

/// Deletion-vector rows are applied on read: the deleted ids never surface.
#[tokio::test]
async fn delta_deletion_vectors_are_applied() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = build_deleted_rows_fixture(upstream.path())?;
    let local_uri = format!("file://{}", local.path().display());

    let table = Table::register_delta(local_uri, &upstream_uri, None).await?;
    let via_benodb = table_read_ids(&table).await?;

    assert_eq!(
        via_benodb,
        expected_deleted_rows(),
        "deleted rows must not surface"
    );
    assert!(
        !via_benodb.contains(&0),
        "removed file's rows must not surface"
    );
    Ok(())
}

/// A checkpoint plus `_last_checkpoint` produces the same state as a full
/// log replay.
#[tokio::test]
async fn delta_checkpoint_matches_full_replay() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = build_checkpoint_fixture(upstream.path())?;
    let local_uri = format!("file://{}", local.path().display());

    let table = Table::register_delta(local_uri, &upstream_uri, None).await?;
    let via_benodb = table_read_ids(&table).await?;

    assert_eq!(
        via_benodb,
        expected_deleted_rows(),
        "checkpoint state must match"
    );
    Ok(())
}

/// Time travel: pinning version 1 reads exactly the version-1 file set.
#[tokio::test]
async fn delta_time_travel_pins_version() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = build_deleted_rows_fixture(upstream.path())?;
    let local_uri = format!("file://{}", local.path().display());

    let table = Table::register_delta(local_uri, &upstream_uri, Some(1)).await?;
    let via_benodb = table_read_ids(&table).await?;

    let mut expected = direct_read_ids(upstream.path(), "data/part-0.parquet")?;
    expected.extend(direct_read_ids(upstream.path(), "data/part-1.parquet")?);
    assert_eq!(
        via_benodb, expected,
        "pinned version 1 must exclude version 2"
    );
    Ok(())
}

/// A table written by delta-rs (the reference Rust Delta implementation)
/// reads identically through BenoDB's translator: the id sets from
/// `register_delta` match a direct Parquet read of the files delta-rs lists
/// for the same version.
#[tokio::test]
async fn delta_rs_written_table_reads_identically() -> Result<()> {
    use deltalake::arrow::array::{Int64Array, StringArray};
    use deltalake::arrow::datatypes::{DataType as DlDataType, Field as DlField};
    use deltalake::arrow::record_batch::RecordBatch as DlBatch;
    use deltalake::operations::create::CreateBuilder;
    use deltalake::table::builder::DeltaTableBuilder;

    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = format!("file://{}", upstream.path().display());
    let local_uri = format!("file://{}", local.path().display());

    let make_batch = |start: i64, n: i64| {
        DlBatch::try_new(
            dl_schema(),
            vec![
                std::sync::Arc::new(Int64Array::from((start..start + n).collect::<Vec<i64>>())),
                std::sync::Arc::new(StringArray::from(
                    (start..start + n)
                        .map(|i| format!("row-{}", i))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch")
    };

    fn dl_schema() -> std::sync::Arc<deltalake::arrow::datatypes::Schema> {
        std::sync::Arc::new(deltalake::arrow::datatypes::Schema::new(vec![
            DlField::new("id", DlDataType::Int64, true),
            DlField::new("body", DlDataType::Utf8, true),
        ]))
    }

    // Version 0: rows 0..10. Version 1: rows 10..20.
    let mut table = CreateBuilder::new()
        .with_location(&upstream_uri)
        .with_table_name("test")
        .with_column(
            "id",
            deltalake::kernel::DataType::Primitive(deltalake::kernel::PrimitiveType::Long),
            true,
            None,
        )
        .with_column(
            "body",
            deltalake::kernel::DataType::Primitive(deltalake::kernel::PrimitiveType::String),
            true,
            None,
        )
        .await?;
    let table = table.write(vec![make_batch(0, 10)]).await?;
    table.write(vec![make_batch(10, 10)]).await?;

    // BenoDB reads the latest version.
    let table = Table::register_delta(local_uri.clone(), &upstream_uri, None).await?;
    let via_benodb = table_read_ids(&table).await?;

    // Oracle: delta-rs lists the active files; read them as plain Parquet.
    let dl_table =
        DeltaTableBuilder::from_url(url::Url::parse(&upstream_uri).map_err(anyhow::Error::msg)?)?
            .load()
            .await?;
    let mut expected = BTreeSet::new();
    for uri in dl_table.get_file_uris()? {
        let path = uri
            .strip_prefix("file://")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(&uri));
        let bytes = std::fs::read(path)?;
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
            bytes::Bytes::from(bytes),
        )?
        .build()?;
        for batch in reader {
            let batch = batch?;
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id column");
            for i in 0..col.len() {
                if col.is_valid(i) {
                    expected.insert(col.value(i));
                }
            }
        }
    }

    assert_eq!(
        via_benodb, expected,
        "delta-rs-written table must read identically"
    );

    // Time travel: delta-rs's create is a schema-only commit at version 0,
    // so the first write lands at version 1. Pinning version 1 reads exactly
    // the first write. The pinned overlay needs its own local dir: the
    // latest-version overlay already committed a manifest there.
    let pinned_local = tempfile::tempdir()?;
    let pinned = Table::register_delta(
        format!("file://{}", pinned_local.path().display()),
        &upstream_uri,
        Some(1),
    )
    .await?;
    let via_pinned = table_read_ids(&pinned).await?;
    let expected_v1: BTreeSet<i64> = (0..10).collect();
    assert_eq!(via_pinned, expected_v1, "pinned version 1 must match");
    Ok(())
}

/// `register_external` auto-detects a Delta table by its `_delta_log` and
/// routes to the Delta translator.
#[tokio::test]
async fn register_external_autodetects_delta() -> Result<()> {
    let upstream = tempfile::tempdir()?;
    let local = tempfile::tempdir()?;
    let upstream_uri = build_append_only_fixture(upstream.path())?;
    let local_uri = format!("file://{}", local.path().display());

    let table = Table::register_external(local_uri, &upstream_uri).await?;
    let via_benodb = table_read_ids(&table).await?;
    let mut expected = direct_read_ids(upstream.path(), "data/part-0.parquet")?;
    expected.extend(direct_read_ids(upstream.path(), "data/part-1.parquet")?);
    assert_eq!(via_benodb, expected, "auto-detected Delta read must match");
    Ok(())
}
