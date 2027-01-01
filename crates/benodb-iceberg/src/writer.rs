// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use anyhow::{Context, Result};

/// Iceberg V2 manifest-list Avro schema.
///
/// Every field carries a `field-id` (Iceberg spec, manifest-list schema). This
/// is **required** for external readers: PyIceberg's `AvroSchemaConversion`
/// rejects a field without a `field-id` (`Cannot convert field, missing
/// field-id`). The record is named `manifest_file` to match the spec.
pub const MANIFEST_LIST_SCHEMA_V2: &str = r#"
{
    "type": "record",
    "name": "manifest_file",
    "fields": [
        {"name": "manifest_path", "type": "string", "field-id": 500},
        {"name": "manifest_length", "type": "long", "field-id": 501},
        {"name": "partition_spec_id", "type": "int", "field-id": 502},
        {"name": "content", "type": "int", "field-id": 517, "doc": "0=data, 1=deletes"},
        {"name": "sequence_number", "type": "long", "field-id": 515, "default": 0},
        {"name": "min_sequence_number", "type": "long", "field-id": 516, "default": 0},
        {"name": "added_snapshot_id", "type": "long", "field-id": 503},
        {"name": "added_data_files_count", "type": "int", "field-id": 504},
        {"name": "existing_data_files_count", "type": "int", "field-id": 505},
        {"name": "deleted_data_files_count", "type": "int", "field-id": 506},
        {"name": "added_rows_count", "type": "long", "field-id": 512},
        {"name": "existing_rows_count", "type": "long", "field-id": 513},
        {"name": "deleted_rows_count", "type": "long", "field-id": 514},
        {"name": "partitions", "type": ["null", {
            "type": "array",
            "element-id": 508,
            "items": {
                "type": "record",
                "name": "field_summary",
                "fields": [
                    {"name": "contains_null", "type": "boolean", "field-id": 509},
                    {"name": "contains_nan", "type": ["null", "boolean"], "field-id": 518, "default": null},
                    {"name": "lower_bound", "type": ["null", "bytes"], "field-id": 510, "default": null},
                    {"name": "upper_bound", "type": ["null", "bytes"], "field-id": 511, "default": null}
                ]
            }
        }], "field-id": 507, "default": null}
    ]
}
"#;

/// Attach the Iceberg-required Avro user metadata to a manifest writer.
///
/// `ManifestReader` reads the table schema and partition spec from these keys
/// (`schema`, `partition-spec`, `partition-spec-id`) and validates
/// `format-version`/`content`. Without them external readers cannot open the
/// manifest at all, even though the Avro schema itself is correct.
fn attach_manifest_metadata<W: std::io::Write>(
    writer: &mut apache_avro::Writer<W>,
    spec: &crate::manifest_types::PartitionSpec,
    schema: &crate::manifest_types::Schema,
    content: &str,
    format_version: u8,
) -> Result<()> {
    let schema_json = serde_json::to_string(schema)?;
    // Iceberg stores the *fields array* here, not the `{"spec-id":..,"fields":..}`
    // wrapper: it parses with `PartitionSpecParser.fromJsonFields`.
    let spec_json = serde_json::to_string(&spec.fields)?;
    writer.add_user_metadata("schema".to_string(), schema_json)?;
    writer.add_user_metadata("partition-spec".to_string(), spec_json)?;
    writer.add_user_metadata("partition-spec-id".to_string(), spec.spec_id.to_string())?;
    // External V3 readers inspect this key to decide how to parse the manifest
    // entries. Hardcoding "2" made a `format-version = 3` table's manifests claim
    // to be V2, so V3-only fields (143-145) were ignored or rejected.
    writer.add_user_metadata(
        "format-version".to_string(),
        format_version.max(2).to_string(),
    )?;
    // The spec spells this key as the words "data" / "deletes". `apache/iceberg-rust`
    // parses it with a strict `FromStr` that accepts only those two strings and
    // rejects "0" / "1" with `Invalid manifest content type: 1` — which is how the
    // oracle caught this. The numeric form is still accepted by our own reader.
    let content_metadata = match content {
        "1" => "deletes",
        _ => "data",
    };
    writer.add_user_metadata("content".to_string(), content_metadata)?;
    Ok(())
}

/// Container format of a delete file, inferred from its extension.
///
/// Position deletes are Parquet, equality deletes are Avro. Anything that is
/// neither is labelled `AVRO`, matching the pre-V3 behavior for unfamiliar
/// sidecars.
fn container_format_of(path: &str) -> String {
    if path.to_ascii_lowercase().ends_with(".parquet") {
        "PARQUET".to_string()
    } else {
        "AVRO".to_string()
    }
}

/// Put an optional string into an Avro record whose field is `["null","string"]`.
fn put_optional_string(record: &mut apache_avro::types::Record, field: &str, value: Option<&str>) {
    record.put(
        field,
        match value {
            Some(v) => apache_avro::types::Value::Union(
                1,
                Box::new(apache_avro::types::Value::String(v.to_string())),
            ),
            None => apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
        },
    );
}

/// Put an optional `long` into an Avro record whose field is `["null","long"]`.
fn put_optional_long(record: &mut apache_avro::types::Record, field: &str, value: Option<i64>) {
    record.put(
        field,
        match value {
            Some(v) => {
                apache_avro::types::Value::Union(1, Box::new(apache_avro::types::Value::Long(v)))
            }
            None => apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
        },
    );
}

pub struct IcebergWriter {
    /// Table `format-version` this writer emits manifests for. `2` keeps the
    /// historical behavior; `3` enables V3 manifest metadata and the spec-shaped
    /// Deletion Vector entries.
    format_version: u8,
}

impl Default for IcebergWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// Append a single Iceberg Delete record (content = 1/2/3) to a manifest writer.
///
/// Delete files are partition-scoped and are written **once** per manifest, not
/// once per data entry. They go into their own manifest (see
/// [`IcebergWriter::write_delete_manifest`]): Iceberg requires one content type
/// per manifest, so data and delete entries cannot share one.
///
/// `status` is `1` (ADDED) for a file first added by this snapshot and `0`
/// (EXISTING) for one carried over from an earlier snapshot. The spec requires
/// EXISTING entries to leave `snapshot_id` null; the id is inherited from the
/// manifest metadata for ADDED entries.
fn append_delete_record<W: std::io::Write>(
    writer: &mut apache_avro::Writer<W>,
    avro_schema: &apache_avro::Schema,
    partition_spec: &crate::manifest_types::PartitionSpec,
    schema: &crate::manifest_types::Schema,
    del_file: &crate::manifest_types::DeleteFile,
    status: i32,
    snapshot_id: Option<i64>,
    seq_num: i64,
) -> Result<()> {
    let mut record = apache_avro::types::Record::new(avro_schema)
        .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;
    record.put("status", apache_avro::types::Value::Int(status));
    record.put(
        "snapshot_id",
        match (status, snapshot_id) {
            (1, Some(id)) => {
                apache_avro::types::Value::Union(1, Box::new(apache_avro::types::Value::Long(id)))
            }
            _ => apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
        },
    );
    record.put(
        "sequence_number",
        apache_avro::types::Value::Union(1, Box::new(apache_avro::types::Value::Long(seq_num))),
    );
    record.put(
        "file_sequence_number",
        apache_avro::types::Value::Union(1, Box::new(apache_avro::types::Value::Long(seq_num))),
    );

    let data_file_schema = match avro_schema {
        apache_avro::Schema::Record(r) => {
            &r.fields
                .iter()
                .find(|f| f.name == "data_file")
                .context("Missing data_file")?
                .schema
        }
        _ => unreachable!(),
    };
    let mut data_file = apache_avro::types::Record::new(data_file_schema)
        .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;

    // Iceberg V3 codes a Deletion Vector as a POSITION_DELETES entry (`content = 1`)
    // whose `file_format` is `PUFFIN` and whose fields 143-145 locate the blob inside
    // the Puffin container. The custom `content = 3` code is only accepted on read now
    // (see `crate::manifest`) so tables written by earlier builds still
    // resolve.
    let (content_id, delete_format) = match &del_file.content {
        crate::manifest_types::DeleteContent::Position => {
            (1, container_format_of(&del_file.file_path))
        }
        crate::manifest_types::DeleteContent::Equality { .. } => {
            (2, container_format_of(&del_file.file_path))
        }
        crate::manifest_types::DeleteContent::DeletionVector { .. } => (1, "PUFFIN".to_string()),
    };

    data_file.put("content", apache_avro::types::Value::Int(content_id));
    data_file.put(
        "file_path",
        apache_avro::types::Value::String(del_file.file_path.clone()),
    );
    // The manifest must declare the actual container format or clients pick the
    // wrong reader: position deletes are Parquet, equality deletes are Avro, and
    // V3 deletion vectors are Puffin blobs.
    data_file.put(
        "file_format",
        apache_avro::types::Value::String(delete_format),
    );
    data_file.put(
        "record_count",
        apache_avro::types::Value::Long(del_file.record_count),
    );
    data_file.put(
        "file_size_in_bytes",
        apache_avro::types::Value::Long(del_file.file_size_bytes),
    );

    data_file.put(
        "column_sizes",
        apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
    );
    data_file.put(
        "value_counts",
        apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
    );
    data_file.put(
        "null_value_counts",
        apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
    );
    data_file.put(
        "nan_value_counts",
        apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
    );
    data_file.put(
        "lower_bounds",
        apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
    );
    data_file.put(
        "upper_bounds",
        apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
    );

    let partition_record_values = build_partition_avro_record(
        &partition_values_in_spec_order(&del_file.partition_values, partition_spec),
        partition_spec,
        schema,
    );
    data_file.put(
        "partition",
        apache_avro::types::Value::Record(partition_record_values),
    );

    if let crate::manifest_types::DeleteContent::Equality { equality_ids } = &del_file.content {
        let avro_ids: Vec<apache_avro::types::Value> = equality_ids
            .iter()
            .map(|&i| apache_avro::types::Value::Int(i))
            .collect();
        data_file.put(
            "equality_ids",
            apache_avro::types::Value::Union(
                1,
                Box::new(apache_avro::types::Value::Array(avro_ids)),
            ),
        );
    } else {
        data_file.put(
            "equality_ids",
            apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
        );
    }

    // V3 deletion-vector coordinates (fields 143-145). Always written so the
    // record resolves; null for every non-DV delete type.
    match &del_file.content {
        crate::manifest_types::DeleteContent::DeletionVector {
            puffin_file_path: _,
            referenced_data_file,
            content_offset,
            content_size_in_bytes,
        } => {
            put_optional_string(
                &mut data_file,
                "referenced_data_file",
                referenced_data_file.as_deref(),
            );
            put_optional_long(&mut data_file, "content_offset", Some(*content_offset));
            put_optional_long(
                &mut data_file,
                "content_size_in_bytes",
                Some(*content_size_in_bytes),
            );
        }
        _ => {
            put_optional_string(&mut data_file, "referenced_data_file", None);
            put_optional_long(&mut data_file, "content_offset", None);
            put_optional_long(&mut data_file, "content_size_in_bytes", None);
        }
    }

    record.put("data_file", data_file);
    writer.append(record)?;
    Ok(())
}

/// Serialized manifest chunk returned by [`IcebergWriter::write_manifest_chunks`]:
/// `(bytes, added_files, existing_files, added_rows, existing_rows, partition_stats)`.
pub type ManifestChunk = (
    Vec<u8>,
    usize,
    usize,
    i64,
    i64,
    std::collections::HashMap<String, crate::manifest_types::ColumnStats>,
);

impl IcebergWriter {
    /// Writer for Iceberg V3 manifests (the default).
    pub fn new() -> Self {
        Self { format_version: 3 }
    }

    /// Writer for a specific table `format-version`.
    ///
    /// Versions below 2 are clamped to 2: V1 manifests predate the `content`
    /// metadata key and nothing in this engine writes them.
    pub fn with_format_version(format_version: i32) -> Self {
        Self {
            format_version: u8::try_from(format_version).unwrap_or(2).max(2),
        }
    }

    /// The `format-version` stamped into this writer's manifest metadata.
    pub fn format_version(&self) -> u8 {
        self.format_version
    }

    /// Write a Manifest List (snap-*.avro)
    pub fn write_manifest_list(
        &self,
        entries: &[crate::manifest_types::ManifestListEntry],
        partition_spec: &crate::manifest_types::PartitionSpec,
    ) -> Result<Vec<u8>> {
        let schema = apache_avro::Schema::parse_str(MANIFEST_LIST_SCHEMA_V2)?;
        let mut writer = apache_avro::Writer::new(&schema, Vec::new());

        for entry in entries {
            let mut record = apache_avro::types::Record::new(&schema)
                .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;
            record.put("manifest_path", entry.manifest_path.clone());
            record.put("manifest_length", entry.manifest_length);
            record.put("partition_spec_id", entry.partition_spec_id);
            record.put("content", entry.content);
            record.put("sequence_number", entry.sequence_number);
            record.put("min_sequence_number", entry.min_sequence_number);
            record.put("added_snapshot_id", entry.added_snapshot_id);
            record.put("added_data_files_count", entry.added_files_count);
            record.put("existing_data_files_count", entry.existing_files_count);
            record.put("deleted_data_files_count", entry.deleted_files_count);
            record.put("added_rows_count", entry.added_rows_count);
            record.put("existing_rows_count", entry.existing_rows_count);
            record.put("deleted_rows_count", entry.deleted_rows_count);

            // Partition field summaries, in partition-spec field order, with the
            // Iceberg single-value binary encoding for the bounds (spec:
            // manifest-lists `partitions`). Readers prune manifest files with
            // these before decoding any entry (#157).
            let union_opt_bytes = |b: Option<Vec<u8>>| match b {
                Some(bytes) => apache_avro::types::Value::Union(
                    1,
                    Box::new(apache_avro::types::Value::Bytes(bytes)),
                ),
                None => {
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null))
                }
            };
            let partition_summaries: Vec<apache_avro::types::Value> = partition_spec
                .fields
                .iter()
                .map(|pf| {
                    let (contains_null, lower_bound, upper_bound) =
                        match entry.partition_stats.get(&pf.name) {
                            Some(stats) => (
                                stats.null_count > 0,
                                stats
                                    .min
                                    .as_ref()
                                    .and_then(crate::value::encode_iceberg_value),
                                stats
                                    .max
                                    .as_ref()
                                    .and_then(crate::value::encode_iceberg_value),
                            ),
                            // Unknown summary: "may contain anything" so no
                            // reader prunes on it.
                            None => (true, None, None),
                        };
                    apache_avro::types::Value::Record(vec![
                        (
                            "contains_null".to_string(),
                            apache_avro::types::Value::Boolean(contains_null),
                        ),
                        (
                            "contains_nan".to_string(),
                            apache_avro::types::Value::Union(
                                0,
                                Box::new(apache_avro::types::Value::Null),
                            ),
                        ),
                        ("lower_bound".to_string(), union_opt_bytes(lower_bound)),
                        ("upper_bound".to_string(), union_opt_bytes(upper_bound)),
                    ])
                })
                .collect();

            if partition_summaries.is_empty() {
                record.put(
                    "partitions",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
            } else {
                record.put(
                    "partitions",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::Array(partition_summaries)),
                    ),
                );
            }

            writer.append(record)?;
        }

        Ok(writer.into_inner()?)
    }

    /// Write a Manifest File (*.avro)
    pub fn write_manifest_file(
        &self,
        entries: &[crate::types::IcebergManifestEntry],
        partition_spec: &crate::manifest_types::PartitionSpec,
        schema: &crate::manifest_types::Schema,
        snapshot_id: i64,
        seq_num: i64,
    ) -> Result<Vec<u8>> {
        // 1. Generate Schema based on Partition Spec
        // Keep the table schema reachable after the Avro schema shadows `schema`.
        let table_schema = schema;
        let schema_json = self.generate_manifest_schema(partition_spec, table_schema);
        let schema = apache_avro::Schema::parse_str(&schema_json)?;
        let mut writer = apache_avro::Writer::new(&schema, Vec::new());
        attach_manifest_metadata(
            &mut writer,
            partition_spec,
            table_schema,
            "data",
            self.format_version,
        )?;

        for entry in entries {
            let mut record = apache_avro::types::Record::new(&schema)
                .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;
            // Entry lineage (Iceberg spec): a file carried over from an earlier
            // manifest stays EXISTING with its original snapshot/sequence
            // numbers; only new files are ADDED and stamped with this snapshot
            // (#157 follow-up).
            let entry_snapshot_id = entry.snapshot_id.unwrap_or(snapshot_id);
            let entry_seq = entry.sequence_number.unwrap_or(seq_num);
            let entry_file_seq = entry.file_sequence_number.unwrap_or(entry_seq);
            record.put("status", apache_avro::types::Value::Int(entry.status));
            record.put(
                "snapshot_id",
                apache_avro::types::Value::Union(
                    1,
                    Box::new(apache_avro::types::Value::Long(entry_snapshot_id)),
                ),
            );
            record.put(
                "sequence_number",
                apache_avro::types::Value::Union(
                    1,
                    Box::new(apache_avro::types::Value::Long(entry_seq)),
                ),
            );
            record.put(
                "file_sequence_number",
                apache_avro::types::Value::Union(
                    1,
                    Box::new(apache_avro::types::Value::Long(entry_file_seq)),
                ),
            );

            let data_file_schema = match &schema {
                apache_avro::Schema::Record(r) => {
                    &r.fields
                        .iter()
                        .find(|f| f.name == "data_file")
                        .context("Missing data_file")?
                        .schema
                }
                _ => unreachable!(),
            };
            let mut data_file = apache_avro::types::Record::new(data_file_schema)
                .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;

            data_file.put("content", apache_avro::types::Value::Int(0)); // 0=Data
            data_file.put(
                "file_path",
                apache_avro::types::Value::String(entry.data_file.file_path.clone()),
            );
            data_file.put(
                "file_format",
                apache_avro::types::Value::String("PARQUET".to_string()),
            );
            data_file.put(
                "record_count",
                apache_avro::types::Value::Long(entry.data_file.record_count),
            );
            data_file.put(
                "file_size_in_bytes",
                apache_avro::types::Value::Long(entry.data_file.file_size_in_bytes),
            );

            // Statistics (Unions)
            data_file.put(
                "column_sizes",
                apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
            );
            data_file.put(
                "value_counts",
                apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
            );
            data_file.put(
                "null_value_counts",
                stat_map_avro(&entry.data_file.null_value_counts, |v| {
                    apache_avro::types::Value::Long(*v)
                }),
            );
            data_file.put(
                "nan_value_counts",
                apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
            );
            data_file.put(
                "lower_bounds",
                stat_map_avro(&entry.data_file.lower_bounds, |b| {
                    apache_avro::types::Value::Bytes(b.clone())
                }),
            );
            data_file.put(
                "upper_bounds",
                stat_map_avro(&entry.data_file.upper_bounds, |b| {
                    apache_avro::types::Value::Bytes(b.clone())
                }),
            );

            // Partition Data
            let partition_record_values = build_partition_avro_record(
                &entry.data_file.partition,
                partition_spec,
                table_schema,
            );
            data_file.put(
                "partition",
                apache_avro::types::Value::Record(partition_record_values),
            );
            data_file.put(
                "equality_ids",
                apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
            );

            // Populate index_files if present
            if let Some(index_json) = &entry.data_file.index_files {
                data_file.put(
                    "index_files",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::String(index_json.clone())),
                    ),
                );
            } else {
                data_file.put(
                    "index_files",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
            }

            if let Some(chk) = &entry.data_file.file_checksum {
                data_file.put(
                    "file_checksum",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::String(chk.clone())),
                    ),
                );
            } else {
                data_file.put(
                    "file_checksum",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
            }

            if let Some(fid) = entry.data_file.first_row_id {
                data_file.put(
                    "first_row_id",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::Long(fid)),
                    ),
                );
            } else {
                data_file.put(
                    "first_row_id",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
            }

            // V3 deletion-vector coordinates are null on data entries.
            put_optional_string(&mut data_file, "referenced_data_file", None);
            put_optional_long(&mut data_file, "content_offset", None);
            put_optional_long(&mut data_file, "content_size_in_bytes", None);

            record.put("data_file", data_file);
            writer.append(record)?;

            // Write associated Delete Files
            for del_file in &entry.delete_files {
                let mut record = apache_avro::types::Record::new(&schema)
                    .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;
                record.put("status", apache_avro::types::Value::Int(1)); // 1=ADDED
                record.put(
                    "snapshot_id",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::Long(snapshot_id)),
                    ),
                );
                record.put(
                    "sequence_number",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::Long(seq_num)),
                    ),
                );
                record.put(
                    "file_sequence_number",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::Long(seq_num)),
                    ),
                );

                let data_file_schema = match &schema {
                    apache_avro::Schema::Record(r) => {
                        &r.fields
                            .iter()
                            .find(|f| f.name == "data_file")
                            .context("Missing data_file")?
                            .schema
                    }
                    _ => unreachable!(),
                };
                let mut data_file = apache_avro::types::Record::new(data_file_schema)
                    .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;

                let content_id = match del_file.content {
                    crate::manifest_types::DeleteContent::Position => 1,
                    crate::manifest_types::DeleteContent::Equality { .. } => 2,
                    crate::manifest_types::DeleteContent::DeletionVector { .. } => 3,
                };

                data_file.put("content", apache_avro::types::Value::Int(content_id));
                data_file.put(
                    "file_path",
                    apache_avro::types::Value::String(del_file.file_path.clone()),
                );
                // Delete files may be Avro (equality deletes) or Parquet (position
                // deletes); the manifest must declare the actual container format.
                let delete_format = if del_file
                    .file_path
                    .to_ascii_lowercase()
                    .ends_with(".parquet")
                {
                    "PARQUET"
                } else {
                    "AVRO"
                };
                data_file.put(
                    "file_format",
                    apache_avro::types::Value::String(delete_format.to_string()),
                );
                data_file.put(
                    "record_count",
                    apache_avro::types::Value::Long(del_file.record_count),
                );
                data_file.put(
                    "file_size_in_bytes",
                    apache_avro::types::Value::Long(del_file.file_size_bytes),
                );

                // Statistics (Unions)
                data_file.put(
                    "column_sizes",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
                data_file.put(
                    "value_counts",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
                data_file.put(
                    "null_value_counts",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
                data_file.put(
                    "nan_value_counts",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
                data_file.put(
                    "lower_bounds",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
                data_file.put(
                    "upper_bounds",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );

                // Use Delete File's partition values (or inherit from parent if empty?)
                // DeleteFile has partition_values.
                let partition_record_values = build_partition_avro_record(
                    &partition_values_in_spec_order(&del_file.partition_values, partition_spec),
                    partition_spec,
                    table_schema,
                );
                data_file.put(
                    "partition",
                    apache_avro::types::Value::Record(partition_record_values),
                );

                // Equality IDs
                if let crate::manifest_types::DeleteContent::Equality { equality_ids } =
                    &del_file.content
                {
                    let avro_ids: Vec<apache_avro::types::Value> = equality_ids
                        .iter()
                        .map(|&i| apache_avro::types::Value::Int(i))
                        .collect();
                    data_file.put(
                        "equality_ids",
                        apache_avro::types::Value::Union(
                            1,
                            Box::new(apache_avro::types::Value::Array(avro_ids)),
                        ),
                    );
                } else {
                    data_file.put(
                        "equality_ids",
                        apache_avro::types::Value::Union(
                            0,
                            Box::new(apache_avro::types::Value::Null),
                        ),
                    );
                }

                record.put("data_file", data_file);
                writer.append(record)?;
            }
        }

        Ok(writer.into_inner()?)
    }

    /// Write Manifest Files dynamically chunked by byte size (e.g. 8MB)
    ///
    /// Data entries only. Delete files are written by
    /// [`IcebergWriter::write_delete_manifest`] because Iceberg requires a
    /// manifest to contain a single content type.
    /// Returns `(bytes, added_files, existing_files, added_rows, existing_rows,
    /// partition_stats)` per chunk.
    pub fn write_manifest_chunks(
        &self,
        entries: &[crate::types::IcebergManifestEntry],
        partition_spec: &crate::manifest_types::PartitionSpec,
        schema: &crate::manifest_types::Schema,
        snapshot_id: i64,
        seq_num: i64,
        target_size_bytes: usize,
    ) -> Result<Vec<ManifestChunk>> {
        let schema_json = self.generate_manifest_schema(partition_spec, schema);
        let avro_schema = apache_avro::Schema::parse_str(&schema_json)?;

        let mut chunks = Vec::new();
        let mut current_added_files = 0usize;
        let mut current_existing_files = 0usize;
        let mut current_added_rows = 0i64;
        let mut current_existing_rows = 0i64;
        let mut current_partition_stats: std::collections::HashMap<
            String,
            crate::manifest_types::ColumnStats,
        > = std::collections::HashMap::new();

        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone)]
        struct ByteTracker<W: std::io::Write> {
            inner: W,
            written: Arc<AtomicUsize>,
        }
        impl<W: std::io::Write> std::io::Write for ByteTracker<W> {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                let n = self.inner.write(buf)?;
                self.written.fetch_add(n, Ordering::Relaxed);
                Ok(n)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.inner.flush()
            }
        }

        let written = Arc::new(AtomicUsize::new(0));
        let mut writer = apache_avro::Writer::new(
            &avro_schema,
            ByteTracker {
                inner: Vec::new(),
                written: written.clone(),
            },
        );
        attach_manifest_metadata(
            &mut writer,
            partition_spec,
            schema,
            "0",
            self.format_version,
        )?;

        for entry in entries {
            let mut record = apache_avro::types::Record::new(&avro_schema)
                .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;
            // Entry lineage (Iceberg spec): a file carried over from an earlier
            // manifest stays EXISTING with its original snapshot/sequence
            // numbers; only new files are ADDED and stamped with this snapshot
            // (#157 follow-up).
            let entry_snapshot_id = entry.snapshot_id.unwrap_or(snapshot_id);
            let entry_seq = entry.sequence_number.unwrap_or(seq_num);
            let entry_file_seq = entry.file_sequence_number.unwrap_or(entry_seq);
            record.put("status", apache_avro::types::Value::Int(entry.status));
            record.put(
                "snapshot_id",
                apache_avro::types::Value::Union(
                    1,
                    Box::new(apache_avro::types::Value::Long(entry_snapshot_id)),
                ),
            );
            record.put(
                "sequence_number",
                apache_avro::types::Value::Union(
                    1,
                    Box::new(apache_avro::types::Value::Long(entry_seq)),
                ),
            );
            record.put(
                "file_sequence_number",
                apache_avro::types::Value::Union(
                    1,
                    Box::new(apache_avro::types::Value::Long(entry_file_seq)),
                ),
            );

            let data_file_schema = match &avro_schema {
                apache_avro::Schema::Record(r) => {
                    &r.fields
                        .iter()
                        .find(|f| f.name == "data_file")
                        .context("Missing data_file")?
                        .schema
                }
                _ => unreachable!(),
            };
            let mut data_file = apache_avro::types::Record::new(data_file_schema)
                .ok_or_else(|| anyhow::anyhow!("Failed to create Record"))?;

            data_file.put("content", apache_avro::types::Value::Int(0));
            data_file.put(
                "file_path",
                apache_avro::types::Value::String(entry.data_file.file_path.clone()),
            );
            data_file.put(
                "file_format",
                apache_avro::types::Value::String("PARQUET".to_string()),
            );
            data_file.put(
                "record_count",
                apache_avro::types::Value::Long(entry.data_file.record_count),
            );
            data_file.put(
                "file_size_in_bytes",
                apache_avro::types::Value::Long(entry.data_file.file_size_in_bytes),
            );

            data_file.put(
                "column_sizes",
                apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
            );
            data_file.put(
                "value_counts",
                apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
            );
            // Per-column bounds and null counts, from the spec's field-id
            // keyed maps. The reader reconstructs `column_stats` from these
            // three, so an absent map writes Null and the planner's
            // stats-pruning branch has nothing to work on.
            data_file.put(
                "null_value_counts",
                stat_map_avro(&entry.data_file.null_value_counts, |v| {
                    apache_avro::types::Value::Long(*v)
                }),
            );
            data_file.put(
                "nan_value_counts",
                apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
            );
            data_file.put(
                "lower_bounds",
                stat_map_avro(&entry.data_file.lower_bounds, |b| {
                    apache_avro::types::Value::Bytes(b.clone())
                }),
            );
            data_file.put(
                "upper_bounds",
                stat_map_avro(&entry.data_file.upper_bounds, |b| {
                    apache_avro::types::Value::Bytes(b.clone())
                }),
            );

            let partition_record_values =
                build_partition_avro_record(&entry.data_file.partition, partition_spec, schema);
            data_file.put(
                "partition",
                apache_avro::types::Value::Record(partition_record_values),
            );
            data_file.put(
                "equality_ids",
                apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
            );

            if let Some(index_json) = &entry.data_file.index_files {
                data_file.put(
                    "index_files",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::String(index_json.clone())),
                    ),
                );
            } else {
                data_file.put(
                    "index_files",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
            }

            if let Some(chk) = &entry.data_file.file_checksum {
                data_file.put(
                    "file_checksum",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::String(chk.clone())),
                    ),
                );
            } else {
                data_file.put(
                    "file_checksum",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
            }

            if let Some(fid) = entry.data_file.first_row_id {
                data_file.put(
                    "first_row_id",
                    apache_avro::types::Value::Union(
                        1,
                        Box::new(apache_avro::types::Value::Long(fid)),
                    ),
                );
            } else {
                data_file.put(
                    "first_row_id",
                    apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
                );
            }

            // V3 deletion-vector coordinates are null on data entries.
            put_optional_string(&mut data_file, "referenced_data_file", None);
            put_optional_long(&mut data_file, "content_offset", None);
            put_optional_long(&mut data_file, "content_size_in_bytes", None);

            record.put("data_file", data_file);
            writer.append(record)?;
            if entry.status == 0 {
                current_existing_files += 1;
                current_existing_rows += entry.data_file.record_count;
            } else {
                current_added_files += 1;
                current_added_rows += entry.data_file.record_count;
            }

            // Per-manifest partition summaries (min/max per partition field),
            // reported in the manifest list so readers can prune manifest files
            // before decoding entries (#157).
            for (pi, pv) in entry.data_file.partition.iter().enumerate() {
                let Some(pf) = partition_spec.fields.get(pi) else {
                    continue;
                };
                if pv.is_null() {
                    current_partition_stats
                        .entry(pf.name.clone())
                        .or_default()
                        .null_count += 1;
                    continue;
                }
                let mv = crate::value::json_to_manifest_value(pv);
                let st = current_partition_stats.entry(pf.name.clone()).or_default();
                st.min = Some(match st.min.take() {
                    Some(prev) if !crate::value::manifest_value_lt(&mv, &prev) => prev,
                    _ => mv.clone(),
                });
                st.max = Some(match st.max.take() {
                    Some(prev) if !crate::value::manifest_value_lt(&prev, &mv) => prev,
                    _ => mv,
                });
            }

            writer.flush()?;
            if written.load(Ordering::Relaxed) >= target_size_bytes {
                let tracker = writer.into_inner()?;
                chunks.push((
                    tracker.inner,
                    current_added_files,
                    current_existing_files,
                    current_added_rows,
                    current_existing_rows,
                    std::mem::take(&mut current_partition_stats),
                ));

                written.store(0, Ordering::Relaxed);
                writer = apache_avro::Writer::new(
                    &avro_schema,
                    ByteTracker {
                        inner: Vec::new(),
                        written: written.clone(),
                    },
                );
                attach_manifest_metadata(
                    &mut writer,
                    partition_spec,
                    schema,
                    "0",
                    self.format_version,
                )?;
                current_added_files = 0;
                current_existing_files = 0;
                current_added_rows = 0;
                current_existing_rows = 0;
            }
        }

        if current_added_files + current_existing_files > 0 {
            writer.flush()?;
            let tracker = writer.into_inner()?;
            chunks.push((
                tracker.inner,
                current_added_files,
                current_existing_files,
                current_added_rows,
                current_existing_rows,
                std::mem::take(&mut current_partition_stats),
            ));
        }

        Ok(chunks)
    }

    /// Write delete files as their own manifest, declaring `content = 1`.
    ///
    /// Returns `None` when there are no delete files, so callers can skip the
    /// manifest-list entry entirely. Also returns `(added, existing)` counts so
    /// the manifest-list entry reports the spec's `added_files_count` /
    /// `existing_files_count` accurately.
    ///
    /// `previous_paths` is the delete set of the parent snapshot. Files already
    /// in it are emitted with status EXISTING and a null `snapshot_id`; only
    /// genuinely new files are ADDED. Re-labelling every delete file as ADDED on
    /// each commit would claim the same file was added by multiple snapshots.
    pub fn write_delete_manifest(
        &self,
        delete_files: &[crate::manifest_types::DeleteFile],
        previous_paths: &std::collections::HashSet<String>,
        partition_spec: &crate::manifest_types::PartitionSpec,
        schema: &crate::manifest_types::Schema,
        snapshot_id: i64,
        seq_num: i64,
    ) -> Result<Option<(Vec<u8>, usize, usize)>> {
        if delete_files.is_empty() {
            return Ok(None);
        }

        let schema_json = self.generate_manifest_schema(partition_spec, schema);
        let avro_schema = apache_avro::Schema::parse_str(&schema_json)?;
        let mut writer = apache_avro::Writer::new(&avro_schema, Vec::new());
        attach_manifest_metadata(
            &mut writer,
            partition_spec,
            schema,
            "1",
            self.format_version,
        )?;

        let mut added = 0usize;
        let mut existing = 0usize;
        for delete_file in delete_files {
            let is_existing = previous_paths.contains(&delete_file.file_path);
            if is_existing {
                existing += 1;
            } else {
                added += 1;
            }
            append_delete_record(
                &mut writer,
                &avro_schema,
                partition_spec,
                schema,
                delete_file,
                if is_existing { 0 } else { 1 },
                if is_existing { None } else { Some(snapshot_id) },
                seq_num,
            )?;
        }

        writer.flush()?;
        Ok(Some((writer.into_inner()?, added, existing)))
    }

    fn generate_manifest_schema(
        &self,
        spec: &crate::manifest_types::PartitionSpec,
        schema: &crate::manifest_types::Schema,
    ) -> String {
        let mut partition_fields = Vec::new();
        for (idx, field) in spec.fields.iter().enumerate() {
            let type_str = partition_field_avro_type(field, schema);
            // Partition struct fields carry the partition spec's field id
            // (spec default: 1000 + position). Avro `field-id` is required by
            // external readers (PyIceberg).
            let field_id = field.field_id.unwrap_or(1000 + idx as i32);
            partition_fields.push(format!(
                r#"{{"name": "{}", "type": {}, "field-id": {}, "default": null}}"#,
                field.name, type_str, field_id
            ));
        }
        let partition_fields_json = partition_fields.join(",");

        format!(
            r#"
{{
    "type": "record",
    "name": "manifest_entry",
    "fields": [
        {{"name": "status", "type": "int", "field-id": 0, "doc": "0=EXISTING, 1=ADDED, 2=DELETED"}},
        {{"name": "snapshot_id", "type": ["null", "long"], "field-id": 1, "default": null}},
        {{"name": "sequence_number", "type": ["null", "long"], "field-id": 3, "default": null}},
        {{"name": "file_sequence_number", "type": ["null", "long"], "field-id": 4, "default": null}},
        {{"name": "data_file", "type": {{
            "type": "record",
            "name": "r2",
            "fields": [
                {{"name": "content", "type": "int", "field-id": 134, "doc": "0=DATA, 1=POSITION DELETES, 2=EQUALITY DELETES"}},
                {{"name": "file_path", "type": "string", "field-id": 100}},
                {{"name": "file_format", "type": "string", "field-id": 101}},
                {{"name": "partition", "type": {{
                    "type": "record",
                    "name": "r102",
                    "fields": [{}]
                }}, "field-id": 102}},

                {{"name": "record_count", "type": "long", "field-id": 103}},
                {{"name": "file_size_in_bytes", "type": "long", "field-id": 104}},
                {{"name": "column_sizes", "type": ["null", {{"type": "array", "logicalType": "map", "items": {{"type": "record", "name": "k117_v118", "fields": [{{"name":"key", "type":"int", "field-id": 117}}, {{"name":"value", "type":"long", "field-id": 118}}]}}}}], "field-id": 108, "default": null}},
                {{"name": "value_counts", "type": ["null", {{"type": "array", "logicalType": "map", "items": {{"type": "record", "name": "k119_v120", "fields": [{{"name":"key", "type":"int", "field-id": 119}}, {{"name":"value", "type":"long", "field-id": 120}}]}}}}], "field-id": 109, "default": null}},
                {{"name": "null_value_counts", "type": ["null", {{"type": "array", "logicalType": "map", "items": {{"type": "record", "name": "k121_v122", "fields": [{{"name":"key", "type":"int", "field-id": 121}}, {{"name":"value", "type":"long", "field-id": 122}}]}}}}], "field-id": 110, "default": null}},
                {{"name": "nan_value_counts", "type": ["null", {{"type": "array", "logicalType": "map", "items": {{"type": "record", "name": "k138_v139", "fields": [{{"name":"key", "type":"int", "field-id": 138}}, {{"name":"value", "type":"long", "field-id": 139}}]}}}}], "field-id": 137, "default": null}},
                {{"name": "lower_bounds", "type": ["null", {{"type": "array", "logicalType": "map", "items": {{"type": "record", "name": "k126_v127", "fields": [{{"name":"key", "type":"int", "field-id": 126}}, {{"name":"value", "type":"bytes", "field-id": 127}}]}}}}], "field-id": 125, "default": null}},
                {{"name": "upper_bounds", "type": ["null", {{"type": "array", "logicalType": "map", "items": {{"type": "record", "name": "k129_v130", "fields": [{{"name":"key", "type":"int", "field-id": 129}}, {{"name":"value", "type":"bytes", "field-id": 130}}]}}}}], "field-id": 128, "default": null}},
                {{"name": "equality_ids", "type": ["null", {{"type": "array", "element-id": 136, "items": "int"}}], "field-id": 135, "default": null}},
                {{"name": "index_files", "type": ["null", "string"], "field-id": 1000, "default": null}},
                {{"name": "file_checksum", "type": ["null", "string"], "field-id": 1001, "default": null}},
                {{"name": "first_row_id", "type": ["null", "long"], "field-id": 142, "default": null}},
                {{"name": "referenced_data_file", "type": ["null", "string"], "field-id": 143, "default": null}},
                {{"name": "content_offset", "type": ["null", "long"], "field-id": 144, "default": null}},
                {{"name": "content_size_in_bytes", "type": ["null", "long"], "field-id": 145, "default": null}}
            ]
        }}, "field-id": 2}}
    ]
}}
"#,
            partition_fields_json
        )
    }
}

/// Write a spec stat map (field id to value) as the Avro key/value list the
/// Iceberg manifest schema declares: `Union(1, Array)` when non-empty,
/// `Union(0, Null)` when absent or empty.
fn stat_map_avro<V: Clone>(
    map: &Option<std::collections::HashMap<i32, V>>,
    to_value: impl Fn(&V) -> apache_avro::types::Value,
) -> apache_avro::types::Value {
    match map {
        Some(m) if !m.is_empty() => {
            let items: Vec<apache_avro::types::Value> = m
                .iter()
                .map(|(id, v)| {
                    apache_avro::types::Value::Record(vec![
                        ("key".to_string(), apache_avro::types::Value::Int(*id)),
                        ("value".to_string(), to_value(v)),
                    ])
                })
                .collect();
            apache_avro::types::Value::Union(1, Box::new(apache_avro::types::Value::Array(items)))
        }
        _ => apache_avro::types::Value::Union(0, Box::new(apache_avro::types::Value::Null)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartitionAvroKind {
    Boolean,
    Int,
    Date,
    Long,
    TimeMicros,
    TimestampMicros,
    TimestampNanos,
    Float,
    Double,
    Bytes,
    String,
}

impl PartitionAvroKind {
    fn avro_type_str(self) -> &'static str {
        match self {
            Self::Boolean => r#"["null", "boolean"]"#,
            Self::Int => r#"["null", "int"]"#,
            Self::Date => r#"["null", {"type": "int", "logicalType": "date"}]"#,
            Self::Long => r#"["null", "long"]"#,
            Self::TimeMicros => r#"["null", {"type": "long", "logicalType": "time-micros"}]"#,
            Self::TimestampMicros => {
                r#"["null", {"type": "long", "logicalType": "timestamp-micros"}]"#
            }
            Self::TimestampNanos => r#"["null", "long"]"#,
            Self::Float => r#"["null", "float"]"#,
            Self::Double => r#"["null", "double"]"#,
            Self::Bytes => r#"["null", "bytes"]"#,
            Self::String => r#"["null", "string"]"#,
        }
    }

    fn json_to_avro_union(self, val: &serde_json::Value) -> apache_avro::types::Value {
        use apache_avro::types::Value as AvroValue;
        if val.is_null() {
            return AvroValue::Union(0, Box::new(AvroValue::Null));
        }
        let parse_i64 = || {
            val.as_i64()
                .or_else(|| val.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
        };
        let parse_f64 = || {
            val.as_f64()
                .or_else(|| val.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
        };
        let inner = match self {
            Self::Boolean => val
                .as_bool()
                .or_else(|| val.as_str().and_then(|s| s.trim().parse::<bool>().ok()))
                .map(AvroValue::Boolean),
            Self::Int => parse_i64().map(|v| AvroValue::Int(v as i32)),
            Self::Date => parse_i64().map(|v| AvroValue::Date(v as i32)),
            Self::Long => parse_i64().map(AvroValue::Long),
            Self::TimeMicros => parse_i64().map(AvroValue::TimeMicros),
            Self::TimestampMicros => parse_i64().map(AvroValue::TimestampMicros),
            Self::TimestampNanos => parse_i64().map(AvroValue::Long),
            Self::Float => parse_f64().map(|v| AvroValue::Float(v as f32)),
            Self::Double => parse_f64().map(AvroValue::Double),
            Self::Bytes => val
                .as_array()
                .map(|arr| {
                    let bytes: Vec<u8> = arr
                        .iter()
                        .filter_map(|x| x.as_u64().map(|b| b as u8))
                        .collect();
                    AvroValue::Bytes(bytes)
                })
                .or_else(|| {
                    val.as_str()
                        .map(|s| AvroValue::Bytes(s.as_bytes().to_vec()))
                }),
            Self::String => Some(AvroValue::String(match val.as_str() {
                Some(s) => s.to_string(),
                None => val.to_string(),
            })),
        };
        match inner {
            Some(v) => AvroValue::Union(1, Box::new(v)),
            None => AvroValue::Union(0, Box::new(AvroValue::Null)),
        }
    }
}

fn partition_field_avro_kind(
    field: &crate::manifest_types::PartitionField,
    schema: &crate::manifest_types::Schema,
) -> PartitionAvroKind {
    let t = field.transform.trim().to_ascii_lowercase();

    if t == "day" {
        return PartitionAvroKind::Date;
    }
    if t == "year" || t == "month" || t == "hour" {
        return PartitionAvroKind::Int;
    }
    if t.starts_with("bucket(") || t.starts_with("bucket[") {
        return PartitionAvroKind::Int;
    }

    // identity / void / truncate(...) preserve the source column's primitive type.
    let source_id = field.source_ids.first().copied().or(field.source_id);
    let resolved = source_id
        .and_then(|id| schema.fields.iter().find(|f| f.id == id))
        .or_else(|| schema.fields.iter().find(|sf| sf.name == field.name));

    let type_norm = resolved
        .map(|f| f.type_str.trim().to_ascii_lowercase())
        .unwrap_or_default();

    match type_norm.as_str() {
        "int32" | "int" | "int16" | "short" | "int8" | "byte" | "uint8" | "uint16" | "uint32" => {
            PartitionAvroKind::Int
        }
        "int64" | "long" | "uint64" | "ulong" | "date64" => PartitionAvroKind::Long,
        "float32" | "float" => PartitionAvroKind::Float,
        "float64" | "double" => PartitionAvroKind::Double,
        "boolean" | "bool" => PartitionAvroKind::Boolean,
        "date" | "date32" => PartitionAvroKind::Date,
        "time" => PartitionAvroKind::TimeMicros,
        s if s.starts_with("time32") => PartitionAvroKind::Int,
        s if s.starts_with("time64") => PartitionAvroKind::TimeMicros,
        "timestamp"
        | "timestamptz"
        | "timestamp(microsecond, none)"
        | "timestamp(microsecond, utc)" => PartitionAvroKind::TimestampMicros,
        s if s.starts_with("timestamp(microsecond,") => PartitionAvroKind::TimestampMicros,
        "timestamp_ns" | "timestamptz_ns" => PartitionAvroKind::TimestampNanos,
        s if s.starts_with("timestamp(") => PartitionAvroKind::Long,
        "binary" | "largebinary" => PartitionAvroKind::Bytes,
        _ => PartitionAvroKind::String,
    }
}

/// Avro type for a partition field, derived from its transform and source column.
///
/// Iceberg's rule: `bucket`, `year`, `month`, and `hour` produce an `int`,
/// `day` produces a `date` (`int` with `logicalType: "date"`), and `identity`,
/// `void`, and `truncate` preserve the source column's type.
fn partition_field_avro_type(
    field: &crate::manifest_types::PartitionField,
    schema: &crate::manifest_types::Schema,
) -> &'static str {
    partition_field_avro_kind(field, schema).avro_type_str()
}

/// Order a partition value map by the partition spec's fields — the same
/// order the Avro partition record is written in. Missing fields become Null.
fn partition_values_in_spec_order(
    values: &std::collections::HashMap<String, serde_json::Value>,
    partition_spec: &crate::manifest_types::PartitionSpec,
) -> Vec<serde_json::Value> {
    partition_spec
        .fields
        .iter()
        .map(|f| {
            values
                .get(&f.name)
                .cloned()
                .unwrap_or(serde_json::Value::Null)
        })
        .collect()
}

fn build_partition_avro_record(
    partition_values: &[serde_json::Value],
    partition_spec: &crate::manifest_types::PartitionSpec,
    schema: &crate::manifest_types::Schema,
) -> Vec<(String, apache_avro::types::Value)> {
    partition_spec
        .fields
        .iter()
        .enumerate()
        .map(|(i, field)| {
            let val = partition_values.get(i).unwrap_or(&serde_json::Value::Null);
            let kind = partition_field_avro_kind(field, schema);
            (field.name.clone(), kind.json_to_avro_union(val))
        })
        .collect()
}

/// GPU Accelerated Puffin Index Writer for Iceberg
pub struct GpuPuffinWriter {
    // Orchestrates GPU-based index builds (HNSW, Bloom)
}

impl Default for GpuPuffinWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuPuffinWriter {
    pub fn new() -> Self {
        Self {}
    }

    pub async fn build_index(&self, _column: &str) -> Result<String> {
        // GPU build...
        Ok("sidecar_path".to_string())
    }
}

#[cfg(test)]
mod bounds_roundtrip_tests {
    use super::*;
    use crate::manifest_types::{ColumnStats, ManifestValue, PartitionSpec, Schema, SchemaField};
    use crate::types::{IcebergDataFile, IcebergManifestEntry};

    fn one_field_schema() -> Schema {
        Schema {
            schema_id: 0,
            fields: vec![SchemaField {
                id: 1,
                name: "id".to_string(),
                type_str: "long".to_string(),
                required: false,
                indexes: Vec::new(),
                fields: Vec::new(),
                initial_default: None,
                write_default: None,
            }],
            identifier_field_ids: Vec::new(),
        }
    }

    /// Does a column with a known min/max actually end up with bounds in the
    /// written manifest? `bounds_avro_values` building them (observed via a
    /// temporary eprintln) is not the same as them surviving serialization.
    #[test]
    fn chunks_write_lower_and_upper_bounds() {
        let schema = one_field_schema();

        let mut stats = std::collections::HashMap::new();
        stats.insert(
            "id".to_string(),
            ColumnStats {
                min: Some(ManifestValue::Int64(40)),
                max: Some(ManifestValue::Int64(42)),
                null_count: 0,
                distinct_count: None,
                vector_stats: None,
            },
        );

        let entry = IcebergManifestEntry {
            status: 1,
            snapshot_id: None,
            sequence_number: None,
            file_sequence_number: None,
            data_file: IcebergDataFile {
                content: 0,
                file_path: "seg_x.parquet".to_string(),
                file_format: "PARQUET".to_string(),
                partition: vec![],
                record_count: 3,
                file_size_in_bytes: 10,
                column_sizes: None,
                value_counts: None,
                null_value_counts: Some([(1, 0)].into_iter().collect()),
                nan_value_counts: None,
                lower_bounds: Some(
                    [(
                        1,
                        crate::value::encode_iceberg_value(&ManifestValue::Int64(40))
                            .expect("int64 encodes"),
                    )]
                    .into_iter()
                    .collect(),
                ),
                upper_bounds: Some(
                    [(
                        1,
                        crate::value::encode_iceberg_value(&ManifestValue::Int64(42))
                            .expect("int64 encodes"),
                    )]
                    .into_iter()
                    .collect(),
                ),
                equality_ids: None,
                referenced_data_file: None,
                content_offset: None,
                content_size_in_bytes: None,
                index_files: None,
                file_checksum: None,
                first_row_id: None,
            },
            delete_files: vec![],
        };

        let chunks = IcebergWriter::new()
            .write_manifest_chunks(
                &[entry],
                &PartitionSpec::default(),
                &schema,
                1,
                1,
                1_000_000,
            )
            .expect("write_manifest_chunks");

        assert!(!chunks.is_empty(), "expected at least one manifest chunk");

        let mut saw_lower = false;
        let mut saw_upper = false;
        for (bytes, _, _, _, _, _) in &chunks {
            let reader = apache_avro::Reader::new(&bytes[..]).expect("avro reader");
            for rec in reader {
                let apache_avro::types::Value::Record(top) = rec.expect("avro record") else {
                    continue;
                };
                // Top level is {status, snapshot_id, ..., data_file}.
                let Some(apache_avro::types::Value::Record(fields)) =
                    top.iter().find(|(k, _)| k == "data_file").map(|(_, v)| v)
                else {
                    continue;
                };
                for (key, value) in fields.iter() {
                    let non_empty_array = matches!(
                        value,
                        apache_avro::types::Value::Union(_, inner)
                            if matches!(inner.as_ref(), apache_avro::types::Value::Array(a) if !a.is_empty())
                    );
                    if key == "lower_bounds" && non_empty_array {
                        saw_lower = true;
                    }
                    if key == "upper_bounds" && non_empty_array {
                        saw_upper = true;
                    }
                }
            }
        }

        assert!(
            saw_lower && saw_upper,
            "manifest did not carry non-empty bounds for a column with min/max \
             (lower={saw_lower}, upper={saw_upper})"
        );
    }

    #[test]
    fn write_manifest_file_declares_data_content_and_writes_stats() {
        let schema = crate::manifest_types::Schema {
            schema_id: 0,
            fields: vec![crate::manifest_types::SchemaField {
                id: 1,
                name: "x".to_string(),
                type_str: "int".to_string(),
                required: false,
                fields: Vec::new(),
                indexes: Vec::new(),
                initial_default: None,
                write_default: None,
            }],
            identifier_field_ids: Vec::new(),
        };
        let entry = crate::types::IcebergManifestEntry {
            status: 1,
            snapshot_id: Some(1),
            sequence_number: Some(1),
            file_sequence_number: Some(1),
            delete_files: Vec::new(),
            data_file: crate::types::IcebergDataFile {
                content: 0,
                file_path: "file:///t/seg.parquet".to_string(),
                file_format: "PARQUET".to_string(),
                partition: Vec::new(),
                record_count: 5,
                file_size_in_bytes: 128,
                column_sizes: None,
                value_counts: None,
                null_value_counts: Some([(1, 1)].into_iter().collect()),
                nan_value_counts: None,
                lower_bounds: Some([(1, 10i32.to_le_bytes().to_vec())].into_iter().collect()),
                upper_bounds: Some([(1, 99i32.to_le_bytes().to_vec())].into_iter().collect()),
                equality_ids: None,
                referenced_data_file: None,
                content_offset: None,
                content_size_in_bytes: None,
                index_files: None,
                file_checksum: None,
                first_row_id: None,
            },
        };
        let spec = crate::manifest_types::PartitionSpec::default();
        let bytes = IcebergWriter::with_format_version(2)
            .write_manifest_file(&[entry], &spec, &schema, 1, 1)
            .expect("write_manifest_file");
        let reader = apache_avro::Reader::new(&bytes[..]).expect("avro reader");
        assert_eq!(
            reader
                .user_metadata()
                .get("content")
                .map(|b| String::from_utf8_lossy(b).into_owned()),
            Some("data".to_string())
        );
        let mut saw_nulls = false;
        let mut saw_lower = false;
        let mut saw_upper = false;
        for rec in reader {
            let apache_avro::types::Value::Record(top) = rec.expect("avro record") else {
                continue;
            };
            let Some(apache_avro::types::Value::Record(fields)) =
                top.iter().find(|(k, _)| k == "data_file").map(|(_, v)| v)
            else {
                continue;
            };
            for (k, v) in fields {
                let non_empty = matches!(
                    v,
                    apache_avro::types::Value::Union(_, inner)
                        if matches!(inner.as_ref(), apache_avro::types::Value::Array(a) if !a.is_empty())
                );
                match k.as_str() {
                    "null_value_counts" if non_empty => saw_nulls = true,
                    "lower_bounds" if non_empty => saw_lower = true,
                    "upper_bounds" if non_empty => saw_upper = true,
                    _ => {}
                }
            }
        }
        assert!(
            saw_nulls && saw_lower && saw_upper,
            "write_manifest_file dropped stats (nulls={saw_nulls}, lower={saw_lower}, upper={saw_upper})"
        );
    }
}
