// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `HudiFormat`: the read-side translator for Apache Hudi tables.
//!
//! Copy-on-Write (COW) tables first: the `.hoodie/` timeline's completed
//! `commit` and `replacecommit` instants are replayed in order, and the
//! base Parquet files are keyed by `fileId` so a newer instant replaces an
//! older file with the same id (compaction, clustering, and
//! insert_overwrite all reuse the fileId). Merge-on-Read (MOR) tables are
//! detected via `hoodie.properties` and rejected fail-closed: MOR log
//! files (Avro `HoodieLogBlock`) are not supported by this reader yet, and
//! silently ignoring them would return deleted/stale rows.
//!
//! The table schema is read from the base Parquet files themselves, which
//! works across Hudi versions whose commit-metadata schema placement has
//! been a moving target (the issue calls this out explicitly).
//!
//! Time travel: [`TableFormat::load_snapshot_at`] replays only the
//! completed instants whose timestamp is at or before the pinned version
//! (the instant's `yyyyMMddHHmmss` value as an integer).

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use object_store::{ObjectStore, ObjectStoreExt as _};
use std::collections::HashMap;
use std::sync::Arc;

use crate::core::manifest::types::{
    DeleteFile, ManifestEntry, PartitionField, PartitionSpec, Schema, SchemaField,
};
use crate::core::table_format::{TableFormat, TableSnapshot};

/// Read-side translator for Apache Hudi COW tables.
pub struct HudiFormat {
    /// Upstream table root: the directory holding `.hoodie/`.
    pub table_uri: String,
}

/// The parsed `.hoodie/hoodie.properties`.
#[derive(Debug, Clone)]
struct HudiProperties {
    table_type: String,
    partition_field: Option<String>,
}

impl HudiProperties {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(bytes).context("hoodie.properties is not UTF-8")?;
        let mut table_type = String::new();
        let mut partition_field = None;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match key.trim() {
                "hoodie.table.type" => table_type = value.trim().to_string(),
                "hoodie.datasource.write.partitionpath.field" => {
                    partition_field = Some(value.trim().to_string())
                }
                _ => {}
            }
        }
        Ok(Self {
            table_type,
            partition_field,
        })
    }
}

/// One completed instant on the timeline.
#[derive(Debug, Clone)]
struct Instant {
    /// `yyyyMMddHHmmss` or `yyyyMMddHHmmssSSS` timestamp string; ordering
    /// is lexicographic.
    timestamp: String,
    /// The timeline file's store-relative path (v8+ completed instants are
    /// `{requested}_{completed}.{action}`).
    file_path: String,
}

/// A base file in the replayed state, keyed by `fileId`.
#[derive(Debug, Clone)]
struct HudiBaseFile {
    file_id: String,
    /// Relative path from the table root.
    path: String,
    num_records: i64,
    file_size: i64,
}

impl HudiFormat {
    /// The `.hoodie/timeline` prefix inside the table root (hudi-rs and
    /// modern Java Hudi write instants under the `timeline` subdirectory).
    fn timeline_prefix() -> object_store::path::Path {
        object_store::path::Path::from(".hoodie/timeline")
    }

    /// Read and parse `hoodie.properties`.
    async fn read_properties(&self, store: &Arc<dyn ObjectStore>) -> Result<HudiProperties> {
        let path = object_store::path::Path::from(".hoodie/hoodie.properties");
        let bytes = store
            .get(&path)
            .await
            .context("reading .hoodie/hoodie.properties")?
            .bytes()
            .await?;
        HudiProperties::parse(&bytes)
    }

    /// List the timeline's completed COW instants, sorted by timestamp.
    ///
    /// Timestamps are `yyyyMMddHHmmss` (14 digits) or `yyyyMMddHHmmssSSS`
    /// (17 digits). Completed instants are bare `{ts}.{action}` files or
    /// the v8+ `{requested}_{completed}.{action}` form; `.inflight` and
    /// `.requested` files are skipped.
    async fn list_completed_instants(&self, store: &Arc<dyn ObjectStore>) -> Result<Vec<Instant>> {
        use futures::StreamExt;
        let mut instants = Vec::new();
        let mut stream = store.list(Some(&Self::timeline_prefix()));
        while let Some(entry) = stream.next().await {
            let Ok(entry) = entry else { continue };
            let Some(name) = entry.location.filename() else {
                continue;
            };
            let Some((ts_part, rest)) = name.split_once('.') else {
                continue;
            };
            // v8+ completed form: `{requested}_{completed}.{action}`.
            let requested = ts_part.split_once('_').map(|(r, _)| r).unwrap_or(ts_part);
            if requested.len() != 14 && requested.len() != 17 {
                continue;
            }
            if !requested.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let (action, state) = match rest.split_once('.') {
                Some((action, state)) => (action, state),
                None => (rest, ""),
            };
            // A state suffix of inflight/requested is not completed.
            if state == "inflight" || state == "requested" {
                continue;
            }
            if action == "commit" || action == "replacecommit" {
                instants.push(Instant {
                    timestamp: requested.to_string(),
                    file_path: entry.location.to_string(),
                });
            }
        }
        instants.sort_by(|a, b| a.timestamp.cmp(&b.timestamp));
        instants.dedup_by(|a, b| a.timestamp == b.timestamp);
        Ok(instants)
    }

    /// Parse a commit file's metadata into JSON. Hudi writes the completed
    /// instant's metadata as JSON (layout v1) or as an Avro Object Container
    /// File with the vendored Java `HoodieCommitMetadata.avsc` writer schema
    /// (table v8+ / layout v2); both decode to the same shape.
    fn commit_metadata_json(bytes: &[u8]) -> Result<serde_json::Value> {
        if let Ok(json) = serde_json::from_slice::<serde_json::Value>(bytes) {
            if json.is_object() {
                return Ok(json);
            }
        }
        // Avro OCF: decode the first record and convert it to JSON.
        let mut reader = apache_avro::Reader::new(std::io::Cursor::new(bytes))
            .context("parsing Avro object container file")?;
        let value = reader
            .next()
            .context("Avro commit metadata container is empty")?
            .context("decoding Avro commit metadata record")?;
        avro_value_to_json(&value)
    }

    /// Parse one commit file into the base files it writes and the fileIds
    /// it replaces.
    ///
    /// The JSON shape is the Java-compatible `HoodieCommitMetadata`:
    /// `partitionToWriteStats` maps partition paths to `HoodieWriteStat`
    /// objects (camelCase keys: `fileId`, `path`, `numInserts`, `numWrites`,
    /// `fileSizeInBytes`), and replacecommits carry
    /// `partitionToReplaceFileIds` for the fileIds they retire (clustering
    /// and insert_overwrite assign new fileIds rather than reusing old
    /// ones).
    fn parse_commit(
        bytes: &[u8],
        instant: &str,
        files: &mut Vec<HudiBaseFile>,
        replaced_file_ids: &mut Vec<String>,
    ) -> Result<()> {
        let json = Self::commit_metadata_json(bytes)
            .with_context(|| format!("commit instant {instant} is not valid JSON or Avro"))?;

        if let Some(replaced) = json
            .get("partitionToReplaceFileIds")
            .and_then(|p| p.as_object())
        {
            for file_ids in replaced.values() {
                if let Some(file_ids) = file_ids.as_array() {
                    for id in file_ids {
                        if let Some(id) = id.as_str() {
                            replaced_file_ids.push(id.to_string());
                        }
                    }
                }
            }
        }

        let Some(partitions) = json
            .get("partitionToWriteStats")
            .and_then(|p| p.as_object())
        else {
            return Ok(());
        };
        for (_partition, writes) in partitions {
            let Some(writes) = writes.as_array() else {
                continue;
            };
            for write in writes {
                let file_id = write
                    .get("fileId")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let path = write
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                if file_id.is_empty() || path.is_empty() {
                    continue;
                }
                // Rows written to this base file: inserts report
                // `numInserts`, COW update rewrites report `numWrites`;
                // both are set to the row count for pure inserts, so the
                // max of the two is the file's row count.
                let num_inserts = write
                    .get("numInserts")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let num_writes = write.get("numWrites").and_then(|v| v.as_i64()).unwrap_or(0);
                files.push(HudiBaseFile {
                    file_id,
                    path,
                    num_records: num_inserts.max(num_writes),
                    file_size: write
                        .get("fileSizeInBytes")
                        .and_then(|v| v.as_i64())
                        .or_else(|| write.get("totalWriteBytes").and_then(|v| v.as_i64()))
                        .unwrap_or(0),
                });
            }
        }
        Ok(())
    }

    /// Extract partition values from a Hudi partition path's `key=value`
    /// segments (e.g. `region=us/date=2026-01-01/file.parquet`).
    fn partition_values_from_path(&self, path: &str) -> HashMap<String, serde_json::Value> {
        let mut values = HashMap::new();
        for segment in path.split('/') {
            if let Some((key, value)) = segment.split_once('=') {
                values.insert(key.to_string(), serde_json::json!(value));
            }
        }
        values
    }

    /// Translate the replayed file set into a [`TableSnapshot`]. The schema
    /// is read from the first base Parquet file.
    async fn translate(
        &self,
        store: &Arc<dyn ObjectStore>,
        version: i64,
        files: Vec<HudiBaseFile>,
    ) -> Result<TableSnapshot> {
        if files.is_empty() {
            bail!(
                "Hudi table at {} has no base files on the timeline up to version {}",
                self.table_uri,
                version
            );
        }

        let mut data_entries = Vec::with_capacity(files.len());
        for file in &files {
            let data_file_uri = qualify_hudi_path(&self.table_uri, &file.path);
            let entry = ManifestEntry {
                file_path: data_file_uri,
                file_size_bytes: file.file_size,
                record_count: file.num_records,
                partition_values: self.partition_values_from_path(&file.path),
                ..Default::default()
            };
            data_entries.push(entry);
        }

        // Schema from the first base file: Hudi's commit-metadata schema
        // placement has changed across versions, but the Parquet footer is
        // authoritative for every version that wrote base files.
        // The write stat's `path` is relative to the table root, which is
        // exactly what the upstream store is rooted at.
        let first_path = object_store::path::Path::from(files[0].path.as_str());
        let bytes = store
            .get(&first_path)
            .await
            .with_context(|| format!("reading Hudi base file {}", files[0].path))?
            .bytes()
            .await?;
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(bytes)?;
        let arrow_schema = reader.schema().clone();
        let schema = arrow_to_benodb_schema(&arrow_schema);

        // Partition spec from the hoodie.properties partition field
        // (identity transform; Hudi encodes values in the path).
        let partition_field = self.read_properties(store).await?.partition_field;
        let partition_spec = PartitionSpec {
            spec_id: 0,
            fields: partition_field
                .map(|name| {
                    vec![PartitionField {
                        name,
                        transform: "identity".to_string(),
                        source_id: Some(1),
                        source_ids: Vec::new(),
                        field_id: Some(1),
                    }]
                })
                .unwrap_or_default(),
        };

        Ok(TableSnapshot {
            snapshot_id: version,
            table_location: self.table_uri.clone(),
            data_entries,
            delete_files: Vec::new(),
            schema,
            partition_spec,
            arrow_schema: Some(arrow_schema),
        })
    }
}

/// Qualify a Hudi file path against the table root. Absolute URIs pass
/// through; absolute filesystem paths get a `file://` scheme; everything
/// else joins the table root.
fn qualify_hudi_path(table_uri: &str, path: &str) -> String {
    if path.contains("://") {
        return path.to_string();
    }
    if path.starts_with('/') {
        return format!("file://{}", path);
    }
    format!("{}/{}", table_uri.trim_end_matches('/'), path)
}

/// Convert an Avro [`Value`](apache_avro::types::Value) into a
/// [`serde_json::Value`] so the JSON commit parser can consume it.
fn avro_value_to_json(value: &apache_avro::types::Value) -> Result<serde_json::Value> {
    use apache_avro::types::Value as V;
    Ok(match value {
        V::Null => serde_json::Value::Null,
        V::Boolean(b) => serde_json::Value::Bool(*b),
        V::Int(i) => serde_json::json!(i),
        V::Long(i) => serde_json::json!(i),
        V::Float(f) => serde_json::json!(f),
        V::Double(f) => serde_json::json!(f),
        V::Bytes(b) | V::Fixed(_, b) => {
            serde_json::Value::String(b.iter().map(|byte| format!("{byte:02x}")).collect())
        }
        V::String(s) => serde_json::Value::String(s.clone()),
        V::Union(_, inner) => avro_value_to_json(inner)?,
        V::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(avro_value_to_json(item)?);
            }
            serde_json::Value::Array(out)
        }
        V::Map(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                out.insert(k.clone(), avro_value_to_json(v)?);
            }
            serde_json::Value::Object(out)
        }
        V::Record(record) => {
            let mut out = serde_json::Map::new();
            for (_name, field) in record {
                // Avro record fields carry (name, value); the JSON keys are
                // the Java-compatible field names from the writer schema.
                out.insert(field_name(_name), avro_value_to_json(field)?);
            }
            serde_json::Value::Object(out)
        }
        V::Date(i) => serde_json::json!(i),
        V::TimeMillis(i) => serde_json::json!(i),
        V::TimeMicros(i) => serde_json::json!(i),
        V::TimestampMillis(i) => serde_json::json!(i),
        V::TimestampMicros(i) => serde_json::json!(i),
        V::LocalTimestampMillis(i) => serde_json::json!(i),
        V::LocalTimestampMicros(i) => serde_json::json!(i),
        V::Decimal(d) => serde_json::Value::String(format!("{:?}", d)),
        V::Uuid(u) => serde_json::Value::String(u.to_string()),
        V::Enum(_, symbol) => serde_json::Value::String(symbol.clone()),
        other => bail!("unsupported Avro value in commit metadata: {:?}", other),
    })
}

/// Avro record field name: apache-avro keeps the schema field's name, which
/// for the vendored Java schema is the Java-compatible JSON key.
fn field_name(name: &str) -> String {
    name.to_string()
}

/// Map an Arrow schema onto BenoDB's manifest [`Schema`] (positional ids).
fn arrow_to_benodb_schema(arrow: &arrow::datatypes::SchemaRef) -> Schema {
    let fields = arrow
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| SchemaField {
            id: (i + 1) as i32,
            name: f.name().clone(),
            type_str: format!("{:?}", f.data_type()),
            required: !f.is_nullable(),
            fields: Vec::new(),
            initial_default: None,
            write_default: None,
            indexes: Vec::new(),
        })
        .collect();
    Schema {
        schema_id: 1,
        fields,
        identifier_field_ids: Vec::new(),
    }
}

#[async_trait]
impl TableFormat for HudiFormat {
    fn name(&self) -> &'static str {
        "hudi"
    }

    /// Materialize the latest completed-instant state of a COW table.
    async fn load_snapshot(&self, store: Arc<dyn ObjectStore>) -> Result<TableSnapshot> {
        let properties = self.read_properties(&store).await?;
        if properties.table_type.eq_ignore_ascii_case("MERGE_ON_READ") {
            bail!(
                "Hudi table at {} is MERGE_ON_READ; this reader supports COPY_ON_WRITE \
                 only (MOR log files are not supported yet)",
                self.table_uri
            );
        }

        let instants = self.list_completed_instants(&store).await?;
        if instants.is_empty() {
            bail!(
                "no completed commit/replacecommit instants found under {}/.hoodie",
                self.table_uri
            );
        }

        // Replay in order; a newer instant with the same fileId replaces
        // the older file (compaction, clustering, insert_overwrite).
        let mut by_file_id: HashMap<String, HudiBaseFile> = HashMap::new();
        let mut latest = 0i64;
        for instant in &instants {
            let path = object_store::path::Path::from(instant.file_path.as_str());
            let bytes = store
                .get(&path)
                .await
                .with_context(|| format!("reading instant {}", instant.timestamp))?
                .bytes()
                .await?;
            let mut written = Vec::new();
            let mut replaced = Vec::new();
            Self::parse_commit(&bytes, &instant.timestamp, &mut written, &mut replaced)?;
            for file_id in replaced {
                by_file_id.remove(&file_id);
            }
            for file in written {
                by_file_id.insert(file.file_id.clone(), file);
            }
            latest = instant.timestamp.parse::<i64>().unwrap_or(latest);
        }

        let files: Vec<HudiBaseFile> = by_file_id.into_values().collect();
        self.translate(&store, latest, files).await
    }

    /// Time travel: replay only the completed instants at or before the
    /// pinned version (the instant's `yyyyMMddHHmmss` value as an integer).
    async fn load_snapshot_at(
        &self,
        store: Arc<dyn ObjectStore>,
        version: i64,
    ) -> Result<TableSnapshot> {
        if version < 0 {
            bail!("Hudi versions are non-negative; got {}", version);
        }
        let properties = self.read_properties(&store).await?;
        if properties.table_type.eq_ignore_ascii_case("MERGE_ON_READ") {
            bail!(
                "Hudi table at {} is MERGE_ON_READ; this reader supports COPY_ON_WRITE \
                 only (MOR log files are not supported yet)",
                self.table_uri
            );
        }

        let instants = self.list_completed_instants(&store).await?;
        let mut by_file_id: HashMap<String, HudiBaseFile> = HashMap::new();
        let mut pinned = 0i64;
        for instant in &instants {
            let instant_value = instant.timestamp.parse::<i64>().unwrap_or(i64::MAX);
            if instant_value > version {
                break;
            }
            let path = object_store::path::Path::from(instant.file_path.as_str());
            let bytes = store
                .get(&path)
                .await
                .with_context(|| format!("reading instant {}", instant.timestamp))?
                .bytes()
                .await?;
            let mut written = Vec::new();
            let mut replaced = Vec::new();
            Self::parse_commit(&bytes, &instant.timestamp, &mut written, &mut replaced)?;
            for file_id in replaced {
                by_file_id.remove(&file_id);
            }
            for file in written {
                by_file_id.insert(file.file_id.clone(), file);
            }
            pinned = instant_value;
        }

        let files: Vec<HudiBaseFile> = by_file_id.into_values().collect();
        self.translate(&store, pinned, files).await
    }

    async fn read_deletes(
        &self,
        _snapshot: &TableSnapshot,
        _store: Arc<dyn ObjectStore>,
    ) -> Result<Vec<DeleteFile>> {
        // COW tables resolve deletes by rewriting base files; there are no
        // delete files on the timeline. MOR tables are rejected at load.
        Ok(Vec::new())
    }

    fn partition_transform(
        &self,
        raw_partition: &serde_json::Value,
        _spec: &PartitionSpec,
    ) -> Result<HashMap<String, serde_json::Value>> {
        // Hudi partition values are already named `key=value` path segments.
        match raw_partition {
            serde_json::Value::Object(map) => {
                Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            }
            _ => Ok(HashMap::new()),
        }
    }
}
