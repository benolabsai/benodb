// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `HudiFormat`: the read-side translator for Apache Hudi tables.
//!
//! The `.hoodie/` timeline's completed instants are replayed in order:
//! `commit` and `replacecommit` (COW writes, and MOR compaction and
//! clustering) write base Parquet files keyed by `fileId`, so a newer
//! instant replaces an older file with the same id; `deltacommit` (MOR
//! writes) appends log files to a file group.
//!
//! Merge-on-Read (MOR) file groups whose records live in log files are
//! merged at snapshot load through `hudi-core`'s `FileGroupReader` (the
//! reference implementation of Java's log-block merge semantics: block
//! gates, rollbacks, corrupt blocks, compaction resolution) and
//! materialized as Parquet into the overlay store — BenoDB-owned storage
//! the [`TableFormat`] caller hands in. The upstream table is never
//! written. A MOR table loaded without an overlay store is rejected
//! fail-closed: silently ignoring log files would return deleted/stale
//! rows.
//!
//! The table schema is read from the base Parquet files themselves, which
//! works across Hudi versions whose commit-metadata schema placement has
//! been a moving target (the issue calls this out explicitly); a table
//! with no base files at all takes its schema from the first merged log
//! batch.
//!
//! Time travel: [`TableFormat::load_snapshot_at`] replays only the
//! completed instants whose timestamp is at or before the pinned version
//! (the instant's `yyyyMMddHHmmss` value as an integer).

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
#[cfg(feature = "hudi")]
use hudi_core::config::read_options::ReadOptions;
#[cfg(feature = "hudi")]
use hudi_core::file_group::base_file::BaseFile;
#[cfg(feature = "hudi")]
use hudi_core::file_group::file_slice::FileSlice;
#[cfg(feature = "hudi")]
use hudi_core::file_group::log_file::LogFile;
#[cfg(feature = "hudi")]
use hudi_core::file_group::reader::FileGroupReader;
use object_store::{ObjectStore, ObjectStoreExt as _};
use std::collections::HashMap;
#[cfg(feature = "hudi")]
use std::str::FromStr;
use std::sync::Arc;

use crate::core::manifest::types::{
    DeleteFile, ManifestEntry, PartitionField, PartitionSpec, Schema, SchemaField,
};
use crate::core::table_format::{TableFormat, TableSnapshot};

/// Where materialized MOR file groups live under the overlay root.
#[cfg(feature = "hudi")]
const MATERIALIZED_PREFIX: &str = "_hudi_materialized";

/// Read-side translator for Apache Hudi tables (COW natively, MOR through
/// overlay materialization).
pub struct HudiFormat {
    /// Upstream table root: the directory holding `.hoodie/`.
    pub table_uri: String,
    /// The overlay store and its root URI. MOR file groups are merged at
    /// snapshot load and materialized as Parquet here; the upstream table
    /// is never written. `None` rejects MOR tables fail-closed. Unused
    /// (and inert) in builds without the `hudi` feature, which reject MOR
    /// tables before reaching this field.
    #[cfg_attr(not(feature = "hudi"), allow(dead_code))]
    pub overlay: Option<(Arc<dyn ObjectStore>, String)>,
}

/// The parsed `.hoodie/hoodie.properties`.
#[derive(Debug, Clone)]
struct HudiProperties {
    partition_field: Option<String>,
}

impl HudiProperties {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(bytes).context("hoodie.properties is not UTF-8")?;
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
                "hoodie.datasource.write.partitionpath.field" => {
                    partition_field = Some(value.trim().to_string())
                }
                _ => {}
            }
        }
        Ok(Self { partition_field })
    }
}

/// Whether a Hudi file name is a log file's rather than a base file's:
/// log files start with `.` (the convention hudi-core's
/// `LogFile::is_log_file_name` encodes). The replay needs this in every
/// build, so it lives here rather than behind the `hudi` feature.
fn is_log_file_name(file_name: &str) -> bool {
    file_name.starts_with('.')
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

/// A base file in the replayed state, keyed by `fileId` in the group map.
#[derive(Debug, Clone)]
struct HudiBaseFile {
    /// Relative path from the table root.
    path: String,
    num_records: i64,
    file_size: i64,
}

/// One file group's replayed state: its latest base file (if any) and the
/// log files appended since, in commit order.
#[derive(Debug, Clone, Default)]
struct HudiFileGroup {
    base: Option<HudiBaseFile>,
    /// Log file paths relative to the table root, in commit order.
    logs: Vec<String>,
    /// The partition path (the stat entry's directory), e.g. `region=us`.
    partition_path: String,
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

    /// List the timeline's completed instants, sorted by timestamp.
    ///
    /// Timestamps are `yyyyMMddHHmmss` (14 digits) or `yyyyMMddHHmmssSSS`
    /// (17 digits). Completed instants are bare `{ts}.{action}` files or
    /// the v8+ `{requested}_{completed}.{action}` form; `.inflight` and
    /// `.requested` files are skipped. `deltacommit` (MOR writes) is
    /// included alongside `commit` and `replacecommit`.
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
            if action == "commit" || action == "replacecommit" || action == "deltacommit" {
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

    /// Fold one instant's commit metadata into the replayed file groups.
    ///
    /// The JSON shape is the Java-compatible `HoodieCommitMetadata`:
    /// `partitionToWriteStats` maps partition paths to `HoodieWriteStat`
    /// objects (camelCase keys: `fileId`, `path`, `numInserts`, `numWrites`,
    /// `fileSizeInBytes`), and replacecommits carry
    /// `partitionToReplaceFileIds` for the fileIds they retire (clustering
    /// and insert_overwrite assign new fileIds rather than reusing old
    /// ones).
    ///
    /// A stat whose `path` names a log file (leading `.`) appends a log to
    /// the file group (a `deltacommit`); a stat naming a base file installs
    /// that base and clears the group's logs, because the new base file
    /// already contains everything the logs held (a COW write, or MOR
    /// compaction).
    fn fold_commit(
        bytes: &[u8],
        instant: &str,
        groups: &mut HashMap<String, HudiFileGroup>,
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
                            groups.remove(id);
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
        for (partition, writes) in partitions {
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
                let file_name = path.rsplit('/').next().unwrap_or(&path);
                let group = groups.entry(file_id.clone()).or_default();
                group.partition_path = partition.trim_end_matches('/').to_string();
                // A log file's name starts with `.` (the Hudi convention,
                // mirrored by hudi-core's `LogFile::is_log_file_name`); the
                // replay collects log paths even in builds without the
                // merge engine, so the fail-closed branch can name the
                // table as MOR.
                if is_log_file_name(file_name) {
                    group.logs.push(path);
                } else {
                    // Rows written to this base file: inserts report
                    // `numInserts`, COW update rewrites report `numWrites`;
                    // both are set to the row count for pure inserts, so the
                    // max of the two is the file's row count.
                    let num_inserts = write
                        .get("numInserts")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    let num_writes = write.get("numWrites").and_then(|v| v.as_i64()).unwrap_or(0);
                    group.base = Some(HudiBaseFile {
                        path,
                        num_records: num_inserts.max(num_writes),
                        file_size: write
                            .get("fileSizeInBytes")
                            .and_then(|v| v.as_i64())
                            .or_else(|| write.get("totalWriteBytes").and_then(|v| v.as_i64()))
                            .unwrap_or(0),
                    });
                    // The new base file contains everything the logs held.
                    group.logs.clear();
                }
            }
        }
        Ok(())
    }

    /// Replay the timeline up to (and including) `up_to`, when given, and
    /// return the file groups plus the latest replayed instant's value.
    async fn replay_timeline(
        &self,
        store: &Arc<dyn ObjectStore>,
        up_to: Option<i64>,
    ) -> Result<(HashMap<String, HudiFileGroup>, i64)> {
        let instants = self.list_completed_instants(store).await?;
        if instants.is_empty() {
            bail!(
                "no completed commit/replacecommit/deltacommit instants found under {}/.hoodie",
                self.table_uri
            );
        }
        let mut groups: HashMap<String, HudiFileGroup> = HashMap::new();
        let mut latest = 0i64;
        for instant in &instants {
            let instant_value = instant.timestamp.parse::<i64>().unwrap_or(i64::MAX);
            if up_to.is_some_and(|v| instant_value > v) {
                break;
            }
            let path = object_store::path::Path::from(instant.file_path.as_str());
            let bytes = store
                .get(&path)
                .await
                .with_context(|| format!("reading instant {}", instant.timestamp))?
                .bytes()
                .await?;
            Self::fold_commit(&bytes, &instant.timestamp, &mut groups)?;
            // The last replayed instant, whether the replay ran to the
            // timeline's end or stopped at the pinned version.
            latest = instant_value;
        }
        Ok((groups, latest))
    }

    /// Merge one MOR file group's logs over its base file and materialize
    /// the merged rows as Parquet in the overlay store.
    #[cfg(feature = "hudi")]
    ///
    /// The merge itself is `hudi-core`'s `FileGroupReader::read_file_slice`:
    /// the reference implementation of the log-block semantics (block gates,
    /// rollbacks, corrupt blocks, compaction resolution). The merged batch
    /// is written to `_hudi_materialized/{file_id}_{version}.parquet` under
    /// the overlay root, and the returned entry points at that file's
    /// absolute URI, which resolves through the table's data store exactly
    /// like an upstream file does.
    async fn materialize_file_group(
        &self,
        overlay: &(Arc<dyn ObjectStore>, String),
        file_id: &str,
        group: &HudiFileGroup,
        version: i64,
    ) -> Result<(ManifestEntry, arrow::datatypes::SchemaRef)> {
        let (overlay_store, overlay_uri) = overlay;

        let mut slice = match &group.base {
            Some(base) => {
                let file_name = base.path.rsplit('/').next().unwrap_or(&base.path);
                let base_file = BaseFile::from_str(file_name)
                    .with_context(|| format!("parsing Hudi base file name {file_name}"))?;
                FileSlice::new(base_file, group.partition_path.clone())
            }
            None => {
                let creation = group
                    .logs
                    .first()
                    .and_then(|p| {
                        p.rsplit('/')
                            .next()
                            .and_then(|n| LogFile::from_str(n).ok())
                            .map(|l| l.timestamp)
                    })
                    .unwrap_or_default();
                FileSlice::new_log_only(file_id.to_string(), creation, group.partition_path.clone())
            }
        };
        for log_path in &group.logs {
            let file_name = log_path.rsplit('/').next().unwrap_or(log_path);
            let log_file = LogFile::from_str(file_name)
                .with_context(|| format!("parsing Hudi log file name {file_name}"))?;
            slice.log_files.insert(log_file);
        }

        let reader = FileGroupReader::new_with_options(
            &self.table_uri,
            std::iter::empty::<(&str, String)>(),
        )
        .await
        .with_context(|| format!("building Hudi file group reader for {}", self.table_uri))?;
        let merged = reader
            .read_file_slice(&slice, &ReadOptions::new())
            .await
            .with_context(|| {
                format!(
                    "merging Hudi file group {file_id} ({} log files) at {}",
                    group.logs.len(),
                    self.table_uri
                )
            })?;
        let schema = merged.schema();

        let mut parquet_bytes = Vec::with_capacity(1024);
        {
            let mut writer = parquet::arrow::arrow_writer::ArrowWriter::try_new(
                &mut parquet_bytes,
                schema.clone(),
                None,
            )?;
            writer.write(&merged)?;
            writer.close()?;
        }

        let rel_path = format!("{MATERIALIZED_PREFIX}/{file_id}_{version}.parquet");
        let path = object_store::path::Path::from(rel_path.as_str());
        let file_size = parquet_bytes.len() as i64;
        overlay_store
            .put(&path, parquet_bytes.into())
            .await
            .with_context(|| format!("writing materialized file group to {rel_path}"))?;

        let entry = ManifestEntry {
            file_path: qualify_hudi_path(overlay_uri, &rel_path),
            file_size_bytes: file_size,
            record_count: merged.num_rows() as i64,
            partition_values: self.partition_values_from_path(&group.partition_path),
            ..Default::default()
        };
        Ok((entry, schema))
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

    /// Translate the replayed file groups into a [`TableSnapshot`].
    ///
    /// Groups without logs pass through as upstream base files. Groups with
    /// logs are merged and materialized into the overlay store; without an
    /// overlay store the load fails closed rather than silently returning
    /// the base files' stale rows.
    async fn translate(
        &self,
        store: &Arc<dyn ObjectStore>,
        version: i64,
        groups: HashMap<String, HudiFileGroup>,
    ) -> Result<TableSnapshot> {
        if groups.is_empty() {
            bail!(
                "Hudi table at {} has no base files on the timeline up to version {}",
                self.table_uri,
                version
            );
        }

        // Deterministic entry order: file id ascending.
        let mut file_ids: Vec<&String> = groups.keys().collect();
        file_ids.sort();

        let mut data_entries = Vec::with_capacity(groups.len());
        let mut base_schema: Option<arrow::datatypes::SchemaRef> = None;
        #[cfg_attr(not(feature = "hudi"), allow(unused_mut))]
        let mut merged_schema: Option<arrow::datatypes::SchemaRef> = None;

        for file_id in file_ids {
            let group = &groups[file_id];
            if group.logs.is_empty() {
                let base = group.base.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("file group {file_id} has neither base nor logs")
                })?;
                let data_file_uri = qualify_hudi_path(&self.table_uri, &base.path);
                data_entries.push(ManifestEntry {
                    file_path: data_file_uri,
                    file_size_bytes: base.file_size,
                    record_count: base.num_records,
                    partition_values: self.partition_values_from_path(&group.partition_path),
                    ..Default::default()
                });
                if base_schema.is_none() {
                    // Schema from the first base file: Hudi's commit-metadata
                    // schema placement has changed across versions, but the
                    // Parquet footer is authoritative for every version that
                    // wrote base files. The write stat's `path` is relative
                    // to the table root, which is exactly what the upstream
                    // store is rooted at.
                    let first_path = object_store::path::Path::from(base.path.as_str());
                    let bytes = store
                        .get(&first_path)
                        .await
                        .with_context(|| format!("reading Hudi base file {}", base.path))?
                        .bytes()
                        .await?;
                    let reader =
                        parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
                            bytes,
                        )?;
                    base_schema = Some(reader.schema().clone());
                }
            } else {
                #[cfg(feature = "hudi")]
                {
                    let Some(overlay) = &self.overlay else {
                        bail!(
                            "Hudi table at {} is MERGE_ON_READ and no overlay store is available; \
                             merging log files requires materialization into BenoDB-owned storage, \
                             and silently ignoring the logs would return deleted/stale rows",
                            self.table_uri
                        );
                    };
                    let (entry, schema) = self
                        .materialize_file_group(overlay, file_id, group, version)
                        .await?;
                    if merged_schema.is_none() {
                        merged_schema = Some(schema);
                    }
                    data_entries.push(entry);
                }
                #[cfg(not(feature = "hudi"))]
                {
                    // Fail closed: the log files hold the newest row versions,
                    // and a build without the merge engine cannot read them.
                    let _ = (file_id, group, version, &merged_schema);
                    bail!(
                        "Hudi table at {} is MERGE_ON_READ and this build excludes the \
                         `hudi` feature (log merge engine); rebuild with --features hudi, \
                         or read the table after compaction collapses its log files",
                        self.table_uri
                    );
                }
            }
        }

        let arrow_schema = base_schema
            .or(merged_schema)
            .context("Hudi snapshot produced no schema from base files or merged logs")?;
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

    /// Materialize the latest completed-instant state of the table.
    async fn load_snapshot(&self, store: Arc<dyn ObjectStore>) -> Result<TableSnapshot> {
        let (groups, latest) = self.replay_timeline(&store, None).await?;
        self.translate(&store, latest, groups).await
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
        let (groups, pinned) = self.replay_timeline(&store, Some(version)).await?;
        self.translate(&store, pinned, groups).await
    }

    async fn read_deletes(
        &self,
        _snapshot: &TableSnapshot,
        _store: Arc<dyn ObjectStore>,
    ) -> Result<Vec<DeleteFile>> {
        // COW tables resolve deletes by rewriting base files, and MOR file
        // groups resolve them during log merge at snapshot load; there are
        // no delete files on the timeline for this reader to return.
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
