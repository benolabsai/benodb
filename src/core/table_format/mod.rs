// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Read-side table format abstraction.
//!
//! External table formats (Apache Iceberg today, Delta Lake and Apache Hudi
//! next) are translated into BenoDB's manifest vocabulary —
//! [`ManifestEntry`], [`DeleteFile`], [`Schema`], [`PartitionSpec`] — by a
//! [`TableFormat`] implementation. The engine's read path, index overlay, and
//! delete resolution only ever see those structures, so adding a format is a
//! translator, not a read-path fork.

mod crawler;
mod delta;
mod hudi;
mod iceberg;

pub use crawler::{CrawlerConfig, PollOutcome, backoff_interval, poll_upstream};
pub use delta::DeltaFormat;
pub use hudi::HudiFormat;
pub use iceberg::IcebergFormat;

use anyhow::Result;
use async_trait::async_trait;
use object_store::ObjectStore;
use std::collections::HashMap;
use std::sync::Arc;

use crate::core::manifest::types::{DeleteFile, ManifestEntry, PartitionSpec, Schema};

/// A loaded external-table snapshot, already translated into BenoDB's
/// manifest vocabulary.
#[derive(Debug, Clone, Default)]
pub struct TableSnapshot {
    /// Format-native snapshot identifier (Iceberg snapshot id, Delta version,
    /// Hudi instant, ...).
    pub snapshot_id: i64,
    /// Upstream table location the data/delete file paths resolve against.
    pub table_location: String,
    /// Active data files.
    pub data_entries: Vec<ManifestEntry>,
    /// Authoritative partition-scoped delete files for this snapshot.
    pub delete_files: Vec<DeleteFile>,
    /// Current schema.
    pub schema: Schema,
    /// Current default partition spec.
    pub partition_spec: PartitionSpec,
    /// The snapshot's schema as an Arrow schema, for formats whose type
    /// system maps directly (Delta). `None` when the caller maps the schema
    /// separately (Iceberg).
    pub arrow_schema: Option<arrow::datatypes::SchemaRef>,
}

/// Read-side translator from an external table format to BenoDB's manifest
/// vocabulary.
///
/// Implementations produce the same [`ManifestEntry`] / [`DeleteFile`]
/// structures the native engine writes, so everything downstream of the
/// manifest (segment scanning, delete resolution, index overlays) is format
/// agnostic.
#[async_trait]
pub trait TableFormat: Send + Sync {
    /// Format identifier ("iceberg", "delta", "hudi").
    fn name(&self) -> &'static str;

    /// Load the current snapshot: data files, delete files, schema,
    /// partition spec, and snapshot id.
    async fn load_snapshot(&self, store: Arc<dyn ObjectStore>) -> Result<TableSnapshot>;

    /// Load a pinned historical snapshot by its format-native version
    /// (Delta version, Iceberg snapshot id, Hudi instant). Formats that
    /// cannot address history reject the request instead of silently
    /// returning the latest state.
    async fn load_snapshot_at(
        &self,
        _store: Arc<dyn ObjectStore>,
        version: i64,
    ) -> Result<TableSnapshot> {
        Err(anyhow::anyhow!(
            "format '{}' does not support reading pinned versions (got version {})",
            self.name(),
            version
        ))
    }

    /// Read the delete files (position deletes, deletion vectors) that apply
    /// to `snapshot`. Formats that store deletes out of band (Delta Roaring
    /// bitmap `.bin` sidecars) fetch them here; formats that inline them in
    /// the snapshot (Iceberg manifests) return what
    /// [`load_snapshot`](Self::load_snapshot) already collected.
    async fn read_deletes(
        &self,
        snapshot: &TableSnapshot,
        _store: Arc<dyn ObjectStore>,
    ) -> Result<Vec<DeleteFile>> {
        Ok(snapshot.delete_files.clone())
    }

    /// Transform a format-native partition value into BenoDB's named
    /// partition-value map. Iceberg partitions are positional arrays keyed by
    /// the spec's field names; Delta partitions are already named objects.
    fn partition_transform(
        &self,
        raw_partition: &serde_json::Value,
        spec: &PartitionSpec,
    ) -> Result<HashMap<String, serde_json::Value>>;
}

/// Attach each delete file to the data entries it applies to.
///
/// A deletion vector that names its target data file is scoped to that file
/// only; every other delete is partition-scoped. Linking runs globally (after
/// all manifests are read) because independent writers may place a delete file
/// in a different manifest than the data files it deletes.
pub(crate) fn link_delete_files(data_entries: &mut [ManifestEntry], delete_files: &[DeleteFile]) {
    for delete_file in delete_files {
        let referenced = match &delete_file.content {
            crate::core::manifest::types::DeleteContent::DeletionVector {
                referenced_data_file: Some(target),
                ..
            } => Some(benodb_iceberg::normalize_scheme(target)),
            _ => None,
        };
        for data in data_entries.iter_mut() {
            if let (Some(data_seq), Some(del_seq)) =
                (data.sequence_number, delete_file.sequence_number)
            {
                match &delete_file.content {
                    crate::core::manifest::types::DeleteContent::Equality { .. }
                        if data_seq >= del_seq =>
                    {
                        continue;
                    }
                    crate::core::manifest::types::DeleteContent::Position
                    | crate::core::manifest::types::DeleteContent::DeletionVector { .. }
                        if data_seq > del_seq =>
                    {
                        continue;
                    }
                    _ => {}
                }
            }
            let applies = match &referenced {
                Some(target) => benodb_iceberg::normalize_scheme(&data.file_path) == *target,
                None => data.partition_values == delete_file.partition_values,
            };
            if applies {
                data.delete_files.push(delete_file.clone());
            }
        }
    }
}

#[cfg(test)]
mod link_delete_seq_tests {
    use super::*;
    use crate::core::manifest::types::DeleteContent;

    #[test]
    fn link_delete_files_enforces_v2_sequence_numbers() {
        let mut entries = vec![
            ManifestEntry {
                file_path: "s3://b/t/old.parquet".to_string(),
                sequence_number: Some(2),
                ..Default::default()
            },
            ManifestEntry {
                file_path: "s3://b/t/same.parquet".to_string(),
                sequence_number: Some(3),
                ..Default::default()
            },
            ManifestEntry {
                file_path: "s3://b/t/new.parquet".to_string(),
                sequence_number: Some(4),
                ..Default::default()
            },
        ];
        let deletes = vec![
            DeleteFile {
                file_path: "s3://b/t/eq.avro".to_string(),
                content: DeleteContent::Equality {
                    equality_ids: vec![1],
                },
                file_size_bytes: 1,
                record_count: 1,
                partition_values: Default::default(),
                sequence_number: Some(3),
            },
            DeleteFile {
                file_path: "s3://b/t/pos.parquet".to_string(),
                content: DeleteContent::Position,
                file_size_bytes: 1,
                record_count: 1,
                partition_values: Default::default(),
                sequence_number: Some(3),
            },
        ];
        link_delete_files(&mut entries, &deletes);
        // old (seq 2): equality + position both apply
        assert_eq!(entries[0].delete_files.len(), 2);
        // same (seq 3): only position applies (equality requires data_seq < del_seq)
        assert_eq!(entries[1].delete_files.len(), 1);
        assert_eq!(entries[1].delete_files[0].file_path, "s3://b/t/pos.parquet");
        // new (seq 4): neither applies
        assert!(entries[2].delete_files.is_empty());
    }
}
