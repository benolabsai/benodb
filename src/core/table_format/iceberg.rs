// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `IcebergFormat`: the read-side translator for Apache Iceberg tables.
//!
//! A lift-and-shift of the read path that used to live in
//! `Table::import_iceberg_snapshot`: manifest list in, manifests out, entries
//! converted, delete files deduplicated and linked. No behavior change; the
//! trait boundary exists so Delta and Hudi translators can slot in behind the
//! same structures.

use anyhow::{Context, Result};
use async_trait::async_trait;
use object_store::ObjectStore;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::core::iceberg::IcebergManifestObject;
use crate::core::manifest::types::{DeleteFile, ManifestEntry, PartitionSpec, Schema, SchemaField};
use crate::core::table_format::{link_delete_files, TableFormat, TableSnapshot};
use object_store::ObjectStoreExt as _;

/// Read-side translator for Apache Iceberg tables (format versions 1-3).
pub struct IcebergFormat {
    /// Parsed `<table>/metadata/v*.metadata.json`.
    pub metadata: benodb_iceberg::types::IcebergTableMetadata,
    /// Store rooted so that absolute upstream data-file paths resolve. Used
    /// as the fallback reader for artifacts that live outside the metadata
    /// prefix (BenoDB writes them under `<location>/_manifest/`).
    pub data_store: Option<Arc<dyn ObjectStore>>,
}

impl IcebergFormat {
    /// The current Iceberg schema translated into BenoDB's [`Schema`].
    pub fn benodb_schema(&self) -> Schema {
        let meta = &self.metadata;
        Schema {
            schema_id: meta.current_schema_id,
            fields: meta
                .schemas
                .iter()
                .find(|s| {
                    s["schema-id"].as_i64().map(|id| id as i32) == Some(meta.current_schema_id)
                })
                .map(|s| {
                    s["fields"]
                        .as_array()
                        .unwrap_or(&Vec::new())
                        .iter()
                        .map(|f| SchemaField {
                            id: f["id"].as_i64().unwrap_or(0) as i32,
                            name: f["name"].as_str().unwrap_or("").to_string(),
                            type_str: f["type"].clone().to_string().replace('\"', ""),
                            required: f["required"].as_bool().unwrap_or(false),
                            fields: Vec::new(),
                            initial_default: None,
                            write_default: None,
                            indexes: Vec::new(),
                        })
                        .collect()
                })
                .unwrap_or_default(),
            identifier_field_ids: Vec::new(),
        }
    }

    /// The default Iceberg partition spec translated into BenoDB's
    /// [`PartitionSpec`].
    pub fn benodb_partition_spec(&self) -> PartitionSpec {
        let meta = &self.metadata;
        meta.partition_specs
            .iter()
            .find(|s| s["spec-id"].as_i64().map(|id| id as i32) == Some(meta.default_spec_id))
            .and_then(|s| crate::core::iceberg::iceberg_partition_spec_to_benodb(s).ok())
            .unwrap_or_default()
    }

    /// Read an Iceberg metadata artifact (manifest list or manifest Avro
    /// file) that may live either under `<location>/metadata/` (standard
    /// Iceberg) or outside it (such as BenoDB's `<location>/_manifest/`).
    async fn read_artifact(
        &self,
        artifact_uri: &str,
        meta_location: &str,
        meta_store: &Arc<dyn ObjectStore>,
    ) -> Result<bytes::Bytes> {
        if let Ok(url) = url::Url::parse(artifact_uri) {
            let path = url.path();
            if let Ok(loc_url) = url::Url::parse(meta_location) {
                let meta_prefix = format!("{}/metadata/", loc_url.path().trim_end_matches('/'));
                if let Some(rel) = path.strip_prefix(&meta_prefix) {
                    let obj_path = object_store::path::Path::from(rel);
                    return Ok(meta_store.get(&obj_path).await?.bytes().await?);
                }
            }
            let obj_path = object_store::path::Path::from(path.trim_start_matches('/'));
            if let Some(ref ds) = self.data_store {
                return Ok(ds.get(&obj_path).await?.bytes().await?);
            }
            let root_uri = crate::core::table::detached::upstream_data_store_uri(artifact_uri)?;
            let fallback = crate::core::storage::create_object_store(&root_uri)?;
            return Ok(fallback.get(&obj_path).await?.bytes().await?);
        }

        let trimmed = artifact_uri.trim_start_matches("file://");
        if trimmed.starts_with('/') {
            let obj_path = object_store::path::Path::from(trimmed.trim_start_matches('/'));
            if let Some(ref ds) = self.data_store {
                return Ok(ds.get(&obj_path).await?.bytes().await?);
            }
            let fallback = crate::core::storage::create_object_store("file:///")?;
            return Ok(fallback.get(&obj_path).await?.bytes().await?);
        }

        let obj_path = object_store::path::Path::from(trimmed);
        Ok(meta_store.get(&obj_path).await?.bytes().await?)
    }
}

#[async_trait]
impl TableFormat for IcebergFormat {
    fn name(&self) -> &'static str {
        "iceberg"
    }

    async fn load_snapshot(&self, store: Arc<dyn ObjectStore>) -> Result<TableSnapshot> {
        let snapshot_id = self
            .metadata
            .current_snapshot_id
            .context("Iceberg table has no current snapshot")?;
        self.load_snapshot_by_id(store, snapshot_id).await
    }

    /// Pin any historical snapshot by id: the metadata file lists every
    /// snapshot's manifest list, so time travel is a lookup, not a replay.
    async fn load_snapshot_at(
        &self,
        store: Arc<dyn ObjectStore>,
        version: i64,
    ) -> Result<TableSnapshot> {
        self.load_snapshot_by_id(store, version).await
    }

    async fn read_deletes(
        &self,
        snapshot: &TableSnapshot,
        _store: Arc<dyn ObjectStore>,
    ) -> Result<Vec<DeleteFile>> {
        // Iceberg delete files are listed in the manifests and already
        // translated by `load_snapshot`; the reader fetches their content
        // (Parquet position deletes or Puffin deletion vectors) at scan time.
        Ok(snapshot.delete_files.clone())
    }

    fn partition_transform(
        &self,
        raw_partition: &serde_json::Value,
        spec: &PartitionSpec,
    ) -> Result<HashMap<String, serde_json::Value>> {
        // Iceberg partition tuples are positional: value `i` belongs to spec
        // field `i`. An empty tuple or a length mismatch yields no values,
        // matching the historical conversion behavior.
        let mut values = HashMap::new();
        if let serde_json::Value::Array(items) = raw_partition {
            if !items.is_empty() && spec.fields.len() == items.len() {
                for (i, field) in spec.fields.iter().enumerate() {
                    values.insert(field.name.clone(), items[i].clone());
                }
            }
        }
        Ok(values)
    }
}

impl IcebergFormat {
    async fn load_snapshot_by_id(
        &self,
        store: Arc<dyn ObjectStore>,
        snapshot_id: i64,
    ) -> Result<TableSnapshot> {
        let snapshot = self
            .metadata
            .snapshots
            .iter()
            .find(|s| s.snapshot_id == snapshot_id)
            .context("Snapshot not found")?;

        tracing::info!("Importing Iceberg Snapshot {}...", snapshot_id);

        // Load Manifest List (handles both `metadata/` and `_manifest/` paths)
        let bytes = self
            .read_artifact(&snapshot.manifest_list, &self.metadata.location, &store)
            .await
            .with_context(|| {
                format!("reading Iceberg manifest list '{}'", snapshot.manifest_list)
            })?;
        let manifest_list = crate::core::iceberg::read_manifest_list(&bytes[..])?;

        let schema = self.benodb_schema();
        let partition_spec = self.benodb_partition_spec();

        let mut data_entries: Vec<ManifestEntry> = Vec::new();
        let mut delete_files: Vec<DeleteFile> = Vec::new();

        for ml_entry in manifest_list {
            let bytes = self
                .read_artifact(&ml_entry.manifest_path, &self.metadata.location, &store)
                .await
                .with_context(|| {
                    format!("reading Iceberg manifest '{}'", ml_entry.manifest_path)
                })?;
            let manifest = crate::core::iceberg::read_manifest(&bytes[..])?;

            for entry in manifest {
                if entry.status != 2 {
                    match crate::core::iceberg::convert_iceberg_to_object(
                        &entry,
                        &schema,
                        &partition_spec,
                    ) {
                        Ok(IcebergManifestObject::Data(mut me)) => {
                            // Qualify relative upstream paths against the upstream table
                            // location so `data_store` resolves them regardless of the
                            // overlay prefix.
                            me.file_path = benodb_iceberg::qualify_data_file_path(
                                &self.metadata.location,
                                &me.file_path,
                            );
                            // Upstream sidecar index files live in the upstream prefix,
                            // not in this overlay store. Clearing them prevents dangling
                            // Puffin refs on first mount and lets
                            // `commit_synced_snapshot` preserve the overlay's own local
                            // `index_files` on subsequent syncs.
                            me.index_files.clear();
                            // Legacy manifests may carry per-entry delete files;
                            // fold them into the authoritative global list.
                            for df in me.delete_files.drain(..) {
                                delete_files.push(df);
                            }
                            data_entries.push(*me);
                        }
                        Ok(IcebergManifestObject::Delete(mut df)) => {
                            df.file_path = benodb_iceberg::qualify_data_file_path(
                                &self.metadata.location,
                                &df.file_path,
                            );
                            delete_files.push(df);
                        }
                        Err(e) => tracing::warn!("Error converting Iceberg entry: {}", e),
                    }
                }
            }
        }

        // Delete files are partition-scoped and may live in a *different*
        // manifest than the data files they delete (Spark, Trino, and Flink
        // distribute them freely), so deduplicate and link them globally after
        // every manifest has been read. A deletion vector that names its target
        // data file is attached only to that file.
        {
            let mut seen = HashSet::new();
            delete_files.retain(|d| seen.insert(d.file_path.clone()));
        }
        link_delete_files(&mut data_entries, &delete_files);

        Ok(TableSnapshot {
            snapshot_id,
            table_location: self.metadata.location.clone(),
            data_entries,
            delete_files,
            schema,
            partition_spec,
            arrow_schema: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use benodb_iceberg::manifest_types::PartitionField;

    fn spec_with_fields(names: &[&str]) -> PartitionSpec {
        PartitionSpec {
            spec_id: 0,
            fields: names
                .iter()
                .enumerate()
                .map(|(i, name)| PartitionField {
                    name: name.to_string(),
                    transform: "identity".to_string(),
                    source_id: Some((i + 1) as i32),
                    source_ids: Vec::new(),
                    field_id: Some((i + 1) as i32),
                })
                .collect(),
        }
    }

    fn format_with_metadata(
        metadata: benodb_iceberg::types::IcebergTableMetadata,
    ) -> IcebergFormat {
        IcebergFormat {
            metadata,
            data_store: None,
        }
    }

    fn minimal_metadata() -> benodb_iceberg::types::IcebergTableMetadata {
        serde_json::from_str(
            r#"{
            "format-version": 2,
            "table-uuid": "9c9f28e0-7f1a-4f0e-b1a2-3c4d5e6f7a8b",
            "location": "file:///tmp/iceberg_unit",
            "last-sequence-number": 0,
            "last-updated-ms": 1700000000000,
            "current-schema-id": 1,
            "snapshots": [],
            "schemas": [
                {
                    "schema-id": 1,
                    "fields": [
                        {"id": 1, "name": "id", "type": "long", "required": true},
                        {"id": 2, "name": "body", "type": "string", "required": false}
                    ]
                }
            ],
            "partition-specs": [],
            "default-spec-id": 0
        }"#,
        )
        .expect("parse minimal Iceberg metadata")
    }

    /// Positional partition tuples map onto the spec's field names; an empty
    /// tuple or a length mismatch yields no values, matching the historical
    /// conversion behavior in `convert_iceberg_to_object`.
    #[test]
    fn partition_transform_maps_positional_tuples_by_spec_field_name() {
        let format = format_with_metadata(minimal_metadata());
        let spec = spec_with_fields(&["category", "day"]);

        let named = format
            .partition_transform(&serde_json::json!(["electronics", "2026-12-04"]), &spec)
            .expect("transform positional tuple");
        assert_eq!(
            named.get("category"),
            Some(&serde_json::json!("electronics"))
        );
        assert_eq!(named.get("day"), Some(&serde_json::json!("2026-12-04")));
        assert_eq!(named.len(), 2);

        let empty = format
            .partition_transform(&serde_json::json!([]), &spec)
            .expect("transform empty tuple");
        assert!(empty.is_empty());

        let mismatched = format
            .partition_transform(&serde_json::json!(["only-one"]), &spec)
            .expect("transform mismatched tuple");
        assert!(mismatched.is_empty());
    }

    /// `benodb_schema` picks the schema matching `current-schema-id` and maps
    /// the spec JSON fields; an unknown id falls back to no fields.
    #[test]
    fn benodb_schema_selects_the_current_schema_id() {
        let format = format_with_metadata(minimal_metadata());
        let schema = format.benodb_schema();
        assert_eq!(schema.schema_id, 1);
        assert_eq!(schema.fields.len(), 2);
        assert_eq!(schema.fields[0].name, "id");
        assert_eq!(schema.fields[0].type_str, "long");
        assert!(schema.fields[0].required);
        assert_eq!(schema.fields[1].name, "body");
        assert!(!schema.fields[1].required);
    }
}
