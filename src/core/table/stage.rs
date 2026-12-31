// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Staged data-file writes for distributed connectors.
//!
//! Spark's `BatchWrite` contract splits a write in two: the **task** writes data
//! files, the **driver** commits their metadata (`SparkWrite$TaskCommit` carries
//! `DataFile[]`, not rows). That is the only shape that keeps the driver out of
//! the data path and makes the commit metadata-sized regardless of write volume.
//!
//! So this module exposes those two halves:
//!
//!  * [`Table::stage_data_files_async`] — write batches to data files (and their
//!    indexes) and return the manifest entries. Nothing is published: a reader,
//!    engine or external, cannot see the files yet.
//!  * [`Table::commit_staged_entries_async`] — commit entries produced anywhere
//!    in one snapshot. This is a metadata-only operation, so it is safe to run on
//!    the driver.
//!
//! A retried task attempt writes new files at new paths; only the entries the
//! driver accepted are ever committed, and the uncommitted files become orphans
//! for `remove_orphan_files`.
//!
//! Both V2 and V3 tables support staged writes. For Iceberg V3 tables,
//! `first_row_id` is assigned at commit time inside
//! [`Table::commit_staged_entries_async`] under optimistic concurrency control
//! (`expected_version`), retrying against the new manifest head whenever a
//! concurrent writer lands first so row-id ranges never overlap. Staged Parquet
//! files inherit `_row_id` and `_last_updated_sequence_number` from the
//! manifest entry per the Iceberg V3 row-lineage specification.

use anyhow::{Context, Result};
use arrow::array::Array;
use arrow::record_batch::RecordBatch;
use std::collections::HashMap;
use std::sync::Arc;

use super::Table;
use crate::SegmentConfig;
use crate::core::manifest::{IndexFile, ManifestEntry, ManifestManager, ManifestValue};
use crate::core::segment::HybridSegmentWriter;
use object_store::ObjectStoreExt as _;

impl Table {
    /// How a connector should perform writes against this table.
    ///
    /// * `"files"` — tasks may write data files, the driver commits their
    ///   entries ([`Table::stage_data_files_async`] /
    ///   [`Table::commit_staged_entries_async`]). Supported for both V2 and V3
    ///   tables; V3 assigns non-overlapping `first_row_id` ranges at commit
    ///   time under optimistic concurrency control.
    pub fn write_mode(&self) -> &'static str {
        "files"
    }

    /// Write `batches` as data files with their indexes and return the manifest
    /// entries. Does **not** commit anything.
    ///
    /// The returned entries are byte-for-byte what `flush` would commit (paths
    /// relative to the table root, hive-partition prefixed, stats populated,
    /// index files attached), so committing them publishes exactly the write the
    /// engine would have made itself.
    pub async fn stage_data_files_async(
        &self,
        batches: Vec<RecordBatch>,
    ) -> Result<Vec<ManifestEntry>> {
        if batches.is_empty() {
            return Ok(Vec::new());
        }
        if self.write_mode() != "files" {
            anyhow::bail!(
                "staged writes are not supported on format_version {} tables (use write_mode() to choose)",
                self.get_format_version()
            );
        }
        let _maintenance_guard = self.locks.maintenance_lock.read().await;

        let table_schema = self.arrow_schema();
        let aligned = self.align_staged_batches(batches, &table_schema)?;
        self.validate_staged_primary_keys(&aligned).await?;

        let spec = self.schema_state.partition_spec.clone();
        let base_path = self
            .uri
            .strip_prefix("file://")
            .unwrap_or(&self.uri)
            .to_string();

        // Sort + partition, coalescing batches that land in the same partition so
        // a partition becomes one file rather than one per input batch.
        let mut grouped: Vec<(HashMap<String, serde_json::Value>, Vec<RecordBatch>)> = Vec::new();
        for batch in &aligned {
            let sorted = self.apply_sort_order(batch)?;
            for (partition_values, split) in spec.partition_batch(&sorted)? {
                if split.num_rows() == 0 {
                    continue;
                }
                match grouped.iter_mut().find(|(key, _)| key == &partition_values) {
                    Some((_, list)) => list.push(split),
                    None => grouped.push((partition_values, vec![split])),
                }
            }
        }

        let index_columns = self.indexing.index_columns.read().clone();
        let index_all = self.indexing.index_all;
        let index_configs: HashMap<String, crate::core::table::ColumnIndexConfig> =
            self.indexing.index_configs.read().clone();
        let default_device = self.indexing.default_device.read().clone();
        let primary_key = self.schema_state.primary_key.read().clone();
        let build_indexes = (index_all || !index_columns.is_empty() || !primary_key.is_empty())
            && !self.get_defer_indexes();

        let mut entries = Vec::with_capacity(grouped.len());
        for (partition_values, list) in grouped {
            let batch = match list.len() {
                0 => continue,
                1 => match list.into_iter().next() {
                    Some(batch) => batch,
                    None => continue,
                },
                _ => arrow::compute::concat_batches(&list[0].schema(), &list)?,
            };
            let hive_path = spec.partition_to_path(&partition_values);
            let full_base_path = if hive_path.is_empty() {
                base_path.clone()
            } else {
                format!("{}/{}", base_path, hive_path)
            };
            let segment_id = format!("seg_{}", uuid::Uuid::new_v4());

            let config = SegmentConfig::new(&full_base_path, &segment_id)
                .with_index_all(false)
                .with_columns_to_index(Vec::new())
                .with_partition_values(partition_values.clone())
                .with_default_device(default_device.clone())
                .with_parquet_page_bytes(self.get_parquet_page_bytes())
                .with_parquet_row_group_rows(self.get_parquet_row_group_rows());
            let mut writer = HybridSegmentWriter::new(config);
            writer.primary_key = primary_key.clone();
            writer.set_store(self.store.clone());

            let batch_for_write = batch.clone();
            let (mut entry, generated) = tokio::task::spawn_blocking(move || {
                writer.write_batch(&batch_for_write)?;
                Ok::<(ManifestEntry, Vec<String>), anyhow::Error>((
                    writer.to_manifest_entry(),
                    writer.get_generated_files(),
                ))
            })
            .await
            .context("staged write task panicked")??;

            if !hive_path.is_empty() {
                entry.file_path = crate::core::segment::ensure_prefix(&hive_path, &entry.file_path);
                for index_file in &mut entry.index_files {
                    index_file.file_path =
                        crate::core::segment::ensure_prefix(&hive_path, &index_file.file_path);
                }
            }

            self.upload_staged_files(&generated, &hive_path).await?;

            // Build the indexes here, not later: the driver only commits
            // metadata, so there is no post-commit hook on the table that could
            // attach them afterwards.
            if build_indexes {
                let index_files = self
                    .build_staged_indexes(
                        &batch,
                        &partition_values,
                        &segment_id,
                        &hive_path,
                        &index_columns,
                        index_all,
                        &index_configs,
                        default_device.clone(),
                        &primary_key,
                    )
                    .await?;
                if !index_files.is_empty() {
                    entry.index_files = index_files;
                }
            }

            entries.push(entry);
        }

        tracing::info!(
            "Staged {} data file(s) ({} rows) for {}",
            entries.len(),
            entries.iter().map(|e| e.record_count).sum::<i64>(),
            self.uri
        );
        Ok(entries)
    }

    /// Commit entries produced by [`Table::stage_data_files_async`] (possibly in
    /// another process) as a single snapshot.
    ///
    /// Metadata-only: the data files are already durable, so this is cheap,
    /// independent of the write's size, and safe to run on a connector driver.
    pub async fn commit_staged_entries_async(&self, entries: Vec<ManifestEntry>) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let _maintenance_guard = self.locks.maintenance_lock.read().await;
        let _commit_guard = self.locks.commit_lock.lock().await;

        let pk_columns = self.schema_state.primary_key.read().clone();
        let _pk_val_guard = if !pk_columns.is_empty() {
            Some(self.locks.pk_validation_lock.lock().await)
        } else {
            None
        };

        // Cross-process serialization lock for primary key validation and publication
        let _cross_process_guard = self.acquire_pk_publication_lock(&pk_columns).await?;

        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let root_prefix = self.uri.trim_end_matches('/');
        let normalize_rel = |path: &str| -> String {
            path.strip_prefix(root_prefix)
                .unwrap_or(path)
                .trim_start_matches('/')
                .to_string()
        };

        let total_rows: i64 = entries.iter().map(|e| e.record_count).sum();
        let entry_count = entries.len();

        let mut new_manifest = None;
        let mut v3_first_row_id: Option<i64> = None;
        let mut v3_added_rows: Option<i64> = None;
        let mut v3_next_row_id: Option<i64> = None;
        let max_commit_attempts = 50;

        for attempt in 0..max_commit_attempts {
            let (latest_manifest, latest_ver) = manifest_manager.load_latest_direct().await?;
            let existing_entries = if latest_ver > 0 {
                manifest_manager.load_all_entries(&latest_manifest).await?
            } else {
                Vec::new()
            };

            let raw_fv = self
                .get_format_version()
                .max(latest_manifest.format_version);
            let effective_fv = if raw_fv == 0 { 3 } else { raw_fv };

            let existing_paths: std::collections::HashSet<String> = existing_entries
                .iter()
                .map(|e| normalize_rel(&e.file_path))
                .collect();

            let mut pending_entries: Vec<ManifestEntry> = entries
                .iter()
                .filter(|e| !existing_paths.contains(&normalize_rel(&e.file_path)))
                .cloned()
                .collect();

            if pending_entries.is_empty() {
                tracing::debug!(
                    "All {} staged data file(s) already present in {} v{}; converging snapshot publication",
                    entry_count,
                    self.uri,
                    latest_manifest.version
                );
                if effective_fv >= 3 {
                    let entry_rels: std::collections::HashSet<String> = entries
                        .iter()
                        .map(|e| normalize_rel(&e.file_path))
                        .collect();
                    let matched: Vec<&ManifestEntry> = existing_entries
                        .iter()
                        .filter(|e| entry_rels.contains(&normalize_rel(&e.file_path)))
                        .collect();
                    v3_first_row_id = matched.iter().filter_map(|e| e.first_row_id).min();
                    v3_added_rows = Some(matched.iter().map(|e| e.record_count).sum());
                    v3_next_row_id = matched
                        .iter()
                        .filter_map(|e| e.first_row_id.map(|f| f + e.record_count))
                        .max();
                }
                new_manifest = Some(latest_manifest);
                break;
            }

            if !pk_columns.is_empty() {
                self.validate_staged_entries_primary_keys(&pending_entries, &pk_columns, None)
                    .await?;
            }

            let (attempt_first_row_id, attempt_added_rows, attempt_next_row_id) =
                if effective_fv >= 3 {
                    let entry_row_id_base: i64 = existing_entries
                        .iter()
                        .filter_map(|e| e.first_row_id.map(|f| f + e.record_count))
                        .max()
                        .unwrap_or(0);
                    let metadata_next_row_id =
                        crate::core::metadata::TableMetadata::load_latest(self.store.as_ref())
                            .await
                            .ok()
                            .and_then(|m| m.next_row_id)
                            .unwrap_or(0);
                    let row_id_base = entry_row_id_base.max(metadata_next_row_id);
                    let mut next_id = row_id_base;
                    let mut added_rows = 0i64;
                    for entry in &mut pending_entries {
                        // Assign contiguous, non-overlapping Iceberg V3 row-id
                        // ranges at commit time; Parquet files without a
                        // physical `_row_id` inherit `first_row_id + pos`.
                        entry.first_row_id = Some(next_id);
                        next_id += entry.record_count.max(0);
                        added_rows += entry.record_count.max(0);
                    }
                    (Some(row_id_base), Some(added_rows), Some(next_id))
                } else {
                    (None, None, None)
                };

            if let Some(ref guard) = _cross_process_guard {
                guard.verify_valid().await?;
            }

            let commit_metadata = crate::core::manifest::CommitMetadata {
                // Serialize V3 commits under OCC even without primary keys so
                // concurrent staged commits never assign overlapping row IDs.
                expected_version: if !pk_columns.is_empty() || effective_fv >= 3 {
                    Some(latest_ver)
                } else {
                    None
                },
                format_version: Some(effective_fv),
                publication_fence: _cross_process_guard.as_ref().map(|g| g.fencing_verifier()),
                ..Default::default()
            };

            match manifest_manager
                .commit(&pending_entries, &[], commit_metadata)
                .await
            {
                Ok(manifest) => {
                    v3_first_row_id = attempt_first_row_id;
                    v3_added_rows = attempt_added_rows;
                    v3_next_row_id = attempt_next_row_id;
                    new_manifest = Some(manifest);
                    break;
                }
                Err(err)
                    if matches!(
                        err.downcast_ref::<crate::core::error::BenoDbError>(),
                        Some(crate::core::error::BenoDbError::ManifestVersionMismatch { .. })
                    ) =>
                {
                    tracing::debug!(
                        attempt,
                        "Concurrent manifest publication detected; reloading manifest and re-validating primary keys / V3 row-id ranges"
                    );
                    let delay_ms = 10 + (rand::random::<u64>() % 25);
                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        let new_manifest = new_manifest.ok_or_else(|| {
            anyhow::anyhow!(
                "Failed to commit staged entries to {} after max retries due to concurrent updates",
                self.uri
            )
        })?;

        self.ensure_table_metadata_async(&new_manifest).await?;
        self.publish_snapshot_with_lineage_async(
            &new_manifest,
            "append",
            v3_first_row_id,
            v3_added_rows,
            v3_next_row_id,
        )
        .await?;

        tracing::info!(
            "Committed {} staged data file(s) ({} rows) to {} as snapshot v{}",
            entry_count,
            total_rows,
            self.uri,
            new_manifest.version
        );
        Ok(())
    }

    /// Coerce `batches` to the table schema: cast mismatched types, NULL-fill
    /// columns the batch does not carry, and reject columns the table does not
    /// declare (a staged commit cannot carry an evolved schema).
    fn align_staged_batches(
        &self,
        batches: Vec<RecordBatch>,
        table_schema: &arrow::datatypes::SchemaRef,
    ) -> Result<Vec<RecordBatch>> {
        let mut aligned = Vec::with_capacity(batches.len());
        for batch in batches {
            for field in batch.schema().fields() {
                if table_schema.field_with_name(field.name()).is_err() {
                    anyhow::bail!(
                        "staged write carries column '{}' which the table does not declare; \
                         staged writes cannot evolve the schema",
                        field.name()
                    );
                }
            }
            let mut columns = Vec::with_capacity(table_schema.fields().len());
            for field in table_schema.fields() {
                match batch.column_by_name(field.name()) {
                    Some(column) if column.data_type() == field.data_type() => {
                        columns.push(column.clone())
                    }
                    Some(column) => columns.push(arrow::compute::cast(column, field.data_type())?),
                    None => columns.push(arrow::array::new_null_array(
                        field.data_type(),
                        batch.num_rows(),
                    )),
                }
            }
            aligned.push(RecordBatch::try_new(table_schema.clone(), columns)?);
        }
        Ok(aligned)
    }

    /// Enforce the primary-key invariant the buffered write path enforces:
    /// no NULL keys, no duplicates inside the write, none already in storage.
    async fn validate_staged_primary_keys(&self, batches: &[RecordBatch]) -> Result<()> {
        let pk_columns = self.schema_state.primary_key.read().clone();
        if pk_columns.is_empty() {
            return Ok(());
        }

        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for batch in batches {
            let key_columns: Vec<_> = pk_columns
                .iter()
                .filter_map(|name| batch.column_by_name(name).cloned())
                .collect();
            if key_columns.len() != pk_columns.len() {
                continue;
            }
            for row in 0..batch.num_rows() {
                let mut val_strings = Vec::with_capacity(pk_columns.len());
                for (col_idx, column) in key_columns.iter().enumerate() {
                    let value = ManifestValue::from_array(column, row);
                    if matches!(value, ManifestValue::Null) {
                        return Err(anyhow::Error::from(
                            crate::core::error::BenoDbError::NullConstraintViolation {
                                column: pk_columns[col_idx].clone(),
                            },
                        ));
                    }
                    val_strings.push(value.to_string());
                }
                let key = crate::core::manifest::encode_composite_key(
                    val_strings.iter().map(|s| s.as_str()),
                );
                if !seen.insert(key.clone()) {
                    return Err(anyhow::Error::from(
                        crate::core::error::BenoDbError::PrimaryKeyViolation { key },
                    ));
                }
            }
        }

        let mut storage_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
        for batch in batches {
            let key_columns: Vec<_> = pk_columns
                .iter()
                .filter_map(|name| batch.column_by_name(name).cloned())
                .collect();
            if key_columns.len() != pk_columns.len() {
                continue;
            }
            for row in 0..batch.num_rows() {
                let mut val_strings = Vec::with_capacity(pk_columns.len());
                for column in &key_columns {
                    let value = ManifestValue::from_array(column, row);
                    val_strings.push(value.to_string());
                }
                storage_keys.insert(crate::core::manifest::encode_composite_key(
                    val_strings.iter().map(|s| s.as_str()),
                ));
            }
        }
        if let Some(key) = self
            .check_pk_keys_in_storage_async(&pk_columns, &storage_keys)
            .await?
        {
            return Err(anyhow::Error::from(
                crate::core::error::BenoDbError::PrimaryKeyViolation { key },
            ));
        }
        Ok(())
    }

    /// Enforce primary-key uniqueness across staged entries and against committed
    /// storage at the commit boundary (under commit_lock and pk_validation_lock).
    pub(crate) async fn validate_staged_entries_primary_keys(
        &self,
        entries: &[ManifestEntry],
        pk_columns: &[String],
        exclude_commit_id: Option<uuid::Uuid>,
    ) -> Result<()> {
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

        // 1. Pre-populate seen keys from any active in-flight write buffer or staging commit
        {
            let pc_guard = self.commit_buffer.pending_commit.lock();
            let pending = self.commit_buffer.pending_writes.read();
            let staging_iter = pc_guard
                .as_ref()
                .filter(|pc| {
                    pc.phase == super::CommitPhase::Staging && Some(pc.id) != exclude_commit_id
                })
                .into_iter()
                .flat_map(|pc| pc.batches.iter());
            for b_batch in staging_iter.chain(pending.iter().map(|p| &p.batch)) {
                let key_cols: Vec<_> = pk_columns
                    .iter()
                    .filter_map(|name| b_batch.column_by_name(name))
                    .collect();
                if key_cols.len() == pk_columns.len() {
                    for r in 0..b_batch.num_rows() {
                        let mut val_strings = Vec::with_capacity(pk_columns.len());
                        for col in &key_cols {
                            val_strings.push(ManifestValue::from_array(col, r).to_string());
                        }
                        let tuple_key = crate::core::manifest::encode_composite_key(
                            val_strings.iter().map(|s| s.as_str()),
                        );
                        seen.insert(tuple_key);
                    }
                }
            }
        }

        let table_schema = self.arrow_schema();
        let mut pk_fields = Vec::with_capacity(pk_columns.len());
        for name in pk_columns {
            match table_schema.field_with_name(name) {
                Ok(field) => pk_fields.push(field.clone()),
                Err(_) => {
                    return Err(anyhow::Error::from(
                        crate::core::error::BenoDbError::ColumnNotFound {
                            column: name.clone(),
                            table: Some(self.uri.clone()),
                        },
                    ));
                }
            }
        }
        let proj_schema = Arc::new(arrow::datatypes::Schema::new(pk_fields));

        use futures::StreamExt;
        let mut storage_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
        for entry in entries {
            let reader = self.segment_reader(entry)?;
            let mut stream = reader.stream_all(Some(proj_schema.clone())).await?;
            while let Some(batch_res) = stream.next().await {
                let batch = batch_res?;
                let key_columns: Vec<_> = pk_columns
                    .iter()
                    .filter_map(|name| batch.column_by_name(name).cloned())
                    .collect();
                if key_columns.len() != pk_columns.len() {
                    return Err(anyhow::Error::from(
                        crate::core::error::BenoDbError::SchemaIncompatible {
                            reason: format!(
                                "Staged file batch is missing required primary key columns: expected {:?}, found {:?}",
                                pk_columns,
                                batch
                                    .schema()
                                    .fields()
                                    .iter()
                                    .map(|f| f.name().as_str())
                                    .collect::<Vec<_>>()
                            ),
                        },
                    ));
                }
                for row in 0..batch.num_rows() {
                    let mut val_strings = Vec::with_capacity(pk_columns.len());
                    for (col_idx, column) in key_columns.iter().enumerate() {
                        let value = ManifestValue::from_array(column, row);
                        if matches!(value, ManifestValue::Null) {
                            return Err(anyhow::Error::from(
                                crate::core::error::BenoDbError::NullConstraintViolation {
                                    column: pk_columns[col_idx].clone(),
                                },
                            ));
                        }
                        val_strings.push(value.to_string());
                    }
                    let key = crate::core::manifest::encode_composite_key(
                        val_strings.iter().map(|s| s.as_str()),
                    );
                    if !seen.insert(key.clone()) {
                        return Err(anyhow::Error::from(
                            crate::core::error::BenoDbError::PrimaryKeyViolation { key },
                        ));
                    }
                    storage_keys.insert(key);
                }
            }
        }

        if let Some(key) = self
            .check_pk_keys_in_storage_async(pk_columns, &storage_keys)
            .await?
        {
            return Err(anyhow::Error::from(
                crate::core::error::BenoDbError::PrimaryKeyViolation { key },
            ));
        }
        Ok(())
    }

    /// Upload the local staging files produced by a segment writer.
    async fn upload_staged_files(&self, files: &[String], hive_path: &str) -> Result<()> {
        if !(self.uri.contains("://") && !self.uri.starts_with("file://")) {
            return Ok(());
        }
        for local_path in files {
            let filename = local_path
                .split('/')
                .next_back()
                .unwrap_or(local_path)
                .to_string();
            let remote = if hive_path.is_empty() {
                filename
            } else {
                format!("{}/{}", hive_path, filename)
            };
            self.upload_staged_file(local_path, &remote).await?;
        }
        Ok(())
    }

    /// Stream one local file into the object store and remove it.
    async fn upload_staged_file(&self, local_path: &str, remote_path: &str) -> Result<()> {
        use object_store::path::Path as ObjectPath;
        use tokio::io::AsyncReadExt;

        let mut file = tokio::fs::File::open(local_path)
            .await
            .with_context(|| format!("failed to open staged file {}", local_path))?;
        let remote = ObjectPath::from(remote_path);
        let mut upload = self
            .store
            .put_multipart(&remote)
            .await
            .with_context(|| format!("failed to initiate upload to {}", remote_path))?;
        // Accumulate to a legal part size before emitting. `tokio::fs::File::read`
        // returns at most 2 MiB per call, so emitting per read produced 2 MiB
        // non-final parts, which S3 and GCS reject with `EntityTooSmall`. The
        // size is derived from the object length so the part count stays within
        // the provider limits; see `storage::multipart_part_bytes`.
        let object_len = file.metadata().await.map(|m| m.len()).unwrap_or(0);
        let part_bytes = crate::core::storage::multipart_part_bytes(object_len);
        let mut buffer = vec![0u8; 1024 * 1024];
        let mut part: Vec<u8> = Vec::with_capacity(part_bytes);
        loop {
            let read = file
                .read(&mut buffer)
                .await
                .with_context(|| format!("failed to read staged file {}", local_path))?;
            if read == 0 {
                break;
            }
            part.extend_from_slice(&buffer[..read]);
            if part.len() >= part_bytes {
                let full = std::mem::replace(&mut part, Vec::with_capacity(part_bytes));
                upload
                    .put_part(full.into())
                    .await
                    .with_context(|| format!("failed to upload a part to {}", remote_path))?;
            }
        }
        if !part.is_empty() {
            upload
                .put_part(part.into())
                .await
                .with_context(|| format!("failed to upload the final part to {}", remote_path))?;
        }
        upload
            .complete()
            .await
            .with_context(|| format!("failed to complete upload to {}", remote_path))?;
        let _ = tokio::fs::remove_file(local_path).await;
        Ok(())
    }

    /// Build one data file's indexes and return them (paths relative to the
    /// table root, hive-partition prefixed).
    #[allow(clippy::too_many_arguments)]
    async fn build_staged_indexes(
        &self,
        batch: &RecordBatch,
        partition_values: &HashMap<String, serde_json::Value>,
        segment_id: &str,
        hive_path: &str,
        index_columns: &[String],
        index_all: bool,
        index_configs: &HashMap<String, crate::core::table::ColumnIndexConfig>,
        default_device: Option<String>,
        primary_key: &[String],
    ) -> Result<Vec<IndexFile>> {
        // Route staged builds through the same process-wide gate as the flush
        // path so a bulk `stage` cannot exceed the index-build memory budget
        // alongside concurrent writers.
        let _queue_guard = super::IndexBuildQueueGuard::new();
        let _permit = self.acquire_index_build_permit().await?;

        let base_path = self
            .uri
            .strip_prefix("file://")
            .unwrap_or(&self.uri)
            .to_string();
        let full_base_path = if hive_path.is_empty() {
            base_path
        } else {
            format!("{}/{}", base_path, hive_path)
        };
        let parquet_path = if hive_path.is_empty() {
            format!("{}.parquet", segment_id)
        } else {
            format!("{}/{}.parquet", hive_path, segment_id)
        };

        let config = SegmentConfig::new(&full_base_path, segment_id)
            .with_index_all(index_all)
            .with_columns_to_index(index_columns.to_vec())
            .with_partition_values(partition_values.clone())
            .with_column_devices(
                index_configs
                    .iter()
                    .filter_map(|(column, cfg)| {
                        cfg.device.as_ref().map(|d| (column.clone(), d.clone()))
                    })
                    .collect(),
            )
            .with_default_device(default_device)
            .with_parquet_path(parquet_path);

        let mut writer = HybridSegmentWriter::new(config).with_index_configs(index_configs.clone());
        writer.primary_key = primary_key.to_vec();
        writer.set_store(self.store.clone());

        writer
            .build_indexes(batch, 0)
            .context("failed to build staged indexes")?;
        writer.finish_indexing().await?;
        writer.upload_to_store().await?;

        let mut index_files = writer.to_manifest_entry().index_files;
        if !hive_path.is_empty() {
            for index_file in &mut index_files {
                index_file.file_path =
                    crate::core::segment::ensure_prefix(hive_path, &index_file.file_path);
            }
        }
        Ok(index_files)
    }

    /// Create the Iceberg metadata skeleton if this table has none yet, so the
    /// snapshot the caller is about to publish has somewhere to land.
    async fn ensure_table_metadata_async(
        &self,
        new_manifest: &crate::core::manifest::Manifest,
    ) -> Result<()> {
        if self.catalog_state.catalog.is_some() {
            // A catalog owns the metadata location; `publish_snapshot_async`
            // resolves it and reports a genuinely missing table.
            return Ok(());
        }
        let fallback_schema = self.arrow_schema();
        let uri_clone = self.uri.clone();
        let manifest_clone = new_manifest.clone();
        let raw_fv = self.get_format_version().max(new_manifest.format_version);
        let eff_fv = if raw_fv == 0 { 3 } else { raw_fv };

        crate::core::metadata::TableMetadata::commit_update_atomic(
            self.store.as_ref(),
            new_manifest.version.max(1) as i32,
            move |existing| {
                if let Some(meta) = existing {
                    return Ok(crate::core::metadata::MetadataUpdateOutcome::AlreadyCurrent(meta));
                }
                let schema = manifest_clone.schemas.last().cloned().unwrap_or_else(|| {
                    crate::core::manifest::Schema::from_arrow(&fallback_schema, 0)
                });
                let mut metadata = crate::core::metadata::TableMetadata::new(
                    eff_fv,
                    uuid::Uuid::new_v4().to_string(),
                    uri_clone.clone(),
                    schema,
                    manifest_clone.partition_spec.clone(),
                    manifest_clone
                        .sort_orders
                        .first()
                        .cloned()
                        .unwrap_or_default(),
                );
                metadata.current_schema_id = manifest_clone.current_schema_id;
                metadata.default_spec_id = manifest_clone.default_spec_id;
                metadata.default_sort_order_id = manifest_clone.default_sort_order_id;
                metadata.last_column_id = manifest_clone.last_column_id;
                Ok(crate::core::metadata::MetadataUpdateOutcome::Updated(
                    metadata,
                ))
            },
        )
        .await?;
        Ok(())
    }
}

impl Table {
    /// Register externally-written Parquet files into the table **in place**
    /// (zero-copy ingest, #155).
    ///
    /// `files` are table-relative paths (`seg_x.parquet`, or a hive partition
    /// path `year=2024/seg_x.parquet`) or absolute paths/URIs under the table
    /// root. Only each file's Parquet footer is read — the data is **never
    /// copied or rewritten**. Requirements:
    ///
    /// * the file's Parquet schema must match the table schema (column names,
    ///   Arrow types) and carry the table's Iceberg field ids in its
    ///   `PARQUET:field_id` metadata (what `write_batch` emits);
    /// * `record_count` and `column_stats` come from the footer (min/max merged
    ///   across row groups), `file_size_bytes` from the object metadata;
    /// * for a partitioned table the hive segments `name=value` supply the
    ///   partition values;
    /// * both format version 2 and 3 tables (V3 assigns non-overlapping
    ///   `first_row_id` ranges at commit time under OCC);
    /// * the whole batch lands in **one** manifest commit (reusing
    ///   [`Table::commit_staged_entries_async`], which also skips
    ///   already-registered paths and enforces the primary-key invariant —
    ///   that check reads only the PK columns of the registered files);
    /// * no index artifacts are attached. A detached overlay can index the
    ///   registered files read-only; per-segment indexes can be built later
    ///   with `build_deferred_indexes_async`.
    ///
    /// Returns the newly-registered manifest entries (already-known paths are
    /// skipped).
    pub async fn register_parquet_files_async(
        &self,
        files: &[String],
    ) -> Result<Vec<ManifestEntry>> {
        if files.is_empty() {
            return Ok(Vec::new());
        }
        let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);
        let (manifest, existing_entries, _version) = manifest_manager.load_latest_full().await?;
        let schema = manifest
            .schemas
            .iter()
            .find(|s| s.schema_id == manifest.current_schema_id)
            .or_else(|| manifest.schemas.last())
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "register_parquet_files: table has no schema — create the table with a schema first"
                )
            })?;
        let expected_arrow = schema.to_arrow();
        let spec = manifest.partition_spec.clone();

        let existing_paths: std::collections::HashSet<String> = existing_entries
            .iter()
            .map(|e| crate::core::segment::relativize_against(&self.uri, &e.file_path))
            .collect();

        let mut new_entries: Vec<ManifestEntry> = Vec::new();
        for file in files {
            let raw = file.trim();
            if raw.is_empty() {
                continue;
            }
            if (raw.contains("://") || raw.starts_with('/'))
                && !crate::core::segment::path_is_under(raw, &self.uri)
            {
                anyhow::bail!(
                    "register_parquet_files: '{raw}' is outside the table root '{}'",
                    self.uri
                );
            }
            let rel = crate::core::segment::relativize_against(&self.uri, raw);
            if rel.split('/').any(|seg| seg == "..") {
                anyhow::bail!(
                    "register_parquet_files: '{raw}' escapes the table root '{}'",
                    self.uri
                );
            }
            if existing_paths.contains(&rel) {
                tracing::debug!(file = %rel, "register_parquet_files: already registered — skipping");
                continue;
            }
            let path = object_store::path::Path::parse(&rel).with_context(|| {
                format!(
                    "register_parquet_files: invalid path '{raw}' under table root '{}'",
                    self.uri
                )
            })?;
            let head = self.store.head(&path).await.with_context(|| {
                format!("register_parquet_files: '{raw}' not found in the object store")
            })?;

            // Footer only — the data pages are never read here.
            let mut reader = crate::core::reader::object_store_reader::ObjectStoreReader::new(
                self.store.clone(),
                path.clone(),
            );
            let options = parquet::arrow::arrow_reader::ArrowReaderOptions::new();
            let arrow_meta =
                parquet::arrow::arrow_reader::ArrowReaderMetadata::load_async(&mut reader, options)
                    .await
                    .with_context(|| {
                        format!("register_parquet_files: cannot read Parquet footer of '{rel}'")
                    })?;
            let pq_meta = arrow_meta.metadata();

            validate_registered_parquet_schema(&schema, &expected_arrow, arrow_meta.schema())
                .with_context(|| format!("register_parquet_files: '{rel}'"))?;
            let partition_values = partition_values_from_hive_path(&rel, &spec, &schema)
                .with_context(|| format!("register_parquet_files: '{rel}'"))?;

            new_entries.push(ManifestEntry {
                file_path: rel,
                file_size_bytes: head.size as i64,
                record_count: pq_meta.file_metadata().num_rows(),
                column_stats: column_stats_from_parquet_metadata(pq_meta),
                partition_values,
                ..Default::default()
            });
        }

        if new_entries.is_empty() {
            return Ok(Vec::new());
        }
        let count = new_entries.len();
        self.commit_staged_entries_async(new_entries.clone())
            .await?;
        tracing::info!(
            files = count,
            "register_parquet_files: registered externally-written Parquet files in place"
        );
        Ok(new_entries)
    }

    /// Synchronous wrapper around [`Table::register_parquet_files_async`].
    pub fn register_parquet_files(&self, files: &[String]) -> Result<Vec<ManifestEntry>> {
        self.runtime()
            .block_on(self.register_parquet_files_async(files))
    }
}

/// Validate an externally-written Parquet file against the table schema: same
/// column set and Arrow types, and the table's Iceberg field ids in the
/// `PARQUET:field_id` metadata (#155).
fn validate_registered_parquet_schema(
    schema: &crate::core::manifest::Schema,
    expected: &arrow::datatypes::Schema,
    actual: &arrow::datatypes::Schema,
) -> Result<()> {
    for field in expected.fields() {
        let Some(actual_field) = actual.field_with_name(field.name()).ok() else {
            anyhow::bail!("column '{}' is missing from the Parquet file", field.name());
        };
        if actual_field.data_type() != field.data_type() {
            anyhow::bail!(
                "column '{}' has type {:?} in the Parquet file, the table expects {:?}",
                field.name(),
                actual_field.data_type(),
                field.data_type()
            );
        }
        if let Some(id) = schema
            .fields
            .iter()
            .find(|f| f.name == *field.name())
            .map(|f| f.id)
        {
            let found = actual_field
                .metadata()
                .get(parquet::arrow::PARQUET_FIELD_ID_META_KEY)
                .cloned();
            let expected_id = id.to_string();
            if found.as_deref() != Some(expected_id.as_str()) {
                anyhow::bail!(
                    "column '{}' must carry Iceberg field id {expected_id} in PARQUET:field_id metadata (found {:?})",
                    field.name(),
                    found
                );
            }
        }
    }
    for field in actual.fields() {
        if expected.field_with_name(field.name()).is_err() {
            // Iceberg V3 data files written by BenoDB carry physical row-lineage
            // metadata columns alongside the user schema.
            let is_v3_lineage_col = matches!(
                field.name().as_str(),
                "_row_id" | "_last_updated_sequence_number"
            );
            if is_v3_lineage_col && field.data_type() == &arrow::datatypes::DataType::Int64 {
                continue;
            }
            anyhow::bail!(
                "column '{}' is in the Parquet file but not in the table schema",
                field.name()
            );
        }
    }
    Ok(())
}

/// Derive partition values from a hive-style path (`name=value/.../file.parquet`)
/// for a partitioned table; an unpartitioned table yields an empty map (#155).
fn partition_values_from_hive_path(
    rel: &str,
    spec: &crate::core::manifest::PartitionSpec,
    schema: &crate::core::manifest::Schema,
) -> Result<HashMap<String, serde_json::Value>> {
    if spec.fields.is_empty() {
        return Ok(HashMap::new());
    }
    let mut out = HashMap::new();
    for field in &spec.fields {
        let mut prefix = field.name.clone();
        prefix.push('=');
        let Some(seg) = rel.split('/').find_map(|s| s.strip_prefix(&prefix)) else {
            anyhow::bail!(
                "partitioned table: path '{rel}' has no hive segment '{}{}' (expected 'name=value' directories)",
                field.name,
                '='
            );
        };
        let decoded = percent_decode(seg);
        let source_type = field
            .source_id
            .or_else(|| field.source_ids.first().copied())
            .and_then(|id| schema.fields.iter().find(|f| f.id == id))
            .map(|f| f.type_str.to_lowercase());
        let value = if field.transform == "identity" {
            let t = source_type.as_deref().unwrap_or("string");
            if t.contains("int") || t.contains("long") {
                decoded
                    .parse::<i64>()
                    .map(serde_json::Value::from)
                    .map_err(|_| {
                        anyhow::anyhow!(
                            "partition value '{decoded}' is not an integer for column '{}'",
                            field.name
                        )
                    })?
            } else if t.contains("float") || t.contains("double") {
                decoded
                    .parse::<f64>()
                    .ok()
                    .and_then(serde_json::Number::from_f64)
                    .map(serde_json::Value::Number)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "partition value '{decoded}' is not a number for column '{}'",
                            field.name
                        )
                    })?
            } else if t.contains("bool") {
                decoded
                    .parse::<bool>()
                    .map(serde_json::Value::Bool)
                    .map_err(|_| {
                        anyhow::anyhow!(
                            "partition value '{decoded}' is not a boolean for column '{}'",
                            field.name
                        )
                    })?
            } else {
                serde_json::Value::String(decoded)
            }
        } else {
            // Numeric transforms (year/month/day/bucket/truncate) encode numbers.
            match decoded.parse::<i64>() {
                Ok(n) => serde_json::Value::from(n),
                Err(_) => serde_json::Value::String(decoded),
            }
        };
        out.insert(field.name.clone(), value);
    }
    Ok(out)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                out.push((hi * 16 + lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Column stats from an external file's Parquet footer: min/max merged across
/// row groups, null counts summed (#155). Mirrors `merge_parquet_stats`.
fn column_stats_from_parquet_metadata(
    meta: &parquet::file::metadata::ParquetMetaData,
) -> HashMap<String, crate::core::manifest::ColumnStats> {
    use parquet::file::statistics::Statistics as ParquetStats;
    let mut out: HashMap<String, crate::core::manifest::ColumnStats> = HashMap::new();
    for rg in meta.row_groups() {
        for col in rg.columns() {
            let name = col.column_path().string();
            let entry = out.entry(name).or_default();
            let Some(stats) = col.statistics() else {
                continue;
            };
            entry.null_count += stats.null_count_opt().unwrap_or(0) as i64;
            if entry.distinct_count.is_none() {
                entry.distinct_count = stats.distinct_count_opt().map(|v| v as i64);
            }
            let (min, max): (Option<ManifestValue>, Option<ManifestValue>) = match stats {
                ParquetStats::Int32(s) => (
                    s.min_opt().map(|&v| ManifestValue::Int32(v)),
                    s.max_opt().map(|&v| ManifestValue::Int32(v)),
                ),
                ParquetStats::Int64(s) => (
                    s.min_opt().map(|&v| ManifestValue::Int64(v)),
                    s.max_opt().map(|&v| ManifestValue::Int64(v)),
                ),
                ParquetStats::Float(s) => (
                    s.min_opt().map(|&v| ManifestValue::Float32(v)),
                    s.max_opt().map(|&v| ManifestValue::Float32(v)),
                ),
                ParquetStats::Double(s) => (
                    s.min_opt().map(|&v| ManifestValue::Float64(v)),
                    s.max_opt().map(|&v| ManifestValue::Float64(v)),
                ),
                ParquetStats::ByteArray(s) => {
                    let to_v = |b: &parquet::data_type::ByteArray| {
                        std::str::from_utf8(b.as_ref())
                            .ok()
                            .map(|v| ManifestValue::String(v.to_string()))
                    };
                    (s.min_opt().and_then(to_v), s.max_opt().and_then(to_v))
                }
                ParquetStats::Boolean(s) => (
                    s.min_opt().map(|&v| ManifestValue::Boolean(v)),
                    s.max_opt().map(|&v| ManifestValue::Boolean(v)),
                ),
                _ => (None, None),
            };
            if let Some(m) = min {
                entry.min = Some(match entry.min.take() {
                    Some(prev) if !manifest_value_lt(&m, &prev) => prev,
                    _ => m,
                });
            }
            if let Some(m) = max {
                entry.max = Some(match entry.max.take() {
                    Some(prev) if !manifest_value_lt(&prev, &m) => prev,
                    _ => m,
                });
            }
        }
    }
    out
}

fn manifest_value_lt(a: &ManifestValue, b: &ManifestValue) -> bool {
    match (a, b) {
        (ManifestValue::Int32(x), ManifestValue::Int32(y)) => x < y,
        (ManifestValue::Int64(x), ManifestValue::Int64(y)) => x < y,
        (ManifestValue::Float32(x), ManifestValue::Float32(y)) => x < y,
        (ManifestValue::Float64(x), ManifestValue::Float64(y)) => x < y,
        (ManifestValue::String(x), ManifestValue::String(y)) => x < y,
        (ManifestValue::Boolean(x), ManifestValue::Boolean(y)) => x < y,
        _ => false,
    }
}
