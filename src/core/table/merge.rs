// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

/// ACID Merge (Upsert) implementation for Table.
///
/// Supports:
/// - Merge-on-Read (MoR): generates deletion vectors and appends new records.
/// - Merge-on-Write (MoW): rewrites affected Parquet segments with updated records.
use anyhow::Result;
use arrow::array::Array;
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};
use std::collections::HashSet;
use std::sync::Arc;

use super::Table;
use crate::core::manifest::ManifestManager;
use crate::core::merge::{MergeCommitAction, MergePlanner, align_batch_to_schema};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeMode {
    MergeOnRead,
    CopyOnWrite,
}

impl Table {
    /// Merge (Upsert) Arrow `RecordBatch`es into the table.
    ///
    /// Explicit Arrow-named alias for [`Self::merge`].
    pub fn merge_arrow(
        &self,
        batches: Vec<RecordBatch>,
        key_column: &str,
        mode: MergeMode,
    ) -> Result<()> {
        self.merge(batches, key_column, mode)
    }

    /// Merge (Upsert) a native Rust [`polars::prelude::DataFrame`] into the table
    /// via the zero-copy Arrow C Data Interface (`--features polars`).
    #[cfg(feature = "polars")]
    pub fn merge_polars(
        &self,
        df: &mut polars::prelude::DataFrame,
        key_column: &str,
        mode: MergeMode,
    ) -> Result<()> {
        use anyhow::Context;

        df.align_chunks_par();
        let n_chunks = df.n_chunks();
        let mut batches = Vec::with_capacity(n_chunks);
        for chunk_idx in 0..n_chunks {
            let mut fields = Vec::with_capacity(df.width());
            let mut arrays = Vec::with_capacity(df.width());
            for col in df.get_columns() {
                let series = col.as_materialized_series();
                let polars_arr = series.chunks()[chunk_idx].clone();
                let (c_arr, c_schema) = polars_arrow::ffi::export_array_to_c(polars_arr);
                // Safety: `c_arr` and `c_schema` are freshly exported by `polars_arrow::ffi`
                // and share the standard Arrow C Data Interface ABI with `arrow::ffi`.
                let arrow_arr = unsafe {
                    let ffi_arr = std::mem::transmute::<
                        polars_arrow::ffi::ArrowArray,
                        arrow::ffi::FFI_ArrowArray,
                    >(c_arr);
                    let ffi_schema = std::mem::transmute::<
                        polars_arrow::ffi::ArrowSchema,
                        arrow::ffi::FFI_ArrowSchema,
                    >(c_schema);
                    arrow::ffi::from_ffi(ffi_arr, &ffi_schema).with_context(|| {
                        format!("Arrow FFI import failed for column '{}'", col.name())
                    })?
                };
                let arrow_data = arrow::array::make_array(arrow_arr);
                fields.push(arrow::datatypes::Field::new(
                    col.name().as_str(),
                    arrow_data.data_type().clone(),
                    arrow_data.null_count() > 0,
                ));
                arrays.push(arrow_data);
            }
            let schema = Arc::new(arrow::datatypes::Schema::new(fields));
            batches.push(RecordBatch::try_new(schema, arrays)?);
        }
        self.merge(batches, key_column, mode)
    }

    /// Merge (Upsert) batches into the table
    pub fn merge(
        &self,
        batches: Vec<RecordBatch>,
        key_column: &str,
        mode: MergeMode,
    ) -> Result<()> {
        self.ensure_writable()?;
        if batches.is_empty() {
            return Ok(());
        }

        self.block_on_io(async {
            let _maintenance_guard = self.locks.maintenance_lock.write().await;
            self.flush_unlocked_async().await?;

            let table_schema = self.arrow_schema();
            let target_schema = if table_schema.fields().is_empty() {
                batches[0].schema()
            } else {
                table_schema.clone()
            };
            let aligned_batches: Vec<RecordBatch> = batches
                .iter()
                .map(|b| align_batch_to_schema(b, &target_schema))
                .collect::<Result<Vec<_>>>()?;
            let source_batch = arrow::compute::concat_batches(&target_schema, &aligned_batches)?;
            let schema = source_batch.schema();

            let key_cols: Vec<&str> = key_column.split(',').collect();

            // Build RowConverter to encode source keys for fast comparison
            let mut col_indices = Vec::new();
            let mut fields = Vec::new();
            for &col_name in &key_cols {
                let idx = schema.index_of(col_name)?;
                col_indices.push(idx);
                fields.push(SortField::new(schema.field(idx).data_type().clone()));
            }

            let converter = RowConverter::new(fields)?;
            let key_arrays: Vec<Arc<dyn Array>> = col_indices
                .iter()
                .map(|&idx| source_batch.column(idx).clone())
                .collect();
            let source_rows = converter.convert_columns(&key_arrays)?;

            let mut source_keys_encoded = Vec::with_capacity(source_batch.num_rows());
            let mut source_key_set = HashSet::new();
            for i in 0..source_batch.num_rows() {
                let encoded = source_rows.row(i).as_ref().to_vec();
                source_keys_encoded.push(encoded.clone());
                source_key_set.insert(encoded);
            }

            let _commit_guard = self.locks.commit_lock.lock().await;
            let pk_cols = self.schema_state.primary_key.read().clone();
            let lock_cols = if !pk_cols.is_empty() {
                pk_cols.clone()
            } else {
                key_cols.iter().map(|s| (*s).to_string()).collect()
            };
            let cross_process_guard = self.acquire_pk_publication_lock(&lock_cols).await?;
            let fence = cross_process_guard.as_ref().map(|g| g.fencing_verifier());

            let merge_res: Result<()> = async {
                let manifest_manager = ManifestManager::new(self.store.clone(), "", &self.uri);

                // Load the latest durable manifest and entries directly (bypassing stale caches).
                let (manifest, candidate_entries_arc, base_version) =
                    manifest_manager.load_latest_direct_full_arc().await?;
                let candidate_entries = candidate_entries_arc.as_ref();
                let iceberg_schema = manifest
                    .schemas
                    .iter()
                    .find(|s| s.schema_id == manifest.current_schema_id)
                    .or_else(|| manifest.schemas.last())
                    .cloned();

                let raw_fv = self.get_format_version().max(manifest.format_version);
                let effective_fv = if raw_fv == 0 { 2 } else { raw_fv };
                let entry_row_id_base: i64 = candidate_entries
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
                let sequence_number = (base_version + 1) as i64;

                // `MergePlanner::runtime_block_on` automatically bridges into the ambient
                // multi-thread runtime via `block_in_place` or a scoped thread otherwise.
                let planner = MergePlanner::new()
                    .with_table_context(
                        self.store.clone(),
                        self.data_store.clone(),
                        (*self.schema_state.partition_spec).clone(),
                        iceberg_schema,
                        if table_schema.fields().is_empty() {
                            None
                        } else {
                            Some(table_schema)
                        },
                        pk_cols,
                        self.indexing.index_all,
                        self.indexing.index_columns.read().clone(),
                        self.indexing.index_configs.read().clone(),
                        self.indexing.default_device.read().clone(),
                        self.indexing.global_centroids.read().clone(),
                        effective_fv,
                    )
                    .with_v3_lineage(row_id_base, sequence_number)
                    .with_defer_indexes(self.get_defer_indexes());

                // Prune segments
                let pruned_entries = planner.prune_segments(
                    &self.uri,
                    candidate_entries,
                    &key_cols,
                    &source_batch,
                )?;

                // Execute merge
                let commit_actions = planner.execute_merge(
                    &self.uri,
                    mode,
                    &key_cols,
                    &source_keys_encoded,
                    &source_key_set,
                    &source_batch,
                    &pruned_entries,
                )?;

                let mut add_entries = Vec::new();
                let mut remove_paths = Vec::new();

                for action in commit_actions {
                    match action {
                        MergeCommitAction::ReplaceData {
                            old_segment_path,
                            new_entry,
                        } => {
                            remove_paths.push(old_segment_path);
                            add_entries.push(new_entry);
                        }
                        MergeCommitAction::AddDelete {
                            old_segment_path,
                            updated_entry,
                        } => {
                            remove_paths.push(old_segment_path);
                            add_entries.push(updated_entry);
                        }
                        MergeCommitAction::AddData { new_entry } => {
                            add_entries.push(new_entry);
                        }
                    }
                }

                if !add_entries.is_empty() || !remove_paths.is_empty() {
                    for p in &remove_paths {
                        crate::core::cache::invalidate_file_caches(&self.uri, p).await;
                    }
                    let commit_meta = crate::core::manifest::CommitMetadata {
                        expected_version: Some(base_version),
                        require_remove_paths_exist: !remove_paths.is_empty(),
                        skip_missing_remove_paths: false,
                        publication_fence: fence,
                        ..Default::default()
                    };
                    let new_manifest = manifest_manager
                        .commit(&add_entries, &remove_paths, commit_meta)
                        .await?;

                    let (v3_first_row_id, v3_added_rows, v3_next_row_id) = if effective_fv >= 3 {
                        let first = add_entries
                            .iter()
                            .filter_map(|e| e.first_row_id)
                            .min()
                            .or(Some(row_id_base));
                        let added: i64 = add_entries.iter().map(|e| e.record_count).sum();
                        let next = add_entries
                            .iter()
                            .filter_map(|e| e.first_row_id.map(|f| f + e.record_count))
                            .max()
                            .unwrap_or(row_id_base + added);
                        (first, Some(added), Some(next))
                    } else {
                        (None, None, None)
                    };

                    // Publish the snapshot or external Iceberg readers keep seeing the
                    // pre-merge state. A merge adds and removes files without being a
                    // pure append, so the spec's operation is `overwrite`.
                    self.publish_snapshot_with_lineage_async(
                        &new_manifest,
                        "overwrite",
                        v3_first_row_id,
                        v3_added_rows,
                        v3_next_row_id,
                    )
                    .await?;
                    self.indexing.cluster_indexes.write().clear();
                    self.indexing.vector_routers.write().clear();
                }
                Ok(())
            }
            .await;

            // Synchronously delete the cross-process lock object before returning from
            // `block_on_io`, otherwise a temporary current-thread runtime would drop
            // before `LockGuard::drop`'s async delete runs and leak the lock.
            if let Some(guard) = cross_process_guard {
                guard.release().await;
            }
            merge_res
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};

    fn make_batch(ids: Vec<i64>, vals: Vec<&str>) -> Result<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        Ok(RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(vals)),
            ],
        )?)
    }

    #[test]
    fn test_merge_arrow_upsert_mor() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let uri = tmp.path().to_str().unwrap();
        let initial = make_batch(vec![1, 2], vec!["a", "b"])?;
        let table = Table::create(uri.to_string(), initial.schema())?;
        table.write(vec![initial])?;
        table.commit()?;

        let delta = make_batch(vec![2, 3], vec!["b_updated", "c"])?;
        table.merge_arrow(vec![delta], "id", MergeMode::MergeOnRead)?;
        table.commit()?;

        let out = table.read(None, None)?;
        let total: usize = out.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 3);
        let mut by_id = std::collections::BTreeMap::new();
        for b in &out {
            let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let vals = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            for i in 0..b.num_rows() {
                by_id.insert(ids.value(i), vals.value(i).to_string());
            }
        }
        assert_eq!(by_id.get(&1).map(String::as_str), Some("a"));
        assert_eq!(by_id.get(&2).map(String::as_str), Some("b_updated"));
        assert_eq!(by_id.get(&3).map(String::as_str), Some("c"));
        Ok(())
    }

    #[cfg(feature = "polars")]
    #[test]
    fn test_merge_polars_upsert_mor() -> Result<()> {
        use polars::prelude::*;

        let tmp = tempfile::tempdir()?;
        let uri = tmp.path().to_str().unwrap();
        let initial = make_batch(vec![1, 2], vec!["a", "b"])?;
        let table = Table::create(uri.to_string(), initial.schema())?;
        table.write(vec![initial])?;
        table.commit()?;

        let mut df = df!("id" => [2i64, 3i64], "val" => ["b_pl", "c_pl"])?;
        table.merge_polars(&mut df, "id", MergeMode::MergeOnRead)?;
        table.commit()?;

        let out = table.read(None, None)?;
        let total: usize = out.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 3);
        Ok(())
    }
}
