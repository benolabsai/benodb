// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Manifest commit operations: optimistic concurrency, rollback, vacuum, and import.

use anyhow::Context;
use anyhow::Result;
use chrono::Utc;
use futures::StreamExt;
use object_store::ObjectStore;
use std::collections::{HashMap, HashSet};

use super::super::types::*;
use super::{
    CommitMetadata, MAX_TRACKED_WAL_TX, ManifestManager, WAL_TX_ARCHIVE_BATCH, WAL_TX_ARCHIVE_KEY,
    WalTxArchive,
};
use crate::core::storage::is_already_exists;
use object_store::ObjectStoreExt as _;

/// Minimum age (seconds) before vacuum will delete an unreferenced file.
/// Resolved once per process; the parser and its documentation live in
/// `core::config`.
fn vacuum_min_file_age_secs() -> i64 {
    crate::core::config::vacuum_min_file_age_secs()
}

/// Maximum number of manifest files the append-only fast path will accumulate
/// before it consolidates with a full rewrite. Resolved once per process; the
/// parser and its documentation live in `core::config`.
fn max_manifest_files_before_consolidation() -> usize {
    crate::core::config::manifest_max_files_before_consolidation()
}

/// The digest recorded alongside a commit id in the durable receipt.
///
/// `Bound` receipts carry an `id:digest` pair and verify the payload on
/// retry. `Unbound` receipts were written before digest binding existed and
/// record the bare id; their payload cannot be verified, so a retry under
/// one converges with a warning instead of proving identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ReceiptDigest {
    Unbound,
    Bound(String),
}

/// Parse one receipt token against `commit_id`.
///
/// Tokens are `{uuid}` (legacy) or `{uuid}:{digest}`. Returns `None` when the
/// token belongs to a different commit.
fn receipt_token_digest(token: &str, commit_id: &str) -> Option<ReceiptDigest> {
    let token = token.trim();
    if token == commit_id {
        return Some(ReceiptDigest::Unbound);
    }
    token
        .strip_prefix(commit_id)
        .and_then(|rest| rest.strip_prefix(':'))
        .map(|digest| ReceiptDigest::Bound(digest.trim().to_string()))
}

/// SHA-256 digest of one logical commit's intended effect, over a canonical
/// length-prefixed serialization.
///
/// Covered: the commit id; every added file with its full effectful metadata
/// (path, row count, byte size, checksum, row-lineage first row id,
/// clustering fields, normalization bounds, delete files, index files, and
/// the sorted partition values and column statistics); every removed path;
/// the property mutations; the complete schema, partition-spec, and sort-order
/// structures; the format version; the work-unit id; the expected-version
/// guard; the truncate semantics; and the rebase policy flags — all sorted
/// for canonical ordering. The base version is deliberately excluded: a
/// rebase onto a newer snapshot is the same logical transaction, and the
/// digest must stay comparable across OCC retries.
fn commit_digest(
    commit_id: &uuid::Uuid,
    add_entries: &[ManifestEntry],
    remove_paths: &[String],
    metadata: &CommitMetadata,
) -> Result<String> {
    use sha2::Digest;

    fn field(hash: &mut sha2::Sha256, bytes: &[u8]) {
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
    fn opt_i32(hash: &mut sha2::Sha256, value: Option<i32>) {
        match value {
            Some(v) => {
                hash.update([1u8]);
                hash.update(v.to_le_bytes());
            }
            None => hash.update([0u8]),
        }
    }
    fn opt_i64(hash: &mut sha2::Sha256, value: Option<i64>) {
        match value {
            Some(v) => {
                hash.update([1u8]);
                hash.update(v.to_le_bytes());
            }
            None => hash.update([0u8]),
        }
    }
    fn opt_u64(hash: &mut sha2::Sha256, value: Option<u64>) {
        match value {
            Some(v) => {
                hash.update([1u8]);
                hash.update(v.to_le_bytes());
            }
            None => hash.update([0u8]),
        }
    }
    fn json_field(
        hash: &mut sha2::Sha256,
        value: &impl serde::Serialize,
    ) -> Result<(), anyhow::Error> {
        // `serde_json` serializes structs in declaration order and maps in
        // sorted order, so the encoding of one value is stable. A
        // serialization failure is propagated, never silently hashed as an
        // empty representation.
        let bytes = serde_json::to_vec(value)?;
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
        Ok(())
    }

    let mut hash = sha2::Sha256::new();
    field(&mut hash, commit_id.as_bytes());

    let mut adds: Vec<&ManifestEntry> = add_entries.iter().collect();
    adds.sort_by(|a, b| a.file_path.cmp(&b.file_path));
    hash.update((adds.len() as u64).to_le_bytes());
    for entry in adds {
        field(&mut hash, entry.file_path.as_bytes());
        hash.update(entry.record_count.to_le_bytes());
        hash.update(entry.file_size_bytes.to_le_bytes());
        opt_i64(&mut hash, entry.first_row_id);
        match &entry.file_checksum {
            Some(c) => field(&mut hash, c.as_bytes()),
            None => hash.update([0u8]),
        }
        opt_u64(&mut hash, entry.min_clustering_score);
        opt_u64(&mut hash, entry.max_clustering_score);
        match &entry.clustering_strategy {
            Some(s) => field(&mut hash, s.as_bytes()),
            None => hash.update([0u8]),
        }
        match &entry.clustering_columns {
            Some(cols) => {
                hash.update([1u8]);
                hash.update((cols.len() as u64).to_le_bytes());
                for col in cols {
                    field(&mut hash, col.as_bytes());
                }
            }
            None => hash.update([0u8]),
        }
        for bounds in [&entry.normalization_mins, &entry.normalization_maxs] {
            match bounds {
                Some(values) => {
                    hash.update([1u8]);
                    json_field(&mut hash, values)?;
                }
                None => hash.update([0u8]),
            }
        }

        let mut deletes: Vec<&crate::core::manifest::DeleteFile> =
            entry.delete_files.iter().collect();
        deletes.sort_by(|a, b| a.file_path.cmp(&b.file_path));
        hash.update((deletes.len() as u64).to_le_bytes());
        for delete in deletes {
            json_field(&mut hash, delete)?;
        }

        let mut indexes: Vec<&crate::core::manifest::IndexFile> =
            entry.index_files.iter().collect();
        indexes.sort_by(|a, b| a.file_path.cmp(&b.file_path));
        hash.update((indexes.len() as u64).to_le_bytes());
        for index in indexes {
            json_field(&mut hash, index)?;
        }

        let mut partitions: Vec<(&String, &serde_json::Value)> =
            entry.partition_values.iter().collect();
        partitions.sort_by(|a, b| a.0.cmp(b.0));
        hash.update((partitions.len() as u64).to_le_bytes());
        for (key, value) in partitions {
            field(&mut hash, key.as_bytes());
            json_field(&mut hash, value)?;
        }

        let mut stats: Vec<(&String, &crate::core::manifest::ColumnStats)> =
            entry.column_stats.iter().collect();
        stats.sort_by(|a, b| a.0.cmp(b.0));
        hash.update((stats.len() as u64).to_le_bytes());
        for (key, value) in stats {
            field(&mut hash, key.as_bytes());
            json_field(&mut hash, value)?;
        }
    }

    let mut removes: Vec<&str> = remove_paths.iter().map(|s| s.as_str()).collect();
    removes.sort_unstable();
    hash.update((removes.len() as u64).to_le_bytes());
    for path in removes {
        field(&mut hash, path.as_bytes());
    }

    match &metadata.updated_properties {
        Some(props) => {
            hash.update([1u8]);
            let mut kvs: Vec<(&String, &String)> = props.iter().collect();
            kvs.sort();
            hash.update((kvs.len() as u64).to_le_bytes());
            for (key, value) in kvs {
                field(&mut hash, key.as_bytes());
                field(&mut hash, value.as_bytes());
            }
        }
        None => hash.update([0u8]),
    }
    match &metadata.removed_properties {
        Some(keys) => {
            hash.update([1u8]);
            let mut sorted: Vec<&String> = keys.iter().collect();
            sorted.sort();
            hash.update((sorted.len() as u64).to_le_bytes());
            for key in sorted {
                field(&mut hash, key.as_bytes());
            }
        }
        None => hash.update([0u8]),
    }

    // The complete schema, partition-spec, and sort-order structures: their
    // serde encodings are field-order deterministic and map-free.
    match &metadata.updated_schemas {
        Some(schemas) => {
            hash.update([1u8]);
            json_field(&mut hash, schemas)?;
        }
        None => hash.update([0u8]),
    }
    match &metadata.updated_partition_specs {
        Some(specs) => {
            hash.update([1u8]);
            json_field(&mut hash, specs)?;
        }
        None => hash.update([0u8]),
    }
    match &metadata.updated_sort_orders {
        Some(orders) => {
            hash.update([1u8]);
            json_field(&mut hash, orders)?;
        }
        None => hash.update([0u8]),
    }

    opt_i32(&mut hash, metadata.updated_schema_id);
    opt_i32(&mut hash, metadata.updated_default_spec_id);
    opt_i32(&mut hash, metadata.updated_default_sort_order_id);
    opt_i32(&mut hash, metadata.updated_last_column_id);
    opt_i32(&mut hash, metadata.format_version);
    hash.update([u8::from(metadata.is_fast_append)]);
    hash.update([u8::from(metadata.require_remove_paths_exist)]);
    hash.update([u8::from(metadata.skip_missing_remove_paths)]);
    hash.update([u8::from(metadata.discard_add_on_missing_remove)]);
    hash.update([u8::from(metadata.truncate_table)]);
    match &metadata.wal_fence {
        Some((instance, epoch)) => {
            hash.update([1u8]);
            field(&mut hash, instance.as_bytes());
            hash.update(epoch.to_le_bytes());
        }
        None => hash.update([0u8]),
    }
    hash.update((metadata.advance_wal_fences.len() as u64).to_le_bytes());
    let mut fences: Vec<&(String, u64)> = metadata.advance_wal_fences.iter().collect();
    fences.sort();
    for (instance, epoch) in fences {
        field(&mut hash, instance.as_bytes());
        hash.update(epoch.to_le_bytes());
    }
    match metadata.expected_version {
        Some(v) => {
            hash.update([1u8]);
            hash.update(v.to_le_bytes());
        }
        None => hash.update([0u8]),
    }
    match &metadata.work_unit_id {
        Some(id) => field(&mut hash, id.as_bytes()),
        None => hash.update([0u8]),
    }

    Ok(hex::encode(hash.finalize()))
}

/// Convert an engine manifest entry into the spec-shaped entry the
/// `benodb-iceberg` writer consumes. Partition values are ordered by the
/// partition spec's fields — the same order the Avro partition record is
/// written in — and the column stats convert to the spec's field-id-keyed
/// maps using the same `encode_iceberg_value` encoding the format crate uses
/// on read.
fn to_iceberg_manifest_entry(
    entry: &ManifestEntry,
    spec: &PartitionSpec,
    schema: &Schema,
) -> crate::core::iceberg::IcebergManifestEntry {
    use crate::core::iceberg::value::encode_iceberg_value;
    use crate::core::iceberg::{IcebergDataFile, IcebergManifestEntry};

    let mut null_counts = HashMap::new();
    let mut lower_bounds = HashMap::new();
    let mut upper_bounds = HashMap::new();
    for (col_name, col_stats) in &entry.column_stats {
        let Some(field) = schema.fields.iter().find(|f| &f.name == col_name) else {
            continue; // not addressable by field id; skip rather than guess
        };
        null_counts.insert(field.id, col_stats.null_count);
        if let Some(bytes) = col_stats.min.as_ref().and_then(encode_iceberg_value) {
            lower_bounds.insert(field.id, bytes);
        }
        if let Some(bytes) = col_stats.max.as_ref().and_then(encode_iceberg_value) {
            upper_bounds.insert(field.id, bytes);
        }
    }

    // Lineage (#157 follow-up): an entry carried over from an earlier manifest
    // stays EXISTING with its original snapshot/sequence numbers; only new
    // files are ADDED and stamped with the new snapshot.
    let existing = entry.added_snapshot_id.is_some();
    IcebergManifestEntry {
        status: if existing { 0 } else { 1 }, // 0=EXISTING, 1=ADDED
        snapshot_id: entry.added_snapshot_id,
        sequence_number: entry.sequence_number,
        file_sequence_number: entry.file_sequence_number,
        data_file: IcebergDataFile {
            content: 0,
            file_path: entry.file_path.clone(),
            file_format: "PARQUET".to_string(),
            partition: spec
                .fields
                .iter()
                .map(|f| {
                    entry
                        .partition_values
                        .get(&f.name)
                        .cloned()
                        .unwrap_or(serde_json::Value::Null)
                })
                .collect(),
            record_count: entry.record_count,
            file_size_in_bytes: entry.file_size_bytes,
            column_sizes: None,
            value_counts: None,
            null_value_counts: Some(null_counts),
            nan_value_counts: None,
            lower_bounds: Some(lower_bounds),
            upper_bounds: Some(upper_bounds),
            equality_ids: None,
            referenced_data_file: None,
            content_offset: None,
            content_size_in_bytes: None,
            index_files: if entry.index_files.is_empty() {
                None
            } else {
                Some(serde_json::to_string(&entry.index_files).unwrap_or_else(|_| "[]".to_string()))
            },
            file_checksum: entry.file_checksum.clone(),
            first_row_id: entry.first_row_id,
        },
        delete_files: entry.delete_files.clone(),
    }
}

impl ManifestManager {
    /// Write a full tiered Avro manifest set (data chunks + optional delete
    /// manifest + manifest list) for `entries` and return `(inline_entries,
    /// manifest_list_path, written_avro_paths)`.
    async fn write_tiered_manifest_list(
        &self,
        entries: &[ManifestEntry],
        global_delete_files: &[crate::core::manifest::DeleteFile],
        previous_delete_paths: &HashSet<String>,
        table_schema: &Schema,
        table_spec: &PartitionSpec,
        effective_format_version: i32,
        new_ver: u64,
    ) -> Result<(
        Vec<ManifestEntry>,
        Option<String>,
        Vec<object_store::path::Path>,
    )> {
        if entries.is_empty() {
            return Ok((Vec::new(), None, Vec::new()));
        }

        let mut manifest_files = Vec::new();
        let mut written_paths = Vec::new();
        let mut futures = futures::stream::FuturesUnordered::new();

        let writer =
            crate::core::iceberg::IcebergWriter::with_format_version(effective_format_version);
        let new_ver_i64 = new_ver as i64;
        let store = self.store.clone();
        let root_uri = self.root_uri.clone();

        let mut qualified_entries = entries.to_vec();
        for e in &mut qualified_entries {
            if !e.file_path.contains("://") && !e.file_path.starts_with('/') {
                e.file_path = format!(
                    "{}/{}",
                    root_uri.trim_end_matches('/'),
                    e.file_path.trim_start_matches('/')
                );
            }
            e.delete_files.clear();
        }

        let spec_entries: Vec<crate::core::iceberg::IcebergManifestEntry> = qualified_entries
            .iter()
            .map(|e| to_iceberg_manifest_entry(e, table_spec, table_schema))
            .collect();
        let chunks = writer.write_manifest_chunks(
            &spec_entries,
            table_spec,
            table_schema,
            new_ver_i64,
            new_ver_i64,
            crate::core::manifest::types::MANIFEST_TARGET_SIZE_BYTES,
        )?;

        for (
            chunk_idx,
            (bytes, added_files, existing_files, added_rows, existing_rows, partition_stats),
        ) in chunks.into_iter().enumerate()
        {
            let uuid = uuid::Uuid::new_v4();
            let filename = format!("{}-m{}.avro", uuid, chunk_idx);
            let path = self.manifest_dir.clone().join(filename);
            written_paths.push(path.clone());
            let store = store.clone();
            let partition_spec_id = table_spec.spec_id;
            let manifest_path_abs = format!(
                "{}/{}",
                root_uri.trim_end_matches('/'),
                path.to_string().trim_start_matches('/')
            );

            futures.push(async move {
                let manifest_length = bytes.len() as i64;
                store.put(&path, bytes.into()).await?;

                Result::<ManifestListEntry>::Ok(ManifestListEntry {
                    manifest_path: manifest_path_abs,
                    manifest_length,
                    partition_spec_id,
                    content: 0,
                    sequence_number: new_ver_i64,
                    min_sequence_number: new_ver_i64,
                    added_snapshot_id: new_ver_i64,
                    added_files_count: added_files as i32,
                    existing_files_count: existing_files as i32,
                    deleted_files_count: 0,
                    added_rows_count: added_rows,
                    existing_rows_count: existing_rows,
                    deleted_rows_count: 0,
                    partition_stats,
                })
            });
        }

        while let Some(res) = futures.next().await {
            manifest_files.push(res?);
        }

        if let Some((bytes, added_deletes, existing_deletes)) = writer.write_delete_manifest(
            global_delete_files,
            previous_delete_paths,
            table_spec,
            table_schema,
            new_ver_i64,
            new_ver_i64,
        )? {
            let uuid = uuid::Uuid::new_v4();
            let path = self.manifest_dir.clone().join(format!("{}-d0.avro", uuid));
            let manifest_path_abs = format!(
                "{}/{}",
                root_uri.trim_end_matches('/'),
                path.to_string().trim_start_matches('/')
            );
            let manifest_length = bytes.len() as i64;
            let partition_spec_id = table_spec.spec_id;
            self.store.put(&path, bytes.into()).await?;
            written_paths.push(path);
            manifest_files.push(ManifestListEntry {
                manifest_path: manifest_path_abs,
                manifest_length,
                partition_spec_id,
                content: 1,
                sequence_number: new_ver_i64,
                min_sequence_number: new_ver_i64,
                added_snapshot_id: new_ver_i64,
                added_files_count: added_deletes as i32,
                existing_files_count: existing_deletes as i32,
                deleted_files_count: 0,
                added_rows_count: 0,
                existing_rows_count: 0,
                deleted_rows_count: 0,
                partition_stats: HashMap::new(),
            });
        }

        let list_uuid = uuid::Uuid::new_v4();
        let list_filename = format!("snap-{}-{}.avro", new_ver, list_uuid);
        let list_path_loc = self.manifest_dir.clone().join(list_filename);

        let writer =
            crate::core::iceberg::IcebergWriter::with_format_version(effective_format_version);
        let list_bytes = writer.write_manifest_list(&manifest_files, table_spec)?;
        self.store.put(&list_path_loc, list_bytes.into()).await?;
        let list_path_str = list_path_loc.to_string();
        written_paths.push(list_path_loc);

        Ok((Vec::new(), Some(list_path_str), written_paths))
    }

    /// Remove manifest artifacts written for a commit that did not land.
    ///
    /// A failed delete here is not a snapshot-correctness problem: the objects
    /// are unreferenced and vacuum reclaims them. It is still worth counting.
    /// Every retried commit writes a fresh manifest artifact, so under sustained
    /// write contention an unreclaimed artifact set grows with the retry count,
    /// and "the delete failed" is the only signal an operator would ever get.
    ///
    /// Returns how many paths could not be removed. A missing object is not a
    /// failure: the delete is idempotent, and another writer may have reclaimed
    /// it already.
    async fn cleanup_uncommitted_files(&self, paths: &[object_store::path::Path]) -> usize {
        let mut failures = 0usize;
        for p in paths {
            match self.store.delete(p).await {
                Ok(()) => {}
                Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => {
                    failures += 1;
                    metrics::counter!("bdb_orphan_cleanup_failures_total").increment(1);
                    tracing::warn!(
                        path = %p,
                        error = %e,
                        "Failed to delete an unpublished manifest artifact; leaving it for vacuum"
                    );
                }
            }
        }
        failures
    }

    /// Look up the durable receipt for `commit_id`: the digest recorded
    /// alongside it in `manifest`'s inline `benodb.commit_ids` property or its
    /// rolled archive chain.
    ///
    /// This is the retry side of durable transaction identity: a commit that
    /// landed under this UUID is complete, whether the head has advanced past
    /// it or not, so a retry converges instead of re-applying the transaction
    /// — and a retry presenting a different payload under the same id is an
    /// idempotency-key conflict, not a success.
    pub(crate) async fn lookup_commit_receipt(
        &self,
        manifest: &Manifest,
        commit_id: &str,
    ) -> Result<Option<ReceiptDigest>> {
        if let Some(inline) = manifest.properties.get(super::COMMIT_IDS_KEY) {
            for token in inline.split(',') {
                if let Some(digest) = receipt_token_digest(token, commit_id) {
                    return Ok(Some(digest));
                }
            }
        }

        // Walk the archive chain. `resolve_archived_tokens` matches whole
        // tokens; receipts are `id:digest` pairs, so the match is by prefix.
        //
        // Fail closed: a manifest that references an archive which cannot be
        // read or decoded leaves the receipt's existence unknown, and treating
        // an unknown receipt as absent would let a retry re-apply a
        // transaction that may already have landed.
        let Some(mut cursor) = manifest
            .properties
            .get(super::COMMIT_ID_ARCHIVE_KEY)
            .cloned()
        else {
            return Ok(None);
        };
        let mut depth_exhausted = true;
        for _ in 0..super::MAX_WAL_TX_ARCHIVE_DEPTH {
            let path = if cursor.contains('/') {
                object_store::path::Path::from(cursor.as_str())
            } else {
                self.manifest_dir.clone().join(cursor.as_str())
            };
            let bytes = self
                .store
                .get(&path)
                .await
                .with_context(|| {
                    format!("Failed to load the referenced commit-id archive at '{path}' while resolving a receipt")
                })?
                .bytes()
                .await?;
            let archive: super::WalTxArchive =
                serde_json::from_slice(&bytes).with_context(|| {
                    format!("Failed to decode the referenced commit-id archive at '{path}'")
                })?;
            for token in &archive.tx_ids {
                if let Some(digest) = receipt_token_digest(token, commit_id) {
                    return Ok(Some(digest));
                }
            }
            match archive.prev {
                Some(prev) => cursor = prev,
                None => {
                    // The chain ended: the receipt genuinely is not recorded.
                    depth_exhausted = false;
                    break;
                }
            }
        }
        if depth_exhausted {
            // The walk hit the depth bound while a previous archive still
            // existed: the chain is longer than the bound, and the receipt's
            // existence is unknown. Fail closed rather than reporting absent.
            anyhow::bail!(
                "Commit-id archive chain exceeds the maximum depth of {} while resolving a receipt",
                super::MAX_WAL_TX_ARCHIVE_DEPTH
            );
        }
        Ok(None)
    }

    /// Commit a change to the timeline.
    /// Uses optimistic concurrency control with retries and PutMode::Create
    /// to ensure atomicity under high concurrency.
    #[tracing::instrument(skip(self, add_entries, remove_paths, metadata))]
    pub async fn commit(
        &self,
        add_entries: &[ManifestEntry],
        remove_paths: &[String],
        metadata: CommitMetadata,
    ) -> Result<Manifest> {
        let max_retries = 100;
        // The identity is generated once per logical commit and reused across
        // every retry of this invocation. A caller retrying a whole operation
        // after an ambiguous object-store response passes the same identifier
        // in `metadata.commit_id`, which also turns the first attempt into a
        // receipt check.
        let commit_id = metadata.commit_id.unwrap_or_else(uuid::Uuid::new_v4);
        let commit_id_str = commit_id.to_string();
        // The digest is a property of the logical transaction, not of any
        // attempt: it is computed once and stays comparable across retries.
        let digest = commit_digest(&commit_id, add_entries, remove_paths, &metadata)?;
        for attempt in 0..max_retries {
            // Use the version cache (load_latest) on the first attempt unless an exact
            // expected_version or work_unit_id precondition requires reading the latest durable head directly.
            let (current_manifest, current_ver) = if attempt == 0
                && metadata.expected_version.is_none()
                && metadata.work_unit_id.is_none()
            {
                self.load_latest().await?
            } else {
                self.load_latest_direct().await?
            };

            // A retry must not re-apply a transaction that a previous attempt
            // already published. An ambiguous ack leaves the manifest written
            // and the caller retrying: the retry re-reads the head, which may
            // already carry this commit's receipt (directly or after other
            // writers advanced past it), and re-applying would duplicate rows
            // with no `AlreadyExists` anywhere to signal it. The durable
            // receipt decides, not file-path comparisons: a transaction can
            // add files, remove files, and change metadata, and only its
            // identity says the complete transaction landed.
            if attempt > 0 || metadata.commit_id.is_some() {
                match self
                    .lookup_commit_receipt(&current_manifest, &commit_id_str)
                    .await?
                {
                    Some(ReceiptDigest::Bound(recorded)) if recorded == digest => {
                        tracing::info!(
                            version = current_ver,
                            commit = %commit_id,
                            "This commit already landed under its durable identity; converging idempotently"
                        );
                        self.update_version_cache_monotonic(&current_manifest, current_ver)
                            .await;
                        return Ok(current_manifest);
                    }
                    Some(ReceiptDigest::Bound(recorded)) => {
                        return Err(anyhow::Error::new(
                            crate::core::error::BenoDbError::CommitIdConflict {
                                commit_id: commit_id_str.clone(),
                                recorded_digest: recorded,
                                presented_digest: digest.clone(),
                            },
                        ));
                    }
                    Some(ReceiptDigest::Unbound) => {
                        // A receipt written before digest binding: the payload
                        // cannot be verified, so converge with a warning.
                        tracing::warn!(
                            version = current_ver,
                            commit = %commit_id,
                            "Converging on an unbound commit receipt; the recorded payload could not be verified"
                        );
                        self.update_version_cache_monotonic(&current_manifest, current_ver)
                            .await;
                        return Ok(current_manifest);
                    }
                    None => {}
                }
            }

            if let Some(expected) = metadata.expected_version
                && current_ver != expected
            {
                return Err(anyhow::Error::new(
                    crate::core::error::BenoDbError::ManifestVersionMismatch {
                        expected,
                        actual: current_ver,
                    },
                ));
            }

            if let Some(ref unit_id) = metadata.work_unit_id
                && self
                    .is_work_unit_committed(&current_manifest, unit_id)
                    .await
            {
                tracing::info!(
                    work_unit = %unit_id,
                    version = current_ver,
                    "Coordinated work unit already durably committed; converging idempotently"
                );
                self.update_version_cache_monotonic(&current_manifest, current_ver)
                    .await;
                return Ok(current_manifest);
            }

            // 1. Calculate new state
            let all_entries = self.load_all_entries(&current_manifest).await?;
            let has_data = !all_entries.is_empty() || !add_entries.is_empty();
            let mut active_map: HashMap<String, ManifestEntry> = all_entries
                .into_iter()
                .map(|e| (e.file_path.clone(), e))
                .collect();
            let new_ver = current_ver + 1;

            // Semantic truncate: clear every active entry of the head this
            // attempt read, on every retry. A concurrent commit that landed
            // since the caller read the table is emptied too, so the winning
            // attempt always publishes an empty snapshot regardless of the
            // interleaving. The epoch is read here, before `current_manifest`
            // is partially moved below.
            let truncate_new_epoch = if metadata.truncate_table {
                Some(super::table_epoch(&current_manifest)? + 1)
            } else {
                None
            };
            if metadata.truncate_table {
                active_map.clear();
            }

            // Publication fencing, part of the OCC state itself: a head that
            // already records a higher fencing epoch for this writer's
            // namespace means its lease was taken over and the takeover was
            // published — the writer must not publish. Because the check
            // reads the same head the version is published against, and a
            // losing race retries against the newer head, the ownership check
            // and the publication are one atomic operation per manifest
            // version.
            if let Some((instance, epoch)) = &metadata.wal_fence {
                let fences = super::wal_fences(&current_manifest)?;
                if let Some(recorded) = fences.get(instance)
                    && *recorded > *epoch
                {
                    return Err(anyhow::anyhow!(
                        "WAL writer namespace '{instance}' was fenced at epoch {recorded} by a \
                             lease takeover; refusing publication at epoch {epoch}"
                    ));
                }
            }

            // The writer must stamp the *table's* Iceberg format version into the
            // manifest Avro metadata, not the manifest-format version it inherited.
            // `CommitMetadata::format_version` carries the table version (the flush
            // path sets it from `Table::format_version`).
            let effective_format_version = metadata
                .format_version
                .unwrap_or(current_manifest.format_version);

            // Compaction rebase: if any input was already removed by a
            // concurrent compaction, this compaction is redundant. Its output
            // would duplicate the winner's data, and removing the remaining
            // inputs without adding the output would lose rows. Treat the whole
            // commit as a no-op.
            if metadata.discard_add_on_missing_remove
                && remove_paths.iter().any(|p| !active_map.contains_key(p))
            {
                metrics::counter!("bdb_manifest_commit_skipped_removals_total").increment(1);
                tracing::debug!(
                    "Compaction rebase: an input was already removed in snapshot v{}; discarding this compaction",
                    current_ver
                );
                return Ok(current_manifest);
            }

            // Hardened De-duplication and Precondition Validation.
            //
            // MVCC rebase: a concurrent writer may have already removed one of
            // our candidate paths. With `skip_missing_remove_paths` we treat
            // that as "already done" and rebase onto the newer snapshot instead
            // of aborting the whole commit.
            for path in remove_paths {
                if !active_map.contains_key(path) {
                    if metadata.require_remove_paths_exist && !metadata.skip_missing_remove_paths {
                        anyhow::bail!(
                            "Compaction precondition failed: candidate file '{}' was concurrently removed or replaced in snapshot v{}",
                            path,
                            current_ver
                        );
                    }
                    if metadata.skip_missing_remove_paths {
                        metrics::counter!("bdb_manifest_commit_skipped_removals_total")
                            .increment(1);
                        tracing::debug!(
                            "MVCC rebase: '{}' already removed in snapshot v{}, skipping",
                            path,
                            current_ver
                        );
                    }
                }
                active_map.remove(path);
            }

            // Append-only fast path: no removes and every added entry is a brand
            // new file. In that case we can write only the new entries to a new
            // manifest file and reference the unchanged previous manifest files,
            // instead of re-encoding every entry.
            let mut is_append_only = remove_paths.is_empty();
            if is_append_only {
                for e in add_entries {
                    if active_map.contains_key(&e.file_path) {
                        is_append_only = false;
                        break;
                    }
                }
            }
            // Bound manifest-list growth: if the previous list already holds many
            // manifest files, consolidate with a full rewrite instead of appending
            // another. `load_manifest_list` is cached, so this is a cheap hit.
            let mut prev_manifest_files: Vec<ManifestListEntry> = Vec::new();
            if is_append_only && let Some(prev_list_path) = &current_manifest.manifest_list_path {
                // Decode the carried-forward manifest entries' partition
                // summaries as well, so they survive this manifest-list
                // rewrite (#157).
                let prev_schema = current_manifest
                    .schemas
                    .iter()
                    .find(|s| s.schema_id == current_manifest.current_schema_id)
                    .or(current_manifest.schemas.last())
                    .cloned();
                let prev_list = match prev_schema.as_ref() {
                    Some(s) if !current_manifest.partition_spec.fields.is_empty() => {
                        self.load_manifest_list_decoded(
                            prev_list_path,
                            &current_manifest.partition_spec,
                            s,
                        )
                        .await?
                    }
                    _ => self.load_manifest_list(prev_list_path).await?,
                };
                if prev_list.manifest_files.len() >= max_manifest_files_before_consolidation() {
                    is_append_only = false;
                } else {
                    prev_manifest_files = prev_list.manifest_files;
                }
            }

            // Add new entries to state (overwrites if path exists, but preserves indexes if we are adding unindexed version)
            for entry in add_entries {
                // BenoDB Optimization: If the existing entry already has indexes,
                // and the new one doesn't (or has fewer), PRESERVE the indexes!
                // This prevents 'flush_async' main thread from overwriting background indexing results.
                if let Some(existing) = active_map.get(&entry.file_path)
                    && existing.index_files.len() > entry.index_files.len()
                {
                    let mut merged = entry.clone();
                    merged.index_files = existing.index_files.clone();
                    active_map.insert(entry.file_path.clone(), merged);
                    continue;
                }
                active_map.insert(entry.file_path.clone(), entry.clone());
            }
            let new_entries: Vec<ManifestEntry> = active_map.into_values().collect();

            // Delete files are partition-scoped: collect them into a single
            // global list (deduped by path) and clear the per-entry view so it
            // is never persisted. This breaks the read-attach -> commit-persist
            // cycle that previously grew the list without bound.
            //
            // For Iceberg V3 deletion vectors, any incoming DV targeting a data
            // file supersedes prior DVs for that same data file so every
            // snapshot keeps at most one DV per data file.
            let mut global_delete_files: Vec<crate::core::manifest::DeleteFile> =
                current_manifest.delete_files.clone();
            let incoming_dv_targets: HashSet<String> = add_entries
                .iter()
                .flat_map(|e| e.delete_files.iter())
                .filter_map(|df| match &df.content {
                    crate::core::manifest::DeleteContent::DeletionVector {
                        referenced_data_file: Some(ref_file),
                        ..
                    } => Some(self.relativize_path(ref_file)),
                    _ => None,
                })
                .collect();
            if !incoming_dv_targets.is_empty() {
                global_delete_files.retain(|df| match &df.content {
                    crate::core::manifest::DeleteContent::DeletionVector {
                        referenced_data_file: Some(ref_file),
                        ..
                    } => !incoming_dv_targets.contains(&self.relativize_path(ref_file)),
                    _ => true,
                });
            }
            let mut seen_delete_paths: std::collections::HashSet<String> = global_delete_files
                .iter()
                .map(|d| d.file_path.clone())
                .collect();
            for entry in add_entries {
                for df in &entry.delete_files {
                    if let crate::core::manifest::DeleteContent::DeletionVector {
                        referenced_data_file: Some(ref_file),
                        ..
                    } = &df.content
                    {
                        let target_rel = self.relativize_path(ref_file);
                        global_delete_files.retain(|existing| match &existing.content {
                            crate::core::manifest::DeleteContent::DeletionVector {
                                referenced_data_file: Some(existing_ref),
                                ..
                            } => self.relativize_path(existing_ref) != target_rel,
                            _ => true,
                        });
                        seen_delete_paths = global_delete_files
                            .iter()
                            .map(|d| d.file_path.clone())
                            .collect();
                    }
                    if seen_delete_paths.insert(df.file_path.clone()) {
                        global_delete_files.push(df.clone());
                    }
                }
            }
            // A truncate empties the table: delete files reference removed
            // data, so the resulting snapshot carries none.
            if metadata.truncate_table {
                global_delete_files.clear();
            }
            // Drop file-scoped deletion vectors whose target data file is no
            // longer in the live manifest so compaction/CoW rewrites can be GC'd.
            let active_rel_paths: HashSet<String> = new_entries
                .iter()
                .map(|e| self.relativize_path(&e.file_path))
                .collect();
            global_delete_files.retain(|df| match &df.content {
                crate::core::manifest::DeleteContent::DeletionVector {
                    referenced_data_file: Some(ref_file),
                    ..
                } => active_rel_paths.contains(&self.relativize_path(ref_file)),
                _ => true,
            });
            // Drop V2 position-delete files whose referenced data files are ALL
            // gone from `active_rel_paths` (e.g. after compaction or CoW rewrite).
            // Only runs when at least one data file is actually retired — normal
            // appends and MoR AddDelete commits re-add the same `file_path`, so
            // they incur zero extra I/O. Fails safe (keeps the file) if it is
            // empty, non-Parquet/Avro, or cannot be inspected.
            let has_retired_data_files = remove_paths
                .iter()
                .any(|p| !active_rel_paths.contains(&self.relativize_path(p)));
            if !metadata.truncate_table && has_retired_data_files {
                let gate = crate::core::reader::delete::position_delete_fetch_gate();
                let mut check_futures = Vec::new();
                for (idx, df) in global_delete_files.iter().enumerate() {
                    if !matches!(df.content, crate::core::manifest::DeleteContent::Position) {
                        continue;
                    }
                    let rel_df = self.relativize_path(&df.file_path);
                    if !rel_df.ends_with(".parquet") && !rel_df.ends_with(".avro") {
                        continue;
                    }
                    let store = self.store.clone();
                    let root_uri = self.root_uri.clone();
                    let gate = gate.clone();
                    let active_ref = &active_rel_paths;
                    check_futures.push(async move {
                        let Ok(_permit) = gate.acquire_owned().await else {
                            return (idx, true);
                        };
                        let reader = crate::core::iceberg::PositionDeleteReader::new(store);
                        let keep = match reader.fetch_deletes_map(&rel_df).await {
                            Ok(map) if !map.is_empty() => map.keys().any(|fp| {
                                let rel = super::load::relativize_file_path(&root_uri, fp);
                                active_ref.contains(&rel)
                            }),
                            Ok(_) | Err(_) => true,
                        };
                        (idx, keep)
                    });
                }
                if !check_futures.is_empty() {
                    use futures::StreamExt;
                    let verdicts: Vec<(usize, bool)> = futures::stream::iter(check_futures)
                        .buffer_unordered(
                            crate::core::reader::delete::POSITION_DELETE_FETCH_CONCURRENCY,
                        )
                        .collect()
                        .await;
                    let mut drop_indices = std::collections::HashSet::new();
                    for (idx, keep) in verdicts {
                        if !keep {
                            drop_indices.insert(idx);
                        }
                    }
                    if !drop_indices.is_empty() {
                        tracing::info!(
                            "Pruned {} obsolete position-delete file(s) after retiring data files",
                            drop_indices.len()
                        );
                        let mut kept = Vec::with_capacity(global_delete_files.len());
                        for (idx, df) in global_delete_files.into_iter().enumerate() {
                            if !drop_indices.contains(&idx) {
                                kept.push(df);
                            }
                        }
                        global_delete_files = kept;
                    }
                }
            }
            // Delete files already present in the parent snapshot are EXISTING in
            // this snapshot's delete manifest, not ADDED again.
            let previous_delete_paths: std::collections::HashSet<String> = current_manifest
                .delete_files
                .iter()
                .map(|delete| delete.file_path.clone())
                .collect();

            // 2. Decide if we need a ManifestList (Scalability)
            // BenoDB v0.4: Always use Tiered Manifests (ManifestList -> ManifestFile)
            // chunked by 8MB to ensure 100% Iceberg Spec compatibility.
            if let Some(fence) = &metadata.publication_fence {
                fence().await?;
            }
            let mut written_avro_paths: Vec<object_store::path::Path> = Vec::new();
            let (final_entries, manifest_list_path) = if !new_entries.is_empty() {
                if is_append_only && !add_entries.is_empty() {
                    // Append-only fast path: write only the new entries to a new
                    // manifest file and reference the unchanged previous manifest
                    // files, instead of re-encoding every entry.
                    let writer = crate::core::iceberg::IcebergWriter::with_format_version(
                        effective_format_version,
                    );
                    let default_schema = crate::core::manifest::Schema::default();
                    let table_schema = metadata
                        .updated_schemas
                        .as_ref()
                        .and_then(|s| s.last())
                        .or_else(|| current_manifest.schemas.last())
                        .unwrap_or(&default_schema)
                        .clone();
                    let table_spec = current_manifest.partition_spec.clone();
                    let new_ver_i64 = new_ver as i64;
                    let store = self.store.clone();
                    let root_uri = self.root_uri.clone();

                    let mut qualified_new = add_entries.to_vec();
                    for e in &mut qualified_new {
                        if !e.file_path.contains("://") && !e.file_path.starts_with('/') {
                            e.file_path = format!(
                                "{}/{}",
                                root_uri.trim_end_matches('/'),
                                e.file_path.trim_start_matches('/')
                            );
                        }
                        e.delete_files.clear();
                    }

                    let spec_entries: Vec<crate::core::iceberg::IcebergManifestEntry> =
                        qualified_new
                            .iter()
                            .map(|e| to_iceberg_manifest_entry(e, &table_spec, &table_schema))
                            .collect();
                    let chunks = writer.write_manifest_chunks(
                        &spec_entries,
                        &table_spec,
                        &table_schema,
                        new_ver_i64,
                        new_ver_i64,
                        crate::core::manifest::types::MANIFEST_TARGET_SIZE_BYTES,
                    )?;

                    let mut new_manifest_files = Vec::new();
                    let mut futures = futures::stream::FuturesUnordered::new();
                    for (
                        chunk_idx,
                        (
                            bytes,
                            added_files,
                            existing_files,
                            added_rows,
                            existing_rows,
                            partition_stats,
                        ),
                    ) in chunks.into_iter().enumerate()
                    {
                        let uuid = uuid::Uuid::new_v4();
                        let filename = format!("{}-m{}.avro", uuid, chunk_idx);
                        let path = self.manifest_dir.clone().join(filename);
                        written_avro_paths.push(path.clone());
                        let store = store.clone();
                        let partition_spec_id = table_spec.spec_id;
                        let manifest_path_abs = format!(
                            "{}/{}",
                            root_uri.trim_end_matches('/'),
                            path.to_string().trim_start_matches('/')
                        );
                        futures.push(async move {
                            let manifest_length = bytes.len() as i64;
                            store.put(&path, bytes.into()).await?;
                            Result::<ManifestListEntry>::Ok(ManifestListEntry {
                                manifest_path: manifest_path_abs,
                                manifest_length,
                                partition_spec_id,
                                content: 0, // Data
                                sequence_number: new_ver_i64,
                                min_sequence_number: new_ver_i64,
                                added_snapshot_id: new_ver_i64,
                                added_files_count: added_files as i32,
                                existing_files_count: existing_files as i32,
                                deleted_files_count: 0,
                                added_rows_count: added_rows,
                                existing_rows_count: existing_rows,
                                deleted_rows_count: 0,
                                partition_stats,
                            })
                        });
                    }
                    while let Some(res) = futures.next().await {
                        new_manifest_files.push(res?);
                    }

                    // Delete files live in their own manifest: Iceberg requires a
                    // manifest to contain a single content type, and external
                    // readers reject or ignore data/delete mixed manifests.
                    if let Some((bytes, added_deletes, existing_deletes)) = writer
                        .write_delete_manifest(
                            &global_delete_files,
                            &previous_delete_paths,
                            &table_spec,
                            &table_schema,
                            new_ver_i64,
                            new_ver_i64,
                        )?
                    {
                        let uuid = uuid::Uuid::new_v4();
                        let path = self.manifest_dir.clone().join(format!("{}-d0.avro", uuid));
                        let manifest_path_abs = format!(
                            "{}/{}",
                            root_uri.trim_end_matches('/'),
                            path.to_string().trim_start_matches('/')
                        );
                        let manifest_length = bytes.len() as i64;
                        let partition_spec_id = table_spec.spec_id;
                        self.store.put(&path, bytes.into()).await?;
                        written_avro_paths.push(path);
                        new_manifest_files.push(ManifestListEntry {
                            manifest_path: manifest_path_abs,
                            manifest_length,
                            partition_spec_id,
                            content: 1, // Deletes
                            sequence_number: new_ver_i64,
                            min_sequence_number: new_ver_i64,
                            added_snapshot_id: new_ver_i64,
                            added_files_count: added_deletes as i32,
                            existing_files_count: existing_deletes as i32,
                            deleted_files_count: 0,
                            added_rows_count: 0,
                            existing_rows_count: 0,
                            deleted_rows_count: 0,
                            partition_stats: HashMap::new(),
                        });
                    }

                    // Reference the unchanged previous data manifests + the new
                    // ones. Previous *delete* manifests are dropped: the delete
                    // manifest written for this snapshot is authoritative, and
                    // carrying an older one forward would list the same delete
                    // file twice.
                    let mut manifest_files: Vec<ManifestListEntry> = prev_manifest_files
                        .into_iter()
                        .filter(|manifest| manifest.content == 0)
                        .collect();
                    manifest_files.extend(new_manifest_files);

                    let list_uuid = uuid::Uuid::new_v4();
                    let list_filename = format!("snap-{}-{}.avro", new_ver, list_uuid);
                    let list_path_loc = self.manifest_dir.clone().join(list_filename);
                    let writer = crate::core::iceberg::IcebergWriter::with_format_version(
                        effective_format_version,
                    );
                    let list_bytes = writer.write_manifest_list(&manifest_files, &table_spec)?;
                    self.store.put(&list_path_loc, list_bytes.into()).await?;
                    let list_path_str = list_path_loc.to_string();
                    written_avro_paths.push(list_path_loc);

                    (Vec::new(), Some(list_path_str))
                } else {
                    let default_schema = crate::core::manifest::Schema::default();
                    let table_schema = metadata
                        .updated_schemas
                        .as_ref()
                        .and_then(|s| s.last())
                        .or_else(|| current_manifest.schemas.last())
                        .unwrap_or(&default_schema)
                        .clone();
                    let table_spec = current_manifest.partition_spec.clone();
                    let (inline_entries, list_path_opt, paths) = self
                        .write_tiered_manifest_list(
                            &new_entries,
                            &global_delete_files,
                            &previous_delete_paths,
                            &table_schema,
                            &table_spec,
                            effective_format_version,
                            new_ver,
                        )
                        .await?;
                    written_avro_paths = paths;
                    (inline_entries, list_path_opt)
                }
            } else {
                (Vec::new(), None)
            };

            // 3. Create new Manifest
            let final_schemas = metadata
                .updated_schemas
                .as_ref()
                .cloned()
                .unwrap_or_else(|| current_manifest.schemas.clone());
            let final_schema_id = metadata
                .updated_schema_id
                .unwrap_or(current_manifest.current_schema_id);

            let final_partition_spec = if let Some(specs) = &metadata.updated_partition_specs {
                specs
                    .last()
                    .cloned()
                    .unwrap_or(current_manifest.partition_spec.clone())
            } else {
                current_manifest.partition_spec.clone()
            };

            let final_sort_orders = metadata
                .updated_sort_orders
                .as_ref()
                .cloned()
                .unwrap_or_else(|| current_manifest.sort_orders.clone());
            let final_default_sort_order_id = metadata
                .updated_default_sort_order_id
                .unwrap_or(current_manifest.default_sort_order_id);

            let mut new_manifest = Manifest::new_with_spec(
                new_ver,
                final_entries,
                Some(current_ver),
                final_schemas,
                final_schema_id,
                final_partition_spec,
            );
            new_manifest.delete_files = global_delete_files;

            // LSM index preservation: Retain table-level indexes whose source
            // segments remain 100% active in `new_entries`.
            let active_seg_ids: HashSet<String> = new_entries
                .iter()
                .map(|e| {
                    let name = e.file_path.rsplit('/').next().unwrap_or(&e.file_path);
                    let name = name.strip_suffix(".puffin").unwrap_or(name);
                    name.strip_suffix(".parquet").unwrap_or(name).to_string()
                })
                .collect();

            new_manifest.table_indexes = current_manifest
                .table_indexes
                .into_iter()
                .filter(|tidx| {
                    !tidx.source_segments.is_empty()
                        && tidx
                            .source_segments
                            .iter()
                            .all(|s| active_seg_ids.contains(s))
                })
                .collect();

            new_manifest.sort_orders = final_sort_orders;
            new_manifest.default_sort_order_id = final_default_sort_order_id;
            new_manifest.format_version = metadata
                .format_version
                .unwrap_or(current_manifest.format_version);

            new_manifest.properties = current_manifest.properties.clone();
            if let Some(props) = &metadata.updated_properties {
                tracing::debug!("Applying property updates: {:?}", props);
                new_manifest.properties.extend(props.clone().into_iter());
            }
            if let Some(removals) = &metadata.removed_properties {
                for key in removals {
                    new_manifest.properties.remove(key);
                }
            }
            // The truncate advances the epoch against the head this attempt
            // read, inside the OCC loop: a retry that rebases onto another
            // truncate still advances past it, fencing every writer that
            // observed the earlier epoch.
            if let Some(new_epoch) = truncate_new_epoch {
                new_manifest
                    .properties
                    .insert(super::TABLE_EPOCH_KEY.to_string(), new_epoch.to_string());
            }

            // Publish fencing epochs: the writer's own namespace identity, and
            // the takeovers this writer performed during abandoned-writer
            // recovery. Merged monotonically into the head's map, so a fence
            // can never regress.
            {
                let mut fences = super::wal_fences(&new_manifest)?;
                let mut changed = false;
                let record = |fences: &mut HashMap<String, u64>,
                              instance: &str,
                              epoch: u64,
                              changed: &mut bool| {
                    let entry = fences.entry(instance.to_string()).or_insert(0);
                    if *entry < epoch {
                        *entry = epoch;
                        *changed = true;
                    }
                };
                if let Some((instance, epoch)) = &metadata.wal_fence {
                    record(&mut fences, instance, *epoch, &mut changed);
                }
                for (instance, epoch) in &metadata.advance_wal_fences {
                    record(&mut fences, instance, *epoch, &mut changed);
                }
                if changed {
                    new_manifest.properties.insert(
                        super::WAL_FENCES_KEY.to_string(),
                        serde_json::to_string(&fences)?,
                    );
                }
            }
            let mut pending_archive_paths: Vec<object_store::path::Path> = Vec::new();
            if !metadata.append_committed_wal_tx.is_empty() || !metadata.pinned_wal_tx.is_empty() {
                let mut wal_append_and_pin = Vec::new();
                wal_append_and_pin.extend_from_slice(&metadata.pinned_wal_tx);
                wal_append_and_pin.extend_from_slice(&metadata.append_committed_wal_tx);
                if let Some(p) = self
                    .append_bounded_property_tokens(
                        &mut new_manifest,
                        new_ver,
                        "benodb.committed_wal_tx",
                        WAL_TX_ARCHIVE_KEY,
                        "wal_tx_archive",
                        MAX_TRACKED_WAL_TX,
                        WAL_TX_ARCHIVE_BATCH,
                        &metadata.append_committed_wal_tx,
                        &wal_append_and_pin,
                    )
                    .await?
                {
                    pending_archive_paths.push(p);
                }
            }
            if let Some(ref unit_id) = metadata.work_unit_id {
                let unit_tokens = [unit_id.clone()];
                if let Some(p) = self
                    .append_bounded_property_tokens(
                        &mut new_manifest,
                        new_ver,
                        super::COMMITTED_WORK_UNITS_KEY,
                        super::WORK_UNITS_ARCHIVE_KEY,
                        "work_units_archive",
                        super::MAX_TRACKED_WORK_UNITS,
                        super::WORK_UNITS_ARCHIVE_BATCH,
                        &unit_tokens,
                        &[],
                    )
                    .await?
                {
                    pending_archive_paths.push(p);
                }
            }

            // Durable transaction identity: record this commit's UUID (and the
            // digest of its intended effect) inside the version being
            // published. The receipt rides in the same atomic object as the
            // snapshot, so a landed version is always identifiable as a
            // complete commit, and a retry can converge on it instead of
            // re-applying the transaction.
            let receipt_token = format!("{commit_id_str}:{digest}");
            if let Some(p) = self
                .append_bounded_property_tokens(
                    &mut new_manifest,
                    new_ver,
                    super::COMMIT_IDS_KEY,
                    super::COMMIT_ID_ARCHIVE_KEY,
                    "commit_id_archive",
                    super::MAX_TRACKED_COMMIT_IDS,
                    super::COMMIT_ID_ARCHIVE_BATCH,
                    std::slice::from_ref(&receipt_token),
                    &[],
                )
                .await?
            {
                pending_archive_paths.push(p);
            }

            // Fill in the dimension from a known model id, then enforce the
            // embedding-space contract on the exact map being committed. This
            // is the path used by the Iceberg REST catalog (Spark/Trino) and by
            // every property update that is not a plain `Table` call.
            crate::core::table::properties::normalize_embedding_properties(
                &mut new_manifest.properties,
            );
            if let Err(e) = crate::core::table::properties::normalize_analyzer_properties(
                &mut new_manifest.properties,
            ) {
                return Err(e);
            }
            if metadata.updated_properties.is_some() || metadata.removed_properties.is_some() {
                crate::core::table::properties::validate_embedding_property_transition(
                    &current_manifest.properties,
                    &new_manifest.properties,
                    has_data,
                )?;
            }

            new_manifest.partition_specs = if let Some(specs) = &metadata.updated_partition_specs {
                specs.clone()
            } else {
                current_manifest.partition_specs.clone()
            };
            new_manifest.default_spec_id = metadata
                .updated_default_spec_id
                .unwrap_or(current_manifest.default_spec_id);
            new_manifest.last_column_id = metadata
                .updated_last_column_id
                .unwrap_or(current_manifest.last_column_id);

            new_manifest.manifest_list_path = manifest_list_path;

            // 3b. Verify publication fencing invariant (if configured)
            if let Some(fence) = &metadata.publication_fence
                && let Err(e) = fence().await
            {
                for arch_path in pending_archive_paths.drain(..) {
                    let _ = self.store.delete(&arch_path).await;
                }
                self.cleanup_uncommitted_files(&written_avro_paths).await;
                return Err(e);
            }

            // 4. Write v{N+1}.json with PutMode::Create (Atomic)
            let filename = format!("v{}.json", new_ver);
            let path = self.manifest_dir.clone().join(filename);

            let bytes = serde_json::to_vec_pretty(&new_manifest)?;

            use object_store::{PutMode, PutOptions};
            let opts = PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            };

            match self.store.put_opts(&path, bytes.into(), opts).await {
                Ok(_) => {
                    tracing::info!("Committed Manifest: {}", path);
                    // 5. Update Caches
                    self.update_version_cache_monotonic(&new_manifest, new_ver)
                        .await;

                    // Metadata-only `set-properties` commits (e.g. the Iceberg
                    // REST catalog) do not go through `write.rs`, so mirror
                    // their properties into `TableMetadata` here. Data commits
                    // are synced by the writer together with their snapshot.
                    let metadata_only = add_entries.is_empty() && remove_paths.is_empty();
                    if metadata_only
                        && (metadata.updated_properties.is_some()
                            || metadata.removed_properties.is_some())
                        && let Err(e) = self.sync_metadata_properties(&new_manifest).await
                    {
                        metrics::counter!("bdb_metadata_property_sync_failures_total").increment(1);
                        tracing::warn!(
                            error = %e,
                            version = new_ver,
                            "Committed table properties to the manifest but failed to mirror them into Iceberg metadata"
                        );
                    }

                    return Ok(new_manifest);
                }
                Err(e) if is_already_exists(&e) => {
                    // Ambiguous ack: the PUT can land and still return an error
                    // (a proxy timeout, a retried request). The landed version
                    // records the transaction identity this attempt stamped, so
                    // success is decided by identity, not by comparing file
                    // paths and entry counts — a transaction can add files,
                    // remove files, and change metadata, and only its identity
                    // says the complete transaction landed.
                    if let Ok(landed) = self.load_version(new_ver).await {
                        match self.lookup_commit_receipt(&landed, &commit_id_str).await? {
                            Some(ReceiptDigest::Bound(recorded)) if recorded == digest => {
                                tracing::info!(
                                    version = new_ver,
                                    "Manifest PUT reported an error but landed; treating the commit as successful"
                                );
                                self.update_version_cache_monotonic(&landed, new_ver).await;
                                return Ok(landed);
                            }
                            Some(ReceiptDigest::Bound(recorded)) => {
                                return Err(anyhow::Error::new(
                                    crate::core::error::BenoDbError::CommitIdConflict {
                                        commit_id: commit_id_str.clone(),
                                        recorded_digest: recorded,
                                        presented_digest: digest.clone(),
                                    },
                                ));
                            }
                            Some(ReceiptDigest::Unbound) => {
                                tracing::warn!(
                                    version = new_ver,
                                    commit = %commit_id,
                                    "Landed manifest records this commit id without a digest; treating the commit as successful"
                                );
                                self.update_version_cache_monotonic(&landed, new_ver).await;
                                return Ok(landed);
                            }
                            None => {}
                        }
                    }
                    for arch_path in pending_archive_paths.drain(..) {
                        let _ = self.store.delete(&arch_path).await;
                    }
                    self.cleanup_uncommitted_files(&written_avro_paths).await;
                    self.invalidate_latest_version_cache().await;
                    metrics::counter!("bdb_manifest_commit_retries_total").increment(1);
                    metrics::counter!("bdb_manifest_commit_rebases_total").increment(1);
                    if attempt % 10 == 0 || attempt > 90 {
                        tracing::debug!(
                            "Conflict committing Manifest v{} (attempt {}), retrying...",
                            new_ver,
                            attempt + 1
                        );
                    }
                    let base_delay = 10 * (2u64.pow(attempt.min(5) as u32));
                    let jitter = rand::random::<u64>() % base_delay;
                    tokio::time::sleep(std::time::Duration::from_millis(base_delay + jitter)).await;
                    continue;
                }
                Err(e) => {
                    // A timeout can return after the object store published
                    // the version. If v{new_ver} carries this commit's
                    // identity, the commit landed and must be reported as
                    // success; a caller that retries with the same
                    // `commit_id` would also converge, but reporting success
                    // directly saves the retry.
                    if let Ok(landed) = self.load_version(new_ver).await {
                        match self.lookup_commit_receipt(&landed, &commit_id_str).await? {
                            Some(ReceiptDigest::Bound(recorded)) if recorded == digest => {
                                tracing::info!(
                                    version = new_ver,
                                    "Manifest PUT failed but the version landed; treating the commit as successful"
                                );
                                self.update_version_cache_monotonic(&landed, new_ver).await;
                                return Ok(landed);
                            }
                            Some(ReceiptDigest::Bound(recorded)) => {
                                return Err(anyhow::Error::new(
                                    crate::core::error::BenoDbError::CommitIdConflict {
                                        commit_id: commit_id_str.clone(),
                                        recorded_digest: recorded,
                                        presented_digest: digest.clone(),
                                    },
                                ));
                            }
                            Some(ReceiptDigest::Unbound) => {
                                tracing::warn!(
                                    version = new_ver,
                                    commit = %commit_id,
                                    "Landed manifest records this commit id without a digest; treating the commit as successful"
                                );
                                self.update_version_cache_monotonic(&landed, new_ver).await;
                                return Ok(landed);
                            }
                            None => {}
                        }
                    }
                    self.invalidate_latest_version_cache().await;
                    return Err(e.into());
                }
            }
        }

        Err(anyhow::anyhow!(
            "Failed to commit manifest after {} attempts due to concurrent updates",
            max_retries
        ))
    }

    /// Commit a set of imported entries (merges with current state)
    pub async fn commit_imported_entries(&self, entries: Vec<ManifestEntry>) -> Result<Manifest> {
        let max_retries = 10;
        let mut attempt = 0;
        loop {
            let (current_manifest, current_ver) = if attempt == 0 {
                self.load_latest().await?
            } else {
                self.load_latest_direct().await?
            };
            let all_existing = self.load_all_entries(&current_manifest).await?;

            // Merge entries, avoid duplicates, favor NEW entries for the SAME file_path
            let mut entry_map: HashMap<String, ManifestEntry> = all_existing
                .into_iter()
                .map(|e| (e.file_path.clone(), e))
                .collect();

            for entry in &entries {
                // BUGFIX: Only update the entry if it STILL exists in the latest manifest.
                // If it doesn't exist, it means a concurrent compaction or delete removed it
                // while we were building indexes in the background. Blindly inserting it
                // here would resurrect deleted data and duplicate records!
                if entry_map.contains_key(&entry.file_path) {
                    entry_map.insert(entry.file_path.clone(), entry.clone());
                } else {
                    tracing::debug!(
                        "Skipping index update for segment {} because it was concurrently removed",
                        entry.file_path
                    );
                }
            }

            let merged_entries: Vec<ManifestEntry> = entry_map.into_values().collect();
            let new_ver = current_ver + 1;

            let default_schema = crate::core::manifest::Schema::default();
            let table_schema = current_manifest
                .schemas
                .iter()
                .find(|s| s.schema_id == current_manifest.current_schema_id)
                .or_else(|| current_manifest.schemas.last())
                .unwrap_or(&default_schema)
                .clone();
            let previous_delete_paths: HashSet<String> = current_manifest
                .delete_files
                .iter()
                .map(|d| d.file_path.clone())
                .collect();
            let (final_entries, manifest_list_path, written_avro_paths) = self
                .write_tiered_manifest_list(
                    &merged_entries,
                    &current_manifest.delete_files,
                    &previous_delete_paths,
                    &table_schema,
                    &current_manifest.partition_spec,
                    current_manifest.format_version,
                    new_ver,
                )
                .await?;

            let mut new_manifest = current_manifest.next_version_from(new_ver);
            new_manifest.entries = final_entries;
            new_manifest.manifest_list_path = manifest_list_path;

            // LSM index preservation: Retain table-level indexes whose source
            // segments remain 100% active in `merged_entries`.
            let active_seg_ids: HashSet<String> = merged_entries
                .iter()
                .map(|e| {
                    let name = e.file_path.rsplit('/').next().unwrap_or(&e.file_path);
                    let name = name.strip_suffix(".puffin").unwrap_or(name);
                    name.strip_suffix(".parquet").unwrap_or(name).to_string()
                })
                .collect();

            new_manifest.table_indexes = current_manifest
                .table_indexes
                .into_iter()
                .filter(|tidx| {
                    !tidx.source_segments.is_empty()
                        && tidx
                            .source_segments
                            .iter()
                            .all(|s| active_seg_ids.contains(s))
                })
                .collect();

            // Write to storage with conflict detection
            let filename = format!("v{}.json", new_ver);
            let path = self.manifest_dir.clone().join(filename);
            let bytes = serde_json::to_vec_pretty(&new_manifest)?;

            use object_store::{PutMode, PutOptions};
            let opts = PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            };

            match self.store.put_opts(&path, bytes.into(), opts).await {
                Ok(_) => {
                    tracing::info!(
                        "Imported {} external entries into Manifest v{}",
                        entries.len(),
                        new_ver
                    );
                    self.update_version_cache_monotonic(&new_manifest, new_ver)
                        .await;
                    return Ok(new_manifest);
                }
                Err(e) if is_already_exists(&e) => {
                    self.cleanup_uncommitted_files(&written_avro_paths).await;
                    self.invalidate_latest_version_cache().await;
                    attempt += 1;
                    if attempt >= max_retries {
                        break;
                    }
                    tracing::warn!(
                        "Manifest conflict during entry import. Retrying attempt {}/{}",
                        attempt,
                        max_retries
                    );
                    let base_delay = 10 * (2u64.pow(attempt.min(5) as u32));
                    let jitter = rand::random::<u64>() % base_delay;
                    tokio::time::sleep(std::time::Duration::from_millis(base_delay + jitter)).await;
                    continue;
                }
                Err(e) => {
                    self.cleanup_uncommitted_files(&written_avro_paths).await;
                    self.invalidate_latest_version_cache().await;
                    return Err(e.into());
                }
            }
        }
        Err(anyhow::anyhow!(
            "Failed to commit imported entries after {} attempts",
            max_retries
        ))
    }

    /// Commit an externally synchronized Iceberg snapshot with full reconciliation.
    /// The provided entries represent the authoritative active data files of the snapshot.
    /// Files that were deleted or compacted away by the external lakehouse engine are retired,
    /// while local secondary indexes (HNSW, BM25) on surviving files are preserved.
    pub async fn commit_synced_snapshot(
        &self,
        snapshot_entries: Vec<ManifestEntry>,
    ) -> Result<Manifest> {
        let max_retries = 10;
        let mut attempt = 0;
        loop {
            let (current_manifest, current_ver) = if attempt == 0 {
                self.load_latest().await?
            } else {
                self.load_latest_direct().await?
            };
            let all_existing = self.load_all_entries(&current_manifest).await?;

            let mut existing_map: HashMap<String, ManifestEntry> = all_existing
                .into_iter()
                .map(|e| (e.file_path.clone(), e))
                .collect();

            let mut final_entries = Vec::with_capacity(snapshot_entries.len());
            let mut synced_deletes: Vec<crate::core::manifest::DeleteFile> = Vec::new();
            let mut seen_deletes: HashSet<String> = HashSet::new();
            for mut entry in snapshot_entries.clone() {
                if let Some(existing) = existing_map.remove(&entry.file_path)
                    && entry.index_files.is_empty()
                    && !existing.index_files.is_empty()
                {
                    entry.index_files = existing.index_files;
                }
                for df in entry.delete_files.drain(..) {
                    if seen_deletes.insert(df.file_path.clone()) {
                        synced_deletes.push(df);
                    }
                }
                final_entries.push(entry);
            }

            let new_ver = current_ver + 1;
            let default_schema = crate::core::manifest::Schema::default();
            let table_schema = current_manifest
                .schemas
                .iter()
                .find(|s| s.schema_id == current_manifest.current_schema_id)
                .or_else(|| current_manifest.schemas.last())
                .unwrap_or(&default_schema)
                .clone();
            let previous_delete_paths: HashSet<String> = current_manifest
                .delete_files
                .iter()
                .map(|d| d.file_path.clone())
                .collect();
            let (inline_entries, manifest_list_path, written_avro_paths) = self
                .write_tiered_manifest_list(
                    &final_entries,
                    &synced_deletes,
                    &previous_delete_paths,
                    &table_schema,
                    &current_manifest.partition_spec,
                    current_manifest.format_version,
                    new_ver,
                )
                .await?;

            let mut new_manifest = current_manifest.next_version_from(new_ver);
            new_manifest.entries = inline_entries;
            new_manifest.manifest_list_path = manifest_list_path;
            new_manifest.delete_files = synced_deletes;

            // LSM index preservation: Retain table-level indexes whose source
            // segments remain 100% active in `final_entries`.
            let active_seg_ids: HashSet<String> = final_entries
                .iter()
                .map(|e| {
                    let name = e.file_path.rsplit('/').next().unwrap_or(&e.file_path);
                    let name = name.strip_suffix(".puffin").unwrap_or(name);
                    name.strip_suffix(".parquet").unwrap_or(name).to_string()
                })
                .collect();

            new_manifest.table_indexes = current_manifest
                .table_indexes
                .into_iter()
                .filter(|tidx| {
                    !tidx.source_segments.is_empty()
                        && tidx
                            .source_segments
                            .iter()
                            .all(|s| active_seg_ids.contains(s))
                })
                .collect();

            let filename = format!("v{}.json", new_ver);
            let path = self.manifest_dir.clone().join(filename);
            let bytes = serde_json::to_vec_pretty(&new_manifest)?;

            use object_store::{PutMode, PutOptions};
            let opts = PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            };

            match self.store.put_opts(&path, bytes.into(), opts).await {
                Ok(_) => {
                    tracing::info!(
                        "Synchronized Iceberg snapshot: {} active files in Manifest v{}",
                        snapshot_entries.len(),
                        new_ver
                    );
                    self.update_version_cache_monotonic(&new_manifest, new_ver)
                        .await;
                    return Ok(new_manifest);
                }
                Err(e) if is_already_exists(&e) => {
                    self.cleanup_uncommitted_files(&written_avro_paths).await;
                    self.invalidate_latest_version_cache().await;
                    attempt += 1;
                    if attempt >= max_retries {
                        break;
                    }
                    tracing::warn!(
                        "Manifest conflict during snapshot sync. Retrying attempt {}/{}",
                        attempt,
                        max_retries
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(20 * attempt)).await;
                    continue;
                }
                Err(e) => {
                    self.cleanup_uncommitted_files(&written_avro_paths).await;
                    self.invalidate_latest_version_cache().await;
                    return Err(e.into());
                }
            }
        }
        Err(anyhow::anyhow!(
            "Failed to commit synchronized snapshot after {} attempts",
            max_retries
        ))
    }

    /// Atomically commit a full manifest (optimistic concurrency)
    pub async fn commit_manifest(&self, manifest: Manifest) -> Result<()> {
        let max_retries = 10;
        let mut attempt = 0;
        loop {
            let (_, current_ver) = self.load_latest_direct().await?;
            if manifest.version != current_ver + 1 {
                return Err(anyhow::anyhow!(
                    "Manifest version mismatch: expected {}, got {}",
                    current_ver + 1,
                    manifest.version
                ));
            }

            let filename = format!("v{}.json", manifest.version);
            let path = self.manifest_dir.clone().join(filename);
            let bytes = serde_json::to_vec_pretty(&manifest)?;

            use object_store::{PutMode, PutOptions};
            let opts = PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            };

            match self.store.put_opts(&path, bytes.into(), opts).await {
                Ok(_) => {
                    tracing::info!("Committed Manifest v{}", manifest.version);
                    self.update_version_cache_monotonic(&manifest, manifest.version)
                        .await;
                    return Ok(());
                }
                Err(e) if is_already_exists(&e) => {
                    self.invalidate_latest_version_cache().await;
                    attempt += 1;
                    if attempt >= max_retries {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    continue;
                }
                Err(e) => {
                    self.invalidate_latest_version_cache().await;
                    return Err(e.into());
                }
            }
        }
        Err(anyhow::anyhow!(
            "Failed to commit manifest after {} attempts",
            max_retries
        ))
    }

    /// Rollback the table state to a previous manifest version
    pub async fn rollback_to_snapshot(&self, version: u64) -> Result<Manifest> {
        let max_retries = 10;
        let mut attempt = 0;

        loop {
            let (_current_manifest, current_ver) = if attempt == 0 {
                self.load_latest().await?
            } else {
                self.load_latest_direct().await?
            };
            let new_ver = current_ver + 1;

            // Load the target version we want to rollback to
            let target_manifest = self.load_version(version).await?;
            // Verify the target snapshot's entries/manifest-list are still readable
            // (e.g., not already deleted by vacuum/expire_snapshots).
            let _ = self.load_all_entries(&target_manifest).await?;

            // Create a new manifest that is a copy of the target,
            // but with a new version number, fresh timestamp, and pointing to current_ver.
            let mut new_manifest = target_manifest.clone();
            new_manifest.version = new_ver;
            new_manifest.prev_version = Some(current_ver);
            new_manifest.timestamp_ms = Utc::now().timestamp_millis();

            let filename = format!("v{}.json", new_ver);
            let path = self.manifest_dir.clone().join(filename);
            let bytes = serde_json::to_vec_pretty(&new_manifest)?;

            use object_store::{PutMode, PutOptions};
            let opts = PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            };

            match self.store.put_opts(&path, bytes.into(), opts).await {
                Ok(_) => {
                    tracing::info!(
                        "Rolled back Manifest to v{} (from snapshot {})",
                        new_ver,
                        version
                    );
                    crate::core::cache::MANIFEST_FULL_CACHE.invalidate_all();
                    self.update_version_cache_monotonic(&new_manifest, new_ver)
                        .await;
                    return Ok(new_manifest);
                }
                Err(e) if is_already_exists(&e) => {
                    self.invalidate_latest_version_cache().await;
                    attempt += 1;
                    if attempt >= max_retries {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    continue;
                }
                Err(e) => {
                    self.invalidate_latest_version_cache().await;
                    return Err(e.into());
                }
            }
        }
        Err(anyhow::anyhow!(
            "Failed to rollback after {} attempts",
            max_retries
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn append_bounded_property_tokens(
        &self,
        new_manifest: &mut Manifest,
        new_ver: u64,
        prop_key: &str,
        archive_key: &str,
        archive_prefix: &str,
        max_tracked: usize,
        archive_batch: usize,
        append_tokens: &[String],
        pinned_tokens: &[String],
    ) -> Result<Option<object_store::path::Path>> {
        let mut merged: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        if let Some(existing) = new_manifest.properties.get(prop_key) {
            for token in existing.split(',') {
                let trimmed = token.trim();
                if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                    merged.push(trimmed.to_string());
                }
            }
        }
        for tok in append_tokens {
            let trimmed = tok.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                merged.push(trimmed.to_string());
            }
        }

        let pinned: HashSet<&str> = pinned_tokens
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        let mut written_archive_path = None;
        if merged.len() > max_tracked {
            let split_idx = merged.len() - max_tracked;
            let mut retained_pinned: Vec<String> = Vec::new();
            let mut evictable: Vec<String> = Vec::new();
            for tok in &merged[..split_idx] {
                if pinned.contains(tok.as_str()) {
                    retained_pinned.push(tok.clone());
                } else {
                    evictable.push(tok.clone());
                }
            }

            if evictable.len() >= archive_batch {
                let prev = new_manifest.properties.get(archive_key).cloned();
                let prev_depth = match prev.as_deref() {
                    Some(name) => self.read_archive_depth(name).await.unwrap_or(0),
                    None => 0,
                };
                let depth = prev_depth.saturating_add(1);
                let archive = WalTxArchive {
                    prev,
                    tx_ids: evictable,
                    depth,
                };
                crate::telemetry::metrics::WAL_TX_ARCHIVE_DEPTH_GAUGE.set(i64::from(depth));
                let archive_bytes = serde_json::to_vec(&archive)?;
                let archive_filename = format!(
                    "{}_v{}_{}.json",
                    archive_prefix,
                    new_ver,
                    uuid::Uuid::new_v4()
                );
                let archive_obj_path = self.manifest_dir.clone().join(archive_filename.as_str());
                self.store
                    .put(&archive_obj_path, archive_bytes.into())
                    .await?;
                written_archive_path = Some(archive_obj_path);
                new_manifest
                    .properties
                    .insert(archive_key.to_string(), archive_filename);

                retained_pinned.extend(merged.drain(split_idx..));
                merged = retained_pinned;
            }
        }

        if !merged.is_empty() {
            new_manifest
                .properties
                .insert(prop_key.to_string(), merged.join(","));
        }
        Ok(written_archive_path)
    }

    /// Read the `depth` recorded in an existing token-archive object.
    ///
    /// Used to extend the archive chain with a correct 1-based depth without
    /// walking the whole chain on every commit. Archives written before the
    /// `depth` field existed deserialize as `0`, which callers treat as unknown.
    async fn read_archive_depth(&self, filename: &str) -> Option<u32> {
        let path = if filename.contains('/') {
            object_store::path::Path::from(filename)
        } else {
            self.manifest_dir.clone().join(filename)
        };
        let bytes = self.store.get(&path).await.ok()?.bytes().await.ok()?;
        let archive: WalTxArchive = serde_json::from_slice(&bytes).ok()?;
        Some(archive.depth)
    }

    pub(crate) fn root_uri(&self) -> &str {
        &self.root_uri
    }

    pub(crate) fn relativize_path(&self, file_path: &str) -> String {
        super::load::relativize_file_path(&self.root_uri, file_path)
    }

    /// Collect all store-relative data, index, delete, and table-index files referenced
    /// by `manifest` and its resolved `entries`.
    pub(crate) fn collect_referenced_files(
        &self,
        manifest: &Manifest,
        entries: &[ManifestEntry],
        out: &mut HashSet<String>,
    ) {
        for entry in entries {
            out.insert(self.relativize_path(&entry.file_path));
            for index in &entry.index_files {
                out.insert(self.relativize_path(&index.file_path));
            }
            for del in &entry.delete_files {
                out.insert(self.relativize_path(&del.file_path));
            }
        }
        // The authoritative delete list is partition-scoped; keep every
        // delete file even if no data entry shares its partition.
        for del in &manifest.delete_files {
            out.insert(self.relativize_path(&del.file_path));
        }
        for tidx in &manifest.table_indexes {
            out.insert(self.relativize_path(&tidx.file_path));
            for s in &tidx.shard_files {
                out.insert(self.relativize_path(s));
            }
        }
    }

    pub(crate) async fn load_version_skipping_missing(&self, v: u64) -> Result<Option<Manifest>> {
        match self.load_version(v).await {
            Ok(m) => Ok(Some(m)),
            Err(e) => {
                // `load_version` wraps store errors inside moka's cache error string,
                // stripping `object_store::Error::NotFound`. Probe the underlying object
                // directly so genuine version gaps still skip while corrupt manifests
                // fail closed.
                let m_path = self.manifest_dir.clone().join(format!("v{}.json", v));
                match self.store.head(&m_path).await {
                    Err(object_store::Error::NotFound { .. }) => Ok(None),
                    Ok(_) => Err(anyhow::anyhow!(
                        "Vacuum aborted: failed to load manifest v{}: {}",
                        v,
                        e
                    )),
                    Err(head_err) => Err(anyhow::anyhow!(
                        "Vacuum aborted: failed to load manifest v{} ({}); store probe failed: {}",
                        v,
                        e,
                        head_err
                    )),
                }
            }
        }
    }

    /// Delete old manifest files and any data/index files NOT referenced by the latest N versions.
    /// Returns the number of files deleted.
    pub async fn vacuum(&self, retention_versions: usize) -> Result<usize> {
        if retention_versions == 0 {
            return Err(anyhow::anyhow!("Retention versions must be at least 1"));
        }

        let (_latest_m, latest_ver) = self.load_latest_direct().await?;
        if latest_ver == 0 {
            return Ok(0);
        }

        // WS2 crash boundary: vacuum has started but has not deleted anything.
        crate::core::fault_injection::check(crate::core::fault_injection::CrashPoint::VacuumStart)?;

        // 1. Identify active files in the retention window
        let mut active_files = HashSet::new();
        let mut manifest_files_to_keep = HashSet::new();

        let start_ver = latest_ver
            .saturating_sub(retention_versions as u64 - 1)
            .max(1);

        for v in start_ver..=latest_ver {
            let Some(m) = self.load_version_skipping_missing(v).await? else {
                continue;
            };

            // Collect all data, index, and delete files.
            // If reading entries fails, abort immediately (fail-closed) so we never
            // compute an incomplete live-file set and delete live data.
            let entries = self.load_all_entries(&m).await.map_err(|e| {
                anyhow::anyhow!("Vacuum aborted: failed to load entries for v{}: {}", v, e)
            })?;

            self.collect_referenced_files(&m, &entries, &mut active_files);

            // Keep the manifest file itself and its manifest list (if tiered)
            let m_name = format!("v{}.json", v);
            let m_path = self.manifest_dir.clone().join(m_name);
            manifest_files_to_keep.insert(m_path.to_string());
            if let Some(ref mlp) = m.manifest_list_path {
                manifest_files_to_keep.insert(self.relativize_path(mlp));
            }
        }

        // WS2 crash boundary: the delete set is decided but nothing is deleted
        // yet — a crash here must leave the live snapshot fully intact.
        crate::core::fault_injection::check(
            crate::core::fault_injection::CrashPoint::VacuumDelete,
        )?;

        // 2. Discover all files in the storage and collect deletion *candidates*.
        //    We do NOT delete while listing: a concurrent writer may commit a new
        //    file after we computed `active_files`, and deleting it would orphan a
        //    live snapshot (the GC-vs-writer race). Collect first, re-validate
        //    against the latest manifest, then delete.
        let mut manifest_candidates: Vec<object_store::path::Path> = Vec::new();
        let mut data_candidates: Vec<(object_store::path::Path, String, chrono::DateTime<Utc>)> =
            Vec::new();
        let mut stream = self.store.list(None);

        while let Some(meta) = stream.next().await {
            let meta = meta?;
            let path_str = meta.location.to_string();

            // Skip the current manifest directory itself but check files inside
            if path_str.contains("_manifest/v") {
                manifest_candidates.push(meta.location);
                continue;
            }

            // Skip other files in _manifest/ (e.g. checkpoints if added later)
            if path_str.contains("_manifest/") {
                continue;
            }

            // check if it's a data file we should care about
            let is_data_file = path_str.ends_with(".parquet")
                || path_str.ends_with(".puffin")
                || path_str.ends_with(".hnsw")
                || path_str.ends_with(".idx")
                || path_str.ends_with(".tmp");

            if is_data_file {
                // Keep the sub-second component. Rebuilding the time from
                // `timestamp()` (whole seconds) floors a file written at t=0.99
                // to t=0.00, which inflates its apparent age by up to a second
                // and can clear a 1s grace margin that was meant to protect it.
                let modified = meta.last_modified;
                data_candidates.push((meta.location, path_str, modified));
            }
        }

        // 3. Re-validate against the LATEST manifest to close the GC-vs-writer
        //    race: a writer may have committed a new file (or a new manifest
        //    version) after we computed the retention window above.
        //    Must fail-closed if re-validation fails.
        let (latest_m, latest_ver_now) = self.load_latest_direct().await?;
        let latest_entries = self.load_all_entries(&latest_m).await.map_err(|e| {
            anyhow::anyhow!(
                "Vacuum aborted: failed to load latest manifest entries during revalidation: {}",
                e
            )
        })?;

        self.collect_referenced_files(&latest_m, &latest_entries, &mut active_files);
        if let Some(ref mlp) = latest_m.manifest_list_path {
            manifest_files_to_keep.insert(self.relativize_path(mlp));
        }
        let start_ver_now = latest_ver_now
            .saturating_sub(retention_versions as u64 - 1)
            .max(1);
        for v in start_ver_now..=latest_ver_now {
            let m_path = self.manifest_dir.clone().join(format!("v{}.json", v));
            manifest_files_to_keep.insert(m_path.to_string());
            if v > latest_ver
                && v < latest_ver_now
                && let Some(mid_m) = self.load_version_skipping_missing(v).await?
            {
                let mid_entries = self.load_all_entries(&mid_m).await.map_err(|e| {
                        anyhow::anyhow!(
                            "Vacuum aborted: failed to load manifest entries for v{} during revalidation: {}",
                            v,
                            e
                        )
                    })?;
                self.collect_referenced_files(&mid_m, &mid_entries, &mut active_files);
                if let Some(ref mlp) = mid_m.manifest_list_path {
                    manifest_files_to_keep.insert(self.relativize_path(mlp));
                }
            }
        }

        // 4. Delete candidates that are still unreferenced.
        //
        // Deletion goes through `ObjectStore::delete_stream`: the object_store
        // S3 client batches `DeleteObjects` requests (1000 keys each, 20 in
        // flight) and the local store deletes with bounded concurrency, instead
        // of one round-trip per object (#172).
        let mut deleted_count = 0usize;
        let mut manifest_deleted = 0usize;
        let mut data_deleted = 0usize;
        let mut deleted_manifests = false;

        let manifest_delete: Vec<object_store::path::Path> = manifest_candidates
            .into_iter()
            .filter(|location| !manifest_files_to_keep.contains(&location.to_string()))
            .collect();
        if !manifest_delete.is_empty() {
            for location in &manifest_delete {
                tracing::info!("Vacuum: Deleting old manifest {}", location);
            }
            let mut deletion = self.store.delete_stream(
                futures::stream::iter(manifest_delete)
                    .map(Ok::<_, object_store::Error>)
                    .boxed(),
            );
            while let Some(res) = deletion.next().await {
                let location =
                    res.map_err(|e| anyhow::anyhow!("Vacuum: failed to delete manifest: {}", e))?;
                let cache_key = self.get_cache_key(&location);
                crate::core::cache::MANIFEST_CACHE
                    .invalidate(&cache_key)
                    .await;
                deleted_manifests = true;
                manifest_deleted += 1;
                deleted_count += 1;
            }
        }
        if deleted_manifests {
            crate::core::cache::MANIFEST_FULL_CACHE.invalidate_all();
            self.invalidate_latest_version_cache().await;
        }

        // Grace period: never reap a file younger than the safety margin, so
        // an artifact uploaded by a concurrent writer (or a just-committed
        // file) is never deleted out from under a live snapshot. Compared as
        // durations rather than `num_seconds()`, which truncates and would
        // treat an age of 1.9s as 1s.
        let grace = chrono::Duration::seconds(vacuum_min_file_age_secs());
        let now = Utc::now();
        let data_delete: Vec<object_store::path::Path> = data_candidates
            .into_iter()
            .filter(|(_, path_str, modified)| {
                !active_files.contains(path_str) && now - *modified >= grace
            })
            .map(|(location, path_str, _)| {
                tracing::info!("Vacuum: Deleting unreferenced file {}", path_str);
                location
            })
            .collect();
        if !data_delete.is_empty() {
            let mut deletion = self.store.delete_stream(
                futures::stream::iter(data_delete)
                    .map(Ok::<_, object_store::Error>)
                    .boxed(),
            );
            while let Some(res) = deletion.next().await {
                let location =
                    res.map_err(|e| anyhow::anyhow!("Vacuum: failed to delete file: {}", e))?;
                let path_str = location.to_string();
                crate::core::cache::invalidate_file_caches(&self.root_uri, &path_str).await;
                data_deleted += 1;
                deleted_count += 1;
            }
        }

        // Iceberg metadata housekeeping (expire_snapshots / metadata cleanup):
        //  * `snapshots` + `snapshot-log` keep only the retention window
        //    (snapshot_id == manifest version; keep >= start_ver_now and the
        //    current snapshot);
        //  * `metadata-log` is trimmed to the newest `retention_versions`;
        //  * old `metadata/v{N}.metadata.json` files are reclaimed.
        let mut metadata_deleted = 0usize;
        let keep_from = start_ver_now as i64;
        let meta_storage = self.store.clone();
        if let Ok(current_meta) =
            crate::core::metadata::TableMetadata::load_latest(meta_storage.as_ref()).await
        {
            let trim = |mut m: crate::core::metadata::TableMetadata| -> (crate::core::metadata::TableMetadata, bool) {
                let current = m.current_snapshot_id;
                let keep_ids: HashSet<i64> = m
                    .snapshots
                    .iter()
                    .map(|s| s.snapshot_id)
                    .filter(|id| *id >= keep_from || Some(*id) == current)
                    .collect();
                let before_snaps = m.snapshots.len();
                let before_log = m.snapshot_log.len();
                m.snapshots.retain(|s| keep_ids.contains(&s.snapshot_id));
                m.snapshot_log.retain(|e| keep_ids.contains(&e.snapshot_id));
                let before_meta_log = m.metadata_log.len();
                if m.metadata_log.len() > retention_versions {
                    let drop_n = m.metadata_log.len() - retention_versions;
                    m.metadata_log.drain(0..drop_n);
                }
                let changed = m.snapshots.len() != before_snaps
                    || m.snapshot_log.len() != before_log
                    || m.metadata_log.len() != before_meta_log;
                (m, changed)
            };
            let (_trimmed, changed) = trim(current_meta);
            if changed {
                use crate::core::metadata::MetadataUpdateOutcome;
                crate::core::metadata::TableMetadata::commit_update_atomic(
                    meta_storage.as_ref(),
                    1,
                    |existing| {
                        let Some(m) = existing else {
                            return Ok(MetadataUpdateOutcome::AlreadyCurrent(
                                crate::core::metadata::TableMetadata::default(),
                            ));
                        };
                        let (trimmed, changed) = trim(m);
                        if changed {
                            Ok(MetadataUpdateOutcome::Updated(trimmed))
                        } else {
                            Ok(MetadataUpdateOutcome::AlreadyCurrent(trimmed))
                        }
                    },
                )
                .await?;
            }
        }
        {
            let prefix = object_store::path::Path::from("metadata");
            let mut versions: Vec<(i32, object_store::path::Path)> = Vec::new();
            let mut listing = self.store.list(Some(&prefix));
            while let Some(meta) = listing.next().await {
                let meta = meta?;
                let name = meta.location.filename().unwrap_or_default().to_string();
                if let Some(ver_str) = name
                    .strip_prefix('v')
                    .and_then(|s| s.strip_suffix(".metadata.json"))
                    && let Ok(v) = ver_str.parse::<i32>()
                {
                    versions.push((v, meta.location));
                }
            }
            versions.sort_by_key(|(v, _)| *v);
            let keep_n = retention_versions.max(1);
            if versions.len() > keep_n {
                let drop_n = versions.len() - keep_n;
                let stale: Vec<object_store::path::Path> =
                    versions.into_iter().take(drop_n).map(|(_, p)| p).collect();
                let mut deletion = self.store.delete_stream(
                    futures::stream::iter(stale)
                        .map(Ok::<_, object_store::Error>)
                        .boxed(),
                );
                while let Some(res) = deletion.next().await {
                    res.map_err(|e| {
                        anyhow::anyhow!("Vacuum: failed to delete old metadata file: {}", e)
                    })?;
                    metadata_deleted += 1;
                    deleted_count += 1;
                }
            }
        }

        if deleted_count > 0 {
            tracing::info!(
                deleted = deleted_count,
                manifests = manifest_deleted,
                data_files = data_deleted,
                metadata_files = metadata_deleted,
                "Vacuum complete"
            );
            crate::core::memory::trim_heap();
        }

        Ok(deleted_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use std::sync::Arc;

    /// A store that owns its writes but refuses every delete.
    ///
    /// Models the case that matters operationally: the commit published nothing,
    /// so the artifact is garbage, but a bucket policy or a transient permission
    /// failure means it cannot be reclaimed right now.
    #[derive(Debug)]
    struct DeleteFailingStore {
        inner: InMemory,
    }

    impl std::fmt::Display for DeleteFailingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "DeleteFailingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for DeleteFailingStore {
        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            use futures::StreamExt;
            Box::pin(locations.map(|_| {
                Err(object_store::Error::Generic {
                    store: "delete-failing",
                    source: Box::new(std::io::Error::other("AccessDenied")),
                })
            }))
        }
        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
    }

    #[tokio::test]
    async fn cleanup_uncommitted_files_counts_only_real_failures() -> Result<()> {
        let path = object_store::path::Path::from("metadata/uncommitted.avro");

        // A missing object is not a failure: the delete is idempotent, and a
        // concurrent writer may have reclaimed it first.
        let healthy = ManifestManager::new(Arc::new(InMemory::new()), "", "memory:///table");
        assert_eq!(
            healthy
                .cleanup_uncommitted_files(std::slice::from_ref(&path))
                .await,
            0
        );

        let failing = ManifestManager::new(
            Arc::new(DeleteFailingStore {
                inner: InMemory::new(),
            }),
            "",
            "memory:///table",
        );
        assert_eq!(
            failing
                .cleanup_uncommitted_files(std::slice::from_ref(&path))
                .await,
            1,
            "an unreclaimable artifact must be reported, not swallowed"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_commit_synced_snapshot_reconciles() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store.clone(), "", "memory:///table");

        // 1. Initial snapshot with files A and B
        let entry_a = ManifestEntry {
            file_path: "file_a.parquet".to_string(),
            file_size_bytes: 100,
            index_files: vec![crate::core::manifest::IndexFile {
                file_path: "file_a.hnsw".to_string(),
                index_category: "hnsw".to_string(),
                column_name: "vector".to_string(),
                blob_type: None,
                blob_offset: None,
                blob_length: None,
                ..Default::default()
            }],
            ..Default::default()
        };
        let entry_b = ManifestEntry {
            file_path: "file_b.parquet".to_string(),
            file_size_bytes: 200,
            ..Default::default()
        };

        manager
            .commit(&[entry_a, entry_b], &[], CommitMetadata::default())
            .await?;

        // 2. External engine compacted: file_b was deleted, file_c was created, file_a was preserved.
        let new_snapshot_entries = vec![
            ManifestEntry {
                file_path: "file_a.parquet".to_string(),
                file_size_bytes: 100,
                // Note: external engine does not know about BenoDB's local hnsw index
                ..Default::default()
            },
            ManifestEntry {
                file_path: "file_c.parquet".to_string(),
                file_size_bytes: 300,
                ..Default::default()
            },
        ];

        let synced_manifest = manager.commit_synced_snapshot(new_snapshot_entries).await?;
        assert!(synced_manifest.entries.is_empty());
        assert!(synced_manifest.manifest_list_path.is_some());
        let synced_entries = manager.load_all_entries(&synced_manifest).await?;
        assert_eq!(synced_entries.len(), 2);

        let files: Vec<String> = synced_entries.iter().map(|e| e.file_path.clone()).collect();
        assert!(files.contains(&"file_a.parquet".to_string()));
        assert!(files.contains(&"file_c.parquet".to_string()));
        assert!(
            !files.contains(&"file_b.parquet".to_string()),
            "file_b was compacted away and must be retired"
        );

        // Verify local secondary index on file_a was preserved
        let entry_a_synced = synced_entries
            .iter()
            .find(|e| e.file_path == "file_a.parquet")
            .unwrap();
        assert_eq!(
            entry_a_synced.index_files.len(),
            1,
            "local secondary index on file_a must be carried forward"
        );
        assert_eq!(entry_a_synced.index_files[0].index_category, "hnsw");

        Ok(())
    }

    #[tokio::test]
    async fn test_vacuum_fail_closed_on_error() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let test_id = uuid::Uuid::new_v4();
        let base = format!("table_vac_{test_id}");
        let uri = format!("memory:///{base}");
        let manager = ManifestManager::new(store.clone(), &base, &uri);

        let entry = ManifestEntry {
            file_path: format!("{base}/live_data.parquet"),
            file_size_bytes: 100,
            ..Default::default()
        };
        // Commit v1
        manager
            .commit(std::slice::from_ref(&entry), &[], CommitMetadata::default())
            .await?;

        // Write live data file in store
        let data_path = object_store::path::Path::from(format!("{base}/live_data.parquet"));
        store.put(&data_path, b"live data".to_vec().into()).await?;

        // Corrupt v1 manifest to trigger load failure
        let m_v1_path = object_store::path::Path::from(format!("{base}/_manifest/v1.json"));
        store
            .put(&m_v1_path, b"invalid json content".to_vec().into())
            .await?;

        // Invalidate caches for this specific dir
        let dir_key = manager.get_dir_cache_key();
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&dir_key)
            .await;
        crate::core::cache::MANIFEST_CACHE.invalidate_all();

        // Vacuum should fail-closed!
        let res = manager.vacuum(1).await;
        assert!(
            res.is_err(),
            "vacuum must abort when manifest is unreadable"
        );

        // Live data file MUST NOT be deleted!
        assert!(
            store.get(&data_path).await.is_ok(),
            "live data file must be intact when vacuum aborts"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_wal_tx_pinning_and_archive_across_over_512_commits() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let test_id = uuid::Uuid::new_v4();
        let base = format!("table_wal_arch_{test_id}");
        let uri = format!("memory:///{base}");
        let manager = ManifestManager::new(store.clone(), &base, &uri);

        // Commit tx_0 (pinned as if an unpruned sealed WAL segment still references it).
        let tx_0 = uuid::Uuid::new_v4();
        let mut latest = manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    append_committed_wal_tx: vec![tx_0.to_string()],
                    ..Default::default()
                },
            )
            .await?;

        // Commit 530 more TXs while tx_0 stays pinned.
        let mut all_txs = vec![tx_0];
        for _ in 0..530 {
            let tx = uuid::Uuid::new_v4();
            all_txs.push(tx);
            latest = manager
                .commit(
                    &[],
                    &[],
                    CommitMetadata {
                        append_committed_wal_tx: vec![tx.to_string()],
                        pinned_wal_tx: vec![tx_0.to_string()],
                        ..Default::default()
                    },
                )
                .await?;
        }

        // tx_0 must still remain directly in `benodb.committed_wal_tx` while pinned,
        // and earlier non-pinned TXs must have been archived without losing any ID.
        let inline_txs: HashSet<uuid::Uuid> = latest
            .properties
            .get("benodb.committed_wal_tx")
            .map(|s| {
                s.split(',')
                    .filter_map(|t| uuid::Uuid::parse_str(t.trim()).ok())
                    .collect()
            })
            .unwrap_or_default();
        assert!(
            inline_txs.contains(&tx_0),
            "pinned tx_0 must remain in benodb.committed_wal_tx across >512 commits"
        );
        assert!(
            latest.properties.contains_key(WAL_TX_ARCHIVE_KEY),
            "evicted non-pinned TXs must roll into benodb.wal_tx_archive"
        );
        assert!(
            inline_txs.len() <= MAX_TRACKED_WAL_TX + WAL_TX_ARCHIVE_BATCH + 1,
            "inline committed_wal_tx size must stay bounded ({})",
            inline_txs.len()
        );

        let missing_inline: HashSet<uuid::Uuid> = all_txs
            .iter()
            .copied()
            .filter(|tx| !inline_txs.contains(tx))
            .collect();
        assert!(!missing_inline.is_empty());
        let archived = manager
            .resolve_archived_wal_txs(&latest, &missing_inline)
            .await;
        assert_eq!(
            archived, missing_inline,
            "every evicted TX ID must be recoverable from the archive chain"
        );

        // Once tx_0 is unpinned and another WAL batch of TXs rolls past the window,
        // tx_0 moves cleanly into the archive rather than being dropped.
        for _ in 0..300 {
            let tx = uuid::Uuid::new_v4();
            all_txs.push(tx);
            latest = manager
                .commit(
                    &[],
                    &[],
                    CommitMetadata {
                        append_committed_wal_tx: vec![tx.to_string()],
                        ..Default::default()
                    },
                )
                .await?;
        }
        let inline_after: HashSet<uuid::Uuid> = latest
            .properties
            .get("benodb.committed_wal_tx")
            .map(|s| {
                s.split(',')
                    .filter_map(|t| uuid::Uuid::parse_str(t.trim()).ok())
                    .collect()
            })
            .unwrap_or_default();
        assert!(!inline_after.contains(&tx_0));
        let mut check_set = HashSet::new();
        check_set.insert(tx_0);
        let recovered_tx0 = manager.resolve_archived_wal_txs(&latest, &check_set).await;
        assert!(
            recovered_tx0.contains(&tx_0),
            "unpinned tx_0 must remain recoverable from benodb.wal_tx_archive"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_commit_imported_entries_and_next_commit_preserve_table_indexes() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store.clone(), "", "memory:///imported_tbl");

        let seed_entry = ManifestEntry {
            file_path: "seed.parquet".to_string(),
            file_size_bytes: 128,
            ..Default::default()
        };
        let mut seed_manifest = manager
            .commit(
                std::slice::from_ref(&seed_entry),
                &[],
                CommitMetadata::default(),
            )
            .await?;
        seed_manifest.version = 2;
        seed_manifest.prev_version = Some(1);
        seed_manifest
            .table_indexes
            .push(crate::core::manifest::TableIndexFile {
                format_version: 1,
                index_id: "idx_1".to_string(),
                index_category: "vector".to_string(),
                algorithm: "cluster_hnsw".to_string(),
                column_name: "vec".to_string(),
                source_manifest_version: 1,
                source_segments: vec!["seed".to_string()],
                source_record_count: 10,
                index_checksum: None,
                file_path: "indexes/cluster_vec_2.puffin".to_string(),
                shard_files: vec!["indexes/cluster_vec_2.puffin".to_string()],
                blob_type: None,
                cluster_count: 1,
                dim: 4,
                metric: "l2".to_string(),
                compression: "none".to_string(),
            });
        manager.commit_manifest(seed_manifest).await?;

        let mut updated_seed = seed_entry.clone();
        updated_seed
            .index_files
            .push(crate::core::manifest::IndexFile {
                file_path: "seed.hnsw".to_string(),
                index_category: "vector".to_string(),
                column_name: "vec".to_string(),
                blob_type: None,
                blob_offset: None,
                blob_length: None,
                ..Default::default()
            });
        let after_import = manager.commit_imported_entries(vec![updated_seed]).await?;
        assert!(after_import.manifest_list_path.is_some());
        assert!(
            after_import.entries.is_empty(),
            "tiered import must store entries in manifest list rather than inline"
        );
        assert_eq!(after_import.table_indexes.len(), 1);
        let imported_entries = manager.load_all_entries(&after_import).await?;
        assert_eq!(imported_entries.len(), 1);
        assert_eq!(
            imported_entries[0].index_files.len(),
            1,
            "commit_imported_entries must attach index_files to existing segment"
        );

        let appended = ManifestEntry {
            file_path: "append_b.parquet".to_string(),
            file_size_bytes: 512,
            ..Default::default()
        };
        let after_append = manager
            .commit(&[appended], &[], CommitMetadata::default())
            .await?;
        let final_entries = manager.load_all_entries(&after_append).await?;
        let entry_map: HashMap<String, ManifestEntry> = final_entries
            .into_iter()
            .map(|e| (e.file_path.clone(), e))
            .collect();
        assert_eq!(
            entry_map.get("seed.parquet").map(|e| e.index_files.len()),
            Some(1),
            "subsequent append commit must preserve seed.parquet's imported index_files"
        );
        assert!(entry_map.contains_key("append_b.parquet"));
        assert_eq!(after_append.table_indexes.len(), 1);

        Ok(())
    }

    #[tokio::test]
    async fn test_update_schema_and_partition_preserve_manifest_metadata() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store.clone(), "", "memory:///meta_preserve");

        let tx = uuid::Uuid::new_v4();
        let mut props = HashMap::new();
        props.insert("custom.key".to_string(), "custom.val".to_string());
        let m1 = manager
            .commit(
                &[ManifestEntry {
                    file_path: "part_a.parquet".to_string(),
                    file_size_bytes: 64,
                    ..Default::default()
                }],
                &[],
                CommitMetadata {
                    updated_properties: Some(props),
                    append_committed_wal_tx: vec![tx.to_string()],
                    format_version: Some(3),
                    ..Default::default()
                },
            )
            .await?;

        let mut m2 = m1.clone();
        m2.version = 2;
        m2.prev_version = Some(1);
        m2.sort_orders = vec![crate::core::manifest::SortOrder {
            order_id: 7,
            fields: Vec::new(),
        }];
        m2.default_sort_order_id = 7;
        m2.last_column_id = 12;
        m2.table_indexes
            .push(crate::core::manifest::TableIndexFile {
                format_version: 1,
                index_id: "idx_2".to_string(),
                index_category: "vector".to_string(),
                algorithm: "cluster_hnsw".to_string(),
                column_name: "vec".to_string(),
                source_manifest_version: 1,
                source_segments: vec!["part_a".to_string()],
                source_record_count: 1,
                index_checksum: None,
                file_path: "indexes/c.puffin".to_string(),
                shard_files: vec![],
                blob_type: None,
                cluster_count: 1,
                dim: 4,
                metric: "l2".to_string(),
                compression: "none".to_string(),
            });
        manager.commit_manifest(m2).await?;

        let evolved_schema = crate::core::manifest::Schema {
            schema_id: 2,
            fields: vec![crate::core::manifest::SchemaField {
                id: 1,
                name: "id".to_string(),
                type_str: "int".to_string(),
                required: true,
                fields: vec![],
                initial_default: None,
                write_default: None,
                indexes: vec![],
            }],
            identifier_field_ids: vec![1],
        };
        manager
            .update_schema(vec![evolved_schema], 2, Some(15))
            .await?;

        let new_spec = crate::core::manifest::PartitionSpec {
            spec_id: 1,
            ..Default::default()
        };
        manager.update_partition_spec(new_spec).await?;

        let (latest, latest_ver) = manager.load_latest_direct().await?;
        assert_eq!(latest_ver, 4);
        assert_eq!(latest.format_version, 3);
        assert_eq!(latest.default_sort_order_id, 7);
        assert_eq!(latest.sort_orders.len(), 1);
        assert_eq!(latest.last_column_id, 15);
        assert_eq!(latest.table_indexes.len(), 1);
        assert_eq!(
            latest.properties.get("custom.key").map(String::as_str),
            Some("custom.val")
        );
        assert!(
            latest
                .properties
                .get("benodb.committed_wal_tx")
                .is_some_and(|s| s.contains(&tx.to_string()))
        );
        assert_eq!(latest.partition_specs.len(), 2);
        assert_eq!(latest.default_spec_id, 1);

        Ok(())
    }

    #[tokio::test]
    async fn test_vacuum_skips_version_gaps_and_relativizes_delete_paths() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store.clone(), "", "memory:///vac_gap");

        let mut del_entry = ManifestEntry {
            file_path: "memory:///vac_gap/data_v4.parquet".to_string(),
            file_size_bytes: 64,
            ..Default::default()
        };
        del_entry
            .delete_files
            .push(crate::core::manifest::DeleteFile {
                file_path: "memory:///vac_gap/del_v4.parquet".to_string(),
                content: crate::core::manifest::DeleteContent::Position,
                file_size_bytes: 16,
                record_count: 1,
                partition_values: HashMap::new(),
                sequence_number: None,
            });

        let mut active = HashSet::new();
        let dummy_m = Manifest::default();
        manager.collect_referenced_files(&dummy_m, std::slice::from_ref(&del_entry), &mut active);
        assert!(active.contains("data_v4.parquet"));
        assert!(active.contains("del_v4.parquet"));

        // Create manifests v1, v2, v4 leaving v3 absent (version gap).
        for ver in [1u64, 2, 4] {
            let mut m = Manifest::new(ver, vec![del_entry.clone()], None);
            m.timestamp_ms = 1_000_000 + ver as i64;
            let path = manager.manifest_path(&format!("v{}.json", ver));
            store.put(&path, serde_json::to_vec(&m)?.into()).await?;
        }
        manager.invalidate_caches().await;

        let deleted = manager.vacuum(2).await?;
        assert_eq!(
            deleted, 2,
            "v1 and v2 manifests should be deleted while skipping gap v3"
        );
        assert!(store.head(&manager.manifest_path("v4.json")).await.is_ok());
        assert!(store.head(&manager.manifest_path("v2.json")).await.is_err());

        // Write corrupt v3 inside retention window -> vacuum must still fail closed.
        store
            .put(
                &manager.manifest_path("v3.json"),
                b"{corrupt".to_vec().into(),
            )
            .await?;
        manager.invalidate_caches().await;
        let err = manager.vacuum(2).await.unwrap_err();
        assert!(err.to_string().contains("Vacuum aborted"));

        Ok(())
    }

    /// Writes every `put_opts` through to the inner store and then reports
    /// `AlreadyExists` anyway, modelling a proxy that published the request
    /// and returned an error to the client.
    #[derive(Debug)]
    struct PutLandsThenErrorsStore {
        inner: InMemory,
    }

    impl std::fmt::Display for PutLandsThenErrorsStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "put-lands-then-errors")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for PutLandsThenErrorsStore {
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await?;
            // Only the version publication is ambiguous: the manifest Avro
            // artifacts are written with plain puts and must succeed.
            let name = location.filename().unwrap_or("");
            let digits = name
                .strip_prefix('v')
                .and_then(|s| s.strip_suffix(".json"))
                .unwrap_or("");
            let is_version_put = !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit());
            if is_version_put {
                Err(object_store::Error::AlreadyExists {
                    path: location.to_string(),
                    source: Box::new(std::io::Error::other("injected ambiguous ack")),
                })
            } else {
                Ok(object_store::PutResult {
                    e_tag: None,
                    version: None,
                })
            }
        }
        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }
        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
    }

    /// A caller retrying a whole operation with the same durable commit id
    /// converges instead of publishing the transaction twice.
    #[tokio::test]
    async fn commit_id_makes_a_retry_idempotent_across_invocations() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store, "", "memory:///commit_id_retry");

        let entry = ManifestEntry {
            file_path: "data.parquet".to_string(),
            file_size_bytes: 100,
            ..Default::default()
        };
        let commit_id = uuid::Uuid::new_v4();
        let metadata = CommitMetadata {
            commit_id: Some(commit_id),
            ..Default::default()
        };

        let first = manager
            .commit(std::slice::from_ref(&entry), &[], metadata.clone())
            .await?;
        assert_eq!(first.version, 1);
        let receipt = first
            .properties
            .get(crate::core::manifest::COMMIT_IDS_KEY)
            .cloned()
            .unwrap_or_default();
        assert!(
            receipt.contains(&commit_id.to_string()),
            "the committed version must record the commit's durable identity"
        );
        assert!(
            receipt.contains(&format!("{commit_id}:")),
            "the receipt must bind the commit id to its payload digest"
        );

        let retry = manager
            .commit(std::slice::from_ref(&entry), &[], metadata)
            .await?;
        assert_eq!(
            retry.version, 1,
            "the retry must converge on the landed version, not publish a second one"
        );
        let (_, head_ver) = manager.load_latest_direct().await?;
        assert_eq!(head_ver, 1, "no duplicate version may appear");
        Ok(())
    }

    /// An ambiguous ack of a transaction that both adds and removes files is
    /// recognized by its durable identity.
    ///
    /// The previous file-path/count heuristic required the landed entry count
    /// to equal base + additions, which a transaction containing removals
    /// never satisfies; the retry then re-applied the whole transaction.
    #[tokio::test]
    async fn ambiguous_ack_with_additions_and_removals_is_recognized() -> Result<()> {
        let store = Arc::new(PutLandsThenErrorsStore {
            inner: InMemory::new(),
        });
        let manager = ManifestManager::new(store, "", "memory:///ambiguous_ack");

        let a = ManifestEntry {
            file_path: "a.parquet".to_string(),
            file_size_bytes: 10,
            ..Default::default()
        };
        let b = ManifestEntry {
            file_path: "b.parquet".to_string(),
            file_size_bytes: 20,
            ..Default::default()
        };
        // The seeding commit also lands and then reports AlreadyExists; the
        // identity check recognizes it the same way.
        manager
            .commit(&[a, b.clone()], &[], CommitMetadata::default())
            .await?;

        let c = ManifestEntry {
            file_path: "c.parquet".to_string(),
            file_size_bytes: 30,
            ..Default::default()
        };
        let landed = manager
            .commit(
                &[c],
                std::slice::from_ref(&b.file_path),
                CommitMetadata::default(),
            )
            .await?;

        assert_eq!(landed.version, 2);
        let entries = manager.load_all_entries(&landed).await?;
        let paths: HashSet<String> = entries.iter().map(|e| e.file_path.clone()).collect();
        assert!(paths.contains("c.parquet"), "the addition must have landed");
        assert!(
            !paths.contains("b.parquet"),
            "the removal must be part of the recognized transaction"
        );
        assert!(
            paths.contains("a.parquet"),
            "the untouched file must survive"
        );
        Ok(())
    }

    /// Reusing a durable commit id for a different transaction is an explicit
    /// idempotency-key conflict, not a silent success.
    #[tokio::test]
    async fn commit_id_reuse_with_a_different_payload_conflicts() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store, "", "memory:///commit_id_conflict");

        let entry_a = ManifestEntry {
            file_path: "a.parquet".to_string(),
            file_size_bytes: 10,
            ..Default::default()
        };
        let entry_b = ManifestEntry {
            file_path: "b.parquet".to_string(),
            file_size_bytes: 20,
            ..Default::default()
        };
        let commit_id = uuid::Uuid::new_v4();
        manager
            .commit(
                std::slice::from_ref(&entry_a),
                &[],
                CommitMetadata {
                    commit_id: Some(commit_id),
                    ..Default::default()
                },
            )
            .await?;

        // Same durable identity, different payload: the receipt binds the id
        // to the first transaction's digest, so this must be rejected instead
        // of being treated as already committed.
        let err = manager
            .commit(
                std::slice::from_ref(&entry_b),
                &[],
                CommitMetadata {
                    commit_id: Some(commit_id),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Idempotency-key conflict"),
            "unexpected error: {msg}"
        );

        // The head must be untouched by the conflicting call.
        let (_, head_ver) = manager.load_latest_direct().await?;
        assert_eq!(head_ver, 1);
        Ok(())
    }

    /// Reusing a durable commit id with different schema contents conflicts:
    /// the digest covers the complete schema structures, not just their ids.
    #[tokio::test]
    async fn commit_id_reuse_with_different_schema_contents_conflicts() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store, "", "memory:///commit_id_schema_conflict");

        let field = |name: &str| crate::core::manifest::SchemaField {
            id: 1,
            name: name.to_string(),
            type_str: "int".to_string(),
            required: true,
            fields: vec![],
            initial_default: None,
            write_default: None,
            indexes: vec![],
        };
        let schema_a = crate::core::manifest::Schema {
            schema_id: 2,
            fields: vec![field("a")],
            identifier_field_ids: vec![],
        };
        let schema_b = crate::core::manifest::Schema {
            schema_id: 2,
            fields: vec![field("b")],
            identifier_field_ids: vec![],
        };
        let commit_id = uuid::Uuid::new_v4();
        manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    commit_id: Some(commit_id),
                    updated_schemas: Some(vec![schema_a]),
                    ..Default::default()
                },
            )
            .await?;

        // Same id, same schema id, different schema definition: the receipt's
        // digest covers the structure, so this is a conflict.
        let err = manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    commit_id: Some(commit_id),
                    updated_schemas: Some(vec![schema_b]),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("Idempotency-key conflict"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    /// A referenced receipt archive that cannot be read fails the retry
    /// closed: an unavailable receipt is not proof that the transaction never
    /// committed.
    #[tokio::test]
    async fn missing_receipt_archive_fails_closed() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store.clone(), "", "memory:///receipt_archive_missing");

        let commit_id = uuid::Uuid::new_v4();
        manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    commit_id: Some(commit_id),
                    ..Default::default()
                },
            )
            .await?;

        // Roll the receipt window so the id lands in an archive.
        for _ in 0..(crate::core::manifest::MAX_TRACKED_COMMIT_IDS
            + crate::core::manifest::COMMIT_ID_ARCHIVE_BATCH)
        {
            manager.commit(&[], &[], CommitMetadata::default()).await?;
        }

        // Delete the archive the head references: the receipt's existence is
        // unknown, so the retry must fail instead of re-applying.
        let (head, _) = manager.load_latest_direct().await?;
        let archive = head
            .properties
            .get(crate::core::manifest::COMMIT_ID_ARCHIVE_KEY)
            .cloned()
            .expect("the head must reference a receipt archive after rollover");
        store
            .delete(&manager.manifest_dir.clone().join(archive.as_str()))
            .await?;

        let err = manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    commit_id: Some(commit_id),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("commit-id archive"),
            "the retry must fail closed on an unreadable receipt archive: {err}"
        );
        Ok(())
    }

    /// Rejects the first `put_opts` to a matching filename with
    /// `AlreadyExists` without landing it, then delegates.
    #[derive(Debug)]
    struct RejectOnceStore {
        inner: InMemory,
        reject_suffix: &'static str,
        armed: std::sync::atomic::AtomicBool,
    }

    impl std::fmt::Display for RejectOnceStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "reject-once")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for RejectOnceStore {
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            if location.as_ref().ends_with(self.reject_suffix)
                && self.armed.swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                return Err(object_store::Error::AlreadyExists {
                    path: location.to_string(),
                    source: Box::new(std::io::Error::other("injected conflict")),
                });
            }
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }
        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
    }

    /// A truncate that loses the publication race still empties the table:
    /// the clear is recomputed against the head the winning attempt reads,
    /// not the snapshot the caller read, so a concurrent commit that landed
    /// in between is emptied too.
    #[tokio::test]
    async fn truncate_recomputed_against_the_head_on_retry() -> Result<()> {
        let store = Arc::new(RejectOnceStore {
            inner: InMemory::new(),
            reject_suffix: "v3.json",
            armed: std::sync::atomic::AtomicBool::new(true),
        });
        let manager = ManifestManager::new(store, "", "memory:///truncate_recompute");

        let f1 = ManifestEntry {
            file_path: "f1.parquet".to_string(),
            file_size_bytes: 10,
            ..Default::default()
        };
        manager
            .commit(std::slice::from_ref(&f1), &[], CommitMetadata::default())
            .await?;

        // A concurrent writer commits F2 after the truncate caller read.
        let f2 = ManifestEntry {
            file_path: "f2.parquet".to_string(),
            file_size_bytes: 20,
            ..Default::default()
        };
        manager
            .commit(std::slice::from_ref(&f2), &[], CommitMetadata::default())
            .await?;

        // The truncate's first publication attempt is rejected; the retry
        // must clear the head it reads then — F1 and F2 both.
        let landed = manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    truncate_table: true,
                    ..Default::default()
                },
            )
            .await?;
        assert_eq!(landed.version, 3);
        let entries = manager.load_all_entries(&landed).await?;
        assert!(
            entries.is_empty(),
            "the truncate must empty the head it read, including the concurrent commit"
        );
        assert_eq!(
            crate::core::manifest::table_epoch(&landed)?,
            1,
            "the truncate advances the epoch in the same version"
        );
        Ok(())
    }

    /// The manifest-visible fencing epoch closes the publication TOCTOU: a
    /// writer whose namespace was fenced at a higher epoch cannot publish,
    /// because the check reads the same head the version is published
    /// against and a losing race retries against the newer head.
    #[tokio::test]
    async fn publication_fence_rejects_a_fenced_writer() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store, "", "memory:///publication_fence");

        // Writer A (namespace "inst-a", lease epoch 1) commits; its identity
        // is stamped into the published version.
        manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    wal_fence: Some(("inst-a".to_string(), 1)),
                    ..Default::default()
                },
            )
            .await?;

        // The lease is taken over and the takeover is published at epoch 2.
        manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    advance_wal_fences: vec![("inst-a".to_string(), 2)],
                    ..Default::default()
                },
            )
            .await?;

        // A resumes and tries to publish at its old epoch: refused.
        let err = manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    wal_fence: Some(("inst-a".to_string(), 1)),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("was fenced"),
            "unexpected error: {err}"
        );

        // The new owner at epoch 2 publishes fine, and the head records it.
        let landed = manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    wal_fence: Some(("inst-a".to_string(), 2)),
                    ..Default::default()
                },
            )
            .await?;
        let fences = crate::core::manifest::wal_fences(&landed)?;
        assert_eq!(fences.get("inst-a"), Some(&2));
        Ok(())
    }

    /// A truncate empties the delete-file metadata too: delete files
    /// reference removed data, so the resulting snapshot carries none.
    #[tokio::test]
    async fn truncate_clears_delete_file_metadata() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store, "", "memory:///truncate_deletes");

        let mut entry = ManifestEntry {
            file_path: "data.parquet".to_string(),
            file_size_bytes: 10,
            ..Default::default()
        };
        entry.delete_files.push(crate::core::manifest::DeleteFile {
            file_path: "del.parquet".to_string(),
            content: crate::core::manifest::DeleteContent::Position,
            file_size_bytes: 16,
            record_count: 1,
            partition_values: HashMap::new(),
            sequence_number: None,
        });
        manager
            .commit(std::slice::from_ref(&entry), &[], CommitMetadata::default())
            .await?;

        let landed = manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    truncate_table: true,
                    ..Default::default()
                },
            )
            .await?;
        assert!(
            landed.delete_files.is_empty(),
            "a truncated table carries no delete files"
        );
        Ok(())
    }

    /// An archive chain longer than the walk bound fails closed instead of
    /// reporting the receipt as absent.
    #[tokio::test]
    async fn archive_chain_beyond_maximum_depth_fails_closed() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store.clone(), "", "memory:///archive_depth");

        // Build a manifest whose archive chain is longer than the walk bound.
        let depth = crate::core::manifest::MAX_WAL_TX_ARCHIVE_DEPTH + 1;
        let mut prev = None;
        for i in (1..=depth).rev() {
            let archive = super::WalTxArchive {
                prev,
                tx_ids: Vec::new(),
                depth: (depth - i + 1) as u32,
            };
            let name = format!("arch_{i}.json");
            store
                .put(
                    &manager.manifest_dir.clone().join(name.as_str()),
                    serde_json::to_vec(&archive)?.into(),
                )
                .await?;
            prev = Some(name);
        }
        let mut manifest = crate::core::manifest::Manifest::new(1, Vec::new(), None);
        manifest.properties.insert(
            crate::core::manifest::COMMIT_ID_ARCHIVE_KEY.to_string(),
            prev.unwrap(),
        );
        let path = manager.manifest_dir.clone().join("v1.json");
        store
            .put(&path, serde_json::to_vec(&manifest)?.into())
            .await?;
        manager.invalidate_latest_version_cache().await;

        let err = manager
            .commit(
                &[],
                &[],
                CommitMetadata {
                    commit_id: Some(uuid::Uuid::new_v4()),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("maximum depth"),
            "the retry must fail closed on an over-deep archive chain: {err}"
        );
        Ok(())
    }

    #[test]
    fn corrupt_table_epoch_fails_closed() {
        let manifest = crate::core::manifest::Manifest::default();
        assert_eq!(
            crate::core::manifest::table_epoch(&manifest).unwrap(),
            0,
            "an absent epoch means the table was never truncated"
        );
        let mut corrupt = crate::core::manifest::Manifest::default();
        corrupt.properties.insert(
            crate::core::manifest::TABLE_EPOCH_KEY.to_string(),
            "not-a-number".to_string(),
        );
        assert!(
            crate::core::manifest::table_epoch(&corrupt).is_err(),
            "a malformed epoch is corruption of fencing metadata, not epoch zero"
        );
    }

    /// A commit receipt survives archive rollover and still resolves.
    #[tokio::test]
    async fn commit_receipt_survives_archive_rollover() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let manager = ManifestManager::new(store, "", "memory:///commit_receipt_archive");

        let commit_id = uuid::Uuid::new_v4();
        let metadata = CommitMetadata {
            commit_id: Some(commit_id),
            ..Default::default()
        };
        manager.commit(&[], &[], metadata.clone()).await?;

        // Push enough commits to roll the inline receipt window.
        for _ in 0..(crate::core::manifest::MAX_TRACKED_COMMIT_IDS
            + crate::core::manifest::COMMIT_ID_ARCHIVE_BATCH)
        {
            manager.commit(&[], &[], CommitMetadata::default()).await?;
        }

        // The retried transaction is far outside the inline window; the
        // archive chain must still resolve its receipt and converge.
        let retry = manager.commit(&[], &[], metadata).await?;
        assert!(
            retry
                .properties
                .contains_key(crate::core::manifest::COMMIT_IDS_KEY),
            "the converged head must carry a receipt window"
        );
        Ok(())
    }

    #[tokio::test]
    async fn commit_supersedes_prior_dv_for_same_data_file() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let root = "memory:///dv_supersede";
        let manager = ManifestManager::new(store, "", root);

        let dv = |name: &str| crate::core::manifest::DeleteFile {
            file_path: format!("{root}/{name}"),
            content: crate::core::manifest::DeleteContent::DeletionVector {
                puffin_file_path: format!("{root}/{name}"),
                referenced_data_file: Some(format!("{root}/seg_1.parquet")),
                content_offset: 0,
                content_size_in_bytes: 10,
            },
            file_size_bytes: 10,
            record_count: 1,
            partition_values: HashMap::new(),
            sequence_number: None,
        };

        let mut e1 = ManifestEntry {
            file_path: format!("{root}/seg_1.parquet"),
            file_size_bytes: 100,
            record_count: 5,
            ..Default::default()
        };
        e1.delete_files.push(dv("del-dv-1.puffin"));
        manager
            .commit(std::slice::from_ref(&e1), &[], CommitMetadata::default())
            .await?;

        let mut e2 = e1.clone();
        e2.delete_files = vec![dv("del-dv-2.puffin")];
        let landed = manager
            .commit(std::slice::from_ref(&e2), &[], CommitMetadata::default())
            .await?;
        assert_eq!(landed.delete_files.len(), 1);
        assert_eq!(
            landed.delete_files[0].file_path,
            format!("{root}/del-dv-2.puffin")
        );
        Ok(())
    }
}
