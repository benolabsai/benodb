// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! ManifestManager: coordinates loading, committing, schema evolution, and partition management.
//!
//! Submodules:
//! - `load` — loading manifests, entries, and walking history
//! - `commit` — optimistic concurrency commits, rollback, vacuum, import
//! - `schema` — schema updates, identifier fields, index specs
//! - `partition` — partition spec updates and batch partitioning

use anyhow::Result;
use futures::StreamExt;
use object_store::{ObjectStore, path::Path};
use std::collections::HashMap;
use std::sync::Arc;

use super::types::*;

// ── Submodules ───────────────────────────────────────────────────────────────
mod commit;
mod load;
mod partition;
mod schema;

// ── Public types ─────────────────────────────────────────────────────────────
#[allow(unused_imports)]
pub(crate) use commit::*;
#[allow(unused_imports)]
pub(crate) use load::*;
#[allow(unused_imports)]
pub(crate) use partition::*;
#[allow(unused_imports)]
pub(crate) use schema::*;

pub(crate) const MAX_TRACKED_WAL_TX: usize = 256;
pub(crate) const WAL_TX_ARCHIVE_BATCH: usize = 256;
pub(crate) const WAL_TX_ARCHIVE_KEY: &str = "benodb.wal_tx_archive";
pub(crate) const MAX_WAL_TX_ARCHIVE_DEPTH: usize = 256;
pub(crate) const COMMITTED_WORK_UNITS_KEY: &str = "benodb.committed_work_units";
pub(crate) const WORK_UNITS_ARCHIVE_KEY: &str = "benodb.work_units_archive";
pub(crate) const MAX_TRACKED_WORK_UNITS: usize = 512;
pub(crate) const WORK_UNITS_ARCHIVE_BATCH: usize = 256;

/// Durable transaction identity for manifest commits.
///
/// Every logical commit carries a UUID that is generated once, before the OCC
/// retry loop starts, and recorded in the committed manifest version. Retry
/// handling consults the recorded identity instead of inferring transaction
/// identity from file paths and entry counts: a transaction can add files,
/// remove files, and change metadata, and only its identity says whether the
/// complete transaction already landed.
pub(crate) const COMMIT_IDS_KEY: &str = "benodb.commit_ids";
pub(crate) const COMMIT_ID_ARCHIVE_KEY: &str = "benodb.commit_id_archive";
pub(crate) const MAX_TRACKED_COMMIT_IDS: usize = 256;
pub(crate) const COMMIT_ID_ARCHIVE_BATCH: usize = 256;

/// Logical table epoch, advanced by every full truncate.
///
/// A truncate commits the empty snapshot and the incremented epoch in one
/// manifest version. Writers stamp every buffered batch with the epoch they
/// observe and verify it against the head before publishing, so a concurrent
/// writer holding pre-truncate batches is fenced from resurrecting truncated
/// rows in the next snapshot.
pub(crate) const TABLE_EPOCH_KEY: &str = "benodb.table_epoch";

/// Per-writer-namespace fencing epochs, published in the manifest.
///
/// When a writer's lease is taken over, the claimant records the namespace's
/// new fencing epoch here. Every manifest writer validates its own epoch
/// against this map inside the OCC loop, and the published version carries
/// the validated state — so the ownership check and the publication are one
/// atomic operation per manifest version, closing the time-of-check-to-time-
/// of-use window a lease read alone leaves open.
pub(crate) const WAL_FENCES_KEY: &str = "benodb.wal_fences";

/// Read a manifest's per-namespace fencing epochs. An absent property means
/// no namespace has ever been taken over; a malformed value is corruption of
/// durable fencing metadata and fails closed.
pub(crate) fn wal_fences(manifest: &Manifest) -> Result<HashMap<String, u64>> {
    match manifest.properties.get(WAL_FENCES_KEY) {
        None => Ok(HashMap::new()),
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| anyhow::anyhow!("Manifest property '{WAL_FENCES_KEY}' is corrupt: {e}")),
    }
}

/// Read a manifest's logical table epoch. An absent property (a table that
/// was never truncated) means epoch 0; a present but malformed value is
/// corruption of durable fencing metadata and fails closed — silently reading
/// it as "never truncated" would unfence stale writes.
pub(crate) fn table_epoch(manifest: &Manifest) -> Result<u64> {
    match manifest.properties.get(TABLE_EPOCH_KEY) {
        None => Ok(0),
        Some(raw) => raw.trim().parse::<u64>().map_err(|_| {
            anyhow::anyhow!(
                "Manifest property '{TABLE_EPOCH_KEY}' holds an invalid epoch value '{raw}'"
            )
        }),
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct WalTxArchive {
    pub prev: Option<String>,
    pub tx_ids: Vec<String>,
    /// Number of archive files in the chain ending at this object (1-based).
    /// Absent on archives written before the field existed; defaults to 0 and
    /// is treated as "unknown" by the depth gauge.
    #[serde(default)]
    pub depth: u32,
}

// ── ManifestManager struct ──────────────────────────────────────────────────
#[derive(Clone)]
pub struct ManifestManager {
    pub(crate) store: Arc<dyn ObjectStore>,
    pub(crate) manifest_dir: Path,
    pub(crate) root_uri: String,
    /// When set, every `load_latest*` call resolves this version instead of
    /// the head. A pinned table handle stamps this, so a reader sees one
    /// point in time: the segment set together with the index artifacts
    /// that version carries.
    pub(crate) pinned_version: Option<u64>,
}

#[derive(Default, Clone)]
pub struct CommitMetadata {
    pub updated_schemas: Option<Vec<Schema>>,
    pub updated_schema_id: Option<i32>,
    pub updated_partition_specs: Option<Vec<PartitionSpec>>,
    pub updated_default_spec_id: Option<i32>,
    pub updated_properties: Option<HashMap<String, String>>,
    pub removed_properties: Option<Vec<String>>,
    pub updated_sort_orders: Option<Vec<SortOrder>>,
    pub updated_default_sort_order_id: Option<i32>,
    pub updated_last_column_id: Option<i32>,
    /// Iceberg table format version to set on the committed manifest. `None`
    /// preserves the current version. Used to upgrade a table to v3 (row lineage).
    pub format_version: Option<i32>,
    pub is_fast_append: bool,
    /// If true, verifies that all remove_paths still exist in the current snapshot version.
    /// Used by compaction to prevent removing files concurrently replaced or deleted.
    pub require_remove_paths_exist: bool,
    /// MVCC rebase policy: when true, a `remove_path` that no longer exists in
    /// the current snapshot is *skipped* rather than aborting the commit.
    ///
    /// This is what makes concurrent writers safe: if two compactions race on
    /// the same candidate file, the loser rebases onto the winner's snapshot
    /// and simply drops the already-removed path instead of failing hard. Only
    /// meaningful together with `require_remove_paths_exist`; when that is
    /// false, missing paths are already ignored.
    pub skip_missing_remove_paths: bool,
    /// Compaction rebase policy: when true, if *any* `remove_path` is already
    /// gone from the current snapshot, the whole commit is a no-op.
    ///
    /// This is required for compaction. A concurrent compaction that already
    /// removed one of our inputs has written its own replacement containing
    /// those rows; adding our replacement too would duplicate the data, and
    /// removing our remaining inputs without adding our replacement would lose
    /// rows. The only correct outcome is to discard this compaction entirely.
    pub discard_add_on_missing_remove: bool,
    /// Optional OCC strict-version guard: when `Some(expected)`, the commit
    /// fails with [`crate::core::error::BenoDbError::ManifestVersionMismatch`] instead of
    /// silently rebasing onto a newer version (used by V3 writers to guarantee
    /// strictly contiguous non-overlapping `_row_id` ranges).
    pub expected_version: Option<u64>,
    /// WAL transaction UUIDs to merge atomically into the manifest's
    /// `benodb.committed_wal_tx` property inside the OCC commit loop so
    /// concurrent writers never overwrite one another's idempotency markers.
    pub append_committed_wal_tx: Vec<String>,
    /// Committed WAL transaction UUIDs still present in unpruned sealed WAL
    /// segments on this writer; `commit()` retains them in
    /// `benodb.committed_wal_tx` even if total history exceeds `MAX_TRACKED_WAL_TX`.
    pub pinned_wal_tx: Vec<String>,
    /// Durable identity of this logical commit.
    ///
    /// `commit()` generates one when this is `None` and reuses it across every
    /// OCC retry of the invocation. A caller retrying a whole operation after
    /// an ambiguous object-store response MUST pass the same identifier here:
    /// a fresh identifier would let the same logical transaction publish
    /// twice. When an identifier is supplied, `commit()` also checks the
    /// durable receipt on the first attempt and converges idempotently if the
    /// transaction already landed under it.
    pub commit_id: Option<uuid::Uuid>,
    /// Optional coordinated ingest work-unit identifier (`WorkUnit::slug()`).
    /// When set, `commit()` checks `benodb.committed_work_units` (and any rolled
    /// archive) inside the OCC loop and converges idempotently if already
    /// committed, then records the unit atomically inside `v{N+1}.json`.
    pub work_unit_id: Option<String>,
    /// Semantic full-table truncate.
    ///
    /// When set, the commit clears *every* active data entry of the manifest
    /// head it reads — on every OCC retry — instead of applying a precomputed
    /// removal list. A truncate that loses the publication race to a
    /// concurrent data commit still empties that commit's files, because the
    /// clear is recomputed against the head the winning attempt reads. The
    /// table epoch is advanced in the same manifest version, fencing writers
    /// that buffered batches before the truncate.
    pub truncate_table: bool,
    /// This writer's staging-namespace identity and the fencing epoch its
    /// lease currently holds.
    ///
    /// Validated inside the OCC loop against the head's `benodb.wal_fences`
    /// map — a head that already records a higher epoch for this namespace
    /// means the lease was taken over and the writer must not publish — and
    /// stamped into the published version, making the ownership check and the
    /// publication one atomic operation per manifest version.
    pub wal_fence: Option<(String, u64)>,
    /// Fencing epochs for namespaces this writer claimed during abandoned-
    /// writer recovery, merged monotonically into the head's
    /// `benodb.wal_fences` map. Publishing these is what fences the previous
    /// owner at the manifest, not just at the lease.
    pub advance_wal_fences: Vec<(String, u64)>,
    /// Optional publication fencing validator invoked immediately before writing
    /// `v{N+1}.json` to storage. In an OCC retry loop, this validator runs on every
    /// attempt, ensuring that any lease, fencing token, or external invariant is
    /// verified at the atomic publication boundary.
    pub publication_fence:
        Option<Arc<dyn Fn() -> futures::future::BoxFuture<'static, Result<()>> + Send + Sync>>,
}

impl std::fmt::Debug for CommitMetadata {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommitMetadata")
            .field("expected_version", &self.expected_version)
            .field("format_version", &self.format_version)
            .field("is_fast_append", &self.is_fast_append)
            .field("work_unit_id", &self.work_unit_id)
            .field("has_publication_fence", &self.publication_fence.is_some())
            .finish()
    }
}

impl ManifestManager {
    pub fn new(store: Arc<dyn ObjectStore>, base_path: &str, root_uri: &str) -> Self {
        // Manifest directory is typically `_manifest/` under the table root
        let manifest_dir = if base_path.is_empty() {
            Path::from("_manifest/")
        } else {
            Path::from(format!("{}/_manifest/", base_path))
        };

        Self {
            store,
            manifest_dir,
            root_uri: root_uri.trim_end_matches('/').to_string(),
            pinned_version: None,
        }
    }

    /// Resolve `load_latest*` to a fixed version.
    ///
    /// This is the read half of time travel. The version carries each
    /// segment's `index_files` and the table's `table_indexes`, so pinning
    /// the data pins the index set that belongs to it rather than the one
    /// the head happens to point at.
    pub fn with_pinned_version(mut self, version: Option<u64>) -> Self {
        self.pinned_version = version;
        self
    }

    /// Construct a full object store path for a file within the manifest directory.
    pub fn manifest_path(&self, filename: &str) -> Path {
        self.manifest_dir.clone().join(filename)
    }

    fn get_cache_key(&self, path: &Path) -> String {
        format!("{}/{}", self.root_uri, path)
    }

    fn get_dir_cache_key(&self) -> String {
        let mut key = format!("{}/{}", self.root_uri, self.manifest_dir);
        while key.ends_with('/') {
            key.pop();
        }
        key
    }

    /// Invalidate the manifest caches for this table.
    ///
    /// Called after `DROP TABLE` deletes every object: without this, a
    /// subsequent `getTableSchema`/`getTableHandle` would still see the deleted
    /// manifest through `LATEST_VERSION_CACHE`/`MANIFEST_CACHE` (they have short
    /// TTLs, but a dropped table would look like it still exists until they
    /// expire). Mirrors the invalidation `commit()` performs.
    pub async fn invalidate_caches(&self) {
        let dir_key = self.get_dir_cache_key();
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&dir_key)
            .await;
        crate::core::cache::MANIFEST_CACHE.invalidate_all();
        crate::core::cache::MANIFEST_FULL_CACHE.invalidate_all();
    }

    /// Invalidate only the latest-version entry for this table directory.
    pub(crate) async fn invalidate_latest_version_cache(&self) {
        let dir_key = self.get_dir_cache_key();
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&dir_key)
            .await;
    }

    /// Cache `manifest` at `version` and advance `LATEST_VERSION_CACHE`
    /// monotonically so stale versions never regress newer in-process commits.
    pub(crate) async fn update_version_cache_monotonic(&self, manifest: &Manifest, version: u64) {
        let dir_key = self.get_dir_cache_key();
        if version == 0 {
            crate::core::cache::LATEST_VERSION_CACHE
                .invalidate(&dir_key)
                .await;
            return;
        }
        let filename = format!("v{}.json", version);
        let path = self.manifest_dir.clone().join(filename);
        let file_key = self.get_cache_key(&path);
        crate::core::cache::MANIFEST_CACHE
            .insert(file_key, Arc::new(manifest.clone()))
            .await;
        let current_cached = crate::core::cache::LATEST_VERSION_CACHE.get(&dir_key).await;
        if current_cached.is_none_or(|c| version >= c) {
            crate::core::cache::LATEST_VERSION_CACHE
                .insert(dir_key, version)
                .await;
        }
    }

    /// Check if any manifests exist in the directory
    pub async fn exists(&self) -> Result<bool> {
        let mut stream = self.store.list(Some(&self.manifest_dir));
        match stream.next().await {
            Some(meta) => {
                let _n = meta?.location.as_ref().len();
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Mirror the manifest's table properties into the official Iceberg
    /// metadata file (`metadata/v{N}.metadata.json`).
    ///
    /// The manifest (`_manifest/vN.json`) is this engine's source of truth, but
    /// external readers (Spark, Trino, PyIceberg, and the Iceberg REST catalog)
    /// only read `TableMetadata`. Without this mirror, `SET TBLPROPERTIES`
    /// values — including the MCP's `benodb.embedding.*` provenance — stay
    /// invisible outside the engine.
    ///
    /// Failures are returned so callers can log them, but they must not roll
    /// back the already-durable manifest commit: the next data commit re-syncs
    /// properties from the manifest in `write.rs`.
    pub(crate) async fn sync_metadata_properties(&self, manifest: &Manifest) -> Result<()> {
        use crate::core::metadata::{MetadataUpdateOutcome, TableMetadata};

        let root_uri = self.root_uri.clone();
        let manifest_clone = manifest.clone();

        let Some(latest_schema) = manifest.schemas.last().cloned() else {
            tracing::debug!("no table schema available; skipping Iceberg metadata property sync");
            return Ok(());
        };

        TableMetadata::commit_update_atomic(
            self.store.as_ref(),
            manifest.version as i32,
            move |existing| {
                let mut metadata = match existing {
                    Some(meta) => {
                        if meta.last_sequence_number > manifest_clone.version as i64 {
                            return Ok(MetadataUpdateOutcome::AlreadyCurrent(meta));
                        }
                        meta
                    }
                    None => {
                        let mut m = TableMetadata::new(
                            manifest_clone.format_version,
                            uuid::Uuid::new_v4().to_string(),
                            root_uri.clone(),
                            latest_schema.clone(),
                            manifest_clone.partition_spec.clone(),
                            manifest_clone
                                .sort_orders
                                .first()
                                .cloned()
                                .unwrap_or_default(),
                        );
                        m.current_schema_id = manifest_clone.current_schema_id;
                        m.default_spec_id = manifest_clone.default_spec_id;
                        m.default_sort_order_id = manifest_clone.default_sort_order_id;
                        m.last_column_id = manifest_clone.last_column_id;
                        m.next_row_id = if manifest_clone.format_version >= 3 {
                            Some(0)
                        } else {
                            None
                        };
                        m
                    }
                };

                metadata.properties = manifest_clone.properties.clone();
                metadata.format_version =
                    metadata.format_version.max(manifest_clone.format_version);
                metadata.last_updated_ms =
                    metadata.last_updated_ms.max(manifest_clone.timestamp_ms);
                Ok(MetadataUpdateOutcome::Updated(metadata))
            },
        )
        .await?;
        Ok(())
    }
}
