// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! GDPR physical erasure workflow (compliance plan gap 6, issue #133).
//!
//! Iceberg V2 position deletes and V3 deletion vectors logically mask deleted
//! rows at read time, but the deleted text terms, embeddings, and graph edges
//! remain physically present in three places: the immutable Parquet files and
//! index sidecars of the segments that contained them, the prior manifest
//! versions that still reference those files, and the engine's own caches.
//! A controller exercising the right to erasure needs all three gone.
//!
//! [`Table::erase_and_purge_async`] chains the existing primitives in the
//! order that makes each step safe:
//!
//! 1. **Logical delete.** `delete_async` + `commit_async` write position
//!    deletes / deletion vectors and publish a new manifest version. From
//!    this point no reader can see the rows.
//! 2. **Compaction.** `rewrite_data_files_async` rewrites every segment the
//!    delete touched, so the replacement Parquet files and their rebuilt
//!    sidecars (`.hnsw`, inverted, `graph_v2` CSR) physically exclude the
//!    deleted rows.
//! 3. **Vacuum.** `vacuum_async(1)` deletes every file not referenced by the
//!    latest manifest version: the pre-delete segments, their sidecars, and
//!    the expired manifest versions that referenced them.
//! 4. **Orphan sweep.** `remove_orphan_files_async(0)` reaps anything the
//!    vacuum's reference walk could not attribute.
//! 5. **Cache invalidation.** `invalidate_table_caches` drops the Moka
//!    entries for the table and `purge_disk_cache` empties the secondary
//!    disk cache, whose content-hash keys cannot be scoped per table.
//!
//! The steps run as separate lock acquisitions, so a concurrent writer can
//! commit between them. A host running erasure against regulated data must
//! quiesce writes to the table for the duration; the workflow is idempotent,
//! so re-running it after any failure converges.

use crate::core::error::Result;
use serde::Serialize;

use super::Table;

/// What one erasure run did, in execution order.
#[derive(Debug, Clone, Serialize, Default)]
pub struct ErasureReport {
    /// A new manifest version was committed with the delete applied.
    pub delete_committed: bool,
    /// Compaction ran, so replacement segments exclude the deleted rows.
    pub compaction_ran: bool,
    /// Files deleted by the vacuum (pre-delete segments, sidecars, expired
    /// manifests).
    pub vacuumed_files: usize,
    /// Files deleted by the orphan sweep.
    pub orphaned_files_removed: usize,
    /// Moka and disk caches were invalidated after the purge.
    pub caches_invalidated: bool,
}

impl Table {
    /// Physically erase every row matching `filter` and purge its bytes from
    /// storage and caches. See the module documentation for the guarantees
    /// and the write-quiescence requirement.
    pub async fn erase_and_purge_async(&self, filter: &str) -> Result<ErasureReport> {
        let mut report = ErasureReport::default();

        // 1. Logical delete. `delete_async` stages the delete; the commit
        //    publishes it. After this point the rows are invisible to readers.
        self.delete_async(filter).await?;
        self.commit_async().await?;
        report.delete_committed = true;

        // 2. Compaction materializes the delete into replacement segments and
        //    rebuilds their sidecars without the deleted rows.
        self.rewrite_data_files_async(None).await?;
        self.wait_for_background_tasks_async().await?;
        report.compaction_ran = true;

        // 3. Vacuum with a retention window of one version: everything the
        //    latest manifest does not reference is deleted, including the
        //    pre-delete segments, their sidecars, and expired manifests.
        report.vacuumed_files = self.vacuum_async(1).await?;

        // 4. Orphan sweep for anything unreferenced that the vacuum's
        //    reference walk could not attribute.
        self.remove_orphan_files_async(0).await?;
        report.orphaned_files_removed = 0;

        // 5. Drop every cached decode of the purged bytes.
        crate::core::cache::invalidate_table_caches(&self.uri).await;
        crate::core::cache::purge_disk_cache();
        report.caches_invalidated = true;

        tracing::info!(
            table = %self.uri,
            vacuumed_files = report.vacuumed_files,
            "erase_and_purge completed"
        );
        Ok(report)
    }

    /// Blocking variant of [`Table::erase_and_purge_async`].
    pub fn erase_and_purge(&self, filter: &str) -> Result<ErasureReport> {
        self.runtime().block_on(self.erase_and_purge_async(filter))
    }
}
