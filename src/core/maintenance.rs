// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use crate::core::manifest::ManifestManager;
use crate::core::storage::create_object_store;
use anyhow::Result;
use futures::StreamExt;
use object_store::ObjectStore;
use object_store::ObjectStoreExt as _;
use object_store::path::Path;
use std::collections::HashSet;
use std::sync::Arc;

pub struct Maintenance {
    store: Arc<dyn ObjectStore>,
    manifest_manager: ManifestManager,
}

impl Maintenance {
    pub fn new(uri: &str) -> Result<Self> {
        let store = create_object_store(uri)?;
        // Base path logic matching Compactor (`create_object_store` already wraps remote URIs in PrefixStore)
        let manifest_manager = ManifestManager::new(store.clone(), "", uri);

        Ok(Self {
            store,
            manifest_manager,
        })
    }

    /// Iceberg-compatible command: expire_snapshots
    /// Removes old manifest versions and deletes data files that are ONLY reachable from expired snapshots.
    pub async fn expire_snapshots(&self, retain_last: usize) -> Result<()> {
        let lock_path = self.manifest_manager.manifest_path("commit.lock");
        let lock = crate::core::lock::FileBasedLock::new(self.store.clone(), lock_path, 60);
        let _dist_guard = lock.acquire().await?;

        let history = self.manifest_manager.walk_history().await?;

        if history.len() <= retain_last {
            tracing::debug!(
                "History length ({}) <= retain_last ({}). No action.",
                history.len(),
                retain_last
            );
            return Ok(());
        }

        // 1. Identify Valid vs Expired
        let (retained, expired) = history.split_at(retain_last); // history is [Latest, ..., Oldest]

        tracing::info!(
            "Expiring {} snapshots. Retaining latest {}.",
            expired.len(),
            retained.len()
        );

        // 2. Collect Valid Files (All files referenced in Retained Manifests)
        let mut valid_files = HashSet::new();
        for m in retained {
            // Load all entries including those in manifest lists
            let all_entries = self.manifest_manager.load_all_entries(m).await?;
            self.manifest_manager
                .collect_referenced_files(m, &all_entries, &mut valid_files);
            if let Some(ref mlp) = m.manifest_list_path {
                valid_files.insert(self.manifest_manager.relativize_path(mlp));
            }
        }

        // 3. Collect Candidates (All files referenced in Expired Manifests)
        let mut candidate_files = HashSet::new();
        for m in expired {
            // Load all entries including those in manifest lists
            let all_entries = self.manifest_manager.load_all_entries(m).await?;
            self.manifest_manager
                .collect_referenced_files(m, &all_entries, &mut candidate_files);
            if let Some(ref mlp) = m.manifest_list_path {
                candidate_files.insert(self.manifest_manager.relativize_path(mlp));
            }
        }

        // Re-check latest durable manifest before deleting anything in case an OCC writer
        // committed after `walk_history()`.
        let (latest_m, latest_ver) = self.manifest_manager.load_latest_direct().await?;
        if latest_ver > 0 {
            let latest_entries = self.manifest_manager.load_all_entries(&latest_m).await?;
            self.manifest_manager.collect_referenced_files(
                &latest_m,
                &latest_entries,
                &mut valid_files,
            );
            if let Some(ref mlp) = latest_m.manifest_list_path {
                valid_files.insert(self.manifest_manager.relativize_path(mlp));
            }
        }

        // 4. Calculate Difference
        // Delete = Candidate - Valid
        let mut to_delete = Vec::new();
        for cand in candidate_files {
            if !valid_files.contains(&cand) {
                to_delete.push(cand);
            }
        }

        tracing::info!("Found {} files to expire/delete.", to_delete.len());

        // 5. Delete Data Files
        // We have exact paths now!
        let mut deletions = 0;
        for path_str in to_delete {
            let p = Path::from(path_str.as_str());
            // Ensure it's not root matching something weird
            // Ignore errors (file might be already gone)
            match self.store.delete(&p).await {
                Err(e) => {
                    tracing::warn!("Failed to delete expired file {}: {}", path_str, e);
                }
                _ => {
                    crate::core::cache::invalidate_file_caches(
                        self.manifest_manager.root_uri(),
                        &path_str,
                    )
                    .await;
                    deletions += 1;
                    tracing::debug!("Deleted: {}", path_str);
                }
            }
        }

        tracing::info!("Expired {} data/index files.", deletions);

        // 6. Delete Expired Manifest Files
        let mut manifest_deletions = 0;
        for m in expired {
            let filename = format!("v{}.json", m.version);
            let manifest_path = self.manifest_manager.manifest_path(&filename);
            match self.store.delete(&manifest_path).await {
                Err(e) => {
                    tracing::warn!("Failed to delete expired manifest v{}: {}", m.version, e);
                }
                _ => {
                    manifest_deletions += 1;
                    tracing::debug!("Deleted expired manifest: v{}.json", m.version);
                }
            }
        }
        if manifest_deletions > 0 {
            self.manifest_manager.invalidate_caches().await;
        }
        tracing::info!("Expired {} manifest files.", manifest_deletions);

        Ok(())
    }

    /// Iceberg-compatible command: remove_orphan_files
    /// Scans storage and deletes files not referenced by ANY valid manifest (Active + History).
    /// Used to clean up failed writes (partial uploads).
    pub async fn remove_orphan_files(&self, older_than_ms: i64) -> Result<()> {
        let lock_path = self.manifest_manager.manifest_path("commit.lock");
        let lock = crate::core::lock::FileBasedLock::new(self.store.clone(), lock_path, 60);
        let _dist_guard = lock.acquire().await?;

        let history = self.manifest_manager.walk_history().await?;

        // 1. Collect Global Valid Set
        let mut all_valid_files = HashSet::new();
        for m in history {
            // Load all entries including those in manifest lists.
            // `collect_referenced_files` also retains table-level index artifacts
            // (and shard files) referenced from `m.table_indexes`, not just segment entries.
            let all_entries = self.manifest_manager.load_all_entries(&m).await?;
            self.manifest_manager
                .collect_referenced_files(&m, &all_entries, &mut all_valid_files);
        }

        tracing::debug!("Valid files in history: {}", all_valid_files.len());

        // 2. Scan All Files
        let list_path = Path::from("/");
        let mut stream = self.store.list(Some(&list_path));
        let now = chrono::Utc::now().timestamp_millis();

        let mut deletions = 0;

        while let Some(meta) = stream.next().await {
            let meta = meta?;
            let path_str = meta.location.to_string();

            // Skip manifest, staging, WAL, table-metadata and commit-group
            // directories, the policy file, and locks. `metadata/` (the Iceberg
            // `v{N}.metadata.json` files + version-hint) is not in the valid
            // set built from entries, so it must be excluded explicitly or
            // orphan removal would delete the live table metadata.
            let rel = path_str.trim_start_matches('/');
            if rel.contains("_manifest/")
                || rel.contains("_staging/")
                || rel.contains("_wal/")
                || rel.contains("commit.lock")
                || rel.starts_with("metadata/")
                || rel.starts_with("_commit_groups/")
                || rel == ".benodb-policy.json"
            {
                continue;
            }

            // Exact match check
            if !all_valid_files.contains(&path_str) {
                // Orphan candidate. Check age.
                let age = now - meta.last_modified.timestamp_millis();
                if age > older_than_ms {
                    tracing::info!("Found Orphan: {} (Age: {}ms)", path_str, age);
                    match self.store.delete(&meta.location).await {
                        Err(e) => {
                            tracing::warn!("Failed to delete orphan file {}: {}", path_str, e);
                        }
                        _ => {
                            deletions += 1;
                        }
                    }
                }
            }
        }

        tracing::info!("Removed {} orphan files.", deletions);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SegmentConfig;
    use crate::core::manifest::ManifestEntry;
    use crate::core::segment::HybridSegmentWriter;

    // Helper to create a dummy segment
    async fn create_dummy_segment(path: &str, id: &str) -> Result<ManifestEntry> {
        let config = SegmentConfig::new(path, id);
        let _writer = HybridSegmentWriter::new(config);

        let fpath = format!("{}/{}.parquet", path, id);
        std::fs::write(&fpath, b"dummy content")?;

        // Return matching entry
        Ok(ManifestEntry {
            file_path: format!("{}.parquet", id),
            file_size_bytes: 13,
            ..Default::default()
        })
    }

    #[tokio::test]
    async fn test_maintenance_flow() -> Result<()> {
        let temp_dir = std::env::temp_dir().join(format!("test_maint_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir)?;
        let uri = format!("file://{}", temp_dir.to_str().unwrap());

        // Clear caches to ensure clean test state
        crate::core::cache::LATEST_VERSION_CACHE.invalidate_all();
        crate::core::cache::MANIFEST_CACHE.invalidate_all();

        let maintenance = Maintenance::new(&uri)?;
        let manager = &maintenance.manifest_manager;

        // 1. Create Segments A, B, C
        let entry_a = create_dummy_segment(temp_dir.to_str().unwrap(), "seg_a").await?;
        let entry_b = create_dummy_segment(temp_dir.to_str().unwrap(), "seg_b").await?;
        let entry_c = create_dummy_segment(temp_dir.to_str().unwrap(), "seg_c").await?;

        // 2. Commit Manifests
        // v1: [A, B]
        manager
            .commit(
                &[entry_a.clone(), entry_b.clone()],
                &[],
                crate::core::manifest::CommitMetadata::default(),
            )
            .await?;
        // v2: [C, B] (A is dropped)
        // Remove path for A
        manager
            .commit(
                std::slice::from_ref(&entry_c),
                std::slice::from_ref(&entry_a.file_path),
                crate::core::manifest::CommitMetadata::default(),
            )
            .await?;

        // 3. Expire Snapshots
        // Retain 1 (Only v2). v1 is expired.
        maintenance.expire_snapshots(1).await?;

        // Verify A gone, B, C exist
        let entries: Vec<_> = std::fs::read_dir(&temp_dir)?
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert!(
            !entries.contains(&"seg_a.parquet".to_string()),
            "seg_a should be deleted"
        );
        assert!(
            entries.contains(&"seg_b.parquet".to_string()),
            "seg_b should exist"
        );
        assert!(
            entries.contains(&"seg_c.parquet".to_string()),
            "seg_c should exist"
        );

        // Cleanup
        let cache_key = format!("{}/{}", uri, "");
        crate::core::cache::LATEST_VERSION_CACHE
            .invalidate(&cache_key)
            .await;
        std::fs::remove_dir_all(&temp_dir)?;
        Ok(())
    }

    #[tokio::test]
    async fn test_orphan_cleanup_preserves_delete_files() -> Result<()> {
        let temp_dir =
            std::env::temp_dir().join(format!("test_orphan_del_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir)?;
        let uri = format!("file://{}", temp_dir.to_str().unwrap());

        crate::core::cache::LATEST_VERSION_CACHE.invalidate_all();
        crate::core::cache::MANIFEST_CACHE.invalidate_all();

        let maintenance = Maintenance::new(&uri)?;
        let manager = &maintenance.manifest_manager;

        // 1. Write physical data file, delete file, and true orphan file
        let data_path = temp_dir.join("data_01.parquet");
        let delete_path = temp_dir.join("pos_delete_01.parquet");
        let orphan_path = temp_dir.join("orphan_01.parquet");

        std::fs::write(&data_path, b"data content")?;
        std::fs::write(&delete_path, b"delete content")?;
        std::fs::write(&orphan_path, b"orphan content")?;

        // 2. Commit manifest referencing data_01.parquet and pos_delete_01.parquet
        let del_file = crate::core::manifest::DeleteFile {
            file_path: "pos_delete_01.parquet".to_string(),
            content: crate::core::manifest::DeleteContent::Position,
            file_size_bytes: 14,
            record_count: 1,
            partition_values: Default::default(),
            sequence_number: None,
        };

        let mut entry = ManifestEntry {
            file_path: "data_01.parquet".to_string(),
            file_size_bytes: 12,
            ..Default::default()
        };
        entry.delete_files.push(del_file.clone());

        manager
            .commit(
                &[entry],
                &[],
                crate::core::manifest::CommitMetadata::default(),
            )
            .await?;

        // 3. Run remove_orphan_files with older_than_ms = -1 (treat all non-referenced as candidates)
        maintenance.remove_orphan_files(-1).await?;

        // 4. Verify data file and delete file are preserved, while orphan file is reaped
        assert!(data_path.exists(), "live data file must be preserved");
        assert!(
            delete_path.exists(),
            "live position delete file must be preserved"
        );
        assert!(!orphan_path.exists(), "true orphan file must be removed");

        std::fs::remove_dir_all(&temp_dir)?;
        Ok(())
    }

    #[tokio::test]
    async fn test_expire_snapshots_preserves_delete_files_and_table_indexes() -> Result<()> {
        let temp_dir =
            std::env::temp_dir().join(format!("test_expire_del_tidx_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(temp_dir.join("indexes"))?;
        let uri = format!("file://{}", temp_dir.to_str().unwrap());

        crate::core::cache::LATEST_VERSION_CACHE.invalidate_all();
        crate::core::cache::MANIFEST_CACHE.invalidate_all();
        crate::core::cache::MANIFEST_FULL_CACHE.invalidate_all();

        let maintenance = Maintenance::new(&uri)?;
        let manager = &maintenance.manifest_manager;

        let seg_old = create_dummy_segment(temp_dir.to_str().unwrap(), "seg_old").await?;
        let seg_new = create_dummy_segment(temp_dir.to_str().unwrap(), "seg_new").await?;
        std::fs::write(temp_dir.join("shared_pos_del.parquet"), b"del")?;
        std::fs::write(temp_dir.join("indexes/cluster_vec.puffin"), b"idx")?;

        let shared_del = crate::core::manifest::DeleteFile {
            file_path: format!("{}/shared_pos_del.parquet", uri),
            content: crate::core::manifest::DeleteContent::Position,
            file_size_bytes: 3,
            record_count: 1,
            partition_values: Default::default(),
            sequence_number: None,
        };

        let mut e1 = seg_old.clone();
        e1.delete_files.push(shared_del.clone());
        let m1 = manager
            .commit(&[e1], &[], crate::core::manifest::CommitMetadata::default())
            .await?;

        let mut m2 = m1.next_version_from(2);
        let mut e2 = seg_new.clone();
        e2.delete_files.push(shared_del.clone());
        m2.manifest_list_path = None;
        m2.entries = vec![e2];
        m2.delete_files = vec![shared_del];
        m2.table_indexes = vec![crate::core::manifest::TableIndexFile {
            format_version: 1,
            index_id: "idx_maint".to_string(),
            index_category: "vector".to_string(),
            algorithm: "cluster_hnsw".to_string(),
            column_name: "vec".to_string(),
            source_manifest_version: 2,
            source_segments: vec!["seg_new".to_string()],
            source_record_count: 1,
            index_checksum: None,
            file_path: format!("{}/indexes/cluster_vec.puffin", uri),
            shard_files: vec![format!("{}/indexes/cluster_vec.puffin", uri)],
            blob_type: None,
            cluster_count: 1,
            dim: 4,
            metric: "l2".to_string(),
            compression: "none".to_string(),
        }];
        manager.commit_manifest(m2).await?;

        maintenance.expire_snapshots(1).await?;

        assert!(
            !temp_dir.join("seg_old.parquet").exists(),
            "expired seg_old.parquet must be deleted"
        );
        assert!(
            temp_dir.join("seg_new.parquet").exists(),
            "retained seg_new.parquet must exist"
        );
        assert!(
            temp_dir.join("shared_pos_del.parquet").exists(),
            "retained delete file referenced with full URI must not be deleted"
        );
        assert!(
            temp_dir.join("indexes/cluster_vec.puffin").exists(),
            "retained table_index shard must not be deleted"
        );

        std::fs::remove_dir_all(&temp_dir)?;
        Ok(())
    }
}
