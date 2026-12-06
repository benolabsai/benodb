// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Partition specification management: updating partition specs and batch partitioning.

use anyhow::Result;

use super::super::types::*;
use super::ManifestManager;
use crate::core::storage::is_already_exists;

impl ManifestManager {
    /// Update partition specification
    pub async fn update_partition_spec(&self, new_spec: PartitionSpec) -> Result<Manifest> {
        let max_retries = 10;
        let mut attempt = 0;
        loop {
            let (current_manifest, current_ver) = if attempt == 0 {
                self.load_latest().await?
            } else {
                self.load_latest_direct().await?
            };
            let new_ver = current_ver + 1;

            let mut new_manifest = current_manifest.next_version_from(new_ver);
            if new_manifest.partition_specs.is_empty()
                && current_manifest.partition_spec.spec_id != new_spec.spec_id
            {
                new_manifest
                    .partition_specs
                    .push(current_manifest.partition_spec.clone());
            }
            new_manifest.partition_spec = new_spec.clone();
            if !new_manifest
                .partition_specs
                .iter()
                .any(|s| s.spec_id == new_spec.spec_id)
            {
                new_manifest.partition_specs.push(new_spec.clone());
            }
            new_manifest.default_spec_id = new_spec.spec_id;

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
                    tracing::info!("Committed Manifest v{} (Partition Spec Update)", new_ver);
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
                    let base_delay = 10 * (2u64.pow(attempt.min(5) as u32));
                    let jitter = rand::random::<u64>() % base_delay;
                    tokio::time::sleep(std::time::Duration::from_millis(base_delay + jitter)).await;
                    continue;
                }
                Err(e) => {
                    self.invalidate_latest_version_cache().await;
                    return Err(e.into());
                }
            }
        }
        Err(anyhow::anyhow!("Failed to commit partition spec update"))
    }
}
