// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Detached Overlay Catalog.
//!
//! A *detached overlay* accelerates an external, read-only Apache Iceberg table
//! without requiring any write permission on the upstream data lake or catalog.
//! The authoritative Parquet data stays where it is; BenoDB writes only
//! its derived overlay indexes (Puffin bundles, HNSW graphs, BM25 postings) into
//! a separate, writable storage prefix.
//!
//! The [`DetachedOverlayCatalog`] is a small JSON sidecar (`detached_catalog.json`)
//! written into the overlay prefix. It pins the upstream snapshot the overlay was
//! last synchronized against, so a background worker can detect out-of-band
//! upstream mutations (appends, compaction) and re-sync incrementally.
//!
//! Correctness is preserved by the checksum lineage contract: if the upstream
//! engine rewrites a data file, the `source_data_checksum` binding fails at read
//! time and the stale index is rejected in favour of a Parquet scan. The catalog
//! only governs *when* the overlay is refreshed, never whether a stale index may
//! be trusted.

use anyhow::{bail, Context, Result};
use chrono::Utc;
use object_store::ObjectStore;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::Table;
use crate::core::iceberg::IcebergTableMetadata;
use crate::core::manifest::ManifestManager;
use crate::core::storage::create_object_store;
use crate::core::table::builder::TableBuilder;
use object_store::ObjectStoreExt as _;

/// Filename of the detached overlay catalog sidecar, written at the root of the
/// overlay storage prefix.
pub const DETACHED_CATALOG_FILENAME: &str = "detached_catalog.json";

fn default_catalog_format() -> String {
    "iceberg".to_string()
}

fn default_catalog_format_version() -> u32 {
    1
}

/// Persistent state of a detached overlay catalog.
///
/// Records the upstream table identity and the snapshot the overlay currently
/// reflects.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DetachedOverlayCatalog {
    /// Format version of this catalog sidecar (currently 1).
    #[serde(default = "default_catalog_format_version")]
    pub format_version: u32,

    /// Upstream table format: `iceberg` (default for sidecars written before
    /// multi-format mounts), `delta`, or `hudi`.
    #[serde(default = "default_catalog_format")]
    pub format: String,

    /// Upstream table location (e.g. `s3://enterprise-data/warehouse/`).
    pub upstream_table_uri: String,

    /// Resolved upstream metadata file URI the overlay was mounted from.
    pub upstream_metadata_uri: String,

    /// Writable storage prefix holding the overlay indexes.
    pub overlay_storage_uri: String,

    /// Upstream Iceberg snapshot ID the overlay was last synchronized against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_snapshot_id: Option<i64>,

    /// Upstream Iceberg schema ID active at the last synchronization.
    #[serde(default)]
    pub upstream_schema_id: i32,

    /// Wall-clock time (ms since epoch) of the last successful synchronization.
    #[serde(default)]
    pub last_synced_at_ms: i64,

    /// Overlay manifest version produced by the last synchronization.
    #[serde(default)]
    pub last_synced_manifest_version: u64,
}

impl DetachedOverlayCatalog {
    /// The object-store path of the catalog sidecar within the overlay prefix.
    pub fn catalog_path() -> object_store::path::Path {
        object_store::path::Path::from(DETACHED_CATALOG_FILENAME)
    }

    /// Load the catalog from the overlay store, returning `None` when absent.
    pub async fn load(store: &Arc<dyn ObjectStore>) -> Result<Option<Self>> {
        let path = Self::catalog_path();
        match store.get(&path).await {
            Ok(result) => {
                let bytes = result.bytes().await?;
                let catalog: Self = serde_json::from_slice(&bytes)
                    .context("Failed to parse detached_catalog.json")?;
                Ok(Some(catalog))
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(e).context("Failed to read detached_catalog.json"),
        }
    }

    /// Persist the catalog into the overlay store.
    pub async fn save(&self, store: &Arc<dyn ObjectStore>) -> Result<()> {
        let path = Self::catalog_path();
        let bytes = serde_json::to_vec_pretty(self)?;
        store.put(&path, bytes.into()).await?;
        Ok(())
    }
}

/// Parse the numeric version out of an Iceberg metadata filename.
///
/// Handles both the BenoDB `v{N}.metadata.json` convention and the
/// standard Iceberg `{N}-{uuid}.metadata.json` form. Returns `None` for names
/// that do not carry a leading version number.
fn parse_metadata_version(name: &str) -> Option<u64> {
    let stem = name.strip_suffix(".metadata.json")?;
    let stem = stem.strip_prefix('v').unwrap_or(stem);
    let digits: String = stem.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse().ok()
}

/// Resolve an upstream Iceberg table reference to its concrete metadata file.
///
/// `table_uri` may be either a metadata file (`.../metadata/v104.metadata.json`)
/// or a table directory (`s3://enterprise-data/warehouse/`). For a directory the
/// `metadata/` prefix is listed and the highest-versioned `*.metadata.json` is
/// selected.
///
/// Returns `(metadata_file_uri, metadata_store_uri, filename)` where
/// `metadata_store_uri` is the object-store root that contains `filename`.
pub(crate) async fn resolve_iceberg_metadata_uri(
    table_uri: &str,
) -> Result<(String, String, String)> {
    let trimmed = table_uri.trim_end_matches('/');

    if trimmed.ends_with(".json") {
        let url = url::Url::parse(trimmed).context("Invalid Iceberg metadata URI")?;
        let path = std::path::Path::new(url.path());
        let parent = path
            .parent()
            .context("No parent directory for metadata file")?;
        let filename = path
            .file_name()
            .context("No filename for metadata file")?
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("Non-UTF8 metadata filename"))?
            .to_string();

        let store_uri = if trimmed.starts_with("file://") || trimmed.starts_with("file:/") {
            format!("file://{}", parent.display())
        } else {
            let mut base = url.clone();
            if let Some(parent_str) = parent.to_str() {
                base.set_path(parent_str);
            }
            base.to_string()
        };
        return Ok((trimmed.to_string(), store_uri, filename));
    }

    // Directory form: discover the latest metadata file under `metadata/`.
    let store = create_object_store(trimmed)?;
    let prefix = object_store::path::Path::from("metadata");
    use futures::StreamExt;
    let mut stream = store.list(Some(&prefix));
    let mut best: Option<(u64, String)> = None;
    while let Some(res) = stream.next().await {
        let meta = res?;
        let name = meta
            .location
            .filename()
            .map(|s| s.to_string())
            .unwrap_or_default();
        if let Some(version) = parse_metadata_version(&name) {
            if best.as_ref().map(|(v, _)| version > *v).unwrap_or(true) {
                best = Some((version, name));
            }
        }
    }

    let filename = best
        .map(|(_, name)| name)
        .unwrap_or_else(|| "v1.metadata.json".to_string());
    let metadata_file_uri = format!("{}/metadata/{}", trimmed, filename);
    let store_uri = format!("{}/metadata", trimmed);
    Ok((metadata_file_uri, store_uri, filename))
}

/// Normalize a bare absolute filesystem path (`/path/to/table`) or Java/Hadoop
/// `file:/path/to/table` URI into canonical `file://` form.
fn normalize_uri(uri: &str) -> String {
    if uri.starts_with('/') {
        format!("file://{uri}")
    } else {
        benodb_iceberg::normalize_file_uri(uri)
    }
}

/// Derive the object-store root that can resolve the absolute data-file paths
/// recorded in an upstream Iceberg table's manifests.
///
/// Iceberg manifests store absolute URIs, so the data store must be rooted at
/// the bucket (or filesystem root) rather than the table directory.
pub(crate) fn upstream_data_store_uri(location: &str) -> Result<String> {
    // Hadoop's S3AFileSystem records `s3a://` (and legacy `s3n://`) locations;
    // Iceberg's S3FileIO records `s3://`. Normalize before deriving the root so
    // both writer families resolve the same absolute data-file paths.
    let location = benodb_iceberg::normalize_scheme(location);
    if location.starts_with("file://") || location.starts_with('/') {
        Ok("file:///".to_string())
    } else if location.starts_with("s3://") {
        let url = url::Url::parse(&location)?;
        Ok(format!("s3://{}/", url.host_str().unwrap_or("")))
    } else {
        Ok(location)
    }
}

impl Table {
    /// Mount an external, read-only Iceberg table with a detached overlay index
    /// catalog.
    ///
    /// * `table_uri` — upstream Iceberg table location or metadata file URI.
    /// * `overlay_storage_uri` — writable prefix where overlay indexes and the
    ///   `detached_catalog.json` sidecar are written.
    ///
    /// The upstream table is never modified. The returned [`Table`] reads data
    /// from the upstream store (`data_store`) while committing all overlay
    /// metadata into `overlay_storage_uri`.
    pub async fn mount_external_iceberg(
        table_uri: String,
        overlay_storage_uri: String,
    ) -> Result<Self> {
        let table_uri = normalize_uri(&table_uri);
        let overlay_storage_uri = normalize_uri(&overlay_storage_uri);

        let (metadata_uri, meta_store_uri, filename) =
            resolve_iceberg_metadata_uri(&table_uri).await?;
        let meta_store = create_object_store(&meta_store_uri)?;

        let bytes = meta_store
            .get(&object_store::path::Path::from(filename.as_str()))
            .await
            .context("Failed to read upstream Iceberg metadata")?
            .bytes()
            .await?;
        let iceberg_meta: IcebergTableMetadata =
            serde_json::from_slice(&bytes).context("Failed to parse upstream Iceberg metadata")?;

        // Map the upstream Iceberg schema to a BenoDB schema.
        let current_schema_json = iceberg_meta
            .schemas
            .iter()
            .find(|s| {
                s.get("schema-id").and_then(|v| v.as_i64())
                    == Some(iceberg_meta.current_schema_id as i64)
            })
            .or_else(|| iceberg_meta.schemas.first())
            .context("Upstream Iceberg table has no schemas")?;
        let schema_ref = crate::core::iceberg::iceberg_json_to_arrow_schema(current_schema_json)
            .context("Failed to map upstream Iceberg schema")?;

        // Open an existing overlay or create a fresh one at the overlay prefix.
        let overlay_store = create_object_store(&overlay_storage_uri)?;
        let manager = ManifestManager::new(overlay_store.clone(), "", &overlay_storage_uri);
        let (_, version) = manager.load_latest().await.unwrap_or_default();

        let mut table = if version > 0 {
            TableBuilder::new(overlay_storage_uri.clone())
                .with_index_all(false)
                .build_async()
                .await?
        } else {
            Self::create_async(overlay_storage_uri.clone(), schema_ref).await?
        };

        // Read data from the upstream lake; write overlays to the overlay prefix.
        table.data_store = Some(create_object_store(&upstream_data_store_uri(
            &iceberg_meta.location,
        )?)?);
        // A mounted table is read-only: BenoDB owns only the overlay prefix.
        table
            .read_only
            .store(true, std::sync::atomic::Ordering::Relaxed);

        // If this overlay already synced the current upstream snapshot, keep
        // reopening strictly read-only (no redundant manifest version bump).
        let existing_catalog = if version > 0 {
            DetachedOverlayCatalog::load(&overlay_store)
                .await
                .ok()
                .flatten()
        } else {
            None
        };
        let already_synced = version > 0
            && existing_catalog
                .as_ref()
                .is_some_and(|c| c.upstream_snapshot_id == iceberg_meta.current_snapshot_id);

        if !already_synced {
            // Import the current upstream snapshot (incremental indexing trigger).
            if let Some(snapshot_id) = iceberg_meta.current_snapshot_id {
                table
                    .import_iceberg_snapshot(snapshot_id, &iceberg_meta, meta_store)
                    .await?;
            }

            let catalog = DetachedOverlayCatalog {
                format_version: default_catalog_format_version(),
                format: "iceberg".to_string(),
                upstream_table_uri: table_uri.clone(),
                upstream_metadata_uri: metadata_uri,
                overlay_storage_uri: overlay_storage_uri.clone(),
                upstream_snapshot_id: iceberg_meta.current_snapshot_id,
                upstream_schema_id: iceberg_meta.current_schema_id,
                last_synced_at_ms: Utc::now().timestamp_millis(),
                last_synced_manifest_version: table.snapshot_version().await.unwrap_or(0),
            };
            catalog.save(&overlay_store).await?;

            tracing::info!(
                upstream = %catalog.upstream_table_uri,
                overlay = %overlay_storage_uri,
                snapshot = ?catalog.upstream_snapshot_id,
                "Mounted detached overlay catalog"
            );
        } else {
            tracing::info!(
                upstream = %table_uri,
                overlay = %overlay_storage_uri,
                snapshot = ?iceberg_meta.current_snapshot_id,
                "Reopened detached overlay catalog (already synced)"
            );
        }

        Ok(table)
    }

    /// Load this table's detached overlay catalog, if it is one.
    /// Mount a detached overlay over an external table of any supported
    /// format.
    ///
    /// `format` is optional and sits last so callers can omit it:
    /// `None` (or `"auto"`) probes the upstream layout — `_delta_log/`,
    /// `.hoodie/`, then Iceberg metadata — while `Some("iceberg")`,
    /// `Some("delta")`, or `Some("hudi")` pins the translator. The overlay
    /// prefix is writable BenoDB-owned storage; the upstream table is never
    /// modified.
    pub async fn mount_external_table(
        table_uri: String,
        overlay_storage_uri: String,
        format: Option<&str>,
    ) -> Result<Self> {
        let format = format.unwrap_or("auto").to_ascii_lowercase();
        match format.as_str() {
            "iceberg" => Self::mount_external_iceberg(table_uri, overlay_storage_uri).await,
            "delta" => Self::mount_external_delta(table_uri, overlay_storage_uri).await,
            "hudi" => Self::mount_external_hudi(table_uri, overlay_storage_uri).await,
            "auto" => {
                if Self::upstream_is_delta(&table_uri).await? {
                    Self::mount_external_delta(table_uri, overlay_storage_uri).await
                } else if Self::upstream_is_hudi(&table_uri).await? {
                    Self::mount_external_hudi(table_uri, overlay_storage_uri).await
                } else {
                    Self::mount_external_iceberg(table_uri, overlay_storage_uri).await
                }
            }
            other => bail!("unsupported external table format '{}'", other),
        }
    }

    /// Mount a detached overlay over an external Delta Lake table.
    pub async fn mount_external_delta(
        table_uri: String,
        overlay_storage_uri: String,
    ) -> Result<Self> {
        let table_uri = normalize_uri(&table_uri);
        let overlay_storage_uri = normalize_uri(&overlay_storage_uri);

        let table = Self::register_delta(overlay_storage_uri.clone(), &table_uri, None).await?;
        // A mounted table is read-only: BenoDB owns only the overlay prefix.
        table
            .read_only
            .store(true, std::sync::atomic::Ordering::Relaxed);

        let overlay_store = create_object_store(&overlay_storage_uri)?;
        let manager = ManifestManager::new(overlay_store.clone(), "", &overlay_storage_uri);
        let (manifest, _) = manager.load_latest().await?;
        let catalog = DetachedOverlayCatalog {
            format_version: default_catalog_format_version(),
            format: "delta".to_string(),
            upstream_table_uri: table_uri.clone(),
            upstream_metadata_uri: format!("{}/_delta_log", table_uri.trim_end_matches('/')),
            overlay_storage_uri: overlay_storage_uri.clone(),
            upstream_snapshot_id: manifest
                .properties
                .get("delta.version")
                .and_then(|v| v.parse().ok()),
            upstream_schema_id: 0,
            last_synced_at_ms: Utc::now().timestamp_millis(),
            last_synced_manifest_version: table.snapshot_version().await.unwrap_or(0),
        };
        catalog.save(&overlay_store).await?;

        tracing::info!(
            upstream = %catalog.upstream_table_uri,
            overlay = %overlay_storage_uri,
            version = ?catalog.upstream_snapshot_id,
            "Mounted detached overlay catalog (delta)"
        );
        Ok(table)
    }

    /// Mount a detached overlay over an external Hudi COW table.
    pub async fn mount_external_hudi(
        table_uri: String,
        overlay_storage_uri: String,
    ) -> Result<Self> {
        let table_uri = normalize_uri(&table_uri);
        let overlay_storage_uri = normalize_uri(&overlay_storage_uri);

        let table = Self::register_hudi(overlay_storage_uri.clone(), &table_uri, None).await?;
        // A mounted table is read-only: BenoDB owns only the overlay prefix.
        table
            .read_only
            .store(true, std::sync::atomic::Ordering::Relaxed);

        let overlay_store = create_object_store(&overlay_storage_uri)?;
        let manager = ManifestManager::new(overlay_store.clone(), "", &overlay_storage_uri);
        let (manifest, _) = manager.load_latest().await?;
        let catalog = DetachedOverlayCatalog {
            format_version: default_catalog_format_version(),
            format: "hudi".to_string(),
            upstream_table_uri: table_uri.clone(),
            upstream_metadata_uri: format!("{}/.hoodie", table_uri.trim_end_matches('/')),
            overlay_storage_uri: overlay_storage_uri.clone(),
            upstream_snapshot_id: manifest
                .properties
                .get("hudi.version")
                .and_then(|v| v.parse().ok()),
            upstream_schema_id: 0,
            last_synced_at_ms: Utc::now().timestamp_millis(),
            last_synced_manifest_version: table.snapshot_version().await.unwrap_or(0),
        };
        catalog.save(&overlay_store).await?;

        tracing::info!(
            upstream = %catalog.upstream_table_uri,
            overlay = %overlay_storage_uri,
            version = ?catalog.upstream_snapshot_id,
            "Mounted detached overlay catalog (hudi)"
        );
        Ok(table)
    }

    pub async fn detached_catalog(&self) -> Result<Option<DetachedOverlayCatalog>> {
        DetachedOverlayCatalog::load(&self.store).await
    }

    /// Synchronize the detached overlay with the upstream Iceberg table.
    ///
    /// Re-reads the upstream metadata, and when the current snapshot has advanced
    /// imports the new snapshot (reconciling added/removed data files while
    /// preserving local indexes on surviving files) and updates the catalog.
    ///
    /// Returns `true` when a new snapshot was imported, `false` when the overlay
    /// was already current.
    pub async fn sync_detached_overlay_async(&self) -> Result<bool> {
        let Some(mut catalog) = DetachedOverlayCatalog::load(&self.store).await? else {
            anyhow::bail!(
                "Table '{}' is not a detached overlay (no {} in its storage prefix)",
                self.uri,
                DETACHED_CATALOG_FILENAME
            );
        };

        let (metadata_uri, meta_store_uri, filename) =
            resolve_iceberg_metadata_uri(&catalog.upstream_table_uri).await?;
        let meta_store = create_object_store(&meta_store_uri)?;
        let bytes = meta_store
            .get(&object_store::path::Path::from(filename.as_str()))
            .await
            .context("Failed to read upstream Iceberg metadata during sync")?
            .bytes()
            .await?;
        let iceberg_meta: IcebergTableMetadata = serde_json::from_slice(&bytes)
            .context("Failed to parse upstream Iceberg metadata during sync")?;

        let current_snapshot = iceberg_meta.current_snapshot_id;
        if current_snapshot == catalog.upstream_snapshot_id {
            return Ok(false);
        }

        if let Some(snapshot_id) = current_snapshot {
            self.import_iceberg_snapshot(snapshot_id, &iceberg_meta, meta_store)
                .await?;
            // Automatically build index overlays for any newly added or compacted files
            let _ = self.recover_indexes_async().await;
        }

        catalog.upstream_metadata_uri = metadata_uri;
        catalog.upstream_snapshot_id = current_snapshot;
        catalog.upstream_schema_id = iceberg_meta.current_schema_id;
        catalog.last_synced_at_ms = Utc::now().timestamp_millis();
        catalog.last_synced_manifest_version = self.snapshot_version().await.unwrap_or(0);
        catalog.save(&self.store).await?;

        tracing::info!(
            upstream = %catalog.upstream_table_uri,
            snapshot = ?current_snapshot,
            "Synchronized detached overlay with upstream snapshot"
        );
        Ok(true)
    }

    /// Start a background worker that periodically synchronizes the detached
    /// overlay with the upstream table.
    ///
    /// The sync dispatch follows the mounted format recorded in the sidecar
    /// catalog: Iceberg overlays re-import the upstream snapshot, Delta and
    /// Hudi overlays run the format's incremental poll (one small request
    /// per tick, no bucket listing). The worker stops when all external
    /// references to the table are dropped (via
    /// [`DaemonShutdownGuard`](crate::core::table::DaemonShutdownGuard)) or
    /// when [`Table::shutdown_async`] is called, mirroring
    /// [`Table::start_streaming_flush_task`].
    pub fn start_detached_sync_worker(&self, interval: std::time::Duration) {
        let bg_table = self.clone_for_background();
        let mut shutdown_rx = self.subscribe_daemon_shutdown();
        self.spawn_daemon_loop(async move {
            // The mounted format is fixed for the life of the overlay; read
            // it (and the upstream URI) once from the sidecar catalog.
            let (format, upstream_uri) = match create_object_store(&bg_table.uri) {
                Ok(store) => match DetachedOverlayCatalog::load(&store).await {
                    Ok(Some(catalog)) => (catalog.format, catalog.upstream_table_uri),
                    _ => ("iceberg".to_string(), bg_table.uri.clone()),
                },
                Err(_) => ("iceberg".to_string(), bg_table.uri.clone()),
            };
            let mut ticker = tokio::time::interval(interval);
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            tracing::debug!("Shutdown requested, stopping detached sync worker");
                            break;
                        }
                    }
                    _ = ticker.tick() => {
                        if *shutdown_rx.borrow() {
                            tracing::debug!("Shutdown requested, stopping detached sync worker");
                            break;
                        }
                        let result = match format.as_str() {
                            "delta" | "hudi" => {
                                match bg_table.poll_external_table(&upstream_uri).await {
                                    Ok(crate::core::table_format::PollOutcome::Imported(_)) => {
                                        Ok(true)
                                    }
                                    Ok(crate::core::table_format::PollOutcome::Quiet) => Ok(false),
                                    Err(e) => Err(e),
                                }
                            }
                            _ => bg_table.sync_detached_overlay_async().await,
                        };
                        match result {
                            Ok(true) => {
                                tracing::info!("Detached overlay sync imported a new snapshot")
                            }
                            Ok(false) => {}
                            Err(e) => tracing::error!("Detached overlay sync failed: {}", e),
                        }
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_benostream_and_iceberg_metadata_versions() {
        assert_eq!(parse_metadata_version("v1.metadata.json"), Some(1));
        assert_eq!(parse_metadata_version("v104.metadata.json"), Some(104));
        assert_eq!(parse_metadata_version("00001-9f2c.metadata.json"), Some(1));
        assert_eq!(parse_metadata_version("metadata.json"), None);
        assert_eq!(parse_metadata_version("v.metadata.json"), None);
    }

    #[test]
    fn catalog_round_trips_through_json() {
        let catalog = DetachedOverlayCatalog {
            format_version: 1,
            format: "iceberg".to_string(),
            upstream_table_uri: "s3://enterprise-data/warehouse/".to_string(),
            upstream_metadata_uri: "s3://enterprise-data/warehouse/metadata/v104.metadata.json"
                .to_string(),
            overlay_storage_uri: "s3://ai-team-overlays/indexes/".to_string(),
            upstream_snapshot_id: Some(104),
            upstream_schema_id: 0,
            last_synced_at_ms: 1_700_000_000_000,
            last_synced_manifest_version: 7,
        };
        let json = serde_json::to_string(&catalog).unwrap();
        let back: DetachedOverlayCatalog = serde_json::from_str(&json).unwrap();
        assert_eq!(catalog, back);
    }

    #[test]
    fn legacy_catalog_defaults_optional_fields() {
        // A catalog written before a field existed must still deserialize.
        let json = r#"{
            "upstream_table_uri": "s3://lake/wh/",
            "upstream_metadata_uri": "s3://lake/wh/metadata/v1.metadata.json",
            "overlay_storage_uri": "s3://overlays/"
        }"#;
        let catalog: DetachedOverlayCatalog = serde_json::from_str(json).unwrap();
        assert_eq!(catalog.format_version, 1);
        assert_eq!(catalog.upstream_snapshot_id, None);
        assert_eq!(catalog.last_synced_manifest_version, 0);
    }

    #[test]
    fn data_store_uri_roots_at_bucket_or_filesystem() {
        assert_eq!(
            upstream_data_store_uri("file:///tmp/warehouse").unwrap(),
            "file:///"
        );
        assert_eq!(
            upstream_data_store_uri("file:/tmp/warehouse").unwrap(),
            "file:///"
        );
        assert_eq!(
            upstream_data_store_uri("/tmp/warehouse").unwrap(),
            "file:///"
        );
        assert_eq!(
            upstream_data_store_uri("s3://enterprise-data/warehouse").unwrap(),
            "s3://enterprise-data/"
        );
        // Hadoop S3AFileSystem locations must root at the bucket, not the table
        // directory; otherwise absolute `s3a://` manifest paths cannot resolve.
        assert_eq!(
            upstream_data_store_uri("s3a://enterprise-data/warehouse").unwrap(),
            "s3://enterprise-data/"
        );
        assert_eq!(
            upstream_data_store_uri("s3n://enterprise-data/warehouse").unwrap(),
            "s3://enterprise-data/"
        );
        assert_eq!(
            crate::core::segment::relativize_against(
                "file:///tmp/overlay",
                "file:/tmp/warehouse/db/events/data/00000.parquet"
            ),
            "tmp/warehouse/db/events/data/00000.parquet"
        );
    }

    #[tokio::test]
    async fn detached_overlays_isolate_per_quantizer_cluster_indexes() {
        use crate::core::index::{QuantizerImpl, VectorMetric, VectorValue};
        use crate::core::manifest::IndexAlgorithm;
        use crate::core::planner::VectorSearchParams;
        use arrow::array::{FixedSizeListArray, Float32Array, Int64Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use futures::StreamExt;

        let root = tempfile::tempdir().unwrap();
        let upstream_dir = root.path().join("upstream_db");
        let overlay_tq8_dir = root.path().join("overlay_tq8");
        let overlay_sq8_dir = root.path().join("overlay_sq8");
        std::fs::create_dir_all(&upstream_dir).unwrap();
        std::fs::create_dir_all(&overlay_tq8_dir).unwrap();
        std::fs::create_dir_all(&overlay_sq8_dir).unwrap();

        let dim = 32usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "embedding",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            ),
        ]));

        let make_batch = |start_id: i64, count: usize| -> RecordBatch {
            let ids: Vec<i64> = (start_id..start_id + count as i64).collect();
            let mut flat = Vec::with_capacity(count * dim);
            for i in 0..count {
                let cluster = (i % 4) as f32;
                for d in 0..dim {
                    let base = if d == (i % 4) * 8 { 10.0 } else { 0.0 };
                    flat.push(base + cluster * 0.1 + ((i * 7 + d) % 13) as f32 * 0.01);
                }
            }
            let values = Float32Array::from(flat);
            let field = Arc::new(Field::new("item", DataType::Float32, true));
            let fsl = FixedSizeListArray::new(field, dim as i32, Arc::new(values), None);
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int64Array::from(ids)), Arc::new(fsl)],
            )
            .unwrap()
        };

        // 1. Create upstream BenoDB table with two segments and an upstream TQ8 index.
        let upstream_uri = format!("file://{}", upstream_dir.display());
        let upstream = Table::create_async(upstream_uri.clone(), schema.clone())
            .await
            .unwrap();
        upstream.write_async(vec![make_batch(0, 64)]).await.unwrap();
        upstream.flush_async().await.unwrap();
        upstream
            .write_async(vec![make_batch(64, 64)])
            .await
            .unwrap();
        upstream.flush_async().await.unwrap();
        upstream
            .add_index(
                "embedding".to_string(),
                IndexAlgorithm::HnswTq8 {
                    metric: "l2".to_string(),
                    complexity: 8,
                    quality: 32,
                },
            )
            .await
            .unwrap();
        upstream.wait_for_background_tasks_async().await.unwrap();
        let upstream_version_before = upstream.snapshot_version().await.unwrap();
        drop(upstream);

        // 2. Mount two independent overlays using bare filesystem paths.
        let upstream_path = upstream_dir.to_string_lossy().to_string();
        let tq8_path = overlay_tq8_dir.to_string_lossy().to_string();
        let sq8_path = overlay_sq8_dir.to_string_lossy().to_string();

        let tq8 = Table::mount_external_iceberg(upstream_path.clone(), tq8_path.clone())
            .await
            .unwrap();
        tq8.add_index(
            "embedding".to_string(),
            IndexAlgorithm::HnswTq8 {
                metric: "l2".to_string(),
                complexity: 8,
                quality: 32,
            },
        )
        .await
        .unwrap();
        tq8.wait_for_background_tasks_async().await.unwrap();
        tq8.rebuild_index("embedding".to_string()).await.unwrap();
        tq8.rebuild_cluster_index("embedding".to_string(), 4, 8, 32)
            .await
            .unwrap();
        let tq8_ver_after_build = tq8.snapshot_version().await.unwrap();
        drop(tq8);

        let sq8 = Table::mount_external_iceberg(upstream_path.clone(), sq8_path.clone())
            .await
            .unwrap();
        sq8.add_index(
            "embedding".to_string(),
            IndexAlgorithm::HnswSq8 {
                metric: "l2".to_string(),
                complexity: 8,
                quality: 32,
            },
        )
        .await
        .unwrap();
        sq8.wait_for_background_tasks_async().await.unwrap();
        sq8.rebuild_index("embedding".to_string()).await.unwrap();
        sq8.rebuild_cluster_index("embedding".to_string(), 4, 8, 32)
            .await
            .unwrap();
        let sq8_ver_after_build = sq8.snapshot_version().await.unwrap();
        drop(sq8);

        // 3. Reopen both overlays: version must NOT bump, each keeps its own quantizer,
        //    and vector queries hydrate upstream Parquet rows through ClusterIndex.
        let tq8_reopen = Table::mount_external_iceberg(upstream_path.clone(), tq8_path)
            .await
            .unwrap();
        assert_eq!(
            tq8_reopen.snapshot_version().await.unwrap(),
            tq8_ver_after_build,
            "reopening synced overlay must not bump manifest version"
        );
        let tq8_ci = tq8_reopen
            .ensure_cluster_index("embedding")
            .await
            .unwrap()
            .expect("tq8 overlay must load its own ClusterIndex");
        assert!(matches!(
            tq8_ci.quantizer,
            Some(QuantizerImpl::BenoQuant(_))
        ));

        let sq8_reopen = Table::mount_external_iceberg(upstream_path.clone(), sq8_path)
            .await
            .unwrap();
        assert_eq!(
            sq8_reopen.snapshot_version().await.unwrap(),
            sq8_ver_after_build,
            "reopening synced overlay must not bump manifest version"
        );
        let sq8_ci = sq8_reopen
            .ensure_cluster_index("embedding")
            .await
            .unwrap()
            .expect("sq8 overlay must load its own ClusterIndex");
        assert!(matches!(sq8_ci.quantizer, Some(QuantizerImpl::Sq(_))));

        // Query both overlays end-to-end (ClusterIndex search + fetch_results_by_id from upstream).
        let mut query_vec = vec![0.0f32; dim];
        query_vec[0] = 10.0;
        let vp = VectorSearchParams {
            column: "embedding".to_string(),
            query: VectorValue::Float32(query_vec),
            k: 5,
            metric: VectorMetric::L2,
            stats_only: false,
            use_mmap: true,
            ef_search: Some(32),
            probes: Some(2),
            radius: None,
            candidate_segments: None,
            routed_segments: None,
            targeted_clusters: None,
            refine_factor: None,
        };

        for (label, tbl) in [("tq8", &tq8_reopen), ("sq8", &sq8_reopen)] {
            // Preload segment-tier overlay Puffins from the overlay store.
            let warm = tbl
                .preload_indexes_async(crate::core::table::PreloadOptions::default())
                .await
                .unwrap();
            assert!(
                warm.indexes_warmed > 0,
                "{label} overlay preload must warm segment-tier Puffin indexes (got {warm:?})"
            );
            assert!(
                warm.last_error.is_none(),
                "{label} overlay preload had error: {:?}",
                warm.last_error
            );

            // Table-level ClusterIndex query path (refine_factor = None).
            let mut stream = tbl
                .read_expr_stream_async(
                    None,
                    Some(vec![vp.clone()]),
                    Some(&["id"]),
                    crate::core::query::QueryConfig::default(),
                    None,
                )
                .await
                .unwrap();
            let mut total_rows = 0usize;
            while let Some(batch) = stream.next().await {
                let b = batch.unwrap();
                total_rows += b.num_rows();
            }
            assert_eq!(
                total_rows, 5,
                "{label} overlay cluster query must return top-5 rows"
            );

            // Segment-tier refined query path (refine_factor = Some(2)).
            let mut vp_refined = vp.clone();
            vp_refined.refine_factor = Some(2);
            let mut stream_ref = tbl
                .read_expr_stream_async(
                    None,
                    Some(vec![vp_refined]),
                    Some(&["id"]),
                    crate::core::query::QueryConfig::default(),
                    None,
                )
                .await
                .unwrap();
            let mut total_ref_rows = 0usize;
            while let Some(batch) = stream_ref.next().await {
                let b = batch.unwrap();
                total_ref_rows += b.num_rows();
            }
            assert_eq!(
                total_ref_rows, 5,
                "{label} overlay refined segment query must return top-5 rows"
            );
        }

        // 4. Upstream table must be completely untouched.
        let upstream_after = TableBuilder::new(upstream_uri)
            .with_index_all(false)
            .build_async()
            .await
            .unwrap();
        assert_eq!(
            upstream_after.snapshot_version().await.unwrap(),
            upstream_version_before,
            "upstream table must never be mutated by overlay mounts or builds"
        );
    }

    #[tokio::test]
    async fn mount_external_iceberg_serves_bare_path_hadoop_manifests() {
        use crate::core::manifest::IndexAlgorithm;
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use benodb_iceberg::manifest_types::{
            ManifestListEntry, PartitionSpec, Schema as IcebergSchema, SchemaField,
        };
        use benodb_iceberg::types::{IcebergDataFile, IcebergManifestEntry};
        use benodb_iceberg::writer::IcebergWriter;
        use parquet::arrow::ArrowWriter;

        let root = tempfile::tempdir().unwrap();
        let upstream_dir = root.path().join("warehouse/db/events");
        let data_dir = upstream_dir.join("data");
        let meta_dir = upstream_dir.join("metadata");
        let overlay_dir = root.path().join("overlay");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&meta_dir).unwrap();
        std::fs::create_dir_all(&overlay_dir).unwrap();

        // 1. Write an upstream Parquet data file with 3 rows.
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("title", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"])),
            ],
        )
        .unwrap();
        let parquet_path = data_dir.join("00000-0-hadoop.parquet");
        {
            let file = std::fs::File::create(&parquet_path).unwrap();
            let mut writer = ArrowWriter::try_new(file, arrow_schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        let parquet_size = std::fs::metadata(&parquet_path).unwrap().len() as i64;

        // 2. Write Iceberg V2 manifest, manifest list, and v1.metadata.json using
        //    bare `/...` filesystem paths (the shape Spark HadoopCatalog emits
        //    when configured with a bare local warehouse directory).
        let bare_table_loc = upstream_dir.to_string_lossy().to_string();
        let bare_parquet_path = parquet_path.to_string_lossy().to_string();
        let manifest_path = meta_dir.join("m0.avro");
        let bare_manifest_path = manifest_path.to_string_lossy().to_string();
        let snap_path = meta_dir.join("snap-100.avro");
        let bare_snap_path = snap_path.to_string_lossy().to_string();

        let iceberg_schema = IcebergSchema {
            schema_id: 0,
            fields: vec![
                SchemaField {
                    id: 1,
                    name: "id".to_string(),
                    type_str: "long".to_string(),
                    required: true,
                    ..Default::default()
                },
                SchemaField {
                    id: 2,
                    name: "title".to_string(),
                    type_str: "string".to_string(),
                    required: true,
                    ..Default::default()
                },
            ],
            identifier_field_ids: Vec::new(),
        };
        let partition_spec = PartitionSpec {
            spec_id: 0,
            fields: Vec::new(),
        };
        let writer = IcebergWriter::new();
        let manifest_bytes = writer
            .write_manifest_file(
                &[IcebergManifestEntry {
                    status: 1,
                    snapshot_id: Some(100),
                    sequence_number: None,
                    file_sequence_number: None,
                    data_file: IcebergDataFile {
                        content: 0,
                        file_path: bare_parquet_path,
                        file_format: "PARQUET".to_string(),
                        partition: Vec::new(),
                        record_count: 3,
                        file_size_in_bytes: parquet_size,
                        column_sizes: None,
                        value_counts: None,
                        null_value_counts: None,
                        nan_value_counts: None,
                        lower_bounds: None,
                        upper_bounds: None,
                        equality_ids: None,
                        referenced_data_file: None,
                        content_offset: None,
                        content_size_in_bytes: None,
                        index_files: None,
                        file_checksum: None,
                        first_row_id: None,
                    },
                    delete_files: Vec::new(),
                }],
                &partition_spec,
                &iceberg_schema,
                100,
                1,
            )
            .unwrap();
        std::fs::write(&manifest_path, &manifest_bytes).unwrap();

        let manifest_list_bytes = writer
            .write_manifest_list(
                &[ManifestListEntry {
                    manifest_path: bare_manifest_path,
                    manifest_length: manifest_bytes.len() as i64,
                    partition_spec_id: 0,
                    content: 0,
                    sequence_number: 1,
                    min_sequence_number: 1,
                    added_snapshot_id: 100,
                    added_files_count: 1,
                    existing_files_count: 0,
                    deleted_files_count: 0,
                    added_rows_count: 3,
                    existing_rows_count: 0,
                    deleted_rows_count: 0,
                    partition_stats: Default::default(),
                }],
                &partition_spec,
            )
            .unwrap();
        std::fs::write(&snap_path, &manifest_list_bytes).unwrap();

        let metadata_json = serde_json::json!({
            "format-version": 2,
            "table-uuid": "11111111-2222-3333-4444-555555555555",
            "location": bare_table_loc,
            "last-sequence-number": 1,
            "last-updated-ms": 1700000000000i64,
            "last-column-id": 2,
            "current-schema-id": 0,
            "schemas": [{
                "type": "struct",
                "schema-id": 0,
                "fields": [
                    { "id": 1, "name": "id", "required": true, "type": "long" },
                    { "id": 2, "name": "title", "required": true, "type": "string" }
                ]
            }],
            "default-spec-id": 0,
            "partition-specs": [{ "spec-id": 0, "fields": [] }],
            "last-partition-id": 999,
            "default-sort-order-id": 0,
            "sort-orders": [{ "order-id": 0, "fields": [] }],
            "current-snapshot-id": 100,
            "snapshots": [{
                "sequence-number": 1,
                "snapshot-id": 100,
                "timestamp-ms": 1700000000000i64,
                "summary": { "operation": "append" },
                "manifest-list": bare_snap_path,
                "schema-id": 0
            }]
        });
        std::fs::write(
            meta_dir.join("v1.metadata.json"),
            serde_json::to_vec_pretty(&metadata_json).unwrap(),
        )
        .unwrap();

        // 3. Mount detached overlay, build a BM25 index, and verify SQL queries
        //    resolve the bare-path upstream Parquet file and sidecar index.
        let table = Table::mount_external_iceberg(
            format!("file://{}", upstream_dir.display()),
            format!("file://{}", overlay_dir.display()),
        )
        .await
        .unwrap();
        table
            .add_index(
                "title".to_string(),
                IndexAlgorithm::Bm25 {
                    tokenizer: "default".to_string(),
                    k1: 1.2,
                    b: 0.75,
                },
            )
            .await
            .unwrap();
        table.wait_for_background_tasks_async().await.unwrap();

        let manifest = table.manifest().await.unwrap();
        let entries = table
            .manifest_manager()
            .load_all_entries(&manifest)
            .await
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert!(
            entries[0].file_path.starts_with("file:///"),
            "bare upstream path must normalize to file:/// URI: {}",
            entries[0].file_path
        );
        assert!(
            !entries[0].index_files.is_empty(),
            "BM25 sidecar index must be built for bare-path upstream Parquet"
        );

        let batches = table.sql("SELECT id FROM t").await.unwrap();
        let mut ids: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        ids.sort();
        assert_eq!(ids, vec![1, 2, 3]);

        let bm25_batches = table
            .sql("SELECT id FROM t WHERE title = 'alpha'")
            .await
            .unwrap();
        let bm25_ids: Vec<i64> = bm25_batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(bm25_ids, vec![1]);
    }
}
