// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Manifest-entry lineage conformance (Iceberg v2 manifest entries).
//!
//! A manifest entry records the snapshot that added its file (`snapshot_id`)
//! and the data-file sequence numbers (`sequence_number`,
//! `file_sequence_number`). When a later commit rewrites the manifest, entries
//! carried over from an earlier snapshot must stay `EXISTING` (status 0) with
//! their original snapshot/sequence numbers — only files that are new in the
//! snapshot are `ADDED` (status 1) stamped with the new snapshot.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::iceberg::{read_manifest, read_manifest_list, IcebergManifestEntry};
use benodb::core::storage::create_object_store;
use benodb::Table;
use object_store::path::Path as ObjPath;
use object_store::ObjectStore;
use object_store::ObjectStoreExt as _;
use tempfile::tempdir;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
}

fn batch(id: i64) -> RecordBatch {
    RecordBatch::try_new(schema(), vec![Arc::new(Int64Array::from(vec![id]))]).expect("batch")
}

/// Read the highest-numbered `metadata/v{N}.metadata.json`.
fn latest_metadata(dir: &std::path::Path) -> Result<serde_json::Value> {
    let mut best: Option<(u64, std::path::PathBuf)> = None;
    for e in std::fs::read_dir(dir.join("metadata"))? {
        let path = e?.path();
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        if let Some(rest) = name.strip_prefix('v') {
            if let Some(num) = rest.strip_suffix(".metadata.json") {
                if let Ok(v) = num.parse::<u64>() {
                    if best.as_ref().map(|(bv, _)| v > *bv).unwrap_or(true) {
                        best = Some((v, path));
                    }
                }
            }
        }
    }
    let (_, path) = best.ok_or_else(|| anyhow::anyhow!("no metadata json found"))?;
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

/// Decode the live data-manifest entries (content = 0) of the latest snapshot.
async fn data_entries(
    store: &Arc<dyn ObjectStore>,
    root_uri: &str,
    meta: &serde_json::Value,
) -> Result<Vec<IcebergManifestEntry>> {
    let snapshot = meta["snapshots"]
        .as_array()
        .and_then(|s| s.last())
        .expect("latest snapshot");
    let list_uri = snapshot["manifest-list"]
        .as_str()
        .expect("snapshot manifest-list");
    let rel = list_uri
        .strip_prefix(root_uri)
        .unwrap_or(list_uri)
        .trim_start_matches('/');
    let bytes = store.get(&ObjPath::from(rel)).await?.bytes().await?;
    let list = read_manifest_list(&bytes[..])?;
    let mut out = Vec::new();
    for m in list {
        if m.content != 0 {
            continue; // delete manifest
        }
        let rel = m
            .manifest_path
            .strip_prefix(root_uri)
            .unwrap_or(&m.manifest_path)
            .trim_start_matches('/')
            .to_string();
        let bytes = store.get(&ObjPath::from(rel)).await?.bytes().await?;
        out.extend(read_manifest(&bytes[..])?);
    }
    Ok(out)
}

fn snapshot_id(meta: &serde_json::Value) -> i64 {
    meta["snapshots"]
        .as_array()
        .and_then(|s| s.last())
        .and_then(|s| s["snapshot-id"].as_i64())
        .expect("latest snapshot id")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn carried_entries_keep_lineage_new_entries_are_added() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let table = Table::create_async(uri.clone(), schema()).await?;

    // Two separate data files, each added by its own snapshot.
    table.write_async(vec![batch(0)]).await?;
    table.commit_async().await?;
    table.write_async(vec![batch(10)]).await?;
    table.commit_async().await?;

    let store = create_object_store(&uri)?;
    let meta = latest_metadata(dir.path())?;
    let head = snapshot_id(&meta);
    let snap_ids: Vec<i64> = meta["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["snapshot-id"].as_i64().unwrap())
        .collect();

    let added = data_entries(&store, &uri, &meta).await?;
    assert_eq!(added.len(), 2, "two data files: {added:?}");
    // path -> (snapshot_id, sequence_number, file_sequence_number) as added.
    let mut original: HashMap<String, (i64, i64, i64)> = HashMap::new();
    for e in &added {
        assert_eq!(e.status, 1, "a newly appended file is ADDED: {e:?}");
        let triple = (
            e.snapshot_id.expect("ADDED entry carries snapshot_id"),
            e.sequence_number
                .expect("ADDED entry carries sequence_number"),
            e.file_sequence_number
                .expect("ADDED entry carries file_sequence_number"),
        );
        original.insert(e.data_file.file_path.clone(), triple);
    }
    let stamped: std::collections::BTreeSet<i64> = original.values().map(|(s, _, _)| *s).collect();
    assert_eq!(
        stamped.len(),
        2,
        "each file is stamped with the distinct snapshot that added it: {original:?}"
    );
    assert!(
        stamped.iter().all(|s| snap_ids.contains(s)) && stamped.contains(&head),
        "entry snapshot ids are recorded snapshots and include the head: {stamped:?} vs {snap_ids:?}"
    );

    // A keyset delete rewrites the manifest, carrying both data files forward.
    let deleted = table.delete_by_keys_async("id", &["0".to_string()]).await?;
    assert_eq!(deleted, 1, "row id=0 is deleted");

    let meta = latest_metadata(dir.path())?;
    let delete_snapshot = snapshot_id(&meta);
    assert!(
        delete_snapshot > head,
        "the delete publishes a new snapshot: {delete_snapshot} vs {head}"
    );
    let carried = data_entries(&store, &uri, &meta).await?;
    assert_eq!(
        carried.len(),
        2,
        "both data files are still live: {carried:?}"
    );
    for e in &carried {
        assert_eq!(
            e.status, 0,
            "a file carried over from an earlier snapshot must be EXISTING (0), not ADDED: {e:?}"
        );
        let (snap, seq, fseq) = original
            .get(&e.data_file.file_path)
            .expect("carried entry was added by an earlier snapshot");
        assert_eq!(
            e.snapshot_id,
            Some(*snap),
            "carried entry keeps the snapshot that added it"
        );
        assert_eq!(
            e.sequence_number,
            Some(*seq),
            "carried entry keeps its sequence_number"
        );
        assert_eq!(
            e.file_sequence_number,
            Some(*fseq),
            "carried entry keeps its file_sequence_number"
        );
        assert_ne!(
            e.snapshot_id,
            Some(delete_snapshot),
            "carried entry must not be re-stamped with the rewriting snapshot"
        );
    }

    // A new append after the rewrite is ADDED and stamped with the new snapshot.
    table.write_async(vec![batch(20)]).await?;
    table.commit_async().await?;
    let meta = latest_metadata(dir.path())?;
    let newest = snapshot_id(&meta);
    assert!(
        newest > delete_snapshot,
        "the append publishes a new snapshot"
    );
    let after = data_entries(&store, &uri, &meta).await?;
    assert_eq!(after.len(), 3, "three data files: {after:?}");
    let fresh: Vec<&IcebergManifestEntry> = after
        .iter()
        .filter(|e| !original.contains_key(&e.data_file.file_path))
        .collect();
    assert_eq!(fresh.len(), 1, "one newly added file: {after:?}");
    assert_eq!(fresh[0].status, 1, "new file is ADDED");
    assert_eq!(
        fresh[0].snapshot_id,
        Some(newest),
        "new file is stamped with the adding snapshot"
    );

    Ok(())
}
