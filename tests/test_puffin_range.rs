// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Ranged Puffin blob reads over an object store: the footer trailer, the
//! footer payload and the requested blob only — never the whole container.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;

use benodb::core::puffin::{
    read_puffin_blob_by_type_ranged, PuffinWriter, PUFFIN_BLOB_HNSW_IVF_CENTROIDS,
};
use benodb::core::reader::stats::ReaderCounters;

#[tokio::test]
async fn ranged_read_returns_the_blob_and_fetches_only_ranges() -> anyhow::Result<()> {
    let centroids = vec![7u8; 4096];
    let mut writer = PuffinWriter::new(Cursor::new(Vec::new()))?;
    let mut props = HashMap::new();
    props.insert("column".to_string(), "embedding".to_string());
    props.insert(
        "filename".to_string(),
        "seg.embedding.centroids.parquet".to_string(),
    );
    writer.add_blob(
        PUFFIN_BLOB_HNSW_IVF_CENTROIDS.to_string(),
        vec![],
        1,
        0,
        &centroids,
        props,
    )?;
    writer.add_blob(
        "other-blob".to_string(),
        vec![],
        1,
        0,
        &vec![9u8; 100_000],
        HashMap::new(),
    )?;
    let container = writer.finish()?.into_inner();
    let total = container.len() as u64;

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    store
        .put(
            &object_store::path::Path::from("seg.puffin"),
            container.into(),
        )
        .await?;

    ReaderCounters::reset();
    let got = read_puffin_blob_by_type_ranged(
        store.as_ref(),
        "seg.puffin",
        PUFFIN_BLOB_HNSW_IVF_CENTROIDS,
        Some("embedding"),
    )
    .await?;
    assert_eq!(got.as_deref(), Some(centroids.as_slice()));

    let counters = ReaderCounters::load();
    assert_eq!(counters.cluster_range_gets, 3, "trailer + footer + blob");
    assert!(
        counters.cluster_range_bytes < total,
        "ranged read fetched {} of {total} bytes",
        counters.cluster_range_bytes
    );

    let none =
        read_puffin_blob_by_type_ranged(store.as_ref(), "seg.puffin", "missing", None).await?;
    assert!(none.is_none());
    Ok(())
}

#[tokio::test]
async fn load_from_puffin_remote_hydrates_only_probed_clusters() -> anyhow::Result<()> {
    use benodb::core::index::hnsw_ivf::HnswIvfIndex;
    use benodb::core::index::{VectorMetric, VectorValue};
    use benodb::core::manifest::IndexAlgorithm;
    use benodb::core::puffin::PUFFIN_BLOB_VECTOR_HNSW_GRAPH;

    let dim = 16usize;
    let n_clusters = 4usize;
    let mut vectors = Vec::new();
    for c in 0..n_clusters {
        for j in 0..16 {
            let mut v = vec![0.0f32; dim];
            v[c] = 10.0;
            v[n_clusters + (j % (dim - n_clusters))] = (j as f32) * 0.05;
            vectors.push(v);
        }
    }

    let tmp = tempfile::tempdir()?;
    let base = tmp.path().join("seg.embedding");
    let idx = HnswIvfIndex::build(
        vectors.clone(),
        VectorMetric::L2,
        Some(n_clusters),
        Some(8),
        &IndexAlgorithm::Hnsw {
            metric: "l2".to_string(),
            complexity: 8,
            quality: 32,
            build_device: None,
            search_device: None,
        },
        0,
    )?;
    let files = idx.save(base.to_str().unwrap())?;

    let mut writer = PuffinWriter::new(Cursor::new(Vec::new()))?;
    for path in &files {
        let filename = std::path::Path::new(path)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        let data = std::fs::read(path)?;
        let blob_type = if filename.ends_with(".centroids.parquet") {
            PUFFIN_BLOB_HNSW_IVF_CENTROIDS
        } else {
            PUFFIN_BLOB_VECTOR_HNSW_GRAPH
        };
        let mut props = HashMap::new();
        props.insert("column".to_string(), "embedding".to_string());
        props.insert("filename".to_string(), filename);
        writer.add_blob(blob_type.to_string(), vec![], 1, 0, &data, props)?;
    }
    let container = writer.finish()?.into_inner();
    let total = container.len() as u64;

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    store
        .put(
            &object_store::path::Path::from("seg_remote.puffin"),
            container.into(),
        )
        .await?;

    ReaderCounters::reset();
    let loaded = HnswIvfIndex::load_from_puffin(
        store.clone(),
        "seg_remote.puffin",
        "test-remote-lazy-seg-puffin",
        false,
        "embedding",
    )
    .await?;
    assert!(loaded.is_remote_lazy());

    let after_load = ReaderCounters::load();
    assert_eq!(
        after_load.cluster_range_gets, 3,
        "load_from_puffin must fetch trailer + footer + centroids only"
    );
    assert!(
        after_load.cluster_range_bytes < total,
        "load_from_puffin fetched {} of {total} bytes",
        after_load.cluster_range_bytes
    );
    assert_eq!(loaded.cluster_cache_count(), 0);

    let query = vectors[0].clone();
    let probe = loaded.coarse_search_clusters(&query, 1);
    assert_eq!(probe.len(), 1);

    loaded.hydrate_clusters(&probe).await?;
    let after_hydrate = ReaderCounters::load();
    assert_eq!(
        after_hydrate.cluster_range_gets - after_load.cluster_range_gets,
        2,
        "hydrating one cluster must fetch only its graph + mapping blobs"
    );
    assert!(
        after_hydrate.cluster_range_bytes < total,
        "hydrated single cluster fetched {} of {total} bytes",
        after_hydrate.cluster_range_bytes
    );
    assert_eq!(loaded.cluster_cache_count(), 1);

    // Re-hydrating the same cluster must hit cluster_cache with 0 GETs.
    loaded.hydrate_clusters(&probe).await?;
    assert_eq!(
        ReaderCounters::load().cluster_range_gets,
        after_hydrate.cluster_range_gets,
        "cached cluster re-hydration must issue 0 range GETs"
    );

    let hits = loaded.search(&VectorValue::Float32(query), 1, 1, None, Some(32))?;
    assert!(!hits.is_empty());
    assert_eq!(hits[0].0, 0);
    Ok(())
}
