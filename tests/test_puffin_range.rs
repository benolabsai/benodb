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
