// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! #4: edge tables (`table_type = 'edge'`) get forward/reverse CSR overlays
//! that are maintained incrementally across appends: the edge declaration
//! materialises both CSR indexes, each commit builds CSR only for the new
//! segment (earlier segment CSR artifacts are not rebuilt), and undirected
//! traversal discovers the reverse CSR registered under the target column.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::UInt64Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use benodb::core::sql::graph_udf::graph_view::GraphView;
use benodb::core::table::graph::GraphNeighborhoodOptions;
use tempfile::tempdir;

fn edges(edges: &[(u64, u64)]) -> RecordBatch {
    let src: Vec<u64> = edges.iter().map(|(s, _)| *s).collect();
    let dst: Vec<u64> = edges.iter().map(|(_, d)| *d).collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("source", DataType::UInt64, false),
        Field::new("target", DataType::UInt64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from(src)),
            Arc::new(UInt64Array::from(dst)),
        ],
    )
    .expect("edges batch")
}

async fn graph_index_checksums(table: &Table) -> Vec<(String, String)> {
    table
        .list_data_files_async()
        .await
        .unwrap_or_default()
        .into_iter()
        .flat_map(|f| f.index_files)
        .filter(|i| i.index_category == "graph_v2")
        .map(|i| (i.index_id, i.index_checksum.unwrap_or_default()))
        .collect()
}

#[tokio::test]
async fn edge_csr_is_forward_reverse_and_incremental_on_append() -> anyhow::Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let schema = Arc::new(Schema::new(vec![
        Field::new("source", DataType::UInt64, false),
        Field::new("target", DataType::UInt64, false),
    ]));
    let table = Table::create_async(uri, schema).await?;

    // Declaring the edge table materialises forward (source) + reverse (target)
    // CSR overlays in core, from every surface.
    let mut props = HashMap::new();
    props.insert("table_type".to_string(), "edge".to_string());
    props.insert("src_col".to_string(), "source".to_string());
    props.insert("dst_col".to_string(), "target".to_string());
    table.set_properties_async(props).await?;

    // First commit: one segment with edges 1->2, 2->3.
    table.write_async(vec![edges(&[(1, 2), (2, 3)])]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    let fwd = table
        .load_graph_index("source")
        .await?
        .expect("forward CSR on source");
    let rev = table
        .load_graph_index("target")
        .await?
        .expect("reverse CSR on target");
    assert_eq!(fwd.segments.len(), 1);
    assert_eq!(rev.segments.len(), 1);
    assert!(rev.segments[0].get_neighbors(3).contains(&2));
    let first_checksums = graph_index_checksums(&table).await;
    assert!(
        first_checksums.len() >= 6,
        "expected 3 CSR blobs (offsets/edges/dict) for forward and reverse, got {}",
        first_checksums.len()
    );

    // Second commit: append 3->4, 4->5. Only the new segment should get CSR.
    table.write_async(vec![edges(&[(3, 4), (4, 5)])]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    let fwd = table
        .load_graph_index("source")
        .await?
        .expect("forward CSR after append");
    assert_eq!(
        fwd.segments.len(),
        2,
        "each append adds its own CSR segment"
    );
    let rev = table
        .load_graph_index("target")
        .await?
        .expect("reverse CSR after append");
    assert_eq!(rev.segments.len(), 2);

    // The first segment's CSR artifacts were not rebuilt by the append.
    let after = graph_index_checksums(&table).await;
    for entry in &first_checksums {
        assert!(
            after.contains(entry),
            "append rebuilt a pre-existing CSR artifact: {entry:?}"
        );
    }

    // Both batches are visible: forward reachability 1->2 and 4->5.
    let reach = table
        .graph_neighborhood(&GraphNeighborhoodOptions {
            seeds: vec![1],
            hops: 1,
            directed: true,
            graph_column: Some("source".to_string()),
            ..Default::default()
        })
        .await?;
    assert!(reach.contains(&2));
    let reach2 = table
        .graph_neighborhood(&GraphNeighborhoodOptions {
            seeds: vec![4],
            hops: 1,
            directed: true,
            graph_column: Some("source".to_string()),
            ..Default::default()
        })
        .await?;
    assert!(reach2.contains(&5));

    // Undirected traversal from 5 finds its predecessor 4 via the reverse CSR.
    let back = table
        .graph_neighborhood(&GraphNeighborhoodOptions {
            seeds: vec![5],
            hops: 1,
            directed: false,
            graph_column: Some("source".to_string()),
            ..Default::default()
        })
        .await?;
    assert!(
        back.contains(&4),
        "undirected graph_neighborhood did not use the reverse CSR on the target column: {back:?}"
    );
    Ok(())
}
