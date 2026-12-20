// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! #118: the BM25 analyzer is a table property (`analyzer`, `stopwords`):
//! BM25 builds and queries honour the declared analyzer without a per-call
//! override, unknown analyzer names are rejected, and metadata that disagrees
//! with an existing index fails closed.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::StringArray;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::core::manifest::IndexAlgorithm;
use benodb::core::search::KeywordSearchParams;
use benodb::core::table::properties::declared_analyzer;
use benodb::Table;
use tempfile::tempdir;

#[test]
fn declared_analyzer_normalizes_and_rejects_unknown() {
    let props = |k: &str, v: &str| {
        let mut m = HashMap::new();
        m.insert(k.to_string(), v.to_string());
        m
    };
    assert_eq!(
        declared_analyzer(&props("analyzer", "english")).unwrap(),
        Some("analyzer:english".to_string())
    );
    assert_eq!(
        declared_analyzer(&props("analyzer", "analyzer:standard")).unwrap(),
        Some("analyzer:standard".to_string())
    );
    assert_eq!(declared_analyzer(&HashMap::new()).unwrap(), None);
    assert!(declared_analyzer(&props("analyzer", "bogus")).is_err());
    assert!(declared_analyzer(&props("stopwords", "fr")).is_err());
    let mut both = props("analyzer", "english");
    both.insert("stopwords".into(), "en".into());
    assert_eq!(
        declared_analyzer(&both).unwrap(),
        Some("analyzer:english".to_string())
    );
}

async fn text_table(docs: Vec<&str>) -> anyhow::Result<(tempfile::TempDir, Arc<Table>)> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "content",
        DataType::Utf8,
        false,
    )]));
    let table = Arc::new(Table::create_async(uri, schema.clone()).await?);
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(docs))])?;
    table.write_async(vec![batch]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;
    Ok((dir, table))
}

#[tokio::test]
async fn analyzer_property_round_trips_and_rejects_unknown() -> anyhow::Result<()> {
    let (_dir, table) = text_table(vec!["alpha beta"]).await?;

    let mut props = HashMap::new();
    props.insert("analyzer".to_string(), "standard".to_string());
    table.set_properties_async(props).await?;
    let stored = table.properties_async().await?;
    assert_eq!(
        stored.get("analyzer").map(String::as_str),
        Some("analyzer:standard"),
        "the property is canonicalized to its registry name"
    );

    let mut bad = HashMap::new();
    bad.insert("analyzer".to_string(), "nonsense".to_string());
    assert!(
        table.set_properties_async(bad).await.is_err(),
        "an unknown analyzer must be rejected"
    );
    let still = table.properties_async().await?;
    assert_eq!(
        still.get("analyzer").map(String::as_str),
        Some("analyzer:standard")
    );
    Ok(())
}

#[tokio::test]
async fn bm25_build_honors_table_analyzer_and_mismatch_fails_closed() -> anyhow::Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "content",
        DataType::Utf8,
        false,
    )]));
    let table = Arc::new(Table::create_async(uri, schema.clone()).await?);

    // Declare the analyzer before adding the BM25 index.
    let mut props = HashMap::new();
    props.insert("analyzer".to_string(), "standard".to_string());
    table.set_properties_async(props).await?;

    // No per-index tokenizer: the table property must drive the build.
    table
        .add_index(
            "content".to_string(),
            IndexAlgorithm::Bm25 {
                tokenizer: String::new(),
                k1: 1.2,
                b: 0.75,
            },
        )
        .await?;
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(StringArray::from(vec![
            "the quick brown fox",
            "lazy dog",
        ]))],
    )?;
    table.write_async(vec![batch]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;

    // `analyzer:standard` keeps stop words, so "the" matches row 0.
    let hits = table
        .execute_keyword_search_as_scored(KeywordSearchParams::new("content", "the"))
        .await?;
    assert!(
        !hits.is_empty(),
        "the declared standard analyzer was not used for the BM25 build/query"
    );

    // Changing the property to a different analyzer while the index still
    // records `analyzer:standard` must fail closed.
    let mut conflicting = HashMap::new();
    conflicting.insert("analyzer".to_string(), "english".to_string());
    assert!(
        table.set_properties_async(conflicting).await.is_err(),
        "analyzer property must not silently disagree with the existing index"
    );

    // An explicit index tokenizer that disagrees with the property is rejected.
    let mut conflicting2 = HashMap::new();
    conflicting2.insert(
        "content".to_string(),
        vec![IndexAlgorithm::Bm25 {
            tokenizer: "analyzer:english".to_string(),
            k1: 1.2,
            b: 0.75,
        }],
    );
    assert!(
        table.set_index_columns(conflicting2).await.is_err(),
        "an explicit BM25 tokenizer that disagrees with the table analyzer must be rejected"
    );
    Ok(())
}
