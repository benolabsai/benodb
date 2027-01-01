// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! #151: derived BM25 query structures (a `term -> (batch, row)` dictionary
//! plus decoded doc-lengths) are cached per inverted index and reused across
//! queries, and an omitted BM25 tokenizer defaults to the engine's
//! `analyzer:english` (stop-word removal) rather than the plain standard
//! tokenizer.

use std::sync::Arc;

use arrow::array::StringArray;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use benodb::core::cache::BM25_DOC_STATS_CACHE;
use benodb::core::manifest::IndexAlgorithm;
use benodb::core::search::KeywordSearchParams;
use tempfile::tempdir;

async fn bm25_table(
    tokenizer: &str,
    docs: Vec<&str>,
) -> anyhow::Result<(tempfile::TempDir, Arc<Table>)> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "content",
        DataType::Utf8,
        false,
    )]));
    let table = Arc::new(Table::create_async(uri, schema.clone()).await?);
    table
        .add_index(
            "content".to_string(),
            IndexAlgorithm::Bm25 {
                tokenizer: tokenizer.to_string(),
                k1: 1.2,
                b: 0.75,
            },
        )
        .await?;
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(docs))])?;
    table.write_async(vec![batch]).await?;
    table.commit_async().await?;
    table.wait_for_background_tasks_async().await?;
    Ok((dir, table))
}

#[tokio::test]
async fn bm25_aux_cache_is_populated_and_reused() -> anyhow::Result<()> {
    let (_dir, table) = bm25_table(
        "",
        vec!["quick brown fox", "brown lazy dog", "database engine"],
    )
    .await?;

    BM25_DOC_STATS_CACHE.invalidate_all();
    BM25_DOC_STATS_CACHE.run_pending_tasks().await;

    let params = KeywordSearchParams {
        column: "content".to_string(),
        query: "brown".to_string(),
        ..Default::default()
    };
    let first = table
        .execute_keyword_search_as_scored(params.clone())
        .await?;
    assert_eq!(first.len(), 2, "brown appears in two documents");

    BM25_DOC_STATS_CACHE.run_pending_tasks().await;
    assert!(
        BM25_DOC_STATS_CACHE.entry_count() >= 1,
        "the derived term dictionary / doc-lengths must be cached after a query"
    );

    // A second query is served from the cached derived structures and returns
    // the same rows with the same scores.
    let second = table.execute_keyword_search_as_scored(params).await?;
    let mut a: Vec<u32> = first.iter().map(|r| r.row_id).collect();
    let mut b: Vec<u32> = second.iter().map(|r| r.row_id).collect();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
    for (x, y) in first.iter().zip(second.iter()) {
        assert!(
            (x.score - y.score).abs() < 1e-6,
            "score changed across cached queries"
        );
    }

    Ok(())
}

#[tokio::test]
async fn omitted_bm25_tokenizer_defaults_to_the_english_analyzer() -> anyhow::Result<()> {
    let (_dir, table) = bm25_table(
        "",
        vec![
            "the quick brown fox jumps over the lazy dog",
            "database storage engine",
        ],
    )
    .await?;

    // "the" is an English stop word: the query produces no tokens.
    let stop_only = table
        .execute_keyword_search_as_scored(KeywordSearchParams {
            column: "content".to_string(),
            query: "the".to_string(),
            ..Default::default()
        })
        .await?;
    assert!(
        stop_only.is_empty(),
        "the default analyzer drops stop words, so a stop-word-only query matches nothing"
    );

    // "the fox" reduces to "fox" and finds the first document.
    let hit = table
        .execute_keyword_search_as_scored(KeywordSearchParams {
            column: "content".to_string(),
            query: "the fox".to_string(),
            ..Default::default()
        })
        .await?;
    assert_eq!(hit.len(), 1, "only the first document mentions 'fox'");

    Ok(())
}
