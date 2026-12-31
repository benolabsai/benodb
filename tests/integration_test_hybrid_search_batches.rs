// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Covers `Table::hybrid_search_batches`, the entry point behind the Trino
//! `system.hybrid_search` table function and its JNI shim.
//!
//! The Java-side tests prove the SQL surface; this proves the engine contract:
//! vector and BM25 results are fused with RRF and the hydrated rows carry an
//! `rrf_score` column. Keeping it here means a regression in the fusion or the
//! column rename fails without needing a JVM.

use anyhow::Result;
use arrow::array::{
    Array, Float32Array, Float32Builder, Int64Array, ListBuilder, StringArray, UInt32Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use benodb::Table;
use benodb::core::index::VectorValue;
use benodb::core::manifest::IndexAlgorithm;
use benodb::core::planner::VectorSearchParams;
use benodb::core::search::{ArmStatus, HybridSearchConfig, KeywordSearchParams};
use std::sync::Arc;
use tokio::sync::Mutex;

/// `rebuild_index` clears the process-global index/manifest caches, so tests
/// that build indexes must not run concurrently: one test's rebuild can evict
/// another's freshly-built index between its cache lookup and its search, and
/// the search then returns no candidates. Serialize the index-building tests.
static SERIAL: Mutex<()> = Mutex::const_new(());

fn hydrated_ids(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| {
            let ids = batch
                .column_by_name("id")
                .expect("id column")
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id is Int64");
            (0..ids.len()).map(|i| ids.value(i)).collect::<Vec<_>>()
        })
        .collect()
}

fn sample_batch() -> RecordBatch {
    let ids = Int64Array::from(vec![1, 2, 3]);
    let titles = StringArray::from(vec!["graph rag", "vector search", "graph database"]);

    let mut embedding = ListBuilder::new(Float32Builder::new());
    for vector in [[1.0f32, 0.0f32], [0.0, 1.0], [0.9, 0.1]] {
        embedding.values().append_value(vector[0]);
        embedding.values().append_value(vector[1]);
        embedding.append(true);
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("title", DataType::Utf8, false),
        Field::new(
            "embedding",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            false,
        ),
    ]));

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ids),
            Arc::new(titles),
            Arc::new(embedding.finish()),
        ],
    )
    .expect("sample batch")
}

#[tokio::test]
async fn hybrid_search_batches_fuses_vector_and_keyword() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());

    let table = Table::new_async(uri).await?;
    table.write_async(vec![sample_batch()]).await?;
    table.commit_async().await?;

    table
        .add_index("embedding".to_string(), IndexAlgorithm::hnsw())
        .await?;
    table
        .add_index(
            "title".to_string(),
            IndexAlgorithm::Bm25 {
                k1: 1.2,
                b: 0.75,
                tokenizer: "standard".to_string(),
            },
        )
        .await?;
    // Index building is a separate phase; without this the search below can run
    // against an unbuilt index. rebuild_index takes a column (the JNI
    // `build_index('all')` form maps to recovery, not to a column named "all").
    table.rebuild_index("embedding".to_string()).await?;
    table.rebuild_index("title".to_string()).await?;

    let batches = table
        .hybrid_search_batches("title", "graph", "embedding", vec![1.0, 0.0], 2, 60.0)
        .await?;

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert!(rows >= 1, "expected at least one fused row, got {rows}");
    assert!(
        rows <= 2,
        "k=2 must cap the fused result set, got {rows} rows"
    );

    // The connector renames the engine's `distance` column to `rrf_score`; the
    // engine method must already expose the fused score under that name.
    let schema = batches[0].schema();
    let score_index = schema
        .index_of("rrf_score")
        .expect("rrf_score column should be present");
    let scores = batches[0].column(score_index);
    assert!(!scores.is_empty(), "rrf_score should have a value per row");

    // Per-arm provenance columns travel with the fused rows.
    for column in [
        "dense_score",
        "dense_rank",
        "bm25_score",
        "bm25_rank",
        "provenance",
    ] {
        assert!(
            schema.index_of(column).is_ok(),
            "hybrid batches must expose the {column} column"
        );
    }

    Ok(())
}

#[tokio::test]
async fn hybrid_search_outcome_reports_per_arm_scores_and_ranks() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;

    let dense = VectorSearchParams::new("embedding", VectorValue::Float32(vec![1.0, 0.0]), 4);
    let keyword = KeywordSearchParams::new("title", "graph");
    let rows = table
        .hybrid_search_outcome_filtered(
            Some(dense),
            Some(keyword),
            3,
            &HybridSearchConfig::default(),
            None,
        )
        .await?;

    assert_eq!(rows.outcome.arms.dense.status, ArmStatus::Ok);
    assert_eq!(rows.outcome.arms.bm25.status, ArmStatus::Ok);
    assert!(rows.outcome.arms.dense.candidate_count > 0);
    assert!(rows.outcome.arms.bm25.candidate_count > 0);
    assert!(rows.outcome.arms.dense.error.is_none());
    assert!(rows.outcome.arms.bm25.error.is_none());
    assert_eq!(
        rows.outcome.snapshot_version,
        rows.outcome.arms.snapshot_version
    );
    assert!(rows.outcome.arms.snapshot_version > 0);
    assert!(!rows.batches.is_empty());

    let batch = &rows.batches[0];
    let schema = batch.schema();
    for column in [
        "rrf_score",
        "dense_score",
        "dense_rank",
        "bm25_score",
        "bm25_rank",
        "provenance",
    ] {
        assert!(
            schema.index_of(column).is_ok(),
            "missing hybrid column {column}"
        );
    }

    let rrf = batch
        .column_by_name("rrf_score")
        .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
        .expect("rrf_score is Float32");
    let dense_rank = batch
        .column_by_name("dense_rank")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .expect("dense_rank is UInt32");
    let bm25_rank = batch
        .column_by_name("bm25_rank")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .expect("bm25_rank is UInt32");
    let provenance = batch
        .column_by_name("provenance")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .expect("provenance is Utf8");

    // Fused order is descending by rrf_score and agrees with FusedResult.
    for i in 1..batch.num_rows() {
        assert!(
            rrf.value(i - 1) >= rrf.value(i),
            "rows must be sorted by rrf_score descending"
        );
    }
    assert_eq!(batch.num_rows(), rows.outcome.results.len());
    for (i, fused) in rows.outcome.results.iter().enumerate() {
        let prov = provenance.value(i);
        assert!(
            matches!(prov, "dense" | "bm25" | "dense+bm25"),
            "unexpected provenance {prov}"
        );
        if !dense_rank.is_null(i) {
            assert!(dense_rank.value(i) >= 1, "dense_rank is 1-indexed");
        }
        if !bm25_rank.is_null(i) {
            assert!(bm25_rank.value(i) >= 1, "bm25_rank is 1-indexed");
        }
        if prov == "dense+bm25" {
            assert!(!dense_rank.is_null(i) && !bm25_rank.is_null(i));
            assert!((rrf.value(i) - fused.rrf_score).abs() < 1e-6);
        }
    }

    Ok(())
}

#[tokio::test]
async fn dense_arm_failure_falls_back_to_bm25_with_rrf_scores() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;

    // A vector search against a non-existent column errors inside the dense
    // arm; the lexical arm must still answer the query.
    let dense =
        VectorSearchParams::new("missing_embedding", VectorValue::Float32(vec![1.0, 0.0]), 4);
    let keyword = KeywordSearchParams::new("title", "graph");
    let rows = table
        .hybrid_search_outcome_filtered(
            Some(dense),
            Some(keyword),
            3,
            &HybridSearchConfig::default(),
            None,
        )
        .await?;

    assert_eq!(rows.outcome.arms.dense.status, ArmStatus::Failed);
    assert!(rows.outcome.arms.dense.error.is_some());
    assert_eq!(rows.outcome.arms.dense.candidate_count, 0);
    assert_eq!(rows.outcome.arms.bm25.status, ArmStatus::Ok);
    assert!(!rows.batches.is_empty(), "lexical rows must survive");

    let batch = &rows.batches[0];
    let rrf = batch
        .column_by_name("rrf_score")
        .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
        .expect("rrf_score is Float32");
    let dense_score = batch
        .column_by_name("dense_score")
        .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
        .expect("dense_score is Float32");
    let dense_rank = batch
        .column_by_name("dense_rank")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .expect("dense_rank is UInt32");
    let bm25_rank = batch
        .column_by_name("bm25_rank")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .expect("bm25_rank is UInt32");
    let provenance = batch
        .column_by_name("provenance")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .expect("provenance is Utf8");

    for i in 0..batch.num_rows() {
        assert!(dense_score.is_null(i), "failed dense arm has no score");
        assert!(dense_rank.is_null(i), "failed dense arm has no rank");
        assert!(!bm25_rank.is_null(i), "BM25 rank is present");
        assert_eq!(provenance.value(i), "bm25");
        let rank = bm25_rank.value(i) as f32;
        let expected = 1.0 / (60.0 + rank);
        assert!(
            (rrf.value(i) - expected).abs() < 1e-6,
            "fallback score must use the same RRF formula"
        );
    }

    Ok(())
}

#[tokio::test]
async fn both_arms_failing_returns_combined_error() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;

    let dense =
        VectorSearchParams::new("missing_embedding", VectorValue::Float32(vec![1.0, 0.0]), 4);
    let keyword = KeywordSearchParams::new("missing_title", "graph");
    let result = table
        .hybrid_search_outcome_filtered(
            Some(dense),
            Some(keyword),
            3,
            &HybridSearchConfig::default(),
            None,
        )
        .await;

    let err = result.expect_err("both arms failing must be an error, not empty Ok");
    let message = err.to_string();
    assert!(
        message.contains("dense"),
        "error names dense arm: {message}"
    );
    assert!(message.contains("bm25"), "error names bm25 arm: {message}");
    assert!(
        message.contains("missing_embedding"),
        "error names dense column: {message}"
    );
    assert!(
        message.contains("missing_title"),
        "error names bm25 column: {message}"
    );

    Ok(())
}

#[tokio::test]
async fn missing_keyword_column_falls_back_to_dense() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;

    let dense = VectorSearchParams::new("embedding", VectorValue::Float32(vec![1.0, 0.0]), 4);
    let keyword = KeywordSearchParams::new("missing_title", "graph");
    let rows = table
        .hybrid_search_outcome_filtered(
            Some(dense),
            Some(keyword),
            3,
            &HybridSearchConfig::default(),
            None,
        )
        .await?;

    assert_eq!(rows.outcome.arms.bm25.status, ArmStatus::Failed);
    let error = rows
        .outcome
        .arms
        .bm25
        .error
        .as_deref()
        .expect("failed bm25 arm records an error");
    assert!(
        error.contains("missing_title"),
        "error names missing column: {error}"
    );
    assert_eq!(rows.outcome.arms.bm25.candidate_count, 0);
    assert_eq!(rows.outcome.arms.dense.status, ArmStatus::Ok);
    assert!(!rows.batches.is_empty(), "dense rows must survive");

    let batch = &rows.batches[0];
    let provenance = batch
        .column_by_name("provenance")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .expect("provenance is Utf8");
    let dense_rank = batch
        .column_by_name("dense_rank")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .expect("dense_rank is UInt32");
    let bm25_rank = batch
        .column_by_name("bm25_rank")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .expect("bm25_rank is UInt32");

    for i in 0..batch.num_rows() {
        assert!(!dense_rank.is_null(i), "dense rank is present");
        assert!(bm25_rank.is_null(i), "failed bm25 arm has no rank");
        assert_eq!(provenance.value(i), "dense");
    }

    Ok(())
}

async fn table_with_indexes() -> Result<(tempfile::TempDir, Table)> {
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());

    let table = Table::new_async(uri).await?;
    table.write_async(vec![sample_batch()]).await?;
    table.commit_async().await?;
    table
        .add_index("embedding".to_string(), IndexAlgorithm::hnsw())
        .await?;
    table
        .add_index(
            "title".to_string(),
            IndexAlgorithm::Bm25 {
                k1: 1.2,
                b: 0.75,
                tokenizer: "standard".to_string(),
            },
        )
        .await?;
    table.rebuild_index("embedding".to_string()).await?;
    table.rebuild_index("title".to_string()).await?;
    Ok((dir, table))
}

#[tokio::test]
async fn hybrid_search_filter_is_pushed_down() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;

    let batches = table
        .hybrid_search_batches_filtered(
            "title",
            "graph",
            "embedding",
            vec![1.0, 0.0],
            3,
            60.0,
            Some("id = 2"),
        )
        .await?;

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert!(rows >= 1, "filter should keep the matching row, got {rows}");

    // Every surviving row must satisfy the predicate: the filter is applied
    // during candidate generation, not as a post-filter that could return
    // fewer rows than k.
    for batch in &batches {
        let ids = batch
            .column_by_name("id")
            .expect("hydrated rows carry the payload columns")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id is Int64");
        for row in 0..ids.len() {
            assert_eq!(ids.value(row), 2, "filtered row escaped the predicate");
        }
    }

    Ok(())
}

#[tokio::test]
async fn hybrid_search_rejects_malformed_filter_without_panicking() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;

    // Connector-supplied predicates are untrusted input: malformed SQL must come
    // back as an error, never as a panic (this is also covered by the
    // `connector_inputs` fuzz target).
    for predicate in ["id =", "))(", "id = = 2", "SELECT", "id IN ("] {
        let result = table
            .hybrid_search_batches_filtered(
                "title",
                "graph",
                "embedding",
                vec![1.0, 0.0],
                3,
                60.0,
                Some(predicate),
            )
            .await;
        assert!(
            result.is_err(),
            "malformed filter {predicate:?} should be rejected, got {:?}",
            result.map(|batches| batches.iter().map(|b| b.num_rows()).sum::<usize>())
        );
    }

    Ok(())
}

#[tokio::test]
async fn residual_filter_drops_rows_without_reordering_fused_results() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;
    let dense = || VectorSearchParams::new("embedding", VectorValue::Float32(vec![1.0, 0.0]), 4);
    let keyword = || KeywordSearchParams::new("title", "graph");

    let unfiltered = table
        .hybrid_search_outcome_filtered(
            Some(dense()),
            Some(keyword()),
            3,
            &HybridSearchConfig::default(),
            None,
        )
        .await?;
    let unfiltered_ids: Vec<i64> = unfiltered
        .batches
        .iter()
        .flat_map(|batch| {
            let ids = batch
                .column_by_name("id")
                .expect("id column")
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id is Int64");
            (0..ids.len()).map(|i| ids.value(i)).collect::<Vec<_>>()
        })
        .collect();
    assert!(
        unfiltered_ids.len() >= 2,
        "fixture needs multiple fused rows"
    );

    let filtered = table
        .hybrid_search_outcome_filtered(
            Some(dense()),
            Some(keyword()),
            3,
            &HybridSearchConfig::default(),
            Some("id >= 2"),
        )
        .await?;
    let filtered_ids: Vec<i64> = filtered
        .batches
        .iter()
        .flat_map(|batch| {
            let ids = batch
                .column_by_name("id")
                .expect("id column")
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id is Int64");
            (0..ids.len()).map(|i| ids.value(i)).collect::<Vec<_>>()
        })
        .collect();
    let expected: Vec<i64> = unfiltered_ids
        .iter()
        .copied()
        .filter(|id| *id >= 2)
        .collect();

    assert_eq!(
        filtered.outcome.results.len(),
        unfiltered.outcome.results.len(),
        "outcome.results stays the pre-filter fused candidate list"
    );
    assert!(
        filtered_ids.len() < unfiltered_ids.len(),
        "residual filter must drop at least one row"
    );
    assert_eq!(
        filtered_ids, expected,
        "surviving rows keep their original fused order after drops"
    );
    Ok(())
}

#[tokio::test]
async fn residual_filter_can_underfill_after_fused_limit() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;
    let dense = || VectorSearchParams::new("embedding", VectorValue::Float32(vec![1.0, 0.0]), 4);
    let keyword = || KeywordSearchParams::new("title", "graph");
    let limit = 2;

    let unfiltered = table
        .hybrid_search_outcome_filtered(
            Some(dense()),
            Some(keyword()),
            limit,
            &HybridSearchConfig::default(),
            None,
        )
        .await?;
    let unfiltered_ids = hydrated_ids(&unfiltered.batches);
    assert_eq!(unfiltered.outcome.results.len(), limit);
    assert_eq!(unfiltered_ids.len(), limit);
    let top_id = unfiltered_ids[0];

    let predicate = format!("id != {top_id}");
    let filtered = table
        .hybrid_search_outcome_filtered(
            Some(dense()),
            Some(keyword()),
            limit,
            &HybridSearchConfig::default(),
            Some(&predicate),
        )
        .await?;

    assert_eq!(
        filtered.outcome.results.len(),
        limit,
        "outcome.results keeps the post-fusion top-k before residual filtering"
    );
    let filtered_ids = hydrated_ids(&filtered.batches);
    assert!(
        filtered_ids.len() < limit,
        "residual filter drops a fused top-k row after the limit was chosen"
    );
    assert!(
        !filtered_ids.contains(&top_id),
        "residual filter must drop the excluded top row"
    );

    Ok(())
}

#[tokio::test]
async fn hybrid_search_batches_filtered_preserves_fused_order() -> Result<()> {
    let _guard = SERIAL.lock().await;
    let (_dir, table) = table_with_indexes().await?;

    let unfiltered = table
        .hybrid_search_batches("title", "graph", "embedding", vec![1.0, 0.0], 3, 60.0)
        .await?;
    let unfiltered_ids = hydrated_ids(&unfiltered);
    assert!(
        unfiltered_ids.len() >= 2,
        "fixture needs multiple fused rows"
    );
    let expected: Vec<i64> = unfiltered_ids
        .iter()
        .copied()
        .filter(|id| *id >= 2)
        .collect();
    assert!(!expected.is_empty(), "filter must keep at least one row");

    let filtered = table
        .hybrid_search_batches_filtered(
            "title",
            "graph",
            "embedding",
            vec![1.0, 0.0],
            3,
            60.0,
            Some("id >= 2"),
        )
        .await?;
    let filtered_ids = hydrated_ids(&filtered);
    assert!(
        filtered_ids.iter().all(|id| *id >= 2),
        "hybrid_search_batches_filtered must return only matching rows"
    );
    assert_eq!(
        filtered_ids, expected,
        "filtered rows keep the unfiltered fused order"
    );

    Ok(())
}

#[tokio::test]
async fn invalid_rrf_k_is_rejected() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::new_async(uri).await?;

    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let config = HybridSearchConfig {
            rrf_k: Some(bad),
            ..Default::default()
        };
        let result = table
            .hybrid_search_outcome_filtered(
                Some(VectorSearchParams::new(
                    "embedding",
                    VectorValue::Float32(vec![1.0, 0.0]),
                    4,
                )),
                Some(KeywordSearchParams::new("title", "graph")),
                3,
                &config,
                None,
            )
            .await;
        let err = result.expect_err("invalid rrf_k must be an error");
        assert!(
            err.to_string().contains("rrf_k"),
            "error should name rrf_k, got: {err}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn hybrid_search_with_zero_k_returns_nothing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());

    let table = Table::new_async(uri).await?;
    table.write_async(vec![sample_batch()]).await?;
    table.commit_async().await?;

    let batches = table
        .hybrid_search_batches("title", "graph", "embedding", vec![1.0, 0.0], 0, 60.0)
        .await?;
    assert!(batches.is_empty(), "k=0 must short-circuit to no batches");

    Ok(())
}
