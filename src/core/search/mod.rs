// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

pub mod rrf;

use crate::core::manifest::{Manifest, ManifestEntry};
use crate::core::planner::{FilterExpr, VectorSearchParams};
use crate::core::table::Table;
use anyhow::Result;
use arrow::record_batch::RecordBatch;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;

pub use rrf::{FusedResult, HybridProvenance, ReciprocalRankFusion, ScoredResult, validate_rrf_k};

/// Default RRF smoothing constant when the caller does not override it.
pub const DEFAULT_RRF_K: f32 = 60.0;

/// Configuration for a hybrid retrieval call.
///
/// * `rrf_k` — RRF smoothing constant; `None` resolves to [`DEFAULT_RRF_K`].
///   Explicit values must be finite and greater than zero.
/// * `dense_k` — candidate count requested from the dense arm; `None`
///   defaults to `2 * limit` (saturating), matching the BM25 arm.
/// * `bm25_k` — number of BM25 hits that enter RRF; `None` defaults to
///   `2 * limit` (saturating). This cap is applied by the hybrid coordinator
///   only; the keyword-only `KeywordSearchParams` / `keyword_search_index`
///   path keeps its existing limit behavior (follow-up).
#[derive(Debug, Clone, Default)]
pub struct HybridSearchConfig {
    pub rrf_k: Option<f32>,
    pub dense_k: Option<usize>,
    pub bm25_k: Option<usize>,
}

impl HybridSearchConfig {
    /// Resolve and validate the effective RRF smoothing constant.
    pub fn resolved_rrf_k(&self) -> Result<f32> {
        validate_rrf_k(self.rrf_k.unwrap_or(DEFAULT_RRF_K))
    }
}

/// Completion state of one retrieval arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmStatus {
    Ok,
    Failed,
    Skipped,
}

/// Per-arm execution metadata: whether the arm ran, how long it took, how many
/// candidates it contributed to RRF, and the error if it failed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmOutcome {
    pub status: ArmStatus,
    pub latency_ms: f64,
    pub candidate_count: usize,
    pub error: Option<String>,
}

impl ArmOutcome {
    pub fn ok(latency_ms: f64, candidate_count: usize) -> Self {
        Self {
            status: ArmStatus::Ok,
            latency_ms,
            candidate_count,
            error: None,
        }
    }

    pub fn failed(latency_ms: f64, error: impl Into<String>) -> Self {
        Self {
            status: ArmStatus::Failed,
            latency_ms,
            candidate_count: 0,
            error: Some(error.into()),
        }
    }

    pub fn skipped() -> Self {
        Self {
            status: ArmStatus::Skipped,
            latency_ms: 0.0,
            candidate_count: 0,
            error: None,
        }
    }

    pub fn is_failed(&self) -> bool {
        self.status == ArmStatus::Failed
    }
}

/// Outcomes for the two hybrid arms in a fixed shape (deterministic JSON key
/// order and no map lookups on the result path).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridArmOutcomes {
    pub dense: ArmOutcome,
    pub bm25: ArmOutcome,
    pub snapshot_version: u64,
}

/// Result of a hybrid retrieval: fused rows plus the execution outcome and the
/// pinned snapshot the rows were produced from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridSearchOutcome {
    pub results: Vec<FusedResult>,
    pub arms: HybridArmOutcomes,
    /// Manifest version both arms and the row hydration read against.
    pub snapshot_version: u64,
    #[serde(skip)]
    pub(crate) manifest: Arc<Manifest>,
    #[serde(skip)]
    pub(crate) all_entries: Arc<Vec<ManifestEntry>>,
}

impl HybridSearchOutcome {
    /// Outcome for a short-circuited query (e.g. `k == 0`): no results, both
    /// arms skipped, no snapshot read.
    pub(crate) fn empty() -> Self {
        Self {
            results: Vec::new(),
            arms: HybridArmOutcomes {
                dense: ArmOutcome::skipped(),
                bm25: ArmOutcome::skipped(),
                snapshot_version: 0,
            },
            snapshot_version: 0,
            manifest: Arc::new(Manifest::default()),
            all_entries: Arc::new(Vec::new()),
        }
    }
}

/// Hydrated hybrid search output: the row batches (carrying `rrf_score`,
/// per-arm score/rank columns, and `provenance`) together with the arm outcome
/// metadata and pinned snapshot version.
#[derive(Debug, Clone)]
pub struct HybridSearchRows {
    pub batches: Vec<RecordBatch>,
    pub outcome: HybridSearchOutcome,
}

/// Coordinates multi-path search (Hybrid Search).
pub struct HybridSearchCoordinator {
    rrf: ReciprocalRankFusion,
}

impl Default for HybridSearchCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl HybridSearchCoordinator {
    pub fn new() -> Self {
        Self {
            rrf: ReciprocalRankFusion::default(),
        }
    }

    /// Execute search across multiple indexes and fuse results using RRF.
    ///
    /// The dense and BM25 arms run concurrently against one pinned manifest
    /// snapshot, so a concurrent commit cannot mix rows from two versions. Any
    /// arm that errors or panics is recorded as `Failed`; the surviving arm
    /// still returns rows, scored through the same RRF formula (the failed arm
    /// contributes an empty list). If every requested arm fails, the combined
    /// error is returned instead of an empty success.
    pub async fn execute_hybrid(
        &self,
        table: &Table,
        filter: Option<&FilterExpr>,
        vector_params: Option<VectorSearchParams>,
        keyword_params: Option<KeywordSearchParams>,
        limit: usize,
        config: &HybridSearchConfig,
    ) -> Result<HybridSearchOutcome> {
        let rrf_k = config.resolved_rrf_k()?;
        let dense_requested = vector_params.is_some();
        let bm25_requested = keyword_params.is_some();
        if !dense_requested && !bm25_requested {
            return Ok(HybridSearchOutcome::empty());
        }

        // Pin one snapshot for both arms (and later hydration).
        let (manifest, all_entries, version) = table
            .manifest_manager()
            .load_latest_full_arc_pruned(filter)
            .await?;

        // Symmetric candidate caps: both arms over-fetch the same default
        // (`2 * limit`, saturating), independent of the tiny `vp.k` a caller
        // may have used before hybrid fusion.
        let (dense_cap, bm25_cap) = resolved_arm_caps(limit, config);

        let dense_handle = vector_params.map(|mut vp| {
            vp.k = dense_cap;
            let table_clone = table.clone();
            let vector_filter = filter.cloned();
            let arm_manifest = Arc::clone(&manifest);
            let arm_entries = Arc::clone(&all_entries);
            tokio::spawn(async move {
                let started = Instant::now();
                let res = table_clone
                    .execute_vector_search_as_scored_pinned(
                        vp,
                        vector_filter,
                        arm_manifest,
                        arm_entries,
                        version,
                    )
                    .await;
                (started.elapsed().as_secs_f64(), res)
            })
        });

        let bm25_handle = keyword_params.map(|kp| {
            let table_clone = table.clone();
            let keyword_filter = filter.cloned();
            let arm_manifest = Arc::clone(&manifest);
            let arm_entries = Arc::clone(&all_entries);
            tokio::spawn(async move {
                let started = Instant::now();
                let res = table_clone
                    .execute_keyword_search_as_scored_pinned(
                        kp,
                        keyword_filter,
                        arm_manifest,
                        arm_entries,
                    )
                    .await;
                (started.elapsed().as_secs_f64(), res)
            })
        });

        let (dense_outcome, mut dense_rows) = match dense_handle {
            Some(handle) => join_arm(handle, "dense").await,
            None => (ArmOutcome::skipped(), Vec::new()),
        };
        dense_rows.truncate(dense_cap);
        let dense_outcome = record_candidate_count(dense_outcome, dense_rows.len());

        let (bm25_outcome, mut bm25_rows) = match bm25_handle {
            Some(handle) => join_arm(handle, "bm25").await,
            None => (ArmOutcome::skipped(), Vec::new()),
        };
        bm25_rows.truncate(bm25_cap);
        let bm25_outcome = record_candidate_count(bm25_outcome, bm25_rows.len());

        let requested = usize::from(dense_requested) + usize::from(bm25_requested);
        let failed = usize::from(dense_outcome.is_failed()) + usize::from(bm25_outcome.is_failed());
        if failed > 0 && failed == requested {
            let dense_err = dense_outcome
                .error
                .clone()
                .unwrap_or_else(|| "dense arm failed".to_string());
            let bm25_err = bm25_outcome
                .error
                .clone()
                .unwrap_or_else(|| "bm25 arm failed".to_string());
            let detail = match (dense_requested, bm25_requested) {
                (true, true) => format!("dense: {dense_err}; bm25: {bm25_err}"),
                (true, false) => format!("dense: {dense_err}"),
                (false, true) => format!("bm25: {bm25_err}"),
                (false, false) => "no arms requested".to_string(),
            };
            return Err(anyhow::anyhow!("hybrid search failed ({detail})"));
        }

        let fused = if config.rrf_k.is_some() {
            ReciprocalRankFusion::new(rrf_k).fuse_hybrid(&dense_rows, &bm25_rows, limit)
        } else {
            self.rrf.fuse_hybrid(&dense_rows, &bm25_rows, limit)
        };

        Ok(HybridSearchOutcome {
            results: fused,
            arms: HybridArmOutcomes {
                dense: dense_outcome,
                bm25: bm25_outcome,
                snapshot_version: version,
            },
            snapshot_version: version,
            manifest,
            all_entries,
        })
    }
}

fn resolved_arm_caps(limit: usize, config: &HybridSearchConfig) -> (usize, usize) {
    let default_cap = limit.saturating_mul(2);
    (
        config.dense_k.unwrap_or(default_cap),
        config.bm25_k.unwrap_or(default_cap),
    )
}

fn record_candidate_count(outcome: ArmOutcome, count: usize) -> ArmOutcome {
    ArmOutcome {
        candidate_count: if outcome.is_failed() { 0 } else { count },
        ..outcome
    }
}

/// Await one arm task, measuring latency, recording metrics, and turning an
/// error or panic into an `ArmStatus::Failed` outcome rather than propagating.
async fn join_arm(
    handle: tokio::task::JoinHandle<(f64, Result<Vec<ScoredResult>>)>,
    arm: &'static str,
) -> (ArmOutcome, Vec<ScoredResult>) {
    match handle.await {
        Ok((latency_s, Ok(rows))) => {
            record_arm_metrics(arm, latency_s, None);
            (ArmOutcome::ok(latency_s * 1000.0, rows.len()), rows)
        }
        Ok((latency_s, Err(e))) => {
            let message = e.to_string();
            record_arm_metrics(arm, latency_s, Some("error"));
            (ArmOutcome::failed(latency_s * 1000.0, message), Vec::new())
        }
        Err(join_err) => {
            let reason = if join_err.is_panic() {
                "panic"
            } else {
                "cancelled"
            };
            let message = if join_err.is_panic() {
                format!("{arm} arm panicked: {join_err}")
            } else {
                format!("{arm} arm cancelled: {join_err}")
            };
            record_arm_metrics(arm, 0.0, Some(reason));
            (ArmOutcome::failed(0.0, message), Vec::new())
        }
    }
}

fn record_arm_metrics(arm: &'static str, latency_s: f64, failure_reason: Option<&'static str>) {
    crate::telemetry::metrics::HYBRID_ARM_LATENCY_SECONDS
        .with_label_values(&[arm])
        .observe(latency_s);
    if let Some(reason) = failure_reason {
        crate::telemetry::metrics::HYBRID_ARM_FAILURES_TOTAL
            .with_label_values(&[arm, reason])
            .inc();
    }
}

/// Parameters for BM25 Keyword Search
#[derive(Debug, Clone)]
pub struct KeywordSearchParams {
    pub column: String,
    pub query: String,
    pub k1: f32,
    pub b: f32,
    /// Optional analyzer override; defaults to the analyzer recorded in the
    /// inverted index file's metadata (writer default: `analyzer:english`).
    pub analyzer: Option<String>,
}

impl Default for KeywordSearchParams {
    fn default() -> Self {
        let p = crate::core::index::bm25::Bm25Params::default();
        Self {
            column: String::new(),
            query: String::new(),
            k1: p.k1,
            b: p.b,
            analyzer: None,
        }
    }
}

impl KeywordSearchParams {
    pub fn new(column: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            column: column.into(),
            query: query.into(),
            ..Default::default()
        }
    }

    pub fn params(&self) -> crate::core::index::bm25::Bm25Params {
        crate::core::index::bm25::Bm25Params {
            k1: self.k1,
            b: self.b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_k_resolution_rejects_invalid_values() {
        assert_eq!(
            HybridSearchConfig::default()
                .resolved_rrf_k()
                .expect("default k"),
            DEFAULT_RRF_K
        );
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let cfg = HybridSearchConfig {
                rrf_k: Some(bad),
                ..Default::default()
            };
            assert!(cfg.resolved_rrf_k().is_err(), "k={bad} must be rejected");
        }
    }

    #[test]
    fn arm_caps_default_symmetrically_and_saturate() {
        let cfg = HybridSearchConfig::default();
        assert_eq!(resolved_arm_caps(10, &cfg), (20, 20));
        assert_eq!(
            resolved_arm_caps(usize::MAX, &cfg),
            (usize::MAX, usize::MAX)
        );

        let explicit = HybridSearchConfig {
            dense_k: Some(7),
            bm25_k: Some(9),
            ..Default::default()
        };
        assert_eq!(resolved_arm_caps(10, &explicit), (7, 9));

        let dense_only = HybridSearchConfig {
            dense_k: Some(3),
            ..Default::default()
        };
        assert_eq!(resolved_arm_caps(10, &dense_only), (3, 20));
    }
}
