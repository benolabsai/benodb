// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A single search result entry from an index path.
///
/// This is the input type for each retrieval arm (dense vector search, BM25
/// keyword search). `score` is the arm's native score: a distance for HNSW
/// (lower is better) or a BM25 score (higher is better).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredResult {
    pub segment_id: String,
    pub row_id: u32,
    pub score: f32,
}

/// Which retrieval arms returned a fused row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HybridProvenance {
    /// Both the dense and BM25 arms returned the row.
    #[serde(rename = "dense+bm25")]
    DensePlusBm25,
    /// Only the dense vector arm returned the row.
    #[serde(rename = "dense")]
    Dense,
    /// Only the BM25 keyword arm returned the row.
    #[serde(rename = "bm25")]
    Bm25,
}

impl HybridProvenance {
    /// Wire/column representation: `"dense+bm25"`, `"dense"`, or `"bm25"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DensePlusBm25 => "dense+bm25",
            Self::Dense => "dense",
            Self::Bm25 => "bm25",
        }
    }
}

impl std::fmt::Display for HybridProvenance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A row produced by reciprocal rank fusion over the dense and BM25 arms.
///
/// Rank columns (`dense_rank`, `bm25_rank`) are **1-indexed**: rank 1 is the
/// arm's best hit. They are `None` when that arm did not return the row.
/// `dense_score` and `bm25_score` are the arm's native scores and are `None`
/// for an absent arm. Score directionality follows the arm: `rrf_score` and
/// `bm25_score` are higher-better, while `dense_score` is a native distance
/// (lower-better).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FusedResult {
    pub segment_id: String,
    pub row_id: u32,
    /// Fused reciprocal rank score: the sum of `1 / (k + rank)` over every arm
    /// that returned the row, where `rank` is 1-indexed.
    pub rrf_score: f32,
    /// Dense arm native score (distance) when the dense arm returned the row.
    pub dense_score: Option<f32>,
    /// 1-indexed rank within the dense arm's result list.
    pub dense_rank: Option<u32>,
    /// BM25 arm native score when the BM25 arm returned the row.
    pub bm25_score: Option<f32>,
    /// 1-indexed rank within the BM25 arm's result list.
    pub bm25_rank: Option<u32>,
    /// Which arm(s) returned this row.
    pub provenance: HybridProvenance,
}

/// Validate an RRF smoothing constant.
///
/// `k` must be finite and strictly positive. NaN, infinities, zero, and
/// negative values would produce undefined or inverted rank contributions, so
/// production entry points reject them before executing either arm.
pub fn validate_rrf_k(k: f32) -> anyhow::Result<f32> {
    if !k.is_finite() || k <= 0.0 {
        anyhow::bail!("rrf_k must be a finite number greater than 0 (got {k})");
    }
    Ok(k)
}

/// Reciprocal Rank Fusion (RRF) implementation.
///
/// For a row that appears in an arm at 1-indexed rank `r`, that arm contributes
/// `1 / (k + r)`. The fused score sums the contributions of every arm in which
/// the row appears. Ranks count accepted (non-duplicate) rows, so a row listed
/// twice by an arm keeps its first occurrence and does not consume a rank or
/// add a second contribution.
///
/// Pre-1.0 Rust API break: the old single-list `fuse` method has been removed;
/// callers use [`Self::fuse_hybrid`], which returns provenance and per-arm
/// scores/ranks alongside the fused score.
pub struct ReciprocalRankFusion {
    k: f32,
}

impl ReciprocalRankFusion {
    pub fn new(k: f32) -> Self {
        Self { k }
    }

    /// Construct an RRF instance after validating that `k` is finite and
    /// greater than zero. Production paths validate through
    /// [`HybridSearchConfig::resolved_rrf_k`](crate::core::search::HybridSearchConfig::resolved_rrf_k).
    pub fn try_new(k: f32) -> anyhow::Result<Self> {
        Ok(Self {
            k: validate_rrf_k(k)?,
        })
    }

    /// The smoothing constant `k` (default 60.0).
    pub fn k(&self) -> f32 {
        self.k
    }

    /// Set the k parameter for RRF fusion.
    pub fn with_k(mut self, k: f32) -> Self {
        self.k = k;
        self
    }

    /// Fuse the dense and BM25 arms into a single ranked list.
    ///
    /// Each input list must already be sorted by its internal score (best
    /// first). Pass an empty slice for an arm that failed, was skipped, or
    /// returned nothing: the formula is the same in every case, so a
    /// single-arm fallback still produces a true RRF score
    /// (`1 / (k + rank)` for the surviving arm).
    ///
    /// Ties on the fused score are broken deterministically by
    /// `(segment_id, row_id)` so every surface produces the same order.
    pub fn fuse_hybrid(
        &self,
        dense: &[ScoredResult],
        bm25: &[ScoredResult],
        limit: usize,
    ) -> Vec<FusedResult> {
        let mut accumulated: HashMap<(String, u32), usize> = HashMap::new();
        let mut results: Vec<FusedResult> = Vec::new();

        let mut dense_accepted: u32 = 0;
        for result in dense {
            let key = (result.segment_id.clone(), result.row_id);
            if let Some(&slot) = accumulated.get(&key) {
                if results[slot].dense_rank.is_some() {
                    // Duplicate within the arm: keep the first occurrence, do
                    // not add a second contribution or consume a rank.
                    continue;
                }
                dense_accepted += 1;
                let entry = &mut results[slot];
                entry.rrf_score += 1.0 / (self.k + dense_accepted as f32);
                entry.dense_score = Some(result.score);
                entry.dense_rank = Some(dense_accepted);
                continue;
            }

            dense_accepted += 1;
            let slot = results.len();
            accumulated.insert(key, slot);
            results.push(FusedResult {
                segment_id: result.segment_id.clone(),
                row_id: result.row_id,
                rrf_score: 1.0 / (self.k + dense_accepted as f32),
                dense_score: Some(result.score),
                dense_rank: Some(dense_accepted),
                bm25_score: None,
                bm25_rank: None,
                provenance: HybridProvenance::Dense,
            });
        }

        let mut bm25_accepted: u32 = 0;
        for result in bm25 {
            let key = (result.segment_id.clone(), result.row_id);
            if let Some(&slot) = accumulated.get(&key) {
                if results[slot].bm25_rank.is_some() {
                    continue;
                }
                bm25_accepted += 1;
                let entry = &mut results[slot];
                entry.rrf_score += 1.0 / (self.k + bm25_accepted as f32);
                entry.bm25_score = Some(result.score);
                entry.bm25_rank = Some(bm25_accepted);
                continue;
            }

            bm25_accepted += 1;
            let slot = results.len();
            accumulated.insert(key, slot);
            results.push(FusedResult {
                segment_id: result.segment_id.clone(),
                row_id: result.row_id,
                rrf_score: 1.0 / (self.k + bm25_accepted as f32),
                dense_score: None,
                dense_rank: None,
                bm25_score: Some(result.score),
                bm25_rank: Some(bm25_accepted),
                provenance: HybridProvenance::Bm25,
            });
        }

        for entry in &mut results {
            entry.provenance = match (entry.dense_rank.is_some(), entry.bm25_rank.is_some()) {
                (true, true) => HybridProvenance::DensePlusBm25,
                (true, false) => HybridProvenance::Dense,
                (false, true) => HybridProvenance::Bm25,
                // Unreachable: every entry is inserted by one of the arms.
                (false, false) => HybridProvenance::Dense,
            };
        }

        results.sort_by(|a, b| {
            b.rrf_score
                .total_cmp(&a.rrf_score)
                .then_with(|| a.segment_id.cmp(&b.segment_id))
                .then_with(|| a.row_id.cmp(&b.row_id))
        });

        if results.len() > limit {
            results.truncate(limit);
        }

        results
    }
}

impl Default for ReciprocalRankFusion {
    fn default() -> Self {
        Self::new(60.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(seg: &str, row: u32, score: f32) -> ScoredResult {
        ScoredResult {
            segment_id: seg.to_string(),
            row_id: row,
            score,
        }
    }

    #[test]
    fn rrf_scores_use_one_indexed_rank_and_default_k() {
        let rrf = ReciprocalRankFusion::default();
        let dense = vec![hit("s", 0, 0.1), hit("s", 1, 0.2)];
        let bm25 = vec![hit("s", 1, 9.0), hit("s", 2, 4.0)];

        let fused = rrf.fuse_hybrid(&dense, &bm25, 10);

        // Row 1 appears at rank 2 in dense and rank 1 in BM25.
        let row1 = fused.iter().find(|r| r.row_id == 1).expect("row 1");
        let expected = 1.0 / (60.0 + 2.0) + 1.0 / (60.0 + 1.0);
        assert!((row1.rrf_score - expected).abs() < 1e-6, "{:?}", row1);
        assert_eq!(row1.dense_rank, Some(2));
        assert_eq!(row1.dense_score, Some(0.2));
        assert_eq!(row1.bm25_rank, Some(1));
        assert_eq!(row1.bm25_score, Some(9.0));
        assert_eq!(row1.provenance, HybridProvenance::DensePlusBm25);
        assert_eq!(row1.provenance.as_str(), "dense+bm25");

        let row0 = fused.iter().find(|r| r.row_id == 0).expect("row 0");
        assert_eq!(row0.dense_rank, Some(1));
        assert_eq!(row0.bm25_rank, None);
        assert_eq!(row0.bm25_score, None);
        assert_eq!(row0.provenance, HybridProvenance::Dense);
        assert!((row0.rrf_score - 1.0 / 61.0).abs() < 1e-6);

        let row2 = fused.iter().find(|r| r.row_id == 2).expect("row 2");
        assert_eq!(row2.bm25_rank, Some(2));
        assert_eq!(row2.provenance, HybridProvenance::Bm25);
        assert!((row2.rrf_score - 1.0 / 62.0).abs() < 1e-6);
    }

    #[test]
    fn single_arm_fallback_still_produces_rrf_scores() {
        let rrf = ReciprocalRankFusion::default();
        let bm25 = vec![hit("s", 5, 7.0), hit("s", 6, 3.0)];
        let fused = rrf.fuse_hybrid(&[], &bm25, 10);
        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].row_id, 5);
        assert_eq!(fused[0].bm25_rank, Some(1));
        assert_eq!(fused[0].dense_score, None);
        assert_eq!(fused[0].provenance, HybridProvenance::Bm25);
        assert!((fused[0].rrf_score - 1.0 / 61.0).abs() < 1e-6);
        assert!((fused[1].rrf_score - 1.0 / 62.0).abs() < 1e-6);
    }

    #[test]
    fn ties_break_deterministically_by_segment_and_row() {
        let rrf = ReciprocalRankFusion::default();
        let dense = vec![hit("b", 9, 0.1), hit("a", 7, 0.2), hit("a", 3, 0.3)];

        let first = rrf.fuse_hybrid(&dense, &[], 10);
        for _ in 0..16 {
            let again = rrf.fuse_hybrid(&dense, &[], 10);
            let ids: Vec<_> = again
                .iter()
                .map(|r| (r.segment_id.clone(), r.row_id))
                .collect();
            let expected: Vec<_> = first
                .iter()
                .map(|r| (r.segment_id.clone(), r.row_id))
                .collect();
            assert_eq!(ids, expected);
        }
        // Different ranks produce different scores here, so check a real tie:
        // row ("a", 7) rank 2 dense and ("a", 3) rank 2 BM25 tie at 1/(k+2).
        let dense = vec![hit("s", 9, 0.0), hit("a", 7, 0.1)];
        let bm25 = vec![hit("s", 9, 99.0), hit("a", 3, 5.0)];
        let fused = rrf.fuse_hybrid(&dense, &bm25, 10);
        // row ("s", 9) has rank 1 in both => highest.
        assert_eq!((fused[0].segment_id.as_str(), fused[0].row_id), ("s", 9));
        // The two rank-2 rows tie on rrf_score: ("a",3) before ("a",7).
        assert_eq!((fused[1].segment_id.as_str(), fused[1].row_id), ("a", 3));
        assert_eq!((fused[2].segment_id.as_str(), fused[2].row_id), ("a", 7));
        assert!(fused[1].rrf_score == fused[2].rrf_score);
    }

    #[test]
    fn custom_k_changes_scores() {
        let rrf = ReciprocalRankFusion::new(10.0);
        let fused = rrf.fuse_hybrid(&[hit("s", 1, 0.0)], &[], 10);
        assert!((fused[0].rrf_score - 1.0 / 11.0).abs() < 1e-6);
    }

    #[test]
    fn duplicate_arm_rows_keep_first_score_and_contiguous_ranks() {
        let rrf = ReciprocalRankFusion::default();
        // Row 1 appears twice in dense with different scores; row 2 repeats in
        // BM25. Only first occurrences may count, and ranks must stay 1, 2, 3.
        let dense = vec![
            hit("s", 1, 0.1),
            hit("s", 1, 0.9),
            hit("s", 2, 0.2),
            hit("s", 3, 0.3),
        ];
        let bm25 = vec![hit("s", 2, 9.0), hit("s", 2, 99.0), hit("s", 4, 4.0)];

        let fused = rrf.fuse_hybrid(&dense, &bm25, 10);

        let row = |id| fused.iter().find(|r| r.row_id == id).expect("row");
        let row1 = row(1);
        assert_eq!(row1.dense_rank, Some(1));
        assert_eq!(row1.dense_score, Some(0.1));
        assert_eq!(row1.bm25_rank, None);
        assert!((row1.rrf_score - 1.0 / 61.0).abs() < 1e-6);

        let row2 = row(2);
        assert_eq!(row2.dense_rank, Some(2));
        assert_eq!(row2.dense_score, Some(0.2));
        assert_eq!(row2.bm25_rank, Some(1));
        assert_eq!(row2.bm25_score, Some(9.0));
        let expected = 1.0 / 62.0 + 1.0 / 61.0;
        assert!((row2.rrf_score - expected).abs() < 1e-6);

        let row3 = row(3);
        assert_eq!(row3.dense_rank, Some(3));
        assert!((row3.rrf_score - 1.0 / 63.0).abs() < 1e-6);

        let row4 = row(4);
        assert_eq!(row4.bm25_rank, Some(2));
        assert_eq!(row4.bm25_score, Some(4.0));
        assert!((row4.rrf_score - 1.0 / 62.0).abs() < 1e-6);
    }

    #[test]
    fn invalid_k_is_rejected() {
        for k in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_rrf_k(k).is_err(), "k={k} should be rejected");
        }
        assert_eq!(validate_rrf_k(60.0).expect("valid k"), 60.0);
    }

    #[test]
    fn limit_truncates_after_deterministic_sort() {
        let rrf = ReciprocalRankFusion::default();
        let dense = vec![hit("s", 4, 0.1), hit("s", 3, 0.2), hit("s", 2, 0.3)];
        let fused = rrf.fuse_hybrid(&dense, &[], 2);
        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].row_id, 4);
        assert_eq!(fused[1].row_id, 3);
    }
}
