// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Okapi BM25 scoring primitives for keyword search.
//!
//! Scores use the standard BM25 formulation:
//!
//! ```text
//! score(q, d) = \sum_{t in q} IDF(t) * tf*(k1 + 1) / (tf + k1 * norm)
//! norm = 1 - b + b * (len(d) / avgdl)
//! ```
//!
//! IDF uses the Lucene-variant (positive, `+1`) formula:
//! `IDF(t) = ln((N - df + 0.5) / (df + 0.5) + 1)`.

use std::collections::HashMap;

/// Tunable BM25 parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Params {
    /// Term-frequency saturation parameter (Lucene default: 1.2).
    pub k1: f32,
    /// Document length normalization factor (Lucene default: 0.75).
    pub b: f32,
}

impl Default for Bm25Params {
    fn default() -> Self {
        // Derived Default would give k1 = b = 0.0 (f32::default), which would
        // collapse every norm to zero and saturate every tf. Use Lucene's
        // canonical values instead.
        Self { k1: 1.2, b: 0.75 }
    }
}

/// Lucene-style (always non-negative) inverse document frequency.
///
/// `df` is the document frequency of the term; `n_docs` the total number of
/// documents in the segment.
pub fn idf(df: usize, n_docs: usize) -> f32 {
    let n = n_docs.max(df).max(1) as f32;
    let f = df as f32;
    ((n - f + 0.5).max(0.0) / (f + 0.5) + 1.0).ln().max(0.0)
}

/// Length normalization factor.
///
/// Degrades gracefully to 1.0 (no normalization) when `avg_doc_len` is zero
/// or non-positive, e.g. when a segment has no doc-length sidecar yet
/// (pre-M2 inverted files).
pub fn doc_len_norm(doc_len: u32, avg_doc_len: f32, b: f32) -> f32 {
    if avg_doc_len <= 0.0 || b <= 0.0 {
        1.0
    } else {
        1.0 - b + b * (doc_len as f32 / avg_doc_len)
    }
}

/// BM25 score for a single term in a single document.
///
/// `tf` is the raw term frequency (occurrences) in the document; `df` its
/// document frequency across the segment; `n_docs` the segment's document
/// count; `doc_len` the token count of the document; `avg_doc_len` the
/// segment's average token count per document.
pub fn term_score(
    tf: f32,
    df: usize,
    n_docs: usize,
    doc_len: u32,
    avg_doc_len: f32,
    params: &Bm25Params,
) -> f32 {
    term_score_with_idf(idf(df, n_docs), tf, doc_len, avg_doc_len, params)
}

/// BM25 score contribution for one term in one document, given the term's IDF.
///
/// IDF depends only on `df`/`n_docs`, so a scorer that walks a term's posting
/// list computes `idf(df, n_docs)` once instead of paying a `ln()` per posting.
/// The arithmetic is identical to [`term_score`].
pub fn term_score_with_idf(
    idf_value: f32,
    tf: f32,
    doc_len: u32,
    avg_doc_len: f32,
    params: &Bm25Params,
) -> f32 {
    let norm = doc_len_norm(doc_len, avg_doc_len, params.b);
    idf_value * (tf * (params.k1 + 1.0) / (tf + params.k1 * norm))
}

/// Segment-level BM25 document statistics (from the doc-length sidecar).
///
/// Invariant across query row-group selections, so it is cached once per
/// segment instead of being rebuilt for every selection.
#[derive(Debug, Default)]
pub struct Bm25DocStats {
    /// row id -> document length (token count); 0 when the sidecar is absent.
    pub doc_lengths: Vec<u32>,
    /// Document count used for IDF / average length.
    pub n_docs: usize,
    /// Average document length (`0.0` when no doclen sidecar exists).
    pub avg_doc_len: f32,
}

impl Bm25DocStats {
    /// Document length for `row_id` (0 when the doclen sidecar is absent).
    pub fn doc_len(&self, row_id: u32) -> u32 {
        self.doc_lengths.get(row_id as usize).copied().unwrap_or(0)
    }

    /// Approximate heap footprint in bytes (for cache weighing).
    pub fn size_in_bytes(&self) -> usize {
        self.doc_lengths.len() * std::mem::size_of::<u32>()
    }
}

/// Parquet row-group `key` (term) ranges of an inverted-index blob.
///
/// Inverted blobs are written as term-sorted row groups, so the footer's
/// per-row-group min/max statistics on `key` identify which groups can contain
/// a query's tokens. `generation` stamps the caches derived from this entry so
/// an invalidated index can never be served from a stale selection.
/// Cached footer for an inverted-index blob: the row-group term ranges used for
/// group selection plus the parsed Parquet metadata the ranged decode needs, so
/// a decode miss never re-reads the (large, many-row-group) footer from the
/// object store.
pub struct InvertedIndexFooter {
    pub ranges: InvertedRowGroupRanges,
    pub meta: std::sync::Arc<parquet::file::metadata::ParquetMetaData>,
}

#[derive(Debug, Clone, Default)]
pub struct InvertedRowGroupRanges {
    pub generation: u64,
    /// `None` when a row group has no `key` statistics (it must be read).
    pub ranges: Vec<Option<(String, String)>>,
}

static RG_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl InvertedRowGroupRanges {
    pub fn new(ranges: Vec<Option<(String, String)>>) -> Self {
        let generation = RG_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        Self { generation, ranges }
    }

    /// Row groups that can contain any of the sorted `tokens`.
    ///
    /// A group is selected when its `[min, max]` range covers a token, or when
    /// it has no statistics (fail-open to reading it). Parquet string
    /// statistics are byte-ordered and Rust `str` ordering is UTF-8 byte order,
    /// so the comparison is exact; truncated statistics only widen the range.
    pub fn select(&self, tokens: &[String]) -> Vec<usize> {
        let mut out = Vec::new();
        for (i, r) in self.ranges.iter().enumerate() {
            match r {
                None => out.push(i),
                Some((min, max)) => {
                    let idx = tokens.partition_point(|t| t.as_str() < min.as_str());
                    if idx < tokens.len() && tokens[idx].as_str() <= max.as_str() {
                        out.push(i);
                    }
                }
            }
        }
        out
    }

    /// Number of row groups this entry describes.
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// True when no row group is described.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

/// Derived per-index structures for BM25 query evaluation (#151).
///
/// Built once per cached inverted index and reused across queries:
///
/// * `term_index` maps a term to the `(batch, row)` slots of its posting
///   list (usually one slot) so a query looks the term up instead of scanning
///   every distinct key of every decoded batch (`O(tokens * vocab)`);
/// * `doc_lengths` is the decoded doc-length sidecar, dense by row id, with
///   `n_docs` and `avg_doc_len` precomputed, so a query no longer re-reads and
///   re-parses the doclen Parquet blob.
#[derive(Debug, Default)]
pub struct Bm25AuxIndex {
    /// term -> [(batch index, row index)] posting slots in the cached batches.
    pub term_index: HashMap<String, Vec<(u32, u32)>>,
    /// row id -> document length (token count); 0 when the sidecar is absent.
    pub doc_lengths: Vec<u32>,
    /// Document count used for IDF / average length.
    pub n_docs: usize,
    /// Average document length (`0.0` when no doclen sidecar exists).
    pub avg_doc_len: f32,
}

impl Bm25AuxIndex {
    /// Document length for `row_id` (0 when the doclen sidecar is absent).
    pub fn doc_len(&self, row_id: u32) -> u32 {
        self.doc_lengths.get(row_id as usize).copied().unwrap_or(0)
    }

    /// Posting slots `(batch, row)` for `term`, if the term is in the index.
    pub fn posting_slots(&self, term: &str) -> Option<&[(u32, u32)]> {
        self.term_index.get(term).map(|v| v.as_slice())
    }

    /// Approximate heap footprint in bytes (for cache weighing).
    pub fn size_in_bytes(&self) -> usize {
        let terms: usize = self
            .term_index
            .iter()
            .map(|(k, v)| k.len() + 64 + v.len() * 8)
            .sum();
        terms + self.doc_lengths.len() * std::mem::size_of::<u32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_matches_lucene() {
        let p = Bm25Params::default();
        assert_eq!(p.k1, 1.2);
        assert_eq!(p.b, 0.75);
    }

    #[test]
    fn idf_is_positive_and_decreases_with_df() {
        let rare = idf(1, 100);
        let common = idf(50, 100);
        assert!(rare > 0.0);
        assert!(common > 0.0);
        assert!(rare > common);
    }

    #[test]
    fn idf_single_doc_segment_is_positive() {
        // The +1 variant keeps IDF positive even when the term appears in
        // every document of the segment.
        assert!(idf(1, 1) > 0.0);
        assert!(idf(10, 10) > 0.0);
    }

    #[test]
    fn term_score_monotonic_in_tf() {
        let p = Bm25Params::default();
        let s1 = term_score(1.0, 2, 100, 10, 10.0, &p);
        let s2 = term_score(5.0, 2, 100, 10, 10.0, &p);
        assert!(s2 > s1);
        let s3 = term_score(25.0, 2, 100, 10, 10.0, &p);
        assert!(s3 > s2);
    }

    #[test]
    fn longer_documents_are_penalized() {
        let p = Bm25Params::default();
        let short_doc = term_score(3.0, 2, 100, 5, 20.0, &p);
        let long_doc = term_score(3.0, 2, 100, 40, 20.0, &p);
        assert!(short_doc > long_doc);
    }

    #[test]
    fn b_zero_disables_length_norm() {
        let p = Bm25Params { k1: 1.2, b: 0.0 };
        let s_short = term_score(3.0, 2, 100, 5, 20.0, &p);
        let s_long = term_score(3.0, 2, 100, 40, 20.0, &p);
        assert_eq!(s_short, s_long);
    }

    #[test]
    fn missing_avg_doc_len_degrades_to_unnormalized() {
        let p = Bm25Params::default();
        let unnormalized = term_score(3.0, 2, 100, 42, 0.0, &p);
        // With norm == 1.0 the formula is idf * tf*(k1+1)/(tf + k1).
        let expected = idf(2, 100) * (3.0 * 2.2 / (3.0 + 1.2));
        assert!((unnormalized - expected).abs() < 1e-6);
    }

    #[test]
    fn row_group_ranges_select_only_covering_groups() {
        let ranges = vec![
            Some(("alpha".to_string(), "beta".to_string())),
            Some(("gamma".to_string(), "gamma".to_string())),
            Some(("omega".to_string(), "zeta".to_string())),
            None, // no statistics on this group: must fail open
        ];
        let r = InvertedRowGroupRanges::new(ranges);
        let tokens = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        assert_eq!(r.select(&tokens(&["alpha"])), vec![0, 3]);
        assert_eq!(r.select(&tokens(&["beta"])), vec![0, 3]);
        assert_eq!(r.select(&tokens(&["gamma"])), vec![1, 3]);
        assert_eq!(r.select(&tokens(&["beta", "omega"])), vec![0, 2, 3]);
        // A token before the first group or after the last still reads the
        // statistics-less group, which is why it is always included.
        assert_eq!(r.select(&tokens(&["aaa"])), vec![3]);
    }

    #[test]
    fn row_group_range_generation_is_monotonic() {
        let a = InvertedRowGroupRanges::new(vec![]);
        let b = InvertedRowGroupRanges::new(vec![]);
        assert!(b.generation > a.generation);
        assert!(a.select(&["anything".to_string()]).is_empty());
        assert!(a.is_empty());
    }

    #[test]
    fn doc_len_norm_identity_at_average_length() {
        let p = Bm25Params::default();
        assert!((doc_len_norm(20, 20.0, p.b) - 1.0).abs() < 1e-6);
    }
}
