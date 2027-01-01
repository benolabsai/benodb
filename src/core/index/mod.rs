// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

pub mod analyzer;
pub mod benoquant;
pub mod bm25;
pub mod build_graph;
pub mod build_inverted;
pub mod build_vector;
pub mod cluster_index;
pub mod csr_graph;
pub mod distance;
pub mod e_means;
pub mod global_centroids;
pub mod gpu;
pub mod hnsw_ivf;
pub mod hnsw_rs;
pub mod ivf;
pub mod json_path;
pub mod memory;
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
pub mod nvrtc;
pub mod pq;
pub mod residency;
pub mod sq;
pub mod tokenizer;
pub mod turboquant;
pub mod vector_router;

pub use benoquant::{BenoQuantEncoder, fwht, rademacher_sign};
pub use cluster_index::ClusterIndex;
pub use global_centroids::{reduce_centroids, sample_vectors, train_global};
pub use pq::PqEncoder;
pub use sq::SqEncoder;
pub use turboquant::TurboQuantEncoder;
pub use vector_router::TableVectorRouter;

use anyhow::Result;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

/// Pluggable compression engine for vector indexing.
/// This trait allows us to unify TurboQuant, PQ, and other scalar methods.
pub trait Quantizer: std::fmt::Debug + Send + Sync {
    /// Encode a single f32 vector into quantized bytes.
    fn encode(&self, vector: &[f32]) -> Vec<u8>;

    /// Batch encode multiple vectors.
    fn encode_batch(&self, vectors: &[Vec<f32>]) -> Vec<Vec<u8>> {
        vectors.iter().map(|v| self.encode(v)).collect()
    }

    /// Decode quantized bytes back into an f32 vector (approximate).
    fn decode(&self, bytes: &[u8]) -> Vec<f32>;

    /// Calculate Asymmetric Distance (ADC) between a high-precision query and quantized bytes.
    /// This is the "fast path" for search.
    fn distance_adc(&self, query: &[f32], encoded: &[u8]) -> f32;

    /// Unique identifier for the quantizer (e.g., "turboquant_8bit").
    fn name(&self) -> String;

    /// Bit-depth of the quantization.
    fn bits(&self) -> usize;

    /// Dimension of the vectors handled by this quantizer.
    fn dim(&self) -> usize;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum QuantizerImpl {
    #[serde(alias = "TurboQuant")]
    BenoQuant(benoquant::BenoQuantEncoder),
    Sq(sq::SqEncoder),
    Pq(pq::PqEncoder),
}

/// Preprocessed query state across any supported [`QuantizerImpl`] for
/// calibrated, un-clamped Asymmetric Distance Calculation (ADC).
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum PreparedQuantizedQuery<'a> {
    BenoQuant(Box<benoquant::PreparedBenoQuantQuery<'a>>),
    Sq(sq::PreparedSqQuery<'a>),
    Pq(pq::PreparedPqQuery),
}

impl QuantizerImpl {
    /// Prepare an asymmetric query evaluator once per search before traversing
    /// one or more cluster graphs.
    pub fn prepare_query(&self, query: &[f32], metric: VectorMetric) -> PreparedQuantizedQuery<'_> {
        match self {
            QuantizerImpl::BenoQuant(q) => {
                PreparedQuantizedQuery::BenoQuant(Box::new(q.prepare_query(query, metric)))
            }
            QuantizerImpl::Sq(q) => PreparedQuantizedQuery::Sq(q.prepare_query(query, metric)),
            QuantizerImpl::Pq(q) => PreparedQuantizedQuery::Pq(q.prepare_query(query, metric)),
        }
    }

    /// Default two-stage exact rescoring factor when `refine_factor` is omitted.
    /// 4-bit codes (`tq4`) cap out around ~0.77 recall@10 without rescoring, so
    /// defaulting to `4` recovers 8-bit parity while honoring explicit `refine_factor=1`.
    /// Default Stage-2 exact rerank multiplier when the caller passes none.
    ///
    /// BENCHMARK_REPORT.md §9: the highest-recall configuration per precision is
    /// `rf=4` for 4-bit `tq4` and `rf=2` for the 8-bit quantizers (`tq8`, `sq`);
    /// anything else falls back to `1` (no rerank).
    pub fn default_refine_factor(&self) -> usize {
        match self {
            QuantizerImpl::BenoQuant(q) if q.bits == 4 => 4,
            QuantizerImpl::BenoQuant(q) if q.bits == 8 => 2,
            QuantizerImpl::Sq(_) => 2,
            _ => 1,
        }
    }
}

impl<'a> PreparedQuantizedQuery<'a> {
    /// Evaluate calibrated asymmetric distance against stored quantized bytes.
    #[inline]
    pub fn distance(&self, encoded: &[u8]) -> f32 {
        match self {
            PreparedQuantizedQuery::BenoQuant(q) => q.distance(encoded),
            PreparedQuantizedQuery::Sq(q) => q.distance(encoded),
            PreparedQuantizedQuery::Pq(q) => q.distance(encoded),
        }
    }

    /// SIMD / unrolled batch scan over contiguous uniform-stride quantized codes,
    /// invoking `on_hit(local_id, calibrated_dist)` whenever a code beats the
    /// running threshold. `on_hit` returns the updated threshold.
    pub fn scan_codes<F>(&self, codes: &[u8], code_len: usize, initial_threshold: f32, on_hit: F)
    where
        F: FnMut(usize, f32) -> f32,
    {
        match self {
            PreparedQuantizedQuery::BenoQuant(q) => {
                q.scan_codes(codes, code_len, initial_threshold, on_hit)
            }
            PreparedQuantizedQuery::Sq(q) => {
                q.scan_codes(codes, code_len, initial_threshold, on_hit)
            }
            PreparedQuantizedQuery::Pq(q) => {
                q.scan_codes(codes, code_len, initial_threshold, on_hit)
            }
        }
    }
}

impl Quantizer for QuantizerImpl {
    fn encode(&self, vector: &[f32]) -> Vec<u8> {
        match self {
            QuantizerImpl::BenoQuant(q) => q.encode(vector),
            QuantizerImpl::Sq(q) => q.encode(vector),
            QuantizerImpl::Pq(q) => q.encode(vector),
        }
    }

    fn decode(&self, bytes: &[u8]) -> Vec<f32> {
        match self {
            QuantizerImpl::BenoQuant(q) => q.decode(bytes),
            QuantizerImpl::Sq(q) => q.decode(bytes),
            QuantizerImpl::Pq(q) => q.decode(bytes),
        }
    }

    fn distance_adc(&self, query: &[f32], encoded: &[u8]) -> f32 {
        match self {
            QuantizerImpl::BenoQuant(q) => q.distance_adc(query, encoded),
            QuantizerImpl::Sq(q) => q.distance_adc(query, encoded),
            QuantizerImpl::Pq(q) => q.distance_adc(query, encoded),
        }
    }

    fn name(&self) -> String {
        match self {
            QuantizerImpl::BenoQuant(q) => q.name(),
            QuantizerImpl::Sq(q) => q.name(),
            QuantizerImpl::Pq(q) => q.name(),
        }
    }

    fn bits(&self) -> usize {
        match self {
            QuantizerImpl::BenoQuant(q) => q.bits(),
            QuantizerImpl::Sq(q) => q.bits(),
            QuantizerImpl::Pq(q) => q.bits(),
        }
    }

    fn dim(&self) -> usize {
        match self {
            QuantizerImpl::BenoQuant(q) => q.dim(),
            QuantizerImpl::Sq(q) => q.dim(),
            QuantizerImpl::Pq(q) => q.dim(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VectorMetric {
    #[default]
    L2,
    Cosine,
    InnerProduct,
    L1,
    Hamming,
    Jaccard,
}

impl VectorMetric {
    pub fn as_str(&self) -> &'static str {
        match self {
            VectorMetric::L2 => "l2",
            VectorMetric::Cosine => "cosine",
            VectorMetric::InnerProduct => "ip",
            VectorMetric::L1 => "l1",
            VectorMetric::Hamming => "hamming",
            VectorMetric::Jaccard => "jaccard",
        }
    }
}

impl std::str::FromStr for VectorMetric {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_lowercase().as_str() {
            "l2" | "euclidean" => Ok(VectorMetric::L2),
            "cosine" => Ok(VectorMetric::Cosine),
            "inner_product" | "innerproduct" | "ip" | "dot" => Ok(VectorMetric::InnerProduct),
            "l1" | "manhattan" => Ok(VectorMetric::L1),
            "hamming" => Ok(VectorMetric::Hamming),
            "jaccard" => Ok(VectorMetric::Jaccard),
            other => Err(anyhow::anyhow!("Unknown vector metric: {}", other)),
        }
    }
}

impl std::fmt::Display for VectorMetric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl From<VectorMetric> for benodb_gpu_ann::Metric {
    fn from(m: VectorMetric) -> Self {
        match m {
            VectorMetric::L2 => benodb_gpu_ann::Metric::L2,
            VectorMetric::Cosine => benodb_gpu_ann::Metric::Cosine,
            VectorMetric::InnerProduct => benodb_gpu_ann::Metric::InnerProduct,
            VectorMetric::L1 => benodb_gpu_ann::Metric::L1,
            VectorMetric::Hamming => benodb_gpu_ann::Metric::Hamming,
            VectorMetric::Jaccard => benodb_gpu_ann::Metric::Jaccard,
        }
    }
}

impl From<benodb_gpu_ann::Metric> for VectorMetric {
    fn from(m: benodb_gpu_ann::Metric) -> Self {
        match m {
            benodb_gpu_ann::Metric::L2 => VectorMetric::L2,
            benodb_gpu_ann::Metric::Cosine => VectorMetric::Cosine,
            benodb_gpu_ann::Metric::InnerProduct => VectorMetric::InnerProduct,
            benodb_gpu_ann::Metric::L1 => VectorMetric::L1,
            benodb_gpu_ann::Metric::Hamming => VectorMetric::Hamming,
            benodb_gpu_ann::Metric::Jaccard => VectorMetric::Jaccard,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorType {
    Float32,
    Float16,
    Binary,
    Sparse,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseVector {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
    pub dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum VectorValue {
    Float32(Vec<f32>),
    Float16(Vec<f32>), // Stored as f16, computed as f32
    Binary(Vec<u8>),
    Sparse(SparseVector),
    Keyword(String),
}

pub trait VectorIndex {
    fn search(
        &self,
        query: &VectorValue,
        k: usize,
        filter: Option<&RoaringBitmap>,
    ) -> Result<Vec<(u32, f32)>>;
}
