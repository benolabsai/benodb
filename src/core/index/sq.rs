// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use crate::core::index::hnsw_rs::dist::Distance;
use crate::core::index::{Quantizer, VectorMetric};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Standard Uniform Scalar Quantization (SQ8)
///
/// Implements standard coordinate-wise uniform scalar quantization (matching FAISS SQ8
/// and Qdrant int8) without any orthogonal rotations. Used for baseline comparisons
/// and ablation studies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SqEncoder {
    pub dim: usize,
    pub bits: usize,
    /// Per-dimension minimum offsets: length == dim
    pub offsets: Vec<f32>,
    /// Per-dimension scaling factors: length == dim
    pub scales: Vec<f32>,
    /// Per-dimension inverse scaling factors: length == dim
    pub inv_scales: Vec<f32>,
    #[serde(default)]
    pub metric: VectorMetric,
}

impl SqEncoder {
    pub fn new(dim: usize, bits: usize, offsets: Vec<f32>, scales: Vec<f32>) -> Self {
        let inv_scales = scales
            .iter()
            .map(|&s| if s.abs() < 1e-10 { 1.0 } else { 1.0 / s })
            .collect();
        Self {
            dim,
            bits,
            offsets,
            scales,
            inv_scales,
            metric: VectorMetric::L2,
        }
    }

    pub fn with_metric(mut self, metric: VectorMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Train SQ8 by computing per-dimension min and max across sample vectors.
    pub fn train(vectors: &[Vec<f32>], bits: usize, metric: VectorMetric) -> Result<Self> {
        if vectors.is_empty() {
            anyhow::bail!("Cannot train SqEncoder with empty vector set");
        }
        let dim = vectors[0].len();
        let mut min_vals = vec![f32::MAX; dim];
        let mut max_vals = vec![f32::MIN; dim];

        let sample_size = vectors.len().min(10000);
        for i in 0..sample_size {
            // Cosine is norm-invariant. Normalize before measuring the
            // per-dimension range so the quantized codes live on the unit
            // sphere; the HNSW graph ranks SQ codes with byte-space L2, which
            // is then cosine-equivalent. Without this, L2 on the raw vectors is
            // sensitive to the ~5% norm variation and scrambles the top-k on
            // angular datasets (e.g. nytimes-256-angular).
            let mut v = vectors[i].clone();
            if metric == VectorMetric::Cosine {
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-12 {
                    let inv = 1.0 / norm;
                    for x in &mut v {
                        *x *= inv;
                    }
                }
            }
            for j in 0..dim {
                let val = v[j];
                if val < min_vals[j] {
                    min_vals[j] = val;
                }
                if val > max_vals[j] {
                    max_vals[j] = val;
                }
            }
        }

        let max_quant = ((1 << bits) - 1) as f32;
        let mut scales = Vec::with_capacity(dim);
        let mut inv_scales = Vec::with_capacity(dim);

        for j in 0..dim {
            let span = max_vals[j] - min_vals[j];
            let scale = if span.abs() < 1e-10 {
                1.0
            } else {
                max_quant / span
            };
            scales.push(scale);
            inv_scales.push(if scale.abs() < 1e-10 {
                1.0
            } else {
                1.0 / scale
            });
        }

        Ok(Self {
            dim,
            bits,
            offsets: min_vals,
            scales,
            inv_scales,
            metric,
        })
    }

    /// Precompute the un-clamped query state once for asymmetric distance
    /// evaluation against SQ8 codes.
    pub fn prepare_query(&self, query_f32: &[f32], metric: VectorMetric) -> PreparedSqQuery<'_> {
        let mut query = vec![0.0f32; self.dim];
        let copy_len = query_f32.len().min(self.dim);
        query[..copy_len].copy_from_slice(&query_f32[..copy_len]);

        if metric == VectorMetric::Cosine || self.metric == VectorMetric::Cosine {
            let norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for x in &mut query {
                    *x *= inv;
                }
            }
        }

        let q_norm_sq = query.iter().map(|x| x * x).sum::<f32>();
        let q_shifted: Vec<f32> = query
            .iter()
            .zip(self.offsets.iter())
            .map(|(&q, &off)| q - off)
            .collect();
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        PreparedSqQuery {
            encoder: self,
            query,
            q_shifted,
            q_norm_sq,
            metric,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        }
    }
}

/// Pre-processed, un-clamped query state for Asymmetric Distance Calculation
/// (ADC) against [`SqEncoder`] codes.
#[derive(Debug, Clone)]
pub struct PreparedSqQuery<'a> {
    encoder: &'a SqEncoder,
    query: Vec<f32>,
    /// Precomputed `query[j] - offsets[j]` so L2/L1 inner loops compute
    /// `q_shifted[j] - code[j] * inv_scales[j]` in one FMA without loading `offsets`.
    q_shifted: Vec<f32>,
    q_norm_sq: f32,
    metric: VectorMetric,
    #[cfg(target_arch = "x86_64")]
    use_avx2: bool,
}

#[cfg(target_arch = "x86_64")]
use crate::core::index::benoquant::hsum256_ps;

#[inline]
fn sq8_l2_sq_thresh(t: f32) -> f32 {
    if !t.is_finite() {
        f32::INFINITY
    } else {
        t * t * (1.0 + 1e-4) + 1e-6
    }
}

#[inline]
fn sq8_cosine_or_ip(is_ip: bool, dot: f32, q_norm_sq: f32, v_norm_sq: f32) -> f32 {
    if is_ip {
        -dot
    } else {
        let denom = (q_norm_sq * v_norm_sq).sqrt();
        if denom > 1e-12 {
            (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
        } else {
            1.0
        }
    }
}

/// 4-candidate batched AVX2+FMA L2 scan over contiguous SQ8 codes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn scan_l2_sq8_avx2<F>(
    q_shifted: &[f32],
    inv_scales: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut threshold = initial_threshold;
        let mut sq_thresh = sq8_l2_sq_thresh(threshold);
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let qv = _mm256_loadu_ps(q_ptr.add(i));
                let sv = _mm256_loadu_ps(s_ptr.add(i));

                let v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c0.add(i) as *const __m128i
                )));
                let d0 = _mm256_fnmadd_ps(v0, sv, qv);
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);

                let v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c1.add(i) as *const __m128i
                )));
                let d1 = _mm256_fnmadd_ps(v1, sv, qv);
                acc1 = _mm256_fmadd_ps(d1, d1, acc1);

                let v2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c2.add(i) as *const __m128i
                )));
                let d2 = _mm256_fnmadd_ps(v2, sv, qv);
                acc2 = _mm256_fmadd_ps(d2, d2, acc2);

                let v3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c3.add(i) as *const __m128i
                )));
                let d3 = _mm256_fnmadd_ps(v3, sv, qv);
                acc3 = _mm256_fmadd_ps(d3, d3, acc3);

                i += 8;
            }
            let mut s0 = hsum256_ps(acc0);
            let mut s1 = hsum256_ps(acc1);
            let mut s2 = hsum256_ps(acc2);
            let mut s3 = hsum256_ps(acc3);
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                let d0 = q - (*c0.add(i) as f32) * sc;
                let d1 = q - (*c1.add(i) as f32) * sc;
                let d2 = q - (*c2.add(i) as f32) * sc;
                let d3 = q - (*c3.add(i) as f32) * sc;
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }
            for (lane, dist_sq) in [s0, s1, s2, s3].into_iter().enumerate() {
                if dist_sq <= sq_thresh {
                    let dist = dist_sq.max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        sq_thresh = sq8_l2_sq_thresh(threshold);
                    }
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..local_id * code_len + n);
            let dist_sq = sq8_l2_sq_avx2(q_shifted, inv_scales, code);
            if dist_sq <= sq_thresh {
                let dist = dist_sq.max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    sq_thresh = sq8_l2_sq_thresh(threshold);
                }
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched AVX2+FMA dot/norm scan over contiguous SQ8 codes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_dot_norm_sq8_avx2<F>(
    query: &[f32],
    inv_scales: &[f32],
    offsets: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    q_norm_sq: f32,
    is_ip: bool,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = query.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let o_ptr = offsets.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut threshold = initial_threshold;
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut dot0 = _mm256_setzero_ps();
            let mut dot1 = _mm256_setzero_ps();
            let mut dot2 = _mm256_setzero_ps();
            let mut dot3 = _mm256_setzero_ps();
            let mut norm0 = _mm256_setzero_ps();
            let mut norm1 = _mm256_setzero_ps();
            let mut norm2 = _mm256_setzero_ps();
            let mut norm3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let qv = _mm256_loadu_ps(q_ptr.add(i));
                let sv = _mm256_loadu_ps(s_ptr.add(i));
                let ov = _mm256_loadu_ps(o_ptr.add(i));

                let dec0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c0.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot0 = _mm256_fmadd_ps(qv, dec0, dot0);
                norm0 = _mm256_fmadd_ps(dec0, dec0, norm0);

                let dec1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c1.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot1 = _mm256_fmadd_ps(qv, dec1, dot1);
                norm1 = _mm256_fmadd_ps(dec1, dec1, norm1);

                let dec2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c2.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot2 = _mm256_fmadd_ps(qv, dec2, dot2);
                norm2 = _mm256_fmadd_ps(dec2, dec2, norm2);

                let dec3 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c3.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot3 = _mm256_fmadd_ps(qv, dec3, dot3);
                norm3 = _mm256_fmadd_ps(dec3, dec3, norm3);

                i += 8;
            }
            let mut dots = [
                hsum256_ps(dot0),
                hsum256_ps(dot1),
                hsum256_ps(dot2),
                hsum256_ps(dot3),
            ];
            let mut norms = [
                hsum256_ps(norm0),
                hsum256_ps(norm1),
                hsum256_ps(norm2),
                hsum256_ps(norm3),
            ];
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                let off = *o_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    let dec = (*cp.add(i) as f32) * sc + off;
                    dots[lane] += q * dec;
                    norms[lane] += dec * dec;
                }
                i += 1;
            }
            for lane in 0..4 {
                let dist = sq8_cosine_or_ip(is_ip, dots[lane], q_norm_sq, norms[lane]);
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist);
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..local_id * code_len + n);
            let (dot, v_norm_sq) = sq8_dot_norm_avx2(query, inv_scales, offsets, code);
            let dist = sq8_cosine_or_ip(is_ip, dot, q_norm_sq, v_norm_sq);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched AVX2+FMA L1 scan over contiguous SQ8 codes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn scan_l1_sq8_avx2<F>(
    q_shifted: &[f32],
    inv_scales: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let base_ptr = codes.as_ptr();
        let sign_mask = _mm256_set1_ps(-0.0f32);
        let mut threshold = initial_threshold;
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let qv = _mm256_loadu_ps(q_ptr.add(i));
                let sv = _mm256_loadu_ps(s_ptr.add(i));

                let d0 = _mm256_fnmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c0.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc0 = _mm256_add_ps(acc0, _mm256_andnot_ps(sign_mask, d0));

                let d1 = _mm256_fnmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c1.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc1 = _mm256_add_ps(acc1, _mm256_andnot_ps(sign_mask, d1));

                let d2 = _mm256_fnmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c2.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc2 = _mm256_add_ps(acc2, _mm256_andnot_ps(sign_mask, d2));

                let d3 = _mm256_fnmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c3.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc3 = _mm256_add_ps(acc3, _mm256_andnot_ps(sign_mask, d3));

                i += 8;
            }
            let mut sums = [
                hsum256_ps(acc0),
                hsum256_ps(acc1),
                hsum256_ps(acc2),
                hsum256_ps(acc3),
            ];
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    sums[lane] += (q - (*cp.add(i) as f32) * sc).abs();
                }
                i += 1;
            }
            for (lane, dist) in sums.into_iter().enumerate() {
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist.max(0.0));
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..local_id * code_len + n);
            let dist = sq8_l1_avx2(q_shifted, inv_scales, code);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist.max(0.0));
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched AVX-512F L2 scan over contiguous SQ8 codes (16 lanes/reg).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_l2_sq8_avx512<F>(
    q_shifted: &[f32],
    inv_scales: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut threshold = initial_threshold;
        let mut sq_thresh = sq8_l2_sq_thresh(threshold);
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
                if code_len > 128 {
                    _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 128) as *const i8, _MM_HINT_T0);
                }
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let sv = _mm512_loadu_ps(s_ptr.add(i));

                let v0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c0.add(i) as *const __m128i
                )));
                let d0 = _mm512_fnmadd_ps(v0, sv, qv);
                acc0 = _mm512_fmadd_ps(d0, d0, acc0);

                let v1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c1.add(i) as *const __m128i
                )));
                let d1 = _mm512_fnmadd_ps(v1, sv, qv);
                acc1 = _mm512_fmadd_ps(d1, d1, acc1);

                let v2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c2.add(i) as *const __m128i
                )));
                let d2 = _mm512_fnmadd_ps(v2, sv, qv);
                acc2 = _mm512_fmadd_ps(d2, d2, acc2);

                let v3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c3.add(i) as *const __m128i
                )));
                let d3 = _mm512_fnmadd_ps(v3, sv, qv);
                acc3 = _mm512_fmadd_ps(d3, d3, acc3);

                i += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(acc0);
            let mut s1 = _mm512_reduce_add_ps(acc1);
            let mut s2 = _mm512_reduce_add_ps(acc2);
            let mut s3 = _mm512_reduce_add_ps(acc3);
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                let d0 = q - (*c0.add(i) as f32) * sc;
                let d1 = q - (*c1.add(i) as f32) * sc;
                let d2 = q - (*c2.add(i) as f32) * sc;
                let d3 = q - (*c3.add(i) as f32) * sc;
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }
            for (lane, dist_sq) in [s0, s1, s2, s3].into_iter().enumerate() {
                if dist_sq <= sq_thresh {
                    let dist = dist_sq.max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        sq_thresh = sq8_l2_sq_thresh(threshold);
                    }
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let c = base_ptr.add(local_id * code_len);
            let mut acc = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let sv = _mm512_loadu_ps(s_ptr.add(i));
                let v = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c.add(i) as *const __m128i
                )));
                let d = _mm512_fnmadd_ps(v, sv, qv);
                acc = _mm512_fmadd_ps(d, d, acc);
                i += 16;
            }
            let mut dist_sq = _mm512_reduce_add_ps(acc);
            while i < n {
                let d = *q_ptr.add(i) - (*c.add(i) as f32) * *s_ptr.add(i);
                dist_sq += d * d;
                i += 1;
            }
            if dist_sq <= sq_thresh {
                let dist = dist_sq.max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    sq_thresh = sq8_l2_sq_thresh(threshold);
                }
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched AVX-512F dot/norm scan over contiguous SQ8 codes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_dot_norm_sq8_avx512<F>(
    query: &[f32],
    inv_scales: &[f32],
    offsets: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    q_norm_sq: f32,
    is_ip: bool,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = query.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let o_ptr = offsets.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut threshold = initial_threshold;
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
                if code_len > 128 {
                    _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 128) as *const i8, _MM_HINT_T0);
                }
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut dot0 = _mm512_setzero_ps();
            let mut dot1 = _mm512_setzero_ps();
            let mut dot2 = _mm512_setzero_ps();
            let mut dot3 = _mm512_setzero_ps();
            let mut norm0 = _mm512_setzero_ps();
            let mut norm1 = _mm512_setzero_ps();
            let mut norm2 = _mm512_setzero_ps();
            let mut norm3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let sv = _mm512_loadu_ps(s_ptr.add(i));
                let ov = _mm512_loadu_ps(o_ptr.add(i));

                let dec0 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c0.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot0 = _mm512_fmadd_ps(qv, dec0, dot0);
                norm0 = _mm512_fmadd_ps(dec0, dec0, norm0);

                let dec1 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c1.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot1 = _mm512_fmadd_ps(qv, dec1, dot1);
                norm1 = _mm512_fmadd_ps(dec1, dec1, norm1);

                let dec2 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c2.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot2 = _mm512_fmadd_ps(qv, dec2, dot2);
                norm2 = _mm512_fmadd_ps(dec2, dec2, norm2);

                let dec3 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c3.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot3 = _mm512_fmadd_ps(qv, dec3, dot3);
                norm3 = _mm512_fmadd_ps(dec3, dec3, norm3);

                i += 16;
            }
            let mut dots = [
                _mm512_reduce_add_ps(dot0),
                _mm512_reduce_add_ps(dot1),
                _mm512_reduce_add_ps(dot2),
                _mm512_reduce_add_ps(dot3),
            ];
            let mut norms = [
                _mm512_reduce_add_ps(norm0),
                _mm512_reduce_add_ps(norm1),
                _mm512_reduce_add_ps(norm2),
                _mm512_reduce_add_ps(norm3),
            ];
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                let off = *o_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    let dec = (*cp.add(i) as f32) * sc + off;
                    dots[lane] += q * dec;
                    norms[lane] += dec * dec;
                }
                i += 1;
            }
            for lane in 0..4 {
                let dist = sq8_cosine_or_ip(is_ip, dots[lane], q_norm_sq, norms[lane]);
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist);
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let c = base_ptr.add(local_id * code_len);
            let mut dot_acc = _mm512_setzero_ps();
            let mut norm_acc = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let sv = _mm512_loadu_ps(s_ptr.add(i));
                let ov = _mm512_loadu_ps(o_ptr.add(i));
                let dec = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c.add(i) as *const __m128i
                    ))),
                    sv,
                    ov,
                );
                dot_acc = _mm512_fmadd_ps(qv, dec, dot_acc);
                norm_acc = _mm512_fmadd_ps(dec, dec, norm_acc);
                i += 16;
            }
            let mut dot = _mm512_reduce_add_ps(dot_acc);
            let mut v_norm_sq = _mm512_reduce_add_ps(norm_acc);
            while i < n {
                let dec = (*c.add(i) as f32) * *s_ptr.add(i) + *o_ptr.add(i);
                dot += *q_ptr.add(i) * dec;
                v_norm_sq += dec * dec;
                i += 1;
            }
            let dist = sq8_cosine_or_ip(is_ip, dot, q_norm_sq, v_norm_sq);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched AVX-512F L1 scan over contiguous SQ8 codes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_l1_sq8_avx512<F>(
    q_shifted: &[f32],
    inv_scales: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let base_ptr = codes.as_ptr();
        let sign_mask = _mm512_set1_epi32(i32::MIN);
        let mut threshold = initial_threshold;
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
                if code_len > 128 {
                    _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 128) as *const i8, _MM_HINT_T0);
                }
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let sv = _mm512_loadu_ps(s_ptr.add(i));

                let d0 = _mm512_fnmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c0.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc0 = _mm512_add_ps(
                    acc0,
                    _mm512_castsi512_ps(_mm512_andnot_epi32(sign_mask, _mm512_castps_si512(d0))),
                );

                let d1 = _mm512_fnmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c1.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc1 = _mm512_add_ps(
                    acc1,
                    _mm512_castsi512_ps(_mm512_andnot_epi32(sign_mask, _mm512_castps_si512(d1))),
                );

                let d2 = _mm512_fnmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c2.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc2 = _mm512_add_ps(
                    acc2,
                    _mm512_castsi512_ps(_mm512_andnot_epi32(sign_mask, _mm512_castps_si512(d2))),
                );

                let d3 = _mm512_fnmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c3.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc3 = _mm512_add_ps(
                    acc3,
                    _mm512_castsi512_ps(_mm512_andnot_epi32(sign_mask, _mm512_castps_si512(d3))),
                );

                i += 16;
            }
            let mut sums = [
                _mm512_reduce_add_ps(acc0),
                _mm512_reduce_add_ps(acc1),
                _mm512_reduce_add_ps(acc2),
                _mm512_reduce_add_ps(acc3),
            ];
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    sums[lane] += (q - (*cp.add(i) as f32) * sc).abs();
                }
                i += 1;
            }
            for (lane, dist) in sums.into_iter().enumerate() {
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist.max(0.0));
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let c = base_ptr.add(local_id * code_len);
            let mut acc = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let sv = _mm512_loadu_ps(s_ptr.add(i));
                let d = _mm512_fnmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c.add(i) as *const __m128i
                    ))),
                    sv,
                    qv,
                );
                acc = _mm512_add_ps(
                    acc,
                    _mm512_castsi512_ps(_mm512_andnot_epi32(sign_mask, _mm512_castps_si512(d))),
                );
                i += 16;
            }
            let mut dist = _mm512_reduce_add_ps(acc);
            while i < n {
                dist += (*q_ptr.add(i) - (*c.add(i) as f32) * *s_ptr.add(i)).abs();
                i += 1;
            }
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist.max(0.0));
            }
            local_id += 1;
        }
    }
}

/// Software prefetch helper for ARM64 NEON SQ8 scans.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn prefetch_sq8_neon(ptr: *const u8, code_len: usize) {
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
        if code_len > 64 {
            core::arch::asm!(
                "prfm pldl1keep, [{ptr}]",
                ptr = in(reg) ptr.add(64),
                options(nostack, readonly, preserves_flags)
            );
        }
    }
}

/// 4-candidate batched ARM64 NEON L2 scan over contiguous SQ8 codes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scan_l2_sq8_neon<F>(
    q_shifted: &[f32],
    inv_scales: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut threshold = initial_threshold;
        let mut sq_thresh = sq8_l2_sq_thresh(threshold);
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_sq8_neon(pf, code_len);
                prefetch_sq8_neon(pf.add(code_len), code_len);
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let q0 = vld1q_f32(q_ptr.add(i));
                let q1 = vld1q_f32(q_ptr.add(i + 4));
                let s0 = vld1q_f32(s_ptr.add(i));
                let s1 = vld1q_f32(s_ptr.add(i + 4));
                macro_rules! l2_cand {
                    ($c:expr, $acc:expr) => {{
                        let c16 = vmovl_u8(vld1_u8($c.add(i)));
                        let d0 = vfmsq_f32(q0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16))), s0);
                        let d1 = vfmsq_f32(q1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16))), s1);
                        $acc = vfmaq_f32($acc, d0, d0);
                        $acc = vfmaq_f32($acc, d1, d1);
                    }};
                }
                l2_cand!(c0, acc0);
                l2_cand!(c1, acc1);
                l2_cand!(c2, acc2);
                l2_cand!(c3, acc3);
                i += 8;
            }
            let mut sums = [
                vaddvq_f32(acc0),
                vaddvq_f32(acc1),
                vaddvq_f32(acc2),
                vaddvq_f32(acc3),
            ];
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    let d = q - (*cp.add(i) as f32) * sc;
                    sums[lane] += d * d;
                }
                i += 1;
            }
            for (lane, dist_sq) in sums.into_iter().enumerate() {
                if dist_sq <= sq_thresh {
                    let dist = dist_sq.max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        sq_thresh = sq8_l2_sq_thresh(threshold);
                    }
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..local_id * code_len + n);
            let dist_sq = sq8_l2_sq_neon(q_shifted, inv_scales, code);
            if dist_sq <= sq_thresh {
                let dist = dist_sq.max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    sq_thresh = sq8_l2_sq_thresh(threshold);
                }
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched ARM64 NEON dot/norm scan over contiguous SQ8 codes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_dot_norm_sq8_neon<F>(
    query: &[f32],
    inv_scales: &[f32],
    offsets: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    q_norm_sq: f32,
    is_ip: bool,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = query.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let o_ptr = offsets.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut threshold = initial_threshold;
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_sq8_neon(pf, code_len);
                prefetch_sq8_neon(pf.add(code_len), code_len);
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut dot0 = vdupq_n_f32(0.0);
            let mut dot1 = vdupq_n_f32(0.0);
            let mut dot2 = vdupq_n_f32(0.0);
            let mut dot3 = vdupq_n_f32(0.0);
            let mut norm0 = vdupq_n_f32(0.0);
            let mut norm1 = vdupq_n_f32(0.0);
            let mut norm2 = vdupq_n_f32(0.0);
            let mut norm3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let q0 = vld1q_f32(q_ptr.add(i));
                let q1 = vld1q_f32(q_ptr.add(i + 4));
                let s0 = vld1q_f32(s_ptr.add(i));
                let s1 = vld1q_f32(s_ptr.add(i + 4));
                let o0 = vld1q_f32(o_ptr.add(i));
                let o1 = vld1q_f32(o_ptr.add(i + 4));
                macro_rules! dn_cand {
                    ($c:expr, $dot:expr, $norm:expr) => {{
                        let c16 = vmovl_u8(vld1_u8($c.add(i)));
                        let dec0 = vfmaq_f32(o0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16))), s0);
                        let dec1 = vfmaq_f32(o1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16))), s1);
                        $dot = vfmaq_f32($dot, q0, dec0);
                        $dot = vfmaq_f32($dot, q1, dec1);
                        $norm = vfmaq_f32($norm, dec0, dec0);
                        $norm = vfmaq_f32($norm, dec1, dec1);
                    }};
                }
                dn_cand!(c0, dot0, norm0);
                dn_cand!(c1, dot1, norm1);
                dn_cand!(c2, dot2, norm2);
                dn_cand!(c3, dot3, norm3);
                i += 8;
            }
            let mut dots = [
                vaddvq_f32(dot0),
                vaddvq_f32(dot1),
                vaddvq_f32(dot2),
                vaddvq_f32(dot3),
            ];
            let mut norms = [
                vaddvq_f32(norm0),
                vaddvq_f32(norm1),
                vaddvq_f32(norm2),
                vaddvq_f32(norm3),
            ];
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                let off = *o_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    let dec = (*cp.add(i) as f32) * sc + off;
                    dots[lane] += q * dec;
                    norms[lane] += dec * dec;
                }
                i += 1;
            }
            for lane in 0..4 {
                let dist = sq8_cosine_or_ip(is_ip, dots[lane], q_norm_sq, norms[lane]);
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist);
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..local_id * code_len + n);
            let (dot, v_norm_sq) = sq8_dot_norm_neon(query, inv_scales, offsets, code);
            let dist = sq8_cosine_or_ip(is_ip, dot, q_norm_sq, v_norm_sq);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched ARM64 NEON L1 scan over contiguous SQ8 codes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scan_l1_sq8_neon<F>(
    q_shifted: &[f32],
    inv_scales: &[f32],
    codes: &[u8],
    code_len: usize,
    n: usize,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut threshold = initial_threshold;
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_sq8_neon(pf, code_len);
                prefetch_sq8_neon(pf.add(code_len), code_len);
            }
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let q0 = vld1q_f32(q_ptr.add(i));
                let q1 = vld1q_f32(q_ptr.add(i + 4));
                let s0 = vld1q_f32(s_ptr.add(i));
                let s1 = vld1q_f32(s_ptr.add(i + 4));
                macro_rules! l1_cand {
                    ($c:expr, $acc:expr) => {{
                        let c16 = vmovl_u8(vld1_u8($c.add(i)));
                        let d0 = vfmsq_f32(q0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16))), s0);
                        let d1 = vfmsq_f32(q1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16))), s1);
                        $acc = vaddq_f32($acc, vabsq_f32(d0));
                        $acc = vaddq_f32($acc, vabsq_f32(d1));
                    }};
                }
                l1_cand!(c0, acc0);
                l1_cand!(c1, acc1);
                l1_cand!(c2, acc2);
                l1_cand!(c3, acc3);
                i += 8;
            }
            let mut sums = [
                vaddvq_f32(acc0),
                vaddvq_f32(acc1),
                vaddvq_f32(acc2),
                vaddvq_f32(acc3),
            ];
            while i < n {
                let q = *q_ptr.add(i);
                let sc = *s_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    sums[lane] += (q - (*cp.add(i) as f32) * sc).abs();
                }
                i += 1;
            }
            for (lane, dist) in sums.into_iter().enumerate() {
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist.max(0.0));
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..local_id * code_len + n);
            let dist = sq8_l1_neon(q_shifted, inv_scales, code);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist.max(0.0));
            }
            local_id += 1;
        }
    }
}

/// AVX2+FMA squared L2 distance over per-dimension SQ8 codes using precomputed
/// `q_shifted = query - offsets`: `diff = q_shifted - code * inv_scales`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sq8_l2_sq_avx2(q_shifted: &[f32], inv_scales: &[f32], code: &[u8]) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = q_shifted.len().min(inv_scales.len()).min(code.len());
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 16 <= n {
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i) as *const __m128i
            )));
            let s0 = _mm256_loadu_ps(s_ptr.add(i));
            let q0 = _mm256_loadu_ps(q_ptr.add(i));
            let d0 = _mm256_fnmadd_ps(c0, s0, q0);
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);

            let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i + 8) as *const __m128i
            )));
            let s1 = _mm256_loadu_ps(s_ptr.add(i + 8));
            let q1 = _mm256_loadu_ps(q_ptr.add(i + 8));
            let d1 = _mm256_fnmadd_ps(c1, s1, q1);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);

            i += 16;
        }

        let mut total = hsum256_ps(_mm256_add_ps(sum0, sum1));
        while i < n {
            let d = *q_ptr.add(i) - (*c_ptr.add(i) as f32) * *s_ptr.add(i);
            total += d * d;
            i += 1;
        }
        total
    }
}

/// AVX2+FMA dot product and decoded squared norm over per-dimension SQ8 codes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sq8_dot_norm_avx2(
    query: &[f32],
    inv_scales: &[f32],
    offsets: &[f32],
    code: &[u8],
) -> (f32, f32) {
    unsafe {
        use std::arch::x86_64::*;
        let n = query
            .len()
            .min(inv_scales.len())
            .min(offsets.len())
            .min(code.len());
        let mut dot0 = _mm256_setzero_ps();
        let mut dot1 = _mm256_setzero_ps();
        let mut norm0 = _mm256_setzero_ps();
        let mut norm1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let q_ptr = query.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let o_ptr = offsets.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 16 <= n {
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i) as *const __m128i
            )));
            let dec0 = _mm256_fmadd_ps(
                c0,
                _mm256_loadu_ps(s_ptr.add(i)),
                _mm256_loadu_ps(o_ptr.add(i)),
            );
            let q0 = _mm256_loadu_ps(q_ptr.add(i));
            dot0 = _mm256_fmadd_ps(q0, dec0, dot0);
            norm0 = _mm256_fmadd_ps(dec0, dec0, norm0);

            let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i + 8) as *const __m128i
            )));
            let dec1 = _mm256_fmadd_ps(
                c1,
                _mm256_loadu_ps(s_ptr.add(i + 8)),
                _mm256_loadu_ps(o_ptr.add(i + 8)),
            );
            let q1 = _mm256_loadu_ps(q_ptr.add(i + 8));
            dot1 = _mm256_fmadd_ps(q1, dec1, dot1);
            norm1 = _mm256_fmadd_ps(dec1, dec1, norm1);

            i += 16;
        }

        let mut dot = hsum256_ps(_mm256_add_ps(dot0, dot1));
        let mut v_norm_sq = hsum256_ps(_mm256_add_ps(norm0, norm1));
        while i < n {
            let dec = (*c_ptr.add(i) as f32) * *s_ptr.add(i) + *o_ptr.add(i);
            dot += *q_ptr.add(i) * dec;
            v_norm_sq += dec * dec;
            i += 1;
        }
        (dot, v_norm_sq)
    }
}

/// AVX2+FMA L1 distance over per-dimension SQ8 codes using precomputed `q_shifted`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sq8_l1_avx2(q_shifted: &[f32], inv_scales: &[f32], code: &[u8]) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = q_shifted.len().min(inv_scales.len()).min(code.len());
        let sign_mask = _mm256_set1_ps(-0.0f32);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 16 <= n {
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i) as *const __m128i
            )));
            let d0 = _mm256_fnmadd_ps(
                c0,
                _mm256_loadu_ps(s_ptr.add(i)),
                _mm256_loadu_ps(q_ptr.add(i)),
            );
            sum0 = _mm256_add_ps(sum0, _mm256_andnot_ps(sign_mask, d0));

            let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i + 8) as *const __m128i
            )));
            let d1 = _mm256_fnmadd_ps(
                c1,
                _mm256_loadu_ps(s_ptr.add(i + 8)),
                _mm256_loadu_ps(q_ptr.add(i + 8)),
            );
            sum1 = _mm256_add_ps(sum1, _mm256_andnot_ps(sign_mask, d1));

            i += 16;
        }

        let mut total = hsum256_ps(_mm256_add_ps(sum0, sum1));
        while i < n {
            total += (*q_ptr.add(i) - (*c_ptr.add(i) as f32) * *s_ptr.add(i)).abs();
            i += 1;
        }
        total
    }
}

/// ARM64 NEON squared L2 distance over per-dimension SQ8 codes using precomputed
/// `q_shifted = query - offsets`: `diff = q_shifted - code * inv_scales`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sq8_l2_sq_neon(q_shifted: &[f32], inv_scales: &[f32], code: &[u8]) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let n = q_shifted.len().min(inv_scales.len()).min(code.len());
        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 8 <= n {
            let c16 = vmovl_u8(vld1_u8(c_ptr.add(i)));
            let c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16)));
            let d0 = vfmsq_f32(vld1q_f32(q_ptr.add(i)), c0, vld1q_f32(s_ptr.add(i)));
            sum0 = vfmaq_f32(sum0, d0, d0);

            let c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16)));
            let d1 = vfmsq_f32(vld1q_f32(q_ptr.add(i + 4)), c1, vld1q_f32(s_ptr.add(i + 4)));
            sum1 = vfmaq_f32(sum1, d1, d1);

            i += 8;
        }

        let mut total = vaddvq_f32(vaddq_f32(sum0, sum1));
        while i < n {
            let d = *q_ptr.add(i) - (*c_ptr.add(i) as f32) * *s_ptr.add(i);
            total += d * d;
            i += 1;
        }
        total
    }
}

/// ARM64 NEON dot product and decoded squared norm over per-dimension SQ8 codes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sq8_dot_norm_neon(
    query: &[f32],
    inv_scales: &[f32],
    offsets: &[f32],
    code: &[u8],
) -> (f32, f32) {
    unsafe {
        use std::arch::aarch64::*;
        let n = query
            .len()
            .min(inv_scales.len())
            .min(offsets.len())
            .min(code.len());
        let mut dot0 = vdupq_n_f32(0.0);
        let mut dot1 = vdupq_n_f32(0.0);
        let mut norm0 = vdupq_n_f32(0.0);
        let mut norm1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let q_ptr = query.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let o_ptr = offsets.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 8 <= n {
            let c16 = vmovl_u8(vld1_u8(c_ptr.add(i)));
            let c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16)));
            let dec0 = vfmaq_f32(vld1q_f32(o_ptr.add(i)), c0, vld1q_f32(s_ptr.add(i)));
            dot0 = vfmaq_f32(dot0, vld1q_f32(q_ptr.add(i)), dec0);
            norm0 = vfmaq_f32(norm0, dec0, dec0);

            let c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16)));
            let dec1 = vfmaq_f32(vld1q_f32(o_ptr.add(i + 4)), c1, vld1q_f32(s_ptr.add(i + 4)));
            dot1 = vfmaq_f32(dot1, vld1q_f32(q_ptr.add(i + 4)), dec1);
            norm1 = vfmaq_f32(norm1, dec1, dec1);

            i += 8;
        }

        let mut dot = vaddvq_f32(vaddq_f32(dot0, dot1));
        let mut v_norm_sq = vaddvq_f32(vaddq_f32(norm0, norm1));
        while i < n {
            let dec = (*c_ptr.add(i) as f32) * *s_ptr.add(i) + *o_ptr.add(i);
            dot += *q_ptr.add(i) * dec;
            v_norm_sq += dec * dec;
            i += 1;
        }
        (dot, v_norm_sq)
    }
}

/// ARM64 NEON L1 distance over per-dimension SQ8 codes using precomputed `q_shifted`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sq8_l1_neon(q_shifted: &[f32], inv_scales: &[f32], code: &[u8]) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let n = q_shifted.len().min(inv_scales.len()).min(code.len());
        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let q_ptr = q_shifted.as_ptr();
        let s_ptr = inv_scales.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 8 <= n {
            let c16 = vmovl_u8(vld1_u8(c_ptr.add(i)));
            let c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16)));
            let d0 = vfmsq_f32(vld1q_f32(q_ptr.add(i)), c0, vld1q_f32(s_ptr.add(i)));
            sum0 = vaddq_f32(sum0, vabsq_f32(d0));

            let c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16)));
            let d1 = vfmsq_f32(vld1q_f32(q_ptr.add(i + 4)), c1, vld1q_f32(s_ptr.add(i + 4)));
            sum1 = vaddq_f32(sum1, vabsq_f32(d1));

            i += 8;
        }

        let mut total = vaddvq_f32(vaddq_f32(sum0, sum1));
        while i < n {
            total += (*q_ptr.add(i) - (*c_ptr.add(i) as f32) * *s_ptr.add(i)).abs();
            i += 1;
        }
        total
    }
}

impl<'a> PreparedSqQuery<'a> {
    /// Evaluate calibrated asymmetric distance against a stored SQ8 code.
    /// Dispatches to AVX2+FMA on x86_64 and NEON on aarch64 so per-segment HNSW
    /// traversal gets full SIMD parity. Guaranteed finite (and non-negative
    /// for all metrics except `InnerProduct`, which returns `-dot` for MIPS).
    #[inline]
    pub fn distance(&self, encoded: &[u8]) -> f32 {
        let n = self
            .encoder
            .dim
            .min(self.query.len())
            .min(encoded.len())
            .min(self.encoder.offsets.len())
            .min(self.encoder.inv_scales.len())
            .min(self.q_shifted.len());

        let dist = match self.metric {
            VectorMetric::Cosine | VectorMetric::InnerProduct => {
                let (dot, v_norm_sq) = {
                    #[cfg(target_arch = "aarch64")]
                    {
                        // SAFETY: NEON is mandatory baseline on aarch64.
                        unsafe {
                            sq8_dot_norm_neon(
                                &self.query[..n],
                                &self.encoder.inv_scales[..n],
                                &self.encoder.offsets[..n],
                                &encoded[..n],
                            )
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        #[cfg(target_arch = "x86_64")]
                        if self.use_avx2 {
                            // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                            unsafe {
                                sq8_dot_norm_avx2(
                                    &self.query[..n],
                                    &self.encoder.inv_scales[..n],
                                    &self.encoder.offsets[..n],
                                    &encoded[..n],
                                )
                            }
                        } else {
                            let mut dot = 0.0f32;
                            let mut v_norm_sq = 0.0f32;
                            for j in 0..n {
                                let decoded = (encoded[j] as f32 * self.encoder.inv_scales[j])
                                    + self.encoder.offsets[j];
                                dot += self.query[j] * decoded;
                                v_norm_sq += decoded * decoded;
                            }
                            (dot, v_norm_sq)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut dot = 0.0f32;
                            let mut v_norm_sq = 0.0f32;
                            for j in 0..n {
                                let decoded = (encoded[j] as f32 * self.encoder.inv_scales[j])
                                    + self.encoder.offsets[j];
                                dot += self.query[j] * decoded;
                                v_norm_sq += decoded * decoded;
                            }
                            (dot, v_norm_sq)
                        }
                    }
                };
                if self.metric == VectorMetric::InnerProduct {
                    // True MIPS ranking (issue #150): higher dot wins, so the
                    // distance is negative dot and the ascending threshold
                    // logic is unchanged. Cosine keeps the angular conversion.
                    -dot
                } else {
                    let denom = (self.q_norm_sq * v_norm_sq).sqrt();
                    if denom > 1e-12 {
                        (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
                    } else {
                        1.0
                    }
                }
            }
            VectorMetric::L1 => {
                #[cfg(target_arch = "aarch64")]
                {
                    // SAFETY: NEON is mandatory baseline on aarch64.
                    unsafe {
                        sq8_l1_neon(
                            &self.q_shifted[..n],
                            &self.encoder.inv_scales[..n],
                            &encoded[..n],
                        )
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    #[cfg(target_arch = "x86_64")]
                    if self.use_avx2 {
                        // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                        unsafe {
                            sq8_l1_avx2(
                                &self.q_shifted[..n],
                                &self.encoder.inv_scales[..n],
                                &encoded[..n],
                            )
                        }
                    } else {
                        let mut dist = 0.0f32;
                        for j in 0..n {
                            let decoded = (encoded[j] as f32 * self.encoder.inv_scales[j])
                                + self.encoder.offsets[j];
                            dist += (self.query[j] - decoded).abs();
                        }
                        dist
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let mut dist = 0.0f32;
                        for j in 0..n {
                            let decoded = (encoded[j] as f32 * self.encoder.inv_scales[j])
                                + self.encoder.offsets[j];
                            dist += (self.query[j] - decoded).abs();
                        }
                        dist
                    }
                }
            }
            _ => {
                let dist_sq = {
                    #[cfg(target_arch = "aarch64")]
                    {
                        // SAFETY: NEON is mandatory baseline on aarch64.
                        unsafe {
                            sq8_l2_sq_neon(
                                &self.q_shifted[..n],
                                &self.encoder.inv_scales[..n],
                                &encoded[..n],
                            )
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        #[cfg(target_arch = "x86_64")]
                        if self.use_avx2 {
                            // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                            unsafe {
                                sq8_l2_sq_avx2(
                                    &self.q_shifted[..n],
                                    &self.encoder.inv_scales[..n],
                                    &encoded[..n],
                                )
                            }
                        } else {
                            let mut dist_sq = 0.0f32;
                            for j in 0..n {
                                let decoded = (encoded[j] as f32 * self.encoder.inv_scales[j])
                                    + self.encoder.offsets[j];
                                let diff = self.query[j] - decoded;
                                dist_sq += diff * diff;
                            }
                            dist_sq
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut dist_sq = 0.0f32;
                            for j in 0..n {
                                let decoded = (encoded[j] as f32 * self.encoder.inv_scales[j])
                                    + self.encoder.offsets[j];
                                let diff = self.query[j] - decoded;
                                dist_sq += diff * diff;
                            }
                            dist_sq
                        }
                    }
                };
                dist_sq.max(0.0).sqrt()
            }
        };

        if dist.is_finite() {
            if self.metric == VectorMetric::InnerProduct {
                dist
            } else {
                dist.max(0.0)
            }
        } else {
            f32::MAX
        }
    }

    /// SIMD-accelerated batch scan over contiguous SQ8 codes of stride `code_len`.
    /// Hoists AVX2+FMA detection once per cluster and prunes L2 candidates in
    /// squared space before `sqrt`.
    pub fn scan_codes<F>(
        &self,
        codes: &[u8],
        code_len: usize,
        initial_threshold: f32,
        mut on_hit: F,
    ) where
        F: FnMut(usize, f32) -> f32,
    {
        if code_len == 0 {
            return;
        }
        let n = self
            .encoder
            .dim
            .min(self.query.len())
            .min(code_len)
            .min(self.encoder.offsets.len())
            .min(self.encoder.inv_scales.len())
            .min(self.q_shifted.len());
        if n == 0 {
            return;
        }

        #[cfg(target_arch = "aarch64")]
        let threshold = initial_threshold;
        #[cfg(not(target_arch = "aarch64"))]
        let mut threshold = initial_threshold;

        #[cfg(target_arch = "aarch64")]
        {
            let inv_scales = &self.encoder.inv_scales[..n];
            match self.metric {
                VectorMetric::Cosine | VectorMetric::InnerProduct => {
                    // SAFETY: NEON is mandatory baseline on aarch64 and `n <= code_len`.
                    unsafe {
                        scan_dot_norm_sq8_neon(
                            &self.query[..n],
                            inv_scales,
                            &self.encoder.offsets[..n],
                            codes,
                            code_len,
                            n,
                            self.q_norm_sq,
                            self.metric == VectorMetric::InnerProduct,
                            threshold,
                            &mut on_hit,
                        );
                    }
                }
                VectorMetric::L1 => {
                    // SAFETY: NEON is mandatory baseline on aarch64 and `n <= code_len`.
                    unsafe {
                        scan_l1_sq8_neon(
                            &self.q_shifted[..n],
                            inv_scales,
                            codes,
                            code_len,
                            n,
                            threshold,
                            &mut on_hit,
                        );
                    }
                }
                _ => {
                    // SAFETY: NEON is mandatory baseline on aarch64 and `n <= code_len`.
                    unsafe {
                        scan_l2_sq8_neon(
                            &self.q_shifted[..n],
                            inv_scales,
                            codes,
                            code_len,
                            n,
                            threshold,
                            &mut on_hit,
                        );
                    }
                }
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            #[cfg(target_arch = "x86_64")]
            {
                let inv_scales = &self.encoder.inv_scales[..n];
                if is_x86_feature_detected!("avx512f") {
                    match self.metric {
                        VectorMetric::Cosine | VectorMetric::InnerProduct => {
                            // SAFETY: `avx512f` verified above and `n <= code_len`.
                            unsafe {
                                scan_dot_norm_sq8_avx512(
                                    &self.query[..n],
                                    inv_scales,
                                    &self.encoder.offsets[..n],
                                    codes,
                                    code_len,
                                    n,
                                    self.q_norm_sq,
                                    self.metric == VectorMetric::InnerProduct,
                                    threshold,
                                    &mut on_hit,
                                );
                            }
                        }
                        VectorMetric::L1 => {
                            // SAFETY: `avx512f` verified above and `n <= code_len`.
                            unsafe {
                                scan_l1_sq8_avx512(
                                    &self.q_shifted[..n],
                                    inv_scales,
                                    codes,
                                    code_len,
                                    n,
                                    threshold,
                                    &mut on_hit,
                                );
                            }
                        }
                        _ => {
                            // SAFETY: `avx512f` verified above and `n <= code_len`.
                            unsafe {
                                scan_l2_sq8_avx512(
                                    &self.q_shifted[..n],
                                    inv_scales,
                                    codes,
                                    code_len,
                                    n,
                                    threshold,
                                    &mut on_hit,
                                );
                            }
                        }
                    }
                    return;
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    match self.metric {
                        VectorMetric::Cosine | VectorMetric::InnerProduct => {
                            // SAFETY: `avx2` + `fma` verified above and `n <= code_len`.
                            unsafe {
                                scan_dot_norm_sq8_avx2(
                                    &self.query[..n],
                                    inv_scales,
                                    &self.encoder.offsets[..n],
                                    codes,
                                    code_len,
                                    n,
                                    self.q_norm_sq,
                                    self.metric == VectorMetric::InnerProduct,
                                    threshold,
                                    &mut on_hit,
                                );
                            }
                        }
                        VectorMetric::L1 => {
                            // SAFETY: `avx2` + `fma` verified above and `n <= code_len`.
                            unsafe {
                                scan_l1_sq8_avx2(
                                    &self.q_shifted[..n],
                                    inv_scales,
                                    codes,
                                    code_len,
                                    n,
                                    threshold,
                                    &mut on_hit,
                                );
                            }
                        }
                        _ => {
                            // SAFETY: `avx2` + `fma` verified above and `n <= code_len`.
                            unsafe {
                                scan_l2_sq8_avx2(
                                    &self.q_shifted[..n],
                                    inv_scales,
                                    codes,
                                    code_len,
                                    n,
                                    threshold,
                                    &mut on_hit,
                                );
                            }
                        }
                    }
                    return;
                }
            }

            // Portable scalar fallback.
            for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
                let dist = self.distance(code);
                if dist < threshold {
                    threshold = on_hit(local_id, dist);
                }
            }
        }
    }
}

impl Quantizer for SqEncoder {
    fn encode(&self, vector: &[f32]) -> Vec<u8> {
        let max_quant = ((1 << self.bits) - 1) as f32;
        let mut encoded = Vec::with_capacity(self.dim);
        // Cosine is norm-invariant: normalize before quantizing so the stored
        // codes and the query codes both live on the unit sphere. The graph
        // ranks with byte-space L2, which is then cosine-equivalent.
        let normalized: Vec<f32>;
        let v: &[f32] = if self.metric == VectorMetric::Cosine {
            let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                normalized = vector.iter().map(|x| x * inv).collect();
                &normalized
            } else {
                vector
            }
        } else {
            vector
        };
        for j in 0..self.dim.min(v.len()) {
            let q = ((v[j] - self.offsets[j]) * self.scales[j]).round();
            encoded.push(q.clamp(0.0, max_quant) as u8);
        }
        encoded
    }

    fn decode(&self, bytes: &[u8]) -> Vec<f32> {
        let mut decoded = Vec::with_capacity(self.dim);
        for j in 0..self.dim.min(bytes.len()) {
            decoded.push((bytes[j] as f32 * self.inv_scales[j]) + self.offsets[j]);
        }
        decoded
    }

    fn distance_adc(&self, query: &[f32], encoded: &[u8]) -> f32 {
        self.prepare_query(query, self.metric).distance(encoded)
    }

    fn name(&self) -> String {
        format!("sq_{}bit", self.bits)
    }

    fn bits(&self) -> usize {
        self.bits
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

/// Distance over SQ8 codes that decodes each dimension with its own scale and
/// then applies the index metric.
///
/// The HNSW graph stores `u8` codes, so a plain byte-space L2 (`DistL2u8`) is
/// only correct for isotropic quantization. SQ8 uses per-dimension scales, and
/// for cosine the byte-space L2 is dominated by the vector norm: an all-zero
/// vector sits at distance ~1.0 from every query, closer than the ~1.4 between
/// real unit vectors, so it ranks first instead of last. Decoding restores the
/// metric (cosine for angular datasets, L2 otherwise).
#[derive(Clone)]
pub struct DistSq8 {
    pub encoder: Arc<SqEncoder>,
}

impl Distance<u8> for DistSq8 {
    fn eval(&self, va: &[u8], vb: &[u8]) -> f32 {
        let n = va.len().min(vb.len()).min(self.encoder.dim);
        match self.encoder.metric {
            VectorMetric::Cosine => {
                let mut dot = 0.0f32;
                let mut na = 0.0f32;
                let mut nb = 0.0f32;
                for j in 0..n {
                    let a = va[j] as f32 * self.encoder.inv_scales[j] + self.encoder.offsets[j];
                    let b = vb[j] as f32 * self.encoder.inv_scales[j] + self.encoder.offsets[j];
                    dot += a * b;
                    na += a * a;
                    nb += b * b;
                }
                let denom = (na * nb).sqrt();
                if denom > 1e-12 {
                    (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
                } else {
                    1.0
                }
            }
            _ => {
                let mut dist_sq = 0.0f32;
                for j in 0..n {
                    let a = va[j] as f32 * self.encoder.inv_scales[j] + self.encoder.offsets[j];
                    let b = vb[j] as f32 * self.encoder.inv_scales[j] + self.encoder.offsets[j];
                    let diff = a - b;
                    dist_sq += diff * diff;
                }
                dist_sq
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #150 conformance: on an unnormalized corpus declared as
    /// inner_product, the quantized scan must rank by true dot product so
    /// Stage 1 and the exact Stage 2 rescore agree. The pre-fix behavior
    /// ranked by cosine here, which scrambles the top-k against the rescore
    /// whenever vector norms vary.
    #[test]
    fn test_sq8_scan_inner_product_ranks_by_true_dot() {
        let dim = 32;
        let mut rng_state: u64 = 777;
        let mut rand_f32 = || {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng_state >> 33) as f32 / (1u32 << 31) as f32) - 1.0
        };
        // Norms spread over an order of magnitude so IP and cosine orderings
        // genuinely differ.
        let vectors: Vec<Vec<f32>> = (0..128)
            .map(|i| {
                let norm = 1.0 + i as f32 * 0.15;
                let v: Vec<f32> = (0..dim).map(|_| rand_f32()).collect();
                let cur = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.into_iter().map(|x| x * norm / cur).collect()
            })
            .collect();
        let enc = SqEncoder::train(&vectors, 8, VectorMetric::InnerProduct).unwrap();
        let encoded: Vec<Vec<u8>> = vectors.iter().map(|v| enc.encode(v)).collect();
        let code_len = encoded[0].len();
        let mut flat = Vec::with_capacity(encoded.len() * code_len);
        for c in &encoded {
            flat.extend_from_slice(c);
        }

        let q = vectors[3].clone();
        let prep = enc.prepare_query(&q, VectorMetric::InnerProduct);
        let mut scanned = Vec::new();
        prep.scan_codes(&flat, code_len, f32::INFINITY, |id, dist| {
            scanned.push((id, dist));
            f32::INFINITY
        });
        assert_eq!(scanned.len(), vectors.len());

        // Exact Float32 inner products, as distances (what the Stage 2
        // rescore computes and sorts ascending).
        let mut exact: Vec<(usize, f32)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (i, -crate::core::index::distance::dot_product(v, &q)))
            .collect();
        exact.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let exact_ids: Vec<usize> = exact.iter().take(10).map(|(i, _)| *i).collect();

        scanned.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let scan_ids: Vec<usize> = scanned.iter().take(10).map(|(i, _)| *i).collect();

        let overlap = exact_ids.iter().filter(|id| scan_ids.contains(id)).count();
        assert!(
            overlap >= 8,
            "SQ8 IP scan top-10 overlaps exact IP top-10 in only {overlap}/10; \
             the scan is not ranking by true dot product (scan={scan_ids:?} exact={exact_ids:?})"
        );
    }

    #[test]
    fn test_sq8_encode_decode_roundtrip() {
        let dim = 16;
        let vectors = vec![
            (0..dim).map(|i| i as f32 * 1.5).collect::<Vec<f32>>(),
            (0..dim).map(|i| -(i as f32) * 2.0).collect::<Vec<f32>>(),
        ];
        let encoder = SqEncoder::train(&vectors, 8, VectorMetric::L2).unwrap();
        assert_eq!(encoder.dim, dim);
        assert_eq!(encoder.bits, 8);

        let test_vec = (0..dim).map(|i| (i as f32) * 0.5).collect::<Vec<f32>>();
        let encoded = encoder.encode(&test_vec);
        assert_eq!(encoded.len(), dim);
        let decoded = encoder.decode(&encoded);
        for j in 0..dim {
            assert!((test_vec[j] - decoded[j]).abs() < 0.5);
        }
    }

    #[test]
    fn test_sq8_adc_calibrated_l2_and_out_of_range_query() {
        let dim = 8;
        let seg1: Vec<Vec<f32>> = vec![vec![194.0; dim], vec![195.0; dim], vec![196.0; dim]];
        let seg2: Vec<Vec<f32>> = vec![vec![197.0; dim]];
        let query = vec![197.0f32; dim];

        let enc1 = SqEncoder::train(&seg1, 8, VectorMetric::L2).unwrap();
        let enc2 = SqEncoder::train(&seg2, 8, VectorMetric::L2).unwrap();

        let d_196 = enc1
            .prepare_query(&query, VectorMetric::L2)
            .distance(&enc1.encode(&seg1[2]));
        let d_197 = enc2
            .prepare_query(&query, VectorMetric::L2)
            .distance(&enc2.encode(&seg2[0]));

        let expected_196 = (dim as f32).sqrt();
        assert!(
            (d_196 - expected_196).abs() < 0.2,
            "SQ8 out-of-range query must not clamp to 0; got {d_196}, expected ~{expected_196}"
        );
        assert!(
            d_197 < 0.05,
            "SQ8 exact single-row match must score ~0, got {d_197}"
        );
    }

    #[test]
    fn test_sq8_scan_codes_matches_distance() {
        for dim in [12usize, 16, 128] {
            let mut rng_state: u64 = 777 + dim as u64;
            let mut rand_f32 = || {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng_state >> 33) as f32 / (1u32 << 31) as f32) * 10.0 - 5.0
            };
            let vectors: Vec<Vec<f32>> = (0..48)
                .map(|_| (0..dim).map(|_| rand_f32()).collect())
                .collect();
            let q = vectors[5].clone();

            for metric in [VectorMetric::L2, VectorMetric::Cosine, VectorMetric::L1] {
                let enc = SqEncoder::train(&vectors, 8, metric).unwrap();
                let encoded: Vec<Vec<u8>> = vectors.iter().map(|v| enc.encode(v)).collect();
                let code_len = encoded[0].len();
                let mut flat = Vec::with_capacity(encoded.len() * code_len);
                for c in &encoded {
                    flat.extend_from_slice(c);
                }

                let prep = enc.prepare_query(&q, metric);
                let mut scanned = Vec::new();
                prep.scan_codes(&flat, code_len, f32::INFINITY, |id, dist| {
                    scanned.push((id, dist));
                    f32::INFINITY
                });
                assert_eq!(scanned.len(), vectors.len());
                for (id, dist) in scanned {
                    let ref_dist = prep.distance(&encoded[id]);
                    assert!(
                        (dist - ref_dist).abs() < 1e-3,
                        "metric={metric:?} dim={dim} id={id}: scan {dist} != ref {ref_dist}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_sq8_batched_scan_covers_tails_and_all_metrics() {
        for dim in [15usize, 16, 17, 64, 128, 131] {
            let mut rng_state: u64 = 0x1234_5678 + dim as u64;
            let mut rand_f32 = || {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng_state >> 33) as f32 / (1u32 << 31) as f32) * 8.0 - 4.0
            };
            // 7 vectors exercises the 4-candidate batched path and 3-vector tail.
            let vectors: Vec<Vec<f32>> = (0..7)
                .map(|_| (0..dim).map(|_| rand_f32()).collect())
                .collect();
            let q = vectors[3].clone();

            for metric in [
                VectorMetric::L2,
                VectorMetric::Cosine,
                VectorMetric::InnerProduct,
                VectorMetric::L1,
            ] {
                let enc = SqEncoder::train(&vectors, 8, metric).unwrap();
                let encoded: Vec<Vec<u8>> = vectors.iter().map(|v| enc.encode(v)).collect();
                let code_len = encoded[0].len();
                let mut flat = Vec::with_capacity(encoded.len() * code_len);
                for c in &encoded {
                    flat.extend_from_slice(c);
                }
                let prep = enc.prepare_query(&q, metric);
                let mut scanned = Vec::new();
                prep.scan_codes(&flat, code_len, f32::INFINITY, |id, dist| {
                    scanned.push((id, dist));
                    f32::INFINITY
                });
                assert_eq!(scanned.len(), vectors.len(), "metric={metric:?} dim={dim}");
                for (id, dist) in scanned {
                    let ref_dist = prep.distance(&encoded[id]);
                    assert!(
                        (dist - ref_dist).abs() < 1e-3,
                        "metric={metric:?} dim={dim} id={id}: scan {dist} != ref {ref_dist}"
                    );
                }
            }
        }
    }
}
