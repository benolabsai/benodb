// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

#![allow(clippy::chunks_exact_to_as_chunks, unknown_lints)]

use simsimd::{BinarySimilarity, SpatialSimilarity};

/// Optimized distance functions for vector search
///
/// This module provides SIMD-accelerated distance metrics.
/// We use explicit loop unrolling and suggest the compiler use AVX2/NEON.
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    l2_distance_squared(a, b).sqrt()
}

/// L2 squared distance with an early-exit threshold.
///
/// Returns `None` as soon as the running sum exceeds `threshold`, so a
/// candidate that cannot beat the current k-th best is abandoned without
/// scanning the rest of the vector. Used by the flat scan, where the threshold
/// is the k-th best distance found so far.
///
/// The result is identical to [`l2_distance_squared`] whenever it returns
/// `Some`; `None` means "strictly worse than the threshold".
#[inline]
pub fn l2_distance_squared_early_exit(a: &[f32], b: &[f32], threshold: f32) -> Option<f32> {
    assert_eq!(
        a.len(),
        b.len(),
        "Vector lengths must match in l2_distance_squared_early_exit"
    );
    if !threshold.is_finite() {
        return Some(l2_distance_squared(a, b));
    }
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum += d * d;
        if sum > threshold {
            return None;
        }
    }
    Some(sum)
}

#[inline(always)]
pub fn l2_distance_squared(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "Vector lengths must match in l2_distance_squared"
    );
    // SimSIMD (issue #103) performs its own runtime feature detection and
    // dispatches to the best compiled kernel for this CPU: AVX2/AVX-512 on
    // x86, NEON/SVE on ARM. The portable loop below is both the fallback for
    // a `None` dispatch and the scalar reference the parity tests compare
    // against.
    //
    // Phase 1 of issue #147 therefore adds the AVX-512BW lane to the u8 code
    // path below, which previously stopped at AVX2. Duplicating the f32 loops
    // here would replace a tuned SimSIMD dispatch with a second implementation
    // of the same arithmetic.
    f32::l2sq(a, b)
        .map(|d| d as f32)
        .unwrap_or_else(|| l2_distance_squared_portable(a, b))
}

/// Portable, manually unrolled L2 distance implementation (works on all CPUs)
#[inline(always)]
fn l2_distance_squared_portable(a: &[f32], b: &[f32]) -> f32 {
    let _n = a.len();
    let mut sum = 0.0;

    let chunks = a.chunks_exact(16);
    let b_chunks = b.chunks_exact(16);
    let rem_a = chunks.remainder();
    let rem_b = b_chunks.remainder();

    for (a_chunk, b_chunk) in chunks.zip(b_chunks) {
        let mut local_sum = 0.0;
        for i in 0..16 {
            let diff = a_chunk[i] - b_chunk[i];
            local_sum += diff * diff;
        }
        sum += local_sum;
    }

    for (x, y) in rem_a.iter().zip(rem_b.iter()) {
        let diff = x - y;
        sum += diff * diff;
    }
    sum
}

#[inline(always)]
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    (1.0 - cosine_similarity(a, b)).max(0.0)
}

#[inline(always)]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot = dot_product(a, b);
    let norm_a = dot_product(a, a).sqrt();
    let norm_b = dot_product(b, b).sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot / (norm_a * norm_b)
}

#[inline(always)]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "Vector lengths must match in dot_product");
    // SimSIMD runtime dispatch (issue #103); the portable loop is the
    // fallback and the parity reference.
    f32::dot(a, b)
        .map(|d| d as f32)
        .unwrap_or_else(|| dot_product_portable(a, b))
}

#[inline(always)]
fn dot_product_portable(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    assert_eq!(n, b.len(), "Vectors must have the same length");

    let mut sum = 0.0;
    let chunks = a.chunks_exact(16);
    let b_chunks = b.chunks_exact(16);
    let rem_a = chunks.remainder();
    let rem_b = b_chunks.remainder();

    for (a_chunk, b_chunk) in chunks.zip(b_chunks) {
        let mut local_sum = 0.0;
        for i in 0..16 {
            local_sum += a_chunk[i] * b_chunk[i];
        }
        sum += local_sum;
    }

    for (x, y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }

    sum
}

/// Vectorized batch L2 distance calculation
pub fn l2_distance_batch<V: AsRef<[f32]> + Sync>(query: &[f32], vectors: &[V]) -> Vec<f32> {
    use rayon::prelude::*;
    vectors
        .par_iter()
        .map(|vec| l2_distance(query, vec.as_ref()))
        .collect()
}

/// Vectorized batch dot product calculation
pub fn dot_product_batch<V: AsRef<[f32]> + Sync>(query: &[f32], vectors: &[V]) -> Vec<f32> {
    use rayon::prelude::*;
    vectors
        .par_iter()
        .map(|vec| dot_product(query, vec.as_ref()))
        .collect()
}

/// Vectorized batch cosine similarity calculation
pub fn cosine_similarity_batch<V: AsRef<[f32]> + Sync>(query: &[f32], vectors: &[V]) -> Vec<f32> {
    use rayon::prelude::*;
    let norm_q = dot_product(query, query).sqrt();
    if norm_q == 0.0 {
        return vec![0.0; vectors.len()];
    }

    vectors
        .par_iter()
        .map(|vec| {
            let v = vec.as_ref();
            let dot = dot_product(query, v);
            let norm_v = dot_product(v, v).sqrt();
            if norm_v == 0.0 {
                0.0
            } else {
                dot / (norm_q * norm_v)
            }
        })
        .collect()
}

#[inline(always)]
pub fn l1_distance(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    assert_eq!(n, b.len(), "Vectors must have the same length");

    let mut sum = 0.0;
    let chunks = a.chunks_exact(16);
    let b_chunks = b.chunks_exact(16);
    let rem_a = chunks.remainder();
    let rem_b = b_chunks.remainder();

    for (a_chunk, b_chunk) in chunks.zip(b_chunks) {
        let mut local_sum = 0.0;
        for i in 0..16 {
            local_sum += (a_chunk[i] - b_chunk[i]).abs();
        }
        sum += local_sum;
    }

    for (x, y) in rem_a.iter().zip(rem_b.iter()) {
        sum += (x - y).abs();
    }
    sum
}

#[inline(always)]
pub fn hamming_distance(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    assert_eq!(n, b.len(), "Vectors must have the same length");

    let mut count = 0;
    let chunks = a.chunks_exact(16);
    let b_chunks = b.chunks_exact(16);
    let rem_a = chunks.remainder();
    let rem_b = b_chunks.remainder();

    for (a_chunk, b_chunk) in chunks.zip(b_chunks) {
        let mut local_count = 0;
        for i in 0..16 {
            if a_chunk[i] != b_chunk[i] {
                local_count += 1;
            }
        }
        count += local_count;
    }

    for (x, y) in rem_a.iter().zip(rem_b.iter()) {
        if x != y {
            count += 1;
        }
    }
    count as f32
}

/// Jaccard distance for sets.
///
/// NOTE: This implementation expects vectors of binary indicators (0.0 or 1.0).
/// While it handles non-binary floats, the semantics of intersection/union
/// implemented here are tailored for set membership. For general float
/// similarity, consider Cosine or L2 distance.
pub fn jaccard_distance(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    assert_eq!(n, b.len(), "Vectors must have the same length");

    let mut intersection = 0.0;
    let mut union = 0.0;

    for (x, y) in a.iter().zip(b.iter()) {
        if *x > 0.0 || *y > 0.0 {
            if *x == *y && *x > 0.0 {
                intersection += 1.0;
            }
            union += 1.0;
        }
    }

    if union == 0.0 {
        return 0.0;
    }

    1.0 - (intersection / union)
}

/// Bit-optimized Hamming distance for packed binary vectors (e.g. 1 bit per element)
pub fn hamming_distance_packed(a: &[u8], b: &[u8]) -> u32 {
    debug_assert_eq!(
        a.len(),
        b.len(),
        "Vector lengths must match in hamming_distance_packed"
    );
    // SimSIMD's `hamming_b8` counts differing bits across the byte words with
    // runtime-detected popcount/NEON kernels (issue #103). The portable
    // popcount loop is the fallback and the parity reference.
    u8::hamming(a, b)
        .map(|d| d as u32)
        .unwrap_or_else(|| hamming_distance_packed_portable(a, b))
}

/// Jaccard distance for bit-packed binary vectors (1 bit per element).
///
/// `1 - |A ∩ B| / |A ∪ B|` over the set bits. Returns `0.0` when the union is
/// empty (matching the dense definition).
pub fn jaccard_distance_packed(a: &[u8], b: &[u8]) -> f32 {
    // SimSIMD's `jaccard_b8` computes the same set-bit ratio with
    // runtime-detected kernels (issue #103); the popcount loop is the
    // fallback and the parity reference.
    u8::jaccard(a, b)
        .map(|d| d as f32)
        .unwrap_or_else(|| jaccard_distance_packed_portable(a, b))
}

#[inline(always)]
fn hamming_distance_packed_portable(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x ^ y).count_ones())
        .sum()
}

#[inline(always)]
fn jaccard_distance_packed_portable(a: &[u8], b: &[u8]) -> f32 {
    let mut intersection: u32 = 0;
    let mut union: u32 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        intersection += (x & y).count_ones();
        union += (x | y).count_ones();
    }
    if union == 0 {
        0.0
    } else {
        1.0 - (intersection as f32 / union as f32)
    }
}

/// Sparse dot product: intersection of two sorted index/value pairs
pub fn sparse_dot_product(
    a_indices: &[u32],
    a_values: &[f32],
    b_indices: &[u32],
    b_values: &[f32],
) -> f32 {
    let mut sum = 0.0;
    let mut i = 0;
    let mut j = 0;

    while i < a_indices.len() && j < b_indices.len() {
        if a_indices[i] == b_indices[j] {
            sum += a_values[i] * b_values[j];
            i += 1;
            j += 1;
        } else if a_indices[i] < b_indices[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    sum
}

/// L2 distance for sparse vectors
pub fn sparse_l2_distance_squared(
    a_indices: &[u32],
    a_values: &[f32],
    b_indices: &[u32],
    b_values: &[f32],
) -> f32 {
    let mut sum = 0.0;
    let mut i = 0;
    let mut j = 0;

    while i < a_indices.len() && j < b_indices.len() {
        if a_indices[i] == b_indices[j] {
            let diff = a_values[i] - b_values[j];
            sum += diff * diff;
            i += 1;
            j += 1;
        } else if a_indices[i] < b_indices[j] {
            sum += a_values[i] * a_values[i];
            i += 1;
        } else {
            sum += b_values[j] * b_values[j];
            j += 1;
        }
    }

    // Add remaining squared values
    while i < a_indices.len() {
        sum += a_values[i] * a_values[i];
        i += 1;
    }
    while j < b_indices.len() {
        sum += b_values[j] * b_values[j];
        j += 1;
    }

    sum
}

/// Optimized L2 distance for quantized u8 vectors.
///
/// x86 dispatch walks AVX-512BW, then AVX2, then the portable loop. The two
/// vector tiers accumulate exact integers, so their totals are bit identical
/// rather than merely close.
#[inline(always)]
pub fn l2_distance_u8(a: &[u8], b: &[u8]) -> f32 {
    debug_assert_eq!(
        a.len(),
        b.len(),
        "Vector lengths must match in l2_distance_u8"
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            return unsafe { l2_distance_u8_avx512bw(a, b) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { l2_distance_u8_avx2(a, b) };
        }
    }
    l2_distance_u8_portable(a, b)
}

#[inline(always)]
fn l2_distance_u8_portable(a: &[u8], b: &[u8]) -> f32 {
    let mut sum = 0;
    let chunks_a = a.chunks_exact(16);
    let chunks_b = b.chunks_exact(16);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
        for i in 0..16 {
            let diff = (ca[i] as i32) - (cb[i] as i32);
            sum += diff * diff;
        }
    }

    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        let diff = (x as i32) - (y as i32);
        sum += diff * diff;
    }
    sum as f32
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_u8_avx2(a: &[u8], b: &[u8]) -> f32 {
    unsafe {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        debug_assert_eq!(
            a.len(),
            b.len(),
            "Vector lengths must match in l2_distance_u8_avx2"
        );
        let n = a.len().min(b.len());
        let mut i = 0;
        let mut sum_vec = _mm256_setzero_si256();

        while i + 31 < n {
            let a_vec = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let b_vec = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);

            let zero = _mm256_setzero_si256();

            let a_lo = _mm256_unpacklo_epi8(a_vec, zero);
            let a_hi = _mm256_unpackhi_epi8(a_vec, zero);

            let b_lo = _mm256_unpacklo_epi8(b_vec, zero);
            let b_hi = _mm256_unpackhi_epi8(b_vec, zero);

            let diff_lo = _mm256_sub_epi16(a_lo, b_lo);
            let diff_hi = _mm256_sub_epi16(a_hi, b_hi);

            let sq_lo = _mm256_madd_epi16(diff_lo, diff_lo);
            let sq_hi = _mm256_madd_epi16(diff_hi, diff_hi);

            sum_vec = _mm256_add_epi32(sum_vec, sq_lo);
            sum_vec = _mm256_add_epi32(sum_vec, sq_hi);

            i += 32;
        }

        let mut sum_array = [0i32; 8];
        _mm256_storeu_si256(sum_array.as_mut_ptr() as *mut __m256i, sum_vec);
        let mut total = sum_array.iter().sum::<i32>();

        while i < n {
            let diff = (a[i] as i32) - (b[i] as i32);
            total += diff * diff;
            i += 1;
        }

        total as f32
    }
}

/// AVX-512BW squared L2 over u8 codes, 64 bytes per iteration.
///
/// The byte vectors are unsigned, so the difference is taken as
/// `max(a, b) - min(a, b)` and widened to 16 bit lanes before
/// `_mm512_madd_epi16` squares each pair into 32 bit accumulators. Integer
/// addition is associative, so the total matches [`l2_distance_u8_avx2`]
/// exactly. A masked load handles the tail without a scalar loop.
///
/// The i32 accumulator can hold a 255^2 difference in every lane for vector
/// lengths up to about one million, well past any embedding width.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn l2_distance_u8_avx512bw(a: &[u8], b: &[u8]) -> f32 {
    unsafe {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        debug_assert_eq!(
            a.len(),
            b.len(),
            "Vector lengths must match in l2_distance_u8_avx512bw"
        );
        let n = a.len().min(b.len());
        let mut i = 0usize;
        let mut acc = _mm512_setzero_si512();

        while i + 64 <= n {
            let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
            let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
            let diff = _mm512_sub_epi8(_mm512_max_epu8(va, vb), _mm512_min_epu8(va, vb));
            let lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(diff));
            let hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(diff));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(lo, lo));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(hi, hi));
            i += 64;
        }

        if i < n {
            let rem = n - i;
            let mask = if rem >= 64 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            };
            let va = _mm512_maskz_loadu_epi8(mask, a.as_ptr().add(i) as *const i8);
            let vb = _mm512_maskz_loadu_epi8(mask, b.as_ptr().add(i) as *const i8);
            let diff = _mm512_sub_epi8(_mm512_max_epu8(va, vb), _mm512_min_epu8(va, vb));
            let lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(diff));
            let hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(diff));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(lo, lo));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(hi, hi));
        }

        _mm512_reduce_add_epi32(acc) as f32
    }
}

/// Asymmetric Distance Calculation (ADC) for quantized vectors.
/// Calculates L2 distance between a float32 query and a quantized u8 vector.
#[inline(always)]
pub fn l2_distance_adc(query: &[f32], encoded: &[u8], offset: f32, scale: f32) -> f32 {
    let mut sum = 0.0;
    let inv_scale = 1.0 / scale;

    // Unrolled for performance
    let chunks_q = query.chunks_exact(8);
    let chunks_e = encoded.chunks_exact(8);
    let rem_q = chunks_q.remainder();
    let rem_e = chunks_e.remainder();

    for (q_chunk, e_chunk) in chunks_q.zip(chunks_e) {
        for i in 0..8 {
            let decoded = (e_chunk[i] as f32 * inv_scale) + offset;
            let diff = q_chunk[i] - decoded;
            sum += diff * diff;
        }
    }

    for (q, e) in rem_q.iter().zip(rem_e.iter()) {
        let decoded = (*e as f32 * inv_scale) + offset;
        let diff = *q - decoded;
        sum += diff * diff;
    }
    sum
}

/// Optimized L2 distance for packed 4-bit quantized vectors (u4),
/// supporting trailing 2-byte float16 scalar length factor (alpha).
#[inline(always)]
pub fn l2_distance_u4(a: &[u8], b: &[u8]) -> f32 {
    let (slice_a, slice_b, alpha_a, alpha_b) =
        if a.len() == b.len() && a.len() >= 4 && (a.len() - 2).is_multiple_of(2) {
            let n = a.len() - 2;
            let aa = crate::core::index::benoquant::f16_bytes_to_f32([a[n], a[n + 1]]);
            let ab = crate::core::index::benoquant::f16_bytes_to_f32([b[n], b[n + 1]]);
            (&a[..n], &b[..n], aa, ab)
        } else {
            (a, b, 1.0f32, 1.0f32)
        };

    let scale_diff = (alpha_a - alpha_b).abs();
    if scale_diff < 1e-4 && (alpha_a - 1.0).abs() < 1e-4 {
        let mut sum = 0;
        let chunks_a = slice_a.chunks_exact(16);
        let chunks_b = slice_b.chunks_exact(16);
        let rem_a = chunks_a.remainder();
        let rem_b = chunks_b.remainder();

        for (ca, cb) in chunks_a.zip(chunks_b) {
            for i in 0..16 {
                let x = ca[i];
                let y = cb[i];
                // Low nibbles
                let diff_low = ((x & 0x0F) as i32) - ((y & 0x0F) as i32);
                sum += diff_low * diff_low;
                // High nibbles
                let diff_high = ((x >> 4) as i32) - ((y >> 4) as i32);
                sum += diff_high * diff_high;
            }
        }

        for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
            let diff_low = ((x & 0x0F) as i32) - ((y & 0x0F) as i32);
            sum += diff_low * diff_low;
            let diff_high = ((x >> 4) as i32) - ((y >> 4) as i32);
            sum += diff_high * diff_high;
        }
        sum as f32
    } else {
        // When norms vary (alpha_a != alpha_b), 4-bit nibbles in [0, 15] must be centered
        // around their Gaussian FWHT midpoint (7.5). Otherwise, zero-mean coordinates
        // incur a spurious distance penalty proportional to (7.5 * (alpha_a - alpha_b))^2.
        let mut sum = 0.0f32;
        for (&x, &y) in slice_a.iter().zip(slice_b.iter()) {
            let x_low = (x & 0x0F) as f32 - 7.5;
            let y_low = (y & 0x0F) as f32 - 7.5;
            let d_low = alpha_a * x_low - alpha_b * y_low;
            sum += d_low * d_low;

            let x_high = ((x >> 4) & 0x0F) as f32 - 7.5;
            let y_high = ((y >> 4) & 0x0F) as f32 - 7.5;
            let d_high = alpha_a * x_high - alpha_b * y_high;
            sum += d_high * d_high;
        }
        sum
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DistL2u8 {
    /// Byte length of quantized coordinates before any trailing `f16` renorm scalar.
    /// `None` compares the full slice (unrenormalized codes).
    payload_len: Option<usize>,
}

impl DistL2u8 {
    pub fn from_encoder(tq: &crate::core::index::benoquant::TurboQuantEncoder) -> Self {
        Self {
            payload_len: tq.has_renorm().then(|| tq.padded_dim()),
        }
    }

    #[inline(always)]
    pub fn distance(&self, a: &[u8], b: &[u8]) -> f32 {
        let (a, b) = match self.payload_len {
            Some(n) if a.len() >= n && b.len() >= n => (&a[..n], &b[..n]),
            _ => (a, b),
        };
        l2_distance_u8(a, b)
    }
}

impl super::hnsw_rs::dist::Distance<u8> for DistL2u8 {
    fn eval(&self, va: &[u8], vb: &[u8]) -> f32 {
        self.distance(va, vb)
    }
}

#[derive(Debug, Clone, Default)]
pub struct DistL2u4 {
    /// Fitted 16 level TQ4 codebook. `None` keeps the legacy uniform decode,
    /// where nibble indices are comparable as bytes.
    levels: Option<std::sync::Arc<[f32; 16]>>,
    /// Per coordinate shift and scale, stored as `[shift.., scale..]`.
    calibration: Option<std::sync::Arc<[f32]>>,
}

impl DistL2u4 {
    /// Build the distance for a TQ4 encoder's codebook. An empty slice keeps
    /// the legacy byte space ranking.
    pub fn from_levels(levels: Option<&[f32]>) -> Self {
        let levels = levels
            .and_then(|l| <&[f32; 16]>::try_from(l).ok())
            .map(|l| std::sync::Arc::new(*l));
        Self {
            levels,
            calibration: None,
        }
    }

    /// Build the distance from an encoder, carrying both the codebook and the
    /// optional per coordinate calibration.
    pub fn from_encoder(encoder: &crate::core::index::benoquant::BenoQuantEncoder) -> Self {
        let mut distance = Self::from_levels(encoder.level_codebook());
        if distance.levels.is_some()
            && let Some(calibration) = encoder.calibration_payload()
        {
            distance.calibration = Some(std::sync::Arc::from(calibration));
        }
        distance
    }

    #[inline(always)]
    pub fn distance(&self, a: &[u8], b: &[u8]) -> f32 {
        match (&self.levels, &self.calibration) {
            (Some(levels), Some(calibration)) => {
                l2_distance_u4_calibrated(a, b, levels, calibration)
            }
            (Some(levels), None) => l2_distance_u4_levels(a, b, levels),
            (None, _) => l2_distance_u4(a, b),
        }
    }
}

impl super::hnsw_rs::dist::Distance<u8> for DistL2u4 {
    fn eval(&self, va: &[u8], vb: &[u8]) -> f32 {
        self.distance(va, vb)
    }
}

/// L2 distance between two 4-bit codes decoded through the same fitted level
/// codebook. Both codes carry their own f16 renormalization scalar in the last
/// two bytes.
#[inline]
pub fn l2_distance_u4_levels(a: &[u8], b: &[u8], levels: &[f32; 16]) -> f32 {
    let (slice_a, slice_b, alpha_a, alpha_b) =
        if a.len() == b.len() && a.len() >= 4 && (a.len() - 2).is_multiple_of(2) {
            let n = a.len() - 2;
            let aa = crate::core::index::benoquant::f16_bytes_to_f32([a[n], a[n + 1]]);
            let ab = crate::core::index::benoquant::f16_bytes_to_f32([b[n], b[n + 1]]);
            (&a[..n], &b[..n], aa, ab)
        } else {
            (a, b, 1.0f32, 1.0f32)
        };

    #[cfg(target_arch = "x86_64")]
    if slice_a.len() >= 16
        && slice_a.len() == slice_b.len()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
    {
        // SAFETY: both AVX-512 features were verified above and the lengths match.
        return unsafe {
            l2_distance_u4_levels_avx512bw(slice_a, slice_b, levels, alpha_a, alpha_b)
        };
    }

    #[cfg(target_arch = "x86_64")]
    if slice_a.len() >= 8
        && slice_a.len() == slice_b.len()
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
    {
        // SAFETY: `avx2` and `fma` were verified above, and `slice_a.len() == slice_b.len()`.
        return unsafe { l2_distance_u4_levels_avx2(slice_a, slice_b, levels, alpha_a, alpha_b) };
    }

    l2_distance_u4_levels_scalar(slice_a, slice_b, levels, alpha_a, alpha_b)
}

#[inline]
fn l2_distance_u4_levels_scalar(
    slice_a: &[u8],
    slice_b: &[u8],
    levels: &[f32; 16],
    alpha_a: f32,
    alpha_b: f32,
) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in slice_a.iter().zip(slice_b.iter()) {
        let d_low = alpha_a * levels[(x & 0x0F) as usize] - alpha_b * levels[(y & 0x0F) as usize];
        sum += d_low * d_low;
        let d_high = alpha_a * levels[((x >> 4) & 0x0F) as usize]
            - alpha_b * levels[((y >> 4) & 0x0F) as usize];
        sum += d_high * d_high;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_distance_u4_levels_avx2(
    slice_a: &[u8],
    slice_b: &[u8],
    levels: &[f32; 16],
    alpha_a: f32,
    alpha_b: f32,
) -> f32 {
    unsafe {
        use std::arch::x86_64::*;

        let len = slice_a.len().min(slice_b.len());
        let alpha_a_v = _mm256_set1_ps(alpha_a);
        let alpha_b_v = _mm256_set1_ps(alpha_b);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();

        let a_ptr = slice_a.as_ptr();
        let b_ptr = slice_b.as_ptr();
        let mut i = 0usize;

        while i + 8 <= len {
            let pa = _mm_loadl_epi64(a_ptr.add(i) as *const __m128i);
            let pb = _mm_loadl_epi64(b_ptr.add(i) as *const __m128i);

            let a_lo = _mm_and_si128(pa, mask_0f);
            let a_hi = _mm_and_si128(_mm_srli_epi16(pa, 4), mask_0f);
            let a_interleaved = _mm_unpacklo_epi8(a_lo, a_hi);

            let b_lo = _mm_and_si128(pb, mask_0f);
            let b_hi = _mm_and_si128(_mm_srli_epi16(pb, 4), mask_0f);
            let b_interleaved = _mm_unpacklo_epi8(b_lo, b_hi);

            let va0 = crate::core::index::benoquant::permute16_ps(
                levels,
                _mm256_cvtepu8_epi32(a_interleaved),
            );
            let vb0 = crate::core::index::benoquant::permute16_ps(
                levels,
                _mm256_cvtepu8_epi32(b_interleaved),
            );
            let d0 = _mm256_fmsub_ps(alpha_a_v, va0, _mm256_mul_ps(alpha_b_v, vb0));
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);

            let a_hi64 = _mm_srli_si128::<8>(a_interleaved);
            let b_hi64 = _mm_srli_si128::<8>(b_interleaved);
            let va1 =
                crate::core::index::benoquant::permute16_ps(levels, _mm256_cvtepu8_epi32(a_hi64));
            let vb1 =
                crate::core::index::benoquant::permute16_ps(levels, _mm256_cvtepu8_epi32(b_hi64));
            let d1 = _mm256_fmsub_ps(alpha_a_v, va1, _mm256_mul_ps(alpha_b_v, vb1));
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);

            i += 8;
        }

        let mut total = crate::core::index::benoquant::hsum256_ps(_mm256_add_ps(sum0, sum1));
        if i < len {
            total += l2_distance_u4_levels_scalar(
                &slice_a[i..len],
                &slice_b[i..len],
                levels,
                alpha_a,
                alpha_b,
            );
        }
        total
    }
}

/// AVX-512BW version of [`l2_distance_u4_levels_avx2`]: 16 bytes (32 nibbles)
/// per iteration. `_mm512_permutexvar_ps` looks up 16 levels in one
/// instruction instead of the AVX2 two-register blend.
///
/// Floating-point accumulation order differs from the scalar path (associative
/// reassociation), so the differential test compares within a small tolerance.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn l2_distance_u4_levels_avx512bw(
    slice_a: &[u8],
    slice_b: &[u8],
    levels: &[f32; 16],
    alpha_a: f32,
    alpha_b: f32,
) -> f32 {
    unsafe {
        use std::arch::x86_64::*;

        let len = slice_a.len().min(slice_b.len());
        let levels_v = _mm512_loadu_ps(levels.as_ptr());
        let alpha_a_v = _mm512_set1_ps(alpha_a);
        let alpha_b_v = _mm512_set1_ps(alpha_b);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut sum = _mm512_setzero_ps();

        let a_ptr = slice_a.as_ptr();
        let b_ptr = slice_b.as_ptr();
        let mut i = 0usize;

        while i + 16 <= len {
            let pa = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
            let pb = _mm_loadu_si128(b_ptr.add(i) as *const __m128i);

            let a_lo = _mm_and_si128(pa, mask_0f);
            let a_hi = _mm_and_si128(_mm_srli_epi16(pa, 4), mask_0f);
            let a_lo16 = _mm_unpacklo_epi8(a_lo, a_hi);
            let a_hi16 = _mm_unpackhi_epi8(a_lo, a_hi);

            let b_lo = _mm_and_si128(pb, mask_0f);
            let b_hi = _mm_and_si128(_mm_srli_epi16(pb, 4), mask_0f);
            let b_lo16 = _mm_unpacklo_epi8(b_lo, b_hi);
            let b_hi16 = _mm_unpackhi_epi8(b_lo, b_hi);

            let va0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(a_lo16), levels_v);
            let vb0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(b_lo16), levels_v);
            let d0 = _mm512_fmsub_ps(alpha_a_v, va0, _mm512_mul_ps(alpha_b_v, vb0));
            sum = _mm512_fmadd_ps(d0, d0, sum);

            let va1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(a_hi16), levels_v);
            let vb1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(b_hi16), levels_v);
            let d1 = _mm512_fmsub_ps(alpha_a_v, va1, _mm512_mul_ps(alpha_b_v, vb1));
            sum = _mm512_fmadd_ps(d1, d1, sum);

            i += 16;
        }

        let mut total = _mm512_reduce_add_ps(sum);
        if i < len {
            total += l2_distance_u4_levels_scalar(
                &slice_a[i..len],
                &slice_b[i..len],
                levels,
                alpha_a,
                alpha_b,
            );
        }
        total
    }
}

/// L2 distance between two calibrated TQ4 codes. `calibration` is
/// `[shift_0..shift_n-1, scale_0..scale_n-1]` over nibbles, so the decoded
/// value is `alpha * (levels[code] * scale[i] + shift[i])`.
#[inline]
pub fn l2_distance_u4_calibrated(
    a: &[u8],
    b: &[u8],
    levels: &[f32; 16],
    calibration: &[f32],
) -> f32 {
    let (slice_a, slice_b, alpha_a, alpha_b) =
        if a.len() == b.len() && a.len() >= 4 && (a.len() - 2).is_multiple_of(2) {
            let n = a.len() - 2;
            let aa = crate::core::index::benoquant::f16_bytes_to_f32([a[n], a[n + 1]]);
            let ab = crate::core::index::benoquant::f16_bytes_to_f32([b[n], b[n + 1]]);
            (&a[..n], &b[..n], aa, ab)
        } else {
            (a, b, 1.0f32, 1.0f32)
        };
    let dims = slice_a.len() * 2;
    if calibration.len() != 2 * dims {
        return l2_distance_u4_levels(a, b, levels);
    }
    let (shift, scale) = calibration.split_at(dims);

    let mut sum = 0.0f32;
    let mut i = 0usize;
    for (&x, &y) in slice_a.iter().zip(slice_b.iter()) {
        let x_low = levels[(x & 0x0F) as usize] * scale[i] + shift[i];
        let y_low = levels[(y & 0x0F) as usize] * scale[i] + shift[i];
        let d_low = alpha_a * x_low - alpha_b * y_low;
        sum += d_low * d_low;
        i += 1;
        let x_high = levels[((x >> 4) & 0x0F) as usize] * scale[i] + shift[i];
        let y_high = levels[((y >> 4) & 0x0F) as usize] * scale[i] + shift[i];
        let d_high = alpha_a * x_high - alpha_b * y_high;
        sum += d_high * d_high;
        i += 1;
    }
    sum
}

#[cfg(test)]
mod sparse_dense_equivalence_tests {
    use super::*;

    /// The sparse GPU path converts sparse vectors to dense and reuses the dense
    /// kernels, so the two must agree on the converted data.
    #[test]
    fn sparse_and_dense_l2_agree() {
        let dim = 64usize;
        let a_idx = vec![0u32, 5, 10, 63];
        let a_val = vec![1.0f32, 2.0, 3.0, 4.0];
        let b_idx = vec![0u32, 5, 20];
        let b_val = vec![1.0f32, 1.0, 5.0];

        let sparse = sparse_l2_distance_squared(&a_idx, &a_val, &b_idx, &b_val);

        let mut a_dense = vec![0.0f32; dim];
        for (&i, &v) in a_idx.iter().zip(a_val.iter()) {
            a_dense[i as usize] = v;
        }
        let mut b_dense = vec![0.0f32; dim];
        for (&i, &v) in b_idx.iter().zip(b_val.iter()) {
            b_dense[i as usize] = v;
        }
        let dense = l2_distance_squared(&a_dense, &b_dense);

        assert!(
            (sparse - dense).abs() < 1e-6,
            "sparse={sparse} dense={dense}"
        );
    }

    #[test]
    fn sparse_and_dense_dot_agree() {
        let dim = 32usize;
        let a_idx = vec![1u32, 4, 9];
        let a_val = vec![2.0f32, 3.0, 5.0];
        let b_idx = vec![1u32, 4, 17];
        let b_val = vec![1.0f32, 2.0, 7.0];

        let sparse = sparse_dot_product(&a_idx, &a_val, &b_idx, &b_val);

        let mut a_dense = vec![0.0f32; dim];
        for (&i, &v) in a_idx.iter().zip(a_val.iter()) {
            a_dense[i as usize] = v;
        }
        let mut b_dense = vec![0.0f32; dim];
        for (&i, &v) in b_idx.iter().zip(b_val.iter()) {
            b_dense[i as usize] = v;
        }
        let dense = dot_product(&a_dense, &b_dense);

        assert!(
            (sparse - dense).abs() < 1e-6,
            "sparse={sparse} dense={dense}"
        );
    }

    #[test]
    fn u4_levels_simd_matches_scalar_with_renorm_and_tail() {
        let levels: [f32; 16] = [
            -2.1, -1.5, -1.1, -0.8, -0.5, -0.3, -0.15, -0.05, 0.05, 0.15, 0.3, 0.5, 0.8, 1.1, 1.5,
            2.1,
        ];
        // 64 payload bytes (128 dims) + 2 f16 alpha bytes, and a 12-byte (24 dims) tail test.
        for payload_len in [64usize, 12usize] {
            let mut a = vec![0u8; payload_len + 2];
            let mut b = vec![0u8; payload_len + 2];
            for i in 0..payload_len {
                a[i] = (((i * 7 + 3) & 0x0F) | (((i * 5 + 1) & 0x0F) << 4)) as u8;
                b[i] = (((i * 3 + 9) & 0x0F) | (((i * 11 + 2) & 0x0F) << 4)) as u8;
            }
            // Non-unit f16 alphas: 1.25 (0x3D00) and 0.75 (0x3A00) in little-endian.
            a[payload_len] = 0x00;
            a[payload_len + 1] = 0x3D;
            b[payload_len] = 0x00;
            b[payload_len + 1] = 0x3A;

            let got = l2_distance_u4_levels(&a, &b, &levels);
            let want = l2_distance_u4_levels_scalar(
                &a[..payload_len],
                &b[..payload_len],
                &levels,
                crate::core::index::benoquant::f16_bytes_to_f32([
                    a[payload_len],
                    a[payload_len + 1],
                ]),
                crate::core::index::benoquant::f16_bytes_to_f32([
                    b[payload_len],
                    b[payload_len + 1],
                ]),
            );
            assert!(
                (got - want).abs() < 1e-4,
                "payload_len={payload_len}: got={got} want={want}"
            );
        }
    }

    #[test]
    fn dist_l2_u8_from_encoder_ignores_trailing_f16_renorm_bytes() {
        let mut tq = crate::core::index::benoquant::BenoQuantEncoder::new(16, 8, -1.0, 100.0);
        tq.renorm = Some(true);
        let dist = DistL2u8::from_encoder(&tq);
        let mut a = vec![10u8; 18];
        let mut b = vec![10u8; 18];
        // Corrupt only the 2 trailing f16 renorm bytes; coordinate distance must stay 0.
        a[16] = 0x00;
        a[17] = 0x3C;
        b[16] = 0xFF;
        b[17] = 0x7B;
        assert_eq!(dist.distance(&a, &b), 0.0);
        assert!(DistL2u8::default().distance(&a, &b) > 0.0);
    }
}

#[cfg(test)]
mod early_exit_tests {
    use super::*;

    #[test]
    fn infinite_threshold_matches_full_distance() {
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [4.0f32, 3.0, 2.0, 1.0];
        let full = l2_distance_squared(&a, &b);
        let got = l2_distance_squared_early_exit(&a, &b, f32::INFINITY).unwrap();
        assert_eq!(full, got);
    }

    #[test]
    fn threshold_at_or_above_distance_returns_some() {
        let a = [0.0f32, 0.0, 0.0];
        let b = [1.0f32, 1.0, 1.0];
        let full = l2_distance_squared(&a, &b); // 3.0
        assert_eq!(l2_distance_squared_early_exit(&a, &b, full).unwrap(), full);
        assert_eq!(
            l2_distance_squared_early_exit(&a, &b, full + 1.0).unwrap(),
            full
        );
    }

    #[test]
    fn threshold_below_distance_returns_none() {
        let a = [0.0f32, 0.0, 0.0];
        let b = [1.0f32, 1.0, 1.0];
        let full = l2_distance_squared(&a, &b); // 3.0
        assert!(l2_distance_squared_early_exit(&a, &b, full - 0.5).is_none());
        assert!(l2_distance_squared_early_exit(&a, &b, 0.0).is_none());
    }

    /// The streaming top-k used by the flat scan must produce exactly the same
    /// result as the previous full-scan-then-stable-sort-then-truncate.
    #[test]
    fn streaming_topk_matches_full_sort() {
        let q = [0.5f32, 0.5, 0.5, 0.5];
        // Deliberately include ties to exercise insertion-order stability.
        let candidates: Vec<Vec<f32>> = vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, 1.0],
            vec![0.5, 0.5, 0.5, 0.5],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![2.0, 2.0, 2.0, 2.0],
            vec![0.5, 0.5, 0.5, 0.5],
            vec![0.25, 0.25, 0.25, 0.25],
        ];
        let k = 3;

        // Reference: full distances, stable sort, truncate.
        let mut reference: Vec<(usize, f32)> = candidates
            .iter()
            .enumerate()
            .map(|(i, v)| (i, l2_distance_squared(v, &q)))
            .collect();
        reference.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        reference.truncate(k);

        // Streaming bounded top-k with early exit.
        let mut topk: Vec<(usize, f32)> = Vec::with_capacity(k);
        for (i, v) in candidates.iter().enumerate() {
            let threshold = if topk.len() >= k {
                topk.last().map(|(_, d)| *d).unwrap_or(f32::INFINITY)
            } else {
                f32::INFINITY
            };
            let dist = match l2_distance_squared_early_exit(v, &q, threshold) {
                Some(d) => d,
                None => continue,
            };
            if topk.len() < k {
                let pos = topk.partition_point(|(_, d)| *d <= dist);
                topk.insert(pos, (i, dist));
            } else if dist < topk.last().map(|(_, d)| *d).unwrap_or(f32::INFINITY) {
                let pos = topk.partition_point(|(_, d)| *d <= dist);
                topk.insert(pos, (i, dist));
                topk.pop();
            }
        }

        assert_eq!(topk, reference);
    }

    #[test]
    #[should_panic(expected = "Vector lengths must match in l2_distance_squared")]
    fn simd_distance_dimension_mismatch_panics() {
        let a = vec![1.0f32; 64];
        let b = vec![1.0f32; 32];
        let _ = l2_distance_squared(&a, &b);
    }

    /// Issue #103 acceptance: the SimSIMD-dispatched kernels agree with the
    /// scalar reference. SimSIMD accumulates in a different order than the
    /// portable loop, so the comparison carries a relative tolerance instead
    /// of exact equality; identical inputs (zero distance, integer dot) stay
    /// exact.
    #[test]
    fn simsimd_dispatch_matches_scalar_reference() {
        // Deterministic pseudo-random vectors of a length that exercises
        // every kernel's unrolled body plus a remainder.
        let n = 137;
        let a: Vec<f32> = (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        let b: Vec<f32> = (0..n)
            .map(|i| ((i * 53 % 97) as f32 - 48.0) / 24.0)
            .collect();

        let l2_ref = l2_distance_squared_portable(&a, &b);
        let l2 = l2_distance_squared(&a, &b);
        assert!(
            (l2 - l2_ref).abs() <= 1e-3 * l2_ref.max(1.0),
            "L2 dispatch {l2} vs scalar {l2_ref}"
        );

        let dot_ref = dot_product_portable(&a, &b);
        let dot = dot_product(&a, &b);
        assert!(
            (dot - dot_ref).abs() <= 1e-3 * dot_ref.abs().max(1.0),
            "dot dispatch {dot} vs scalar {dot_ref}"
        );

        // Identical inputs: L2 is exactly zero regardless of accumulation
        // order; the self dot product agrees to accumulation-order precision.
        assert_eq!(l2_distance_squared(&a, &a), 0.0);
        let self_dot_ref = dot_product_portable(&a, &a);
        let self_dot = dot_product(&a, &a);
        assert!(
            (self_dot - self_dot_ref).abs() <= 1e-3 * self_dot_ref.abs().max(1.0),
            "self dot dispatch {self_dot} vs scalar {self_dot_ref}"
        );

        // Packed binary: SimSIMD's hamming counts differing bits, exactly
        // like the portable popcount loop, so parity is exact.
        let au8: Vec<u8> = (0..n).map(|i| (i * 89 % 256) as u8).collect();
        let bu8: Vec<u8> = (0..n).map(|i| (i * 61 % 256) as u8).collect();
        let h_ref = hamming_distance_packed_portable(&au8, &bu8);
        assert_eq!(hamming_distance_packed(&au8, &bu8), h_ref);

        let j_ref = jaccard_distance_packed_portable(&au8, &bu8);
        let j = jaccard_distance_packed(&au8, &bu8);
        assert!(
            (j - j_ref).abs() <= 1e-6,
            "jaccard dispatch {j} vs scalar {j_ref}"
        );
    }
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod simd_tier_tests {
    use super::*;

    /// AVX-512BW and AVX2 accumulate the same integers, so their u8 L2 totals
    /// must match bit for bit, not within a tolerance. The masked tail path is
    /// exercised at every length from 1 to 200.
    #[test]
    fn avx512bw_u8_l2_is_bit_identical_to_avx2() {
        let have_avx2 = is_x86_feature_detected!("avx2");
        let have_avx512 =
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw");
        // The dedicated workflow sets this and fails the job when the runner
        // does not report the feature. A probe that always passes is worthless.
        let required = std::env::var_os("BDB_REQUIRE_AVX512BW").is_some();
        assert!(
            !required || have_avx512,
            "BDB_REQUIRE_AVX512BW is set but the CPU does not report avx512f + avx512bw"
        );
        if !have_avx512 || !have_avx2 {
            return;
        }

        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        };
        let n = 200usize;
        let a: Vec<u8> = (0..n).map(|_| next()).collect();
        let b: Vec<u8> = (0..n).map(|_| next()).collect();

        for len in 0..=n {
            // SAFETY: both features were detected above.
            let avx2 = unsafe { l2_distance_u8_avx2(&a[..len], &b[..len]) };
            let avx512 = unsafe { l2_distance_u8_avx512bw(&a[..len], &b[..len]) };
            let portable = l2_distance_u8_portable(&a[..len], &b[..len]);
            assert_eq!(
                avx512.to_bits(),
                avx2.to_bits(),
                "len={len}: avx512 {avx512} != avx2 {avx2}"
            );
            assert_eq!(
                avx512.to_bits(),
                portable.to_bits(),
                "len={len}: avx512 {avx512} != portable {portable}"
            );
        }
    }

    /// AVX-512BW u4 codebook distance must agree with the scalar reference
    /// (within float reassociation tolerance) for every length, including
    /// non-multiple-of-16 tails.
    #[test]
    fn avx512bw_u4_levels_matches_scalar() {
        let have_avx512 =
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw");
        let required = std::env::var_os("BDB_REQUIRE_AVX512BW").is_some();
        assert!(
            !required || have_avx512,
            "BDB_REQUIRE_AVX512BW is set but the CPU does not report avx512f + avx512bw"
        );
        if !have_avx512 {
            return;
        }

        let levels: [f32; 16] = std::array::from_fn(|i| -1.5 + i as f32 * 0.2);
        let mut state: u64 = 0x243F_6A88_85A3_08D3;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        };
        let n = 96usize;
        let a: Vec<u8> = (0..n).map(|_| next()).collect();
        let b: Vec<u8> = (0..n).map(|_| next()).collect();

        for len in 0..=n {
            let expected = l2_distance_u4_levels_scalar(&a[..len], &b[..len], &levels, 1.25, 0.75);
            // SAFETY: AVX-512F + AVX-512BW were detected above.
            let got = unsafe {
                l2_distance_u4_levels_avx512bw(&a[..len], &b[..len], &levels, 1.25, 0.75)
            };
            let tol = 1e-4 * (1.0 + expected.abs());
            assert!(
                (got - expected).abs() <= tol,
                "len={len}: avx512 {got} vs scalar {expected}"
            );
        }
    }
}
