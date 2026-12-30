// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use crate::core::index::{Quantizer, VectorMetric};
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Deterministic, stateless Rademacher sign function.
/// Maps dimension index `i` deterministically to +1.0 or -1.0 using SplitMix64.
/// Eliminates the DC energy spike on non-negative feature spaces (e.g., GIST, MNIST).
#[inline(always)]
pub fn rademacher_sign(i: usize) -> f32 {
    let mut x = (i as u64).wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^= x >> 31;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

/// Converts an f32 scalar into a 2-byte IEEE 754-2008 binary16 (f16) in little-endian order.
#[inline(always)]
pub fn f32_to_f16_bytes(val: f32) -> [u8; 2] {
    let bits = val.to_bits();
    let sign = (bits >> 31) & 0x1;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;

    let h_bits = if exp == 255 {
        // Inf / NaN
        ((sign as u16) << 15) | 0x7C00 | ((mant >> 13) as u16)
    } else if exp > 142 {
        // Overflow -> Clamp to finite max (~65504.0)
        ((sign as u16) << 15) | 0x7BFF
    } else if exp < 103 {
        // Underflow -> 0
        (sign as u16) << 15
    } else if exp < 113 {
        // Subnormal
        let m = (mant | 0x800000) >> (113 - exp);
        ((sign as u16) << 15) | ((m >> 13) as u16)
    } else {
        // Normal
        let new_exp = (exp - 127 + 15) as u16;
        let new_mant = (mant >> 13) as u16;
        ((sign as u16) << 15) | (new_exp << 10) | new_mant
    };
    h_bits.to_le_bytes()
}

/// Converts a 2-byte IEEE 754-2008 binary16 (f16) into an f32.
#[inline(always)]
pub fn f16_bytes_to_f32(bytes: [u8; 2]) -> f32 {
    let h_bits = u16::from_le_bytes(bytes);
    let sign = ((h_bits >> 15) & 0x1) as u32;
    let exp = ((h_bits >> 10) & 0x1F) as u32;
    let mant = (h_bits & 0x3FF) as u32;

    let f_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal
            let mut m = mant;
            let mut e = 113;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf / NaN
        (sign << 31) | 0x7F800000 | (mant << 13)
    } else {
        // Normal
        let new_exp = exp + 127 - 15;
        (sign << 31) | (new_exp << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

fn default_true() -> bool {
    true
}

/// How BenoQuant mixes coordinates before scalar quantization.
///
/// The layout is persisted with the encoder because it determines the code
/// width. Codes written by earlier releases used a single FWHT over a
/// power-of-two padded vector; [`RotationKind::GlobalPow2`] keeps that layout
/// readable, while [`RotationKind::Blocked8`] is the current format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RotationKind {
    /// One FWHT over the whole vector, zero padded to the next power of two.
    /// This is the format written through v0.18.x.
    #[default]
    #[serde(rename = "global_pow2")]
    GlobalPow2,
    /// A block-diagonal FWHT over eight coordinates, zero padded only to the
    /// next multiple of eight. No power-of-two requirement, so a 768-D vector
    /// keeps 768 codes instead of padding to 1024.
    #[serde(rename = "blocked8")]
    Blocked8,
}

impl RotationKind {
    /// Padding width for a real dimension. `GlobalPow2` reproduces the legacy
    /// `next_power_of_two` behaviour (including zero to one); `Blocked8` pads
    /// to the next multiple of eight.
    #[inline]
    pub fn padded_len(self, dim: usize) -> usize {
        match self {
            RotationKind::GlobalPow2 => dim.next_power_of_two().max(1),
            RotationKind::Blocked8 => dim.div_ceil(8) * 8,
        }
    }

    /// Renormalization costs two f16 bytes. TQ4 always carried the scalar; the
    /// blocked format carries it at 8 bit as well, where it previously paid
    /// quantization shrinkage without correction.
    #[inline]
    pub fn has_renorm(self, bits: usize) -> bool {
        bits == 4 || self == RotationKind::Blocked8
    }
}

/// Lloyd-Max scalar quantizer for a one dimensional sample.
///
/// Returns `k` reconstruction levels sorted ascending, or `None` when the
/// sample is too small or degenerate to place distinct levels. The rotated
/// marginal is identical in every coordinate, so one fit serves the whole
/// encoder.
fn lloyd_max_levels(values: &mut Vec<f32>, k: usize, iterations: usize) -> Option<Vec<f32>> {
    values.retain(|v| v.is_finite());
    if values.len() < k * 8 {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    let mut levels: Vec<f32> = (0..k)
        .map(|i| values[((2 * i + 1) * n / (2 * k)).min(n - 1)])
        .collect();

    for _ in 0..iterations {
        let mut start = 0usize;
        for i in 0..k {
            let boundary = if i + 1 < k {
                (levels[i] + levels[i + 1]) * 0.5
            } else {
                f32::INFINITY
            };
            let end = if i + 1 < k {
                values.partition_point(|&v| v < boundary)
            } else {
                n
            }
            .max(start);
            if end > start {
                let sum: f64 = values[start..end].iter().map(|&v| v as f64).sum();
                levels[i] = (sum / (end - start) as f64) as f32;
            }
            start = end;
        }
    }

    if levels.windows(2).all(|w| w[0] < w[1]) {
        Some(levels)
    } else {
        None
    }
}

/// BenoQuant™ (Randomized Walsh-Hadamard Transform + Scalar Quantization)
///
/// High-performance vector quantization engine that leverages deterministic
/// Rademacher sign modulation combined with the Fast Walsh-Hadamard Transform (FWHT)
/// to achieve outlier-robust, isotropic scalar quantization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenoQuantEncoder {
    pub dim: usize,
    pub bits: usize,
    /// Global or segment-level min value for scaling
    pub offset: f32,
    /// Global or segment-level scale factor
    pub scale: f32,
    #[serde(default)]
    pub metric: VectorMetric,
    #[serde(default = "default_true")]
    pub use_rademacher: bool,
    /// Coordinate mixing layout. Defaults to the legacy power-of-two transform
    /// so encoders serialized before this field existed keep decoding their
    /// existing codes correctly.
    #[serde(default)]
    pub rotation: RotationKind,
    /// 16 reconstruction levels for TQ4, sorted ascending. Empty means the
    /// legacy uniform mapping through `offset` and `scale`. The blocked format
    /// fills this with Lloyd-Max levels fitted to the rotated marginal, which is
    /// the same one dimensional distribution in every coordinate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<f32>,
    /// Optional per coordinate shift and scale in the rotated space, stored as
    /// `[shift_0..shift_n-1, scale_0..scale_n-1]`. Off by default. Encoding
    /// maps `z_i = (y_i - shift_i) / scale_i` before quantization and decoding
    /// maps back with `y_i = z_i * scale_i + shift_i`, so the metric in the
    /// rotated space is unchanged. Only TQ4 exposes this through the index
    /// builder; measured TQ8 recall got worse on one corpus and neutral on the
    /// others.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<Vec<f32>>,
    /// Saved compatibility flag for trailing `f16` per-vector renormalization.
    /// `None` preserves the legacy rule (`rotation.has_renorm(bits)`) so
    /// already-written `Blocked8` 8-bit indexes keep reading their `dim + 2`
    /// byte layout, while newly created 8-bit encoders store `Some(false)` to
    /// enable the pre-scaled `q_scaled` L2 fast path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub renorm: Option<bool>,
}

/// Backward compatibility alias for the legacy TurboQuant name.
pub type TurboQuantEncoder = BenoQuantEncoder;

impl BenoQuantEncoder {
    pub fn new(dim: usize, bits: usize, offset: f32, scale: f32) -> Self {
        Self {
            dim,
            bits,
            offset,
            scale,
            metric: VectorMetric::L2,
            use_rademacher: true,
            rotation: RotationKind::Blocked8,
            levels: Vec::new(),
            calibration: None,
            renorm: Some(bits == 4),
        }
    }

    pub fn with_metric(mut self, metric: VectorMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Padded code width before bit packing and the renormalization scalar.
    #[inline]
    pub fn padded_dim(&self) -> usize {
        self.rotation.padded_len(self.dim)
    }

    /// True when the code carries a trailing f16 renormalization scalar.
    #[inline]
    pub fn has_renorm(&self) -> bool {
        self.renorm
            .unwrap_or_else(|| self.rotation.has_renorm(self.bits))
    }

    /// True when TQ4 codes index a fitted level codebook instead of the legacy
    /// uniform mapping.
    #[inline]
    pub fn has_levels(&self) -> bool {
        self.bits == 4 && self.levels.len() == 16
    }

    /// The 16 level TQ4 codebook, when this encoder has one.
    #[inline]
    pub fn level_codebook(&self) -> Option<&[f32]> {
        self.has_levels().then_some(self.levels.as_slice())
    }

    /// Fixed byte stride of one encoded vector, including the renormalization
    /// scalar. `GlobalPow2` encoders keep their historical widths so codes
    /// already stored in a Puffin blob remain decodable.
    #[inline]
    pub fn packed_len(&self) -> usize {
        let n = self.padded_dim();
        let payload = if self.bits == 4 { n.div_ceil(2) } else { n };
        payload + if self.has_renorm() { 2 } else { 0 }
    }

    /// Forward rotation in place. `data.len()` must equal [`Self::padded_dim`].
    #[inline]
    fn forward_rotate(&self, data: &mut [f32]) {
        match self.rotation {
            RotationKind::GlobalPow2 => {
                if !data.len().is_power_of_two() {
                    return;
                }
                for (j, val) in data.iter_mut().enumerate() {
                    *val *= rademacher_sign(j);
                }
                fwht(data);
            }
            RotationKind::Blocked8 => {
                for (block_idx, block) in data.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let start = block_idx * 8;
                    for (j, val) in block.iter_mut().enumerate() {
                        *val *= rademacher_sign(start + j);
                    }
                    fwht(&mut block[..]);
                }
            }
        }
    }

    /// Inverse rotation in place, matching [`Self::forward_rotate`].
    #[inline]
    fn inverse_rotate(&self, data: &mut [f32]) {
        match self.rotation {
            RotationKind::GlobalPow2 => {
                if !data.len().is_power_of_two() {
                    return;
                }
                fwht(data);
                let n = data.len() as f32;
                data.iter_mut().for_each(|x| *x /= n);
                for (j, val) in data.iter_mut().enumerate() {
                    *val *= rademacher_sign(j);
                }
            }
            RotationKind::Blocked8 => {
                for (block_idx, block) in data.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let start = block_idx * 8;
                    fwht(&mut block[..]);
                    block.iter_mut().for_each(|x| *x /= 8.0);
                    for (j, val) in block.iter_mut().enumerate() {
                        *val *= rademacher_sign(start + j);
                    }
                }
            }
        }
    }

    /// Rotate one input vector into the padded working space, applying cosine
    /// normalization when this encoder uses it.
    fn rotate_for_fit(&self, vector: &[f32]) -> Vec<f32> {
        let mut rotated = vector.to_vec();
        if self.metric == VectorMetric::Cosine {
            let norm = rotated.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for x in &mut rotated {
                    *x *= inv;
                }
            } else if !rotated.is_empty() {
                let inv_sqrt_d = 1.0 / (rotated.len() as f32).sqrt();
                rotated.fill(inv_sqrt_d);
            }
        }
        rotated.resize(self.padded_dim(), 0.0);
        self.forward_rotate(&mut rotated);
        rotated
    }

    /// The per coordinate shift and scale, split out of the stored pair of
    /// arrays. Returns `None` when the encoder is uncalibrated or the payload
    /// does not match the padded width.
    #[inline]
    fn calibration_slices(&self) -> Option<(&[f32], &[f32])> {
        let calibration = self.calibration.as_deref()?;
        let n = self.padded_dim();
        (calibration.len() == 2 * n).then(|| calibration.split_at(n))
    }

    /// True when this encoder applies a per coordinate shift and scale.
    #[inline]
    pub fn is_calibrated(&self) -> bool {
        self.calibration_slices().is_some()
    }

    /// The stored `[shift.., scale..]` payload when it matches the padded
    /// width. Graph build distances need the raw slice rather than the split.
    #[inline]
    pub fn calibration_payload(&self) -> Option<&[f32]> {
        let calibration = self.calibration.as_deref()?;
        (calibration.len() == 2 * self.padded_dim()).then_some(calibration)
    }

    /// Map rotated values into the calibrated space before quantization.
    fn apply_calibration_forward(&self, data: &mut [f32]) {
        if let Some((shift, scale)) = self.calibration_slices() {
            for (i, value) in data.iter_mut().enumerate() {
                *value = (*value - shift[i]) / scale[i].max(1e-12);
            }
        }
    }

    /// Map calibrated values back into the rotated space after decoding.
    fn apply_calibration_inverse(&self, data: &mut [f32]) {
        if let Some((shift, scale)) = self.calibration_slices() {
            for (i, value) in data.iter_mut().enumerate() {
                *value = *value * scale[i] + shift[i];
            }
        }
    }

    /// Train an uncalibrated quantizer over a sample of vectors.
    ///
    /// A calibrated encoder is produced by calling [`Self::calibrate`] on the
    /// result. Training and calibration are separate so the common path pays
    /// nothing for a pass that most indexes do not enable.
    pub fn train(vectors: &[Vec<f32>], bits: usize, metric: VectorMetric) -> Result<Self> {
        let dim = vectors[0].len();
        let mut encoder = Self {
            dim,
            bits,
            offset: 0.0,
            scale: 1.0,
            metric,
            use_rademacher: true,
            rotation: RotationKind::Blocked8,
            levels: Vec::new(),
            calibration: None,
            renorm: Some(bits == 4),
        };
        encoder.fit_from_sample(vectors)?;
        Ok(encoder)
    }

    /// Fit a shift and a scale per rotated coordinate, then refit the offset,
    /// scale, and TQ4 codebook on the calibrated values.
    ///
    /// Calibration is exposed for TQ4. On the 6,000 vector ann-benchmarks
    /// slice it moved Recall@10 from 0.8775 to 0.9170 on SIFT, 0.8710 to
    /// 0.8850 on GloVe, and 0.9125 to 0.9405 on Fashion-MNIST at the same code
    /// width. TQ8 is rejected: a per coordinate rescale removes the shared
    /// uniform grid that TQ8 depends on and measured no consistent gain.
    pub fn calibrate(&mut self, vectors: &[Vec<f32>]) -> Result<()> {
        if self.bits != 4 {
            anyhow::bail!("BenoQuant calibration is exposed for TQ4 only");
        }
        if vectors.len() < 2 {
            anyhow::bail!("calibration needs at least two sample vectors");
        }
        let n = self.padded_dim();
        let sample_size = vectors.len().min(1024);
        let mut sum = vec![0f64; n];
        let mut sum_sq = vec![0f64; n];
        for vector in vectors.iter().take(sample_size) {
            let rotated = self.rotate_for_fit(vector);
            for (i, &value) in rotated.iter().enumerate() {
                let value = value as f64;
                sum[i] += value;
                sum_sq[i] += value * value;
            }
        }

        let mut shift = vec![0f32; n];
        let mut variance = vec![0f64; n];
        for i in 0..n {
            let mean = sum[i] / sample_size as f64;
            shift[i] = mean as f32;
            variance[i] = (sum_sq[i] / sample_size as f64 - mean * mean).max(0.0);
        }
        // A coordinate with no variance would divide by the absolute floor and
        // amplify floating point dust into outliers that dominate the shared
        // codebook. Floor it against the mean coordinate deviation instead.
        let floor = ((variance.iter().sum::<f64>() / n as f64).sqrt() * 1e-3).max(1e-6) as f32;
        let scale: Vec<f32> = variance
            .iter()
            .map(|&v| (v.sqrt() as f32).max(floor))
            .collect();
        let mut calibration = shift;
        calibration.extend_from_slice(&scale);
        self.calibration = Some(calibration);
        self.fit_from_sample(vectors)
    }

    /// Recompute the quantization range and the TQ4 codebook from a sample of
    /// rotated (and, when present, calibrated) vectors.
    fn fit_from_sample(&mut self, vectors: &[Vec<f32>]) -> Result<()> {
        let sample_size = vectors.len().min(10000);
        let max_level_rows = if self.bits == 4 {
            sample_size.min(1024)
        } else {
            0
        };
        let mut level_sample: Vec<f32> = Vec::with_capacity(max_level_rows * self.padded_dim());
        let mut global_min = f32::MAX;
        let mut global_max = f32::MIN;

        for i in 0..sample_size {
            let mut rotated = self.rotate_for_fit(&vectors[i]);
            self.apply_calibration_forward(&mut rotated);
            if i < max_level_rows {
                level_sample.extend_from_slice(&rotated);
            }
            for &val in &rotated {
                if val < global_min {
                    global_min = val;
                }
                if val > global_max {
                    global_max = val;
                }
            }
        }

        self.offset = global_min;
        self.scale = if (global_max - global_min).abs() < 1e-10 {
            1.0
        } else {
            ((1 << self.bits) - 1) as f32 / (global_max - global_min)
        };
        self.levels = if self.bits == 4 {
            lloyd_max_levels(&mut level_sample, 16, 32).unwrap_or_else(|| {
                (0..16)
                    .map(|i| global_min + (global_max - global_min) * i as f32 / 15.0)
                    .collect()
            })
        } else {
            Vec::new()
        };
        Ok(())
    }

    /// Precompute the rotated, un-clamped query state once for asymmetric
    /// distance evaluation across encoded vectors.
    pub fn prepare_query(
        &self,
        query_f32: &[f32],
        metric: VectorMetric,
    ) -> PreparedBenoQuantQuery<'_> {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        if self.dim == 0 {
            return PreparedBenoQuantQuery {
                encoder: self,
                rotated_query: Vec::new(),
                q_scaled: Vec::new(),
                fast_u4: None,
                q_norm_sq: 0.0,
                inv_scale: 1.0,
                inv_n: 1.0,
                metric,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            };
        }

        let mut rotated_query = vec![0.0f32; self.dim];
        let copy_len = query_f32.len().min(self.dim);
        rotated_query[..copy_len].copy_from_slice(&query_f32[..copy_len]);

        if metric == VectorMetric::Cosine || self.metric == VectorMetric::Cosine {
            let norm = rotated_query.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for x in &mut rotated_query {
                    *x *= inv;
                }
            } else if !rotated_query.is_empty() {
                let inv_sqrt_d = 1.0 / (rotated_query.len() as f32).sqrt();
                rotated_query.fill(inv_sqrt_d);
            }
        }

        let n = self.padded_dim();
        rotated_query.resize(n, 0.0);
        self.forward_rotate(&mut rotated_query);

        let q_norm_sq = rotated_query.iter().map(|x| x * x).sum::<f32>();
        let inv_scale = if self.scale.abs() < 1e-10 {
            1.0
        } else {
            1.0 / self.scale
        };
        // The blocked transform is orthogonal up to a factor of eight, so the
        // calibrated L2 distance divides by eight rather than by the padded
        // width. The global transform divides by the whole padded width.
        let inv_n = match self.rotation {
            RotationKind::GlobalPow2 => 1.0 / (n.max(1) as f32),
            RotationKind::Blocked8 => 1.0 / 8.0,
        };
        let q_scaled = if !self.has_renorm()
            && !matches!(metric, VectorMetric::Cosine | VectorMetric::InnerProduct)
        {
            let eff_scale = 1.0 / inv_scale;
            rotated_query
                .iter()
                .map(|&q| (q - self.offset) * eff_scale)
                .collect()
        } else {
            Vec::new()
        };

        let fast_u4 = if self.bits == 4
            && self.levels.len() >= 16
            && !matches!(metric, VectorMetric::Cosine | VectorMetric::InnerProduct)
        {
            Some(FastScanU4Prepared::build(
                &rotated_query,
                &self.levels,
                self.calibration_slices(),
            ))
        } else {
            None
        };

        PreparedBenoQuantQuery {
            encoder: self,
            rotated_query,
            q_scaled,
            fast_u4,
            q_norm_sq,
            inv_scale,
            inv_n,
            metric,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        }
    }
}

/// Pre-quantized 7-bit/8-bit integer state for two-stage `TQ4` FastScan
/// (`pshufb` + `maddubs` on `x86_64` AVX2; `vqtbl1q_u8` + `vmull_s8` on
/// `aarch64` NEON).
///
/// The first stage approximates squared L2 over 64 dimensions per loop step
/// using pure integer SIMD over the unchanged on-disk nibble-packed `.codes`
/// blob; any candidate that beats `raw_sq_threshold + worst_case_margin` is
/// verified with the exact `f32` TQ4 kernel so distances and recall are exact.
#[derive(Debug, Clone)]
struct FastScanU4Prepared {
    levels_u8: [u8; 16],
    levels_sq_u8: [u8; 16],
    l_step: f32,
    l2_min: f32,
    l2_step: f32,
    /// Pre-deinterleaved even/odd query bytes (`[-127, 127]`), padded to 32 B.
    qe_i8: Vec<i8>,
    qo_i8: Vec<i8>,
    qs_step: f32,
    /// `l_min * sum_i qs_hat[i]` (query constant).
    qs_l_min_sum: f32,
    /// Calibrated-only pre-deinterleaved `scale^2` bytes (`[0, 127]`).
    s2e_u8: Vec<u8>,
    s2o_u8: Vec<u8>,
    s2_step: f32,
    s2_l2_min_sum: f32,
    /// Calibrated-only pre-deinterleaved `2 * scale * shift` bytes (`[-127, 127]`).
    sbe_i8: Vec<i8>,
    sbo_i8: Vec<i8>,
    sb_step: f32,
    sb_l_min_sum: f32,
    const_b2: f32,
    const_qb: f32,
    /// Conservative upper bounds on linear (`2 * alpha`) and quadratic (`alpha^2`)
    /// error between integer FastScan and exact `f32` TQ4 squared L2.
    err_dot: f32,
    err_quad: f32,
    /// Per-dimension summed variance bounds for high-dim (`n >= 256`) `6 * sigma`
    /// Stage-1 pruning (`sigma == 0.0` uses exact deterministic L1).
    var_dot: f32,
    var_quad: f32,
    sigma: f32,
    packed_len: usize,
}

/// Apply `6 * sigma` RMS Stage-1 gating automatically for high-dimensional
/// vectors (`dim >= 256`), where deterministic L1 error bounds scale as `O(n)`
/// instead of `O(sqrt(n))` and trigger excessive Stage-2 `f32` verifications.
/// Dimensions below 256 keep the exact deterministic L1 bound.
const FASTSCAN_HIGH_DIM_SIGMA_MIN_DIM: usize = 256;
const FASTSCAN_HIGH_DIM_SIGMA: f32 = 6.0;

impl FastScanU4Prepared {
    fn build(rotated_query: &[f32], levels: &[f32], calibration: Option<(&[f32], &[f32])>) -> Self {
        let n = rotated_query.len();
        let packed_len = n.div_ceil(2);
        let padded_bytes = packed_len.div_ceil(64).max(1) * 64;

        // Quantize 16-entry codebook `levels` and `levels^2` to `[0, 127]` so
        // `u8 * i8` pairwise sums stay strictly inside `i16` (`127*127*2 = 32,258`).
        let mut l_min = f32::INFINITY;
        let mut l_max = f32::NEG_INFINITY;
        let mut l2_min = f32::INFINITY;
        let mut l2_max = f32::NEG_INFINITY;
        let mut l_max_abs = 0.0f32;
        for &lv in levels.iter().take(16) {
            l_min = l_min.min(lv);
            l_max = l_max.max(lv);
            l_max_abs = l_max_abs.max(lv.abs());
            let lv2 = lv * lv;
            l2_min = l2_min.min(lv2);
            l2_max = l2_max.max(lv2);
        }
        let l_step = ((l_max - l_min) / 127.0).max(1e-12);
        let l2_step = ((l2_max - l2_min) / 127.0).max(1e-12);
        let mut levels_u8 = [0u8; 16];
        let mut levels_sq_u8 = [0u8; 16];
        let mut l_err_max = 0.0f64;
        let mut l2_err_max = 0.0f64;
        for k in 0..16 {
            let lv = levels[k];
            levels_u8[k] = ((lv - l_min) / l_step).round().clamp(0.0, 127.0) as u8;
            levels_sq_u8[k] = ((lv * lv - l2_min) / l2_step).round().clamp(0.0, 127.0) as u8;
            let l_hat = (l_min as f64) + (levels_u8[k] as f64) * (l_step as f64);
            let l2_hat = (l2_min as f64) + (levels_sq_u8[k] as f64) * (l2_step as f64);
            l_err_max = l_err_max.max((lv as f64 - l_hat).abs());
            l2_err_max = l2_err_max.max(((lv * lv) as f64 - l2_hat).abs());
        }

        // Quantize `q` (or `q * scale` when calibrated) into deinterleaved i8.
        let mut qe_i8 = vec![0i8; padded_bytes];
        let mut qo_i8 = vec![0i8; padded_bytes];
        let mut qs_abs_max = 0.0f32;
        for i in 0..n {
            let sc = calibration.map_or(1.0, |(_, s)| s[i]);
            qs_abs_max = qs_abs_max.max((rotated_query[i] * sc).abs());
        }
        let qs_step = (qs_abs_max / 127.0).max(1e-12);
        let mut qs_hat_sum = 0.0f64;
        let mut qs_hat_abs_sum = 0.0f64;
        let mut qs_err_sum = 0.0f64;
        let mut var_dot_sum = 0.0f64;
        for i in 0..n {
            let sc = calibration.map_or(1.0, |(_, s)| s[i]);
            let val = rotated_query[i] * sc;
            let qv = (val / qs_step).round().clamp(-127.0, 127.0) as i8;
            let hat = (qv as f32) * qs_step;
            let diff = (val - hat) as f64;
            qs_hat_sum += hat as f64;
            qs_hat_abs_sum += hat.abs() as f64;
            qs_err_sum += diff.abs();
            let t1 = (l_max_abs as f64) * diff;
            let t2 = l_err_max * (hat as f64);
            var_dot_sum += (t1 * t1 + t2 * t2) / 3.0;
            if i & 1 == 0 {
                qe_i8[i >> 1] = qv;
            } else {
                qo_i8[i >> 1] = qv;
            }
        }
        let qs_l_min_sum = (l_min as f64 * qs_hat_sum) as f32;
        let err_dot = ((l_max_abs as f64) * qs_err_sum + l_err_max * qs_hat_abs_sum) as f32;

        let (
            s2e_u8,
            s2o_u8,
            s2_step,
            s2_l2_min_sum,
            sbe_i8,
            sbo_i8,
            sb_step,
            sb_l_min_sum,
            const_b2,
            const_qb,
            err_quad,
            var_quad,
        ) = if let Some((shift, scale)) = calibration {
            let mut s2e = vec![0u8; padded_bytes];
            let mut s2o = vec![0u8; padded_bytes];
            let mut sbe = vec![0i8; padded_bytes];
            let mut sbo = vec![0i8; padded_bytes];
            let mut s2_max = 0.0f32;
            let mut sb_abs_max = 0.0f32;
            let mut b2_sum = 0.0f64;
            let mut qb_sum = 0.0f64;
            for i in 0..n {
                let s2 = scale[i] * scale[i];
                s2_max = s2_max.max(s2);
                sb_abs_max = sb_abs_max.max((2.0 * scale[i] * shift[i]).abs());
                b2_sum += (shift[i] as f64) * (shift[i] as f64);
                qb_sum += (rotated_query[i] as f64) * (shift[i] as f64);
            }
            let s2_step = (s2_max / 127.0).max(1e-12);
            let sb_step = (sb_abs_max / 127.0).max(1e-12);
            let mut s2_hat_sum = 0.0f64;
            let mut s2_err_sum = 0.0f64;
            let mut sb_hat_sum = 0.0f64;
            let mut sb_hat_abs_sum = 0.0f64;
            let mut sb_err_sum = 0.0f64;
            let mut var_quad_sum = 0.0f64;
            for i in 0..n {
                let s2 = scale[i] * scale[i];
                let s2q = (s2 / s2_step).round().clamp(0.0, 127.0) as u8;
                let s2_hat = (s2q as f32) * s2_step;
                let s2_diff = (s2 - s2_hat) as f64;
                s2_hat_sum += s2_hat as f64;
                s2_err_sum += s2_diff.abs();
                let s2_t1 = (l2_max as f64) * s2_diff;
                let s2_t2 = l2_err_max * (s2_hat as f64);

                let sb = 2.0 * scale[i] * shift[i];
                let sbq = (sb / sb_step).round().clamp(-127.0, 127.0) as i8;
                let sb_hat = (sbq as f32) * sb_step;
                let sb_diff = (sb - sb_hat) as f64;
                sb_hat_sum += sb_hat as f64;
                sb_hat_abs_sum += sb_hat.abs() as f64;
                sb_err_sum += sb_diff.abs();
                let sb_t1 = (l_max_abs as f64) * sb_diff;
                let sb_t2 = l_err_max * (sb_hat as f64);
                var_quad_sum +=
                    (s2_t1 * s2_t1 + s2_t2 * s2_t2 + sb_t1 * sb_t1 + sb_t2 * sb_t2) / 3.0;

                if i & 1 == 0 {
                    s2e[i >> 1] = s2q;
                    sbe[i >> 1] = sbq;
                } else {
                    s2o[i >> 1] = s2q;
                    sbo[i >> 1] = sbq;
                }
            }
            let err_s2 = (l2_max as f64) * s2_err_sum + l2_err_max * s2_hat_sum;
            let err_sb = (l_max_abs as f64) * sb_err_sum + l_err_max * sb_hat_abs_sum;
            (
                s2e,
                s2o,
                s2_step,
                (l2_min as f64 * s2_hat_sum) as f32,
                sbe,
                sbo,
                sb_step,
                (l_min as f64 * sb_hat_sum) as f32,
                b2_sum as f32,
                qb_sum as f32,
                (err_s2 + err_sb) as f32,
                var_quad_sum as f32,
            )
        } else {
            let err_norm = (n as f64) * l2_err_max;
            let var_norm = (n as f64) * (l2_err_max * l2_err_max) / 3.0;
            (
                Vec::new(),
                Vec::new(),
                0.0,
                0.0,
                Vec::new(),
                Vec::new(),
                0.0,
                0.0,
                0.0,
                0.0,
                err_norm as f32,
                var_norm as f32,
            )
        };

        Self {
            levels_u8,
            levels_sq_u8,
            l_step,
            l2_min,
            l2_step,
            qe_i8,
            qo_i8,
            qs_step,
            qs_l_min_sum,
            s2e_u8,
            s2o_u8,
            s2_step,
            s2_l2_min_sum,
            sbe_i8,
            sbo_i8,
            sb_step,
            sb_l_min_sum,
            const_b2,
            const_qb,
            err_dot,
            err_quad,
            var_dot: var_dot_sum as f32,
            var_quad,
            sigma: if n >= FASTSCAN_HIGH_DIM_SIGMA_MIN_DIM {
                FASTSCAN_HIGH_DIM_SIGMA
            } else {
                0.0
            },
            packed_len,
        }
    }

    #[inline]
    fn exact_margin(&self, alpha: f32) -> f32 {
        let a = alpha.abs();
        if self.sigma > 0.0 {
            let a2 = a * a;
            self.sigma * (4.0 * a2 * self.var_dot + a2 * a2 * self.var_quad).sqrt() + 1e-3
        } else {
            // Small additive guard covers f32 rounding in dot/norm recombination.
            2.0 * a * self.err_dot + a * a * self.err_quad + 1e-3
        }
    }
}

/// Pre-rotated, un-clamped query state for Asymmetric Distance Calculation (ADC)
/// against [`BenoQuantEncoder`] codes.
///
/// Computing `distance` directly in the Walsh-Hadamard rotated space avoids
/// per-candidate inverse FWHT transforms while returning calibrated Euclidean L2
/// (`sqrt(dist_sq / N)`) or Cosine (`1 - cos`) distances comparable across
/// segments with independent quantization ranges.
#[derive(Debug, Clone)]
pub struct PreparedBenoQuantQuery<'a> {
    encoder: &'a BenoQuantEncoder,
    rotated_query: Vec<f32>,
    /// Pre-shifted and scaled query `(rotated_query - offset) / inv_scale` for
    /// fast SIMD L2 u8 batch scanning (`(q_scaled[i] - code[i] as f32)^2`).
    q_scaled: Vec<f32>,
    /// Pre-quantized integer state for two-stage `TQ4` FastScan (`pshufb` / `vqtbl1q_u8`).
    fast_u4: Option<FastScanU4Prepared>,
    q_norm_sq: f32,
    inv_scale: f32,
    inv_n: f32,
    metric: VectorMetric,
    #[cfg(target_arch = "x86_64")]
    use_avx2: bool,
}

/// Upper bound on the raw (pre-scale, pre-root) squared distance that can still
/// beat `cal_thresh` once `raw_sq * factor` is scaled back and rooted.
///
/// The margin covers floating-point rounding in the SIMD kernel so that a
/// candidate the exact `sqrt` path would have admitted is never pruned here.
#[inline]
fn raw_sq_threshold_for(cal_thresh: f32, factor: f32) -> f32 {
    if !cal_thresh.is_finite() || factor <= 0.0 {
        f32::INFINITY
    } else {
        ((cal_thresh * cal_thresh) / factor) * (1.0 + 1e-4) + 1e-6
    }
}

/// Squared L2 between the pre-scaled query and one `u8` code, four independent
/// FMA accumulators deep.
///
/// `q_scaled.len()` must be at least `code.len()`; callers pass slices of equal
/// length so no bounds check appears in the loop. Four chains cover the 4-cycle
/// `vfmadd` latency, which retires 32 dimensions per iteration instead of 16 on
/// two chains. A single 8-lane step and a scalar tail finish any remainder, so
/// every width from 0 upward is handled by the same function.
///
/// Measured against the two-chain form by
/// `bench_scan_l2_u8_codes_throughput`: 1.01x at 128 dimensions, 1.19x at 384,
/// 1.21x at 768, 1.24x at 1024. The 128-dimension case is almost entirely flat
/// because the loop body is too short to expose the dependency chain.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_sq_f32_u8_avx2(q_scaled: &[f32], code: &[u8]) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let len = code.len();
        debug_assert!(q_scaled.len() >= len);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut sum2 = _mm256_setzero_ps();
        let mut sum3 = _mm256_setzero_ps();
        let mut i = 0usize;
        let q_ptr = q_scaled.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 32 <= len {
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i) as *const __m128i
            )));
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(i)), c0);
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);

            let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i + 8) as *const __m128i
            )));
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(i + 8)), c1);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);

            let c2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i + 16) as *const __m128i
            )));
            let d2 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(i + 16)), c2);
            sum2 = _mm256_fmadd_ps(d2, d2, sum2);

            let c3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i + 24) as *const __m128i
            )));
            let d3 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(i + 24)), c3);
            sum3 = _mm256_fmadd_ps(d3, d3, sum3);

            i += 32;
        }

        while i + 8 <= len {
            let c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i) as *const __m128i
            )));
            let d = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(i)), c);
            sum0 = _mm256_fmadd_ps(d, d, sum0);
            i += 8;
        }

        let paired = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
        let mut total = hsum256_ps(paired);

        while i < len {
            let d = *q_ptr.add(i) - (*c_ptr.add(i) as f32);
            total += d * d;
            i += 1;
        }
        total
    }
}

#[inline(always)]
fn tq8_cosine_or_ip(is_ip: bool, dot: f32, q_norm_sq: f32, v_norm_sq: f32) -> f32 {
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

/// 4-candidate batched AVX-512F dot/norm scan over contiguous TQ8 codes for
/// Cosine and InnerProduct.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_dot_norm_u8_codes_avx512<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    inv_scale: f32,
    offset: f32,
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
        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let scale_v = _mm512_set1_ps(inv_scale);
        let off_v = _mm512_set1_ps(offset);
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
            while i + 16 <= count {
                let qv = _mm512_loadu_ps(q_ptr.add(i));

                let d0 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c0.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot0 = _mm512_fmadd_ps(qv, d0, dot0);
                norm0 = _mm512_fmadd_ps(d0, d0, norm0);

                let d1 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c1.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot1 = _mm512_fmadd_ps(qv, d1, dot1);
                norm1 = _mm512_fmadd_ps(d1, d1, norm1);

                let d2 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c2.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot2 = _mm512_fmadd_ps(qv, d2, dot2);
                norm2 = _mm512_fmadd_ps(d2, d2, norm2);

                let d3 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c3.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot3 = _mm512_fmadd_ps(qv, d3, dot3);
                norm3 = _mm512_fmadd_ps(d3, d3, norm3);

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
            while i < count {
                let q = *q_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    let dec = (*cp.add(i) as f32) * inv_scale + offset;
                    dots[lane] += q * dec;
                    norms[lane] += dec * dec;
                }
                i += 1;
            }
            for lane in 0..4 {
                let dist = tq8_cosine_or_ip(is_ip, dots[lane], q_norm_sq, norms[lane]);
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
            while i + 16 <= count {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let dec = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        c.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot_acc = _mm512_fmadd_ps(qv, dec, dot_acc);
                norm_acc = _mm512_fmadd_ps(dec, dec, norm_acc);
                i += 16;
            }
            let mut dot = _mm512_reduce_add_ps(dot_acc);
            let mut v_norm_sq = _mm512_reduce_add_ps(norm_acc);
            while i < count {
                let dec = (*c.add(i) as f32) * inv_scale + offset;
                dot += *q_ptr.add(i) * dec;
                v_norm_sq += dec * dec;
                i += 1;
            }
            let dist = tq8_cosine_or_ip(is_ip, dot, q_norm_sq, v_norm_sq);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched AVX2+FMA dot/norm scan over contiguous TQ8 codes for
/// Cosine and InnerProduct.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_dot_norm_u8_codes_avx2<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    inv_scale: f32,
    offset: f32,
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
        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let scale_v = _mm256_set1_ps(inv_scale);
        let off_v = _mm256_set1_ps(offset);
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
            while i + 8 <= count {
                let qv = _mm256_loadu_ps(q_ptr.add(i));

                let d0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c0.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot0 = _mm256_fmadd_ps(qv, d0, dot0);
                norm0 = _mm256_fmadd_ps(d0, d0, norm0);

                let d1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c1.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot1 = _mm256_fmadd_ps(qv, d1, dot1);
                norm1 = _mm256_fmadd_ps(d1, d1, norm1);

                let d2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c2.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot2 = _mm256_fmadd_ps(qv, d2, dot2);
                norm2 = _mm256_fmadd_ps(d2, d2, norm2);

                let d3 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        c3.add(i) as *const __m128i
                    ))),
                    scale_v,
                    off_v,
                );
                dot3 = _mm256_fmadd_ps(qv, d3, dot3);
                norm3 = _mm256_fmadd_ps(d3, d3, norm3);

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
            while i < count {
                let q = *q_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    let dec = (*cp.add(i) as f32) * inv_scale + offset;
                    dots[lane] += q * dec;
                    norms[lane] += dec * dec;
                }
                i += 1;
            }
            for lane in 0..4 {
                let dist = tq8_cosine_or_ip(is_ip, dots[lane], q_norm_sq, norms[lane]);
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist);
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..local_id * code_len + count);
            let (dot, v_norm_sq) = dot_norm_f32_u8_avx2(rotated_query, code, inv_scale, offset);
            let dist = tq8_cosine_or_ip(is_ip, dot, q_norm_sq, v_norm_sq);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched ARM64 NEON dot/norm scan over contiguous TQ8 codes for
/// Cosine and InnerProduct.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_dot_norm_u8_codes_neon<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    inv_scale: f32,
    offset: f32,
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
        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let scale_v = vdupq_n_f32(inv_scale);
        let off_v = vdupq_n_f32(offset);
        let mut threshold = initial_threshold;
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                core::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) pf,
                    options(nostack, readonly, preserves_flags)
                );
                if code_len > 64 {
                    core::arch::asm!(
                        "prfm pldl1keep, [{ptr}]",
                        ptr = in(reg) pf.add(64),
                        options(nostack, readonly, preserves_flags)
                    );
                }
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
            while i + 8 <= count {
                let q0 = vld1q_f32(q_ptr.add(i));
                let q1 = vld1q_f32(q_ptr.add(i + 4));
                macro_rules! dn_cand {
                    ($c:expr, $dot:expr, $norm:expr) => {{
                        let c16 = vmovl_u8(vld1_u8($c.add(i)));
                        let dec0 =
                            vfmaq_f32(off_v, vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16))), scale_v);
                        let dec1 =
                            vfmaq_f32(off_v, vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16))), scale_v);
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
            while i < count {
                let q = *q_ptr.add(i);
                for (lane, cp) in [c0, c1, c2, c3].into_iter().enumerate() {
                    let dec = (*cp.add(i) as f32) * inv_scale + offset;
                    dots[lane] += q * dec;
                    norms[lane] += dec * dec;
                }
                i += 1;
            }
            for lane in 0..4 {
                let dist = tq8_cosine_or_ip(is_ip, dots[lane], q_norm_sq, norms[lane]);
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist);
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..local_id * code_len + count);
            let (dot, v_norm_sq) = dot_norm_f32_u8_neon(rotated_query, code, inv_scale, offset);
            let dist = tq8_cosine_or_ip(is_ip, dot, q_norm_sq, v_norm_sq);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
            }
            local_id += 1;
        }
    }
}

/// Feature-tagged AVX-512F driver for [`PreparedBenoQuantQuery::scan_l2_u8_codes`].
///
/// Batches 4 candidates per loop at 16 `f32` lanes per register, keeping four
/// independent `__m512` accumulators in flight and reducing once per candidate
/// per 4-candidate batch. Covers AWS EC2 `c5`/`c6i`/`c7i`/`c7a`/`c8a` hosts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_l2_u8_codes_avx512<F>(
    q_scaled: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    factor: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_scaled.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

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

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0usize;

            while i + 16 <= count {
                let qv = _mm512_loadu_ps(q_ptr.add(i));

                let v0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c0.add(i) as *const __m128i
                )));
                let d0 = _mm512_sub_ps(qv, v0);
                acc0 = _mm512_fmadd_ps(d0, d0, acc0);

                let v1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c1.add(i) as *const __m128i
                )));
                let d1 = _mm512_sub_ps(qv, v1);
                acc1 = _mm512_fmadd_ps(d1, d1, acc1);

                let v2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c2.add(i) as *const __m128i
                )));
                let d2 = _mm512_sub_ps(qv, v2);
                acc2 = _mm512_fmadd_ps(d2, d2, acc2);

                let v3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c3.add(i) as *const __m128i
                )));
                let d3 = _mm512_sub_ps(qv, v3);
                acc3 = _mm512_fmadd_ps(d3, d3, acc3);

                i += 16;
            }

            let mut s0 = _mm512_reduce_add_ps(acc0);
            let mut s1 = _mm512_reduce_add_ps(acc1);
            let mut s2 = _mm512_reduce_add_ps(acc2);
            let mut s3 = _mm512_reduce_add_ps(acc3);

            while i < count {
                let q = *q_ptr.add(i);
                let d0 = q - (*c0.add(i) as f32);
                let d1 = q - (*c1.add(i) as f32);
                let d2 = q - (*c2.add(i) as f32);
                let d3 = q - (*c3.add(i) as f32);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }

            for (lane, raw_sq) in [s0, s1, s2, s3].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * factor).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            let c = base_ptr.add(local_id * code_len);
            let mut acc = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= count {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let v = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    c.add(i) as *const __m128i
                )));
                let d = _mm512_sub_ps(qv, v);
                acc = _mm512_fmadd_ps(d, d, acc);
                i += 16;
            }
            let mut raw_sq = _mm512_reduce_add_ps(acc);
            while i < count {
                let d = *q_ptr.add(i) - (*c.add(i) as f32);
                raw_sq += d * d;
                i += 1;
            }
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * factor).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
                }
            }
            local_id += 1;
        }
    }
}

/// Feature-tagged AVX-512F driver for
/// [`PreparedBenoQuantQuery::scan_l2_u8_scaled_codes`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_l2_u8_scaled_codes_avx512<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    inv_scale: f32,
    offset: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let num_vecs = codes.len() / code_len;
        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            let c0_full = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1_full = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2_full = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3_full = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);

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

            let (p0, a0) = split_u8_code(c0_full, count);
            let (p1, a1) = split_u8_code(c1_full, count);
            let (p2, a2) = split_u8_code(c2_full, count);
            let (p3, a3) = split_u8_code(c3_full, count);

            let step0 = a0 * inv_scale;
            let base0 = a0 * offset;
            let step1 = a1 * inv_scale;
            let base1 = a1 * offset;
            let step2 = a2 * inv_scale;
            let base2 = a2 * offset;
            let step3 = a3 * inv_scale;
            let base3 = a3 * offset;

            let step0_v = _mm512_set1_ps(step0);
            let base0_v = _mm512_set1_ps(base0);
            let step1_v = _mm512_set1_ps(step1);
            let base1_v = _mm512_set1_ps(base1);
            let step2_v = _mm512_set1_ps(step2);
            let base2_v = _mm512_set1_ps(base2);
            let step3_v = _mm512_set1_ps(step3);
            let base3_v = _mm512_set1_ps(base3);

            let p0_ptr = p0.as_ptr();
            let p1_ptr = p1.as_ptr();
            let p2_ptr = p2.as_ptr();
            let p3_ptr = p3.as_ptr();

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0usize;

            while i + 16 <= count {
                let qv = _mm512_loadu_ps(q_ptr.add(i));

                let r0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    p0_ptr.add(i) as *const __m128i
                )));
                let d0 = _mm512_sub_ps(qv, _mm512_fmadd_ps(r0, step0_v, base0_v));
                acc0 = _mm512_fmadd_ps(d0, d0, acc0);

                let r1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    p1_ptr.add(i) as *const __m128i
                )));
                let d1 = _mm512_sub_ps(qv, _mm512_fmadd_ps(r1, step1_v, base1_v));
                acc1 = _mm512_fmadd_ps(d1, d1, acc1);

                let r2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    p2_ptr.add(i) as *const __m128i
                )));
                let d2 = _mm512_sub_ps(qv, _mm512_fmadd_ps(r2, step2_v, base2_v));
                acc2 = _mm512_fmadd_ps(d2, d2, acc2);

                let r3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    p3_ptr.add(i) as *const __m128i
                )));
                let d3 = _mm512_sub_ps(qv, _mm512_fmadd_ps(r3, step3_v, base3_v));
                acc3 = _mm512_fmadd_ps(d3, d3, acc3);

                i += 16;
            }

            let mut s0 = _mm512_reduce_add_ps(acc0);
            let mut s1 = _mm512_reduce_add_ps(acc1);
            let mut s2 = _mm512_reduce_add_ps(acc2);
            let mut s3 = _mm512_reduce_add_ps(acc3);

            while i < count {
                let q = *q_ptr.add(i);
                let d0 = q - ((*p0_ptr.add(i) as f32) * step0 + base0);
                let d1 = q - ((*p1_ptr.add(i) as f32) * step1 + base1);
                let d2 = q - ((*p2_ptr.add(i) as f32) * step2 + base2);
                let d3 = q - ((*p3_ptr.add(i) as f32) * step3 + base3);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }

            for (lane, raw_sq) in [s0, s1, s2, s3].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (payload, alpha) = split_u8_code(code, count);
            let step = alpha * inv_scale;
            let base = alpha * offset;
            let step_v = _mm512_set1_ps(step);
            let base_v = _mm512_set1_ps(base);
            let p_ptr = payload.as_ptr();
            let mut acc = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= count {
                let qv = _mm512_loadu_ps(q_ptr.add(i));
                let r = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    p_ptr.add(i) as *const __m128i
                )));
                let d = _mm512_sub_ps(qv, _mm512_fmadd_ps(r, step_v, base_v));
                acc = _mm512_fmadd_ps(d, d, acc);
                i += 16;
            }
            let mut raw_sq = _mm512_reduce_add_ps(acc);
            while i < count {
                let d = *q_ptr.add(i) - ((*p_ptr.add(i) as f32) * step + base);
                raw_sq += d * d;
                i += 1;
            }
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * inv_n).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                }
            }
            local_id += 1;
        }
    }
}

/// Feature-tagged driver for [`PreparedBenoQuantQuery::scan_l2_u8_codes`].
///
/// Batches 4 candidates per loop so `q_scaled` is loaded once per 4 codes,
/// four independent `__m256` accumulators stay in flight across the entire
/// dimension loop, and horizontal reduction runs once per 4 candidates instead
/// of stalling every 128-D vector. Software-prefetches upcoming codes ahead.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn scan_l2_u8_codes_avx2<F>(
    q_scaled: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    factor: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_scaled.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut local_id = 0usize;

        // 4-candidate batched main loop.
        while local_id + 4 <= num_vecs {
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
            }

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0usize;

            while i + 8 <= count {
                let qv = _mm256_loadu_ps(q_ptr.add(i));

                let v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c0.add(i) as *const __m128i
                )));
                let d0 = _mm256_sub_ps(qv, v0);
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);

                let v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c1.add(i) as *const __m128i
                )));
                let d1 = _mm256_sub_ps(qv, v1);
                acc1 = _mm256_fmadd_ps(d1, d1, acc1);

                let v2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c2.add(i) as *const __m128i
                )));
                let d2 = _mm256_sub_ps(qv, v2);
                acc2 = _mm256_fmadd_ps(d2, d2, acc2);

                let v3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c3.add(i) as *const __m128i
                )));
                let d3 = _mm256_sub_ps(qv, v3);
                acc3 = _mm256_fmadd_ps(d3, d3, acc3);

                i += 8;
            }

            let mut s0 = hsum256_ps(acc0);
            let mut s1 = hsum256_ps(acc1);
            let mut s2 = hsum256_ps(acc2);
            let mut s3 = hsum256_ps(acc3);

            while i < count {
                let q = *q_ptr.add(i);
                let d0 = q - (*c0.add(i) as f32);
                let d1 = q - (*c1.add(i) as f32);
                let d2 = q - (*c2.add(i) as f32);
                let d3 = q - (*c3.add(i) as f32);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }

            let dists = [s0, s1, s2, s3];
            for (lane, raw_sq) in dists.into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * factor).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
                    }
                }
            }
            local_id += 4;
        }

        // Tail 0..3 candidates.
        while local_id < num_vecs {
            let start = local_id * code_len;
            let code = codes.get_unchecked(start..start + count);
            let raw_sq = l2_sq_f32_u8_avx2(q_scaled, code);
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * factor).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
                }
            }
            local_id += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn scan_l2_u8_scaled_codes_avx2<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    inv_scale: f32,
    offset: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let num_vecs = codes.len() / code_len;
        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            let c0_full = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1_full = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2_full = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3_full = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);

            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
            }

            let (p0, a0) = split_u8_code(c0_full, count);
            let (p1, a1) = split_u8_code(c1_full, count);
            let (p2, a2) = split_u8_code(c2_full, count);
            let (p3, a3) = split_u8_code(c3_full, count);

            let step0 = a0 * inv_scale;
            let base0 = a0 * offset;
            let step1 = a1 * inv_scale;
            let base1 = a1 * offset;
            let step2 = a2 * inv_scale;
            let base2 = a2 * offset;
            let step3 = a3 * inv_scale;
            let base3 = a3 * offset;

            let step0_v = _mm256_set1_ps(step0);
            let base0_v = _mm256_set1_ps(base0);
            let step1_v = _mm256_set1_ps(step1);
            let base1_v = _mm256_set1_ps(base1);
            let step2_v = _mm256_set1_ps(step2);
            let base2_v = _mm256_set1_ps(base2);
            let step3_v = _mm256_set1_ps(step3);
            let base3_v = _mm256_set1_ps(base3);

            let p0_ptr = p0.as_ptr();
            let p1_ptr = p1.as_ptr();
            let p2_ptr = p2.as_ptr();
            let p3_ptr = p3.as_ptr();

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0usize;

            while i + 8 <= count {
                let qv = _mm256_loadu_ps(q_ptr.add(i));

                let r0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    p0_ptr.add(i) as *const __m128i
                )));
                let d0 = _mm256_sub_ps(qv, _mm256_fmadd_ps(r0, step0_v, base0_v));
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);

                let r1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    p1_ptr.add(i) as *const __m128i
                )));
                let d1 = _mm256_sub_ps(qv, _mm256_fmadd_ps(r1, step1_v, base1_v));
                acc1 = _mm256_fmadd_ps(d1, d1, acc1);

                let r2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    p2_ptr.add(i) as *const __m128i
                )));
                let d2 = _mm256_sub_ps(qv, _mm256_fmadd_ps(r2, step2_v, base2_v));
                acc2 = _mm256_fmadd_ps(d2, d2, acc2);

                let r3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    p3_ptr.add(i) as *const __m128i
                )));
                let d3 = _mm256_sub_ps(qv, _mm256_fmadd_ps(r3, step3_v, base3_v));
                acc3 = _mm256_fmadd_ps(d3, d3, acc3);

                i += 8;
            }

            let mut s0 = hsum256_ps(acc0);
            let mut s1 = hsum256_ps(acc1);
            let mut s2 = hsum256_ps(acc2);
            let mut s3 = hsum256_ps(acc3);

            while i < count {
                let q = *q_ptr.add(i);
                let d0 = q - ((*p0_ptr.add(i) as f32) * step0 + base0);
                let d1 = q - ((*p1_ptr.add(i) as f32) * step1 + base1);
                let d2 = q - ((*p2_ptr.add(i) as f32) * step2 + base2);
                let d3 = q - ((*p3_ptr.add(i) as f32) * step3 + base3);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }

            for (lane, raw_sq) in [s0, s1, s2, s3].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (payload, alpha) = split_u8_code(code, count);
            let step = alpha * inv_scale;
            let base = alpha * offset;
            let raw_sq = l2_sq_f32_u8_scaled_avx2(
                rotated_query.get_unchecked(..count),
                payload.get_unchecked(..count),
                step,
                base,
            );
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * inv_n).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                }
            }
            local_id += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn l2_sq_f32_u8_scalar(q_scaled: &[f32], code: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (&q, &c) in q_scaled.iter().zip(code.iter()) {
        let d = q - (c as f32);
        sum += d * d;
    }
    sum
}

/// Squared L2 between the rotated query and one `u8` code decoded through a
/// per-vector affine map, `decoded = code * step + base`.
///
/// The blocked rotation carries a renormalization scalar at 8 bit, so the
/// decode slope differs between codes and cannot be hoisted into the query the
/// way the uniform-scale path does. Every call site sits inside a
/// `cfg(not(target_arch = "aarch64"))` region; aarch64 decodes through
/// [`l2_sq_f32_u8_scaled_neon`] instead.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn l2_sq_f32_u8_scaled_scalar(rq: &[f32], code: &[u8], step: f32, base: f32) -> f32 {
    let mut sum = 0.0f32;
    for (&q, &c) in rq.iter().zip(code.iter()) {
        let d = q - (c as f32 * step + base);
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_sq_f32_u8_scaled_avx2(
    rotated_query: &[f32],
    code: &[u8],
    step: f32,
    base: f32,
) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let len = code.len().min(rotated_query.len());
        let step_v = _mm256_set1_ps(step);
        let base_v = _mm256_set1_ps(base);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut sum2 = _mm256_setzero_ps();
        let mut sum3 = _mm256_setzero_ps();
        let q_ptr = rotated_query.as_ptr();
        let c_ptr = code.as_ptr();
        let mut i = 0usize;

        macro_rules! step8 {
            ($offset:expr_2021, $acc:ident) => {{
                let raw = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    c_ptr.add(i + $offset) as *const __m128i,
                )));
                let dec = _mm256_fmadd_ps(raw, step_v, base_v);
                let d = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(i + $offset)), dec);
                $acc = _mm256_fmadd_ps(d, d, $acc);
            }};
        }

        while i + 32 <= len {
            step8!(0, sum0);
            step8!(8, sum1);
            step8!(16, sum2);
            step8!(24, sum3);
            i += 32;
        }
        while i + 8 <= len {
            step8!(0, sum0);
            i += 8;
        }

        let paired = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
        let mut total = hsum256_ps(paired);
        while i < len {
            let d = *q_ptr.add(i) - ((*c_ptr.add(i) as f32) * step + base);
            total += d * d;
            i += 1;
        }
        total
    }
}

/// ARM64 NEON squared L2 distance over pre-scaled query and 8-bit codes.
/// Processes 8 dimensions per iteration across two 4-lane `float32x4_t`
/// accumulators (full Apple M-series / AWS Graviton parity with AVX2+FMA).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn l2_sq_f32_u8_neon(q_scaled: &[f32], code: &[u8]) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let len = q_scaled.len().min(code.len());
        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let q_ptr = q_scaled.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 8 <= len {
            let c8 = vld1_u8(c_ptr.add(i));
            let c16 = vmovl_u8(c8);
            let c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16)));
            let c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16)));

            let d0 = vsubq_f32(vld1q_f32(q_ptr.add(i)), c0);
            sum0 = vfmaq_f32(sum0, d0, d0);

            let d1 = vsubq_f32(vld1q_f32(q_ptr.add(i + 4)), c1);
            sum1 = vfmaq_f32(sum1, d1, d1);

            i += 8;
        }

        let mut total = vaddvq_f32(vaddq_f32(sum0, sum1));
        while i < len {
            let d = *q_ptr.add(i) - (*c_ptr.add(i) as f32);
            total += d * d;
            i += 1;
        }
        total
    }
}

/// ARM64 NEON variant of [`l2_sq_f32_u8_scaled_scalar`]: 8-bit codes decoded
/// through a per-vector affine map, eight dimensions per iteration.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn l2_sq_f32_u8_scaled_neon(
    rotated_query: &[f32],
    code: &[u8],
    step: f32,
    base: f32,
) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let len = rotated_query.len().min(code.len());
        let step_v = vdupq_n_f32(step);
        let base_v = vdupq_n_f32(base);
        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let q_ptr = rotated_query.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 8 <= len {
            let c8 = vld1_u8(c_ptr.add(i));
            let c16 = vmovl_u8(c8);
            let c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16)));
            let dec0 = vfmaq_f32(base_v, c0, step_v);
            let d0 = vsubq_f32(vld1q_f32(q_ptr.add(i)), dec0);
            sum0 = vfmaq_f32(sum0, d0, d0);

            let c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16)));
            let dec1 = vfmaq_f32(base_v, c1, step_v);
            let d1 = vsubq_f32(vld1q_f32(q_ptr.add(i + 4)), dec1);
            sum1 = vfmaq_f32(sum1, d1, d1);

            i += 8;
        }

        let mut total = vaddvq_f32(vaddq_f32(sum0, sum1));
        while i < len {
            let d = *q_ptr.add(i) - ((*c_ptr.add(i) as f32) * step + base);
            total += d * d;
            i += 1;
        }
        total
    }
}

/// ARM64 NEON dot product and decoded squared norm for 8-bit BenoQuant codes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_norm_f32_u8_neon(
    rotated_query: &[f32],
    code: &[u8],
    inv_scale: f32,
    offset: f32,
) -> (f32, f32) {
    unsafe {
        use std::arch::aarch64::*;
        let len = rotated_query.len().min(code.len());
        let inv_scale_v = vdupq_n_f32(inv_scale);
        let offset_v = vdupq_n_f32(offset);
        let mut dot0 = vdupq_n_f32(0.0);
        let mut dot1 = vdupq_n_f32(0.0);
        let mut norm0 = vdupq_n_f32(0.0);
        let mut norm1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let q_ptr = rotated_query.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 8 <= len {
            let c8 = vld1_u8(c_ptr.add(i));
            let c16 = vmovl_u8(c8);
            let c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16)));
            let dec0 = vfmaq_f32(offset_v, c0, inv_scale_v);
            let q0 = vld1q_f32(q_ptr.add(i));
            dot0 = vfmaq_f32(dot0, q0, dec0);
            norm0 = vfmaq_f32(norm0, dec0, dec0);

            let c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16)));
            let dec1 = vfmaq_f32(offset_v, c1, inv_scale_v);
            let q1 = vld1q_f32(q_ptr.add(i + 4));
            dot1 = vfmaq_f32(dot1, q1, dec1);
            norm1 = vfmaq_f32(norm1, dec1, dec1);

            i += 8;
        }

        let mut dot = vaddvq_f32(vaddq_f32(dot0, dot1));
        let mut v_norm_sq = vaddvq_f32(vaddq_f32(norm0, norm1));
        while i < len {
            let dec = (*c_ptr.add(i) as f32) * inv_scale + offset;
            dot += *q_ptr.add(i) * dec;
            v_norm_sq += dec * dec;
            i += 1;
        }
        (dot, v_norm_sq)
    }
}

/// Prefetch the leading cache lines of an upcoming vector code on ARM64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_code_neon(ptr: *const u8, code_len: usize) {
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

/// 4-candidate batched ARM64 NEON scan for uniform-scale 8-bit BenoQuant L2
/// codes (Apple M-series / AWS Graviton parity with `scan_l2_u8_codes_avx2`).
/// Loads `q_scaled` once per 4 candidates, keeps 4 independent `float32x4_t`
/// accumulators in flight across Apple's 32 vector registers, reduces via
/// hardware `vaddvq_f32`, and prefetches upcoming codes with `prfm pldl1keep`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scan_l2_u8_codes_neon<F>(
    q_scaled: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    factor: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
        let num_vecs = codes.len() / code_len;
        let q_ptr = q_scaled.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            let c0 = base_ptr.add(local_id * code_len);
            let c1 = c0.add(code_len);
            let c2 = c1.add(code_len);
            let c3 = c2.add(code_len);

            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_code_neon(pf, code_len);
                prefetch_code_neon(pf.add(code_len), code_len);
            }

            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;

            while i + 8 <= count {
                let q0 = vld1q_f32(q_ptr.add(i));
                let q1 = vld1q_f32(q_ptr.add(i + 4));

                let w0 = vmovl_u8(vld1_u8(c0.add(i)));
                let d0a = vsubq_f32(q0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0))));
                let d0b = vsubq_f32(q1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w0))));
                acc0 = vfmaq_f32(acc0, d0a, d0a);
                acc0 = vfmaq_f32(acc0, d0b, d0b);

                let w1 = vmovl_u8(vld1_u8(c1.add(i)));
                let d1a = vsubq_f32(q0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w1))));
                let d1b = vsubq_f32(q1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w1))));
                acc1 = vfmaq_f32(acc1, d1a, d1a);
                acc1 = vfmaq_f32(acc1, d1b, d1b);

                let w2 = vmovl_u8(vld1_u8(c2.add(i)));
                let d2a = vsubq_f32(q0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w2))));
                let d2b = vsubq_f32(q1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w2))));
                acc2 = vfmaq_f32(acc2, d2a, d2a);
                acc2 = vfmaq_f32(acc2, d2b, d2b);

                let w3 = vmovl_u8(vld1_u8(c3.add(i)));
                let d3a = vsubq_f32(q0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w3))));
                let d3b = vsubq_f32(q1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w3))));
                acc3 = vfmaq_f32(acc3, d3a, d3a);
                acc3 = vfmaq_f32(acc3, d3b, d3b);

                i += 8;
            }

            let mut s0 = vaddvq_f32(acc0);
            let mut s1 = vaddvq_f32(acc1);
            let mut s2 = vaddvq_f32(acc2);
            let mut s3 = vaddvq_f32(acc3);

            while i < count {
                let q = *q_ptr.add(i);
                let d0 = q - (*c0.add(i) as f32);
                let d1 = q - (*c1.add(i) as f32);
                let d2 = q - (*c2.add(i) as f32);
                let d3 = q - (*c3.add(i) as f32);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }

            for (lane, raw_sq) in [s0, s1, s2, s3].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * factor).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            let start = local_id * code_len;
            let raw_sq = l2_sq_f32_u8_neon(q_scaled, codes.get_unchecked(start..start + count));
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * factor).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
                }
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched ARM64 NEON scan for per-vector scaled 8-bit BenoQuant
/// L2 codes (parity with `scan_l2_u8_scaled_codes_avx2`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u8_scaled_codes_neon<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    count: usize,
    inv_scale: f32,
    offset: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let num_vecs = codes.len() / code_len;
        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            let c0_full = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1_full = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2_full = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3_full = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);

            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_code_neon(pf, code_len);
                prefetch_code_neon(pf.add(code_len), code_len);
            }

            let (p0, a0) = split_u8_code(c0_full, count);
            let (p1, a1) = split_u8_code(c1_full, count);
            let (p2, a2) = split_u8_code(c2_full, count);
            let (p3, a3) = split_u8_code(c3_full, count);

            let step0 = a0 * inv_scale;
            let base0 = a0 * offset;
            let step1 = a1 * inv_scale;
            let base1 = a1 * offset;
            let step2 = a2 * inv_scale;
            let base2 = a2 * offset;
            let step3 = a3 * inv_scale;
            let base3 = a3 * offset;

            let step0_v = vdupq_n_f32(step0);
            let base0_v = vdupq_n_f32(base0);
            let step1_v = vdupq_n_f32(step1);
            let base1_v = vdupq_n_f32(base1);
            let step2_v = vdupq_n_f32(step2);
            let base2_v = vdupq_n_f32(base2);
            let step3_v = vdupq_n_f32(step3);
            let base3_v = vdupq_n_f32(base3);

            let p0_ptr = p0.as_ptr();
            let p1_ptr = p1.as_ptr();
            let p2_ptr = p2.as_ptr();
            let p3_ptr = p3.as_ptr();

            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;

            while i + 8 <= count {
                let q0 = vld1q_f32(q_ptr.add(i));
                let q1 = vld1q_f32(q_ptr.add(i + 4));

                let w0 = vmovl_u8(vld1_u8(p0_ptr.add(i)));
                let dec0a = vfmaq_f32(base0_v, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0))), step0_v);
                let dec0b = vfmaq_f32(
                    base0_v,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(w0))),
                    step0_v,
                );
                let d0a = vsubq_f32(q0, dec0a);
                let d0b = vsubq_f32(q1, dec0b);
                acc0 = vfmaq_f32(acc0, d0a, d0a);
                acc0 = vfmaq_f32(acc0, d0b, d0b);

                let w1 = vmovl_u8(vld1_u8(p1_ptr.add(i)));
                let dec1a = vfmaq_f32(base1_v, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w1))), step1_v);
                let dec1b = vfmaq_f32(
                    base1_v,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(w1))),
                    step1_v,
                );
                let d1a = vsubq_f32(q0, dec1a);
                let d1b = vsubq_f32(q1, dec1b);
                acc1 = vfmaq_f32(acc1, d1a, d1a);
                acc1 = vfmaq_f32(acc1, d1b, d1b);

                let w2 = vmovl_u8(vld1_u8(p2_ptr.add(i)));
                let dec2a = vfmaq_f32(base2_v, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w2))), step2_v);
                let dec2b = vfmaq_f32(
                    base2_v,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(w2))),
                    step2_v,
                );
                let d2a = vsubq_f32(q0, dec2a);
                let d2b = vsubq_f32(q1, dec2b);
                acc2 = vfmaq_f32(acc2, d2a, d2a);
                acc2 = vfmaq_f32(acc2, d2b, d2b);

                let w3 = vmovl_u8(vld1_u8(p3_ptr.add(i)));
                let dec3a = vfmaq_f32(base3_v, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w3))), step3_v);
                let dec3b = vfmaq_f32(
                    base3_v,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(w3))),
                    step3_v,
                );
                let d3a = vsubq_f32(q0, dec3a);
                let d3b = vsubq_f32(q1, dec3b);
                acc3 = vfmaq_f32(acc3, d3a, d3a);
                acc3 = vfmaq_f32(acc3, d3b, d3b);

                i += 8;
            }

            let mut s0 = vaddvq_f32(acc0);
            let mut s1 = vaddvq_f32(acc1);
            let mut s2 = vaddvq_f32(acc2);
            let mut s3 = vaddvq_f32(acc3);

            while i < count {
                let q = *q_ptr.add(i);
                let d0 = q - ((*p0_ptr.add(i) as f32) * step0 + base0);
                let d1 = q - ((*p1_ptr.add(i) as f32) * step1 + base1);
                let d2 = q - ((*p2_ptr.add(i) as f32) * step2 + base2);
                let d3 = q - ((*p3_ptr.add(i) as f32) * step3 + base3);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }

            for (lane, raw_sq) in [s0, s1, s2, s3].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (payload, alpha) = split_u8_code(code, count);
            let step = alpha * inv_scale;
            let base = alpha * offset;
            let raw_sq = l2_sq_f32_u8_scaled_neon(
                rotated_query.get_unchecked(..count),
                payload.get_unchecked(..count),
                step,
                base,
            );
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * inv_n).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                }
            }
            local_id += 1;
        }
    }
}

/// Two-stage ARM64 `dotprod` (`vqtbl1q_u8` + `vdotq_s32`) FastScan for
/// uncalibrated 16-level TQ4 L2 (AWS Graviton3/4 `c7g`/`c8g` and Apple M1–M4).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon", enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_levels_fastscan_dotprod<F>(
    fast: &FastScanU4Prepared,
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    dim: usize,
    levels: &[f32],
    q_norm_sq: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let packed_len = fast.packed_len;
        let num_vecs = codes.len() / code_len;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let full_bytes = (packed_len / 16) * 16;

        let l_lut = vld1q_u8(fast.levels_u8.as_ptr());
        let l2_lut = vld1q_u8(fast.levels_sq_u8.as_ptr());
        let mask_0f = vdupq_n_u8(0x0F);
        let qe_ptr = fast.qe_i8.as_ptr();
        let qo_ptr = fast.qo_i8.as_ptr();
        let dot_scale = fast.qs_step * fast.l_step;
        let const_l2_min = (n as f32) * fast.l2_min;
        let base_ptr = codes.as_ptr();

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        // 4-candidate batched loop: ARM64 provides 32 V registers, so `qe`/`qo`
        // stay loaded once per 16-byte chunk across all four candidates.
        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_code_neon(pf, code_len);
                prefetch_code_neon(pf.add(code_len), code_len);
            }
            let c0 = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1 = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2 = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3 = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);
            let (nb0, a0) = split_u4_code(c0, packed_len, dim);
            let (nb1, a1) = split_u4_code(c1, packed_len, dim);
            let (nb2, a2) = split_u4_code(c2, packed_len, dim);
            let (nb3, a3) = split_u4_code(c3, packed_len, dim);
            let p0 = nb0.as_ptr();
            let p1 = nb1.as_ptr();
            let p2 = nb2.as_ptr();
            let p3 = nb3.as_ptr();

            let mut dot0 = vdupq_n_s32(0);
            let mut dot1 = vdupq_n_s32(0);
            let mut dot2 = vdupq_n_s32(0);
            let mut dot3 = vdupq_n_s32(0);
            let mut norm0 = vdupq_n_u32(0);
            let mut norm1 = vdupq_n_u32(0);
            let mut norm2 = vdupq_n_u32(0);
            let mut norm3 = vdupq_n_u32(0);
            let mut b = 0usize;
            while b < full_bytes {
                let qe = vld1q_s8(qe_ptr.add(b));
                let qo = vld1q_s8(qo_ptr.add(b));

                let pk0 = vld1q_u8(p0.add(b));
                let lo0 = vandq_u8(pk0, mask_0f);
                let hi0 = vshrq_n_u8::<4>(pk0);
                dot0 = vdotq_s32(dot0, vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo0)), qe);
                dot0 = vdotq_s32(dot0, vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi0)), qo);
                norm0 = vpadalq_u16(norm0, vpaddlq_u8(vqtbl1q_u8(l2_lut, lo0)));
                norm0 = vpadalq_u16(norm0, vpaddlq_u8(vqtbl1q_u8(l2_lut, hi0)));

                let pk1 = vld1q_u8(p1.add(b));
                let lo1 = vandq_u8(pk1, mask_0f);
                let hi1 = vshrq_n_u8::<4>(pk1);
                dot1 = vdotq_s32(dot1, vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo1)), qe);
                dot1 = vdotq_s32(dot1, vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi1)), qo);
                norm1 = vpadalq_u16(norm1, vpaddlq_u8(vqtbl1q_u8(l2_lut, lo1)));
                norm1 = vpadalq_u16(norm1, vpaddlq_u8(vqtbl1q_u8(l2_lut, hi1)));

                let pk2 = vld1q_u8(p2.add(b));
                let lo2 = vandq_u8(pk2, mask_0f);
                let hi2 = vshrq_n_u8::<4>(pk2);
                dot2 = vdotq_s32(dot2, vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo2)), qe);
                dot2 = vdotq_s32(dot2, vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi2)), qo);
                norm2 = vpadalq_u16(norm2, vpaddlq_u8(vqtbl1q_u8(l2_lut, lo2)));
                norm2 = vpadalq_u16(norm2, vpaddlq_u8(vqtbl1q_u8(l2_lut, hi2)));

                let pk3 = vld1q_u8(p3.add(b));
                let lo3 = vandq_u8(pk3, mask_0f);
                let hi3 = vshrq_n_u8::<4>(pk3);
                dot3 = vdotq_s32(dot3, vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo3)), qe);
                dot3 = vdotq_s32(dot3, vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi3)), qo);
                norm3 = vpadalq_u16(norm3, vpaddlq_u8(vqtbl1q_u8(l2_lut, lo3)));
                norm3 = vpadalq_u16(norm3, vpaddlq_u8(vqtbl1q_u8(l2_lut, hi3)));

                b += 16;
            }

            let mut int_dots = [
                vaddvq_s32(dot0),
                vaddvq_s32(dot1),
                vaddvq_s32(dot2),
                vaddvq_s32(dot3),
            ];
            let mut int_norms = [
                vaddvq_u32(norm0) as u64,
                vaddvq_u32(norm1) as u64,
                vaddvq_u32(norm2) as u64,
                vaddvq_u32(norm3) as u64,
            ];
            let ptrs = [p0, p1, p2, p3];
            while b < packed_len {
                let qev = *fast.qe_i8.get_unchecked(b) as i32;
                let qov = *fast.qo_i8.get_unchecked(b) as i32;
                let has_hi = (b << 1) + 1 < n;
                for lane in 0..4 {
                    let byte = *ptrs[lane].add(b);
                    let lo_n = (byte & 0x0F) as usize;
                    int_dots[lane] += (*fast.levels_u8.get_unchecked(lo_n) as i32) * qev;
                    int_norms[lane] += *fast.levels_sq_u8.get_unchecked(lo_n) as u64;
                    if has_hi {
                        let hi_n = ((byte >> 4) & 0x0F) as usize;
                        int_dots[lane] += (*fast.levels_u8.get_unchecked(hi_n) as i32) * qov;
                        int_norms[lane] += *fast.levels_sq_u8.get_unchecked(hi_n) as u64;
                    }
                }
                b += 1;
            }

            let nbs = [nb0, nb1, nb2, nb3];
            let alphas = [a0, a1, a2, a3];
            for lane in 0..4 {
                let alpha = alphas[lane];
                let dot = (int_dots[lane] as f32) * dot_scale + fast.qs_l_min_sum;
                let norm_sq = (int_norms[lane] as f32) * fast.l2_step + const_l2_min;
                let approx_sq = q_norm_sq - 2.0 * alpha * dot + alpha * alpha * norm_sq;
                if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                    let raw_sq =
                        l2_sq_f32_u4_levels_scalar(rotated_query, nbs[lane], levels, alpha);
                    if raw_sq <= raw_sq_threshold {
                        let dist = (raw_sq * inv_n).max(0.0).sqrt();
                        if dist.is_finite() && dist < threshold {
                            threshold = on_hit(local_id + lane, dist);
                            raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                        }
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            if local_id + 8 < num_vecs {
                prefetch_code_neon(base_ptr.add((local_id + 8) * code_len), code_len);
            }
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let p_ptr = nibble_bytes.as_ptr();

            let mut dot_acc = vdupq_n_s32(0);
            let mut norm_acc = vdupq_n_u32(0);
            let mut b = 0usize;
            while b < full_bytes {
                let pk = vld1q_u8(p_ptr.add(b));
                let lo = vandq_u8(pk, mask_0f);
                let hi = vshrq_n_u8::<4>(pk);
                let vl = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo));
                let vh = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi));
                dot_acc = vdotq_s32(dot_acc, vl, vld1q_s8(qe_ptr.add(b)));
                dot_acc = vdotq_s32(dot_acc, vh, vld1q_s8(qo_ptr.add(b)));
                norm_acc = vpadalq_u16(norm_acc, vpaddlq_u8(vqtbl1q_u8(l2_lut, lo)));
                norm_acc = vpadalq_u16(norm_acc, vpaddlq_u8(vqtbl1q_u8(l2_lut, hi)));
                b += 16;
            }

            let mut int_dot = vaddvq_s32(dot_acc);
            let mut int_norm = vaddvq_u32(norm_acc) as u64;
            while b < packed_len {
                let byte = *p_ptr.add(b);
                let lo_n = (byte & 0x0F) as usize;
                int_dot += (*fast.levels_u8.get_unchecked(lo_n) as i32)
                    * (*fast.qe_i8.get_unchecked(b) as i32);
                int_norm += *fast.levels_sq_u8.get_unchecked(lo_n) as u64;
                if (b << 1) + 1 < n {
                    let hi_n = ((byte >> 4) & 0x0F) as usize;
                    int_dot += (*fast.levels_u8.get_unchecked(hi_n) as i32)
                        * (*fast.qo_i8.get_unchecked(b) as i32);
                    int_norm += *fast.levels_sq_u8.get_unchecked(hi_n) as u64;
                }
                b += 1;
            }

            let dot = (int_dot as f32) * dot_scale + fast.qs_l_min_sum;
            let norm_sq = (int_norm as f32) * fast.l2_step + const_l2_min;
            let approx_sq = q_norm_sq - 2.0 * alpha * dot + alpha * alpha * norm_sq;
            if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                let raw_sq = l2_sq_f32_u4_levels_scalar(rotated_query, nibble_bytes, levels, alpha);
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 1;
        }
    }
}

/// Two-stage ARM64 `dotprod` (`vqtbl1q_u8` + `vdotq_s32`) FastScan for
/// calibrated 16-level TQ4 L2 (AWS Graviton3/4 `c7g`/`c8g` and Apple M1–M4).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon", enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_calibrated_fastscan_dotprod<F>(
    fast: &FastScanU4Prepared,
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    dim: usize,
    levels: &[f32],
    shift: &[f32],
    scale: &[f32],
    q_norm_sq: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let packed_len = fast.packed_len;
        let num_vecs = codes.len() / code_len;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let full_bytes = (packed_len / 16) * 16;

        let l_lut = vld1q_u8(fast.levels_u8.as_ptr());
        let l2_lut = vld1q_u8(fast.levels_sq_u8.as_ptr());
        let mask_0f = vdupq_n_u8(0x0F);

        let qe_ptr = fast.qe_i8.as_ptr();
        let qo_ptr = fast.qo_i8.as_ptr();
        let s2e_ptr = fast.s2e_u8.as_ptr() as *const i8;
        let s2o_ptr = fast.s2o_u8.as_ptr() as *const i8;
        let sbe_ptr = fast.sbe_i8.as_ptr();
        let sbo_ptr = fast.sbo_i8.as_ptr();

        let dot_scale = fast.qs_step * fast.l_step;
        let s2_scale = fast.s2_step * fast.l2_step;
        let sb_scale = fast.sb_step * fast.l_step;
        let quad_const = fast.s2_l2_min_sum + fast.sb_l_min_sum + fast.const_b2;
        let lin_const = fast.qs_l_min_sum + fast.const_qb;
        let base_ptr = codes.as_ptr();

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_code_neon(pf, code_len);
                prefetch_code_neon(pf.add(code_len), code_len);
            }
            let c0 = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1 = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2 = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3 = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);
            let (nb0, a0) = split_u4_code(c0, packed_len, dim);
            let (nb1, a1) = split_u4_code(c1, packed_len, dim);
            let (nb2, a2) = split_u4_code(c2, packed_len, dim);
            let (nb3, a3) = split_u4_code(c3, packed_len, dim);
            let p0 = nb0.as_ptr();
            let p1 = nb1.as_ptr();
            let p2 = nb2.as_ptr();
            let p3 = nb3.as_ptr();

            let mut dot0 = vdupq_n_s32(0);
            let mut dot1 = vdupq_n_s32(0);
            let mut dot2 = vdupq_n_s32(0);
            let mut dot3 = vdupq_n_s32(0);
            let mut s20 = vdupq_n_s32(0);
            let mut s21 = vdupq_n_s32(0);
            let mut s22 = vdupq_n_s32(0);
            let mut s23 = vdupq_n_s32(0);
            let mut sb0 = vdupq_n_s32(0);
            let mut sb1 = vdupq_n_s32(0);
            let mut sb2 = vdupq_n_s32(0);
            let mut sb3 = vdupq_n_s32(0);
            let mut b = 0usize;
            while b < full_bytes {
                let qe = vld1q_s8(qe_ptr.add(b));
                let qo = vld1q_s8(qo_ptr.add(b));
                let s2e = vld1q_s8(s2e_ptr.add(b));
                let s2o = vld1q_s8(s2o_ptr.add(b));
                let sbe = vld1q_s8(sbe_ptr.add(b));
                let sbo = vld1q_s8(sbo_ptr.add(b));

                let pk0 = vld1q_u8(p0.add(b));
                let lo0 = vandq_u8(pk0, mask_0f);
                let hi0 = vshrq_n_u8::<4>(pk0);
                let vl0 = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo0));
                let vh0 = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi0));
                let vl20 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, lo0));
                let vh20 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, hi0));
                dot0 = vdotq_s32(dot0, vl0, qe);
                dot0 = vdotq_s32(dot0, vh0, qo);
                s20 = vdotq_s32(s20, vl20, s2e);
                s20 = vdotq_s32(s20, vh20, s2o);
                sb0 = vdotq_s32(sb0, vl0, sbe);
                sb0 = vdotq_s32(sb0, vh0, sbo);

                let pk1 = vld1q_u8(p1.add(b));
                let lo1 = vandq_u8(pk1, mask_0f);
                let hi1 = vshrq_n_u8::<4>(pk1);
                let vl1 = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo1));
                let vh1 = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi1));
                let vl21 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, lo1));
                let vh21 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, hi1));
                dot1 = vdotq_s32(dot1, vl1, qe);
                dot1 = vdotq_s32(dot1, vh1, qo);
                s21 = vdotq_s32(s21, vl21, s2e);
                s21 = vdotq_s32(s21, vh21, s2o);
                sb1 = vdotq_s32(sb1, vl1, sbe);
                sb1 = vdotq_s32(sb1, vh1, sbo);

                let pk2 = vld1q_u8(p2.add(b));
                let lo2 = vandq_u8(pk2, mask_0f);
                let hi2 = vshrq_n_u8::<4>(pk2);
                let vl2 = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo2));
                let vh2 = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi2));
                let vl22 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, lo2));
                let vh22 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, hi2));
                dot2 = vdotq_s32(dot2, vl2, qe);
                dot2 = vdotq_s32(dot2, vh2, qo);
                s22 = vdotq_s32(s22, vl22, s2e);
                s22 = vdotq_s32(s22, vh22, s2o);
                sb2 = vdotq_s32(sb2, vl2, sbe);
                sb2 = vdotq_s32(sb2, vh2, sbo);

                let pk3 = vld1q_u8(p3.add(b));
                let lo3 = vandq_u8(pk3, mask_0f);
                let hi3 = vshrq_n_u8::<4>(pk3);
                let vl3 = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo3));
                let vh3 = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi3));
                let vl23 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, lo3));
                let vh23 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, hi3));
                dot3 = vdotq_s32(dot3, vl3, qe);
                dot3 = vdotq_s32(dot3, vh3, qo);
                s23 = vdotq_s32(s23, vl23, s2e);
                s23 = vdotq_s32(s23, vh23, s2o);
                sb3 = vdotq_s32(sb3, vl3, sbe);
                sb3 = vdotq_s32(sb3, vh3, sbo);

                b += 16;
            }

            let mut int_dots = [
                vaddvq_s32(dot0),
                vaddvq_s32(dot1),
                vaddvq_s32(dot2),
                vaddvq_s32(dot3),
            ];
            let mut int_s2s = [
                vaddvq_s32(s20),
                vaddvq_s32(s21),
                vaddvq_s32(s22),
                vaddvq_s32(s23),
            ];
            let mut int_sbs = [
                vaddvq_s32(sb0),
                vaddvq_s32(sb1),
                vaddvq_s32(sb2),
                vaddvq_s32(sb3),
            ];
            let ptrs = [p0, p1, p2, p3];
            while b < packed_len {
                let qev = *fast.qe_i8.get_unchecked(b) as i32;
                let s2ev = *fast.s2e_u8.get_unchecked(b) as i32;
                let sbev = *fast.sbe_i8.get_unchecked(b) as i32;
                let has_hi = (b << 1) + 1 < n;
                let qov = if has_hi {
                    *fast.qo_i8.get_unchecked(b) as i32
                } else {
                    0
                };
                let s2ov = if has_hi {
                    *fast.s2o_u8.get_unchecked(b) as i32
                } else {
                    0
                };
                let sbov = if has_hi {
                    *fast.sbo_i8.get_unchecked(b) as i32
                } else {
                    0
                };
                for lane in 0..4 {
                    let byte = *ptrs[lane].add(b);
                    let lo_n = (byte & 0x0F) as usize;
                    let lv_l = *fast.levels_u8.get_unchecked(lo_n) as i32;
                    let lv2_l = *fast.levels_sq_u8.get_unchecked(lo_n) as i32;
                    int_dots[lane] += lv_l * qev;
                    int_s2s[lane] += lv2_l * s2ev;
                    int_sbs[lane] += lv_l * sbev;
                    if has_hi {
                        let hi_n = ((byte >> 4) & 0x0F) as usize;
                        let lv_h = *fast.levels_u8.get_unchecked(hi_n) as i32;
                        let lv2_h = *fast.levels_sq_u8.get_unchecked(hi_n) as i32;
                        int_dots[lane] += lv_h * qov;
                        int_s2s[lane] += lv2_h * s2ov;
                        int_sbs[lane] += lv_h * sbov;
                    }
                }
                b += 1;
            }

            let nbs = [nb0, nb1, nb2, nb3];
            let alphas = [a0, a1, a2, a3];
            for lane in 0..4 {
                let alpha = alphas[lane];
                let lin = (int_dots[lane] as f32) * dot_scale + lin_const;
                let quad = (int_s2s[lane] as f32) * s2_scale
                    + (int_sbs[lane] as f32) * sb_scale
                    + quad_const;
                let approx_sq = q_norm_sq - 2.0 * alpha * lin + alpha * alpha * quad;
                if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                    let raw_sq = l2_sq_f32_u4_calibrated_scalar(
                        rotated_query,
                        nbs[lane],
                        levels,
                        alpha,
                        shift,
                        scale,
                    );
                    if raw_sq <= raw_sq_threshold {
                        let dist = (raw_sq * inv_n).max(0.0).sqrt();
                        if dist.is_finite() && dist < threshold {
                            threshold = on_hit(local_id + lane, dist);
                            raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                        }
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            if local_id + 8 < num_vecs {
                prefetch_code_neon(base_ptr.add((local_id + 8) * code_len), code_len);
            }
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let p_ptr = nibble_bytes.as_ptr();

            let mut dot_acc = vdupq_n_s32(0);
            let mut s2_acc = vdupq_n_s32(0);
            let mut sb_acc = vdupq_n_s32(0);
            let mut b = 0usize;
            while b < full_bytes {
                let pk = vld1q_u8(p_ptr.add(b));
                let lo = vandq_u8(pk, mask_0f);
                let hi = vshrq_n_u8::<4>(pk);
                let vl = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo));
                let vh = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi));
                let vl2 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, lo));
                let vh2 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, hi));

                dot_acc = vdotq_s32(dot_acc, vl, vld1q_s8(qe_ptr.add(b)));
                dot_acc = vdotq_s32(dot_acc, vh, vld1q_s8(qo_ptr.add(b)));
                s2_acc = vdotq_s32(s2_acc, vl2, vld1q_s8(s2e_ptr.add(b)));
                s2_acc = vdotq_s32(s2_acc, vh2, vld1q_s8(s2o_ptr.add(b)));
                sb_acc = vdotq_s32(sb_acc, vl, vld1q_s8(sbe_ptr.add(b)));
                sb_acc = vdotq_s32(sb_acc, vh, vld1q_s8(sbo_ptr.add(b)));
                b += 16;
            }

            let mut int_dot = vaddvq_s32(dot_acc);
            let mut int_s2 = vaddvq_s32(s2_acc);
            let mut int_sb = vaddvq_s32(sb_acc);
            while b < packed_len {
                let byte = *p_ptr.add(b);
                let lo_n = (byte & 0x0F) as usize;
                let lv_l = *fast.levels_u8.get_unchecked(lo_n) as i32;
                let lv2_l = *fast.levels_sq_u8.get_unchecked(lo_n) as i32;
                int_dot += lv_l * (*fast.qe_i8.get_unchecked(b) as i32);
                int_s2 += lv2_l * (*fast.s2e_u8.get_unchecked(b) as i32);
                int_sb += lv_l * (*fast.sbe_i8.get_unchecked(b) as i32);
                if (b << 1) + 1 < n {
                    let hi_n = ((byte >> 4) & 0x0F) as usize;
                    let lv_h = *fast.levels_u8.get_unchecked(hi_n) as i32;
                    let lv2_h = *fast.levels_sq_u8.get_unchecked(hi_n) as i32;
                    int_dot += lv_h * (*fast.qo_i8.get_unchecked(b) as i32);
                    int_s2 += lv2_h * (*fast.s2o_u8.get_unchecked(b) as i32);
                    int_sb += lv_h * (*fast.sbo_i8.get_unchecked(b) as i32);
                }
                b += 1;
            }

            let lin = (int_dot as f32) * dot_scale + lin_const;
            let quad = (int_s2 as f32) * s2_scale + (int_sb as f32) * sb_scale + quad_const;
            let approx_sq = q_norm_sq - 2.0 * alpha * lin + alpha * alpha * quad;
            if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                let raw_sq = l2_sq_f32_u4_calibrated_scalar(
                    rotated_query,
                    nibble_bytes,
                    levels,
                    alpha,
                    shift,
                    scale,
                );
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 1;
        }
    }
}

/// Two-stage ARM64 NEON `vqtbl1q_u8` + `vmull_s8` FastScan for uncalibrated
/// 16-level TQ4 L2 (Apple M-series / AWS Graviton parity with AVX2 `pshufb`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_levels_fastscan_neon<F>(
    fast: &FastScanU4Prepared,
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    dim: usize,
    levels: &[f32],
    q_norm_sq: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let packed_len = fast.packed_len;
        let num_vecs = codes.len() / code_len;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let full_bytes = (packed_len / 16) * 16;

        let l_lut = vld1q_u8(fast.levels_u8.as_ptr());
        let l2_lut = vld1q_u8(fast.levels_sq_u8.as_ptr());
        let mask_0f = vdupq_n_u8(0x0F);
        let qe_ptr = fast.qe_i8.as_ptr();
        let qo_ptr = fast.qo_i8.as_ptr();
        let dot_scale = fast.qs_step * fast.l_step;
        let const_l2_min = (n as f32) * fast.l2_min;
        let base_ptr = codes.as_ptr();

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_code_neon(pf, code_len);
                prefetch_code_neon(pf.add(code_len), code_len);
            }
            let c0 = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1 = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2 = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3 = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);
            let (nb0, a0) = split_u4_code(c0, packed_len, dim);
            let (nb1, a1) = split_u4_code(c1, packed_len, dim);
            let (nb2, a2) = split_u4_code(c2, packed_len, dim);
            let (nb3, a3) = split_u4_code(c3, packed_len, dim);
            let p0 = nb0.as_ptr();
            let p1 = nb1.as_ptr();
            let p2 = nb2.as_ptr();
            let p3 = nb3.as_ptr();

            let mut dot0 = vdupq_n_s32(0);
            let mut dot1 = vdupq_n_s32(0);
            let mut dot2 = vdupq_n_s32(0);
            let mut dot3 = vdupq_n_s32(0);
            let mut norm0 = vdupq_n_u32(0);
            let mut norm1 = vdupq_n_u32(0);
            let mut norm2 = vdupq_n_u32(0);
            let mut norm3 = vdupq_n_u32(0);
            let mut b = 0usize;
            while b < full_bytes {
                let qe = vld1q_s8(qe_ptr.add(b));
                let qo = vld1q_s8(qo_ptr.add(b));
                let qe_lo = vget_low_s8(qe);
                let qe_hi = vget_high_s8(qe);
                let qo_lo = vget_low_s8(qo);
                let qo_hi = vget_high_s8(qo);

                macro_rules! accum_neon_levels {
                    ($p:expr, $dot:expr, $norm:expr) => {{
                        let pk = vld1q_u8($p.add(b));
                        let lo = vandq_u8(pk, mask_0f);
                        let hi = vshrq_n_u8::<4>(pk);
                        let vl = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo));
                        let vh = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi));
                        let mut dl = vmull_s8(vget_low_s8(vl), qe_lo);
                        dl = vmlal_s8(dl, vget_high_s8(vl), qe_hi);
                        let mut dh = vmull_s8(vget_low_s8(vh), qo_lo);
                        dh = vmlal_s8(dh, vget_high_s8(vh), qo_hi);
                        $dot = vpadalq_s16($dot, dl);
                        $dot = vpadalq_s16($dot, dh);
                        $norm = vpadalq_u16($norm, vpaddlq_u8(vqtbl1q_u8(l2_lut, lo)));
                        $norm = vpadalq_u16($norm, vpaddlq_u8(vqtbl1q_u8(l2_lut, hi)));
                    }};
                }
                accum_neon_levels!(p0, dot0, norm0);
                accum_neon_levels!(p1, dot1, norm1);
                accum_neon_levels!(p2, dot2, norm2);
                accum_neon_levels!(p3, dot3, norm3);
                b += 16;
            }

            let mut int_dots = [
                vaddvq_s32(dot0),
                vaddvq_s32(dot1),
                vaddvq_s32(dot2),
                vaddvq_s32(dot3),
            ];
            let mut int_norms = [
                vaddvq_u32(norm0) as u64,
                vaddvq_u32(norm1) as u64,
                vaddvq_u32(norm2) as u64,
                vaddvq_u32(norm3) as u64,
            ];
            let ptrs = [p0, p1, p2, p3];
            while b < packed_len {
                let qev = *fast.qe_i8.get_unchecked(b) as i32;
                let qov = *fast.qo_i8.get_unchecked(b) as i32;
                let has_hi = (b << 1) + 1 < n;
                for lane in 0..4 {
                    let byte = *ptrs[lane].add(b);
                    let lo_n = (byte & 0x0F) as usize;
                    int_dots[lane] += (*fast.levels_u8.get_unchecked(lo_n) as i32) * qev;
                    int_norms[lane] += *fast.levels_sq_u8.get_unchecked(lo_n) as u64;
                    if has_hi {
                        let hi_n = ((byte >> 4) & 0x0F) as usize;
                        int_dots[lane] += (*fast.levels_u8.get_unchecked(hi_n) as i32) * qov;
                        int_norms[lane] += *fast.levels_sq_u8.get_unchecked(hi_n) as u64;
                    }
                }
                b += 1;
            }

            let nbs = [nb0, nb1, nb2, nb3];
            let alphas = [a0, a1, a2, a3];
            for lane in 0..4 {
                let alpha = alphas[lane];
                let dot = (int_dots[lane] as f32) * dot_scale + fast.qs_l_min_sum;
                let norm_sq = (int_norms[lane] as f32) * fast.l2_step + const_l2_min;
                let approx_sq = q_norm_sq - 2.0 * alpha * dot + alpha * alpha * norm_sq;
                if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                    let raw_sq =
                        l2_sq_f32_u4_levels_scalar(rotated_query, nbs[lane], levels, alpha);
                    if raw_sq <= raw_sq_threshold {
                        let dist = (raw_sq * inv_n).max(0.0).sqrt();
                        if dist.is_finite() && dist < threshold {
                            threshold = on_hit(local_id + lane, dist);
                            raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                        }
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            if local_id + 8 < num_vecs {
                prefetch_code_neon(base_ptr.add((local_id + 8) * code_len), code_len);
            }
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let p_ptr = nibble_bytes.as_ptr();

            let mut dot_acc = vdupq_n_s32(0);
            let mut norm_acc = vdupq_n_u32(0);
            let mut b = 0usize;
            while b < full_bytes {
                let pk = vld1q_u8(p_ptr.add(b));
                let lo = vandq_u8(pk, mask_0f);
                let hi = vshrq_n_u8::<4>(pk);
                let vl = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo));
                let vh = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi));
                let qe = vld1q_s8(qe_ptr.add(b));
                let qo = vld1q_s8(qo_ptr.add(b));
                let mut dl = vmull_s8(vget_low_s8(vl), vget_low_s8(qe));
                dl = vmlal_s8(dl, vget_high_s8(vl), vget_high_s8(qe));
                let mut dh = vmull_s8(vget_low_s8(vh), vget_low_s8(qo));
                dh = vmlal_s8(dh, vget_high_s8(vh), vget_high_s8(qo));
                dot_acc = vpadalq_s16(dot_acc, dl);
                dot_acc = vpadalq_s16(dot_acc, dh);
                let l2_sum = vpaddlq_u8(vqtbl1q_u8(l2_lut, lo));
                let h2_sum = vpaddlq_u8(vqtbl1q_u8(l2_lut, hi));
                norm_acc = vpadalq_u16(norm_acc, l2_sum);
                norm_acc = vpadalq_u16(norm_acc, h2_sum);
                b += 16;
            }

            let mut int_dot = vaddvq_s32(dot_acc);
            let mut int_norm = vaddvq_u32(norm_acc) as u64;
            while b < packed_len {
                let byte = *p_ptr.add(b);
                let lo_n = (byte & 0x0F) as usize;
                int_dot += (*fast.levels_u8.get_unchecked(lo_n) as i32)
                    * (*fast.qe_i8.get_unchecked(b) as i32);
                int_norm += *fast.levels_sq_u8.get_unchecked(lo_n) as u64;
                if (b << 1) + 1 < n {
                    let hi_n = ((byte >> 4) & 0x0F) as usize;
                    int_dot += (*fast.levels_u8.get_unchecked(hi_n) as i32)
                        * (*fast.qo_i8.get_unchecked(b) as i32);
                    int_norm += *fast.levels_sq_u8.get_unchecked(hi_n) as u64;
                }
                b += 1;
            }

            let dot = (int_dot as f32) * dot_scale + fast.qs_l_min_sum;
            let norm_sq = (int_norm as f32) * fast.l2_step + const_l2_min;
            let approx_sq = q_norm_sq - 2.0 * alpha * dot + alpha * alpha * norm_sq;
            if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                let raw_sq = l2_sq_f32_u4_levels_scalar(rotated_query, nibble_bytes, levels, alpha);
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 1;
        }
    }
}

/// Two-stage ARM64 NEON `vqtbl1q_u8` + `vmull_s8` FastScan for calibrated
/// 16-level TQ4 L2 (baseline ARMv8 NEON — works on M1–M4 and Graviton).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_calibrated_fastscan_neon<F>(
    fast: &FastScanU4Prepared,
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    dim: usize,
    levels: &[f32],
    shift: &[f32],
    scale: &[f32],
    q_norm_sq: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let packed_len = fast.packed_len;
        let num_vecs = codes.len() / code_len;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let full_bytes = (packed_len / 16) * 16;

        let l_lut = vld1q_u8(fast.levels_u8.as_ptr());
        let l2_lut = vld1q_u8(fast.levels_sq_u8.as_ptr());
        let mask_0f = vdupq_n_u8(0x0F);

        let qe_ptr = fast.qe_i8.as_ptr();
        let qo_ptr = fast.qo_i8.as_ptr();
        let s2e_ptr = fast.s2e_u8.as_ptr() as *const i8;
        let s2o_ptr = fast.s2o_u8.as_ptr() as *const i8;
        let sbe_ptr = fast.sbe_i8.as_ptr();
        let sbo_ptr = fast.sbo_i8.as_ptr();

        let dot_scale = fast.qs_step * fast.l_step;
        let s2_scale = fast.s2_step * fast.l2_step;
        let sb_scale = fast.sb_step * fast.l_step;
        let quad_const = fast.s2_l2_min_sum + fast.sb_l_min_sum + fast.const_b2;
        let lin_const = fast.qs_l_min_sum + fast.const_qb;
        let base_ptr = codes.as_ptr();

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_code_neon(pf, code_len);
                prefetch_code_neon(pf.add(code_len), code_len);
            }
            let c0 = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1 = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2 = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3 = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);
            let (nb0, a0) = split_u4_code(c0, packed_len, dim);
            let (nb1, a1) = split_u4_code(c1, packed_len, dim);
            let (nb2, a2) = split_u4_code(c2, packed_len, dim);
            let (nb3, a3) = split_u4_code(c3, packed_len, dim);
            let p0 = nb0.as_ptr();
            let p1 = nb1.as_ptr();
            let p2 = nb2.as_ptr();
            let p3 = nb3.as_ptr();

            let mut dot0 = vdupq_n_s32(0);
            let mut dot1 = vdupq_n_s32(0);
            let mut dot2 = vdupq_n_s32(0);
            let mut dot3 = vdupq_n_s32(0);
            let mut s20 = vdupq_n_s32(0);
            let mut s21 = vdupq_n_s32(0);
            let mut s22 = vdupq_n_s32(0);
            let mut s23 = vdupq_n_s32(0);
            let mut sb0 = vdupq_n_s32(0);
            let mut sb1 = vdupq_n_s32(0);
            let mut sb2 = vdupq_n_s32(0);
            let mut sb3 = vdupq_n_s32(0);
            let mut b = 0usize;
            while b < full_bytes {
                let qe = vld1q_s8(qe_ptr.add(b));
                let qo = vld1q_s8(qo_ptr.add(b));
                let s2e = vld1q_s8(s2e_ptr.add(b));
                let s2o = vld1q_s8(s2o_ptr.add(b));
                let sbe = vld1q_s8(sbe_ptr.add(b));
                let sbo = vld1q_s8(sbo_ptr.add(b));
                let (qe_lo, qe_hi) = (vget_low_s8(qe), vget_high_s8(qe));
                let (qo_lo, qo_hi) = (vget_low_s8(qo), vget_high_s8(qo));
                let (s2e_lo, s2e_hi) = (vget_low_s8(s2e), vget_high_s8(s2e));
                let (s2o_lo, s2o_hi) = (vget_low_s8(s2o), vget_high_s8(s2o));
                let (sbe_lo, sbe_hi) = (vget_low_s8(sbe), vget_high_s8(sbe));
                let (sbo_lo, sbo_hi) = (vget_low_s8(sbo), vget_high_s8(sbo));

                macro_rules! accum_neon_cal {
                    ($p:expr, $dot:expr, $s2:expr, $sb:expr) => {{
                        let pk = vld1q_u8($p.add(b));
                        let lo = vandq_u8(pk, mask_0f);
                        let hi = vshrq_n_u8::<4>(pk);
                        let vl = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo));
                        let vh = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi));
                        let vl2 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, lo));
                        let vh2 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, hi));

                        let mut dl = vmull_s8(vget_low_s8(vl), qe_lo);
                        dl = vmlal_s8(dl, vget_high_s8(vl), qe_hi);
                        let mut dh = vmull_s8(vget_low_s8(vh), qo_lo);
                        dh = vmlal_s8(dh, vget_high_s8(vh), qo_hi);
                        $dot = vpadalq_s16($dot, dl);
                        $dot = vpadalq_s16($dot, dh);

                        let mut nl = vmull_s8(vget_low_s8(vl2), s2e_lo);
                        nl = vmlal_s8(nl, vget_high_s8(vl2), s2e_hi);
                        let mut nh = vmull_s8(vget_low_s8(vh2), s2o_lo);
                        nh = vmlal_s8(nh, vget_high_s8(vh2), s2o_hi);
                        $s2 = vpadalq_s16($s2, nl);
                        $s2 = vpadalq_s16($s2, nh);

                        let mut bl = vmull_s8(vget_low_s8(vl), sbe_lo);
                        bl = vmlal_s8(bl, vget_high_s8(vl), sbe_hi);
                        let mut bh = vmull_s8(vget_low_s8(vh), sbo_lo);
                        bh = vmlal_s8(bh, vget_high_s8(vh), sbo_hi);
                        $sb = vpadalq_s16($sb, bl);
                        $sb = vpadalq_s16($sb, bh);
                    }};
                }
                accum_neon_cal!(p0, dot0, s20, sb0);
                accum_neon_cal!(p1, dot1, s21, sb1);
                accum_neon_cal!(p2, dot2, s22, sb2);
                accum_neon_cal!(p3, dot3, s23, sb3);
                b += 16;
            }

            let mut int_dots = [
                vaddvq_s32(dot0),
                vaddvq_s32(dot1),
                vaddvq_s32(dot2),
                vaddvq_s32(dot3),
            ];
            let mut int_s2s = [
                vaddvq_s32(s20),
                vaddvq_s32(s21),
                vaddvq_s32(s22),
                vaddvq_s32(s23),
            ];
            let mut int_sbs = [
                vaddvq_s32(sb0),
                vaddvq_s32(sb1),
                vaddvq_s32(sb2),
                vaddvq_s32(sb3),
            ];
            let ptrs = [p0, p1, p2, p3];
            while b < packed_len {
                let qev = *fast.qe_i8.get_unchecked(b) as i32;
                let s2ev = *fast.s2e_u8.get_unchecked(b) as i32;
                let sbev = *fast.sbe_i8.get_unchecked(b) as i32;
                let has_hi = (b << 1) + 1 < n;
                let qov = if has_hi {
                    *fast.qo_i8.get_unchecked(b) as i32
                } else {
                    0
                };
                let s2ov = if has_hi {
                    *fast.s2o_u8.get_unchecked(b) as i32
                } else {
                    0
                };
                let sbov = if has_hi {
                    *fast.sbo_i8.get_unchecked(b) as i32
                } else {
                    0
                };
                for lane in 0..4 {
                    let byte = *ptrs[lane].add(b);
                    let lo_n = (byte & 0x0F) as usize;
                    let lv_l = *fast.levels_u8.get_unchecked(lo_n) as i32;
                    let lv2_l = *fast.levels_sq_u8.get_unchecked(lo_n) as i32;
                    int_dots[lane] += lv_l * qev;
                    int_s2s[lane] += lv2_l * s2ev;
                    int_sbs[lane] += lv_l * sbev;
                    if has_hi {
                        let hi_n = ((byte >> 4) & 0x0F) as usize;
                        let lv_h = *fast.levels_u8.get_unchecked(hi_n) as i32;
                        let lv2_h = *fast.levels_sq_u8.get_unchecked(hi_n) as i32;
                        int_dots[lane] += lv_h * qov;
                        int_s2s[lane] += lv2_h * s2ov;
                        int_sbs[lane] += lv_h * sbov;
                    }
                }
                b += 1;
            }

            let nbs = [nb0, nb1, nb2, nb3];
            let alphas = [a0, a1, a2, a3];
            for lane in 0..4 {
                let alpha = alphas[lane];
                let lin = (int_dots[lane] as f32) * dot_scale + lin_const;
                let quad = (int_s2s[lane] as f32) * s2_scale
                    + (int_sbs[lane] as f32) * sb_scale
                    + quad_const;
                let approx_sq = q_norm_sq - 2.0 * alpha * lin + alpha * alpha * quad;
                if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                    let raw_sq = l2_sq_f32_u4_calibrated_scalar(
                        rotated_query,
                        nbs[lane],
                        levels,
                        alpha,
                        shift,
                        scale,
                    );
                    if raw_sq <= raw_sq_threshold {
                        let dist = (raw_sq * inv_n).max(0.0).sqrt();
                        if dist.is_finite() && dist < threshold {
                            threshold = on_hit(local_id + lane, dist);
                            raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                        }
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            if local_id + 8 < num_vecs {
                prefetch_code_neon(base_ptr.add((local_id + 8) * code_len), code_len);
            }
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let p_ptr = nibble_bytes.as_ptr();

            let mut dot_acc = vdupq_n_s32(0);
            let mut s2_acc = vdupq_n_s32(0);
            let mut sb_acc = vdupq_n_s32(0);
            let mut b = 0usize;
            while b < full_bytes {
                let pk = vld1q_u8(p_ptr.add(b));
                let lo = vandq_u8(pk, mask_0f);
                let hi = vshrq_n_u8::<4>(pk);
                let vl = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, lo));
                let vh = vreinterpretq_s8_u8(vqtbl1q_u8(l_lut, hi));
                let vl2 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, lo));
                let vh2 = vreinterpretq_s8_u8(vqtbl1q_u8(l2_lut, hi));

                let qe = vld1q_s8(qe_ptr.add(b));
                let qo = vld1q_s8(qo_ptr.add(b));
                let mut dl = vmull_s8(vget_low_s8(vl), vget_low_s8(qe));
                dl = vmlal_s8(dl, vget_high_s8(vl), vget_high_s8(qe));
                let mut dh = vmull_s8(vget_low_s8(vh), vget_low_s8(qo));
                dh = vmlal_s8(dh, vget_high_s8(vh), vget_high_s8(qo));
                dot_acc = vpadalq_s16(dot_acc, dl);
                dot_acc = vpadalq_s16(dot_acc, dh);

                let s2e = vld1q_s8(s2e_ptr.add(b));
                let s2o = vld1q_s8(s2o_ptr.add(b));
                let mut nl = vmull_s8(vget_low_s8(vl2), vget_low_s8(s2e));
                nl = vmlal_s8(nl, vget_high_s8(vl2), vget_high_s8(s2e));
                let mut nh = vmull_s8(vget_low_s8(vh2), vget_low_s8(s2o));
                nh = vmlal_s8(nh, vget_high_s8(vh2), vget_high_s8(s2o));
                s2_acc = vpadalq_s16(s2_acc, nl);
                s2_acc = vpadalq_s16(s2_acc, nh);

                let sbe = vld1q_s8(sbe_ptr.add(b));
                let sbo = vld1q_s8(sbo_ptr.add(b));
                let mut bl = vmull_s8(vget_low_s8(vl), vget_low_s8(sbe));
                bl = vmlal_s8(bl, vget_high_s8(vl), vget_high_s8(sbe));
                let mut bh = vmull_s8(vget_low_s8(vh), vget_low_s8(sbo));
                bh = vmlal_s8(bh, vget_high_s8(vh), vget_high_s8(sbo));
                sb_acc = vpadalq_s16(sb_acc, bl);
                sb_acc = vpadalq_s16(sb_acc, bh);

                b += 16;
            }

            let mut int_dot = vaddvq_s32(dot_acc);
            let mut int_s2 = vaddvq_s32(s2_acc);
            let mut int_sb = vaddvq_s32(sb_acc);
            while b < packed_len {
                let byte = *p_ptr.add(b);
                let lo_n = (byte & 0x0F) as usize;
                let lv_l = *fast.levels_u8.get_unchecked(lo_n) as i32;
                let lv2_l = *fast.levels_sq_u8.get_unchecked(lo_n) as i32;
                int_dot += lv_l * (*fast.qe_i8.get_unchecked(b) as i32);
                int_s2 += lv2_l * (*fast.s2e_u8.get_unchecked(b) as i32);
                int_sb += lv_l * (*fast.sbe_i8.get_unchecked(b) as i32);
                if (b << 1) + 1 < n {
                    let hi_n = ((byte >> 4) & 0x0F) as usize;
                    let lv_h = *fast.levels_u8.get_unchecked(hi_n) as i32;
                    let lv2_h = *fast.levels_sq_u8.get_unchecked(hi_n) as i32;
                    int_dot += lv_h * (*fast.qo_i8.get_unchecked(b) as i32);
                    int_s2 += lv2_h * (*fast.s2o_u8.get_unchecked(b) as i32);
                    int_sb += lv_h * (*fast.sbo_i8.get_unchecked(b) as i32);
                }
                b += 1;
            }

            let lin = (int_dot as f32) * dot_scale + lin_const;
            let quad = (int_s2 as f32) * s2_scale + (int_sb as f32) * sb_scale + quad_const;
            let approx_sq = q_norm_sq - 2.0 * alpha * lin + alpha * alpha * quad;
            if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                let raw_sq = l2_sq_f32_u4_calibrated_scalar(
                    rotated_query,
                    nibble_bytes,
                    levels,
                    alpha,
                    shift,
                    scale,
                );
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 1;
        }
    }
}

/// 2-candidate batched ARM64 NEON scan for 16-level uncalibrated TQ4 L2 codes
/// using a single in-register 64-byte `vqtbl4q_u8` lookup per 4 floats.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_levels_codes_neon<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    packed_len: usize,
    dim: usize,
    levels: &[f32],
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let tbl = vld1q_u8_x4(levels.as_ptr() as *const u8);
        let mask_0f = vdup_n_u8(0x0F);
        const REP0: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        const REP1: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
        const REP2: [u8; 16] = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11];
        const REP3: [u8; 16] = [
            12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
        ];
        const BYTE_OFF: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let rep0 = vld1q_u8(REP0.as_ptr());
        let rep1 = vld1q_u8(REP1.as_ptr());
        let rep2 = vld1q_u8(REP2.as_ptr());
        let rep3 = vld1q_u8(REP3.as_ptr());
        let byte_off = vld1q_u8(BYTE_OFF.as_ptr());

        macro_rules! lut4 {
            ($nibs:expr, $rep:expr) => {{
                let idx_b = vorrq_u8(vshlq_n_u8::<2>(vqtbl1q_u8($nibs, $rep)), byte_off);
                vreinterpretq_f32_u8(vqtbl4q_u8(tbl, idx_b))
            }};
        }

        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let num_vecs = codes.len() / code_len;
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        while local_id + 2 <= num_vecs {
            let c0_full = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1_full = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            if local_id + 10 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_code_neon(pf, code_len);
                prefetch_code_neon(pf.add(code_len), code_len);
            }
            let (p0, a0) = split_u4_code(c0_full, packed_len, dim);
            let (p1, a1) = split_u4_code(c1_full, packed_len, dim);
            let a0_v = vdupq_n_f32(a0);
            let a1_v = vdupq_n_f32(a1);
            let p0_ptr = p0.as_ptr();
            let p1_ptr = p1.as_ptr();

            let mut acc0a = vdupq_n_f32(0.0);
            let mut acc0b = vdupq_n_f32(0.0);
            let mut acc1a = vdupq_n_f32(0.0);
            let mut acc1b = vdupq_n_f32(0.0);
            let mut byte_i = 0usize;
            let mut dim_i = 0usize;

            while dim_i + 16 <= n && byte_i + 8 <= packed_len {
                let q0 = vld1q_f32(q_ptr.add(dim_i));
                let q1 = vld1q_f32(q_ptr.add(dim_i + 4));
                let q2 = vld1q_f32(q_ptr.add(dim_i + 8));
                let q3 = vld1q_f32(q_ptr.add(dim_i + 12));

                let pk0 = vld1_u8(p0_ptr.add(byte_i));
                let lo0 = vand_u8(pk0, mask_0f);
                let hi0 = vshr_n_u8::<4>(pk0);
                let nibs0 = vcombine_u8(vzip1_u8(lo0, hi0), vzip2_u8(lo0, hi0));
                let d00 = vfmsq_f32(q0, lut4!(nibs0, rep0), a0_v);
                let d01 = vfmsq_f32(q1, lut4!(nibs0, rep1), a0_v);
                let d02 = vfmsq_f32(q2, lut4!(nibs0, rep2), a0_v);
                let d03 = vfmsq_f32(q3, lut4!(nibs0, rep3), a0_v);
                acc0a = vfmaq_f32(acc0a, d00, d00);
                acc0b = vfmaq_f32(acc0b, d01, d01);
                acc0a = vfmaq_f32(acc0a, d02, d02);
                acc0b = vfmaq_f32(acc0b, d03, d03);

                let pk1 = vld1_u8(p1_ptr.add(byte_i));
                let lo1 = vand_u8(pk1, mask_0f);
                let hi1 = vshr_n_u8::<4>(pk1);
                let nibs1 = vcombine_u8(vzip1_u8(lo1, hi1), vzip2_u8(lo1, hi1));
                let d10 = vfmsq_f32(q0, lut4!(nibs1, rep0), a1_v);
                let d11 = vfmsq_f32(q1, lut4!(nibs1, rep1), a1_v);
                let d12 = vfmsq_f32(q2, lut4!(nibs1, rep2), a1_v);
                let d13 = vfmsq_f32(q3, lut4!(nibs1, rep3), a1_v);
                acc1a = vfmaq_f32(acc1a, d10, d10);
                acc1b = vfmaq_f32(acc1b, d11, d11);
                acc1a = vfmaq_f32(acc1a, d12, d12);
                acc1b = vfmaq_f32(acc1b, d13, d13);

                byte_i += 8;
                dim_i += 16;
            }

            let mut s0 = vaddvq_f32(vaddq_f32(acc0a, acc0b));
            let mut s1 = vaddvq_f32(vaddq_f32(acc1a, acc1b));
            while dim_i < n && byte_i < packed_len {
                let b0 = *p0_ptr.add(byte_i);
                let b1 = *p1_ptr.add(byte_i);
                let q = *q_ptr.add(dim_i);
                let d0 = q - *levels.get_unchecked((b0 & 0x0F) as usize) * a0;
                let d1 = q - *levels.get_unchecked((b1 & 0x0F) as usize) * a1;
                s0 += d0 * d0;
                s1 += d1 * d1;
                dim_i += 1;
                if dim_i < n {
                    let qh = *q_ptr.add(dim_i);
                    let d0h = qh - *levels.get_unchecked(((b0 >> 4) & 0x0F) as usize) * a0;
                    let d1h = qh - *levels.get_unchecked(((b1 >> 4) & 0x0F) as usize) * a1;
                    s0 += d0h * d0h;
                    s1 += d1h * d1h;
                    dim_i += 1;
                }
                byte_i += 1;
            }

            for (lane, raw_sq) in [s0, s1].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 2;
        }

        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let raw_sq = l2_sq_f32_u4_levels_scalar(rotated_query, nibble_bytes, levels, alpha);
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * inv_n).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                }
            }
            local_id += 1;
        }
    }
}

/// 2-candidate batched ARM64 NEON scan for calibrated 16-level TQ4 L2 codes
/// (`alpha * (levels[code] * scale[i] + shift[i])`), parity with
/// `scan_l2_u4_calibrated_codes_avx2`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_calibrated_codes_neon<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    packed_len: usize,
    dim: usize,
    levels: &[f32],
    shift: &[f32],
    scale: &[f32],
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::aarch64::*;
        let n = rotated_query
            .len()
            .min(packed_len.saturating_mul(2))
            .min(shift.len())
            .min(scale.len());
        let tbl = vld1q_u8_x4(levels.as_ptr() as *const u8);
        let mask_0f = vdup_n_u8(0x0F);
        const REP0: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        const REP1: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
        const REP2: [u8; 16] = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11];
        const REP3: [u8; 16] = [
            12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
        ];
        const BYTE_OFF: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let rep0 = vld1q_u8(REP0.as_ptr());
        let rep1 = vld1q_u8(REP1.as_ptr());
        let rep2 = vld1q_u8(REP2.as_ptr());
        let rep3 = vld1q_u8(REP3.as_ptr());
        let byte_off = vld1q_u8(BYTE_OFF.as_ptr());

        macro_rules! lut4 {
            ($nibs:expr, $rep:expr) => {{
                let idx_b = vorrq_u8(vshlq_n_u8::<2>(vqtbl1q_u8($nibs, $rep)), byte_off);
                vreinterpretq_f32_u8(vqtbl4q_u8(tbl, idx_b))
            }};
        }

        let q_ptr = rotated_query.as_ptr();
        let sh_ptr = shift.as_ptr();
        let sc_ptr = scale.as_ptr();
        let base_ptr = codes.as_ptr();
        let num_vecs = codes.len() / code_len;
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        while local_id + 2 <= num_vecs {
            let c0_full = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1_full = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            if local_id + 10 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                prefetch_code_neon(pf, code_len);
                prefetch_code_neon(pf.add(code_len), code_len);
            }
            let (p0, a0) = split_u4_code(c0_full, packed_len, dim);
            let (p1, a1) = split_u4_code(c1_full, packed_len, dim);
            let a0_v = vdupq_n_f32(a0);
            let a1_v = vdupq_n_f32(a1);
            let p0_ptr = p0.as_ptr();
            let p1_ptr = p1.as_ptr();

            let mut acc0a = vdupq_n_f32(0.0);
            let mut acc0b = vdupq_n_f32(0.0);
            let mut acc1a = vdupq_n_f32(0.0);
            let mut acc1b = vdupq_n_f32(0.0);
            let mut byte_i = 0usize;
            let mut dim_i = 0usize;

            while dim_i + 16 <= n && byte_i + 8 <= packed_len {
                let q0 = vld1q_f32(q_ptr.add(dim_i));
                let q1 = vld1q_f32(q_ptr.add(dim_i + 4));
                let q2 = vld1q_f32(q_ptr.add(dim_i + 8));
                let q3 = vld1q_f32(q_ptr.add(dim_i + 12));
                let sc0 = vld1q_f32(sc_ptr.add(dim_i));
                let sc1 = vld1q_f32(sc_ptr.add(dim_i + 4));
                let sc2 = vld1q_f32(sc_ptr.add(dim_i + 8));
                let sc3 = vld1q_f32(sc_ptr.add(dim_i + 12));
                let sh0 = vld1q_f32(sh_ptr.add(dim_i));
                let sh1 = vld1q_f32(sh_ptr.add(dim_i + 4));
                let sh2 = vld1q_f32(sh_ptr.add(dim_i + 8));
                let sh3 = vld1q_f32(sh_ptr.add(dim_i + 12));

                let pk0 = vld1_u8(p0_ptr.add(byte_i));
                let lo0 = vand_u8(pk0, mask_0f);
                let hi0 = vshr_n_u8::<4>(pk0);
                let nibs0 = vcombine_u8(vzip1_u8(lo0, hi0), vzip2_u8(lo0, hi0));
                let d00 = vfmsq_f32(q0, vfmaq_f32(sh0, lut4!(nibs0, rep0), sc0), a0_v);
                let d01 = vfmsq_f32(q1, vfmaq_f32(sh1, lut4!(nibs0, rep1), sc1), a0_v);
                let d02 = vfmsq_f32(q2, vfmaq_f32(sh2, lut4!(nibs0, rep2), sc2), a0_v);
                let d03 = vfmsq_f32(q3, vfmaq_f32(sh3, lut4!(nibs0, rep3), sc3), a0_v);
                acc0a = vfmaq_f32(acc0a, d00, d00);
                acc0b = vfmaq_f32(acc0b, d01, d01);
                acc0a = vfmaq_f32(acc0a, d02, d02);
                acc0b = vfmaq_f32(acc0b, d03, d03);

                let pk1 = vld1_u8(p1_ptr.add(byte_i));
                let lo1 = vand_u8(pk1, mask_0f);
                let hi1 = vshr_n_u8::<4>(pk1);
                let nibs1 = vcombine_u8(vzip1_u8(lo1, hi1), vzip2_u8(lo1, hi1));
                let d10 = vfmsq_f32(q0, vfmaq_f32(sh0, lut4!(nibs1, rep0), sc0), a1_v);
                let d11 = vfmsq_f32(q1, vfmaq_f32(sh1, lut4!(nibs1, rep1), sc1), a1_v);
                let d12 = vfmsq_f32(q2, vfmaq_f32(sh2, lut4!(nibs1, rep2), sc2), a1_v);
                let d13 = vfmsq_f32(q3, vfmaq_f32(sh3, lut4!(nibs1, rep3), sc3), a1_v);
                acc1a = vfmaq_f32(acc1a, d10, d10);
                acc1b = vfmaq_f32(acc1b, d11, d11);
                acc1a = vfmaq_f32(acc1a, d12, d12);
                acc1b = vfmaq_f32(acc1b, d13, d13);

                byte_i += 8;
                dim_i += 16;
            }

            let mut s0 = vaddvq_f32(vaddq_f32(acc0a, acc0b));
            let mut s1 = vaddvq_f32(vaddq_f32(acc1a, acc1b));
            while dim_i < n && byte_i < packed_len {
                let b0 = *p0_ptr.add(byte_i);
                let b1 = *p1_ptr.add(byte_i);
                let q = *q_ptr.add(dim_i);
                let sc = *sc_ptr.add(dim_i);
                let sh = *sh_ptr.add(dim_i);
                let d0 = q - a0 * (*levels.get_unchecked((b0 & 0x0F) as usize) * sc + sh);
                let d1 = q - a1 * (*levels.get_unchecked((b1 & 0x0F) as usize) * sc + sh);
                s0 += d0 * d0;
                s1 += d1 * d1;
                dim_i += 1;
                if dim_i < n {
                    let qh = *q_ptr.add(dim_i);
                    let sch = *sc_ptr.add(dim_i);
                    let shh = *sh_ptr.add(dim_i);
                    let d0h =
                        qh - a0 * (*levels.get_unchecked(((b0 >> 4) & 0x0F) as usize) * sch + shh);
                    let d1h =
                        qh - a1 * (*levels.get_unchecked(((b1 >> 4) & 0x0F) as usize) * sch + shh);
                    s0 += d0h * d0h;
                    s1 += d1h * d1h;
                    dim_i += 1;
                }
                byte_i += 1;
            }

            for (lane, raw_sq) in [s0, s1].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 2;
        }

        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let raw_sq = l2_sq_f32_u4_calibrated_scalar(
                rotated_query,
                nibble_bytes,
                levels,
                alpha,
                shift,
                scale,
            );
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * inv_n).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                }
            }
            local_id += 1;
        }
    }
}

/// ARM64 NEON squared L2 distance in rotated space for 4-bit nibble-packed
/// BenoQuant codes. Unpacks 8 packed bytes (16 dimensions) per iteration using
/// `vand_u8` / `vshr_n_u8::<4>` / `vzip1_u8` / `vzip2_u8` across 4 FMA pipes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn l2_sq_f32_u4_neon(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    step: f32,
    base: f32,
) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let n = rotated_query
            .len()
            .min(nibble_bytes.len().saturating_mul(2));
        let step_v = vdupq_n_f32(step);
        let base_v = vdupq_n_f32(base);
        let mask_0f = vdup_n_u8(0x0F);
        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut sum2 = vdupq_n_f32(0.0);
        let mut sum3 = vdupq_n_f32(0.0);

        let q_ptr = rotated_query.as_ptr();
        let c_ptr = nibble_bytes.as_ptr();
        let mut byte_i = 0usize;
        let mut dim_i = 0usize;

        while dim_i + 16 <= n && byte_i + 8 <= nibble_bytes.len() {
            let packed = vld1_u8(c_ptr.add(byte_i));
            let lo = vand_u8(packed, mask_0f);
            let hi = vshr_n_u8::<4>(packed);
            let first8 = vzip1_u8(lo, hi);
            let next8 = vzip2_u8(lo, hi);

            let f16 = vmovl_u8(first8);
            let v0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(f16)));
            let dec0 = vfmaq_f32(base_v, v0, step_v);
            let d0 = vsubq_f32(vld1q_f32(q_ptr.add(dim_i)), dec0);
            sum0 = vfmaq_f32(sum0, d0, d0);

            let v1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(f16)));
            let dec1 = vfmaq_f32(base_v, v1, step_v);
            let d1 = vsubq_f32(vld1q_f32(q_ptr.add(dim_i + 4)), dec1);
            sum1 = vfmaq_f32(sum1, d1, d1);

            let n16 = vmovl_u8(next8);
            let v2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(n16)));
            let dec2 = vfmaq_f32(base_v, v2, step_v);
            let d2 = vsubq_f32(vld1q_f32(q_ptr.add(dim_i + 8)), dec2);
            sum2 = vfmaq_f32(sum2, d2, d2);

            let v3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(n16)));
            let dec3 = vfmaq_f32(base_v, v3, step_v);
            let d3 = vsubq_f32(vld1q_f32(q_ptr.add(dim_i + 12)), dec3);
            sum3 = vfmaq_f32(sum3, d3, d3);

            byte_i += 8;
            dim_i += 16;
        }

        let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3)));
        while dim_i < n && byte_i < nibble_bytes.len() {
            let b = *c_ptr.add(byte_i);
            let dec_low = ((b & 0x0F) as f32) * step + base;
            let diff_low = *q_ptr.add(dim_i) - dec_low;
            total += diff_low * diff_low;
            dim_i += 1;
            if dim_i < n {
                let dec_high = (((b >> 4) & 0x0F) as f32) * step + base;
                let diff_high = *q_ptr.add(dim_i) - dec_high;
                total += diff_high * diff_high;
                dim_i += 1;
            }
            byte_i += 1;
        }
        total
    }
}

/// ARM64 NEON dot product and decoded squared norm for 4-bit nibble-packed
/// BenoQuant codes.
/// 4-candidate batched ARM64 NEON dot/norm scan over packed 4-bit codes
/// (uniform TQ4 Cosine / InnerProduct).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_dot_norm_u4_codes_neon<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    packed_len: usize,
    encoder_dim: usize,
    inv_scale: f32,
    offset: f32,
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
        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let mask_0f = vdup_n_u8(0x0F);
        let mut threshold = initial_threshold;
        let mut local_id = 0usize;

        while local_id + 4 <= num_vecs {
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                core::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) pf,
                    options(nostack, readonly, preserves_flags)
                );
                if code_len > 64 {
                    core::arch::asm!(
                        "prfm pldl1keep, [{ptr}]",
                        ptr = in(reg) pf.add(64),
                        options(nostack, readonly, preserves_flags)
                    );
                }
            }
            let (n0, a0) = split_u4_code(
                codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len),
                packed_len,
                encoder_dim,
            );
            let (n1, a1) = split_u4_code(
                codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len),
                packed_len,
                encoder_dim,
            );
            let (n2, a2) = split_u4_code(
                codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len),
                packed_len,
                encoder_dim,
            );
            let (n3, a3) = split_u4_code(
                codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len),
                packed_len,
                encoder_dim,
            );
            let steps = [
                a0 * inv_scale,
                a1 * inv_scale,
                a2 * inv_scale,
                a3 * inv_scale,
            ];
            let bases = [a0 * offset, a1 * offset, a2 * offset, a3 * offset];
            let sv0 = vdupq_n_f32(steps[0]);
            let bv0 = vdupq_n_f32(bases[0]);
            let sv1 = vdupq_n_f32(steps[1]);
            let bv1 = vdupq_n_f32(bases[1]);
            let sv2 = vdupq_n_f32(steps[2]);
            let bv2 = vdupq_n_f32(bases[2]);
            let sv3 = vdupq_n_f32(steps[3]);
            let bv3 = vdupq_n_f32(bases[3]);
            let ptrs = [n0.as_ptr(), n1.as_ptr(), n2.as_ptr(), n3.as_ptr()];

            let (mut d0, mut d1, mut d2, mut d3) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            let (mut m0, mut m1, mut m2, mut m3) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            let mut byte_i = 0usize;
            let mut dim_i = 0usize;
            while dim_i + 16 <= n && byte_i + 8 <= packed_len {
                let q0 = vld1q_f32(q_ptr.add(dim_i));
                let q1 = vld1q_f32(q_ptr.add(dim_i + 4));
                let q2 = vld1q_f32(q_ptr.add(dim_i + 8));
                let q3 = vld1q_f32(q_ptr.add(dim_i + 12));
                macro_rules! u4_cand {
                    ($p:expr, $sv:expr, $bv:expr, $dot:expr, $norm:expr) => {{
                        let packed = vld1_u8($p.add(byte_i));
                        let lo = vand_u8(packed, mask_0f);
                        let hi = vshr_n_u8::<4>(packed);
                        let f16 = vmovl_u8(vzip1_u8(lo, hi));
                        let n16 = vmovl_u8(vzip2_u8(lo, hi));
                        let dec0 = vfmaq_f32($bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(f16))), $sv);
                        let dec1 =
                            vfmaq_f32($bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(f16))), $sv);
                        let dec2 = vfmaq_f32($bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(n16))), $sv);
                        let dec3 =
                            vfmaq_f32($bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(n16))), $sv);
                        $dot = vfmaq_f32($dot, q0, dec0);
                        $dot = vfmaq_f32($dot, q1, dec1);
                        $dot = vfmaq_f32($dot, q2, dec2);
                        $dot = vfmaq_f32($dot, q3, dec3);
                        $norm = vfmaq_f32($norm, dec0, dec0);
                        $norm = vfmaq_f32($norm, dec1, dec1);
                        $norm = vfmaq_f32($norm, dec2, dec2);
                        $norm = vfmaq_f32($norm, dec3, dec3);
                    }};
                }
                u4_cand!(ptrs[0], sv0, bv0, d0, m0);
                u4_cand!(ptrs[1], sv1, bv1, d1, m1);
                u4_cand!(ptrs[2], sv2, bv2, d2, m2);
                u4_cand!(ptrs[3], sv3, bv3, d3, m3);
                byte_i += 8;
                dim_i += 16;
            }
            let mut dots = [
                vaddvq_f32(d0),
                vaddvq_f32(d1),
                vaddvq_f32(d2),
                vaddvq_f32(d3),
            ];
            let mut norms = [
                vaddvq_f32(m0),
                vaddvq_f32(m1),
                vaddvq_f32(m2),
                vaddvq_f32(m3),
            ];
            while dim_i < n && byte_i < packed_len {
                let q_lo = *q_ptr.add(dim_i);
                for lane in 0..4 {
                    let b = *ptrs[lane].add(byte_i);
                    let dl = ((b & 0x0F) as f32) * steps[lane] + bases[lane];
                    dots[lane] += q_lo * dl;
                    norms[lane] += dl * dl;
                }
                dim_i += 1;
                if dim_i < n {
                    let q_hi = *q_ptr.add(dim_i);
                    for lane in 0..4 {
                        let b = *ptrs[lane].add(byte_i);
                        let dh = (((b >> 4) & 0x0F) as f32) * steps[lane] + bases[lane];
                        dots[lane] += q_hi * dh;
                        norms[lane] += dh * dh;
                    }
                    dim_i += 1;
                }
                byte_i += 1;
            }
            for lane in 0..4 {
                let dist = tq8_cosine_or_ip(is_ip, dots[lane], q_norm_sq, norms[lane]);
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist);
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let (nibble_bytes, alpha) = split_u4_code(
                codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len),
                packed_len,
                encoder_dim,
            );
            let (dot, v_norm_sq) = dot_norm_f32_u4_neon(
                rotated_query,
                nibble_bytes,
                alpha * inv_scale,
                alpha * offset,
            );
            let dist = tq8_cosine_or_ip(is_ip, dot, q_norm_sq, v_norm_sq);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched AVX2+FMA dot/norm scan over packed 4-bit codes
/// (uniform TQ4 Cosine / InnerProduct).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_dot_norm_u4_codes_avx2<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    packed_len: usize,
    encoder_dim: usize,
    inv_scale: f32,
    offset: f32,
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
        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let mask_0f = _mm_set1_epi8(0x0F);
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
            let (n0, a0) = split_u4_code(
                codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len),
                packed_len,
                encoder_dim,
            );
            let (n1, a1) = split_u4_code(
                codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len),
                packed_len,
                encoder_dim,
            );
            let (n2, a2) = split_u4_code(
                codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len),
                packed_len,
                encoder_dim,
            );
            let (n3, a3) = split_u4_code(
                codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len),
                packed_len,
                encoder_dim,
            );
            let steps = [
                a0 * inv_scale,
                a1 * inv_scale,
                a2 * inv_scale,
                a3 * inv_scale,
            ];
            let bases = [a0 * offset, a1 * offset, a2 * offset, a3 * offset];
            let sv0 = _mm256_set1_ps(steps[0]);
            let bv0 = _mm256_set1_ps(bases[0]);
            let sv1 = _mm256_set1_ps(steps[1]);
            let bv1 = _mm256_set1_ps(bases[1]);
            let sv2 = _mm256_set1_ps(steps[2]);
            let bv2 = _mm256_set1_ps(bases[2]);
            let sv3 = _mm256_set1_ps(steps[3]);
            let bv3 = _mm256_set1_ps(bases[3]);
            let ptrs = [n0.as_ptr(), n1.as_ptr(), n2.as_ptr(), n3.as_ptr()];

            let (mut d0, mut d1, mut d2, mut d3) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            let (mut m0, mut m1, mut m2, mut m3) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            let mut byte_i = 0usize;
            let mut dim_i = 0usize;
            while dim_i + 16 <= n && byte_i + 8 <= packed_len {
                let q0 = _mm256_loadu_ps(q_ptr.add(dim_i));
                let q1 = _mm256_loadu_ps(q_ptr.add(dim_i + 8));
                macro_rules! u4_cand {
                    ($p:expr, $sv:expr, $bv:expr, $dot:expr, $norm:expr) => {{
                        let packed = _mm_loadl_epi64($p.add(byte_i) as *const __m128i);
                        let lo = _mm_and_si128(packed, mask_0f);
                        let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
                        let interleaved = _mm_unpacklo_epi8(lo, hi);
                        let dec0 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved)),
                            $sv,
                            $bv,
                        );
                        $dot = _mm256_fmadd_ps(q0, dec0, $dot);
                        $norm = _mm256_fmadd_ps(dec0, dec0, $norm);
                        let dec1 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(
                                interleaved,
                            ))),
                            $sv,
                            $bv,
                        );
                        $dot = _mm256_fmadd_ps(q1, dec1, $dot);
                        $norm = _mm256_fmadd_ps(dec1, dec1, $norm);
                    }};
                }
                u4_cand!(ptrs[0], sv0, bv0, d0, m0);
                u4_cand!(ptrs[1], sv1, bv1, d1, m1);
                u4_cand!(ptrs[2], sv2, bv2, d2, m2);
                u4_cand!(ptrs[3], sv3, bv3, d3, m3);
                byte_i += 8;
                dim_i += 16;
            }
            let mut dots = [
                hsum256_ps(d0),
                hsum256_ps(d1),
                hsum256_ps(d2),
                hsum256_ps(d3),
            ];
            let mut norms = [
                hsum256_ps(m0),
                hsum256_ps(m1),
                hsum256_ps(m2),
                hsum256_ps(m3),
            ];
            while dim_i < n && byte_i < packed_len {
                let q_lo = *q_ptr.add(dim_i);
                for lane in 0..4 {
                    let b = *ptrs[lane].add(byte_i);
                    let dl = ((b & 0x0F) as f32) * steps[lane] + bases[lane];
                    dots[lane] += q_lo * dl;
                    norms[lane] += dl * dl;
                }
                dim_i += 1;
                if dim_i < n {
                    let q_hi = *q_ptr.add(dim_i);
                    for lane in 0..4 {
                        let b = *ptrs[lane].add(byte_i);
                        let dh = (((b >> 4) & 0x0F) as f32) * steps[lane] + bases[lane];
                        dots[lane] += q_hi * dh;
                        norms[lane] += dh * dh;
                    }
                    dim_i += 1;
                }
                byte_i += 1;
            }
            for lane in 0..4 {
                let dist = tq8_cosine_or_ip(is_ip, dots[lane], q_norm_sq, norms[lane]);
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id + lane, dist);
                }
            }
            local_id += 4;
        }
        while local_id < num_vecs {
            let (nibble_bytes, alpha) = split_u4_code(
                codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len),
                packed_len,
                encoder_dim,
            );
            let (dot, v_norm_sq) = dot_norm_f32_u4_avx2(
                rotated_query,
                nibble_bytes,
                alpha * inv_scale,
                alpha * offset,
            );
            let dist = tq8_cosine_or_ip(is_ip, dot, q_norm_sq, v_norm_sq);
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
            }
            local_id += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_norm_f32_u4_neon(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    step: f32,
    base: f32,
) -> (f32, f32) {
    unsafe {
        use std::arch::aarch64::*;
        let n = rotated_query
            .len()
            .min(nibble_bytes.len().saturating_mul(2));
        let step_v = vdupq_n_f32(step);
        let base_v = vdupq_n_f32(base);
        let mask_0f = vdup_n_u8(0x0F);
        let mut dot0 = vdupq_n_f32(0.0);
        let mut dot1 = vdupq_n_f32(0.0);
        let mut norm0 = vdupq_n_f32(0.0);
        let mut norm1 = vdupq_n_f32(0.0);

        let q_ptr = rotated_query.as_ptr();
        let c_ptr = nibble_bytes.as_ptr();
        let mut byte_i = 0usize;
        let mut dim_i = 0usize;

        while dim_i + 16 <= n && byte_i + 8 <= nibble_bytes.len() {
            let packed = vld1_u8(c_ptr.add(byte_i));
            let lo = vand_u8(packed, mask_0f);
            let hi = vshr_n_u8::<4>(packed);
            let first8 = vzip1_u8(lo, hi);
            let next8 = vzip2_u8(lo, hi);

            let f16 = vmovl_u8(first8);
            let dec0 = vfmaq_f32(base_v, vcvtq_f32_u32(vmovl_u16(vget_low_u16(f16))), step_v);
            dot0 = vfmaq_f32(dot0, vld1q_f32(q_ptr.add(dim_i)), dec0);
            norm0 = vfmaq_f32(norm0, dec0, dec0);

            let dec1 = vfmaq_f32(base_v, vcvtq_f32_u32(vmovl_u16(vget_high_u16(f16))), step_v);
            dot1 = vfmaq_f32(dot1, vld1q_f32(q_ptr.add(dim_i + 4)), dec1);
            norm1 = vfmaq_f32(norm1, dec1, dec1);

            let n16 = vmovl_u8(next8);
            let dec2 = vfmaq_f32(base_v, vcvtq_f32_u32(vmovl_u16(vget_low_u16(n16))), step_v);
            dot0 = vfmaq_f32(dot0, vld1q_f32(q_ptr.add(dim_i + 8)), dec2);
            norm0 = vfmaq_f32(norm0, dec2, dec2);

            let dec3 = vfmaq_f32(base_v, vcvtq_f32_u32(vmovl_u16(vget_high_u16(n16))), step_v);
            dot1 = vfmaq_f32(dot1, vld1q_f32(q_ptr.add(dim_i + 12)), dec3);
            norm1 = vfmaq_f32(norm1, dec3, dec3);

            byte_i += 8;
            dim_i += 16;
        }

        let mut dot = vaddvq_f32(vaddq_f32(dot0, dot1));
        let mut v_norm_sq = vaddvq_f32(vaddq_f32(norm0, norm1));
        while dim_i < n && byte_i < nibble_bytes.len() {
            let b = *c_ptr.add(byte_i);
            let dec_low = ((b & 0x0F) as f32) * step + base;
            dot += *q_ptr.add(dim_i) * dec_low;
            v_norm_sq += dec_low * dec_low;
            dim_i += 1;
            if dim_i < n {
                let dec_high = (((b >> 4) & 0x0F) as f32) * step + base;
                dot += *q_ptr.add(dim_i) * dec_high;
                v_norm_sq += dec_high * dec_high;
                dim_i += 1;
            }
            byte_i += 1;
        }
        (dot, v_norm_sq)
    }
}

/// AVX2+FMA horizontal sum of an 8-lane `f32` register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sums = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// AVX2+FMA dot product and decoded squared norm for 8-bit BenoQuant codes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_norm_f32_u8_avx2(
    rotated_query: &[f32],
    code: &[u8],
    inv_scale: f32,
    offset: f32,
) -> (f32, f32) {
    unsafe {
        use std::arch::x86_64::*;
        let len = rotated_query.len().min(code.len());
        let inv_scale_v = _mm256_set1_ps(inv_scale);
        let offset_v = _mm256_set1_ps(offset);
        let mut dot0 = _mm256_setzero_ps();
        let mut dot1 = _mm256_setzero_ps();
        let mut norm0 = _mm256_setzero_ps();
        let mut norm1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let q_ptr = rotated_query.as_ptr();
        let c_ptr = code.as_ptr();

        while i + 16 <= len {
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i) as *const __m128i
            )));
            let dec0 = _mm256_fmadd_ps(c0, inv_scale_v, offset_v);
            let q0 = _mm256_loadu_ps(q_ptr.add(i));
            dot0 = _mm256_fmadd_ps(q0, dec0, dot0);
            norm0 = _mm256_fmadd_ps(dec0, dec0, norm0);

            let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                c_ptr.add(i + 8) as *const __m128i
            )));
            let dec1 = _mm256_fmadd_ps(c1, inv_scale_v, offset_v);
            let q1 = _mm256_loadu_ps(q_ptr.add(i + 8));
            dot1 = _mm256_fmadd_ps(q1, dec1, dot1);
            norm1 = _mm256_fmadd_ps(dec1, dec1, norm1);

            i += 16;
        }

        let mut dot = hsum256_ps(_mm256_add_ps(dot0, dot1));
        let mut v_norm_sq = hsum256_ps(_mm256_add_ps(norm0, norm1));

        while i < len {
            let dec = (*c_ptr.add(i) as f32) * inv_scale + offset;
            dot += *q_ptr.add(i) * dec;
            v_norm_sq += dec * dec;
            i += 1;
        }
        (dot, v_norm_sq)
    }
}

/// AVX2+FMA squared L2 distance in rotated space for 4-bit nibble-packed
/// BenoQuant codes (`nibble_bytes` packs two 4-bit codes per byte: low = even
/// dim, high = odd dim). Processes 16 dimensions (8 packed bytes) per iteration.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_sq_f32_u4_avx2(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    step: f32,
    base: f32,
) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = rotated_query
            .len()
            .min(nibble_bytes.len().saturating_mul(2));
        let step_v = _mm256_set1_ps(step);
        let base_v = _mm256_set1_ps(base);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();

        let q_ptr = rotated_query.as_ptr();
        let c_ptr = nibble_bytes.as_ptr();
        let mut byte_i = 0usize;
        let mut dim_i = 0usize;

        while dim_i + 16 <= n && byte_i + 8 <= nibble_bytes.len() {
            let packed = _mm_loadl_epi64(c_ptr.add(byte_i) as *const __m128i);
            let lo = _mm_and_si128(packed, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
            let interleaved = _mm_unpacklo_epi8(lo, hi);

            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved));
            let dec0 = _mm256_fmadd_ps(v0, step_v, base_v);
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(dim_i)), dec0);
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);

            let hi64 = _mm_srli_si128::<8>(interleaved);
            let v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi64));
            let dec1 = _mm256_fmadd_ps(v1, step_v, base_v);
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(dim_i + 8)), dec1);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);

            byte_i += 8;
            dim_i += 16;
        }

        let mut total = hsum256_ps(_mm256_add_ps(sum0, sum1));
        while dim_i < n && byte_i < nibble_bytes.len() {
            let b = *c_ptr.add(byte_i);
            let dec_low = ((b & 0x0F) as f32) * step + base;
            let diff_low = *q_ptr.add(dim_i) - dec_low;
            total += diff_low * diff_low;
            dim_i += 1;
            if dim_i < n {
                let dec_high = (((b >> 4) & 0x0F) as f32) * step + base;
                let diff_high = *q_ptr.add(dim_i) - dec_high;
                total += diff_high * diff_high;
                dim_i += 1;
            }
            byte_i += 1;
        }
        total
    }
}

/// AVX2+FMA dot product and decoded squared norm for 4-bit nibble-packed
/// BenoQuant codes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_norm_f32_u4_avx2(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    step: f32,
    base: f32,
) -> (f32, f32) {
    unsafe {
        use std::arch::x86_64::*;
        let n = rotated_query
            .len()
            .min(nibble_bytes.len().saturating_mul(2));
        let step_v = _mm256_set1_ps(step);
        let base_v = _mm256_set1_ps(base);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut dot0 = _mm256_setzero_ps();
        let mut dot1 = _mm256_setzero_ps();
        let mut norm0 = _mm256_setzero_ps();
        let mut norm1 = _mm256_setzero_ps();

        let q_ptr = rotated_query.as_ptr();
        let c_ptr = nibble_bytes.as_ptr();
        let mut byte_i = 0usize;
        let mut dim_i = 0usize;

        while dim_i + 16 <= n && byte_i + 8 <= nibble_bytes.len() {
            let packed = _mm_loadl_epi64(c_ptr.add(byte_i) as *const __m128i);
            let lo = _mm_and_si128(packed, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
            let interleaved = _mm_unpacklo_epi8(lo, hi);

            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved));
            let dec0 = _mm256_fmadd_ps(v0, step_v, base_v);
            let q0 = _mm256_loadu_ps(q_ptr.add(dim_i));
            dot0 = _mm256_fmadd_ps(q0, dec0, dot0);
            norm0 = _mm256_fmadd_ps(dec0, dec0, norm0);

            let hi64 = _mm_srli_si128::<8>(interleaved);
            let v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi64));
            let dec1 = _mm256_fmadd_ps(v1, step_v, base_v);
            let q1 = _mm256_loadu_ps(q_ptr.add(dim_i + 8));
            dot1 = _mm256_fmadd_ps(q1, dec1, dot1);
            norm1 = _mm256_fmadd_ps(dec1, dec1, norm1);

            byte_i += 8;
            dim_i += 16;
        }

        let mut dot = hsum256_ps(_mm256_add_ps(dot0, dot1));
        let mut v_norm_sq = hsum256_ps(_mm256_add_ps(norm0, norm1));
        while dim_i < n && byte_i < nibble_bytes.len() {
            let b = *c_ptr.add(byte_i);
            let dec_low = ((b & 0x0F) as f32) * step + base;
            dot += *q_ptr.add(dim_i) * dec_low;
            v_norm_sq += dec_low * dec_low;
            dim_i += 1;
            if dim_i < n {
                let dec_high = (((b >> 4) & 0x0F) as f32) * step + base;
                dot += *q_ptr.add(dim_i) * dec_high;
                v_norm_sq += dec_high * dec_high;
                dim_i += 1;
            }
            byte_i += 1;
        }
        (dot, v_norm_sq)
    }
}

/// Squared L2 in rotated space for 4-bit codes that index a fitted 16 level
/// codebook. `levels` must contain 16 ascending values.
#[inline]
fn l2_sq_f32_u4_levels_scalar(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    levels: &[f32],
    alpha: f32,
) -> f32 {
    let n = rotated_query.len().min(nibble_bytes.len() * 2);
    let mut sum = 0.0f32;
    let mut idx = 0usize;
    for &b in nibble_bytes {
        if idx >= n {
            break;
        }
        let d = rotated_query[idx] - levels[(b & 0x0F) as usize] * alpha;
        sum += d * d;
        idx += 1;
        if idx < n {
            let d = rotated_query[idx] - levels[((b >> 4) & 0x0F) as usize] * alpha;
            sum += d * d;
            idx += 1;
        }
    }
    sum
}

/// Dot product and decoded squared norm for 4-bit codes that index a fitted
/// 16 level codebook. The scalar cosine distance is invariant to the positive
/// renormalization scalar, so callers may pass 1.0 for `alpha`.
#[inline]
fn dot_norm_f32_u4_levels_scalar(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    levels: &[f32],
    alpha: f32,
) -> (f32, f32) {
    let n = rotated_query.len().min(nibble_bytes.len() * 2);
    let mut dot = 0.0f32;
    let mut norm = 0.0f32;
    let mut idx = 0usize;
    for &b in nibble_bytes {
        if idx >= n {
            break;
        }
        let dec = levels[(b & 0x0F) as usize] * alpha;
        dot += rotated_query[idx] * dec;
        norm += dec * dec;
        idx += 1;
        if idx < n {
            let dec = levels[((b >> 4) & 0x0F) as usize] * alpha;
            dot += rotated_query[idx] * dec;
            norm += dec * dec;
            idx += 1;
        }
    }
    (dot, norm)
}

/// Look up 16 float levels from 8 lane indices. AVX2 has no `vpermi2ps`, so
/// the two halves are permuted separately and blended on bit 3 of the index.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn permute16_ps(
    levels: &[f32],
    idx: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256 {
    unsafe {
        use std::arch::x86_64::*;
        let lo = _mm256_loadu_ps(levels.as_ptr());
        let hi = _mm256_loadu_ps(levels.as_ptr().add(8));
        let high_mask = _mm256_cmpgt_epi32(idx, _mm256_set1_epi32(7));
        let lane = _mm256_and_si256(idx, _mm256_set1_epi32(7));
        let a = _mm256_permutevar8x32_ps(lo, lane);
        let b = _mm256_permutevar8x32_ps(hi, lane);
        _mm256_blendv_ps(a, b, _mm256_castsi256_ps(high_mask))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_sq_f32_u4_levels_avx2(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    levels: &[f32],
    alpha: f32,
) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = rotated_query
            .len()
            .min(nibble_bytes.len().saturating_mul(2));
        let alpha_v = _mm256_set1_ps(alpha);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let q_ptr = rotated_query.as_ptr();
        let c_ptr = nibble_bytes.as_ptr();
        let mut byte_i = 0usize;
        let mut dim_i = 0usize;

        while dim_i + 16 <= n && byte_i + 8 <= nibble_bytes.len() {
            let packed = _mm_loadl_epi64(c_ptr.add(byte_i) as *const __m128i);
            let lo = _mm_and_si128(packed, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
            let interleaved = _mm_unpacklo_epi8(lo, hi);

            let idx0 = _mm256_cvtepu8_epi32(interleaved);
            let dec0 = _mm256_mul_ps(permute16_ps(levels, idx0), alpha_v);
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(dim_i)), dec0);
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);

            let hi64 = _mm_srli_si128::<8>(interleaved);
            let idx1 = _mm256_cvtepu8_epi32(hi64);
            let dec1 = _mm256_mul_ps(permute16_ps(levels, idx1), alpha_v);
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(dim_i + 8)), dec1);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);

            byte_i += 8;
            dim_i += 16;
        }

        let mut total = hsum256_ps(_mm256_add_ps(sum0, sum1));
        while dim_i < n && byte_i < nibble_bytes.len() {
            let b = *c_ptr.add(byte_i);
            let dec_low = levels[(b & 0x0F) as usize] * alpha;
            let diff_low = *q_ptr.add(dim_i) - dec_low;
            total += diff_low * diff_low;
            dim_i += 1;
            if dim_i < n {
                let dec_high = levels[((b >> 4) & 0x0F) as usize] * alpha;
                let diff_high = *q_ptr.add(dim_i) - dec_high;
                total += diff_high * diff_high;
                dim_i += 1;
            }
            byte_i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_norm_f32_u4_levels_avx2(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    levels: &[f32],
    alpha: f32,
) -> (f32, f32) {
    unsafe {
        use std::arch::x86_64::*;
        let n = rotated_query
            .len()
            .min(nibble_bytes.len().saturating_mul(2));
        let alpha_v = _mm256_set1_ps(alpha);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut dot0 = _mm256_setzero_ps();
        let mut dot1 = _mm256_setzero_ps();
        let mut norm0 = _mm256_setzero_ps();
        let mut norm1 = _mm256_setzero_ps();
        let q_ptr = rotated_query.as_ptr();
        let c_ptr = nibble_bytes.as_ptr();
        let mut byte_i = 0usize;
        let mut dim_i = 0usize;

        while dim_i + 16 <= n && byte_i + 8 <= nibble_bytes.len() {
            let packed = _mm_loadl_epi64(c_ptr.add(byte_i) as *const __m128i);
            let lo = _mm_and_si128(packed, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
            let interleaved = _mm_unpacklo_epi8(lo, hi);

            let dec0 = _mm256_mul_ps(
                permute16_ps(levels, _mm256_cvtepu8_epi32(interleaved)),
                alpha_v,
            );
            let q0 = _mm256_loadu_ps(q_ptr.add(dim_i));
            dot0 = _mm256_fmadd_ps(q0, dec0, dot0);
            norm0 = _mm256_fmadd_ps(dec0, dec0, norm0);

            let hi64 = _mm_srli_si128::<8>(interleaved);
            let dec1 = _mm256_mul_ps(permute16_ps(levels, _mm256_cvtepu8_epi32(hi64)), alpha_v);
            let q1 = _mm256_loadu_ps(q_ptr.add(dim_i + 8));
            dot1 = _mm256_fmadd_ps(q1, dec1, dot1);
            norm1 = _mm256_fmadd_ps(dec1, dec1, norm1);

            byte_i += 8;
            dim_i += 16;
        }

        let mut dot = hsum256_ps(_mm256_add_ps(dot0, dot1));
        let mut norm = hsum256_ps(_mm256_add_ps(norm0, norm1));
        while dim_i < n && byte_i < nibble_bytes.len() {
            let b = *c_ptr.add(byte_i);
            let dec_low = levels[(b & 0x0F) as usize] * alpha;
            dot += *q_ptr.add(dim_i) * dec_low;
            norm += dec_low * dec_low;
            dim_i += 1;
            if dim_i < n {
                let dec_high = levels[((b >> 4) & 0x0F) as usize] * alpha;
                dot += *q_ptr.add(dim_i) * dec_high;
                norm += dec_high * dec_high;
                dim_i += 1;
            }
            byte_i += 1;
        }
        (dot, norm)
    }
}

/// Squared L2 for calibrated 4-bit codes: the decoded value is
/// `alpha * (levels[code] * scale[i] + shift[i])`.
#[inline]
fn l2_sq_f32_u4_calibrated_scalar(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    levels: &[f32],
    alpha: f32,
    shift: &[f32],
    scale: &[f32],
) -> f32 {
    let n = rotated_query.len().min(nibble_bytes.len() * 2);
    let mut sum = 0.0f32;
    let mut idx = 0usize;
    for &b in nibble_bytes {
        if idx >= n {
            break;
        }
        let dec = alpha * (levels[(b & 0x0F) as usize] * scale[idx] + shift[idx]);
        let d = rotated_query[idx] - dec;
        sum += d * d;
        idx += 1;
        if idx < n {
            let dec = alpha * (levels[((b >> 4) & 0x0F) as usize] * scale[idx] + shift[idx]);
            let d = rotated_query[idx] - dec;
            sum += d * d;
            idx += 1;
        }
    }
    sum
}

/// Dot product and decoded squared norm for calibrated 4-bit codes.
#[inline]
fn dot_norm_f32_u4_calibrated_scalar(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    levels: &[f32],
    alpha: f32,
    shift: &[f32],
    scale: &[f32],
) -> (f32, f32) {
    let n = rotated_query.len().min(nibble_bytes.len() * 2);
    let mut dot = 0.0f32;
    let mut norm = 0.0f32;
    let mut idx = 0usize;
    for &b in nibble_bytes {
        if idx >= n {
            break;
        }
        let dec = alpha * (levels[(b & 0x0F) as usize] * scale[idx] + shift[idx]);
        dot += rotated_query[idx] * dec;
        norm += dec * dec;
        idx += 1;
        if idx < n {
            let dec = alpha * (levels[((b >> 4) & 0x0F) as usize] * scale[idx] + shift[idx]);
            dot += rotated_query[idx] * dec;
            norm += dec * dec;
            idx += 1;
        }
    }
    (dot, norm)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0b01_00_11_10>(s4));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b00_00_00_01>(s2));
    _mm_cvtsi128_si32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi64(v: std::arch::x86_64::__m256i) -> u64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s2 = _mm_add_epi64(lo, hi);
    let s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
    _mm_cvtsi128_si64(s1) as u64
}

/// Two-stage AVX-512 (`bw` + `vnni`) FastScan for uncalibrated 16-level TQ4 L2
/// (AWS EC2 `c7i`/`m7i`/`r7i` Sapphire Rapids, `c7a`/`m7a`/`r7a` Zen 4, `c8a` Zen 5).
/// Processes 128 dimensions (64 packed bytes) per iteration using
/// `_mm512_shuffle_epi8` + `_mm512_dpbusd_epi32` (1 op instead of 3).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_levels_fastscan_avx512<F>(
    fast: &FastScanU4Prepared,
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    dim: usize,
    levels: &[f32],
    q_norm_sq: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let packed_len = fast.packed_len;
        let num_vecs = codes.len() / code_len;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let full64 = (packed_len / 64) * 64;

        let l_lut =
            _mm512_broadcast_i32x4(_mm_loadu_si128(fast.levels_u8.as_ptr() as *const __m128i));
        let l2_lut =
            _mm512_broadcast_i32x4(_mm_loadu_si128(fast.levels_sq_u8.as_ptr() as *const __m128i));
        let mask_0f = _mm512_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();

        let qe_ptr = fast.qe_i8.as_ptr() as *const __m512i;
        let qo_ptr = fast.qo_i8.as_ptr() as *const __m512i;
        let dot_scale = fast.qs_step * fast.l_step;
        let const_l2_min = (n as f32) * fast.l2_min;
        let base_ptr = codes.as_ptr();

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        // 4-candidate batched loop: 32 ZMM registers keep `qe`/`qo` and all 8
        // accumulators resident without spilling.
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
            let c0 = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1 = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2 = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3 = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);
            let (nb0, a0) = split_u4_code(c0, packed_len, dim);
            let (nb1, a1) = split_u4_code(c1, packed_len, dim);
            let (nb2, a2) = split_u4_code(c2, packed_len, dim);
            let (nb3, a3) = split_u4_code(c3, packed_len, dim);
            let p0 = nb0.as_ptr();
            let p1 = nb1.as_ptr();
            let p2 = nb2.as_ptr();
            let p3 = nb3.as_ptr();

            let mut dot0 = _mm512_setzero_si512();
            let mut dot1 = _mm512_setzero_si512();
            let mut dot2 = _mm512_setzero_si512();
            let mut dot3 = _mm512_setzero_si512();
            let mut norm0 = _mm512_setzero_si512();
            let mut norm1 = _mm512_setzero_si512();
            let mut norm2 = _mm512_setzero_si512();
            let mut norm3 = _mm512_setzero_si512();
            let mut b = 0usize;
            while b < full64 {
                let idx = b / 64;
                let qe = _mm512_loadu_si512(qe_ptr.add(idx));
                let qo = _mm512_loadu_si512(qo_ptr.add(idx));

                macro_rules! accum_512_levels {
                    ($p:expr, $dot:expr, $norm:expr) => {{
                        let pk = _mm512_loadu_si512($p.add(b) as *const __m512i);
                        let lo = _mm512_and_si512(pk, mask_0f);
                        let hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
                        $dot = _mm512_dpbusd_epi32($dot, _mm512_shuffle_epi8(l_lut, lo), qe);
                        $dot = _mm512_dpbusd_epi32($dot, _mm512_shuffle_epi8(l_lut, hi), qo);
                        $norm = _mm512_add_epi64(
                            $norm,
                            _mm512_sad_epu8(_mm512_shuffle_epi8(l2_lut, lo), zero),
                        );
                        $norm = _mm512_add_epi64(
                            $norm,
                            _mm512_sad_epu8(_mm512_shuffle_epi8(l2_lut, hi), zero),
                        );
                    }};
                }
                accum_512_levels!(p0, dot0, norm0);
                accum_512_levels!(p1, dot1, norm1);
                accum_512_levels!(p2, dot2, norm2);
                accum_512_levels!(p3, dot3, norm3);
                b += 64;
            }

            let mut int_dots = [
                _mm512_reduce_add_epi32(dot0),
                _mm512_reduce_add_epi32(dot1),
                _mm512_reduce_add_epi32(dot2),
                _mm512_reduce_add_epi32(dot3),
            ];
            let mut int_norms = [
                _mm512_reduce_add_epi64(norm0) as u64,
                _mm512_reduce_add_epi64(norm1) as u64,
                _mm512_reduce_add_epi64(norm2) as u64,
                _mm512_reduce_add_epi64(norm3) as u64,
            ];
            let ptrs = [p0, p1, p2, p3];
            while b < packed_len {
                let qev = *fast.qe_i8.get_unchecked(b) as i32;
                let qov = *fast.qo_i8.get_unchecked(b) as i32;
                let has_hi = (b << 1) + 1 < n;
                for lane in 0..4 {
                    let byte = *ptrs[lane].add(b);
                    let lo_n = (byte & 0x0F) as usize;
                    int_dots[lane] += (*fast.levels_u8.get_unchecked(lo_n) as i32) * qev;
                    int_norms[lane] += *fast.levels_sq_u8.get_unchecked(lo_n) as u64;
                    if has_hi {
                        let hi_n = ((byte >> 4) & 0x0F) as usize;
                        int_dots[lane] += (*fast.levels_u8.get_unchecked(hi_n) as i32) * qov;
                        int_norms[lane] += *fast.levels_sq_u8.get_unchecked(hi_n) as u64;
                    }
                }
                b += 1;
            }

            let nbs = [nb0, nb1, nb2, nb3];
            let alphas = [a0, a1, a2, a3];
            for lane in 0..4 {
                let alpha = alphas[lane];
                let dot = (int_dots[lane] as f32) * dot_scale + fast.qs_l_min_sum;
                let norm_sq = (int_norms[lane] as f32) * fast.l2_step + const_l2_min;
                let approx_sq = q_norm_sq - 2.0 * alpha * dot + alpha * alpha * norm_sq;
                if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                    let raw_sq = l2_sq_f32_u4_levels_avx2(rotated_query, nbs[lane], levels, alpha);
                    if raw_sq <= raw_sq_threshold {
                        let dist = (raw_sq * inv_n).max(0.0).sqrt();
                        if dist.is_finite() && dist < threshold {
                            threshold = on_hit(local_id + lane, dist);
                            raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                        }
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            if local_id + 8 < num_vecs {
                _mm_prefetch(
                    base_ptr.add((local_id + 8) * code_len) as *const i8,
                    _MM_HINT_T0,
                );
            }
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let p_ptr = nibble_bytes.as_ptr();

            let mut dot_acc = _mm512_setzero_si512();
            let mut norm_acc = _mm512_setzero_si512();
            let mut b = 0usize;
            while b < full64 {
                let idx = b / 64;
                let pk = _mm512_loadu_si512(p_ptr.add(b) as *const __m512i);
                let lo = _mm512_and_si512(pk, mask_0f);
                let hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
                let vl = _mm512_shuffle_epi8(l_lut, lo);
                let vh = _mm512_shuffle_epi8(l_lut, hi);
                dot_acc = _mm512_dpbusd_epi32(dot_acc, vl, _mm512_loadu_si512(qe_ptr.add(idx)));
                dot_acc = _mm512_dpbusd_epi32(dot_acc, vh, _mm512_loadu_si512(qo_ptr.add(idx)));
                norm_acc = _mm512_add_epi64(
                    norm_acc,
                    _mm512_sad_epu8(_mm512_shuffle_epi8(l2_lut, lo), zero),
                );
                norm_acc = _mm512_add_epi64(
                    norm_acc,
                    _mm512_sad_epu8(_mm512_shuffle_epi8(l2_lut, hi), zero),
                );
                b += 64;
            }

            let mut int_dot = _mm512_reduce_add_epi32(dot_acc);
            let mut int_norm = _mm512_reduce_add_epi64(norm_acc) as u64;
            while b < packed_len {
                let byte = *p_ptr.add(b);
                let lo_n = (byte & 0x0F) as usize;
                int_dot += (*fast.levels_u8.get_unchecked(lo_n) as i32)
                    * (*fast.qe_i8.get_unchecked(b) as i32);
                int_norm += *fast.levels_sq_u8.get_unchecked(lo_n) as u64;
                if (b << 1) + 1 < n {
                    let hi_n = ((byte >> 4) & 0x0F) as usize;
                    int_dot += (*fast.levels_u8.get_unchecked(hi_n) as i32)
                        * (*fast.qo_i8.get_unchecked(b) as i32);
                    int_norm += *fast.levels_sq_u8.get_unchecked(hi_n) as u64;
                }
                b += 1;
            }

            let dot = (int_dot as f32) * dot_scale + fast.qs_l_min_sum;
            let norm_sq = (int_norm as f32) * fast.l2_step + const_l2_min;
            let approx_sq = q_norm_sq - 2.0 * alpha * dot + alpha * alpha * norm_sq;
            if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                let raw_sq = l2_sq_f32_u4_levels_avx2(rotated_query, nibble_bytes, levels, alpha);
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 1;
        }
    }
}

/// Two-stage AVX-512 (`bw` + `vnni`) FastScan for calibrated 16-level TQ4 L2.
/// Processes 128 dimensions (64 packed bytes) per iteration using
/// `_mm512_shuffle_epi8` + `_mm512_dpbusd_epi32` for all three terms.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_calibrated_fastscan_avx512<F>(
    fast: &FastScanU4Prepared,
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    dim: usize,
    levels: &[f32],
    shift: &[f32],
    scale: &[f32],
    q_norm_sq: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let packed_len = fast.packed_len;
        let num_vecs = codes.len() / code_len;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let full64 = (packed_len / 64) * 64;

        let l_lut =
            _mm512_broadcast_i32x4(_mm_loadu_si128(fast.levels_u8.as_ptr() as *const __m128i));
        let l2_lut =
            _mm512_broadcast_i32x4(_mm_loadu_si128(fast.levels_sq_u8.as_ptr() as *const __m128i));
        let mask_0f = _mm512_set1_epi8(0x0F);

        let qe_ptr = fast.qe_i8.as_ptr() as *const __m512i;
        let qo_ptr = fast.qo_i8.as_ptr() as *const __m512i;
        let s2e_ptr = fast.s2e_u8.as_ptr() as *const __m512i;
        let s2o_ptr = fast.s2o_u8.as_ptr() as *const __m512i;
        let sbe_ptr = fast.sbe_i8.as_ptr() as *const __m512i;
        let sbo_ptr = fast.sbo_i8.as_ptr() as *const __m512i;

        let dot_scale = fast.qs_step * fast.l_step;
        let s2_scale = fast.s2_step * fast.l2_step;
        let sb_scale = fast.sb_step * fast.l_step;
        let quad_const = fast.s2_l2_min_sum + fast.sb_l_min_sum + fast.const_b2;
        let lin_const = fast.qs_l_min_sum + fast.const_qb;
        let base_ptr = codes.as_ptr();

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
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
            let c0 = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1 = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2 = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3 = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);
            let (nb0, a0) = split_u4_code(c0, packed_len, dim);
            let (nb1, a1) = split_u4_code(c1, packed_len, dim);
            let (nb2, a2) = split_u4_code(c2, packed_len, dim);
            let (nb3, a3) = split_u4_code(c3, packed_len, dim);
            let p0 = nb0.as_ptr();
            let p1 = nb1.as_ptr();
            let p2 = nb2.as_ptr();
            let p3 = nb3.as_ptr();

            let mut dot0 = _mm512_setzero_si512();
            let mut dot1 = _mm512_setzero_si512();
            let mut dot2 = _mm512_setzero_si512();
            let mut dot3 = _mm512_setzero_si512();
            let mut s20 = _mm512_setzero_si512();
            let mut s21 = _mm512_setzero_si512();
            let mut s22 = _mm512_setzero_si512();
            let mut s23 = _mm512_setzero_si512();
            let mut sb0 = _mm512_setzero_si512();
            let mut sb1 = _mm512_setzero_si512();
            let mut sb2 = _mm512_setzero_si512();
            let mut sb3 = _mm512_setzero_si512();
            let mut b = 0usize;
            while b < full64 {
                let idx = b / 64;
                let qe = _mm512_loadu_si512(qe_ptr.add(idx));
                let qo = _mm512_loadu_si512(qo_ptr.add(idx));
                let s2e = _mm512_loadu_si512(s2e_ptr.add(idx));
                let s2o = _mm512_loadu_si512(s2o_ptr.add(idx));
                let sbe = _mm512_loadu_si512(sbe_ptr.add(idx));
                let sbo = _mm512_loadu_si512(sbo_ptr.add(idx));

                macro_rules! accum_512_cal {
                    ($p:expr, $dot:expr, $s2:expr, $sb:expr) => {{
                        let pk = _mm512_loadu_si512($p.add(b) as *const __m512i);
                        let lo = _mm512_and_si512(pk, mask_0f);
                        let hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
                        let vl = _mm512_shuffle_epi8(l_lut, lo);
                        let vh = _mm512_shuffle_epi8(l_lut, hi);
                        let vl2 = _mm512_shuffle_epi8(l2_lut, lo);
                        let vh2 = _mm512_shuffle_epi8(l2_lut, hi);
                        $dot = _mm512_dpbusd_epi32($dot, vl, qe);
                        $dot = _mm512_dpbusd_epi32($dot, vh, qo);
                        $s2 = _mm512_dpbusd_epi32($s2, vl2, s2e);
                        $s2 = _mm512_dpbusd_epi32($s2, vh2, s2o);
                        $sb = _mm512_dpbusd_epi32($sb, vl, sbe);
                        $sb = _mm512_dpbusd_epi32($sb, vh, sbo);
                    }};
                }
                accum_512_cal!(p0, dot0, s20, sb0);
                accum_512_cal!(p1, dot1, s21, sb1);
                accum_512_cal!(p2, dot2, s22, sb2);
                accum_512_cal!(p3, dot3, s23, sb3);
                b += 64;
            }

            let mut int_dots = [
                _mm512_reduce_add_epi32(dot0),
                _mm512_reduce_add_epi32(dot1),
                _mm512_reduce_add_epi32(dot2),
                _mm512_reduce_add_epi32(dot3),
            ];
            let mut int_s2s = [
                _mm512_reduce_add_epi32(s20),
                _mm512_reduce_add_epi32(s21),
                _mm512_reduce_add_epi32(s22),
                _mm512_reduce_add_epi32(s23),
            ];
            let mut int_sbs = [
                _mm512_reduce_add_epi32(sb0),
                _mm512_reduce_add_epi32(sb1),
                _mm512_reduce_add_epi32(sb2),
                _mm512_reduce_add_epi32(sb3),
            ];
            let ptrs = [p0, p1, p2, p3];
            while b < packed_len {
                let qev = *fast.qe_i8.get_unchecked(b) as i32;
                let s2ev = *fast.s2e_u8.get_unchecked(b) as i32;
                let sbev = *fast.sbe_i8.get_unchecked(b) as i32;
                let has_hi = (b << 1) + 1 < n;
                let qov = if has_hi {
                    *fast.qo_i8.get_unchecked(b) as i32
                } else {
                    0
                };
                let s2ov = if has_hi {
                    *fast.s2o_u8.get_unchecked(b) as i32
                } else {
                    0
                };
                let sbov = if has_hi {
                    *fast.sbo_i8.get_unchecked(b) as i32
                } else {
                    0
                };
                for lane in 0..4 {
                    let byte = *ptrs[lane].add(b);
                    let lo_n = (byte & 0x0F) as usize;
                    let lv_l = *fast.levels_u8.get_unchecked(lo_n) as i32;
                    let lv2_l = *fast.levels_sq_u8.get_unchecked(lo_n) as i32;
                    int_dots[lane] += lv_l * qev;
                    int_s2s[lane] += lv2_l * s2ev;
                    int_sbs[lane] += lv_l * sbev;
                    if has_hi {
                        let hi_n = ((byte >> 4) & 0x0F) as usize;
                        let lv_h = *fast.levels_u8.get_unchecked(hi_n) as i32;
                        let lv2_h = *fast.levels_sq_u8.get_unchecked(hi_n) as i32;
                        int_dots[lane] += lv_h * qov;
                        int_s2s[lane] += lv2_h * s2ov;
                        int_sbs[lane] += lv_h * sbov;
                    }
                }
                b += 1;
            }

            let nbs = [nb0, nb1, nb2, nb3];
            let alphas = [a0, a1, a2, a3];
            for lane in 0..4 {
                let alpha = alphas[lane];
                let lin = (int_dots[lane] as f32) * dot_scale + lin_const;
                let quad = (int_s2s[lane] as f32) * s2_scale
                    + (int_sbs[lane] as f32) * sb_scale
                    + quad_const;
                let approx_sq = q_norm_sq - 2.0 * alpha * lin + alpha * alpha * quad;
                if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                    let raw_sq = l2_sq_f32_u4_calibrated_avx2(
                        rotated_query,
                        nbs[lane],
                        levels,
                        alpha,
                        shift,
                        scale,
                    );
                    if raw_sq <= raw_sq_threshold {
                        let dist = (raw_sq * inv_n).max(0.0).sqrt();
                        if dist.is_finite() && dist < threshold {
                            threshold = on_hit(local_id + lane, dist);
                            raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                        }
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            if local_id + 8 < num_vecs {
                _mm_prefetch(
                    base_ptr.add((local_id + 8) * code_len) as *const i8,
                    _MM_HINT_T0,
                );
            }
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let p_ptr = nibble_bytes.as_ptr();

            let mut dot_acc = _mm512_setzero_si512();
            let mut s2_acc = _mm512_setzero_si512();
            let mut sb_acc = _mm512_setzero_si512();
            let mut b = 0usize;
            while b < full64 {
                let idx = b / 64;
                let pk = _mm512_loadu_si512(p_ptr.add(b) as *const __m512i);
                let lo = _mm512_and_si512(pk, mask_0f);
                let hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
                let vl = _mm512_shuffle_epi8(l_lut, lo);
                let vh = _mm512_shuffle_epi8(l_lut, hi);
                let vl2 = _mm512_shuffle_epi8(l2_lut, lo);
                let vh2 = _mm512_shuffle_epi8(l2_lut, hi);

                dot_acc = _mm512_dpbusd_epi32(dot_acc, vl, _mm512_loadu_si512(qe_ptr.add(idx)));
                dot_acc = _mm512_dpbusd_epi32(dot_acc, vh, _mm512_loadu_si512(qo_ptr.add(idx)));
                s2_acc = _mm512_dpbusd_epi32(s2_acc, vl2, _mm512_loadu_si512(s2e_ptr.add(idx)));
                s2_acc = _mm512_dpbusd_epi32(s2_acc, vh2, _mm512_loadu_si512(s2o_ptr.add(idx)));
                sb_acc = _mm512_dpbusd_epi32(sb_acc, vl, _mm512_loadu_si512(sbe_ptr.add(idx)));
                sb_acc = _mm512_dpbusd_epi32(sb_acc, vh, _mm512_loadu_si512(sbo_ptr.add(idx)));
                b += 64;
            }

            let mut int_dot = _mm512_reduce_add_epi32(dot_acc);
            let mut int_s2 = _mm512_reduce_add_epi32(s2_acc);
            let mut int_sb = _mm512_reduce_add_epi32(sb_acc);
            while b < packed_len {
                let byte = *p_ptr.add(b);
                let lo_n = (byte & 0x0F) as usize;
                let lv_l = *fast.levels_u8.get_unchecked(lo_n) as i32;
                let lv2_l = *fast.levels_sq_u8.get_unchecked(lo_n) as i32;
                int_dot += lv_l * (*fast.qe_i8.get_unchecked(b) as i32);
                int_s2 += lv2_l * (*fast.s2e_u8.get_unchecked(b) as i32);
                int_sb += lv_l * (*fast.sbe_i8.get_unchecked(b) as i32);
                if (b << 1) + 1 < n {
                    let hi_n = ((byte >> 4) & 0x0F) as usize;
                    let lv_h = *fast.levels_u8.get_unchecked(hi_n) as i32;
                    let lv2_h = *fast.levels_sq_u8.get_unchecked(hi_n) as i32;
                    int_dot += lv_h * (*fast.qo_i8.get_unchecked(b) as i32);
                    int_s2 += lv2_h * (*fast.s2o_u8.get_unchecked(b) as i32);
                    int_sb += lv_h * (*fast.sbo_i8.get_unchecked(b) as i32);
                }
                b += 1;
            }

            let lin = (int_dot as f32) * dot_scale + lin_const;
            let quad = (int_s2 as f32) * s2_scale + (int_sb as f32) * sb_scale + quad_const;
            let approx_sq = q_norm_sq - 2.0 * alpha * lin + alpha * alpha * quad;
            if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                let raw_sq = l2_sq_f32_u4_calibrated_avx2(
                    rotated_query,
                    nibble_bytes,
                    levels,
                    alpha,
                    shift,
                    scale,
                );
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 1;
        }
    }
}

/// Two-stage AVX2 `pshufb` + `maddubs` FastScan for uncalibrated 16-level TQ4 L2.
/// Scores 64 dimensions per iteration purely in integer SIMD over the existing
/// nibble-packed `.codes` blob; verifies any candidate beating the rigorous
/// worst-case error bound with exact `l2_sq_f32_u4_levels_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_levels_fastscan_avx2<F>(
    fast: &FastScanU4Prepared,
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    dim: usize,
    levels: &[f32],
    q_norm_sq: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let packed_len = fast.packed_len;
        let num_vecs = codes.len() / code_len;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let full_chunks = packed_len / 32;
        let full_bytes = full_chunks * 32;

        let l_lut128 = _mm_loadu_si128(fast.levels_u8.as_ptr() as *const __m128i);
        let l_lut = _mm256_broadcastsi128_si256(l_lut128);
        let l2_lut128 = _mm_loadu_si128(fast.levels_sq_u8.as_ptr() as *const __m128i);
        let l2_lut = _mm256_broadcastsi128_si256(l2_lut128);
        let mask_0f = _mm256_set1_epi8(0x0F);
        let ones_i16 = _mm256_set1_epi16(1);
        let zero = _mm256_setzero_si256();

        let qe_ptr = fast.qe_i8.as_ptr() as *const __m256i;
        let qo_ptr = fast.qo_i8.as_ptr() as *const __m256i;
        let dot_scale = fast.qs_step * fast.l_step;
        let const_l2_min = (n as f32) * fast.l2_min;
        let base_ptr = codes.as_ptr();

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        // 2-candidate batched loop: keeps all 4 accumulators + 5 constants
        // resident in 16 YMM registers with zero spills and halves `qe`/`qo` loads.
        while local_id + 2 <= num_vecs {
            if local_id + 10 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
            }
            let c0 = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1 = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let (nb0, a0) = split_u4_code(c0, packed_len, dim);
            let (nb1, a1) = split_u4_code(c1, packed_len, dim);
            let p0 = nb0.as_ptr();
            let p1 = nb1.as_ptr();

            let mut dot0 = _mm256_setzero_si256();
            let mut dot1 = _mm256_setzero_si256();
            let mut norm0 = _mm256_setzero_si256();
            let mut norm1 = _mm256_setzero_si256();
            let mut b = 0usize;
            while b < full_bytes {
                let idx = b / 32;
                let qe = _mm256_loadu_si256(qe_ptr.add(idx));
                let qo = _mm256_loadu_si256(qo_ptr.add(idx));

                let pk0 = _mm256_loadu_si256(p0.add(b) as *const __m256i);
                let lo0 = _mm256_and_si256(pk0, mask_0f);
                let hi0 = _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask_0f);
                let dl0 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(l_lut, lo0), qe);
                let dh0 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(l_lut, hi0), qo);
                dot0 = _mm256_add_epi32(dot0, _mm256_madd_epi16(dl0, ones_i16));
                dot0 = _mm256_add_epi32(dot0, _mm256_madd_epi16(dh0, ones_i16));
                norm0 = _mm256_add_epi64(
                    norm0,
                    _mm256_sad_epu8(_mm256_shuffle_epi8(l2_lut, lo0), zero),
                );
                norm0 = _mm256_add_epi64(
                    norm0,
                    _mm256_sad_epu8(_mm256_shuffle_epi8(l2_lut, hi0), zero),
                );

                let pk1 = _mm256_loadu_si256(p1.add(b) as *const __m256i);
                let lo1 = _mm256_and_si256(pk1, mask_0f);
                let hi1 = _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask_0f);
                let dl1 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(l_lut, lo1), qe);
                let dh1 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(l_lut, hi1), qo);
                dot1 = _mm256_add_epi32(dot1, _mm256_madd_epi16(dl1, ones_i16));
                dot1 = _mm256_add_epi32(dot1, _mm256_madd_epi16(dh1, ones_i16));
                norm1 = _mm256_add_epi64(
                    norm1,
                    _mm256_sad_epu8(_mm256_shuffle_epi8(l2_lut, lo1), zero),
                );
                norm1 = _mm256_add_epi64(
                    norm1,
                    _mm256_sad_epu8(_mm256_shuffle_epi8(l2_lut, hi1), zero),
                );
                b += 32;
            }

            let mut int_dots = [hsum256_epi32(dot0), hsum256_epi32(dot1)];
            let mut int_norms = [hsum256_epi64(norm0), hsum256_epi64(norm1)];
            let ptrs = [p0, p1];
            while b < packed_len {
                let qev = *fast.qe_i8.get_unchecked(b) as i32;
                let qov = *fast.qo_i8.get_unchecked(b) as i32;
                let has_hi = (b << 1) + 1 < n;
                for lane in 0..2 {
                    let byte = *ptrs[lane].add(b);
                    let lo_n = (byte & 0x0F) as usize;
                    int_dots[lane] += (*fast.levels_u8.get_unchecked(lo_n) as i32) * qev;
                    int_norms[lane] += *fast.levels_sq_u8.get_unchecked(lo_n) as u64;
                    if has_hi {
                        let hi_n = ((byte >> 4) & 0x0F) as usize;
                        int_dots[lane] += (*fast.levels_u8.get_unchecked(hi_n) as i32) * qov;
                        int_norms[lane] += *fast.levels_sq_u8.get_unchecked(hi_n) as u64;
                    }
                }
                b += 1;
            }

            let nbs = [nb0, nb1];
            let alphas = [a0, a1];
            for lane in 0..2 {
                let alpha = alphas[lane];
                let dot = (int_dots[lane] as f32) * dot_scale + fast.qs_l_min_sum;
                let norm_sq = (int_norms[lane] as f32) * fast.l2_step + const_l2_min;
                let approx_sq = q_norm_sq - 2.0 * alpha * dot + alpha * alpha * norm_sq;
                if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                    let raw_sq = l2_sq_f32_u4_levels_avx2(rotated_query, nbs[lane], levels, alpha);
                    if raw_sq <= raw_sq_threshold {
                        let dist = (raw_sq * inv_n).max(0.0).sqrt();
                        if dist.is_finite() && dist < threshold {
                            threshold = on_hit(local_id + lane, dist);
                            raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                        }
                    }
                }
            }
            local_id += 2;
        }

        while local_id < num_vecs {
            if local_id + 8 < num_vecs {
                _mm_prefetch(
                    base_ptr.add((local_id + 8) * code_len) as *const i8,
                    _MM_HINT_T0,
                );
            }
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let p_ptr = nibble_bytes.as_ptr();

            let mut dot_acc = _mm256_setzero_si256();
            let mut norm_acc = _mm256_setzero_si256();
            let mut b = 0usize;
            while b < full_bytes {
                let pk = _mm256_loadu_si256(p_ptr.add(b) as *const __m256i);
                let lo = _mm256_and_si256(pk, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask_0f);
                let vl = _mm256_shuffle_epi8(l_lut, lo);
                let vh = _mm256_shuffle_epi8(l_lut, hi);
                let qe = _mm256_loadu_si256(qe_ptr.add(b / 32));
                let qo = _mm256_loadu_si256(qo_ptr.add(b / 32));
                let dl = _mm256_maddubs_epi16(vl, qe);
                let dh = _mm256_maddubs_epi16(vh, qo);
                dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(dl, ones_i16));
                dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(dh, ones_i16));
                norm_acc = _mm256_add_epi64(
                    norm_acc,
                    _mm256_sad_epu8(_mm256_shuffle_epi8(l2_lut, lo), zero),
                );
                norm_acc = _mm256_add_epi64(
                    norm_acc,
                    _mm256_sad_epu8(_mm256_shuffle_epi8(l2_lut, hi), zero),
                );
                b += 32;
            }

            let mut int_dot = hsum256_epi32(dot_acc);
            let mut int_norm = hsum256_epi64(norm_acc);
            while b < packed_len {
                let byte = *p_ptr.add(b);
                let lo_n = (byte & 0x0F) as usize;
                int_dot += (*fast.levels_u8.get_unchecked(lo_n) as i32)
                    * (*fast.qe_i8.get_unchecked(b) as i32);
                int_norm += *fast.levels_sq_u8.get_unchecked(lo_n) as u64;
                if (b << 1) + 1 < n {
                    let hi_n = ((byte >> 4) & 0x0F) as usize;
                    int_dot += (*fast.levels_u8.get_unchecked(hi_n) as i32)
                        * (*fast.qo_i8.get_unchecked(b) as i32);
                    int_norm += *fast.levels_sq_u8.get_unchecked(hi_n) as u64;
                }
                b += 1;
            }

            let dot = (int_dot as f32) * dot_scale + fast.qs_l_min_sum;
            let norm_sq = (int_norm as f32) * fast.l2_step + const_l2_min;
            let approx_sq = q_norm_sq - 2.0 * alpha * dot + alpha * alpha * norm_sq;
            if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                let raw_sq = l2_sq_f32_u4_levels_avx2(rotated_query, nibble_bytes, levels, alpha);
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 1;
        }
    }
}

/// Two-stage AVX2 `pshufb` + `maddubs` FastScan for calibrated 16-level TQ4 L2.
/// Processes 64 dimensions per iteration using only 1 B/coord packed codes and
/// tiny L1-resident integer arrays (`qe/qo`, `s2e/s2o`, `sbe/sbo`), verifying
/// only candidates that pass the rigorous error bound with exact `f32` TQ4.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_calibrated_fastscan_avx2<F>(
    fast: &FastScanU4Prepared,
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    dim: usize,
    levels: &[f32],
    shift: &[f32],
    scale: &[f32],
    q_norm_sq: f32,
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let packed_len = fast.packed_len;
        let num_vecs = codes.len() / code_len;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let full_bytes = (packed_len / 32) * 32;

        let l_lut =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(fast.levels_u8.as_ptr() as *const __m128i));
        let l2_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            fast.levels_sq_u8.as_ptr() as *const __m128i
        ));
        let mask_0f = _mm256_set1_epi8(0x0F);
        let ones_i16 = _mm256_set1_epi16(1);

        let qe_ptr = fast.qe_i8.as_ptr() as *const __m256i;
        let qo_ptr = fast.qo_i8.as_ptr() as *const __m256i;
        let s2e_ptr = fast.s2e_u8.as_ptr() as *const __m256i;
        let s2o_ptr = fast.s2o_u8.as_ptr() as *const __m256i;
        let sbe_ptr = fast.sbe_i8.as_ptr() as *const __m256i;
        let sbo_ptr = fast.sbo_i8.as_ptr() as *const __m256i;

        let dot_scale = fast.qs_step * fast.l_step;
        let s2_scale = fast.s2_step * fast.l2_step;
        let sb_scale = fast.sb_step * fast.l_step;
        let quad_const = fast.s2_l2_min_sum + fast.sb_l_min_sum + fast.const_b2;
        let lin_const = fast.qs_l_min_sum + fast.const_qb;
        let base_ptr = codes.as_ptr();

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        // 2-candidate batched loop: keeps all 6 accumulators + 4 constants
        // resident in 16 YMM registers and shares `qe/qo/s2e/s2o/sbe/sbo` loads.
        while local_id + 2 <= num_vecs {
            if local_id + 10 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
                if code_len > 64 {
                    _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(code_len + 64) as *const i8, _MM_HINT_T0);
                }
            }
            let c0 = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1 = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let (nb0, a0) = split_u4_code(c0, packed_len, dim);
            let (nb1, a1) = split_u4_code(c1, packed_len, dim);
            let p0 = nb0.as_ptr();
            let p1 = nb1.as_ptr();

            let mut dot0 = _mm256_setzero_si256();
            let mut dot1 = _mm256_setzero_si256();
            let mut s20 = _mm256_setzero_si256();
            let mut s21 = _mm256_setzero_si256();
            let mut sb0 = _mm256_setzero_si256();
            let mut sb1 = _mm256_setzero_si256();
            let mut b = 0usize;
            while b < full_bytes {
                let idx = b / 32;
                let pk0 = _mm256_loadu_si256(p0.add(b) as *const __m256i);
                let lo0 = _mm256_and_si256(pk0, mask_0f);
                let hi0 = _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask_0f);
                let pk1 = _mm256_loadu_si256(p1.add(b) as *const __m256i);
                let lo1 = _mm256_and_si256(pk1, mask_0f);
                let hi1 = _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask_0f);

                let qe = _mm256_loadu_si256(qe_ptr.add(idx));
                let sbe = _mm256_loadu_si256(sbe_ptr.add(idx));
                let vl0 = _mm256_shuffle_epi8(l_lut, lo0);
                let vl1 = _mm256_shuffle_epi8(l_lut, lo1);
                dot0 = _mm256_add_epi32(
                    dot0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vl0, qe), ones_i16),
                );
                dot1 = _mm256_add_epi32(
                    dot1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vl1, qe), ones_i16),
                );
                sb0 = _mm256_add_epi32(
                    sb0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vl0, sbe), ones_i16),
                );
                sb1 = _mm256_add_epi32(
                    sb1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vl1, sbe), ones_i16),
                );

                let s2e = _mm256_loadu_si256(s2e_ptr.add(idx));
                let vl20 = _mm256_shuffle_epi8(l2_lut, lo0);
                let vl21 = _mm256_shuffle_epi8(l2_lut, lo1);
                s20 = _mm256_add_epi32(
                    s20,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vl20, s2e), ones_i16),
                );
                s21 = _mm256_add_epi32(
                    s21,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vl21, s2e), ones_i16),
                );

                let qo = _mm256_loadu_si256(qo_ptr.add(idx));
                let sbo = _mm256_loadu_si256(sbo_ptr.add(idx));
                let vh0 = _mm256_shuffle_epi8(l_lut, hi0);
                let vh1 = _mm256_shuffle_epi8(l_lut, hi1);
                dot0 = _mm256_add_epi32(
                    dot0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vh0, qo), ones_i16),
                );
                dot1 = _mm256_add_epi32(
                    dot1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vh1, qo), ones_i16),
                );
                sb0 = _mm256_add_epi32(
                    sb0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vh0, sbo), ones_i16),
                );
                sb1 = _mm256_add_epi32(
                    sb1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vh1, sbo), ones_i16),
                );

                let s2o = _mm256_loadu_si256(s2o_ptr.add(idx));
                let vh20 = _mm256_shuffle_epi8(l2_lut, hi0);
                let vh21 = _mm256_shuffle_epi8(l2_lut, hi1);
                s20 = _mm256_add_epi32(
                    s20,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vh20, s2o), ones_i16),
                );
                s21 = _mm256_add_epi32(
                    s21,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(vh21, s2o), ones_i16),
                );
                b += 32;
            }

            let mut int_dots = [hsum256_epi32(dot0), hsum256_epi32(dot1)];
            let mut int_s2s = [hsum256_epi32(s20), hsum256_epi32(s21)];
            let mut int_sbs = [hsum256_epi32(sb0), hsum256_epi32(sb1)];
            let ptrs = [p0, p1];
            while b < packed_len {
                let qev = *fast.qe_i8.get_unchecked(b) as i32;
                let s2ev = *fast.s2e_u8.get_unchecked(b) as i32;
                let sbev = *fast.sbe_i8.get_unchecked(b) as i32;
                let has_hi = (b << 1) + 1 < n;
                let qov = if has_hi {
                    *fast.qo_i8.get_unchecked(b) as i32
                } else {
                    0
                };
                let s2ov = if has_hi {
                    *fast.s2o_u8.get_unchecked(b) as i32
                } else {
                    0
                };
                let sbov = if has_hi {
                    *fast.sbo_i8.get_unchecked(b) as i32
                } else {
                    0
                };
                for lane in 0..2 {
                    let byte = *ptrs[lane].add(b);
                    let lo_n = (byte & 0x0F) as usize;
                    let lv_l = *fast.levels_u8.get_unchecked(lo_n) as i32;
                    let lv2_l = *fast.levels_sq_u8.get_unchecked(lo_n) as i32;
                    int_dots[lane] += lv_l * qev;
                    int_s2s[lane] += lv2_l * s2ev;
                    int_sbs[lane] += lv_l * sbev;
                    if has_hi {
                        let hi_n = ((byte >> 4) & 0x0F) as usize;
                        let lv_h = *fast.levels_u8.get_unchecked(hi_n) as i32;
                        let lv2_h = *fast.levels_sq_u8.get_unchecked(hi_n) as i32;
                        int_dots[lane] += lv_h * qov;
                        int_s2s[lane] += lv2_h * s2ov;
                        int_sbs[lane] += lv_h * sbov;
                    }
                }
                b += 1;
            }

            let nbs = [nb0, nb1];
            let alphas = [a0, a1];
            for lane in 0..2 {
                let alpha = alphas[lane];
                let lin = (int_dots[lane] as f32) * dot_scale + lin_const;
                let quad = (int_s2s[lane] as f32) * s2_scale
                    + (int_sbs[lane] as f32) * sb_scale
                    + quad_const;
                let approx_sq = q_norm_sq - 2.0 * alpha * lin + alpha * alpha * quad;
                if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                    let raw_sq = l2_sq_f32_u4_calibrated_avx2(
                        rotated_query,
                        nbs[lane],
                        levels,
                        alpha,
                        shift,
                        scale,
                    );
                    if raw_sq <= raw_sq_threshold {
                        let dist = (raw_sq * inv_n).max(0.0).sqrt();
                        if dist.is_finite() && dist < threshold {
                            threshold = on_hit(local_id + lane, dist);
                            raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                        }
                    }
                }
            }
            local_id += 2;
        }

        while local_id < num_vecs {
            if local_id + 8 < num_vecs {
                _mm_prefetch(
                    base_ptr.add((local_id + 8) * code_len) as *const i8,
                    _MM_HINT_T0,
                );
            }
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let p_ptr = nibble_bytes.as_ptr();

            let mut dot_acc = _mm256_setzero_si256();
            let mut s2_acc = _mm256_setzero_si256();
            let mut sb_acc = _mm256_setzero_si256();
            let mut b = 0usize;
            while b < full_bytes {
                let idx = b / 32;
                let pk = _mm256_loadu_si256(p_ptr.add(b) as *const __m256i);
                let lo = _mm256_and_si256(pk, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask_0f);
                let vl = _mm256_shuffle_epi8(l_lut, lo);
                let vh = _mm256_shuffle_epi8(l_lut, hi);
                let vl2 = _mm256_shuffle_epi8(l2_lut, lo);
                let vh2 = _mm256_shuffle_epi8(l2_lut, hi);

                let dl = _mm256_maddubs_epi16(vl, _mm256_loadu_si256(qe_ptr.add(idx)));
                let dh = _mm256_maddubs_epi16(vh, _mm256_loadu_si256(qo_ptr.add(idx)));
                dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(dl, ones_i16));
                dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(dh, ones_i16));

                let nl = _mm256_maddubs_epi16(vl2, _mm256_loadu_si256(s2e_ptr.add(idx)));
                let nh = _mm256_maddubs_epi16(vh2, _mm256_loadu_si256(s2o_ptr.add(idx)));
                s2_acc = _mm256_add_epi32(s2_acc, _mm256_madd_epi16(nl, ones_i16));
                s2_acc = _mm256_add_epi32(s2_acc, _mm256_madd_epi16(nh, ones_i16));

                let bl = _mm256_maddubs_epi16(vl, _mm256_loadu_si256(sbe_ptr.add(idx)));
                let bh = _mm256_maddubs_epi16(vh, _mm256_loadu_si256(sbo_ptr.add(idx)));
                sb_acc = _mm256_add_epi32(sb_acc, _mm256_madd_epi16(bl, ones_i16));
                sb_acc = _mm256_add_epi32(sb_acc, _mm256_madd_epi16(bh, ones_i16));
                b += 32;
            }

            let mut int_dot = hsum256_epi32(dot_acc);
            let mut int_s2 = hsum256_epi32(s2_acc);
            let mut int_sb = hsum256_epi32(sb_acc);
            while b < packed_len {
                let byte = *p_ptr.add(b);
                let lo_n = (byte & 0x0F) as usize;
                let lv_l = *fast.levels_u8.get_unchecked(lo_n) as i32;
                let lv2_l = *fast.levels_sq_u8.get_unchecked(lo_n) as i32;
                int_dot += lv_l * (*fast.qe_i8.get_unchecked(b) as i32);
                int_s2 += lv2_l * (*fast.s2e_u8.get_unchecked(b) as i32);
                int_sb += lv_l * (*fast.sbe_i8.get_unchecked(b) as i32);
                if (b << 1) + 1 < n {
                    let hi_n = ((byte >> 4) & 0x0F) as usize;
                    let lv_h = *fast.levels_u8.get_unchecked(hi_n) as i32;
                    let lv2_h = *fast.levels_sq_u8.get_unchecked(hi_n) as i32;
                    int_dot += lv_h * (*fast.qo_i8.get_unchecked(b) as i32);
                    int_s2 += lv2_h * (*fast.s2o_u8.get_unchecked(b) as i32);
                    int_sb += lv_h * (*fast.sbo_i8.get_unchecked(b) as i32);
                }
                b += 1;
            }

            let lin = (int_dot as f32) * dot_scale + lin_const;
            let quad = (int_s2 as f32) * s2_scale + (int_sb as f32) * sb_scale + quad_const;
            let approx_sq = q_norm_sq - 2.0 * alpha * lin + alpha * alpha * quad;
            if approx_sq <= raw_sq_threshold + fast.exact_margin(alpha) {
                let raw_sq = l2_sq_f32_u4_calibrated_avx2(
                    rotated_query,
                    nibble_bytes,
                    levels,
                    alpha,
                    shift,
                    scale,
                );
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 1;
        }
    }
}

/// 4-candidate batched AVX2+FMA scan for 16-level uncalibrated TQ4 L2 codes.
/// Hoists the 16-level LUT registers once per cluster, reuses `q` loads across
/// 4 candidates, and fuses `q - level * alpha` into a single `fnmadd`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_levels_codes_avx2<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    packed_len: usize,
    dim: usize,
    levels: &[f32],
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let n = rotated_query.len().min(packed_len.saturating_mul(2));
        let levels_lo = _mm256_loadu_ps(levels.as_ptr());
        let levels_hi = _mm256_loadu_ps(levels.as_ptr().add(8));
        let seven = _mm256_set1_epi32(7);
        let mask_0f = _mm_set1_epi8(0x0F);

        let q_ptr = rotated_query.as_ptr();
        let base_ptr = codes.as_ptr();
        let num_vecs = codes.len() / code_len;

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        macro_rules! lookup16 {
            ($idx:expr) => {{
                let hi_mask = _mm256_cmpgt_epi32($idx, seven);
                let lane = _mm256_and_si256($idx, seven);
                let a = _mm256_permutevar8x32_ps(levels_lo, lane);
                let b = _mm256_permutevar8x32_ps(levels_hi, lane);
                _mm256_blendv_ps(a, b, _mm256_castsi256_ps(hi_mask))
            }};
        }

        while local_id + 4 <= num_vecs {
            let c0_full = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1_full = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            let c2_full = codes.get_unchecked((local_id + 2) * code_len..(local_id + 3) * code_len);
            let c3_full = codes.get_unchecked((local_id + 3) * code_len..(local_id + 4) * code_len);
            if local_id + 12 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
            }
            let (p0, a0) = split_u4_code(c0_full, packed_len, dim);
            let (p1, a1) = split_u4_code(c1_full, packed_len, dim);
            let (p2, a2) = split_u4_code(c2_full, packed_len, dim);
            let (p3, a3) = split_u4_code(c3_full, packed_len, dim);
            let a0_v = _mm256_set1_ps(a0);
            let a1_v = _mm256_set1_ps(a1);
            let a2_v = _mm256_set1_ps(a2);
            let a3_v = _mm256_set1_ps(a3);
            let p0_ptr = p0.as_ptr();
            let p1_ptr = p1.as_ptr();
            let p2_ptr = p2.as_ptr();
            let p3_ptr = p3.as_ptr();

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut byte_i = 0usize;
            let mut dim_i = 0usize;

            while dim_i + 16 <= n && byte_i + 8 <= packed_len {
                let q0 = _mm256_loadu_ps(q_ptr.add(dim_i));
                let q1 = _mm256_loadu_ps(q_ptr.add(dim_i + 8));

                macro_rules! step_cand {
                    ($ptr:expr, $av:expr, $acc:ident) => {{
                        let pk = _mm_loadl_epi64($ptr.add(byte_i) as *const __m128i);
                        let inter = _mm_unpacklo_epi8(
                            _mm_and_si128(pk, mask_0f),
                            _mm_and_si128(_mm_srli_epi16(pk, 4), mask_0f),
                        );
                        let da = _mm256_fnmadd_ps(lookup16!(_mm256_cvtepu8_epi32(inter)), $av, q0);
                        $acc = _mm256_fmadd_ps(da, da, $acc);
                        let db = _mm256_fnmadd_ps(
                            lookup16!(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(inter))),
                            $av,
                            q1,
                        );
                        $acc = _mm256_fmadd_ps(db, db, $acc);
                    }};
                }

                step_cand!(p0_ptr, a0_v, acc0);
                step_cand!(p1_ptr, a1_v, acc1);
                step_cand!(p2_ptr, a2_v, acc2);
                step_cand!(p3_ptr, a3_v, acc3);

                byte_i += 8;
                dim_i += 16;
            }

            let mut s0 = hsum256_ps(acc0);
            let mut s1 = hsum256_ps(acc1);
            let mut s2 = hsum256_ps(acc2);
            let mut s3 = hsum256_ps(acc3);

            while dim_i < n && byte_i < packed_len {
                let b0 = *p0_ptr.add(byte_i);
                let b1 = *p1_ptr.add(byte_i);
                let b2 = *p2_ptr.add(byte_i);
                let b3 = *p3_ptr.add(byte_i);
                let q = *q_ptr.add(dim_i);
                let d0 = q - *levels.get_unchecked((b0 & 0x0F) as usize) * a0;
                let d1 = q - *levels.get_unchecked((b1 & 0x0F) as usize) * a1;
                let d2 = q - *levels.get_unchecked((b2 & 0x0F) as usize) * a2;
                let d3 = q - *levels.get_unchecked((b3 & 0x0F) as usize) * a3;
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                dim_i += 1;
                if dim_i < n {
                    let qh = *q_ptr.add(dim_i);
                    let d0h = qh - *levels.get_unchecked(((b0 >> 4) & 0x0F) as usize) * a0;
                    let d1h = qh - *levels.get_unchecked(((b1 >> 4) & 0x0F) as usize) * a1;
                    let d2h = qh - *levels.get_unchecked(((b2 >> 4) & 0x0F) as usize) * a2;
                    let d3h = qh - *levels.get_unchecked(((b3 >> 4) & 0x0F) as usize) * a3;
                    s0 += d0h * d0h;
                    s1 += d1h * d1h;
                    s2 += d2h * d2h;
                    s3 += d3h * d3h;
                    dim_i += 1;
                }
                byte_i += 1;
            }

            for (lane, raw_sq) in [s0, s1, s2, s3].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 4;
        }

        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let raw_sq = l2_sq_f32_u4_levels_avx2(rotated_query, nibble_bytes, levels, alpha);
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * inv_n).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                }
            }
            local_id += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_l2_u4_calibrated_codes_avx2<F>(
    rotated_query: &[f32],
    codes: &[u8],
    code_len: usize,
    packed_len: usize,
    dim: usize,
    levels: &[f32],
    shift: &[f32],
    scale: &[f32],
    inv_n: f32,
    initial_threshold: f32,
    on_hit: &mut F,
) where
    F: FnMut(usize, f32) -> f32,
{
    unsafe {
        use std::arch::x86_64::*;
        let n = rotated_query
            .len()
            .min(packed_len.saturating_mul(2))
            .min(shift.len())
            .min(scale.len());
        let levels_lo = _mm256_loadu_ps(levels.as_ptr());
        let levels_hi = _mm256_loadu_ps(levels.as_ptr().add(8));
        let seven = _mm256_set1_epi32(7);
        let mask_0f = _mm_set1_epi8(0x0F);

        let q_ptr = rotated_query.as_ptr();
        let sh_ptr = shift.as_ptr();
        let sc_ptr = scale.as_ptr();
        let base_ptr = codes.as_ptr();
        let num_vecs = codes.len() / code_len;

        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
        let mut local_id = 0usize;

        macro_rules! lookup16 {
            ($idx:expr) => {{
                let hi_mask = _mm256_cmpgt_epi32($idx, seven);
                let lane = _mm256_and_si256($idx, seven);
                let a = _mm256_permutevar8x32_ps(levels_lo, lane);
                let b = _mm256_permutevar8x32_ps(levels_hi, lane);
                _mm256_blendv_ps(a, b, _mm256_castsi256_ps(hi_mask))
            }};
        }

        // 2-candidate batched calibrated TQ4 loop: hoists LUT registers once
        // per cluster, reuses `q`, `scale`, `shift` loads across 2 candidates,
        // and fuses `q - dec * alpha` into a single `fnmadd`.
        while local_id + 2 <= num_vecs {
            let c0_full = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let c1_full = codes.get_unchecked((local_id + 1) * code_len..(local_id + 2) * code_len);
            if local_id + 10 <= num_vecs {
                let pf = base_ptr.add((local_id + 8) * code_len);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(code_len) as *const i8, _MM_HINT_T0);
            }
            let (p0, a0) = split_u4_code(c0_full, packed_len, dim);
            let (p1, a1) = split_u4_code(c1_full, packed_len, dim);
            let a0_v = _mm256_set1_ps(a0);
            let a1_v = _mm256_set1_ps(a1);
            let p0_ptr = p0.as_ptr();
            let p1_ptr = p1.as_ptr();

            let mut acc0a = _mm256_setzero_ps();
            let mut acc0b = _mm256_setzero_ps();
            let mut acc1a = _mm256_setzero_ps();
            let mut acc1b = _mm256_setzero_ps();
            let mut byte_i = 0usize;
            let mut dim_i = 0usize;

            while dim_i + 16 <= n && byte_i + 8 <= packed_len {
                let q0 = _mm256_loadu_ps(q_ptr.add(dim_i));
                let q1 = _mm256_loadu_ps(q_ptr.add(dim_i + 8));
                let sc0 = _mm256_loadu_ps(sc_ptr.add(dim_i));
                let sc1 = _mm256_loadu_ps(sc_ptr.add(dim_i + 8));
                let sh0 = _mm256_loadu_ps(sh_ptr.add(dim_i));
                let sh1 = _mm256_loadu_ps(sh_ptr.add(dim_i + 8));

                let pk0 = _mm_loadl_epi64(p0_ptr.add(byte_i) as *const __m128i);
                let in0 = _mm_unpacklo_epi8(
                    _mm_and_si128(pk0, mask_0f),
                    _mm_and_si128(_mm_srli_epi16(pk0, 4), mask_0f),
                );
                let d0a = _mm256_fnmadd_ps(
                    _mm256_fmadd_ps(lookup16!(_mm256_cvtepu8_epi32(in0)), sc0, sh0),
                    a0_v,
                    q0,
                );
                acc0a = _mm256_fmadd_ps(d0a, d0a, acc0a);
                let d0b = _mm256_fnmadd_ps(
                    _mm256_fmadd_ps(
                        lookup16!(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(in0))),
                        sc1,
                        sh1,
                    ),
                    a0_v,
                    q1,
                );
                acc0b = _mm256_fmadd_ps(d0b, d0b, acc0b);

                let pk1 = _mm_loadl_epi64(p1_ptr.add(byte_i) as *const __m128i);
                let in1 = _mm_unpacklo_epi8(
                    _mm_and_si128(pk1, mask_0f),
                    _mm_and_si128(_mm_srli_epi16(pk1, 4), mask_0f),
                );
                let d1a = _mm256_fnmadd_ps(
                    _mm256_fmadd_ps(lookup16!(_mm256_cvtepu8_epi32(in1)), sc0, sh0),
                    a1_v,
                    q0,
                );
                acc1a = _mm256_fmadd_ps(d1a, d1a, acc1a);
                let d1b = _mm256_fnmadd_ps(
                    _mm256_fmadd_ps(
                        lookup16!(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(in1))),
                        sc1,
                        sh1,
                    ),
                    a1_v,
                    q1,
                );
                acc1b = _mm256_fmadd_ps(d1b, d1b, acc1b);

                byte_i += 8;
                dim_i += 16;
            }

            let mut s0 = hsum256_ps(_mm256_add_ps(acc0a, acc0b));
            let mut s1 = hsum256_ps(_mm256_add_ps(acc1a, acc1b));
            while dim_i < n && byte_i < packed_len {
                let b0 = *p0_ptr.add(byte_i);
                let b1 = *p1_ptr.add(byte_i);
                let q = *q_ptr.add(dim_i);
                let sc = *sc_ptr.add(dim_i);
                let sh = *sh_ptr.add(dim_i);
                let d0 = q - a0 * (*levels.get_unchecked((b0 & 0x0F) as usize) * sc + sh);
                let d1 = q - a1 * (*levels.get_unchecked((b1 & 0x0F) as usize) * sc + sh);
                s0 += d0 * d0;
                s1 += d1 * d1;
                dim_i += 1;
                if dim_i < n {
                    let qh = *q_ptr.add(dim_i);
                    let sch = *sc_ptr.add(dim_i);
                    let shh = *sh_ptr.add(dim_i);
                    let d0h =
                        qh - a0 * (*levels.get_unchecked(((b0 >> 4) & 0x0F) as usize) * sch + shh);
                    let d1h =
                        qh - a1 * (*levels.get_unchecked(((b1 >> 4) & 0x0F) as usize) * sch + shh);
                    s0 += d0h * d0h;
                    s1 += d1h * d1h;
                    dim_i += 1;
                }
                byte_i += 1;
            }

            for (lane, raw_sq) in [s0, s1].into_iter().enumerate() {
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id + lane, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                    }
                }
            }
            local_id += 2;
        }

        while local_id < num_vecs {
            let code = codes.get_unchecked(local_id * code_len..(local_id + 1) * code_len);
            let (nibble_bytes, alpha) = split_u4_code(code, packed_len, dim);
            let raw_sq = l2_sq_f32_u4_calibrated_avx2(
                rotated_query,
                nibble_bytes,
                levels,
                alpha,
                shift,
                scale,
            );
            if raw_sq <= raw_sq_threshold {
                let dist = (raw_sq * inv_n).max(0.0).sqrt();
                if dist.is_finite() && dist < threshold {
                    threshold = on_hit(local_id, dist);
                    raw_sq_threshold = raw_sq_threshold_for(threshold, inv_n);
                }
            }
            local_id += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_sq_f32_u4_calibrated_avx2(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    levels: &[f32],
    alpha: f32,
    shift: &[f32],
    scale: &[f32],
) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = rotated_query
            .len()
            .min(nibble_bytes.len().saturating_mul(2));
        let alpha_v = _mm256_set1_ps(alpha);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let q_ptr = rotated_query.as_ptr();
        let c_ptr = nibble_bytes.as_ptr();
        let mut byte_i = 0usize;
        let mut dim_i = 0usize;

        while dim_i + 16 <= n && byte_i + 8 <= nibble_bytes.len() {
            let packed = _mm_loadl_epi64(c_ptr.add(byte_i) as *const __m128i);
            let lo = _mm_and_si128(packed, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
            let interleaved = _mm_unpacklo_epi8(lo, hi);

            let level0 = permute16_ps(levels, _mm256_cvtepu8_epi32(interleaved));
            let dec0 = _mm256_mul_ps(
                _mm256_fmadd_ps(
                    level0,
                    _mm256_loadu_ps(scale.as_ptr().add(dim_i)),
                    _mm256_loadu_ps(shift.as_ptr().add(dim_i)),
                ),
                alpha_v,
            );
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(dim_i)), dec0);
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);

            let hi64 = _mm_srli_si128::<8>(interleaved);
            let level1 = permute16_ps(levels, _mm256_cvtepu8_epi32(hi64));
            let dec1 = _mm256_mul_ps(
                _mm256_fmadd_ps(
                    level1,
                    _mm256_loadu_ps(scale.as_ptr().add(dim_i + 8)),
                    _mm256_loadu_ps(shift.as_ptr().add(dim_i + 8)),
                ),
                alpha_v,
            );
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(dim_i + 8)), dec1);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);

            byte_i += 8;
            dim_i += 16;
        }

        let mut total = hsum256_ps(_mm256_add_ps(sum0, sum1));
        while dim_i < n && byte_i < nibble_bytes.len() {
            let b = *c_ptr.add(byte_i);
            let dec_low = alpha * (levels[(b & 0x0F) as usize] * scale[dim_i] + shift[dim_i]);
            let diff_low = *q_ptr.add(dim_i) - dec_low;
            total += diff_low * diff_low;
            dim_i += 1;
            if dim_i < n {
                let dec_high =
                    alpha * (levels[((b >> 4) & 0x0F) as usize] * scale[dim_i] + shift[dim_i]);
                let diff_high = *q_ptr.add(dim_i) - dec_high;
                total += diff_high * diff_high;
                dim_i += 1;
            }
            byte_i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_norm_f32_u4_calibrated_avx2(
    rotated_query: &[f32],
    nibble_bytes: &[u8],
    levels: &[f32],
    alpha: f32,
    shift: &[f32],
    scale: &[f32],
) -> (f32, f32) {
    unsafe {
        use std::arch::x86_64::*;
        let n = rotated_query
            .len()
            .min(nibble_bytes.len().saturating_mul(2));
        let alpha_v = _mm256_set1_ps(alpha);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut dot0 = _mm256_setzero_ps();
        let mut dot1 = _mm256_setzero_ps();
        let mut norm0 = _mm256_setzero_ps();
        let mut norm1 = _mm256_setzero_ps();
        let q_ptr = rotated_query.as_ptr();
        let c_ptr = nibble_bytes.as_ptr();
        let mut byte_i = 0usize;
        let mut dim_i = 0usize;

        while dim_i + 16 <= n && byte_i + 8 <= nibble_bytes.len() {
            let packed = _mm_loadl_epi64(c_ptr.add(byte_i) as *const __m128i);
            let lo = _mm_and_si128(packed, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
            let interleaved = _mm_unpacklo_epi8(lo, hi);

            let dec0 = _mm256_mul_ps(
                _mm256_fmadd_ps(
                    permute16_ps(levels, _mm256_cvtepu8_epi32(interleaved)),
                    _mm256_loadu_ps(scale.as_ptr().add(dim_i)),
                    _mm256_loadu_ps(shift.as_ptr().add(dim_i)),
                ),
                alpha_v,
            );
            let q0 = _mm256_loadu_ps(q_ptr.add(dim_i));
            dot0 = _mm256_fmadd_ps(q0, dec0, dot0);
            norm0 = _mm256_fmadd_ps(dec0, dec0, norm0);

            let hi64 = _mm_srli_si128::<8>(interleaved);
            let dec1 = _mm256_mul_ps(
                _mm256_fmadd_ps(
                    permute16_ps(levels, _mm256_cvtepu8_epi32(hi64)),
                    _mm256_loadu_ps(scale.as_ptr().add(dim_i + 8)),
                    _mm256_loadu_ps(shift.as_ptr().add(dim_i + 8)),
                ),
                alpha_v,
            );
            let q1 = _mm256_loadu_ps(q_ptr.add(dim_i + 8));
            dot1 = _mm256_fmadd_ps(q1, dec1, dot1);
            norm1 = _mm256_fmadd_ps(dec1, dec1, norm1);

            byte_i += 8;
            dim_i += 16;
        }

        let mut dot = hsum256_ps(_mm256_add_ps(dot0, dot1));
        let mut norm = hsum256_ps(_mm256_add_ps(norm0, norm1));
        while dim_i < n && byte_i < nibble_bytes.len() {
            let b = *c_ptr.add(byte_i);
            let dec_low = alpha * (levels[(b & 0x0F) as usize] * scale[dim_i] + shift[dim_i]);
            dot += *q_ptr.add(dim_i) * dec_low;
            norm += dec_low * dec_low;
            dim_i += 1;
            if dim_i < n {
                let dec_high =
                    alpha * (levels[((b >> 4) & 0x0F) as usize] * scale[dim_i] + shift[dim_i]);
                dot += *q_ptr.add(dim_i) * dec_high;
                norm += dec_high * dec_high;
                dim_i += 1;
            }
            byte_i += 1;
        }
        (dot, norm)
    }
}

#[inline]
fn split_u4_code(encoded: &[u8], packed_len: usize, encoder_dim: usize) -> (&[u8], f32) {
    let (nibble_bytes, alpha) = if encoded.len() >= packed_len + 2 {
        let tail = encoded.len();
        let alpha_bytes = [encoded[tail - 2], encoded[tail - 1]];
        (&encoded[..packed_len], f16_bytes_to_f32(alpha_bytes))
    } else if encoded.len() >= 2 && (encoded.len() - 2) * 2 >= encoder_dim {
        let tail = encoded.len();
        let alpha_bytes = [encoded[tail - 2], encoded[tail - 1]];
        (&encoded[..tail - 2], f16_bytes_to_f32(alpha_bytes))
    } else {
        (encoded, 1.0f32)
    };
    let alpha = if alpha.is_finite() { alpha } else { 1.0 };
    (nibble_bytes, alpha)
}

/// Split an 8-bit code from its trailing f16 renormalization scalar. The
/// blocked format carries the scalar at 8 bit as well; the legacy format did
/// not, so a short code simply has no tail.
#[inline]
fn split_u8_code(encoded: &[u8], packed_len: usize) -> (&[u8], f32) {
    if encoded.len() >= packed_len + 2 {
        let tail = encoded.len();
        let alpha = f16_bytes_to_f32([encoded[tail - 2], encoded[tail - 1]]);
        let alpha = if alpha.is_finite() { alpha } else { 1.0 };
        (&encoded[..packed_len], alpha)
    } else {
        (encoded, 1.0)
    }
}

impl<'a> PreparedBenoQuantQuery<'a> {
    /// Evaluate calibrated asymmetric distance against a stored BenoQuant code.
    /// Dispatches to AVX2+FMA on x86_64 and NEON on aarch64 for both 8-bit and
    /// 4-bit codes so per-segment HNSW graph traversal gets full SIMD parity.
    /// Guaranteed finite and non-negative.
    #[inline]
    pub fn distance(&self, encoded: &[u8]) -> f32 {
        let n = self.rotated_query.len();
        if n == 0 {
            return 0.0;
        }

        let dist = if self.encoder.bits == 4 {
            let packed_len = n.div_ceil(2);
            let (nibble_bytes, alpha) = split_u4_code(encoded, packed_len, self.encoder.dim);
            let step = alpha * self.inv_scale;
            let base = alpha * self.encoder.offset;

            if let Some(levels) = self.encoder.level_codebook() {
                let calibration = self.encoder.calibration_slices();
                match self.metric {
                    VectorMetric::Cosine | VectorMetric::InnerProduct => {
                        let (dot, v_norm_sq) = if let Some((shift, scale)) = calibration {
                            #[cfg(target_arch = "x86_64")]
                            {
                                if self.use_avx2 {
                                    // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                    unsafe {
                                        dot_norm_f32_u4_calibrated_avx2(
                                            &self.rotated_query,
                                            nibble_bytes,
                                            levels,
                                            alpha,
                                            shift,
                                            scale,
                                        )
                                    }
                                } else {
                                    dot_norm_f32_u4_calibrated_scalar(
                                        &self.rotated_query,
                                        nibble_bytes,
                                        levels,
                                        alpha,
                                        shift,
                                        scale,
                                    )
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                dot_norm_f32_u4_calibrated_scalar(
                                    &self.rotated_query,
                                    nibble_bytes,
                                    levels,
                                    alpha,
                                    shift,
                                    scale,
                                )
                            }
                        } else {
                            #[cfg(target_arch = "x86_64")]
                            {
                                if self.use_avx2 {
                                    // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                    unsafe {
                                        dot_norm_f32_u4_levels_avx2(
                                            &self.rotated_query,
                                            nibble_bytes,
                                            levels,
                                            alpha,
                                        )
                                    }
                                } else {
                                    dot_norm_f32_u4_levels_scalar(
                                        &self.rotated_query,
                                        nibble_bytes,
                                        levels,
                                        alpha,
                                    )
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                dot_norm_f32_u4_levels_scalar(
                                    &self.rotated_query,
                                    nibble_bytes,
                                    levels,
                                    alpha,
                                )
                            }
                        };
                        if self.metric == VectorMetric::InnerProduct {
                            // True MIPS ranking (issue #150): higher dot wins, so the
                            // distance is negative dot; Cosine keeps the angular conversion.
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
                    _ => {
                        let dist_sq = if let Some((shift, scale)) = calibration {
                            #[cfg(target_arch = "x86_64")]
                            {
                                if self.use_avx2 {
                                    // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                    unsafe {
                                        l2_sq_f32_u4_calibrated_avx2(
                                            &self.rotated_query,
                                            nibble_bytes,
                                            levels,
                                            alpha,
                                            shift,
                                            scale,
                                        )
                                    }
                                } else {
                                    l2_sq_f32_u4_calibrated_scalar(
                                        &self.rotated_query,
                                        nibble_bytes,
                                        levels,
                                        alpha,
                                        shift,
                                        scale,
                                    )
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                l2_sq_f32_u4_calibrated_scalar(
                                    &self.rotated_query,
                                    nibble_bytes,
                                    levels,
                                    alpha,
                                    shift,
                                    scale,
                                )
                            }
                        } else {
                            #[cfg(target_arch = "x86_64")]
                            {
                                if self.use_avx2 {
                                    // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                    unsafe {
                                        l2_sq_f32_u4_levels_avx2(
                                            &self.rotated_query,
                                            nibble_bytes,
                                            levels,
                                            alpha,
                                        )
                                    }
                                } else {
                                    l2_sq_f32_u4_levels_scalar(
                                        &self.rotated_query,
                                        nibble_bytes,
                                        levels,
                                        alpha,
                                    )
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                l2_sq_f32_u4_levels_scalar(
                                    &self.rotated_query,
                                    nibble_bytes,
                                    levels,
                                    alpha,
                                )
                            }
                        };
                        (dist_sq * self.inv_n).max(0.0).sqrt()
                    }
                }
            } else {
                match self.metric {
                    VectorMetric::Cosine | VectorMetric::InnerProduct => {
                        let (dot, v_norm_sq) = {
                            #[cfg(target_arch = "aarch64")]
                            {
                                // SAFETY: NEON is mandatory baseline on aarch64.
                                unsafe {
                                    dot_norm_f32_u4_neon(
                                        &self.rotated_query,
                                        nibble_bytes,
                                        step,
                                        base,
                                    )
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                #[cfg(target_arch = "x86_64")]
                                if self.use_avx2 {
                                    // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                    unsafe {
                                        dot_norm_f32_u4_avx2(
                                            &self.rotated_query,
                                            nibble_bytes,
                                            step,
                                            base,
                                        )
                                    }
                                } else {
                                    let mut dot = 0.0f32;
                                    let mut v_norm_sq = 0.0f32;
                                    let mut idx = 0usize;
                                    for &b in nibble_bytes {
                                        if idx >= n {
                                            break;
                                        }
                                        let decoded_low = ((b & 0x0F) as f32) * step + base;
                                        dot += self.rotated_query[idx] * decoded_low;
                                        v_norm_sq += decoded_low * decoded_low;
                                        idx += 1;
                                        if idx < n {
                                            let decoded_high =
                                                (((b >> 4) & 0x0F) as f32) * step + base;
                                            dot += self.rotated_query[idx] * decoded_high;
                                            v_norm_sq += decoded_high * decoded_high;
                                            idx += 1;
                                        }
                                    }
                                    (dot, v_norm_sq)
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                {
                                    let mut dot = 0.0f32;
                                    let mut v_norm_sq = 0.0f32;
                                    let mut idx = 0usize;
                                    for &b in nibble_bytes {
                                        if idx >= n {
                                            break;
                                        }
                                        let decoded_low = ((b & 0x0F) as f32) * step + base;
                                        dot += self.rotated_query[idx] * decoded_low;
                                        v_norm_sq += decoded_low * decoded_low;
                                        idx += 1;
                                        if idx < n {
                                            let decoded_high =
                                                (((b >> 4) & 0x0F) as f32) * step + base;
                                            dot += self.rotated_query[idx] * decoded_high;
                                            v_norm_sq += decoded_high * decoded_high;
                                            idx += 1;
                                        }
                                    }
                                    (dot, v_norm_sq)
                                }
                            }
                        };
                        if self.metric == VectorMetric::InnerProduct {
                            // True MIPS ranking (issue #150): higher dot wins, so the
                            // distance is negative dot; Cosine keeps the angular conversion.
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
                    _ => {
                        let dist_sq = {
                            #[cfg(target_arch = "aarch64")]
                            {
                                // SAFETY: NEON is mandatory baseline on aarch64.
                                unsafe {
                                    l2_sq_f32_u4_neon(&self.rotated_query, nibble_bytes, step, base)
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                #[cfg(target_arch = "x86_64")]
                                if self.use_avx2 {
                                    // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                    unsafe {
                                        l2_sq_f32_u4_avx2(
                                            &self.rotated_query,
                                            nibble_bytes,
                                            step,
                                            base,
                                        )
                                    }
                                } else {
                                    let mut dist_sq = 0.0f32;
                                    let mut idx = 0usize;
                                    for &b in nibble_bytes {
                                        if idx >= n {
                                            break;
                                        }
                                        let decoded_low = ((b & 0x0F) as f32) * step + base;
                                        let diff_low = self.rotated_query[idx] - decoded_low;
                                        dist_sq += diff_low * diff_low;
                                        idx += 1;
                                        if idx < n {
                                            let decoded_high =
                                                (((b >> 4) & 0x0F) as f32) * step + base;
                                            let diff_high = self.rotated_query[idx] - decoded_high;
                                            dist_sq += diff_high * diff_high;
                                            idx += 1;
                                        }
                                    }
                                    dist_sq
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                {
                                    let mut dist_sq = 0.0f32;
                                    let mut idx = 0usize;
                                    for &b in nibble_bytes {
                                        if idx >= n {
                                            break;
                                        }
                                        let decoded_low = ((b & 0x0F) as f32) * step + base;
                                        let diff_low = self.rotated_query[idx] - decoded_low;
                                        dist_sq += diff_low * diff_low;
                                        idx += 1;
                                        if idx < n {
                                            let decoded_high =
                                                (((b >> 4) & 0x0F) as f32) * step + base;
                                            let diff_high = self.rotated_query[idx] - decoded_high;
                                            dist_sq += diff_high * diff_high;
                                            idx += 1;
                                        }
                                    }
                                    dist_sq
                                }
                            }
                        };
                        (dist_sq * self.inv_n).max(0.0).sqrt()
                    }
                }
            }
        } else {
            let count = n.min(encoded.len());
            match self.metric {
                VectorMetric::Cosine | VectorMetric::InnerProduct => {
                    let (dot, v_norm_sq) = {
                        #[cfg(target_arch = "aarch64")]
                        {
                            // SAFETY: NEON is mandatory baseline on aarch64.
                            unsafe {
                                dot_norm_f32_u8_neon(
                                    &self.rotated_query[..count],
                                    &encoded[..count],
                                    self.inv_scale,
                                    self.encoder.offset,
                                )
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            #[cfg(target_arch = "x86_64")]
                            if self.use_avx2 {
                                // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                unsafe {
                                    dot_norm_f32_u8_avx2(
                                        &self.rotated_query[..count],
                                        &encoded[..count],
                                        self.inv_scale,
                                        self.encoder.offset,
                                    )
                                }
                            } else {
                                let mut dot = 0.0f32;
                                let mut v_norm_sq = 0.0f32;
                                for (&q, &e) in
                                    self.rotated_query[..count].iter().zip(&encoded[..count])
                                {
                                    let decoded = (e as f32) * self.inv_scale + self.encoder.offset;
                                    dot += q * decoded;
                                    v_norm_sq += decoded * decoded;
                                }
                                (dot, v_norm_sq)
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                let mut dot = 0.0f32;
                                let mut v_norm_sq = 0.0f32;
                                for (&q, &e) in
                                    self.rotated_query[..count].iter().zip(&encoded[..count])
                                {
                                    let decoded = (e as f32) * self.inv_scale + self.encoder.offset;
                                    dot += q * decoded;
                                    v_norm_sq += decoded * decoded;
                                }
                                (dot, v_norm_sq)
                            }
                        }
                    };
                    if self.metric == VectorMetric::InnerProduct {
                        // True MIPS ranking (issue #150): higher dot wins, so the
                        // distance is negative dot; Cosine keeps the angular conversion.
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
                _ => {
                    if self.encoder.has_renorm() {
                        let (code, alpha) = split_u8_code(encoded, n);
                        let count = n.min(code.len());
                        let step = alpha * self.inv_scale;
                        let base = alpha * self.encoder.offset;
                        let raw_sq = {
                            #[cfg(target_arch = "aarch64")]
                            {
                                // SAFETY: NEON is mandatory baseline on aarch64.
                                unsafe {
                                    l2_sq_f32_u8_scaled_neon(
                                        &self.rotated_query[..count],
                                        &code[..count],
                                        step,
                                        base,
                                    )
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                #[cfg(target_arch = "x86_64")]
                                if self.use_avx2 {
                                    // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                    unsafe {
                                        l2_sq_f32_u8_scaled_avx2(
                                            &self.rotated_query[..count],
                                            &code[..count],
                                            step,
                                            base,
                                        )
                                    }
                                } else {
                                    l2_sq_f32_u8_scaled_scalar(
                                        &self.rotated_query[..count],
                                        &code[..count],
                                        step,
                                        base,
                                    )
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                {
                                    l2_sq_f32_u8_scaled_scalar(
                                        &self.rotated_query[..count],
                                        &code[..count],
                                        step,
                                        base,
                                    )
                                }
                            }
                        };
                        (raw_sq * self.inv_n).max(0.0).sqrt()
                    } else {
                        let count = self.q_scaled.len().min(encoded.len());
                        let factor = self.inv_scale * self.inv_scale * self.inv_n;
                        let raw_sq = {
                            #[cfg(target_arch = "aarch64")]
                            {
                                // SAFETY: NEON is mandatory baseline on aarch64.
                                unsafe {
                                    l2_sq_f32_u8_neon(&self.q_scaled[..count], &encoded[..count])
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                #[cfg(target_arch = "x86_64")]
                                if self.use_avx2 {
                                    // SAFETY: `avx2` and `fma` were verified in `prepare_query`.
                                    unsafe {
                                        l2_sq_f32_u8_avx2(
                                            &self.q_scaled[..count],
                                            &encoded[..count],
                                        )
                                    }
                                } else {
                                    l2_sq_f32_u8_scalar(&self.q_scaled[..count], &encoded[..count])
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                {
                                    l2_sq_f32_u8_scalar(&self.q_scaled[..count], &encoded[..count])
                                }
                            }
                        };
                        (raw_sq * factor).max(0.0).sqrt()
                    }
                }
            }
        };

        if dist.is_finite() {
            dist.max(0.0)
        } else {
            f32::MAX
        }
    }

    /// True when this prepared query can use the fast AVX2/unrolled L2 u8 batch
    /// scan path (8-bit non-cosine/IP).
    #[inline]
    pub fn is_fast_l2_u8(&self) -> bool {
        !self.q_scaled.is_empty()
    }

    /// Linearly scan a contiguous block of `u8` codes of uniform stride `code_len`,
    /// invoking `on_hit(local_id, calibrated_dist)` whenever a code beats the
    /// running calibrated distance threshold. `on_hit` returns the updated
    /// threshold (e.g. the new worst distance in the caller's top-k heap).
    ///
    /// Runtime SIMD detection (`avx2` + `fma`) is hoisted once per call, the
    /// squared-space threshold avoids per-vector `sqrt` and scaling for
    /// candidates that cannot enter the top-k heap, and the L2 kernel runs four
    /// FMA accumulators deep (32 dimensions per iteration).
    pub fn scan_l2_u8_codes<F>(
        &self,
        codes: &[u8],
        code_len: usize,
        initial_threshold: f32,
        mut on_hit: F,
    ) where
        F: FnMut(usize, f32) -> f32,
    {
        if code_len == 0 || self.q_scaled.is_empty() {
            return;
        }
        let count = self.q_scaled.len().min(code_len);
        let q_scaled = &self.q_scaled[..count];
        let factor = self.inv_scale * self.inv_scale * self.inv_n;

        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory baseline on aarch64, and `count` is
            // bounded by `q_scaled.len().min(code_len)`.
            unsafe {
                scan_l2_u8_codes_neon(
                    q_scaled,
                    codes,
                    code_len,
                    count,
                    factor,
                    initial_threshold,
                    &mut on_hit,
                );
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx512f") {
                    // SAFETY: `avx512f` was detected immediately above, and
                    // `codes.len() / code_len` bounds every code slice to `code_len`
                    // bytes, which is at least `count`.
                    unsafe {
                        scan_l2_u8_codes_avx512(
                            q_scaled,
                            codes,
                            code_len,
                            count,
                            factor,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: `avx2` and `fma` were detected immediately above, and
                    // `chunks_exact(code_len)` bounds every code slice to `code_len`
                    // bytes, which is at least `count`.
                    unsafe {
                        scan_l2_u8_codes_avx2(
                            q_scaled,
                            codes,
                            code_len,
                            count,
                            factor,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
            }

            let mut threshold = initial_threshold;
            let mut raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
            for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
                let raw_sq = l2_sq_f32_u8_scalar(q_scaled, &code[..count]);
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * factor).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, factor);
                    }
                }
            }
        }
    }

    /// Scan contiguous 8-bit codes whose decode slope varies per vector because
    /// each carries a renormalization scalar. The payload is still `n` bytes;
    /// the trailing two bytes are the f16 scalar, so the stride is `n + 2`.
    pub fn scan_l2_u8_scaled_codes<F>(
        &self,
        codes: &[u8],
        code_len: usize,
        initial_threshold: f32,
        mut on_hit: F,
    ) where
        F: FnMut(usize, f32) -> f32,
    {
        let count = self.rotated_query.len();
        if count == 0 || code_len < count + 2 {
            return;
        }
        let q = &self.rotated_query[..count];

        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory baseline on aarch64, and the caller
            // validated `code_len >= count + 2`.
            unsafe {
                scan_l2_u8_scaled_codes_neon(
                    q,
                    codes,
                    code_len,
                    count,
                    self.inv_scale,
                    self.encoder.offset,
                    self.inv_n,
                    initial_threshold,
                    &mut on_hit,
                );
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx512f") {
                    // SAFETY: `avx512f` was detected immediately above, and
                    // the caller validated `code_len >= count + 2`.
                    unsafe {
                        scan_l2_u8_scaled_codes_avx512(
                            q,
                            codes,
                            code_len,
                            count,
                            self.inv_scale,
                            self.encoder.offset,
                            self.inv_n,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: `avx2` and `fma` were detected immediately above,
                    // and the caller validated `code_len >= count + 2`.
                    unsafe {
                        scan_l2_u8_scaled_codes_avx2(
                            q,
                            codes,
                            code_len,
                            count,
                            self.inv_scale,
                            self.encoder.offset,
                            self.inv_n,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
            }

            let mut threshold = initial_threshold;
            let mut raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);
            for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
                let (payload, alpha) = split_u8_code(&code[..code_len], count);
                let step = alpha * self.inv_scale;
                let base = alpha * self.encoder.offset;
                let raw_sq = l2_sq_f32_u8_scaled_scalar(q, &payload[..count], step, base);
                if raw_sq <= raw_sq_threshold {
                    let dist = (raw_sq * self.inv_n).max(0.0).sqrt();
                    if dist.is_finite() && dist < threshold {
                        threshold = on_hit(local_id, dist);
                        raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);
                    }
                }
            }
        }
    }

    /// Scan contiguous 4-bit codes that index a fitted 16 level codebook.
    /// Cosine is invariant to the positive renormalization scalar; L2 applies
    /// it to the decoded values, so both paths share the per-code alpha.
    pub fn scan_l2_u4_levels_codes<F>(
        &self,
        codes: &[u8],
        code_len: usize,
        initial_threshold: f32,
        mut on_hit: F,
    ) where
        F: FnMut(usize, f32) -> f32,
    {
        let Some(levels) = self.encoder.level_codebook() else {
            return;
        };
        let n = self.rotated_query.len();
        let packed_len = n.div_ceil(2);
        if n == 0 || code_len < packed_len + 2 {
            return;
        }
        let is_cosine = matches!(
            self.metric,
            VectorMetric::Cosine | VectorMetric::InnerProduct
        );
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        if let Some((shift, scale)) = self.encoder.calibration_slices() {
            self.scan_l2_u4_calibrated_codes(
                codes,
                code_len,
                initial_threshold,
                levels,
                shift,
                scale,
                on_hit,
            );
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if !is_cosine && levels.len() >= 16 {
            if let Some(ref fast) = self.fast_u4 {
                if is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vnni")
                {
                    unsafe {
                        scan_l2_u4_levels_fastscan_avx512(
                            fast,
                            &self.rotated_query,
                            codes,
                            code_len,
                            self.encoder.dim,
                            levels,
                            self.q_norm_sq,
                            self.inv_n,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
                if use_avx2 {
                    unsafe {
                        scan_l2_u4_levels_fastscan_avx2(
                            fast,
                            &self.rotated_query,
                            codes,
                            code_len,
                            self.encoder.dim,
                            levels,
                            self.q_norm_sq,
                            self.inv_n,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
            }
            if use_avx2 {
                unsafe {
                    scan_l2_u4_levels_codes_avx2(
                        &self.rotated_query,
                        codes,
                        code_len,
                        packed_len,
                        self.encoder.dim,
                        levels,
                        self.inv_n,
                        initial_threshold,
                        &mut on_hit,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if !is_cosine && levels.len() >= 16 {
            if let Some(ref fast) = self.fast_u4 {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    unsafe {
                        scan_l2_u4_levels_fastscan_dotprod(
                            fast,
                            &self.rotated_query,
                            codes,
                            code_len,
                            self.encoder.dim,
                            levels,
                            self.q_norm_sq,
                            self.inv_n,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
                unsafe {
                    scan_l2_u4_levels_fastscan_neon(
                        fast,
                        &self.rotated_query,
                        codes,
                        code_len,
                        self.encoder.dim,
                        levels,
                        self.q_norm_sq,
                        self.inv_n,
                        initial_threshold,
                        &mut on_hit,
                    );
                }
                return;
            }
            unsafe {
                scan_l2_u4_levels_codes_neon(
                    &self.rotated_query,
                    codes,
                    code_len,
                    packed_len,
                    self.encoder.dim,
                    levels,
                    self.inv_n,
                    initial_threshold,
                    &mut on_hit,
                );
            }
            return;
        }
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);

        for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
            let (nibble_bytes, alpha) =
                split_u4_code(&code[..code_len], packed_len, self.encoder.dim);
            let dist = if is_cosine {
                let (dot, v_norm_sq) = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx2 {
                            // SAFETY: `avx2` and `fma` were detected above.
                            unsafe {
                                dot_norm_f32_u4_levels_avx2(
                                    &self.rotated_query,
                                    nibble_bytes,
                                    levels,
                                    alpha,
                                )
                            }
                        } else {
                            dot_norm_f32_u4_levels_scalar(
                                &self.rotated_query,
                                nibble_bytes,
                                levels,
                                alpha,
                            )
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        dot_norm_f32_u4_levels_scalar(
                            &self.rotated_query,
                            nibble_bytes,
                            levels,
                            alpha,
                        )
                    }
                };
                if self.metric == VectorMetric::InnerProduct {
                    // True MIPS ranking (issue #150): higher dot wins, so the
                    // distance is negative dot; Cosine keeps the angular conversion.
                    -dot
                } else {
                    let denom = (self.q_norm_sq * v_norm_sq).sqrt();
                    if denom > 1e-12 {
                        (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
                    } else {
                        1.0
                    }
                }
            } else {
                let raw_sq = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx2 {
                            // SAFETY: `avx2` and `fma` were detected above.
                            unsafe {
                                l2_sq_f32_u4_levels_avx2(
                                    &self.rotated_query,
                                    nibble_bytes,
                                    levels,
                                    alpha,
                                )
                            }
                        } else {
                            l2_sq_f32_u4_levels_scalar(
                                &self.rotated_query,
                                nibble_bytes,
                                levels,
                                alpha,
                            )
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        l2_sq_f32_u4_levels_scalar(&self.rotated_query, nibble_bytes, levels, alpha)
                    }
                };
                if raw_sq > raw_sq_threshold {
                    continue;
                }
                (raw_sq * self.inv_n).max(0.0).sqrt()
            };
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
                raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);
            }
        }
    }

    /// Batch scan for calibrated TQ4 codes, where the decoded value is
    /// `alpha * (levels[code] * scale[i] + shift[i])`.
    fn scan_l2_u4_calibrated_codes<F>(
        &self,
        codes: &[u8],
        code_len: usize,
        initial_threshold: f32,
        levels: &[f32],
        shift: &[f32],
        scale: &[f32],
        mut on_hit: F,
    ) where
        F: FnMut(usize, f32) -> f32,
    {
        let n = self.rotated_query.len();
        let packed_len = n.div_ceil(2);
        if n == 0 || code_len < packed_len + 2 {
            return;
        }
        let is_cosine = matches!(
            self.metric,
            VectorMetric::Cosine | VectorMetric::InnerProduct
        );
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(target_arch = "x86_64")]
        if !is_cosine && levels.len() >= 16 {
            if let Some(ref fast) = self.fast_u4
                && !fast.s2e_u8.is_empty()
            {
                if is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vnni")
                {
                    unsafe {
                        scan_l2_u4_calibrated_fastscan_avx512(
                            fast,
                            &self.rotated_query,
                            codes,
                            code_len,
                            self.encoder.dim,
                            levels,
                            shift,
                            scale,
                            self.q_norm_sq,
                            self.inv_n,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
                if use_avx2 {
                    unsafe {
                        scan_l2_u4_calibrated_fastscan_avx2(
                            fast,
                            &self.rotated_query,
                            codes,
                            code_len,
                            self.encoder.dim,
                            levels,
                            shift,
                            scale,
                            self.q_norm_sq,
                            self.inv_n,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
            }
            if use_avx2 {
                unsafe {
                    scan_l2_u4_calibrated_codes_avx2(
                        &self.rotated_query,
                        codes,
                        code_len,
                        packed_len,
                        self.encoder.dim,
                        levels,
                        shift,
                        scale,
                        self.inv_n,
                        initial_threshold,
                        &mut on_hit,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if !is_cosine && levels.len() >= 16 {
            if let Some(ref fast) = self.fast_u4
                && !fast.s2e_u8.is_empty()
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    unsafe {
                        scan_l2_u4_calibrated_fastscan_dotprod(
                            fast,
                            &self.rotated_query,
                            codes,
                            code_len,
                            self.encoder.dim,
                            levels,
                            shift,
                            scale,
                            self.q_norm_sq,
                            self.inv_n,
                            initial_threshold,
                            &mut on_hit,
                        );
                    }
                    return;
                }
                unsafe {
                    scan_l2_u4_calibrated_fastscan_neon(
                        fast,
                        &self.rotated_query,
                        codes,
                        code_len,
                        self.encoder.dim,
                        levels,
                        shift,
                        scale,
                        self.q_norm_sq,
                        self.inv_n,
                        initial_threshold,
                        &mut on_hit,
                    );
                }
                return;
            }
            unsafe {
                scan_l2_u4_calibrated_codes_neon(
                    &self.rotated_query,
                    codes,
                    code_len,
                    packed_len,
                    self.encoder.dim,
                    levels,
                    shift,
                    scale,
                    self.inv_n,
                    initial_threshold,
                    &mut on_hit,
                );
            }
            return;
        }
        let mut threshold = initial_threshold;
        let mut raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);

        for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
            let (nibble_bytes, alpha) =
                split_u4_code(&code[..code_len], packed_len, self.encoder.dim);
            let dist = if is_cosine {
                let (dot, v_norm_sq) = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx2 {
                            // SAFETY: `avx2` and `fma` were detected above.
                            unsafe {
                                dot_norm_f32_u4_calibrated_avx2(
                                    &self.rotated_query,
                                    nibble_bytes,
                                    levels,
                                    alpha,
                                    shift,
                                    scale,
                                )
                            }
                        } else {
                            dot_norm_f32_u4_calibrated_scalar(
                                &self.rotated_query,
                                nibble_bytes,
                                levels,
                                alpha,
                                shift,
                                scale,
                            )
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        dot_norm_f32_u4_calibrated_scalar(
                            &self.rotated_query,
                            nibble_bytes,
                            levels,
                            alpha,
                            shift,
                            scale,
                        )
                    }
                };
                if self.metric == VectorMetric::InnerProduct {
                    // True MIPS ranking (issue #150): higher dot wins, so the
                    // distance is negative dot; Cosine keeps the angular conversion.
                    -dot
                } else {
                    let denom = (self.q_norm_sq * v_norm_sq).sqrt();
                    if denom > 1e-12 {
                        (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
                    } else {
                        1.0
                    }
                }
            } else {
                let raw_sq = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx2 {
                            // SAFETY: `avx2` and `fma` were detected above.
                            unsafe {
                                l2_sq_f32_u4_calibrated_avx2(
                                    &self.rotated_query,
                                    nibble_bytes,
                                    levels,
                                    alpha,
                                    shift,
                                    scale,
                                )
                            }
                        } else {
                            l2_sq_f32_u4_calibrated_scalar(
                                &self.rotated_query,
                                nibble_bytes,
                                levels,
                                alpha,
                                shift,
                                scale,
                            )
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        l2_sq_f32_u4_calibrated_scalar(
                            &self.rotated_query,
                            nibble_bytes,
                            levels,
                            alpha,
                            shift,
                            scale,
                        )
                    }
                };
                if raw_sq > raw_sq_threshold {
                    continue;
                }
                (raw_sq * self.inv_n).max(0.0).sqrt()
            };
            if dist.is_finite() && dist < threshold {
                threshold = on_hit(local_id, dist);
                raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);
            }
        }
    }

    /// Unified SIMD-accelerated batch scan over contiguous BenoQuant codes
    /// (8-bit and 4-bit, L2 and Cosine/IP). Uses hoisted AVX2+FMA on x86_64
    /// and native NEON on aarch64 (Apple Silicon / AWS Graviton), pruning L2
    /// candidates in squared space before `sqrt`.
    pub fn scan_codes<F>(
        &self,
        codes: &[u8],
        code_len: usize,
        initial_threshold: f32,
        mut on_hit: F,
    ) where
        F: FnMut(usize, f32) -> f32,
    {
        if code_len == 0 || self.rotated_query.is_empty() {
            return;
        }
        if self.is_fast_l2_u8() {
            self.scan_l2_u8_codes(codes, code_len, initial_threshold, on_hit);
            return;
        }

        let n = self.rotated_query.len();
        let is_cosine = matches!(
            self.metric,
            VectorMetric::Cosine | VectorMetric::InnerProduct
        );
        if self.encoder.bits == 4 && self.encoder.has_levels() {
            self.scan_l2_u4_levels_codes(codes, code_len, initial_threshold, on_hit);
            return;
        }
        if self.encoder.bits != 4 && self.encoder.has_renorm() && !is_cosine {
            self.scan_l2_u8_scaled_codes(codes, code_len, initial_threshold, on_hit);
            return;
        }

        let mut threshold = initial_threshold;

        #[cfg(target_arch = "aarch64")]
        {
            if self.encoder.bits == 4 {
                let packed_len = n.div_ceil(2);
                if is_cosine {
                    // SAFETY: NEON is mandatory baseline on aarch64 and `packed_len <= code_len`.
                    unsafe {
                        scan_dot_norm_u4_codes_neon(
                            &self.rotated_query,
                            codes,
                            code_len,
                            packed_len,
                            self.encoder.dim,
                            self.inv_scale,
                            self.encoder.offset,
                            self.q_norm_sq,
                            self.metric == VectorMetric::InnerProduct,
                            threshold,
                            &mut on_hit,
                        );
                    }
                } else {
                    let mut raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);
                    for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
                        let (nibble_bytes, alpha) =
                            split_u4_code(code, packed_len, self.encoder.dim);
                        let step = alpha * self.inv_scale;
                        let base = alpha * self.encoder.offset;
                        // SAFETY: NEON is mandatory baseline on aarch64.
                        let raw_sq = unsafe {
                            l2_sq_f32_u4_neon(&self.rotated_query, nibble_bytes, step, base)
                        };
                        if raw_sq <= raw_sq_threshold {
                            let dist = (raw_sq * self.inv_n).max(0.0).sqrt();
                            if dist.is_finite() && dist < threshold {
                                threshold = on_hit(local_id, dist);
                                raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);
                            }
                        }
                    }
                }
            } else if is_cosine {
                let count = n.min(code_len);
                let rq = &self.rotated_query[..count];
                // SAFETY: NEON is mandatory baseline on aarch64 and `count <= code_len`.
                unsafe {
                    scan_dot_norm_u8_codes_neon(
                        rq,
                        codes,
                        code_len,
                        count,
                        self.inv_scale,
                        self.encoder.offset,
                        self.q_norm_sq,
                        self.metric == VectorMetric::InnerProduct,
                        threshold,
                        &mut on_hit,
                    );
                }
            } else {
                for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
                    let dist = self.distance(code);
                    if dist < threshold {
                        threshold = on_hit(local_id, dist);
                    }
                }
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2 = false;

            if self.encoder.bits == 4 {
                let packed_len = n.div_ceil(2);
                if is_cosine {
                    if use_avx2 {
                        #[cfg(target_arch = "x86_64")]
                        {
                            // SAFETY: `avx2` and `fma` were verified above.
                            unsafe {
                                scan_dot_norm_u4_codes_avx2(
                                    &self.rotated_query,
                                    codes,
                                    code_len,
                                    packed_len,
                                    self.encoder.dim,
                                    self.inv_scale,
                                    self.encoder.offset,
                                    self.q_norm_sq,
                                    self.metric == VectorMetric::InnerProduct,
                                    threshold,
                                    &mut on_hit,
                                );
                            }
                            return;
                        }
                    }
                } else {
                    let mut raw_sq_threshold = raw_sq_threshold_for(threshold, self.inv_n);
                    if use_avx2 {
                        #[cfg(target_arch = "x86_64")]
                        {
                            for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
                                let (nibble_bytes, alpha) =
                                    split_u4_code(code, packed_len, self.encoder.dim);
                                let step = alpha * self.inv_scale;
                                let base = alpha * self.encoder.offset;
                                // SAFETY: `avx2` and `fma` were verified above.
                                let raw_sq = unsafe {
                                    l2_sq_f32_u4_avx2(&self.rotated_query, nibble_bytes, step, base)
                                };
                                if raw_sq <= raw_sq_threshold {
                                    let dist = (raw_sq * self.inv_n).max(0.0).sqrt();
                                    if dist.is_finite() && dist < threshold {
                                        threshold = on_hit(local_id, dist);
                                        raw_sq_threshold =
                                            raw_sq_threshold_for(threshold, self.inv_n);
                                    }
                                }
                            }
                            return;
                        }
                    }
                }
            } else if is_cosine {
                #[cfg(target_arch = "x86_64")]
                {
                    let count = n.min(code_len);
                    let rq = &self.rotated_query[..count];
                    let is_ip = self.metric == VectorMetric::InnerProduct;
                    if is_x86_feature_detected!("avx512f") {
                        // SAFETY: `avx512f` verified above and `count <= code_len`.
                        unsafe {
                            scan_dot_norm_u8_codes_avx512(
                                rq,
                                codes,
                                code_len,
                                count,
                                self.inv_scale,
                                self.encoder.offset,
                                self.q_norm_sq,
                                is_ip,
                                threshold,
                                &mut on_hit,
                            );
                        }
                        return;
                    }
                    if use_avx2 {
                        // SAFETY: `avx2` and `fma` were verified above and `count <= code_len`.
                        unsafe {
                            scan_dot_norm_u8_codes_avx2(
                                rq,
                                codes,
                                code_len,
                                count,
                                self.inv_scale,
                                self.encoder.offset,
                                self.q_norm_sq,
                                is_ip,
                                threshold,
                                &mut on_hit,
                            );
                        }
                        return;
                    }
                }
            }

            // Portable scalar fallback for non-AVX2/non-aarch64 hosts.
            for (local_id, code) in codes.chunks_exact(code_len).enumerate() {
                let dist = self.distance(code);
                if dist < threshold {
                    threshold = on_hit(local_id, dist);
                }
            }
        }
    }
}

impl Quantizer for BenoQuantEncoder {
    fn encode(&self, vector: &[f32]) -> Vec<u8> {
        let mut rotated = vector.to_vec();
        if self.metric == VectorMetric::Cosine {
            let norm = rotated.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for x in &mut rotated {
                    *x *= inv;
                }
            } else if !rotated.is_empty() {
                let inv_sqrt_d = 1.0 / (rotated.len() as f32).sqrt();
                rotated.fill(inv_sqrt_d);
            }
        }
        rotated.resize(self.padded_dim(), 0.0);
        self.forward_rotate(&mut rotated);
        self.apply_calibration_forward(&mut rotated);

        let max_val = ((1 << self.bits) - 1) as f32;
        let quantized: Vec<u8> = if let Some(levels) = self.level_codebook() {
            // Nearest of 16 sorted levels. Midpoint boundaries give the
            // minimum distance partition for the fitted codebook.
            let bounds: [f32; 15] = std::array::from_fn(|i| (levels[i] + levels[i + 1]) * 0.5);
            rotated
                .iter()
                .map(|&val| bounds.partition_point(|&b| b < val) as u8)
                .collect()
        } else {
            rotated
                .iter()
                .map(|&val| {
                    let q = ((val - self.offset) * self.scale).round();
                    q.clamp(0.0, max_val) as u8
                })
                .collect()
        };

        let alpha_bytes = if self.has_renorm() {
            // Least-squares length renormalization: alpha = <y, y_hat> / ||y_hat||^2.
            // TQ4 has always carried this; the blocked format carries it at 8 bit
            // too, where uniform quantization otherwise shrinks every vector.
            let mut dot = 0.0f32;
            let mut norm_sq = 0.0f32;
            if let Some(levels) = self.level_codebook() {
                for (&y, &q) in rotated.iter().zip(quantized.iter()) {
                    let y_hat = levels[q as usize];
                    dot += y * y_hat;
                    norm_sq += y_hat * y_hat;
                }
            } else {
                let inv_scale = 1.0 / self.scale;
                for (&y, &q) in rotated.iter().zip(quantized.iter()) {
                    let y_hat = (q as f32 * inv_scale) + self.offset;
                    dot += y * y_hat;
                    norm_sq += y_hat * y_hat;
                }
            }
            let alpha = if norm_sq > 1e-12 {
                (dot / norm_sq).clamp(0.01, 100.0)
            } else {
                1.0
            };
            Some(f32_to_f16_bytes(alpha))
        } else {
            None
        };

        if self.bits == 4 {
            // Pack two 4-bit nibbles into one byte.
            let mut packed = Vec::with_capacity(self.packed_len());
            for chunk in quantized.chunks(2) {
                let low = chunk[0] & 0x0F;
                let high = if chunk.len() > 1 { chunk[1] & 0x0F } else { 0 };
                packed.push(low | (high << 4));
            }
            if let Some(alpha_bytes) = alpha_bytes {
                packed.extend_from_slice(&alpha_bytes);
            }
            packed
        } else {
            let mut packed = quantized;
            if let Some(alpha_bytes) = alpha_bytes {
                packed.extend_from_slice(&alpha_bytes);
            }
            packed
        }
    }

    fn decode(&self, bytes: &[u8]) -> Vec<f32> {
        let n = self.padded_dim();
        let mut rotated: Vec<f32> = if self.bits == 4 {
            let (nibble_bytes, alpha) = split_u4_code(bytes, n.div_ceil(2), self.dim);
            let mut out = Vec::with_capacity(nibble_bytes.len() * 2);
            if let Some(levels) = self.level_codebook() {
                for &b in nibble_bytes {
                    out.push(levels[(b & 0x0F) as usize] * alpha);
                    out.push(levels[((b >> 4) & 0x0F) as usize] * alpha);
                }
            } else {
                for &b in nibble_bytes {
                    out.push((((b & 0x0F) as f32 / self.scale) + self.offset) * alpha);
                    out.push(((((b >> 4) & 0x0F) as f32 / self.scale) + self.offset) * alpha);
                }
            }
            out
        } else if self.has_renorm() {
            let (code, alpha) = split_u8_code(bytes, n);
            code[..n.min(code.len())]
                .iter()
                .map(|&b| (((b as f32) / self.scale) + self.offset) * alpha)
                .collect()
        } else {
            bytes[..n.min(bytes.len())]
                .iter()
                .map(|&b| ((b as f32) / self.scale) + self.offset)
                .collect()
        };
        rotated.resize(n, 0.0);
        self.apply_calibration_inverse(&mut rotated);
        self.inverse_rotate(&mut rotated);

        // Truncate to original dimension
        rotated.truncate(self.dim);
        rotated
    }

    fn distance_adc(&self, query_f32: &[f32], encoded: &[u8]) -> f32 {
        self.prepare_query(query_f32, self.metric).distance(encoded)
    }

    fn name(&self) -> String {
        format!("benoquant_{}bit", self.bits)
    }

    fn bits(&self) -> usize {
        self.bits
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

/// Fast Walsh-Hadamard Transform (FWHT) - Portable Implementation
pub fn fwht(data: &mut [f32]) {
    let n = data.len();
    if !n.is_power_of_two() {
        return;
    }

    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(h * 2) {
            for j in i..i + h {
                let x = data[j];
                let y = data[j + h];
                data[j] = x + y;
                data[j + h] = x - y;
            }
        }
        h <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rademacher_sign_balance() {
        let count = 1024;
        let pos = (0..count).filter(|&i| rademacher_sign(i) > 0.0).count();
        let neg = count - pos;
        let diff = (pos as isize - neg as isize).abs();
        // Over 1024 dimensions, difference between +1 and -1 should be less than 80 (~5%)
        assert!(
            diff < 80,
            "Rademacher signs should be approximately balanced: pos={}, neg={}",
            pos,
            neg
        );
    }

    #[test]
    fn test_dc_spike_elimination() {
        // Create a non-negative domain vector (e.g. all 1.0s, dimension 1024)
        let dim = 1024;
        let non_negative = vec![1.0f32; dim];

        // 1. Unmodulated FWHT produces massive coordinate-0 DC spike
        let mut unmodulated = non_negative.clone();
        fwht(&mut unmodulated);
        assert_eq!(unmodulated[0], 1024.0);
        for &v in &unmodulated[1..] {
            assert_eq!(v, 0.0);
        }

        // 2. Rademacher-modulated FWHT distributes energy isotropically
        let mut modulated = non_negative.clone();
        for (j, v) in modulated.iter_mut().enumerate() {
            *v *= rademacher_sign(j);
        }
        fwht(&mut modulated);

        // Modulated coordinate 0 should no longer be 1024.0! It should be scaled O(sqrt(d))
        assert!(
            modulated[0].abs() < 100.0,
            "Modulated coordinate 0 should be bounded by O(sqrt(d)), got {}",
            modulated[0]
        );
    }

    #[test]
    fn test_benoquant_cosine_monotonicity() {
        let dim = 64;
        let mut rng_state: u64 = 42;
        let mut rand_f32 = || {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng_state >> 33) as f32 / (1u32 << 31) as f32) - 1.0
        };

        let mut vectors: Vec<Vec<f32>> = Vec::new();
        for _ in 0..200 {
            let scale = 1.0 + rand_f32().abs() * 10.0;
            let v: Vec<f32> = (0..dim).map(|_| rand_f32() * scale).collect();
            vectors.push(v);
        }

        let encoder = BenoQuantEncoder::train(&vectors, 8, VectorMetric::Cosine).unwrap();
        assert_eq!(encoder.metric, VectorMetric::Cosine);

        let encoded: Vec<Vec<u8>> = vectors.iter().map(|v| encoder.encode(v)).collect();

        let q: Vec<f32> = (0..dim).map(|_| rand_f32() * 5.0).collect();

        let mut exact_dists: Vec<(usize, f32)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (i, crate::core::index::distance::cosine_distance(&q, v)))
            .collect();
        exact_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let exact_top10: std::collections::HashSet<usize> =
            exact_dists.iter().take(10).map(|(i, _)| *i).collect();

        let mut bq_dists: Vec<(usize, f32)> = encoded
            .iter()
            .enumerate()
            .map(|(i, v)| (i, encoder.distance_adc(&q, v)))
            .collect();
        bq_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let bq_top10: std::collections::HashSet<usize> =
            bq_dists.iter().take(10).map(|(i, _)| *i).collect();

        let overlap = exact_top10.intersection(&bq_top10).count();
        assert!(
            overlap >= 8,
            "BenoQuant Cosine top-10 overlap should be >= 8, got {}",
            overlap
        );
    }

    #[test]
    fn test_benoquant_4bit_recall_monotonicity() {
        let dim = 64;
        let mut rng_state: u64 = 12345;
        let mut rand_f32 = || {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng_state >> 33) as f32 / (1u32 << 31) as f32) - 1.0
        };

        let mut vectors: Vec<Vec<f32>> = Vec::new();
        for _ in 0..200 {
            let scale = 1.0 + rand_f32().abs() * 5.0;
            let v: Vec<f32> = (0..dim).map(|_| rand_f32() * scale).collect();
            vectors.push(v);
        }

        let encoder = BenoQuantEncoder::train(&vectors, 4, VectorMetric::L2).unwrap();
        assert_eq!(encoder.bits, 4);

        let encoded: Vec<Vec<u8>> = vectors.iter().map(|v| encoder.encode(v)).collect();
        // 64 dimensions / 2 nibbles per byte + 2 bytes f16 scalar = 34 bytes
        assert_eq!(encoded[0].len(), dim / 2 + 2);

        let q: Vec<f32> = (0..dim).map(|_| rand_f32() * 3.0).collect();

        let mut exact_dists: Vec<(usize, f32)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (i, crate::core::index::distance::l2_distance(&q, v)))
            .collect();
        exact_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let exact_top10: std::collections::HashSet<usize> =
            exact_dists.iter().take(10).map(|(i, _)| *i).collect();

        let q_encoded = encoder.encode(&q);
        assert_eq!(q_encoded.len(), dim / 2 + 2);

        let prep = encoder.prepare_query(&q, VectorMetric::L2);

        let mut bq_dists: Vec<(usize, f32)> = encoded
            .iter()
            .enumerate()
            .map(|(i, v)| (i, prep.distance(v)))
            .collect();
        bq_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let bq_top10: std::collections::HashSet<usize> =
            bq_dists.iter().take(10).map(|(i, _)| *i).collect();

        let overlap = exact_top10.intersection(&bq_top10).count();
        assert!(
            overlap >= 6,
            "BenoQuant 4-bit L2 top-10 overlap should be >= 6 (got {})",
            overlap
        );
    }

    #[test]
    fn test_benoquant_adc_calibrated_l2_and_out_of_range_query() {
        let dim = 8;
        let seg1: Vec<Vec<f32>> = vec![vec![0.0; dim], vec![25.0; dim], vec![50.0; dim]];
        let seg2: Vec<Vec<f32>> = vec![vec![194.0; dim], vec![197.0; dim], vec![200.0; dim]];
        let query = vec![197.0f32; dim];

        for bits in [8usize, 4usize] {
            let enc1 = BenoQuantEncoder::train(&seg1, bits, VectorMetric::L2).unwrap();
            let enc2 = BenoQuantEncoder::train(&seg2, bits, VectorMetric::L2).unwrap();

            let code_0 = enc1.encode(&seg1[0]);
            let code_50 = enc1.encode(&seg1[2]);
            let code_197 = enc2.encode(&seg2[1]);

            let prep1 = enc1.prepare_query(&query, VectorMetric::L2);
            let d_0 = prep1.distance(&code_0);
            let d_50 = prep1.distance(&code_50);
            let d_197 = enc2
                .prepare_query(&query, VectorMetric::L2)
                .distance(&code_197);

            let expected_50 = (197.0 - 50.0) * (dim as f32).sqrt();
            let tol_far = if bits == 8 { 5.0 } else { 35.0 };
            let max_exact = if bits == 8 { 3.0 } else { 45.0 };
            assert!(
                (d_50 - expected_50).abs() < tol_far,
                "bits={bits}: out-of-range query to [50; 8] must stay calibrated near {expected_50}, got {d_50}"
            );
            assert!(
                d_50 < d_0,
                "bits={bits}: out-of-range ordering [50; 8] ({d_50}) must beat [0; 8] ({d_0})"
            );
            assert!(
                d_197 < max_exact,
                "bits={bits}: exact match [197; 8] must score < {max_exact}, got {d_197}"
            );
            assert!(
                d_197 < d_50,
                "bits={bits}: exact match {d_197} must beat out-of-range neighbor {d_50}"
            );
        }
    }

    /// Issue #150 conformance: on an unnormalized corpus declared as
    /// inner_product, the quantized scan must rank by true dot product so
    /// Stage 1 and the exact Stage 2 rescore agree. The pre-fix behavior
    /// ranked by cosine here, which scrambles the top-k against the rescore
    /// whenever vector norms vary.
    #[test]
    fn test_benoquant_scan_inner_product_ranks_by_true_dot() {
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
        let enc = BenoQuantEncoder::train(&vectors, 8, VectorMetric::InnerProduct).unwrap();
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
            "TQ8 IP scan top-10 overlaps exact IP top-10 in only {overlap}/10; \
             the scan is not ranking by true dot product (scan={scan_ids:?} exact={exact_ids:?})"
        );
    }

    #[test]
    fn test_benoquant_adc_cosine() {
        let dim = 16;
        let mut rng_state: u64 = 99;
        let mut rand_f32 = || {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng_state >> 33) as f32 / (1u32 << 31) as f32) - 1.0
        };
        let vectors: Vec<Vec<f32>> = (0..100)
            .map(|_| (0..dim).map(|_| rand_f32() * 5.0).collect())
            .collect();
        let enc = BenoQuantEncoder::train(&vectors, 8, VectorMetric::Cosine).unwrap();
        let q = vectors[7].clone();
        let prep = enc.prepare_query(&q, VectorMetric::Cosine);
        let self_dist = prep.distance(&enc.encode(&q));
        assert!(self_dist < 0.02, "self cosine distance got {self_dist}");

        let opp: Vec<f32> = q.iter().map(|x| -x).collect();
        let opp_dist = prep.distance(&enc.encode(&opp));
        assert!(
            opp_dist > 1.8,
            "opposite cosine distance should be ~2.0, got {opp_dist}"
        );
    }

    #[test]
    fn test_scan_l2_u8_codes_matches_distance() {
        for dim in [12usize, 16, 128] {
            let mut rng_state: u64 = 12345 + dim as u64;
            let mut rand_f32 = || {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng_state >> 33) as f32 / (1u32 << 31) as f32) * 10.0 - 5.0
            };
            let vectors: Vec<Vec<f32>> = (0..64)
                .map(|_| (0..dim).map(|_| rand_f32()).collect())
                .collect();
            let enc = BenoQuantEncoder::train(&vectors, 8, VectorMetric::L2).unwrap();
            let encoded: Vec<Vec<u8>> = vectors.iter().map(|v| enc.encode(v)).collect();
            let code_len = encoded[0].len();
            let mut flat = Vec::with_capacity(encoded.len() * code_len);
            for c in &encoded {
                flat.extend_from_slice(c);
            }

            let q = vectors[13].clone();
            let prep = enc.prepare_query(&q, VectorMetric::L2);
            assert!(prep.is_fast_l2_u8());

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
                    "dim={dim} id={id}: batch scan {dist} != ref {ref_dist}"
                );
            }

            // Legacy v0.19.0 Blocked8 TQ8 with renorm=true must still take the scaled path cleanly.
            let mut enc_renorm = enc.clone();
            enc_renorm.renorm = Some(true);
            let encoded_renorm: Vec<Vec<u8>> =
                vectors.iter().map(|v| enc_renorm.encode(v)).collect();
            let renorm_len = encoded_renorm[0].len();
            let mut flat_renorm = Vec::with_capacity(encoded_renorm.len() * renorm_len);
            for c in &encoded_renorm {
                flat_renorm.extend_from_slice(c);
            }
            let prep_renorm = enc_renorm.prepare_query(&q, VectorMetric::L2);
            assert!(!prep_renorm.is_fast_l2_u8());
            let mut scanned_renorm = Vec::new();
            prep_renorm.scan_codes(&flat_renorm, renorm_len, f32::INFINITY, |id, dist| {
                scanned_renorm.push((id, dist));
                f32::INFINITY
            });
            assert_eq!(scanned_renorm.len(), vectors.len());
            for (id, dist) in scanned_renorm {
                let ref_dist = prep_renorm.distance(&encoded_renorm[id]);
                assert!(
                    (dist - ref_dist).abs() < 1e-3,
                    "renorm dim={dim} id={id}: batch scan {dist} != ref {ref_dist}"
                );
            }
        }
    }

    #[test]
    fn test_scan_codes_tq4_and_cosine_match_distance() {
        for dim in [12usize, 16, 128] {
            let mut rng_state: u64 = 54321 + dim as u64;
            let mut rand_f32 = || {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng_state >> 33) as f32 / (1u32 << 31) as f32) * 10.0 - 5.0
            };
            let vectors: Vec<Vec<f32>> = (0..48)
                .map(|_| (0..dim).map(|_| rand_f32()).collect())
                .collect();
            let q = vectors[9].clone();

            for (bits, metric) in [
                (4usize, VectorMetric::L2),
                (4usize, VectorMetric::Cosine),
                (8usize, VectorMetric::Cosine),
            ] {
                let enc = BenoQuantEncoder::train(&vectors, bits, metric).unwrap();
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
                let n = prep.rotated_query.len();
                let packed_len = n.div_ceil(2);
                for (id, dist) in scanned {
                    let code = &encoded[id];
                    let ref_dist = prep.distance(code);
                    // Independent scalar reference (never shares SIMD codegen with
                    // `distance()` or `scan_codes()`).
                    let scalar_ref = if bits == 4 {
                        let (nb, alpha) = split_u4_code(code, packed_len, enc.dim);
                        let levels = enc.level_codebook();
                        let step = alpha * prep.inv_scale;
                        let base = alpha * enc.offset;
                        let dec = |nib: u8| match levels {
                            Some(l) => l[nib as usize] * alpha,
                            None => (nib as f32) * step + base,
                        };
                        if metric == VectorMetric::Cosine {
                            let (mut dot, mut v2, mut idx) = (0.0f32, 0.0f32, 0usize);
                            for &b in nb {
                                if idx >= n {
                                    break;
                                }
                                let lo = dec(b & 0x0F);
                                dot += prep.rotated_query[idx] * lo;
                                v2 += lo * lo;
                                idx += 1;
                                if idx < n {
                                    let hi = dec((b >> 4) & 0x0F);
                                    dot += prep.rotated_query[idx] * hi;
                                    v2 += hi * hi;
                                    idx += 1;
                                }
                            }
                            let denom = (prep.q_norm_sq * v2).sqrt();
                            if denom > 1e-12 {
                                (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
                            } else {
                                1.0
                            }
                        } else {
                            let (mut sq, mut idx) = (0.0f32, 0usize);
                            for &b in nb {
                                if idx >= n {
                                    break;
                                }
                                let d0 = prep.rotated_query[idx] - dec(b & 0x0F);
                                sq += d0 * d0;
                                idx += 1;
                                if idx < n {
                                    let d1 = prep.rotated_query[idx] - dec((b >> 4) & 0x0F);
                                    sq += d1 * d1;
                                    idx += 1;
                                }
                            }
                            (sq * prep.inv_n).max(0.0).sqrt()
                        }
                    } else {
                        let count = n.min(code.len());
                        let (mut dot, mut v2) = (0.0f32, 0.0f32);
                        for (&rq, &e) in prep.rotated_query[..count].iter().zip(&code[..count]) {
                            let dec = (e as f32) * prep.inv_scale + enc.offset;
                            dot += rq * dec;
                            v2 += dec * dec;
                        }
                        let denom = (prep.q_norm_sq * v2).sqrt();
                        if denom > 1e-12 {
                            (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
                        } else {
                            1.0
                        }
                    };
                    assert!(
                        (dist - ref_dist).abs() < 1e-3 && (dist - scalar_ref).abs() < 1e-3,
                        "bits={bits} metric={metric:?} dim={dim} id={id}: scan={dist}, dist={ref_dist}, scalar={scalar_ref}"
                    );
                }
            }
        }
    }

    /// The 8-bit L2 scan path now decodes through a per-vector renormalization
    /// scalar, so the batch scan must agree with both the single-code ADC path
    /// and a decode-then-Euclidean reference that shares no kernel with either.
    #[test]
    fn test_scan_codes_tq8_l2_scaled_matches_distance() {
        for dim in [8usize, 12, 100, 768] {
            let mut rng_state: u64 = 7777 + dim as u64;
            let mut rand_f32 = || {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng_state >> 33) as f32 / (1u32 << 31) as f32) * 10.0 - 5.0
            };
            let vectors: Vec<Vec<f32>> = (0..32)
                .map(|_| (0..dim).map(|_| rand_f32()).collect())
                .collect();
            let enc = BenoQuantEncoder::train(&vectors, 8, VectorMetric::L2).unwrap();
            let encoded: Vec<Vec<u8>> = vectors.iter().map(|v| enc.encode(v)).collect();
            assert_eq!(enc.rotation, RotationKind::Blocked8);
            assert_eq!(encoded[0].len(), enc.packed_len());

            let q = vectors[5].clone();
            let prep = enc.prepare_query(&q, VectorMetric::L2);
            let code_len = encoded[0].len();
            let mut flat = Vec::with_capacity(encoded.len() * code_len);
            for c in &encoded {
                flat.extend_from_slice(c);
            }

            let mut scanned = Vec::new();
            prep.scan_codes(&flat, code_len, f32::INFINITY, |id, dist| {
                scanned.push((id, dist));
                f32::INFINITY
            });
            assert_eq!(scanned.len(), vectors.len());

            for (id, dist) in scanned {
                let decoded = enc.decode(&encoded[id]);
                let euclid = crate::core::index::distance::l2_distance(&q, &decoded);
                let adc = prep.distance(&encoded[id]);
                assert!(
                    (dist - adc).abs() < 1e-3,
                    "dim={dim} id={id}: scan {dist} != adc {adc}"
                );
                assert!(
                    (dist - euclid).abs() < 0.05 * (1.0 + euclid),
                    "dim={dim} id={id}: scan {dist} != decode reference {euclid}"
                );
            }
        }
    }

    /// The power-of-two padding is gone for the blocked format. Stride is
    /// `ceil(dim/8) * bits / 8` (plus the two-byte scalar for 4-bit codes), and
    /// it must match the bytes `encode` actually produces.
    #[test]
    fn test_blocked_code_width_matches_arithmetic() {
        for dim in [8usize, 12, 100, 384, 768] {
            for bits in [4usize, 8usize] {
                let vectors = vec![vec![0.25f32; dim]];
                let enc = BenoQuantEncoder::train(&vectors, bits, VectorMetric::L2).unwrap();
                let padded = dim.div_ceil(8) * 8;
                let expected = if bits == 4 { padded / 2 + 2 } else { padded };
                assert_eq!(
                    enc.packed_len(),
                    expected,
                    "dim={dim} bits={bits}: padded_len={}, packed_len={}",
                    enc.padded_dim(),
                    enc.packed_len()
                );
                assert_eq!(enc.encode(&vectors[0]).len(), expected);
                if bits == 4 {
                    assert!(enc.has_levels(), "dim={dim}: TQ4 should carry a codebook");
                } else {
                    assert!(!enc.has_levels(), "dim={dim}: TQ8 does not use a codebook");
                }
            }
        }
        // 768-D TQ4 is 386 bytes (384 nibbles + 2-byte f16 scalar) and TQ8 is 768 bytes,
        // against 514 and 1024 with power-of-two padding.
        let tq4 = BenoQuantEncoder::train(&[vec![0.0f32; 768]], 4, VectorMetric::L2).unwrap();
        let tq8 = BenoQuantEncoder::train(&[vec![0.0f32; 768]], 8, VectorMetric::L2).unwrap();
        assert_eq!(tq4.packed_len(), 386);
        assert_eq!(tq8.packed_len(), 768);
    }

    /// Encoders serialized before the `rotation` field existed must deserialize
    /// as `GlobalPow2` and keep producing power-of-two codes, so Puffin blobs
    /// written by v0.18.x remain readable.
    #[test]
    fn test_legacy_encoder_keeps_power_of_two_layout() {
        let legacy: BenoQuantEncoder = serde_json::from_str(
            r#"{"dim":12,"bits":8,"offset":-2.0,"scale":0.5,"metric":"L2","use_rademacher":true}"#,
        )
        .unwrap();
        assert_eq!(legacy.rotation, RotationKind::GlobalPow2);
        assert_eq!(legacy.padded_dim(), 16);
        assert_eq!(legacy.packed_len(), 16);
        let code = legacy.encode(&[1.0f32; 12]);
        assert_eq!(code.len(), 16);
        let decoded = legacy.decode(&code);
        assert_eq!(decoded.len(), 12);

        // A legacy TQ4 encoder already carried the f16 scalar.
        let legacy4: BenoQuantEncoder = serde_json::from_str(
            r#"{"dim":12,"bits":4,"offset":-2.0,"scale":0.5,"metric":"L2","use_rademacher":true}"#,
        )
        .unwrap();
        assert_eq!(legacy4.padded_dim(), 16);
        assert_eq!(legacy4.packed_len(), 10);
    }

    /// TQ4 codes index a fitted 16 level codebook. The graph build distance
    /// must decode both codes through that codebook, and the result must agree
    /// with a decode then Euclidean reference up to rotation scaling.
    #[test]
    fn test_tq4_levels_and_graph_distance_agree_with_decode() {
        let dim = 96;
        let mut state: u64 = 0xDEADBEEF;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) as f32 / (1u32 << 31) as f32) * 4.0 - 2.0
        };
        // A skewed marginal makes the fitted levels visibly different from a
        // uniform grid: half the coordinates are large outliers.
        let vectors: Vec<Vec<f32>> = (0..256)
            .map(|i| {
                (0..dim)
                    .map(|j| {
                        if (i + j) % 7 == 0 {
                            next() * 20.0
                        } else {
                            next()
                        }
                    })
                    .collect()
            })
            .collect();
        let enc = BenoQuantEncoder::train(&vectors, 4, VectorMetric::L2).unwrap();
        assert!(enc.has_levels());
        let levels = enc.level_codebook().unwrap();
        assert_eq!(levels.len(), 16);
        assert!(levels.windows(2).all(|w| w[0] < w[1]));
        // A uniform grid has equal spacing; the fitted marginal puts wide gaps
        // in the sparse tails and narrow gaps where the density is high.
        let gaps: Vec<f32> = levels.windows(2).map(|w| w[1] - w[0]).collect();
        let min_gap = gaps.iter().copied().fold(f32::INFINITY, f32::min);
        let max_gap = gaps.iter().copied().fold(0.0f32, f32::max);
        assert!(
            max_gap > 2.0 * min_gap,
            "levels should be non-uniform, gaps {gaps:?}"
        );

        let a = enc.encode(&vectors[0]);
        let b = enc.encode(&vectors[1]);
        let decoded_sq =
            crate::core::index::distance::l2_distance_squared(&enc.decode(&a), &enc.decode(&b));
        // The blocked rotation is orthogonal up to a factor of eight.
        let decoded_sq = decoded_sq * 8.0;
        let graph = crate::core::index::distance::DistL2u4::from_levels(Some(levels));
        let code_dist = graph.distance(&a, &b);
        assert!(
            (code_dist - decoded_sq).abs() < 1e-3 * (1.0 + decoded_sq),
            "codebook distance {code_dist} != decode reference {decoded_sq}"
        );
    }

    /// Calibration fits a shift and scale per rotated coordinate. The metric
    /// is unchanged because decode maps back to the rotated space, so the ADC
    /// path, the batch scan, and the graph build distance must all agree with
    /// a decode then Euclidean reference.
    #[test]
    fn test_tq4_calibration_round_trip_and_scan_consistency() {
        let dim = 40usize;
        let vectors: Vec<Vec<f32>> = (0..128)
            .map(|i| {
                (0..dim)
                    .map(|j| {
                        let scale = 1.0 + (j % 5) as f32 * 10.0;
                        (((i * 17 + j * 31) % 41) as f32 - 20.0) / 20.0 * scale
                    })
                    .collect()
            })
            .collect();
        let mut enc = BenoQuantEncoder::train(&vectors, 4, VectorMetric::L2).unwrap();
        assert!(!enc.is_calibrated());
        let width_before = enc.packed_len();
        enc.calibrate(&vectors).unwrap();
        assert!(enc.is_calibrated());
        assert!(enc.has_levels());
        assert_eq!(enc.packed_len(), width_before);
        assert_eq!(
            enc.calibration_payload().unwrap().len(),
            2 * enc.padded_dim()
        );

        let codes: Vec<Vec<u8>> = vectors.iter().map(|v| enc.encode(v)).collect();
        let code_len = codes[0].len();
        let flat: Vec<u8> = codes.iter().flatten().copied().collect();
        let query = vectors[7].clone();
        let prep = enc.prepare_query(&query, VectorMetric::L2);
        let mut scanned = Vec::new();
        prep.scan_codes(&flat, code_len, f32::INFINITY, |id, dist| {
            scanned.push((id, dist));
            f32::INFINITY
        });
        assert_eq!(scanned.len(), vectors.len());

        for (id, dist) in scanned {
            let adc = prep.distance(&codes[id]);
            assert!(
                (dist - adc).abs() < 1e-3,
                "id={id}: scan {dist} != adc {adc}"
            );
            let decoded =
                crate::core::index::distance::l2_distance(&query, &enc.decode(&codes[id]));
            assert!(
                (adc - decoded).abs() < 0.05 * (1.0 + decoded),
                "id={id}: adc {adc} != decode reference {decoded}"
            );
        }

        let graph = crate::core::index::distance::DistL2u4::from_encoder(&enc);
        let code_distance = graph.distance(&codes[0], &codes[1]);
        let reference_sq = crate::core::index::distance::l2_distance_squared(
            &enc.decode(&codes[0]),
            &enc.decode(&codes[1]),
        ) * 8.0;
        assert!(
            (code_distance - reference_sq).abs() <= 1e-3 * (1.0 + reference_sq),
            "graph distance {code_distance} != decode reference {reference_sq}"
        );

        let payload = serde_json::to_string(&enc).unwrap();
        let restored: BenoQuantEncoder = serde_json::from_str(&payload).unwrap();
        assert_eq!(restored.calibration, enc.calibration);
        assert_eq!(restored.levels, enc.levels);

        let mut enc8 = BenoQuantEncoder::train(&vectors, 8, VectorMetric::L2).unwrap();
        assert!(enc8.calibrate(&vectors).is_err());
    }

    /// The blocked transform must be exactly invertible on the padded working
    /// vector; the distance path depends on that and not on the original
    /// dimension being a power of two.
    #[test]
    fn test_blocked_rotation_inverse_recovers_padded_input() {
        for dim in [8usize, 12, 100] {
            let vectors = vec![vec![0.0f32; dim], vec![1.0f32; dim]];
            let enc = BenoQuantEncoder::train(&vectors, 8, VectorMetric::L2).unwrap();
            let n = enc.padded_dim();
            assert_eq!(n, dim.div_ceil(8) * 8, "dim={dim}");

            let original: Vec<f32> = (0..n)
                .map(|i| ((i * 37 % 29) as f32 - 14.0) / 7.0)
                .collect();
            let mut round = original.clone();
            enc.forward_rotate(&mut round);
            enc.inverse_rotate(&mut round);
            for (i, (a, b)) in original.iter().zip(&round).enumerate() {
                assert!((a - b).abs() < 1e-3, "dim={dim} index={i}: {a} != {b}");
            }
        }
    }

    /// Calibration needs enough rows to fit a variance, and a coordinate with
    /// no variance must fall back to the floor instead of amplifying dust.
    #[test]
    fn test_calibration_requires_two_vectors_and_floors_constant_data() {
        let dim = 16usize;
        let mut enc =
            BenoQuantEncoder::train(&[vec![0.0f32; dim], vec![1.0f32; dim]], 4, VectorMetric::L2)
                .unwrap();
        assert!(enc.calibrate(&[vec![0.0f32; dim]]).is_err());

        // Every row is the same vector, so every rotated coordinate has zero
        // variance and every scale lands on the shared floor.
        let vector: Vec<f32> = (0..dim).map(|j| j as f32).collect();
        let rows = vec![vector.clone(); 64];
        enc.calibrate(&rows).unwrap();
        let payload = enc.calibration_payload().unwrap();
        let (shift, scale) = payload.split_at(enc.padded_dim());
        assert!(shift.iter().all(|v| v.is_finite()));
        assert!(scale.iter().all(|v| *v > 0.0 && v.is_finite()));
        let first = scale[0];
        assert!(scale.iter().all(|v| (*v - first).abs() < 1e-9));

        let code = enc.encode(&vector);
        let decoded = enc.decode(&code);
        assert_eq!(decoded.len(), dim);
        assert!(decoded.iter().all(|v| v.is_finite()));
    }

    /// The calibrated cosine path uses the per coordinate decode kernel, not
    /// just the L2 one.
    #[test]
    fn test_tq4_calibrated_cosine_scan_matches_distance() {
        let dim = 16usize;
        let mut state: u64 = 0x1234_5678;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) as f32 / (1u32 << 31) as f32) * 6.0 - 3.0
        };
        let vectors: Vec<Vec<f32>> = (0..64)
            .map(|_| (0..dim).map(|_| next()).collect())
            .collect();
        let mut enc = BenoQuantEncoder::train(&vectors, 4, VectorMetric::Cosine).unwrap();
        enc.calibrate(&vectors).unwrap();
        assert!(enc.is_calibrated());

        let codes: Vec<Vec<u8>> = vectors.iter().map(|v| enc.encode(v)).collect();
        let code_len = codes[0].len();
        let flat: Vec<u8> = codes.iter().flatten().copied().collect();
        let query = vectors[9].clone();
        let prep = enc.prepare_query(&query, VectorMetric::Cosine);
        let mut scanned = Vec::new();
        prep.scan_codes(&flat, code_len, f32::INFINITY, |id, dist| {
            scanned.push((id, dist));
            f32::INFINITY
        });
        assert_eq!(scanned.len(), vectors.len());
        for (id, dist) in scanned {
            let adc = prep.distance(&codes[id]);
            assert!(
                (dist - adc).abs() < 1e-3,
                "id={id}: scan {dist} != adc {adc}"
            );
            let reference =
                crate::core::index::distance::cosine_distance(&query, &enc.decode(&codes[id]));
            assert!(
                (adc - reference).abs() < 0.05,
                "id={id}: adc {adc} != decode reference {reference}"
            );
        }
    }

    /// Encoders serialized before the blocked format keep the power of two
    /// width and the uniform fast scan path.
    #[test]
    fn test_legacy_global_tq8_keeps_uniform_fast_path() {
        let dim = 24usize;
        let enc = BenoQuantEncoder {
            dim,
            bits: 8,
            offset: -1.0,
            scale: 0.1,
            metric: VectorMetric::L2,
            use_rademacher: true,
            rotation: RotationKind::GlobalPow2,
            levels: Vec::new(),
            calibration: None,
            renorm: None,
        };
        assert_eq!(enc.padded_dim(), 32);
        assert_eq!(enc.packed_len(), 32);
        let vector = vec![0.5f32; dim];
        let code = enc.encode(&vector);
        assert_eq!(code.len(), 32);
        let prep = enc.prepare_query(&vector, VectorMetric::L2);
        assert!(prep.is_fast_l2_u8());
        assert!(prep.distance(&code).is_finite());
        let decoded = enc.decode(&code);
        assert_eq!(decoded.len(), dim);
        assert!(decoded.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_new_blocked8_tq8_uses_fast_l2_while_legacy_json_keeps_renorm() {
        let enc = BenoQuantEncoder::new(768, 8, -1.0, 100.0);
        assert!(!enc.has_renorm());
        assert_eq!(enc.packed_len(), 768);
        let q = vec![0.25f32; 768];
        assert!(enc.prepare_query(&q, VectorMetric::L2).is_fast_l2_u8());

        // Legacy serialized Blocked8 encoder without `"renorm"` must still decode
        // its 770-byte codes safely.
        let legacy_json = serde_json::json!({
            "dim": 768,
            "bits": 8,
            "offset": -1.0,
            "scale": 100.0,
            "metric": "L2",
            "use_rademacher": true,
            "rotation": "blocked8"
        });
        let legacy: BenoQuantEncoder = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy.renorm, None);
        assert!(legacy.has_renorm());
        assert_eq!(legacy.packed_len(), 770);
    }

    /// Every width must agree with the scalar reference: the 4-accumulator main
    /// loop (32 dims), the single 8-lane step, and the scalar tail are three
    /// separate code paths, and an off-by-one in any of them silently changes
    /// distances without changing the candidate count.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_l2_sq_u8_kernel_covers_every_width() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let q: Vec<f32> = (0..72).map(|_| (next() % 256) as f32 - 128.0).collect();
        let c: Vec<u8> = (0..72).map(|_| (next() % 256) as u8).collect();

        for len in 1..=72usize {
            let expected = l2_sq_f32_u8_scalar(&q[..len], &c[..len]);
            // SAFETY: `avx2` and `fma` were detected above.
            let actual = unsafe { l2_sq_f32_u8_avx2(&q[..len], &c[..len]) };
            let tol = expected.abs() * 1e-5 + 1e-2;
            assert!(
                (actual - expected).abs() <= tol,
                "len={len}: avx2 {actual} != scalar {expected}"
            );
        }
    }

    /// The pre-change u8 L2 kernel, kept as the baseline arm of the timing
    /// diagnostic: two FMA accumulators, 16 dimensions per iteration, and a
    /// store-then-scalar-sum horizontal reduce through the stack.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn l2_sq_f32_u8_avx2_two_chain(q_scaled: &[f32], code: &[u8]) -> f32 {
        unsafe {
            use std::arch::x86_64::*;
            let len = q_scaled.len().min(code.len());
            let mut sum0 = _mm256_setzero_ps();
            let mut sum1 = _mm256_setzero_ps();
            let mut i = 0usize;
            let q_ptr = q_scaled.as_ptr();
            let c_ptr = code.as_ptr();

            while i + 16 <= len {
                let c0 = _mm_loadl_epi64(c_ptr.add(i) as *const __m128i);
                let c0_f32 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c0));
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(i)), c0_f32);
                sum0 = _mm256_fmadd_ps(d0, d0, sum0);

                let c1 = _mm_loadl_epi64(c_ptr.add(i + 8) as *const __m128i);
                let c1_f32 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c1));
                let d1 = _mm256_sub_ps(_mm256_loadu_ps(q_ptr.add(i + 8)), c1_f32);
                sum1 = _mm256_fmadd_ps(d1, d1, sum1);

                i += 16;
            }

            let sum = _mm256_add_ps(sum0, sum1);
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
            let mut total: f32 = lanes.iter().sum();

            while i < len {
                let d = *q_ptr.add(i) - (*c_ptr.add(i) as f32);
                total += d * d;
                i += 1;
            }
            total
        }
    }

    /// Timing diagnostic for the u8 L2 scan kernel. All arms evaluate the same
    /// kernel over the same codes with the same squared-space prune, so the
    /// differences isolate two separate questions:
    ///
    /// * two-chain vs four-chain = what the accumulator unroll bought.
    /// * loop-inside vs four-chain = what moving the candidate loop across the
    ///   `#[target_feature]` boundary bought (inlining the kernel into it).
    ///
    /// ```text
    /// cargo test --release --lib bench_scan_l2_u8_codes -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing diagnostic"]
    #[cfg(target_arch = "x86_64")]
    fn bench_scan_l2_u8_codes_throughput() {
        use std::time::Instant;
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            println!("no avx2+fma; skipping");
            return;
        }
        // Below any achievable distance, so the squared-space compare prunes
        // every candidate and the measurement isolates the kernel itself.
        const PRUNE_BELOW_EVERYTHING: f32 = 1e-6;
        let candidates = 20_000usize;
        let reps = 20usize;

        for dim in [128usize, 384, 768, 1024] {
            let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let q: Vec<f32> = (0..dim).map(|_| (next() % 256) as f32 - 128.0).collect();
            let codes: Vec<u8> = (0..dim * candidates)
                .map(|_| (next() % 256) as u8)
                .collect();

            // Arm A: loop inside the feature-tagged callee, kernel inlined.
            let mut sink_a = 0.0f32;
            let start = Instant::now();
            for _ in 0..reps {
                // SAFETY: `avx2` and `fma` were detected above.
                unsafe {
                    scan_l2_u8_codes_avx2(
                        &q,
                        &codes,
                        dim,
                        dim,
                        1.0,
                        PRUNE_BELOW_EVERYTHING,
                        &mut |_, d| {
                            sink_a += d;
                            d
                        },
                    );
                }
            }
            let inlined = start.elapsed().as_secs_f64();

            // Arm B: the pre-change shape - loop outside, kernel called once per
            // candidate. The feature mismatch prevents inlining here, exactly as
            // it did before.
            let mut sink_b = 0.0f32;
            let raw_sq_threshold = raw_sq_threshold_for(PRUNE_BELOW_EVERYTHING, 1.0);
            let start = Instant::now();
            for _ in 0..reps {
                for code in codes.chunks_exact(dim) {
                    // SAFETY: `avx2` and `fma` were detected above.
                    let raw_sq = unsafe { l2_sq_f32_u8_avx2(&q, code) };
                    if raw_sq <= raw_sq_threshold {
                        sink_b += raw_sq;
                    }
                }
            }
            let called = start.elapsed().as_secs_f64();

            // Arm C: the pre-change kernel - two FMA chains, 16 dims per
            // iteration, horizontal sum through the stack.
            let mut sink_c = 0.0f32;
            let start = Instant::now();
            for _ in 0..reps {
                for code in codes.chunks_exact(dim) {
                    // SAFETY: `avx2` and `fma` were detected above.
                    let raw_sq = unsafe { l2_sq_f32_u8_avx2_two_chain(&q, code) };
                    if raw_sq <= raw_sq_threshold {
                        sink_c += raw_sq;
                    }
                }
            }
            let two_chain = start.elapsed().as_secs_f64();

            let per_vector = (candidates * reps) as f64;
            let dims = (dim as f64) * per_vector;
            println!(
                "dim={dim:4}  two-chain {:7.2} ns/vec  four-chain {:7.2} ns/vec  x{:.2}  |  loop-inside {:7.2} ns/vec  x{:.2}  ({:.2} dims/ns)",
                two_chain / per_vector * 1e9,
                called / per_vector * 1e9,
                two_chain / called,
                inlined / per_vector * 1e9,
                called / inlined,
                dims / (called * 1e9),
            );
            assert_eq!(sink_a, 0.0);
            assert_eq!(sink_b, 0.0);
            assert_eq!(sink_c, 0.0);
        }
    }

    /// Diagnostic: recall@10 of the blocked rotation against the legacy
    /// power-of-two transform at the same bit width. Run with
    /// `cargo test --lib -- --ignored --nocapture diag_blocked_vs_global_recall`.
    #[test]
    #[ignore = "recall diagnostic, not a gate"]
    fn diag_blocked_vs_global_recall() {
        fn train_with_rotation(
            vectors: &[Vec<f32>],
            bits: usize,
            metric: VectorMetric,
            rotation: RotationKind,
        ) -> BenoQuantEncoder {
            let dim = vectors[0].len();
            let mut global_min = f32::MAX;
            let mut global_max = f32::MIN;
            let probe = BenoQuantEncoder {
                dim,
                bits,
                offset: 0.0,
                scale: 1.0,
                metric,
                use_rademacher: true,
                rotation,
                levels: Vec::new(),
                calibration: None,
                renorm: Some(bits == 4),
            };
            for v in vectors.iter().take(10_000) {
                let mut r = v.clone();
                if metric == VectorMetric::Cosine {
                    let norm = r.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 1e-12 {
                        r.iter_mut().for_each(|x| *x /= norm);
                    }
                }
                r.resize(rotation.padded_len(dim), 0.0);
                probe.forward_rotate(&mut r);
                for &val in &r {
                    global_min = global_min.min(val);
                    global_max = global_max.max(val);
                }
            }
            let scale = ((1 << bits) - 1) as f32 / (global_max - global_min).max(1e-10);
            BenoQuantEncoder {
                offset: global_min,
                scale,
                ..probe
            }
        }

        fn recall(
            enc: &BenoQuantEncoder,
            train: &[Vec<f32>],
            queries: &[Vec<f32>],
            k: usize,
        ) -> f32 {
            let codes: Vec<Vec<u8>> = train.iter().map(|v| enc.encode(v)).collect();
            let mut hits = 0usize;
            for q in queries {
                let mut exact: Vec<(usize, f32)> = train
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i, crate::core::index::distance::l2_distance(q, v)))
                    .collect();
                exact.sort_by(|a, b| a.1.total_cmp(&b.1));
                let want: std::collections::HashSet<usize> =
                    exact.iter().take(k).map(|(i, _)| *i).collect();
                let prep = enc.prepare_query(q, VectorMetric::L2);
                let mut got: Vec<(usize, f32)> = codes
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (i, prep.distance(c)))
                    .collect();
                got.sort_by(|a, b| a.1.total_cmp(&b.1));
                hits += got.iter().take(k).filter(|(i, _)| want.contains(i)).count();
            }
            hits as f32 / (queries.len() * k) as f32
        }

        let mut state: u64 = 0x5DEECE66D;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32) / ((1u32 << 31) as f32)
        };
        let dim = 768;
        for (name, gaussian) in [("gaussian", true), ("nonnegative", false)] {
            let mut vectors = Vec::new();
            for _ in 0..2000 {
                let mut v = Vec::with_capacity(dim);
                for _ in 0..dim {
                    // Box-Muller for a Gaussian marginal; the second arm draws
                    // from a half-normal, which resembles embedded text.
                    let u1 = next().max(1e-7);
                    let u2 = next();
                    let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                    v.push(if gaussian { g } else { g.abs() });
                }
                vectors.push(v);
            }
            let (train, queries) = vectors.split_at(1500);
            for bits in [4usize, 8usize] {
                let global =
                    train_with_rotation(train, bits, VectorMetric::L2, RotationKind::GlobalPow2);
                let blocked = BenoQuantEncoder::train(train, bits, VectorMetric::L2).unwrap();
                println!(
                    "{name:12} dim={dim} tq{bits}: global={:.4} blocked={:.4} (stride {} vs {})",
                    recall(&global, train, queries, 10),
                    recall(&blocked, train, queries, 10),
                    global.packed_len(),
                    blocked.packed_len(),
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn test_neon_batched_kernels_match_scalar() {
        let mut state: u64 = 0xCAFE_BABE_1234_5678;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let levels: Vec<f32> = (0..16).map(|i| -1.5 + (i as f32) * 0.2).collect();

        for dim in [15usize, 16, 17, 128, 131] {
            let q: Vec<f32> = (0..dim)
                .map(|_| ((next() % 200) as f32 - 100.0) * 0.05)
                .collect();
            let shift: Vec<f32> = (0..dim)
                .map(|_| ((next() % 50) as f32 - 25.0) * 0.01)
                .collect();
            let scale: Vec<f32> = (0..dim)
                .map(|_| 0.5 + ((next() % 100) as f32) * 0.01)
                .collect();

            // 1. Uniform TQ8 L2 (odd candidate count exercises batch-4 + tail).
            let n_vecs = 7usize;
            let u8_codes: Vec<u8> = (0..dim * n_vecs).map(|_| (next() % 256) as u8).collect();
            let mut got = Vec::new();
            unsafe {
                scan_l2_u8_codes_neon(&q, &u8_codes, dim, dim, 1.0, f32::INFINITY, &mut |id, d| {
                    got.push((id, d));
                    f32::INFINITY
                });
            }
            assert_eq!(got.len(), n_vecs);
            for (id, d) in got {
                let exp: f32 = q
                    .iter()
                    .zip(&u8_codes[id * dim..(id + 1) * dim])
                    .map(|(&qv, &cv)| {
                        let diff = qv - (cv as f32);
                        diff * diff
                    })
                    .sum::<f32>()
                    .max(0.0)
                    .sqrt();
                assert!(
                    (d - exp).abs() <= exp * 1e-4 + 1e-4,
                    "u8 dim={dim} id={id}: {d} != {exp}"
                );
            }

            // 2. Scaled TQ8 L2.
            let u8_stride = dim + 2;
            let mut u8_scaled = vec![0u8; u8_stride * n_vecs];
            for v in 0..n_vecs {
                for d in 0..dim {
                    u8_scaled[v * u8_stride + d] = (next() % 256) as u8;
                }
                let alpha = f32_to_f16_bytes(0.75 + v as f32 * 0.1);
                u8_scaled[v * u8_stride + dim..v * u8_stride + dim + 2].copy_from_slice(&alpha);
            }
            let mut got_s = Vec::new();
            unsafe {
                scan_l2_u8_scaled_codes_neon(
                    &q,
                    &u8_scaled,
                    u8_stride,
                    dim,
                    0.01,
                    -1.2,
                    1.0,
                    f32::INFINITY,
                    &mut |id, d| {
                        got_s.push((id, d));
                        f32::INFINITY
                    },
                );
            }
            assert_eq!(got_s.len(), n_vecs);
            for (id, d) in got_s {
                let (p, a) = split_u8_code(&u8_scaled[id * u8_stride..(id + 1) * u8_stride], dim);
                let step = a * 0.01;
                let base = a * -1.2;
                let exp: f32 = q
                    .iter()
                    .zip(p)
                    .map(|(&qv, &cv)| {
                        let diff = qv - ((cv as f32) * step + base);
                        diff * diff
                    })
                    .sum::<f32>()
                    .max(0.0)
                    .sqrt();
                assert!(
                    (d - exp).abs() <= exp * 1e-4 + 1e-4,
                    "u8_scaled dim={dim} id={id}: {d} != {exp}"
                );
            }

            // 3. Uncalibrated & calibrated TQ4 L2.
            let packed_len = dim.div_ceil(2);
            let u4_stride = packed_len + 2;
            let mut u4_codes = vec![0u8; u4_stride * n_vecs];
            for v in 0..n_vecs {
                for b in 0..packed_len {
                    u4_codes[v * u4_stride + b] = (next() % 256) as u8;
                }
                let alpha = f32_to_f16_bytes(0.8 + v as f32 * 0.07);
                u4_codes[v * u4_stride + packed_len..v * u4_stride + packed_len + 2]
                    .copy_from_slice(&alpha);
            }
            let mut got_u4 = Vec::new();
            unsafe {
                scan_l2_u4_levels_codes_neon(
                    &q,
                    &u4_codes,
                    u4_stride,
                    packed_len,
                    dim,
                    &levels,
                    1.0,
                    f32::INFINITY,
                    &mut |id, d| {
                        got_u4.push((id, d));
                        f32::INFINITY
                    },
                );
            }
            assert_eq!(got_u4.len(), n_vecs);
            for (id, d) in got_u4 {
                let (nb, a) = split_u4_code(
                    &u4_codes[id * u4_stride..(id + 1) * u4_stride],
                    packed_len,
                    dim,
                );
                let exp = l2_sq_f32_u4_levels_scalar(&q, nb, &levels, a)
                    .max(0.0)
                    .sqrt();
                assert!(
                    (d - exp).abs() <= exp * 1e-4 + 1e-4,
                    "u4_levels dim={dim} id={id}: {d} != {exp}"
                );
            }

            let mut got_u4c = Vec::new();
            unsafe {
                scan_l2_u4_calibrated_codes_neon(
                    &q,
                    &u4_codes,
                    u4_stride,
                    packed_len,
                    dim,
                    &levels,
                    &shift,
                    &scale,
                    1.0,
                    f32::INFINITY,
                    &mut |id, d| {
                        got_u4c.push((id, d));
                        f32::INFINITY
                    },
                );
            }
            assert_eq!(got_u4c.len(), n_vecs);
            for (id, d) in got_u4c {
                let (nb, a) = split_u4_code(
                    &u4_codes[id * u4_stride..(id + 1) * u4_stride],
                    packed_len,
                    dim,
                );
                let exp = l2_sq_f32_u4_calibrated_scalar(&q, nb, &levels, a, &shift, &scale)
                    .max(0.0)
                    .sqrt();
                assert!(
                    (d - exp).abs() <= exp * 1e-4 + 1e-4,
                    "u4_cal dim={dim} id={id}: {d} != {exp}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn test_neon_and_dotprod_fastscan_match_scalar() {
        let mut state: u64 = 0x5EED_CAFE_9876_5432;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let levels: Vec<f32> = (0..16).map(|i| -1.5 + (i as f32) * 0.2).collect();
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

        for dim in [15usize, 16, 17, 128, 131] {
            let q: Vec<f32> = (0..dim)
                .map(|_| ((next() % 200) as f32 - 100.0) * 0.05)
                .collect();
            let q_norm_sq: f32 = q.iter().map(|&x| x * x).sum();
            let shift: Vec<f32> = (0..dim)
                .map(|_| ((next() % 50) as f32 - 25.0) * 0.01)
                .collect();
            let scale: Vec<f32> = (0..dim)
                .map(|_| 0.5 + ((next() % 100) as f32) * 0.01)
                .collect();

            // 7 vectors exercises the 4-candidate batched path and 3-vector tail.
            let n_vecs = 7usize;
            let packed_len = dim.div_ceil(2);
            let u4_stride = packed_len + 2;
            let mut u4_codes = vec![0u8; u4_stride * n_vecs];
            for v in 0..n_vecs {
                for b in 0..packed_len {
                    u4_codes[v * u4_stride + b] = (next() % 256) as u8;
                }
                let alpha = f32_to_f16_bytes(0.8 + v as f32 * 0.07);
                u4_codes[v * u4_stride + packed_len..v * u4_stride + packed_len + 2]
                    .copy_from_slice(&alpha);
            }

            let fast_levels = FastScanU4Prepared::build(&q, &levels, None);
            let fast_cal = FastScanU4Prepared::build(&q, &levels, Some((&shift, &scale)));

            let mut exp_levels = Vec::with_capacity(n_vecs);
            let mut exp_cal = Vec::with_capacity(n_vecs);
            for v in 0..n_vecs {
                let (nb, a) = split_u4_code(
                    &u4_codes[v * u4_stride..(v + 1) * u4_stride],
                    packed_len,
                    dim,
                );
                exp_levels.push(
                    l2_sq_f32_u4_levels_scalar(&q, nb, &levels, a)
                        .max(0.0)
                        .sqrt(),
                );
                exp_cal.push(
                    l2_sq_f32_u4_calibrated_scalar(&q, nb, &levels, a, &shift, &scale)
                        .max(0.0)
                        .sqrt(),
                );
            }

            let check_hits = |label: &str, got: &[(usize, f32)], exp: &[f32]| {
                for &(id, d) in got {
                    let e = exp[id];
                    assert!(
                        (d - e).abs() <= e * 1e-4 + 1e-4,
                        "{label} dim={dim} id={id}: {d} != {e}"
                    );
                }
                assert_eq!(got.len(), n_vecs, "{label} dim={dim}: expected all hits");
            };

            let mut got_l = Vec::new();
            unsafe {
                scan_l2_u4_levels_fastscan_neon(
                    &fast_levels,
                    &q,
                    &u4_codes,
                    u4_stride,
                    dim,
                    &levels,
                    q_norm_sq,
                    1.0,
                    f32::INFINITY,
                    &mut |id, d| {
                        got_l.push((id, d));
                        f32::INFINITY
                    },
                );
            }
            check_hits("neon_levels", &got_l, &exp_levels);

            let mut got_c = Vec::new();
            unsafe {
                scan_l2_u4_calibrated_fastscan_neon(
                    &fast_cal,
                    &q,
                    &u4_codes,
                    u4_stride,
                    dim,
                    &levels,
                    &shift,
                    &scale,
                    q_norm_sq,
                    1.0,
                    f32::INFINITY,
                    &mut |id, d| {
                        got_c.push((id, d));
                        f32::INFINITY
                    },
                );
            }
            check_hits("neon_cal", &got_c, &exp_cal);

            if has_dotprod {
                let mut got_dl = Vec::new();
                unsafe {
                    scan_l2_u4_levels_fastscan_dotprod(
                        &fast_levels,
                        &q,
                        &u4_codes,
                        u4_stride,
                        dim,
                        &levels,
                        q_norm_sq,
                        1.0,
                        f32::INFINITY,
                        &mut |id, d| {
                            got_dl.push((id, d));
                            f32::INFINITY
                        },
                    );
                }
                check_hits("dotprod_levels", &got_dl, &exp_levels);

                let mut got_dc = Vec::new();
                unsafe {
                    scan_l2_u4_calibrated_fastscan_dotprod(
                        &fast_cal,
                        &q,
                        &u4_codes,
                        u4_stride,
                        dim,
                        &levels,
                        &shift,
                        &scale,
                        q_norm_sq,
                        1.0,
                        f32::INFINITY,
                        &mut |id, d| {
                            got_dc.push((id, d));
                            f32::INFINITY
                        },
                    );
                }
                check_hits("dotprod_cal", &got_dc, &exp_cal);
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_avx2_batched_fastscan_matches_scalar() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let mut state: u64 = 0x5EED_CAFE_9876_5432;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let levels: Vec<f32> = (0..16).map(|i| -1.5 + (i as f32) * 0.2).collect();

        for dim in [15usize, 16, 17, 64, 128, 131] {
            let q: Vec<f32> = (0..dim)
                .map(|_| ((next() % 200) as f32 - 100.0) * 0.05)
                .collect();
            let q_norm_sq: f32 = q.iter().map(|&x| x * x).sum();
            let shift: Vec<f32> = (0..dim)
                .map(|_| ((next() % 50) as f32 - 25.0) * 0.01)
                .collect();
            let scale: Vec<f32> = (0..dim)
                .map(|_| 0.5 + ((next() % 100) as f32) * 0.01)
                .collect();

            let n_vecs = 7usize;
            let packed_len = dim.div_ceil(2);
            let u4_stride = packed_len + 2;
            let mut u4_codes = vec![0u8; u4_stride * n_vecs];
            for v in 0..n_vecs {
                for b in 0..packed_len {
                    u4_codes[v * u4_stride + b] = (next() % 256) as u8;
                }
                let alpha = f32_to_f16_bytes(0.8 + v as f32 * 0.07);
                u4_codes[v * u4_stride + packed_len..v * u4_stride + packed_len + 2]
                    .copy_from_slice(&alpha);
            }

            let fast_levels = FastScanU4Prepared::build(&q, &levels, None);
            let fast_cal = FastScanU4Prepared::build(&q, &levels, Some((&shift, &scale)));

            let mut got_l = Vec::new();
            unsafe {
                scan_l2_u4_levels_fastscan_avx2(
                    &fast_levels,
                    &q,
                    &u4_codes,
                    u4_stride,
                    dim,
                    &levels,
                    q_norm_sq,
                    1.0,
                    f32::INFINITY,
                    &mut |id, d| {
                        got_l.push((id, d));
                        f32::INFINITY
                    },
                );
            }
            assert_eq!(got_l.len(), n_vecs, "avx2_levels dim={dim}");
            for (id, d) in got_l {
                let (nb, a) = split_u4_code(
                    &u4_codes[id * u4_stride..(id + 1) * u4_stride],
                    packed_len,
                    dim,
                );
                let exp = l2_sq_f32_u4_levels_scalar(&q, nb, &levels, a)
                    .max(0.0)
                    .sqrt();
                assert!(
                    (d - exp).abs() <= exp * 1e-4 + 1e-4,
                    "avx2_levels dim={dim} id={id}: {d} != {exp}"
                );
            }

            let mut got_c = Vec::new();
            unsafe {
                scan_l2_u4_calibrated_fastscan_avx2(
                    &fast_cal,
                    &q,
                    &u4_codes,
                    u4_stride,
                    dim,
                    &levels,
                    &shift,
                    &scale,
                    q_norm_sq,
                    1.0,
                    f32::INFINITY,
                    &mut |id, d| {
                        got_c.push((id, d));
                        f32::INFINITY
                    },
                );
            }
            assert_eq!(got_c.len(), n_vecs, "avx2_cal dim={dim}");
            for (id, d) in got_c {
                let (nb, a) = split_u4_code(
                    &u4_codes[id * u4_stride..(id + 1) * u4_stride],
                    packed_len,
                    dim,
                );
                let exp = l2_sq_f32_u4_calibrated_scalar(&q, nb, &levels, a, &shift, &scale)
                    .max(0.0)
                    .sqrt();
                assert!(
                    (d - exp).abs() <= exp * 1e-4 + 1e-4,
                    "avx2_cal dim={dim} id={id}: {d} != {exp}"
                );
            }
        }
    }

    #[test]
    fn test_benoquant_u8_dot_norm_batched_covers_tails_and_mips() {
        for dim in [15usize, 16, 17, 64, 128, 131] {
            let mut rng_state: u64 = 0x5180_9999 + dim as u64;
            let mut rand_f32 = || {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng_state >> 33) as f32 / (1u32 << 31) as f32) * 4.0 - 2.0
            };
            let vectors: Vec<Vec<f32>> = (0..7)
                .map(|_| (0..dim).map(|_| rand_f32()).collect())
                .collect();
            let q = vectors[3].clone();

            for metric in [VectorMetric::Cosine, VectorMetric::InnerProduct] {
                let enc = BenoQuantEncoder::train(&vectors, 8, metric).unwrap();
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
                let count = prep.rotated_query.len().min(code_len);
                for (id, dist) in scanned {
                    let code = &encoded[id][..count];
                    let mut dot = 0.0f32;
                    let mut v_norm_sq = 0.0f32;
                    for j in 0..count {
                        let dec = (code[j] as f32) * prep.inv_scale + prep.encoder.offset;
                        dot += prep.rotated_query[j] * dec;
                        v_norm_sq += dec * dec;
                    }
                    let exp = tq8_cosine_or_ip(
                        metric == VectorMetric::InnerProduct,
                        dot,
                        prep.q_norm_sq,
                        v_norm_sq,
                    );
                    assert!(
                        (dist - exp).abs() <= exp.abs() * 1e-4 + 1e-4,
                        "metric={metric:?} dim={dim} id={id}: scan {dist} != exp {exp}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_benoquant_u4_dot_norm_batched_covers_tails_and_mips() {
        for dim in [15usize, 16, 17, 64, 128, 131] {
            let mut rng_state: u64 = 0x5180_4444 + dim as u64;
            let mut rand_f32 = || {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng_state >> 33) as f32 / (1u32 << 31) as f32) * 4.0 - 2.0
            };
            let vectors: Vec<Vec<f32>> = (0..7)
                .map(|_| (0..dim).map(|_| rand_f32()).collect())
                .collect();
            let q = vectors[3].clone();

            for metric in [VectorMetric::Cosine, VectorMetric::InnerProduct] {
                let mut enc = BenoQuantEncoder::train(&vectors, 4, metric).unwrap();
                enc.levels.clear(); // Exercise uniform TQ4 dot/norm batched path.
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
                let packed_len = prep.rotated_query.len().div_ceil(2);
                for (id, dist) in scanned {
                    let (nb, alpha) = split_u4_code(&encoded[id], packed_len, enc.dim);
                    let step = alpha * prep.inv_scale;
                    let base = alpha * prep.encoder.offset;
                    let mut dot = 0.0f32;
                    let mut v_norm_sq = 0.0f32;
                    for j in 0..prep.rotated_query.len().min(nb.len() * 2) {
                        let b = nb[j / 2];
                        let qv = if j % 2 == 0 {
                            b & 0x0F
                        } else {
                            (b >> 4) & 0x0F
                        };
                        let dec = (qv as f32) * step + base;
                        dot += prep.rotated_query[j] * dec;
                        v_norm_sq += dec * dec;
                    }
                    let exp = tq8_cosine_or_ip(
                        metric == VectorMetric::InnerProduct,
                        dot,
                        prep.q_norm_sq,
                        v_norm_sq,
                    );
                    assert!(
                        (dist - exp).abs() <= exp.abs() * 1e-4 + 1e-4,
                        "metric={metric:?} dim={dim} id={id}: scan {dist} != exp {exp}"
                    );
                }
            }
        }
    }
}
