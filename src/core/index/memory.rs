// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use anyhow::{Context, Result};
use arrow::array::{Array, FixedSizeListArray, Float32Array, LargeListArray, ListArray};
use arrow::record_batch::RecordBatch;
use std::sync::Arc;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Fallback scalar L2 distance
#[inline(always)]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        sum += diff * diff;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let n = a.len();
        let mut i = 0;
        let mut sum_vec = _mm256_setzero_ps();

        while i + 8 <= n {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            let diff = _mm256_sub_ps(va, vb);
            sum_vec = _mm256_fmadd_ps(diff, diff, sum_vec);
            i += 8;
        }

        let mut sums = [0.0f32; 8];
        _mm256_storeu_ps(sums.as_mut_ptr(), sum_vec);
        let mut total = sums.iter().sum::<f32>();

        // Tail
        while i < n {
            let diff = a[i] - b[i];
            total += diff * diff;
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn l2_distance_neon(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let n = a.len();
        let mut i = 0;
        let mut sum_vec = vdupq_n_f32(0.0);

        while i + 4 <= n {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            let diff = vsubq_f32(va, vb);
            sum_vec = vfmaq_f32(sum_vec, diff, diff);
            i += 4;
        }

        let total = vaddvq_f32(sum_vec);

        // Tail
        let mut tail_sum = 0.0;
        while i < n {
            let diff = a[i] - b[i];
            tail_sum += diff * diff;
            i += 1;
        }
        total + tail_sum
    }
}

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { l2_distance_avx2(a, b) };
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is always available on aarch64
    return unsafe { l2_distance_neon(a, b) };

    // Scalar fallback: used on x86_64 without AVX2/FMA, and any other arch
    #[allow(unreachable_code)]
    l2_distance_scalar(a, b)
}

/// Pre-extracted flat `f32` vectors ready to append to [`InMemoryVectorIndex`].
///
/// This is the one transient copy the write path makes from the Arrow payload;
/// it is *moved* into the index as a chunk (`Arc<Vec<f32>>`), so the index does
/// not copy the payload a second time (#152).
#[derive(Debug, Clone)]
pub struct PreparedVectors {
    pub dim: usize,
    pub count: usize,
    pub vectors: Vec<f32>,
}

/// One contiguous run of `dim`-length `f32` vectors, shared behind an `Arc`.
///
/// Chunking lets an append adopt the prepared buffer without re-copying it
/// into a growing flat `Vec` (and lets clones of the index — the frozen
/// snapshot handed to readers — share the payload with no copy).
#[derive(Clone)]
struct VectorChunk {
    /// Global row index of the first vector in this chunk.
    start_row: usize,
    data: Arc<Vec<f32>>,
}

/// Flat in-memory storage for buffering writes with brute-force search.
///
/// Storage is a list of contiguous chunks rather than one `Vec<f32>`; search
/// reads each chunk in parallel and reports global row ids
/// (`chunk.start_row + local_row`).
#[derive(Clone)]
pub struct InMemoryVectorIndex {
    chunks: Vec<VectorChunk>,
    pub count: usize,
    dim: usize,
}

impl std::fmt::Debug for InMemoryVectorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InMemoryVectorIndex")
            .field("count", &self.count)
            .field("dim", &self.dim)
            .field("chunks", &self.chunks.len())
            .finish()
    }
}

impl InMemoryVectorIndex {
    pub fn new(dim: usize) -> Self {
        Self {
            chunks: Vec::new(),
            count: 0,
            dim,
        }
    }

    pub fn with_capacity(dim: usize, row_capacity: usize) -> Self {
        let mut chunks = Vec::new();
        if row_capacity > 0 {
            chunks.reserve(1);
        }
        Self {
            chunks,
            count: 0,
            dim,
        }
    }

    /// Adopt a prepared flat buffer as this index's storage (no copy).
    pub fn from_prepared(prepared: PreparedVectors) -> Self {
        let mut chunks = Vec::new();
        if prepared.count > 0 {
            chunks.push(VectorChunk {
                start_row: 0,
                data: Arc::new(prepared.vectors),
            });
        }
        Self {
            chunks,
            count: prepared.count,
            dim: prepared.dim,
        }
    }

    /// Append a prepared buffer as a new chunk (no copy of the payload).
    pub fn append_prepared(&mut self, prepared: PreparedVectors) -> Result<()> {
        if self.dim != prepared.dim {
            anyhow::bail!(
                "Vector dimension mismatch: index expects {}, batch has {}",
                self.dim,
                prepared.dim
            );
        }
        if prepared.count == 0 {
            return Ok(());
        }
        self.chunks.push(VectorChunk {
            start_row: self.count,
            data: Arc::new(prepared.vectors),
        });
        self.count += prepared.count;
        Ok(())
    }

    /// Append another index's chunks, sharing their buffers.
    pub fn extend_from(&mut self, other: &InMemoryVectorIndex) -> Result<()> {
        if self.dim != other.dim {
            anyhow::bail!(
                "Vector dimension mismatch: index expects {}, source has {}",
                self.dim,
                other.dim
            );
        }
        for chunk in &other.chunks {
            let rows = chunk.data.len().checked_div(self.dim).unwrap_or(0);
            self.chunks.push(VectorChunk {
                start_row: self.count,
                data: Arc::clone(&chunk.data),
            });
            self.count += rows;
        }
        Ok(())
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Heap footprint of the buffered vectors, for the write-buffer spillover
    /// decision. Counts each chunk's flat `f32` payload by *capacity* (the
    /// allocation is what the decision must see, not the live length), a
    /// fixed per-chunk `Arc`/`Vec` header allowance, and the chunk-slot
    /// vector itself.
    pub fn estimated_bytes(&self) -> usize {
        // One heap allocation per chunk holds the `ArcInner` header (strong +
        // weak counts) and the `Vec<f32>` struct; 48 bytes covers both with
        // rounding, keeping the estimate allocation-based without reaching
        // into `Arc` internals.
        const CHUNK_HEADER_BYTES: usize = 48;
        let slots = self.chunks.capacity() * std::mem::size_of::<VectorChunk>();
        let payloads: usize = self
            .chunks
            .iter()
            .map(|c| c.data.capacity() * std::mem::size_of::<f32>() + CHUNK_HEADER_BYTES)
            .sum();
        slots + payloads
    }

    /// Infer vector dimensionality for `column_name` from a batch.
    pub fn infer_column_dim(batch: &RecordBatch, column_name: &str) -> Option<usize> {
        let col = batch.column_by_name(column_name)?;
        if let Some(fsl) = col.as_any().downcast_ref::<FixedSizeListArray>() {
            Some(fsl.value_length() as usize)
        } else if let Some(list) = col.as_any().downcast_ref::<ListArray>() {
            (0..list.len()).find_map(|i| {
                if list.is_null(i) {
                    None
                } else {
                    let v = list.value(i);
                    if let Some(f) = v.as_any().downcast_ref::<Float32Array>() {
                        Some(f.len())
                    } else {
                        v.as_any()
                            .downcast_ref::<arrow::array::Float64Array>()
                            .map(|f| f.len())
                    }
                }
            })
        } else if let Some(list) = col.as_any().downcast_ref::<LargeListArray>() {
            (0..list.len()).find_map(|i| {
                if list.is_null(i) {
                    None
                } else {
                    let v = list.value(i);
                    if let Some(f) = v.as_any().downcast_ref::<Float32Array>() {
                        Some(f.len())
                    } else {
                        v.as_any()
                            .downcast_ref::<arrow::array::Float64Array>()
                            .map(|f| f.len())
                    }
                }
            })
        } else {
            None
        }
    }

    /// Extract flat `f32` vectors across `batches` without mutating any shared index.
    pub fn extract_prepared(
        batches: &[RecordBatch],
        column_name: &str,
        expected_dim: Option<usize>,
    ) -> Result<Option<PreparedVectors>> {
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        if total_rows == 0 {
            return Ok(None);
        }
        let dim = match expected_dim.or_else(|| {
            batches
                .iter()
                .find_map(|b| Self::infer_column_dim(b, column_name))
        }) {
            Some(d) => d,
            None => return Ok(None),
        };
        let mut flat: Vec<f32> = Vec::with_capacity(total_rows.saturating_mul(dim));
        let mut count = 0usize;
        for batch in batches {
            count += append_batch_to_flat(&mut flat, batch, column_name, dim)?;
        }
        if count == 0 {
            return Ok(None);
        }
        Ok(Some(PreparedVectors {
            dim,
            count,
            vectors: flat,
        }))
    }

    /// Insert vectors from a batch as a new chunk.
    pub fn insert_batch(
        &mut self,
        batch: &RecordBatch,
        column_name: &str,
        _start_row_id: usize,
    ) -> Result<()> {
        let mut flat: Vec<f32> = Vec::new();
        let rows = append_batch_to_flat(&mut flat, batch, column_name, self.dim)?;
        if rows > 0 {
            self.chunks.push(VectorChunk {
                start_row: self.count,
                data: Arc::new(flat),
            });
            self.count += rows;
        }
        Ok(())
    }

    pub fn search(
        &self,
        query: &crate::core::index::VectorValue,
        k: usize,
        filter: Option<&roaring::RoaringBitmap>,
    ) -> Vec<(usize, f32)> {
        if self.count == 0 {
            return vec![];
        }

        let query_f32 = match query {
            crate::core::index::VectorValue::Float32(v) => v,
            crate::core::index::VectorValue::Float16(v) => v,
            _ => return vec![], // For now, only f32/f16 supported in memory buffer
        };

        use rayon::prelude::*;
        let dim = self.dim;

        // Brute-force L2 search using Rayon for parallelism and SIMD for distance.
        // Each chunk is searched in parallel; the row id is the global index.
        let mut results: Vec<(usize, f32)> = self
            .chunks
            .par_iter()
            .flat_map(|chunk| {
                let rows = chunk.data.len().checked_div(dim).unwrap_or(0);
                (0..rows).into_par_iter().filter_map(move |local| {
                    let row = chunk.start_row + local;
                    if let Some(f) = filter
                        && !f.contains(row as u32)
                    {
                        return None;
                    }
                    let start = local * dim;
                    let vec = &chunk.data[start..start + dim];
                    Some((row, l2_distance(vec, query_f32)))
                })
            })
            .collect();

        // Sort by distance and take top K
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(k);
        results
    }

    /// Brute-force search using the shared `distance` metric space so results
    /// merge directly with [`crate::core::index::ClusterIndex`] scores (e.g.
    /// Euclidean L2 rather than squared L2, Cosine, negative InnerProduct, etc.).
    pub fn search_with_metric(
        &self,
        query: &crate::core::index::VectorValue,
        k: usize,
        metric: crate::core::index::VectorMetric,
        filter: Option<&roaring::RoaringBitmap>,
    ) -> Vec<(usize, f32)> {
        if self.count == 0 || k == 0 {
            return vec![];
        }

        let query_f32 = match query {
            crate::core::index::VectorValue::Float32(v) => v,
            crate::core::index::VectorValue::Float16(v) => v,
            _ => return vec![],
        };

        use crate::core::index::{VectorMetric, distance};
        use rayon::prelude::*;
        let dim = self.dim;

        let mut results: Vec<(usize, f32)> = self
            .chunks
            .par_iter()
            .flat_map(|chunk| {
                let rows = chunk.data.len().checked_div(dim).unwrap_or(0);
                (0..rows).into_par_iter().filter_map(move |local| {
                    let row = chunk.start_row + local;
                    if let Some(f) = filter
                        && !f.contains(row as u32)
                    {
                        return None;
                    }
                    let start = local * dim;
                    let vec = &chunk.data[start..start + dim];
                    let dist = match metric {
                        VectorMetric::L2 => distance::l2_distance(query_f32, vec),
                        VectorMetric::Cosine => distance::cosine_distance(query_f32, vec),
                        VectorMetric::InnerProduct => -distance::dot_product(query_f32, vec),
                        VectorMetric::L1 => distance::l1_distance(query_f32, vec),
                        VectorMetric::Hamming => distance::hamming_distance(query_f32, vec),
                        VectorMetric::Jaccard => distance::jaccard_distance(query_f32, vec),
                    };
                    Some((row, dist))
                })
            })
            .collect();

        results.sort_by(|a, b| a.1.total_cmp(&b.1));
        results.truncate(k);
        results
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Append the vectors of `column_name` in `batch` to a flat `f32` buffer.
/// Returns the number of rows appended (nulls become zero vectors).
fn append_batch_to_flat(
    out: &mut Vec<f32>,
    batch: &RecordBatch,
    column_name: &str,
    dim: usize,
) -> Result<usize> {
    let col = batch
        .column_by_name(column_name)
        .context(format!("Column {} not found", column_name))?;

    tracing::trace!(
        "insert_batch: column_name={}, datatype={:?}, len={}",
        column_name,
        col.data_type(),
        col.len()
    );

    let mut rows = 0usize;
    if let Some(fsl) = col.as_any().downcast_ref::<FixedSizeListArray>() {
        let values = fsl.values();
        if let Some(f32_values) = values.as_any().downcast_ref::<Float32Array>() {
            // Respect slicing: only copy the range of the value array that belongs to this FSL slice
            let start_offset = fsl.offset() * dim;
            let len = fsl.len() * dim;
            out.extend_from_slice(&f32_values.values()[start_offset..start_offset + len]);
        } else if let Some(f64_values) =
            values.as_any().downcast_ref::<arrow::array::Float64Array>()
        {
            let start_offset = fsl.offset() * dim;
            let len = fsl.len() * dim;
            out.extend(
                f64_values.values()[start_offset..start_offset + len]
                    .iter()
                    .map(|&x| x as f32),
            );
        } else {
            return Err(anyhow::anyhow!(
                "Expected Float32Array or Float64Array values in FixedSizeListArray"
            ));
        }
        rows += fsl.len();
    } else if let Some(list) = col.as_any().downcast_ref::<ListArray>() {
        for i in 0..list.len() {
            if list.is_null(i) {
                out.extend(std::iter::repeat_n(0.0, dim));
            } else {
                let vector_array = list.value(i);
                if let Some(vector) = vector_array.as_any().downcast_ref::<Float32Array>() {
                    if vector.len() == dim {
                        out.extend_from_slice(vector.values());
                    } else {
                        tracing::warn!("insert_batch: vector len {} != dim {}", vector.len(), dim);
                        out.extend(std::iter::repeat_n(0.0, dim));
                    }
                } else if let Some(vector) = vector_array
                    .as_any()
                    .downcast_ref::<arrow::array::Float64Array>()
                {
                    if vector.len() == dim {
                        out.extend(vector.values().iter().map(|&x| x as f32));
                    } else {
                        tracing::warn!("insert_batch: vector len {} != dim {}", vector.len(), dim);
                        out.extend(std::iter::repeat_n(0.0, dim));
                    }
                } else {
                    tracing::warn!(
                        "insert_batch: failed to downcast vector_array to Float32Array/Float64Array, type={:?}",
                        vector_array.data_type()
                    );
                    out.extend(std::iter::repeat_n(0.0, dim));
                }
            }
        }
        rows += list.len();
    } else if let Some(list) = col.as_any().downcast_ref::<LargeListArray>() {
        for i in 0..list.len() {
            if list.is_null(i) {
                out.extend(std::iter::repeat_n(0.0, dim));
            } else {
                let vector_array = list.value(i);
                if let Some(vector) = vector_array.as_any().downcast_ref::<Float32Array>() {
                    if vector.len() == dim {
                        out.extend_from_slice(vector.values());
                    } else {
                        tracing::warn!("insert_batch: vector len {} != dim {}", vector.len(), dim);
                        out.extend(std::iter::repeat_n(0.0, dim));
                    }
                } else if let Some(vector) = vector_array
                    .as_any()
                    .downcast_ref::<arrow::array::Float64Array>()
                {
                    if vector.len() == dim {
                        out.extend(vector.values().iter().map(|&x| x as f32));
                    } else {
                        tracing::warn!("insert_batch: vector len {} != dim {}", vector.len(), dim);
                        out.extend(std::iter::repeat_n(0.0, dim));
                    }
                } else {
                    tracing::warn!(
                        "insert_batch: failed to downcast vector_array to Float32Array/Float64Array, type={:?}",
                        vector_array.data_type()
                    );
                    out.extend(std::iter::repeat_n(0.0, dim));
                }
            }
        }
        rows += list.len();
    } else {
        tracing::warn!("insert_batch: column did not match any supported list array type!");
    }

    Ok(rows)
}
#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field, Float32Type, Schema};
    use std::sync::Arc;

    #[test]
    fn test_l2_distance_consistency() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let b = vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];

        let scalar = l2_distance_scalar(&a, &b);
        let simd = l2_distance(&a, &b);

        assert!((scalar - simd).abs() < 1e-5);
    }

    #[test]
    fn test_memory_index_search() {
        let dim = 4;
        let mut index = InMemoryVectorIndex::new(dim);

        let schema = Arc::new(Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        )]));

        let v1 = vec![Some(1.0), Some(0.0), Some(0.0), Some(0.0)];
        let v2 = vec![Some(0.0), Some(1.0), Some(0.0), Some(0.0)];
        let v3 = vec![Some(0.0), Some(0.0), Some(1.0), Some(0.0)];

        let array = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            vec![Some(v1), Some(v2), Some(v3)],
            dim as i32,
        );

        let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).unwrap();
        index.insert_batch(&batch, "vec", 0).unwrap();

        let query = crate::core::index::VectorValue::Float32(vec![1.0, 0.1, 0.0, 0.0]);
        let results = index.search(&query, 2, None);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, 0); // v1 is closest
        assert_eq!(results[1].0, 1); // v2 is second closest
    }

    #[test]
    fn append_prepared_adopts_the_buffer_and_searches_across_chunks() {
        let dim = 2;
        let mut index = InMemoryVectorIndex::new(dim);

        let prep = PreparedVectors {
            dim,
            count: 1,
            vectors: vec![1.0, 2.0],
        };
        let ptr = prep.vectors.as_ptr();
        index.append_prepared(prep).unwrap();
        assert_eq!(index.chunks.len(), 1);
        assert_eq!(
            index.chunks[0].data.as_ptr(),
            ptr,
            "the prepared buffer is adopted by the index, not copied again"
        );

        let prep2 = PreparedVectors {
            dim,
            count: 2,
            vectors: vec![3.0, 4.0, 5.0, 6.0],
        };
        index.append_prepared(prep2).unwrap();
        assert_eq!(index.count, 3);
        assert_eq!(index.chunks.len(), 2);
        assert_eq!(index.chunks[1].start_row, 1);

        // Row ids are global across chunks.
        let query = crate::core::index::VectorValue::Float32(vec![5.0, 6.0]);
        let results = index.search(&query, 1, None);
        assert_eq!(results[0].0, 2);
        assert_eq!(results[0].1, 0.0);

        // extend_from shares the chunks (Arc clone) and re-bases the row ids.
        let mut merged = InMemoryVectorIndex::new(dim);
        merged.extend_from(&index).unwrap();
        assert_eq!(merged.count, 3);
        assert_eq!(merged.chunks.len(), 2);
        assert!(Arc::ptr_eq(&merged.chunks[0].data, &index.chunks[0].data));
    }

    #[test]
    fn test_memory_index_sliced_array() {
        let dim = 4;
        let mut index = InMemoryVectorIndex::new(dim);

        let schema = Arc::new(Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        )]));

        let v1 = vec![Some(1.0), Some(0.0), Some(0.0), Some(0.0)];
        let v2 = vec![Some(0.0), Some(1.0), Some(0.0), Some(0.0)];
        let v3 = vec![Some(0.0), Some(0.0), Some(1.0), Some(0.0)];

        let array = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            vec![Some(v1), Some(v2.clone()), Some(v3)],
            dim as i32,
        );

        // Slice the array to only include v2
        let sliced_array = array.slice(1, 1);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(sliced_array)]).unwrap();
        index.insert_batch(&batch, "vec", 0).unwrap();

        assert_eq!(index.count, 1);
        assert_eq!(index.count, 1);
        assert_eq!(index.dim(), dim);
        assert_eq!(
            index.chunks.iter().map(|c| c.data.len()).sum::<usize>(),
            dim
        );

        let query =
            crate::core::index::VectorValue::Float32(v2.into_iter().map(|x| x.unwrap()).collect());
        let results = index.search(&query, 1, None);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, 0.0); // Exact match
    }

    #[test]
    fn test_search_with_metric_matches_cluster_index_space() {
        use crate::core::index::{VectorMetric, VectorValue};
        use arrow::array::types::Float32Type;
        use arrow::datatypes::{DataType, Field, Schema};

        let dim = 2usize;
        let mut index = InMemoryVectorIndex::new(dim);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        )]));
        // Row 0: [3.0, 0.0], Row 1: [0.0, 4.0]
        let array = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            vec![
                Some(vec![Some(3.0), Some(0.0)]),
                Some(vec![Some(0.0), Some(4.0)]),
            ],
            dim as i32,
        );
        let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).unwrap();
        index.insert_batch(&batch, "vec", 0).unwrap();

        let query = VectorValue::Float32(vec![0.0, 0.0]);
        // Euclidean L2 (NOT squared): row 0 = 3.0, row 1 = 4.0.
        let l2 = index.search_with_metric(&query, 2, VectorMetric::L2, None);
        assert_eq!(l2[0].0, 0);
        assert!((l2[0].1 - 3.0).abs() < 1e-5);
        assert!((l2[1].1 - 4.0).abs() < 1e-5);

        // Cosine: [10.0, 0.0] matches [3.0, 0.0] with distance ~0.0.
        let q_cos = VectorValue::Float32(vec![10.0, 0.0]);
        let cos = index.search_with_metric(&q_cos, 1, VectorMetric::Cosine, None);
        assert_eq!(cos[0].0, 0);
        assert!(cos[0].1.abs() < 1e-5);

        // InnerProduct: negated dot product so smaller is closer (-40.0 < 0.0).
        let q_ip = VectorValue::Float32(vec![0.0, 10.0]);
        let ip = index.search_with_metric(&q_ip, 1, VectorMetric::InnerProduct, None);
        assert_eq!(ip[0].0, 1);
        assert!((ip[0].1 - (-40.0)).abs() < 1e-4);
    }
}
