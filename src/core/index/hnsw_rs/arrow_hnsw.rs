#![allow(unused)]
#![allow(dead_code)]

use arrow::array::{
    Array, BinaryArray, ListArray, StructArray, UInt8Array, UInt32Array, UInt64Array,
};
use arrow::buffer::Buffer;
use arrow::record_batch::RecordBatch;
use arrow_ipc::reader::{FileDecoder, read_footer_length};
use arrow_ipc::{convert::fb_to_schema, root_as_footer};
use std::sync::Arc;

use crate::core::index::hnsw_rs::arrow_ipc::ArrowType;
use crate::core::index::hnsw_rs::dist::Distance;
use crate::core::index::hnsw_rs::hnsw::Neighbour;

#[derive(Clone, Copy)]
struct Candidate {
    idx: u32,
    dist: f32,
}

/// Reusable bitset visited tracker cleared in `O(touched)` per search.
/// Avoids allocating and zeroing a `Vec<u32>` on every cluster graph walk.
struct VisitedBitset {
    words: Vec<u64>,
    touched: Vec<usize>,
}

impl VisitedBitset {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            touched: Vec::new(),
        }
    }

    #[inline]
    fn prepare(&mut self, num_nodes: usize) {
        let needed_words = num_nodes.div_ceil(64);
        if self.words.len() < needed_words {
            self.words.resize(needed_words, 0);
        }
        for word_idx in self.touched.drain(..) {
            // SAFETY: only indices previously pushed while in bounds are stored.
            self.words[word_idx] = 0;
        }
    }

    #[inline]
    fn insert(&mut self, id: usize) -> bool {
        let word_idx = id >> 6;
        let bit = 1u64 << (id & 63);
        let word = self.words[word_idx];
        if (word & bit) != 0 {
            return false;
        }
        if word == 0 {
            self.touched.push(word_idx);
        }
        self.words[word_idx] = word | bit;
        true
    }
}

thread_local! {
    static VISITED_POOL: std::cell::RefCell<VisitedBitset> =
        std::cell::RefCell::new(VisitedBitset::new());
}

#[inline]
fn prefetch_bytes(bytes: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if !bytes.is_empty() {
            let ptr = bytes.as_ptr();
            // Prefetch up to two 64-byte cache lines (covers TQ8/SQ8/TQ4 codes
            // and the leading lines of f32 vectors without excess traffic).
            // SAFETY: `_mm_prefetch` is a non-faulting hint on valid slice bounds.
            unsafe {
                std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
                if bytes.len() > 64 {
                    std::arch::x86_64::_mm_prefetch(
                        ptr.add(64) as *const i8,
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if !bytes.is_empty() {
            let ptr = bytes.as_ptr();
            unsafe {
                core::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) ptr,
                    options(nostack, readonly, preserves_flags)
                );
            }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = bytes;
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.idx == other.idx
    }
}
impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.dist.partial_cmp(&other.dist)
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
    }
}

pub struct ArrowHnsw<T: ArrowType, D: Distance<T>> {
    batch: RecordBatch,
    distance: D,
    // Cached typed arrays for fast zero-copy access
    data_id_array: Arc<UInt64Array>,
    vector_array: Arc<BinaryArray>,
    max_layer_array: Arc<UInt8Array>,
    neighbors_array: Arc<ListArray>, // List of Layers
    l0_offsets: arrow::buffer::OffsetBuffer<i32>,
    l1_offsets: arrow::buffer::OffsetBuffer<i32>,
    neighbors_flat: Arc<UInt32Array>,
    /// Pre-flattened `(start, end)` ranges into `neighbors_flat` for layer 0,
    /// bypassing the `l0_offsets -> l1_offsets` double indirection during beam search.
    layer0_ranges: Box<[(u32, u32)]>,
    /// Base byte offset and uniform byte stride when `vector_array` is dense,
    /// non-null, and fixed-width (`vec_stride == 0` disables the fast path).
    vec_base_offset: usize,
    vec_stride: usize,
    dimension: usize,
    entry_point: usize,
    max_layer: u8,
    _marker: std::marker::PhantomData<T>,
}

/// Per-search work counters.
///
/// Incremented as plain integers in the hot loop and flushed to the
/// process-wide `reader::stats` atomics once per search, so a query pays two
/// atomics per search instead of one locked instruction per distance
/// evaluation.
#[derive(Default)]
pub(crate) struct SearchWork {
    pub(crate) nodes: u64,
    pub(crate) evals: u64,
}

impl SearchWork {
    pub(crate) fn flush(&self) {
        use std::sync::atomic::Ordering as AtomicOrdering;
        if self.nodes > 0 {
            crate::core::reader::stats::GRAPH_NODES_VISITED
                .fetch_add(self.nodes, AtomicOrdering::Relaxed);
        }
        if self.evals > 0 {
            crate::core::reader::stats::GRAPH_DISTANCE_EVALS
                .fetch_add(self.evals, AtomicOrdering::Relaxed);
        }
    }
}

impl<T: ArrowType, D: Distance<T>> ArrowHnsw<T, D> {
    /// Bytes the graph occupies.
    ///
    /// The graph is a flat Arrow IPC record batch, not a per-point heap graph:
    /// when loaded from an mmap the buffers alias the file, so this is the file
    /// footprint (page-cache backed), and when loaded from owned bytes it is the
    /// heap footprint. Either way it is what the memory cache must budget for.
    pub fn footprint_bytes(&self) -> usize {
        self.batch.get_array_memory_size()
    }

    pub fn load_from_mmap(mmap: Arc<memmap2::Mmap>, distance: D) -> Result<Self, String> {
        let ptr = std::ptr::NonNull::new(mmap.as_ptr() as *mut u8)
            .ok_or_else(|| "Empty mmap".to_string())?;
        let buffer = unsafe { Buffer::from_custom_allocation(ptr, mmap.len(), mmap.clone()) };
        Self::load_from_buffer(buffer, distance)
    }

    pub fn load_from_bytes(bytes: &[u8], distance: D) -> Result<Self, String> {
        let buffer = Buffer::from(bytes);
        Self::load_from_buffer(buffer, distance)
    }

    /// Zero-copy variant of [`Self::load_from_bytes`]: takes ownership of an
    /// immutable [`bytes::Bytes`] and aliases its memory in the Arrow buffers
    /// instead of copying. Puffin blob slices that view a memory-mapped
    /// container therefore stay page-cache backed rather than duplicating on the
    /// heap.
    pub fn load_from_bytes_owned(bytes: bytes::Bytes, distance: D) -> Result<Self, String> {
        let buffer = Buffer::from(bytes);
        Self::load_from_buffer(buffer, distance)
    }

    fn checked_ipc_slice(
        buffer: &Buffer,
        block: &arrow_ipc::Block,
        limit: usize,
    ) -> Result<Buffer, String> {
        let offset = usize::try_from(block.offset())
            .map_err(|_| format!("Negative IPC block offset: {}", block.offset()))?;
        let meta_len = usize::try_from(block.metaDataLength()).map_err(|_| {
            format!(
                "Negative IPC block metadata length: {}",
                block.metaDataLength()
            )
        })?;
        let body_len = usize::try_from(block.bodyLength())
            .map_err(|_| format!("Negative IPC block body length: {}", block.bodyLength()))?;
        let block_len = meta_len
            .checked_add(body_len)
            .ok_or_else(|| "IPC block length overflow".to_string())?;
        let block_end = offset
            .checked_add(block_len)
            .ok_or_else(|| "IPC block range overflow".to_string())?;
        if block_end > limit {
            return Err(format!(
                "IPC block [{offset}..{block_end}) exceeds data region {limit}"
            ));
        }
        Ok(buffer.slice_with_length(offset, block_len))
    }

    fn load_from_buffer(buffer: Buffer, distance: D) -> Result<Self, String> {
        if buffer.len() < 10 {
            return Err("IPC file too small".to_string());
        }
        let trailer_start = buffer.len() - 10;
        let trailer_bytes: [u8; 10] = buffer[trailer_start..]
            .try_into()
            .map_err(|_| "Invalid IPC trailer slice".to_string())?;
        let footer_len = read_footer_length(trailer_bytes)
            .map_err(|e: arrow::error::ArrowError| e.to_string())?;
        if footer_len > trailer_start {
            return Err(format!(
                "Invalid IPC footer length {footer_len} exceeds payload size {trailer_start}"
            ));
        }

        let footer_start = trailer_start - footer_len;
        let footer =
            root_as_footer(&buffer[footer_start..trailer_start]).map_err(|e| e.to_string())?;

        let schema = fb_to_schema(footer.schema().ok_or("No schema")?);

        let mut decoder = FileDecoder::new(Arc::new(schema), footer.version());

        if let Some(dicts) = footer.dictionaries() {
            for block in dicts.iter() {
                let data = Self::checked_ipc_slice(&buffer, block, footer_start)?;
                decoder
                    .read_dictionary(block, &data)
                    .map_err(|e| e.to_string())?;
            }
        }

        let batches: Vec<arrow_ipc::Block> = if let Some(rb) = footer.recordBatches() {
            rb.iter().copied().collect()
        } else {
            Vec::new()
        };

        if batches.is_empty() {
            return Err("No batches in IPC file".to_string());
        }

        let block = &batches[0];
        let data = Self::checked_ipc_slice(&buffer, block, footer_start)?;
        let batch = decoder
            .read_record_batch(block, &data)
            .map_err(|e| e.to_string())?
            .ok_or("Failed to read record batch")?;

        if batch.num_columns() < 4 {
            return Err(format!(
                "Expected at least 4 columns in HNSW IPC batch, got {}",
                batch.num_columns()
            ));
        }

        tracing::debug!("Schema of loaded batch: {:#?}", batch.schema());
        let data_id_array = Arc::new(
            batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or("Failed to downcast data_id column to UInt64Array")?
                .clone(),
        );
        let mut vector_array = Arc::new(
            batch
                .column(1)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .ok_or_else(|| {
                    format!(
                        "expected BinaryArray for vector, got {:?}",
                        batch.column(1).data_type()
                    )
                })?
                .clone(),
        );

        // `get_vector` casts a binary-array value slice to `&[T]` via
        // `bytemuck::cast_slice`, which requires `align_of::<T>()` alignment.
        // Arrow IPC buffers are only guaranteed aligned relative to the
        // message body, so a value slice can land on a misaligned offset
        // (intermittently, depending on data sizes / allocation history),
        // causing a `TargetAlignmentGreaterAndInputNotAligned` panic.
        // Repack once into an arrow-allocated (aligned) buffer if needed;
        // the hot search path stays zero-copy.
        let align = std::mem::align_of::<T>();
        if align > 1
            && !vector_array.is_empty()
            && !(vector_array.value(0).as_ptr() as usize).is_multiple_of(align)
        {
            let total_bytes = (*vector_array.value_offsets().last().unwrap_or(&0)) as usize;
            let mut builder =
                arrow::array::BinaryBuilder::with_capacity(vector_array.len(), total_bytes);
            for i in 0..vector_array.len() {
                builder.append_value(vector_array.value(i));
            }
            vector_array = Arc::new(builder.finish());
        }

        let max_layer_array = Arc::new(
            batch
                .column(2)
                .as_any()
                .downcast_ref::<UInt8Array>()
                .ok_or("Failed to downcast max_layer column to UInt8Array")?
                .clone(),
        );
        let neighbors_array = Arc::new(
            batch
                .column(3)
                .as_any()
                .downcast_ref::<ListArray>()
                .ok_or("Failed to downcast neighbors column to ListArray")?
                .clone(),
        );

        let l0_offsets = neighbors_array.offsets().clone();
        let l1 = neighbors_array.values();
        let l1 = l1
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or("Failed to downcast neighbors level-1 values to ListArray")?;
        let l1_offsets = l1.offsets().clone();
        let s = l1.values();
        let s = s
            .as_any()
            .downcast_ref::<arrow::array::StructArray>()
            .ok_or("Failed to downcast neighbors leaf values to StructArray")?;
        if s.num_columns() < 1 {
            return Err("Neighbors StructArray has no columns".to_string());
        }
        let neighbors_flat = Arc::new(
            s.column(0)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or("Failed to downcast neighbor IDs to UInt32Array")?
                .clone(),
        );

        // Precompute flat layer-0 `(start, end)` ranges into `neighbors_flat`.
        let num_nodes = neighbors_array.len();
        let flat_len = neighbors_flat.len();
        let mut layer0_ranges = Vec::with_capacity(num_nodes);
        for point_idx in 0..num_nodes {
            let l1_start = l0_offsets[point_idx] as usize;
            let l1_end = l0_offsets[point_idx + 1] as usize;
            if l1_start < l1_end {
                let u_start = l1_offsets[l1_start] as usize;
                let u_end = l1_offsets[l1_start + 1] as usize;
                if u_start <= u_end && u_end <= flat_len {
                    layer0_ranges.push((u_start as u32, u_end as u32));
                } else {
                    layer0_ranges.push((0, 0));
                }
            } else {
                layer0_ranges.push((0, 0));
            }
        }
        let layer0_ranges = layer0_ranges.into_boxed_slice();

        // Detect uniform fixed-width non-null vectors so hot lookups avoid
        // repeated `BinaryArray` offset loads and bounds slicing.
        let (vec_base_offset, vec_stride) =
            if vector_array.null_count() == 0 && !vector_array.is_empty() {
                let offsets = vector_array.value_offsets();
                let base = offsets[0] as usize;
                let stride = vector_array.value(0).len();
                let uniform = stride > 0
                    && offsets.windows(2).all(|w| (w[1] - w[0]) as usize == stride)
                    && base
                        .checked_add(vector_array.len().saturating_mul(stride))
                        .is_some_and(|end| end <= vector_array.value_data().len());
                if uniform { (base, stride) } else { (0, 0) }
            } else {
                (0, 0)
            };

        // Assume all vectors have the same dimension
        let dimension = if vector_array.len() > 0 {
            let b = vector_array.value(0);
            b.len() / std::mem::size_of::<T>()
        } else {
            0
        };

        // Find entry point (point with highest layer)
        let mut entry_point = 0;
        let mut max_layer = 0;
        for i in 0..max_layer_array.len() {
            let l = max_layer_array.value(i);
            if l > max_layer {
                max_layer = l;
                entry_point = i;
            }
        }

        Ok(Self {
            batch,
            distance,
            data_id_array,
            vector_array,
            max_layer_array,
            neighbors_array,
            l0_offsets,
            l1_offsets,
            neighbors_flat,
            layer0_ranges,
            vec_base_offset,
            vec_stride,
            dimension,
            entry_point,
            max_layer,
            _marker: std::marker::PhantomData,
        })
    }

    #[inline]
    fn vector_bytes(&self, idx: usize) -> &[u8] {
        if self.vec_stride != 0 {
            let start = self.vec_base_offset + idx * self.vec_stride;
            &self.vector_array.value_data()[start..start + self.vec_stride]
        } else {
            self.vector_array.value(idx)
        }
    }

    #[inline]
    fn layer0_neighbors(&self, point_idx: usize) -> &[u32] {
        if let Some(&(start, end)) = self.layer0_ranges.get(point_idx) {
            &self.neighbors_flat.values()[start as usize..end as usize]
        } else {
            &[]
        }
    }

    /// Decode the value stored for `idx`.
    ///
    /// Returns an owned `Vec<T>`: the byte blob in the Arrow array is only a
    /// contiguous `&[T]` for fixed-width types, so variable-length values (e.g.
    /// `SparseVector`) must be decoded.
    pub fn get_vector(&self, idx: usize) -> Vec<T> {
        let bytes = self.vector_bytes(idx);
        T::from_bytes(bytes)
    }

    pub fn get_vector_slice<'a>(&'a self, idx: usize, scratch: &'a mut Vec<T>) -> &'a [T] {
        let bytes = self.vector_bytes(idx);
        if let Some(s) = T::slice_from_bytes(bytes) {
            s
        } else {
            *scratch = T::from_bytes(bytes);
            scratch.as_slice()
        }
    }

    fn with_neighbors<F>(&self, point_idx: usize, layer: usize, mut f: F)
    where
        F: FnMut(&[u32]),
    {
        if layer == 0 {
            f(self.layer0_neighbors(point_idx));
            return;
        }
        let l1_start = self.l0_offsets[point_idx] as usize;
        let l1_end = self.l0_offsets[point_idx + 1] as usize;
        let l1_len = l1_end - l1_start;

        if layer >= l1_len {
            f(&[]);
            return;
        }

        let l1_idx = l1_start + layer;
        let u_start = self.l1_offsets[l1_idx] as usize;
        let u_end = self.l1_offsets[l1_idx + 1] as usize;

        let flat_values = self.neighbors_flat.values();
        f(&flat_values[u_start..u_end])
    }

    fn search_layer_with_scorer<F: Fn(&[T]) -> f32 + ?Sized>(
        &self,
        entry_point: usize,
        ef: usize,
        layer: usize,
        filter: Option<&roaring::RoaringBitmap>,
        score_fn: &F,
        work: &mut SearchWork,
    ) -> std::collections::BinaryHeap<Candidate> {
        let mut return_points = std::collections::BinaryHeap::with_capacity(ef.saturating_add(1));
        let num_nodes = self.neighbors_array.len();
        if num_nodes == 0 {
            return return_points;
        }

        // Reused across candidates: `get_vector_slice` fills it, so allocating
        // per pop was pure churn.
        let mut scratch = Vec::new();
        let dist_to_entry = score_fn(self.get_vector_slice(entry_point, &mut scratch));
        work.evals += 1;

        VISITED_POOL.with(|cell| {
            let mut visited = cell.borrow_mut();
            visited.prepare(num_nodes);
            if entry_point < num_nodes {
                visited.insert(entry_point);
            }

            // Min-heap for candidates (using negative distance).
            let mut candidate_points =
                std::collections::BinaryHeap::with_capacity(ef.saturating_add(1));
            candidate_points.push(Candidate {
                idx: entry_point as u32,
                dist: -dist_to_entry,
            });

            let mut entry_valid = true;
            if let Some(f) = filter
                && !f.contains(self.data_id_array.value(entry_point) as u32)
            {
                entry_valid = false;
            }
            let mut worst_dist = f32::INFINITY;
            if entry_valid {
                return_points.push(Candidate {
                    idx: entry_point as u32,
                    dist: dist_to_entry,
                });
                if return_points.len() >= ef {
                    worst_dist = dist_to_entry;
                }
            }

            // Hoist uniform vector buffer metadata out of the hot loop to avoid
            // repeated Arrow array indirections and branch checks per neighbor.
            let vec_stride = self.vec_stride;
            let vec_base = self.vec_base_offset;
            let vec_data: &[u8] = if vec_stride != 0 {
                self.vector_array.value_data()
            } else {
                &[]
            };
            let is_layer0 = layer == 0;
            let layer0_ranges = &self.layer0_ranges;
            let flat_values = self.neighbors_flat.values();

            // Helper: slice one neighbor's raw code bytes using hoisted state.
            let raw_bytes = |idx: usize| -> &[u8] {
                if vec_stride != 0 {
                    let start = vec_base + idx * vec_stride;
                    &vec_data[start..start + vec_stride]
                } else {
                    self.vector_array.value(idx)
                }
            };

            // Evaluate one unvisited neighbor using already-sliced raw bytes.
            macro_rules! eval_neighbor {
                ($e_idx:expr, $bytes:expr) => {{
                    let e_idx = $e_idx;
                    let bytes = $bytes;
                    let v_slice = if let Some(s) = T::slice_from_bytes(bytes) {
                        s
                    } else {
                        scratch = T::from_bytes(bytes);
                        scratch.as_slice()
                    };
                    let e_dist = score_fn(v_slice);
                    work.evals += 1;

                    let is_promising = return_points.len() < ef || e_dist < worst_dist;
                    let mut enters_return = is_promising;
                    if enters_return
                        && let Some(f) = filter
                        && !f.contains(self.data_id_array.value(e_idx) as u32)
                    {
                        enters_return = false;
                    }

                    if is_promising || enters_return {
                        candidate_points.push(Candidate {
                            idx: e_idx as u32,
                            dist: -e_dist,
                        });
                        if enters_return {
                            return_points.push(Candidate {
                                idx: e_idx as u32,
                                dist: e_dist,
                            });
                            if return_points.len() > ef {
                                return_points.pop();
                            }
                            if return_points.len() >= ef
                                && let Some(top) = return_points.peek()
                            {
                                worst_dist = top.dist;
                            }
                        }
                    }
                }};
            }

            while let Some(c) = candidate_points.pop() {
                work.nodes += 1;
                if return_points.len() >= ef && -(c.dist) > worst_dist {
                    break;
                }

                let c_idx = c.idx as usize;
                let neighbors: &[u32] = if is_layer0 {
                    if let Some(&(start, end)) = layer0_ranges.get(c_idx) {
                        &flat_values[start as usize..end as usize]
                    } else {
                        &[]
                    }
                } else {
                    let l1_start = self.l0_offsets[c_idx] as usize;
                    let l1_end = self.l0_offsets[c_idx + 1] as usize;
                    if layer < l1_end - l1_start {
                        let l1_idx = l1_start + layer;
                        let u_start = self.l1_offsets[l1_idx] as usize;
                        let u_end = self.l1_offsets[l1_idx + 1] as usize;
                        &flat_values[u_start..u_end]
                    } else {
                        &[]
                    }
                };

                // Single-pass look-ahead-1 software prefetch: zero heap
                // allocation, zero secondary `unvisited` buffer, and one byte
                // slice lookup per unvisited neighbor.
                let mut pending: Option<(usize, &[u8])> = None;
                for &e_idx in neighbors {
                    let idx = e_idx as usize;
                    if idx < num_nodes && visited.insert(idx) {
                        let next_bytes = raw_bytes(idx);
                        prefetch_bytes(next_bytes);
                        if let Some((prev_idx, prev_bytes)) = pending.replace((idx, next_bytes)) {
                            eval_neighbor!(prev_idx, prev_bytes);
                        }
                    }
                }
                if let Some((last_idx, last_bytes)) = pending {
                    eval_neighbor!(last_idx, last_bytes);
                }
            }
        });
        return_points
    }

    /// Search with a custom per-node scoring closure (used for calibrated
    /// asymmetric quantized distance without changing on-disk code storage).
    pub fn search_with_scorer<F: Fn(&[T]) -> f32>(
        &self,
        knbn: usize,
        ef_s: usize,
        filter: Option<&roaring::RoaringBitmap>,
        score_fn: F,
    ) -> Vec<crate::core::index::hnsw_rs::hnsw::Neighbour> {
        if self.neighbors_array.len() == 0 {
            return Vec::new();
        }

        let mut pivot = self.entry_point;
        let mut scratch = Vec::new();
        let mut work = SearchWork::default();
        let v_slice = self.get_vector_slice(pivot, &mut scratch);
        let mut dist_to_entry = score_fn(v_slice);
        work.evals += 1;

        for layer in (1..=self.max_layer as usize).rev() {
            loop {
                let mut new_pivot = None;
                self.with_neighbors(pivot, layer, |neighbors| {
                    for &n_idx in neighbors {
                        let n_idx = n_idx as usize;
                        let tmp_slice = self.get_vector_slice(n_idx, &mut scratch);
                        let tmp_dist = score_fn(tmp_slice);
                        work.evals += 1;
                        if tmp_dist < dist_to_entry {
                            new_pivot = Some(n_idx);
                            dist_to_entry = tmp_dist;
                        }
                    }
                });
                if let Some(next_pivot) = new_pivot {
                    pivot = next_pivot;
                } else {
                    break;
                }
            }
        }

        let ef = ef_s.max(knbn);
        let neighbours_heap =
            self.search_layer_with_scorer(pivot, ef, 0, filter, &score_fn, &mut work);
        work.flush();

        let neighbours = neighbours_heap.into_sorted_vec();

        let last = knbn.min(ef).min(neighbours.len());
        let mut results = Vec::with_capacity(last);
        for p in neighbours.iter().take(last) {
            results.push(Neighbour {
                d_id: self.data_id_array.value(p.idx as usize) as usize,
                distance: p.dist,
                p_id: crate::core::index::hnsw_rs::hnsw::PointId(0, p.idx as i32),
            });
        }
        results
    }

    pub fn search(
        &self,
        query: &[T],
        knbn: usize,
        ef_s: usize,
        filter: Option<&roaring::RoaringBitmap>,
    ) -> Vec<crate::core::index::hnsw_rs::hnsw::Neighbour> {
        self.search_with_scorer(knbn, ef_s, filter, |v| self.distance.eval(query, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::index::hnsw_rs::dist::DistL2;

    #[test]
    fn corrupt_ipc_buffers_return_err_without_panicking() {
        // 1. Empty / too short
        assert!(ArrowHnsw::<f32, DistL2>::load_from_bytes(&[], DistL2).is_err());
        assert!(ArrowHnsw::<f32, DistL2>::load_from_bytes(&[0u8; 9], DistL2).is_err());

        // 2. Oversized footer length in 10-byte IPC trailer (len = u32::MAX, magic = ARROW1)
        let mut bad_footer = vec![0u8; 16];
        let trailer_start = bad_footer.len() - 10;
        bad_footer[trailer_start..trailer_start + 4].copy_from_slice(&i32::MAX.to_le_bytes());
        bad_footer[trailer_start + 4..].copy_from_slice(b"ARROW1");
        let err = ArrowHnsw::<f32, DistL2>::load_from_bytes(&bad_footer, DistL2)
            .err()
            .expect("oversized footer_len must return Err");
        assert!(err.contains("footer length"), "unexpected err: {err}");
    }

    #[test]
    fn checked_ipc_slice_rejects_out_of_bounds_and_negative_blocks() {
        let neg_block = arrow_ipc::Block::new(-1, 10, 10);
        let buf = Buffer::from([0u8; 32]);
        assert!(ArrowHnsw::<f32, DistL2>::checked_ipc_slice(&buf, &neg_block, 32).is_err());

        let oob_block = arrow_ipc::Block::new(24, 16, 8);
        assert!(ArrowHnsw::<f32, DistL2>::checked_ipc_slice(&buf, &oob_block, 32).is_err());

        let ok_block = arrow_ipc::Block::new(8, 8, 8);
        let sliced = ArrowHnsw::<f32, DistL2>::checked_ipc_slice(&buf, &ok_block, 32)
            .expect("in-bounds block must succeed");
        assert_eq!(sliced.len(), 16);
    }
}
