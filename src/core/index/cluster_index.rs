// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Table-level, cluster-keyed vector index artifact.
//!
//! The per-segment index ([`crate::core::index::hnsw_ivf::HnswIvfIndex`]) is
//! owned by one Parquet file: each segment trains its own k-means, so a cluster
//! id is segment-local and a query must probe every segment to cover its true
//! neighbours. This module builds the other shape: **one** Puffin artifact, not
//! owned by any data file, keyed by *global* cluster, whose graph nodes carry
//! `(segment_idx, row_id)`.
//!
//! The decoupling that makes this possible is already in the engine: a graph
//! node identifies a row by `(segment_id, row_id)`, and
//! [`crate::core::table::Table::fetch_results_by_id`] groups results by segment
//! and reads rows by local id. So a cluster's members can be contiguous in the
//! artifact while remaining scattered across the Parquet files, and the payload
//! fetch still resolves them. The Parquet files are never rewritten.
//!
//! ## Artifact layout
//!
//! One Puffin container holds:
//!
//! | Blob | Contents |
//! |---|---|
//! | `centroids` | global centroids (Parquet list column) + metric/quantizer metadata |
//! | `segments` | `segment_idx -> segment_id` table |
//! | `cluster_{c}.hnsw.graph` | Arrow IPC HNSW graph over cluster `c`'s codes |
//! | `cluster_{c}.node_meta` | `(segment_idx, row_id)` per graph node |
//!
//! `node_meta` is the only genuinely new structure; the graph and quantizer
//! payloads are the existing ones.
//!
//! ## Memory bound
//!
//! The build never holds the whole corpus. Assignment streams Parquet batches
//! into a fixed number of hash buckets on disk (`cluster_id % BUCKETS`), and
//! each bucket is then loaded, grouped by cluster, and written out one cluster
//! at a time. Working set is `corpus_bytes / BUCKETS` plus one cluster's graph.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io::{Cursor, Read, Write};
use std::sync::Arc;
use std::sync::atomic::Ordering as AtomicOrdering;

use crate::core::reader::object_store_reader::ObjectStoreReader;
use anyhow::{Context, Result};
use arrow::array::{Array, ArrayRef, Float32Builder, ListBuilder, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::StreamExt;
use object_store::ObjectStore;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::async_reader::ParquetRecordBatchStreamBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use roaring::RoaringBitmap;

// `hnsw_ivf` defines its own L1/Hamming/Jaccard distance wrappers (the prelude
// exports same-named types from `hnsw_rs::dist`); the graph variants are typed
// against the `hnsw_ivf` ones, so import those explicitly to shadow the glob.
use super::residency::{PREFETCH_MERGE_GAP, coalesce_spans};
// `probe_span_residency` is `mincore`-backed and only exists on Unix; every call
// site below sits inside a `#[cfg(unix)]` block.
#[cfg(unix)]
use super::residency::probe_span_residency;
use crate::core::index::hnsw_ivf::{
    DistHamming, DistJaccard, DistL1, HnswGraph, assign_to_centroids,
};
use crate::core::index::hnsw_rs::prelude::*;
use crate::core::index::{
    PreparedQuantizedQuery, Quantizer, QuantizerImpl, VectorMetric, VectorValue, global_centroids,
};
use crate::core::manifest::{IndexAlgorithm, ManifestEntry, TableIndexFile};
use crate::core::puffin::{
    PUFFIN_BLOB_HNSW_IVF_CENTROIDS, PUFFIN_BLOB_VECTOR_CLUSTER_CODES,
    PUFFIN_BLOB_VECTOR_CLUSTER_NODE_META, PUFFIN_BLOB_VECTOR_CLUSTER_SEGMENTS,
    PUFFIN_BLOB_VECTOR_CLUSTER_SHARDS, PUFFIN_BLOB_VECTOR_HNSW_GRAPH, PuffinReader, PuffinWriter,
};
use crate::core::reader::stats;
use crate::core::search::ScoredResult;
use object_store::ObjectStoreExt as _;
use parquet::file::reader::FileReader;

/// Default number of global clusters when the caller does not choose one.
pub const DEFAULT_CLUSTER_COUNT: usize = 1024;

/// Upper bound on automatically selected cluster count.
///
/// Scales `0.5 * sqrt(n)` up to `65_536` clusters (saturating at ~17.2B rows)
/// so 100M (`5,000`), 1B (`15,811`), and 10B (`50,000`) row tables stay near
/// balanced cluster sizes instead of saturating at 4,096.
pub const DEFAULT_CLUSTER_MAX_COUNT: usize = 65_536;

/// Cluster count threshold above which [`ClusterIndex::rank_probes`] lazily
/// builds a small in-memory navigable graph over centroids (`OnceLock`, zero
/// on-disk format change) instead of scanning every centroid per query.
pub const CENTROID_GRAPH_MIN_CLUSTERS: usize = 1_024;
const CENTROID_GRAPH_DEGREE: usize = 16;

/// Lightweight in-memory navigable graph over global cluster centroids.
///
/// Built lazily on first `rank_probes` when `centroids.len() >=
/// CENTROID_GRAPH_MIN_CLUSTERS`. Uses flat CSR adjacency (`degree <= 16` per
/// centroid) and greedy beam search so routing scales sublinearly at 100M–TB
/// cluster counts with zero on-disk format change and zero extra S3 GETs.
struct CentroidGraph {
    /// Flat row-major neighbor lists: `offsets[i]..offsets[i+1]` holds node `i`.
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

impl CentroidGraph {
    fn build(centroids: &[Vec<f32>], metric: VectorMetric) -> Option<Self> {
        let n = centroids.len();
        if n < CENTROID_GRAPH_MIN_CLUSTERS {
            return None;
        }
        let degree = CENTROID_GRAPH_DEGREE.min(n - 1);
        // Sample a bounded candidate pool per node (fast build, good long-range
        // connectivity across locality-ordered centroids).
        let stride = (n / 64).max(1);
        let mut offsets = Vec::with_capacity(n + 1);
        let mut neighbors = Vec::with_capacity(n * degree);
        offsets.push(0);

        let mut cand: Vec<(u32, f32)> = Vec::with_capacity(128);
        for i in 0..n {
            cand.clear();
            // Nearby centroids in locality order (local clustering) + strided
            // long-range links (small-world navigation).
            let local_radius = 16usize;
            let lo = i.saturating_sub(local_radius);
            let hi = (i + local_radius + 1).min(n);
            for j in lo..hi {
                if j != i {
                    cand.push((
                        j as u32,
                        metric_distance(metric, &centroids[i], &centroids[j]),
                    ));
                }
            }
            let mut s = (i * 2654435761usize) % stride;
            while s < n {
                if s != i && !(lo..hi).contains(&s) {
                    cand.push((
                        s as u32,
                        metric_distance(metric, &centroids[i], &centroids[s]),
                    ));
                }
                s += stride;
            }
            if cand.len() > degree {
                cand.select_nth_unstable_by(degree - 1, |a, b| a.1.total_cmp(&b.1));
                cand.truncate(degree);
            }
            cand.sort_by(|a, b| a.1.total_cmp(&b.1));
            for (nb, _) in &cand {
                neighbors.push(*nb);
            }
            offsets.push(neighbors.len() as u32);
        }
        Some(Self { offsets, neighbors })
    }

    /// Greedy beam search returning up to `probes` closest centroid IDs,
    /// sorted by ascending distance.
    fn search(
        &self,
        centroids: &[Vec<f32>],
        metric: VectorMetric,
        query: &[f32],
        probes: usize,
    ) -> Vec<usize> {
        use std::cmp::Reverse;
        let n = centroids.len();
        let ef = (probes.saturating_mul(4)).max(64).min(n);
        let mut visited = vec![false; n];
        // Min-heap of frontier candidates; max-heap of best `ef` results.
        #[derive(Clone, Copy)]
        struct OrdNode(u32, f32);
        impl PartialEq for OrdNode {
            fn eq(&self, other: &Self) -> bool {
                self.1.to_bits() == other.1.to_bits() && self.0 == other.0
            }
        }
        impl Eq for OrdNode {}
        impl PartialOrd for OrdNode {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for OrdNode {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.1
                    .total_cmp(&other.1)
                    .then_with(|| self.0.cmp(&other.0))
            }
        }

        let mut frontier: BinaryHeap<Reverse<OrdNode>> = BinaryHeap::with_capacity(ef);
        let mut best: BinaryHeap<OrdNode> = BinaryHeap::with_capacity(ef + 1);

        // Seed with evenly spaced entry points so search never gets trapped in
        // a single disconnected region.
        let seeds = 8usize.min(n);
        let step = (n / seeds).max(1);
        for s in 0..seeds {
            let idx = (s * step).min(n - 1);
            if !visited[idx] {
                visited[idx] = true;
                let d = metric_distance(metric, query, &centroids[idx]);
                let node = OrdNode(idx as u32, d);
                frontier.push(Reverse(node));
                best.push(node);
            }
        }

        while let Some(Reverse(curr)) = frontier.pop() {
            let worst = best.peek().map_or(f32::INFINITY, |b| b.1);
            if best.len() >= ef && curr.1 > worst {
                break;
            }
            let start = self.offsets[curr.0 as usize] as usize;
            let end = self.offsets[curr.0 as usize + 1] as usize;
            for &nb in &self.neighbors[start..end] {
                let nb_idx = nb as usize;
                if visited[nb_idx] {
                    continue;
                }
                visited[nb_idx] = true;
                let d = metric_distance(metric, query, &centroids[nb_idx]);
                let worst = best.peek().map_or(f32::INFINITY, |b| b.1);
                if best.len() < ef || d < worst {
                    let node = OrdNode(nb, d);
                    frontier.push(Reverse(node));
                    best.push(node);
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
        }

        let mut out: Vec<OrdNode> = best.into_vec();
        out.sort_unstable();
        out.truncate(probes);
        out.into_iter().map(|node| node.0 as usize).collect()
    }
}

/// Choose a bounded Voronoi cluster count automatically from corpus row count.
///
/// Uses a `0.5 * sqrt(n)` heuristic clamped to `[16, DEFAULT_CLUSTER_MAX_COUNT]`
/// for tables with at least 16 rows (and `n.max(1)` for smaller tables). On 1M
/// SIFT-128 (`m=0`), `k=500` stays near the Pareto knee between build time
/// (~34s) and high-recall QPS (407 QPS at 0.99 R@10).
pub fn auto_cluster_count(row_count: u64) -> usize {
    if row_count <= 16 {
        return row_count.max(1) as usize;
    }
    let root = (0.5 * (row_count as f64).sqrt()).round() as usize;
    root.clamp(16, DEFAULT_CLUSTER_MAX_COUNT)
}

/// Search execution scope for [`ClusterIndex`].
///
/// - [`ClusterGraphScope::Cluster`] *(default)* — S3-safe 512 MiB sharded
///   codes-first search.
/// - [`ClusterGraphScope::Global`] — opt-in disposable global-graph overlay
///   over flat code positions for local/RAM-resident unfiltered workloads.
///   Automatically gated on locality and `codes + adjacency <= 0.5 * M`; falls
///   back cleanly to sharded codes-first whenever ineligible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClusterGraphScope {
    #[default]
    Cluster,
    Global,
}

/// Magic header for serialized disposable global-graph overlay blobs (`BGGO`).
pub const GLOBAL_GRAPH_MAGIC: &[u8; 4] = b"BGGO";
const GLOBAL_GRAPH_VERSION: u32 = 1;
const GLOBAL_GRAPH_DEGREE: usize = 16;

/// Disposable global CSR graph overlay referencing positions inside the
/// sharded `cluster-codes` arrays.
///
/// Always optional and safe to drop or ignore: the 512 MiB sharded codes-first
/// layout remains the single source of truth on disk and over object storage.
#[derive(Debug, Clone)]
pub struct GlobalGraphOverlay {
    /// Target max out-degree per node.
    pub degree: usize,
    /// Flat CSR row offsets (`len == num_nodes + 1`).
    pub offsets: Vec<u32>,
    /// Flat CSR neighbor global node IDs (`len == offsets[num_nodes]`).
    pub neighbors: Vec<u32>,
    /// `global_id -> cluster_id`.
    pub node_cluster: Vec<u32>,
    /// `global_id -> local_id` within `cluster_id`.
    pub node_local: Vec<u32>,
}

impl GlobalGraphOverlay {
    /// Number of indexed nodes in the overlay.
    #[inline]
    pub fn len(&self) -> usize {
        self.node_cluster.len()
    }

    /// True if the overlay contains no nodes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.node_cluster.is_empty()
    }

    /// Approximate in-memory / on-disk footprint of the overlay in bytes.
    pub fn size_bytes(&self) -> u64 {
        let bytes = self.offsets.len().saturating_mul(4)
            + self.neighbors.len().saturating_mul(4)
            + self.node_cluster.len().saturating_mul(4)
            + self.node_local.len().saturating_mul(4)
            + 16;
        bytes as u64
    }

    /// Serialize the overlay with the `BGGO` v1 header.
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.len() as u32;
        let e = self.neighbors.len() as u32;
        let mut out = Vec::with_capacity(self.size_bytes() as usize + 4);
        out.extend_from_slice(GLOBAL_GRAPH_MAGIC);
        out.extend_from_slice(&GLOBAL_GRAPH_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.degree as u32).to_le_bytes());
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&e.to_le_bytes());
        for &v in &self.offsets {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.neighbors {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.node_cluster {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.node_local {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Deserialize and validate a `BGGO` v1 overlay blob.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 20 || &bytes[0..4] != GLOBAL_GRAPH_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        if version != GLOBAL_GRAPH_VERSION {
            return None;
        }
        let degree = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        let n = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let e = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
        let expected_u32s = (n + 1).checked_add(e)?.checked_add(n)?.checked_add(n)?;
        let expected_len = 20usize.checked_add(expected_u32s.checked_mul(4)?)?;
        if bytes.len() != expected_len {
            return None;
        }
        let mut off = 20usize;
        let read_vec = |buf: &[u8], pos: &mut usize, count: usize| -> Vec<u32> {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                let val =
                    u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
                v.push(val);
                *pos += 4;
            }
            v
        };
        let offsets = read_vec(bytes, &mut off, n + 1);
        let neighbors = read_vec(bytes, &mut off, e);
        let node_cluster = read_vec(bytes, &mut off, n);
        let node_local = read_vec(bytes, &mut off, n);
        if *offsets.last()? as usize != e {
            return None;
        }
        if neighbors.iter().any(|&nb| nb as usize >= n) {
            return None;
        }
        Some(Self {
            degree,
            offsets,
            neighbors,
            node_cluster,
            node_local,
        })
    }
}

/// Estimated adjacency bytes for a global CSR graph with degree `m`.
#[inline]
pub fn estimate_global_graph_bytes(row_count: u64, degree: usize) -> u64 {
    // offsets (4 B) + node_cluster (4 B) + node_local (4 B) + neighbors (m * 4 B)
    row_count.saturating_mul((degree as u64).saturating_mul(4).saturating_add(12))
}

/// Default HNSW graph degree.
pub const DEFAULT_CLUSTER_M: usize = 16;

/// Default HNSW construction beam.
pub const DEFAULT_CLUSTER_EF_CONSTRUCTION: usize = 200;

/// Default target size for each sequential Puffin shard: 512 MiB (536,870,912 bytes).
///
/// Adheres to Apache Iceberg's standard default target file size (512 MiB)
/// and strictly respects cloud object storage single-PUT boundaries (e.g. AWS S3 5 GiB limit).
pub const DEFAULT_TARGET_SHARD_BYTES: usize = 536_870_912;

/// Target shard size in bytes ([`DEFAULT_TARGET_SHARD_BYTES`]).
pub fn target_shard_bytes() -> usize {
    DEFAULT_TARGET_SHARD_BYTES
}

/// Rows sampled for global k-means training.
///
/// 1–2 % of a 10M-row table. Training on a sample is what keeps the centroid
/// fit bounded; the full assignment pass still touches every row.
pub const DEFAULT_SAMPLE_BUDGET: usize = 200_000;

/// Number of on-disk hash buckets used to bound build memory.
#[cfg(test)]
mod bucket_count_tests {
    use super::*;

    #[test]
    fn bucket_count_bounds_each_spill_to_256_mb() {
        // 100M rows at 128 dimensions of f32 is about 51 GB of spilled records.
        let bytes = 100_000_000usize * 128 * 4;
        let buckets = build_bucket_count(bytes);
        assert!(buckets >= 64, "at least the floor");
        assert_eq!(buckets, bytes.div_ceil(256 * 1024 * 1024).clamp(64, 1024));
        assert!(buckets > 64, "100M vectors must exceed the fixed 64 of old");
        // Small tables keep the floor rather than spilling a single tiny file.
        assert_eq!(build_bucket_count(1_000_000), 64);
        // Very large tables are capped so the loop stays bounded.
        assert_eq!(build_bucket_count(1usize << 42), 1024);
    }

    #[test]
    fn bucket_parallelism_stays_within_bounds() {
        // Reading the environment in a test is racy, so this asserts only the
        // bounds the parser enforces, which is what protects the build from a
        // window that would hold the whole artifact in memory.
        let n = bucket_parallelism();
        assert!((1..=8).contains(&n), "window {n} outside 1..=8");
    }
}

/// Root directory for the bucket and shard spill of a table level build.
/// Honors the standard OS `TMPDIR` via [`std::env::temp_dir`].
fn build_spill_root() -> std::path::PathBuf {
    std::env::temp_dir()
}

/// Remove spill directories left behind by a build that was killed outright.
///
/// The index deletes its own temporary directory on drop, but an OOM kill or a
/// SIGKILL leaves it in place, and at 100M each one is tens of GB.
fn sweep_stale_spill_dirs(root: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        if !entry
            .file_name()
            .to_string_lossy()
            .starts_with("bdb-cluster-")
        {
            continue;
        }
        let age = entry
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|m| now.duration_since(m).ok());
        if age.map(|a| a.as_secs() > 6 * 3600).unwrap_or(false) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// Free bytes available to this user on the filesystem holding `path`.
#[cfg(unix)]
fn available_spill_bytes(path: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c_path` is a valid NUL terminated path and `stat` is writable.
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    Some((stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64))
}

/// Free space is not read on non unix hosts; the caller then skips the check.
#[cfg(not(unix))]
fn available_spill_bytes(_path: &std::path::Path) -> Option<u64> {
    None
}

fn build_bucket_count(total_vector_bytes: usize) -> usize {
    // Sizing buckets to roughly 256 MB of spilled records keeps the grouped
    // heap transient bounded regardless of table size.
    let target = 256 * 1024 * 1024;
    total_vector_bytes.div_ceil(target).clamp(64, 1024)
}

/// Number of buckets read, grouped, and built together.
fn bucket_parallelism() -> usize {
    3
}

/// Per-node locator: which data file, and which row inside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeMeta {
    /// Index into [`ClusterIndex::segment_table`].
    pub segment_idx: u32,
    /// Row position within that segment's Parquet file.
    pub row_id: u32,
}

/// Magic header for a flat `cluster-codes` Puffin blob (`BSCD`).
const CODES_BLOB_MAGIC: [u8; 4] = *b"BSCD";

/// Current version of the `cluster-codes` binary format.
const CODES_BLOB_VERSION: u32 = 1;

/// Fixed 16-byte header preceding the contiguous codes array:
/// `[magic: 4][version: u32][num_vectors: u32][code_len: u32]`.
/// 16-byte alignment keeps SIMD loads and `f32` casts naturally aligned.
const CODES_HEADER_LEN: usize = 16;

/// Number of probed clusters advised per pipelined batch on local stores.
const LOCAL_PREFETCH_BATCH: usize = 4;

/// Number of probed clusters hydrated per pipelined batch on remote stores.
const REMOTE_PIPELINE_BATCH: usize = 8;

/// Maximum concurrent shard range GETs per remote hydration batch.
const REMOTE_SHARD_CONCURRENCY: usize = 8;

/// Execution mode for table-level cluster search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterSearchMode {
    /// Use the codes-only first stage whenever the shard carries `cluster-codes`
    /// blobs, falling back to HNSW graph traversal for legacy artifacts.
    Auto,
    /// Prefer codes-only scanning when available (same as `Auto`).
    Codes,
    /// Force full HNSW graph deserialization and beam traversal (useful for A/B
    /// benchmarking against codes-only search on the same artifact).
    Graph,
}

/// Per-table / per-query execution knobs for [`ClusterIndex`] (replaces the
/// removed `BDB_CLUSTER_*` / `BDB_INDEX_RESIDENCY_PROBE` ablation env vars
/// without expanding the runtime environment surface).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterSearchOptions {
    pub mode: ClusterSearchMode,
    /// Issue `posix_fadvise` / `F_RDADVISE` ahead of probed batches and winners.
    pub prefetch: bool,
    /// Hydrate `node_meta` only for clusters contributing to the top-`k`.
    pub selective_meta: bool,
    /// Coalesce missing mapped spans into sequential `pread` calls instead of
    /// letting them arrive as 4-KiB demand faults.
    pub streaming: bool,
    /// Probe span residency via `mincore` even when `streaming` is disabled.
    pub residency_probe: bool,
}

impl Default for ClusterSearchOptions {
    fn default() -> Self {
        Self {
            mode: ClusterSearchMode::Auto,
            prefetch: true,
            selective_meta: true,
            streaming: true,
            residency_probe: false,
        }
    }
}

impl ClusterSearchOptions {
    pub const fn to_bits(self) -> u8 {
        let mode_bits = match self.mode {
            ClusterSearchMode::Auto => 0u8,
            ClusterSearchMode::Codes => 1u8,
            ClusterSearchMode::Graph => 2u8,
        };
        mode_bits
            | ((self.prefetch as u8) << 2)
            | ((self.selective_meta as u8) << 3)
            | ((self.streaming as u8) << 4)
            | ((self.residency_probe as u8) << 5)
    }

    pub const fn from_bits(bits: u8) -> Self {
        let mode = match bits & 0b11 {
            1 => ClusterSearchMode::Codes,
            2 => ClusterSearchMode::Graph,
            _ => ClusterSearchMode::Auto,
        };
        Self {
            mode,
            prefetch: (bits & (1 << 2)) != 0,
            selective_meta: (bits & (1 << 3)) != 0,
            streaming: (bits & (1 << 4)) != 0,
            residency_probe: (bits & (1 << 5)) != 0,
        }
    }
}

/// Byte slices of one cluster's blobs inside a Puffin container.
#[derive(Debug, Clone, Copy)]
pub struct ClusterSlices {
    pub graph: (usize, usize),
    pub node_meta: (usize, usize),
    /// Optional contiguous flat codes blob (`org.apache.iceberg.vector.cluster-codes`).
    /// `None` on legacy artifacts built before the split-blob layout existed.
    pub codes: Option<(usize, usize)>,
}

/// One shard's entry in the artifact's shard descriptor.
///
/// Shard 0 carries this list as a Puffin blob. A remote client reads it once and
/// learns which shard owns which cluster without a HEAD and two ranged reads per
/// shard, which at 100M is 78 shards and 234 requests before the first query.
/// `cluster_start` and `cluster_end` are inclusive and come from the builder,
/// which writes clusters to shards in ascending id order.
///
/// `bytes` is the shard's object size. It is recorded so a client can size a
/// range read or report artifact bytes without a HEAD per shard.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct ShardDescriptor {
    path: String,
    cluster_start: usize,
    cluster_end: usize,
    bytes: u64,
}

/// The shard paths a descriptor blob names, in either of its two forms.
///
/// Returns `None` when the blob is neither form, so the caller can fall through
/// to treating the container as a single shard.
fn shard_paths_from_descriptor(bytes: &[u8]) -> Option<Vec<String>> {
    if let Ok(descriptors) = serde_json::from_slice::<Vec<ShardDescriptor>>(bytes) {
        return Some(descriptors.into_iter().map(|d| d.path).collect());
    }
    serde_json::from_slice::<Vec<String>>(bytes).ok()
}

/// Read the shard descriptor from shard 0's footer.
///
/// Returns `None` for an artifact written before the descriptor existed, in
/// which case the caller falls back to reading every shard footer. Returns an
/// error only when the blob is present and unparseable, because silently
/// treating a corrupt descriptor as absent would double the open cost without
/// saying so.
async fn read_shard_descriptors(
    store: &Arc<dyn object_store::ObjectStore>,
    path: &str,
    footer: &crate::core::puffin::PuffinFooter,
) -> Result<Option<Vec<ShardDescriptor>>> {
    let Some((offset, len)) = blob_range_in_footer(footer, PUFFIN_BLOB_VECTOR_CLUSTER_SHARDS)
    else {
        return Ok(None);
    };
    let bytes = store
        .get_range(&object_store::path::Path::from(path), offset..offset + len)
        .await?;
    if let Ok(descriptors) = serde_json::from_slice::<Vec<ShardDescriptor>>(&bytes) {
        return Ok(Some(descriptors));
    }
    // A `Vec<String>` is the pre-descriptor form: paths only, no ranges, so the
    // caller has to read every footer. Recognizing it keeps older artifacts
    // loadable instead of failing their opens outright.
    if serde_json::from_slice::<Vec<String>>(&bytes).is_ok() {
        return Ok(None);
    }
    anyhow::bail!("shard descriptor in '{path}' is neither a range list nor a path list")
}

/// A sequential Puffin shard of the cluster index.
#[derive(Clone)]
pub struct ClusterShard {
    /// Zero-based sequential shard index.
    pub shard_idx: usize,
    /// Storage path if loaded from or written to an object store.
    pub file_path: Option<String>,
    /// Range of global cluster IDs contained in this shard: [start, end] inclusive.
    pub cluster_range: (usize, usize),
    /// Container bytes (can be memory-mapped or owned).
    pub container: Bytes,
    /// Byte offsets and lengths for each cluster's blobs inside this shard.
    pub cluster_slices: HashMap<usize, ClusterSlices>,
}

/// Open one Puffin shard as a byte view the kernel can reclaim.
///
/// `load_sharded` used to read every shard into owned `Bytes`, so a 40 GB
/// table level index became 40 GB of anonymous memory before the first query.
/// Under any cache budget smaller than the artifact that is an OOM kill, which
/// is exactly what a 16 GiB scope did at 100M. Mapping the shard keeps the
/// bytes file backed and evictable, and the prefetch advice issues the
/// readahead that a graph traversal would otherwise turn into 4 KB faults.
async fn open_shard_container(
    store: Arc<dyn object_store::ObjectStore>,
    path: &str,
) -> anyhow::Result<Bytes> {
    use crate::core::cache::DiskCache;
    // No `WILLNEED` here. A 78 shard artifact is 43 GB, so prefetching every
    // shard on load reads the whole index before the first query and the memory
    // cap evicts it before the second. The probed clusters are advised instead,
    // in `prefetch_clusters`, once a query knows which ones it needs.
    match DiskCache::new(store.clone()).get_mmap(path).await {
        Ok(mmap) => Ok(Bytes::from_owner(MmapOwner(mmap))),
        Err(_) => Ok(store
            .get(&object_store::path::Path::from(path))
            .await?
            .bytes()
            .await?),
    }
}

/// True when `blob` lies entirely inside the span `[start, start + len)`.
fn span_covers(start: usize, len: usize, blob: (usize, usize)) -> bool {
    let (blob_off, blob_len) = blob;
    blob_off >= start && blob_off + blob_len <= start + len
}

/// Warm non-resident shard byte ranges into the OS page cache in sequential
/// buffered reads, dropping the transient scratch buffer immediately.
///
/// Buffered rather than direct: `read_exact_at` populates the kernel page cache
/// while issuing large sequential device requests instead of 4-KiB page faults.
/// Dropping the scratch buffer keeps `CachedClusterCodes` as a zero-copy `mmap`
/// slice with zero anonymous heap duplication alongside page cache.
#[cfg(unix)]
fn warm_shard_spans(file: &std::fs::File, spans: &[(usize, usize)]) -> std::io::Result<u64> {
    use std::os::unix::fs::FileExt;
    const MAX_CHUNK: usize = 4 * 1024 * 1024;
    let max_buf = spans
        .iter()
        .map(|(_, l)| *l)
        .max()
        .unwrap_or(0)
        .min(MAX_CHUNK);
    if max_buf == 0 {
        return Ok(0);
    }
    let mut scratch = vec![0u8; max_buf];
    let mut total_bytes = 0u64;
    for &(off, len) in spans {
        let mut pos = 0;
        while pos < len {
            let chunk = (len - pos).min(MAX_CHUNK);
            file.read_exact_at(&mut scratch[..chunk], (off + pos) as u64)?;
            pos += chunk;
            total_bytes += chunk as u64;
        }
    }
    Ok(total_bytes)
}

/// Byte budget for the deserialized cluster cache, in KiB.
///
/// The cache held 64 entries regardless of the memory envelope. At 100M that is
/// 64 of 40,100 clusters, which cannot hold anything a later query wants, so
/// every probe re-deserialized its graph out of a shard mapping whose pages were
/// already being reclaimed: the 16 GiB sweep measured 250 MB/s of refaults while
/// the 8 GiB budget sat unused.
///
/// Quarter of the resolved memory cache budget (`BDB_CACHE_GB`), because shard
/// mappings share the same host RAM and OS page cache is cheaper to lose.
fn cluster_cache_budget_kib() -> u64 {
    let gb = crate::core::resources::cache_gb_from_env();
    (gb.saturating_mul(1024 * 1024) / 4).max(1)
}

/// Cache key unifying full graphs, codes-only blobs, and per-cluster node
/// metadata under a single byte-weighed memory budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ClusterCacheKey {
    Graph(usize),
    Codes(usize),
    NodeMeta(usize),
}

/// One deserialized cluster, as the cache holds it.
///
/// `bytes` is the size of the two blobs the store returned for the cluster. It
/// is the weight the cache budgets for. Weighing the decoded graph instead
/// (`HnswGraph::footprint_bytes`, which reports Arrow's
/// `get_array_memory_size`) overstated a cluster by roughly 5x on the measured
/// arm: 299 resident clusters weighed 2 GiB while the whole process, Python and
/// numpy included, peaked at 529 MB. The graph is decoded with
/// `load_from_bytes_owned`, so it aliases the fetched buffer rather than copying
/// it — the fetched bytes *are* the resident cost, and they are also the cost the
/// object store bills for, so one number serves both purposes.
struct CachedCluster {
    graph: HnswGraph,
    node_meta: Vec<NodeMeta>,
    /// Bytes returned by the store for this cluster's graph and metadata blobs.
    bytes: usize,
}

/// Zero-copy view of one cluster's contiguous flat codes blob.
struct CachedClusterCodes {
    /// Full blob bytes (including 16-byte header). Aliases the mmap on local
    /// stores or the fetched HTTP buffer on remote stores.
    bytes: Bytes,
    /// Number of vectors in the cluster (matching `node_meta.len()`).
    num_vectors: usize,
    /// Fixed byte stride per vector code.
    code_len: usize,
    /// `(shard_idx, file_offset)` for local `mmap` slices so Moka cache hits
    /// can still detect kernel page-cache eviction and warm missing pages.
    file_origin: Option<(usize, usize)>,
}

impl CachedClusterCodes {
    #[inline]
    fn data(&self) -> &[u8] {
        &self.bytes[CODES_HEADER_LEN..]
    }
}

/// Cached per-cluster `(segment_idx, row_id)` table for Phase 3 winner resolution.
struct CachedNodeMeta {
    entries: Vec<NodeMeta>,
    /// Resident weight in bytes (maximum of decoded heap size and raw blob size).
    bytes: usize,
}

#[derive(Clone)]
enum CachedClusterEntry {
    Graph(Arc<CachedCluster>),
    Codes(Arc<CachedClusterCodes>),
    NodeMeta(Arc<CachedNodeMeta>),
}

impl CachedClusterEntry {
    fn weight_bytes(&self) -> usize {
        match self {
            CachedClusterEntry::Graph(c) => c.bytes,
            CachedClusterEntry::Codes(c) => c.bytes.len(),
            CachedClusterEntry::NodeMeta(m) => m.bytes,
        }
    }
}

/// Weighed size of one unified cache entry, in KiB.
fn cache_entry_kib(value: &CachedClusterEntry) -> u32 {
    ((value.weight_bytes() / 1024) as u32).max(1)
}

/// Async singleflight gate deduplicating concurrent remote fetches per key.
///
/// When multiple concurrent queries miss the same shard footer or cluster blob,
/// only the first caller (`Claim::Leader`) issues the object-store request;
/// concurrent peers (`Claim::Follower`) receive a `watch::Receiver<bool>` and
/// await the leader's completion. Dropping [`SingleFlightGuard`] unconditionally
/// removes the entry and wakes all waiters, even on task cancellation or panic.
struct SingleFlight<K: Eq + std::hash::Hash + Clone> {
    inflight: Arc<parking_lot::Mutex<HashMap<K, tokio::sync::watch::Receiver<bool>>>>,
}

impl<K: Eq + std::hash::Hash + Clone> Default for SingleFlight<K> {
    fn default() -> Self {
        Self {
            inflight: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        }
    }
}

enum SingleFlightClaim<K: Eq + std::hash::Hash + Clone> {
    Leader(SingleFlightGuard<K>),
    Follower(tokio::sync::watch::Receiver<bool>),
}

struct SingleFlightGuard<K: Eq + std::hash::Hash + Clone> {
    key: K,
    tx: Option<tokio::sync::watch::Sender<bool>>,
    inflight: Arc<parking_lot::Mutex<HashMap<K, tokio::sync::watch::Receiver<bool>>>>,
}

impl<K: Eq + std::hash::Hash + Clone> Drop for SingleFlightGuard<K> {
    fn drop(&mut self) {
        self.inflight.lock().remove(&self.key);
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(true);
        }
    }
}

impl<K: Eq + std::hash::Hash + Clone> SingleFlight<K> {
    fn try_claim(&self, key: K) -> SingleFlightClaim<K> {
        let mut map = self.inflight.lock();
        if let Some(rx) = map.get(&key) {
            return SingleFlightClaim::Follower(rx.clone());
        }
        let (tx, rx) = tokio::sync::watch::channel(false);
        map.insert(key.clone(), rx);
        SingleFlightClaim::Leader(SingleFlightGuard {
            key,
            tx: Some(tx),
            inflight: self.inflight.clone(),
        })
    }
}

/// Wait for a batch of singleflight peer receivers to signal completion.
async fn await_singleflight_peers(peers: Vec<tokio::sync::watch::Receiver<bool>>) {
    for mut rx in peers {
        let _ = rx.wait_for(|&done| done).await;
    }
}

/// Encode pre-quantized uniform-length byte codes into a self-describing flat
/// `cluster-codes` blob.
fn encode_codes_blob(encoded: &[Vec<u8>]) -> Result<Vec<u8>> {
    let num_vectors = u32::try_from(encoded.len())
        .map_err(|_| anyhow::anyhow!("cluster has too many vectors for codes blob"))?;
    let code_len = encoded.first().map(|c| c.len()).unwrap_or(0);
    let code_len_u32 = u32::try_from(code_len)
        .map_err(|_| anyhow::anyhow!("code length {code_len} overflows u32"))?;
    let mut out = Vec::with_capacity(CODES_HEADER_LEN + encoded.len().saturating_mul(code_len));
    out.extend_from_slice(&CODES_BLOB_MAGIC);
    out.extend_from_slice(&CODES_BLOB_VERSION.to_le_bytes());
    out.extend_from_slice(&num_vectors.to_le_bytes());
    out.extend_from_slice(&code_len_u32.to_le_bytes());
    for (idx, code) in encoded.iter().enumerate() {
        if code.len() != code_len {
            anyhow::bail!(
                "cluster codes blob requires uniform code length: expected {code_len}, got {} at index {idx}",
                code.len()
            );
        }
        out.extend_from_slice(code);
    }
    Ok(out)
}

/// Encode unquantized `f32` vectors into a self-describing flat `cluster-codes`
/// blob (little-endian `f32`, stride `dim * 4`).
fn encode_f32_codes_blob(vectors: &[Vec<f32>]) -> Result<Vec<u8>> {
    let num_vectors = u32::try_from(vectors.len())
        .map_err(|_| anyhow::anyhow!("cluster has too many vectors for f32 codes blob"))?;
    let dim = vectors.first().map(|v| v.len()).unwrap_or(0);
    let code_len = dim.saturating_mul(4);
    let code_len_u32 = u32::try_from(code_len)
        .map_err(|_| anyhow::anyhow!("f32 code length {code_len} overflows u32"))?;
    let mut out = Vec::with_capacity(CODES_HEADER_LEN + vectors.len().saturating_mul(code_len));
    out.extend_from_slice(&CODES_BLOB_MAGIC);
    out.extend_from_slice(&CODES_BLOB_VERSION.to_le_bytes());
    out.extend_from_slice(&num_vectors.to_le_bytes());
    out.extend_from_slice(&code_len_u32.to_le_bytes());
    for (idx, vec) in vectors.iter().enumerate() {
        if vec.len() != dim {
            anyhow::bail!(
                "cluster f32 codes blob requires uniform dim: expected {dim}, got {} at index {idx}",
                vec.len()
            );
        }
        for &val in vec {
            out.extend_from_slice(&val.to_le_bytes());
        }
    }
    Ok(out)
}

/// Validate and wrap a `cluster-codes` blob zero-copy.
fn parse_codes_blob(bytes: Bytes) -> Result<CachedClusterCodes> {
    if bytes.len() < CODES_HEADER_LEN {
        anyhow::bail!(
            "cluster codes blob truncated: {} bytes < header {CODES_HEADER_LEN}",
            bytes.len()
        );
    }
    if bytes[0..4] != CODES_BLOB_MAGIC {
        anyhow::bail!("cluster codes blob has invalid magic");
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != CODES_BLOB_VERSION {
        anyhow::bail!("unsupported cluster codes blob version {version}");
    }
    let num_vectors = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let code_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let expected = CODES_HEADER_LEN
        .checked_add(
            num_vectors
                .checked_mul(code_len)
                .ok_or_else(|| anyhow::anyhow!("cluster codes blob size overflow"))?,
        )
        .ok_or_else(|| anyhow::anyhow!("cluster codes blob size overflow"))?;
    if bytes.len() != expected {
        anyhow::bail!(
            "cluster codes blob length mismatch: expected {expected} ({num_vectors} x {code_len} + {CODES_HEADER_LEN}), got {}",
            bytes.len()
        );
    }
    Ok(CachedClusterCodes {
        bytes,
        num_vectors,
        code_len,
        file_origin: None,
    })
}

/// Reorder global centroids by spatial locality so that centroids frequently
/// co-probed by a query receive adjacent cluster IDs and pack into the same
/// sequential Puffin shard.
///
/// Uses deterministic recursive furthest-pair projection bisection (a high-
/// dimensional space-filling ordering in $O(k \log k \cdot d)$) with Hilbert-
/// style seam flipping so consecutive subtrees stay close across split
/// boundaries. Because centroids are ordered *before* row assignment and shard
/// partitioning, shards retain strictly monotonic `[cluster_start..=cluster_end]`
/// ranges for [`ShardDescriptor`] routing.
fn order_centroids_by_locality(centroids: &mut [Vec<f32>]) {
    if centroids.len() <= 2 {
        return;
    }
    let dim = centroids.first().map(|c| c.len()).unwrap_or(0);
    if dim == 0 {
        return;
    }

    fn sq_dist(a: &[f32], b: &[f32]) -> f32 {
        let mut s = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = x - y;
            s += d * d;
        }
        s
    }

    fn recurse(slice: &mut [Vec<f32>], dim: usize) {
        let n = slice.len();
        if n <= 2 {
            return;
        }
        // Compute mean in f64 for numerical stability.
        let mut mean = vec![0.0f64; dim];
        for c in slice.iter() {
            for (m, &v) in mean.iter_mut().zip(c.iter()) {
                *m += v as f64;
            }
        }
        let inv_n = 1.0 / (n as f64);
        let mean_f32: Vec<f32> = mean.into_iter().map(|v| (v * inv_n) as f32).collect();

        // Pivot 1: centroid furthest from the mean.
        let mut p1_idx = 0usize;
        let mut max_d1 = -1.0f32;
        for (i, c) in slice.iter().enumerate() {
            let d = sq_dist(c, &mean_f32);
            if d > max_d1 {
                max_d1 = d;
                p1_idx = i;
            }
        }

        // Pivot 2: centroid furthest from Pivot 1 (principal spread axis).
        let p1 = slice[p1_idx].clone();
        let mut p2_idx = p1_idx;
        let mut max_d2 = -1.0f32;
        for (i, c) in slice.iter().enumerate() {
            let d = sq_dist(c, &p1);
            if d > max_d2 {
                max_d2 = d;
                p2_idx = i;
            }
        }
        if max_d2 <= 0.0 {
            return;
        }

        let dir: Vec<f32> = slice[p2_idx]
            .iter()
            .zip(p1.iter())
            .map(|(&b, &a)| b - a)
            .collect();

        let mut indexed: Vec<(f32, usize)> = slice
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let proj: f32 = c
                    .iter()
                    .zip(p1.iter())
                    .zip(dir.iter())
                    .map(|((&v, &a), &d)| (v - a) * d)
                    .sum();
                (proj, i)
            })
            .collect();
        indexed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut reordered: Vec<Vec<f32>> = Vec::with_capacity(n);
        for (_, idx) in indexed {
            reordered.push(std::mem::take(&mut slice[idx]));
        }
        for (dst, src) in slice.iter_mut().zip(reordered) {
            *dst = src;
        }

        let mid = n / 2;
        let (left, right) = slice.split_at_mut(mid);
        recurse(left, dim);
        recurse(right, dim);

        // Hilbert-style continuity across the bisection seam: flip `right` if
        // its tail is closer to `left`'s tail than its head is.
        if let (Some(l_last), Some(r_first), Some(r_last)) =
            (left.last(), right.first(), right.last())
            && sq_dist(l_last, r_last) < sq_dist(l_last, r_first)
        {
            right.reverse();
        }
    }

    recurse(centroids, dim);
}

/// Read a shard's Puffin footer with two ranged reads.
///
/// The footer is self-locating: the trailing 12 bytes carry its length and flags,
/// and the payload sits exactly that far before them. This is what lets a remote
/// client learn a shard's cluster offsets without transferring the shard.
async fn read_remote_footer(
    store: &Arc<dyn object_store::ObjectStore>,
    path: &str,
) -> Result<(crate::core::puffin::PuffinFooter, u64)> {
    let object = object_store::path::Path::from(path);
    let size = store.head(&object).await?.size;
    let trailer_len = crate::core::puffin::PUFFIN_FOOTER_TRAILER_LEN as u64;
    if size < trailer_len {
        anyhow::bail!("'{path}' is {size} bytes, too small to be a Puffin container");
    }
    let tail = store.get_range(&object, size - trailer_len..size).await?;
    let (footer_size, flags) = crate::core::puffin::parse_footer_trailer(&tail)?;
    let footer_start = size
        .checked_sub(trailer_len + footer_size as u64)
        .ok_or_else(|| {
            anyhow::anyhow!("'{path}' declares a {footer_size} byte footer beyond its start")
        })?;
    let payload = store
        .get_range(&object, footer_start..size - trailer_len)
        .await?;
    let footer = crate::core::puffin::parse_footer_payload(&payload, flags)?;
    // Footer reads are cluster range reads: they are what lets a client learn a
    // cluster's offsets. Counting them here keeps the request total honest
    // whether the read happens at open or in the middle of a query.
    stats::CLUSTER_RANGE_GETS.fetch_add(2, AtomicOrdering::Relaxed);
    stats::CLUSTER_RANGE_BYTES
        .fetch_add((tail.len() + payload.len()) as u64, AtomicOrdering::Relaxed);
    Ok((footer, size))
}

use super::residency::MmapOwner;

/// A table-level, cluster-keyed vector index.
///
/// Holds the container shards and deserializes a cluster's graph on demand, so
/// opening the index costs one object-store read plus the centroid/segment
/// tables — not the whole graph. When the index exceeds the target shard size
/// (512 MiB default), it is sequentially partitioned into contiguous Puffin
/// shards.
pub struct ClusterIndex {
    /// Vector column this artifact indexes.
    pub column: String,
    /// Vector dimensionality.
    pub dim: usize,
    /// Distance metric.
    pub metric: VectorMetric,
    /// Global centroids, one per cluster.
    pub centroids: Vec<Vec<f32>>,
    /// Lazily constructed in-memory centroid routing graph (built only when
    /// `centroids.len() >= CENTROID_GRAPH_MIN_CLUSTERS`).
    centroid_graph: std::sync::OnceLock<Option<CentroidGraph>>,
    /// Active graph scope (`0 = Cluster`, `1 = Global`). Defaults to `Cluster`.
    graph_scope: std::sync::atomic::AtomicU8,
    /// Optional disposable global-graph overlay over `cluster-codes` positions.
    global_graph: std::sync::OnceLock<Option<GlobalGraphOverlay>>,
    /// Quantizer used for the graph codes, if any.
    pub quantizer: Option<QuantizerImpl>,
    /// `segment_idx -> segment_id`.
    pub segment_table: Vec<String>,
    /// Manifest version this artifact was built from.
    pub manifest_version: u64,
    /// Total indexed rows.
    pub record_count: i64,
    /// Sequential Puffin shards.
    pub shards: Vec<ClusterShard>,
    /// Mapping from global cluster_id to the containing shard index.
    pub cluster_to_shard: HashMap<usize, usize>,
    /// Local filesystem root of the store holding the shards, when it is local.
    ///
    /// The shards are mapped without prefetch, so a query advises the page cache
    /// for the byte ranges it is about to touch. That needs a file descriptor,
    /// which only a local store has; remote stores keep `None` and rely on the
    /// object store's own range reads.
    local_root: Option<std::path::PathBuf>,
    /// Lazily opened read-only file handles for local shards, indexed by `shard_idx`.
    /// Unix only: the fadvise/`mincore` residency paths are the only readers.
    #[cfg(unix)]
    local_files: Vec<std::sync::OnceLock<Option<std::fs::File>>>,
    /// Unified byte-weighed cache for cluster graphs, flat codes blobs, and
    /// per-cluster node metadata tables.
    cache: moka::sync::Cache<ClusterCacheKey, CachedClusterEntry>,
    /// Cluster slices resolved lazily for remote shards, keyed by shard index.
    ///
    /// A remote open reads shard 0 and the shard descriptor only, so shards 1..N
    /// have no slice map when the index is constructed. The first query to probe
    /// a shard reads that shard's footer (two ranged reads) and caches the map
    /// here; later queries reuse it. A `std::sync::Mutex` is enough because the
    /// critical sections are a lookup and an insert with no await between them.
    remote_slices: std::sync::Mutex<HashMap<usize, Arc<HashMap<usize, ClusterSlices>>>>,
    /// Singleflight gates deduplicating concurrent remote footer and blob GETs.
    inflight_footers: SingleFlight<usize>,
    inflight_codes: SingleFlight<usize>,
    inflight_meta: SingleFlight<usize>,
    inflight_clusters: SingleFlight<usize>,
    /// Bounded cache of compiled per-cluster deleted `local_id` bitmaps keyed
    /// by a [`ClusterDeleteSet`] fingerprint (most recent at the back).
    delete_mask_cache: std::sync::Mutex<Vec<(u128, Arc<ClusterDeleteMask>)>>,
    /// Separate bounded cache for scalar-prefilter `Allow` masks so ad-hoc
    /// filters never evict hot delete masks.
    allow_mask_cache: std::sync::Mutex<Vec<(u128, Arc<ClusterDeleteMask>)>>,
    /// Optional temporary directory backing memory-mapped build shards.
    pub _temp_dir: Option<std::path::PathBuf>,
}

/// Row-level visibility filter mapped to a [`ClusterIndex`]'s `segment_table`.
///
/// - [`ClusterRowFilter::Exclude`] skips `(segment_idx, row_id)` pairs marked
///   deleted by committed `Position` delete files or `DeletionVector`s.
/// - [`ClusterRowFilter::Allow`] restricts search exclusively to the listed
///   `(segment_idx, row_id)` pairs (an exact scalar prefilter with position
///   deletes already subtracted). An empty `Allow` set matches zero rows.
#[derive(Debug, Clone)]
pub enum ClusterRowFilter {
    Exclude(ClusterDeleteSet),
    Allow(ClusterDeleteSet),
}

impl ClusterRowFilter {
    #[inline]
    pub fn set(&self) -> &ClusterDeleteSet {
        match self {
            ClusterRowFilter::Exclude(s) | ClusterRowFilter::Allow(s) => s,
        }
    }

    #[inline]
    pub fn is_allow(&self) -> bool {
        matches!(self, ClusterRowFilter::Allow(_))
    }

    #[inline]
    pub fn allows_segment_row(&self, segment_idx: u32, row_id: u32) -> bool {
        match self {
            ClusterRowFilter::Exclude(s) => !s.is_deleted(segment_idx, row_id),
            ClusterRowFilter::Allow(s) => s.is_deleted(segment_idx, row_id),
        }
    }
}

/// Position-delete filter mapped to a [`ClusterIndex`]'s `segment_table`.
///
/// Keys are `segment_idx` (index into [`ClusterIndex::segment_table`]) and
/// values are deleted row ids within that segment. Built from committed
/// `Position` delete files and `DeletionVector`s; equality deletes are
/// handled by the per-segment fallback path.
#[derive(Debug, Clone)]
pub struct ClusterDeleteSet {
    by_segment: HashMap<u32, RoaringBitmap>,
    fingerprint: u128,
    total_deleted: u64,
}

impl ClusterDeleteSet {
    /// Construct a delete set from `segment_idx -> deleted row_id bitmap`
    /// entries and a collision-negligible fingerprint over the source delete
    /// files. Empty bitmaps are dropped.
    pub fn from_segment_bitmaps(
        mut by_segment: HashMap<u32, RoaringBitmap>,
        fingerprint: u128,
    ) -> Self {
        by_segment.retain(|_, bm| !bm.is_empty());
        let total_deleted = by_segment.values().map(RoaringBitmap::len).sum();
        Self {
            by_segment,
            fingerprint,
            total_deleted,
        }
    }

    /// Returns `true` when no row in `segment_table` is marked deleted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_deleted == 0
    }

    /// Total deleted rows across `segment_table`.
    #[inline]
    pub fn total_deleted(&self) -> u64 {
        self.total_deleted
    }

    /// Fingerprint identifying the exact set of delete files and mappings.
    #[inline]
    pub fn fingerprint(&self) -> u128 {
        self.fingerprint
    }

    /// Returns `true` if `(segment_idx, row_id)` is present in this set.
    #[inline]
    pub fn contains(&self, segment_idx: u32, row_id: u32) -> bool {
        self.by_segment
            .get(&segment_idx)
            .is_some_and(|bm| bm.contains(row_id))
    }

    /// Returns `true` if `(segment_idx, row_id)` is marked deleted.
    #[inline]
    pub fn is_deleted(&self, segment_idx: u32, row_id: u32) -> bool {
        self.contains(segment_idx, row_id)
    }

    /// Returns `true` when this set has no entries for `segment_idx`.
    #[inline]
    pub fn has_segment(&self, segment_idx: u32) -> bool {
        self.by_segment.contains_key(&segment_idx)
    }
}

/// Lazily compiled per-cluster `local_id` bitmaps for one
/// [`ClusterDeleteSet`] fingerprint (either excluded deletes or allowed
/// scalar-prefilter rows).
///
/// Missing map key means the cluster has not yet been compiled against the
/// set; `Some(None)` means compiled with zero matching rows; `Some(Some(bm))`
/// holds matching `local_id`s within that cluster.
#[derive(Debug, Default)]
struct ClusterDeleteMask {
    by_cluster: std::sync::RwLock<HashMap<usize, Option<Arc<RoaringBitmap>>>>,
}

/// Per-cluster `local_id` mask mode passed into `scan_cluster_codes`.
#[derive(Clone, Copy)]
enum ClusterLocalMask<'a> {
    /// No filter (or 0 deletes / 100% allowed) — run untouched fast loop.
    None,
    /// Exclude every `local_id` present in the bitmap.
    Exclude(&'a RoaringBitmap),
    /// Permit only `local_id`s present in the bitmap.
    Allow(&'a RoaringBitmap),
}

const DELETE_MASK_CACHE_CAP: usize = 4;
const ALLOW_MASK_CACHE_CAP: usize = 16;
/// Below or at this pass rate (25%), `Allow` scans iterate only matching
/// `local_id`s instead of scanning every vector in the cluster.
const SPARSE_ALLOW_NUMERATOR: usize = 1;
const SPARSE_ALLOW_DENOMINATOR: usize = 4;

fn compile_deleted_local_ids(
    entries: &[NodeMeta],
    delete_set: &ClusterDeleteSet,
) -> Option<Arc<RoaringBitmap>> {
    let mut bm = RoaringBitmap::new();
    for (local_id, meta) in entries.iter().enumerate() {
        if delete_set.is_deleted(meta.segment_idx, meta.row_id)
            && let Ok(id) = u32::try_from(local_id)
        {
            bm.insert(id);
        }
    }
    if bm.is_empty() {
        None
    } else {
        Some(Arc::new(bm))
    }
}

impl Drop for ClusterIndex {
    fn drop(&mut self) {
        if let Some(ref p) = self._temp_dir {
            let _ = std::fs::remove_dir_all(p);
        }
    }
}

impl std::fmt::Debug for ClusterIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterIndex")
            .field("column", &self.column)
            .field("dim", &self.dim)
            .field("metric", &self.metric)
            .field("clusters", &self.centroids.len())
            .field("segments", &self.segment_table.len())
            .field("shards", &self.shards.len())
            .field("record_count", &self.record_count)
            .finish()
    }
}

/// Sample vectors across every data file in a table.
///
/// Used to train global centroids for the Phase-1 validation path
/// (`Table::rebuild_indexes_with_global_centroids`). A fixed stride over the
/// whole table keeps the sample bounded and spread across segments; a prefix
/// sample would be one segment.
pub async fn sample_table_vectors(
    store: Arc<dyn ObjectStore>,
    entries: &[ManifestEntry],
    column: &str,
    max_samples: usize,
) -> Result<Vec<Vec<f32>>> {
    let total_rows: usize = entries.iter().map(|e| e.record_count.max(0) as usize).sum();
    if total_rows == 0 || max_samples == 0 {
        return Ok(Vec::new());
    }
    let stride = (total_rows / max_samples).max(1);
    let mut sample = Vec::with_capacity(max_samples.min(total_rows));
    let mut global_row = 0usize;

    for entry in entries {
        let mut on_batch = |_offset: usize, vectors: &[Vec<f32>]| -> Result<()> {
            for v in vectors {
                if global_row.is_multiple_of(stride) {
                    sample.push(v.clone());
                }
                global_row += 1;
            }
            Ok(())
        };
        stream_vector_batches(&store, &entry.file_path, column, &mut on_batch).await?;
    }
    Ok(sample)
}

impl ClusterIndex {
    /// Number of global clusters.
    pub fn cluster_count(&self) -> usize {
        self.centroids.len()
    }

    /// Number of data files covered by the artifact.
    pub fn segment_count(&self) -> usize {
        self.segment_table.len()
    }

    /// Total bytes all container shards occupy.
    pub fn size_in_bytes(&self) -> usize {
        self.shards.iter().map(|s| s.container.len()).sum()
    }

    /// Number of sequential Puffin shards.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Read-only access to the sequential shards.
    pub fn shards(&self) -> &[ClusterShard] {
        &self.shards
    }

    /// Build the artifact from a table's data files.
    ///
    /// Two sequential passes over the vector column:
    ///
    /// 1. sample rows across every segment and train global centroids;
    /// 2. assign every row to its nearest centroid and hash it into an on-disk
    ///    bucket, then build one cluster at a time.
    ///
    /// When total serialized clusters exceed [`target_shard_bytes`], the artifact
    /// is sequentially partitioned into contiguous 512 MiB Puffin shards.
    /// The Parquet files are read, never written.
    pub async fn build_from_table(
        store: Arc<dyn ObjectStore>,
        entries: &[ManifestEntry],
        column: &str,
        algo: &IndexAlgorithm,
        k: usize,
        m: usize,
        ef_construction: usize,
    ) -> Result<Self> {
        Self::build_from_table_with_target(
            store,
            entries,
            column,
            algo,
            k,
            m,
            ef_construction,
            None,
        )
        .await
    }

    /// Build the artifact from a table's data files with an optional target shard
    /// size override, inferring the metric from the algorithm.
    ///
    /// Prefer [`Self::build_from_table_with_metric`]: the algorithm carries no
    /// metric, so this path can only guess L2.
    pub async fn build_from_table_with_target(
        store: Arc<dyn ObjectStore>,
        entries: &[ManifestEntry],
        column: &str,
        algo: &IndexAlgorithm,
        k: usize,
        m: usize,
        ef_construction: usize,
        target_shard_bytes_override: Option<usize>,
    ) -> Result<Self> {
        Self::build_from_table_with_metric(
            store,
            entries,
            column,
            algo,
            metric_for_algo(algo),
            k,
            m,
            ef_construction,
            target_shard_bytes_override,
        )
        .await
    }

    /// Build the artifact from a table's data files in an explicit metric.
    ///
    /// The metric must be the one the column's per-segment indexes use. It is
    /// not a search-time preference: centroids, quantizer training, and cluster
    /// assignment all happen in this space, so an artifact built in a different
    /// metric describes different neighbourhoods than the data it summarizes.
    pub async fn build_from_table_with_metric(
        store: Arc<dyn ObjectStore>,
        entries: &[ManifestEntry],
        column: &str,
        algo: &IndexAlgorithm,
        metric: VectorMetric,
        k: usize,
        m: usize,
        ef_construction: usize,
        target_shard_bytes_override: Option<usize>,
    ) -> Result<Self> {
        if entries.is_empty() {
            anyhow::bail!("build_from_table requires at least one data file");
        }

        let segment_table: Vec<String> = entries.iter().map(segment_id_of).collect();
        let total_rows: usize = entries.iter().map(|e| e.record_count.max(0) as usize).sum();
        if total_rows == 0 {
            anyhow::bail!("build_from_table: table has no rows");
        }

        // ---- Pass 1: sample across all segments, train global centroids ----
        let stride = (total_rows / DEFAULT_SAMPLE_BUDGET).max(1);
        let mut sample: Vec<Vec<f32>> = Vec::with_capacity(DEFAULT_SAMPLE_BUDGET.min(total_rows));
        let mut dim = 0usize;
        let mut global_row = 0usize;

        for entry in entries {
            let mut on_batch = |_offset: usize, vectors: &[Vec<f32>]| -> Result<()> {
                if dim == 0
                    && let Some(v) = vectors.first()
                {
                    dim = v.len();
                }
                for v in vectors {
                    if global_row.is_multiple_of(stride) {
                        sample.push(v.clone());
                    }
                    global_row += 1;
                }
                Ok(())
            };
            stream_vector_batches(&store, &entry.file_path, column, &mut on_batch).await?;
        }

        if sample.is_empty() || dim == 0 {
            anyhow::bail!(
                "build_from_table: column '{}' produced no vectors (is it a vector column?)",
                column
            );
        }

        let mut centroids = global_centroids::train_global(&sample, k, None)?;
        order_centroids_by_locality(&mut centroids);
        let quantizer = train_quantizer(algo, &sample, dim, metric)?;

        // ---- Pass 2: assign every row, range-bucket to disk ----
        let buckets = build_bucket_count(total_rows.saturating_mul(dim).saturating_mul(4));
        let spill_root = build_spill_root();
        std::fs::create_dir_all(&spill_root)
            .with_context(|| format!("creating build spill root {}", spill_root.display()))?;
        sweep_stale_spill_dirs(&spill_root);

        // Buckets and the final shards both pass through the spill directory, so
        // the peak is roughly twice the raw vector bytes. Refuse before writing
        // anything: a 100M build that fills a sized tmpfs dies with EDQUOT hours
        // in, and the partial buckets are useless.
        let raw_vector_bytes = total_rows.saturating_mul(dim).saturating_mul(4);
        if let Some(free) = available_spill_bytes(&spill_root) {
            let needed = raw_vector_bytes.saturating_mul(22) / 10;
            if free < needed as u64 {
                anyhow::bail!(
                    "cluster build spills buckets and shards through {} and needs about {} \
                     bytes, but only {} is available. Set TMPDIR to a \
                     directory on a filesystem with room, about 100 GB at 100M.",
                    spill_root.display(),
                    needed,
                    free
                );
            }
        }

        let tmp_dir = spill_root.join(format!("bdb-cluster-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir)
            .with_context(|| format!("creating build temp dir {}", tmp_dir.display()))?;

        let mut bucket_files: Vec<std::fs::File> = Vec::with_capacity(buckets);
        for b in 0..buckets {
            let path = tmp_dir.join(format!("bucket_{b}.bin"));
            bucket_files.push(
                std::fs::File::create(&path)
                    .with_context(|| format!("creating bucket file {}", path.display()))?,
            );
        }

        let clusters_per_bucket = centroids.len().div_ceil(buckets);
        let mut assign_result: Result<()> = Ok(());
        for (seg_idx, entry) in entries.iter().enumerate() {
            let seg_idx = seg_idx as u32;
            let mut on_batch = |offset: usize, vectors: &[Vec<f32>]| -> Result<()> {
                let labels = assign_to_centroids(vectors, &centroids, metric)?;
                for (i, (label, v)) in labels.iter().zip(vectors.iter()).enumerate() {
                    let row_id = (offset + i) as u32;
                    let bucket = (*label / clusters_per_bucket).min(buckets - 1);
                    write_record(&mut bucket_files[bucket], *label as u32, seg_idx, row_id, v)?;
                }
                Ok(())
            };
            if let Err(e) =
                stream_vector_batches(&store, &entry.file_path, column, &mut on_batch).await
            {
                assign_result = Err(e);
                break;
            }
            // Bound dirty page cache. Assigning 100M vectors spills about 51 GB
            // through the bucket files, and without a sync the dirty pages are
            // charged to the cgroup faster than writeback retires them: at 100M
            // under a 16 GiB cap the kernel OOM killed the build while anonymous
            // memory was still under 1 GB. Syncing once per segment caps the
            // dirty window at one segment's spill.
            for file in bucket_files.iter() {
                let _ = file.sync_data();
            }
        }
        drop(bucket_files);

        if let Err(e) = assign_result {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }

        // ---- Pass 3: Build one cluster at a time, streaming into sequential 512 MiB shards ----
        //
        // Each shard stages its blobs into three disk-backed streams (`codes`,
        // `meta`, `graph`) and seals them in codes-first order:
        //   [headers (shard 0)] [all codes] [all node_meta] [all hnsw.graph]
        // Staging on disk keeps peak build RAM independent of `target_bytes`,
        // while codes-first packing puts every cluster's codes contiguously at
        // the start of the shard for single-GET S3 coalescing.
        let target_bytes = target_shard_bytes_override.unwrap_or_else(target_shard_bytes);
        let mut shards_out: Vec<ClusterShard> = Vec::new();

        struct StagedShard {
            shard_idx: usize,
            cluster_start: usize,
            cluster_end: usize,
            path: std::path::PathBuf,
            codes_path: std::path::PathBuf,
            meta_path: std::path::PathBuf,
            graph_path: std::path::PathBuf,
            codes_writer: std::io::BufWriter<std::fs::File>,
            meta_writer: std::io::BufWriter<std::fs::File>,
            graph_writer: std::io::BufWriter<std::fs::File>,
            /// `(cluster_id, codes_len, meta_len, graph_blob_type, graph_len)`
            entries: Vec<(usize, usize, usize, &'static str, usize)>,
            staged_bytes: usize,
        }

        let open_staged_shard = |shard_idx: usize| -> Result<StagedShard> {
            let path = tmp_dir.join(format!("shard_{shard_idx}.puffin"));
            let codes_path = tmp_dir.join(format!("shard_{shard_idx}_codes.stage"));
            let meta_path = tmp_dir.join(format!("shard_{shard_idx}_meta.stage"));
            let graph_path = tmp_dir.join(format!("shard_{shard_idx}_graph.stage"));
            let codes_file = std::fs::File::create(&codes_path)
                .with_context(|| format!("creating codes staging file {}", codes_path.display()))?;
            let meta_file = std::fs::File::create(&meta_path)
                .with_context(|| format!("creating meta staging file {}", meta_path.display()))?;
            let graph_file = std::fs::File::create(&graph_path)
                .with_context(|| format!("creating graph staging file {}", graph_path.display()))?;
            Ok(StagedShard {
                shard_idx,
                cluster_start: usize::MAX,
                cluster_end: 0,
                path,
                codes_path,
                meta_path,
                graph_path,
                codes_writer: std::io::BufWriter::new(codes_file),
                meta_writer: std::io::BufWriter::new(meta_file),
                graph_writer: std::io::BufWriter::new(graph_file),
                entries: Vec::new(),
                staged_bytes: 0,
            })
        };

        let seal_shard = |mut shard: StagedShard| -> Result<ClusterShard> {
            shard.codes_writer.flush()?;
            shard.meta_writer.flush()?;
            shard.graph_writer.flush()?;
            drop(shard.codes_writer);
            drop(shard.meta_writer);
            drop(shard.graph_writer);

            let out_file = std::fs::File::create(&shard.path)
                .with_context(|| format!("creating shard file {}", shard.path.display()))?;
            let mut writer = PuffinWriter::new(std::io::BufWriter::new(out_file))?;
            if shard.shard_idx == 0 {
                write_header_blobs(
                    &mut writer,
                    column,
                    &centroids,
                    metric,
                    quantizer.as_ref(),
                    &segment_table,
                )?;
            }

            // 1. All codes blobs contiguously at the front of the shard.
            {
                let mut codes_reader =
                    std::io::BufReader::new(std::fs::File::open(&shard.codes_path).with_context(
                        || format!("opening codes staging file {}", shard.codes_path.display()),
                    )?);
                for &(cluster_id, codes_len, _, _, _) in &shard.entries {
                    let props = HashMap::from([
                        ("cluster_id".to_string(), cluster_id.to_string()),
                        (
                            "filename".to_string(),
                            format!("cluster_{cluster_id}.codes"),
                        ),
                    ]);
                    writer.add_blob_from_reader(
                        PUFFIN_BLOB_VECTOR_CLUSTER_CODES.to_string(),
                        Vec::new(),
                        0,
                        1,
                        codes_reader.by_ref().take(codes_len as u64),
                        props,
                    )?;
                }
            }
            let _ = std::fs::remove_file(&shard.codes_path);

            // 2. All node_meta blobs contiguously after codes.
            {
                let mut meta_reader =
                    std::io::BufReader::new(std::fs::File::open(&shard.meta_path).with_context(
                        || format!("opening meta staging file {}", shard.meta_path.display()),
                    )?);
                for &(cluster_id, _, meta_len, _, _) in &shard.entries {
                    let props = HashMap::from([
                        ("cluster_id".to_string(), cluster_id.to_string()),
                        (
                            "filename".to_string(),
                            format!("cluster_{cluster_id}.node_meta.parquet"),
                        ),
                    ]);
                    writer.add_blob_from_reader(
                        PUFFIN_BLOB_VECTOR_CLUSTER_NODE_META.to_string(),
                        Vec::new(),
                        0,
                        1,
                        meta_reader.by_ref().take(meta_len as u64),
                        props,
                    )?;
                }
            }
            let _ = std::fs::remove_file(&shard.meta_path);

            // 3. All HNSW graph blobs after node_meta.
            {
                let mut graph_reader =
                    std::io::BufReader::new(std::fs::File::open(&shard.graph_path).with_context(
                        || format!("opening graph staging file {}", shard.graph_path.display()),
                    )?);
                for &(cluster_id, _, _, graph_blob_type, graph_len) in &shard.entries {
                    if graph_len == 0 {
                        continue;
                    }
                    let props = HashMap::from([
                        ("cluster_id".to_string(), cluster_id.to_string()),
                        (
                            "filename".to_string(),
                            format!("cluster_{cluster_id}.hnsw.graph"),
                        ),
                    ]);
                    writer.add_blob_from_reader(
                        graph_blob_type.to_string(),
                        Vec::new(),
                        0,
                        1,
                        graph_reader.by_ref().take(graph_len as u64),
                        props,
                    )?;
                }
            }
            let _ = std::fs::remove_file(&shard.graph_path);

            let mut buf_writer = writer.finish()?;
            buf_writer.flush()?;
            let file = std::fs::File::open(&shard.path)
                .with_context(|| format!("opening sealed shard {}", shard.path.display()))?;
            let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
            let container = Bytes::from_owner(MmapOwner(Arc::new(mmap)));
            let slices = cluster_slices_from_container(&container)?;
            let c_start = if shard.cluster_start == usize::MAX {
                0
            } else {
                shard.cluster_start
            };
            Ok(ClusterShard {
                shard_idx: shard.shard_idx,
                file_path: None,
                cluster_range: (c_start, shard.cluster_end),
                container,
                cluster_slices: slices,
            })
        };

        let mut current_shard = open_staged_shard(0)?;

        let mut build_result: Result<()> = Ok(());
        let parallel_buckets = bucket_parallelism();
        let mut next_bucket = 0usize;

        'windows: while next_bucket < buckets {
            let window_end = (next_bucket + parallel_buckets).min(buckets);
            let window: Vec<usize> = (next_bucket..window_end).collect();
            next_bucket = window_end;

            // Read and group a window of buckets at once. Grouping copies every
            // record's vector onto the heap, so the window, not the bucket size
            // alone, is what bounds this transient.
            let grouped: Vec<(usize, Result<GroupedBucket>)> = window
                .par_iter()
                .map(|&b| {
                    let path = tmp_dir.join(format!("bucket_{b}.bin"));
                    let res = std::fs::read(&path)
                        .map_err(|e| {
                            anyhow::Error::from(e)
                                .context(format!("reading bucket {}", path.display()))
                        })
                        .and_then(|bytes| group_bucket(&bytes, dim));
                    (b, res)
                })
                .collect();

            let mut grouped_ok: Vec<(usize, GroupedBucket)> = Vec::with_capacity(grouped.len());
            for (b, res) in grouped {
                match res {
                    Ok(g) => grouped_ok.push((b, g)),
                    Err(e) => {
                        build_result = Err(e);
                        break 'windows;
                    }
                }
            }

            // Build every cluster in the window in parallel. A 256 MB bucket
            // holds about six of 1024 clusters, so building one bucket at a time
            // capped this phase at six threads; a window restores enough work
            // for the cores without holding the whole artifact in memory.
            let mut jobs: Vec<(usize, usize, &ClusterMembers)> = Vec::new();
            for (b, g) in &grouped_ok {
                for (cluster_id, members) in g {
                    jobs.push((*b, *cluster_id, members));
                }
            }
            // Bucket order, then cluster order. A bucket owns a contiguous label
            // range, so this is globally ascending and the shard slices stay
            // ordered.
            jobs.sort_by_key(|(b, cluster_id, _)| (*b, *cluster_id));

            let built: Vec<Result<(usize, usize, Option<BuiltClusterBlobs>)>> = jobs
                .par_iter()
                .map(|(b, cluster_id, members)| {
                    build_cluster_blobs(
                        *cluster_id,
                        members,
                        quantizer.as_ref(),
                        metric,
                        m,
                        ef_construction,
                    )
                    .map(|opt| (*b, *cluster_id, opt))
                })
                .collect();

            let mut current_bucket: Option<usize> = None;
            for res in built {
                let (b, _cluster_id, blobs_opt) = match res {
                    Ok(v) => v,
                    Err(e) => {
                        build_result = Err(e);
                        break 'windows;
                    }
                };
                if current_bucket != Some(b) {
                    if let Some(prev) = current_bucket {
                        let _ = std::fs::remove_file(tmp_dir.join(format!("bucket_{prev}.bin")));
                    }
                    current_bucket = Some(b);
                }
                let Some(blobs) = blobs_opt else {
                    continue;
                };
                let cluster_id = blobs.cluster_id;

                // If current shard has reached target size, seal it and roll to the next sequential shard
                if !current_shard.entries.is_empty() && current_shard.staged_bytes >= target_bytes {
                    let next_idx = current_shard.shard_idx + 1;
                    let next_shard = match open_staged_shard(next_idx) {
                        Ok(s) => s,
                        Err(e) => {
                            build_result = Err(e);
                            break 'windows;
                        }
                    };
                    let old_shard = std::mem::replace(&mut current_shard, next_shard);
                    let sealed = match seal_shard(old_shard) {
                        Ok(s) => s,
                        Err(e) => {
                            build_result = Err(e);
                            break 'windows;
                        }
                    };
                    shards_out.push(sealed);
                }

                if let Err(e) = current_shard
                    .codes_writer
                    .write_all(&blobs.codes_bytes)
                    .and_then(|_| current_shard.meta_writer.write_all(&blobs.meta_bytes))
                    .and_then(|_| current_shard.graph_writer.write_all(&blobs.graph_bytes))
                {
                    build_result = Err(anyhow::Error::from(e).context("staging cluster blobs"));
                    break 'windows;
                }

                current_shard.staged_bytes +=
                    blobs.codes_bytes.len() + blobs.meta_bytes.len() + blobs.graph_bytes.len();
                current_shard.entries.push((
                    cluster_id,
                    blobs.codes_bytes.len(),
                    blobs.meta_bytes.len(),
                    blobs.graph_blob_type,
                    blobs.graph_bytes.len(),
                ));

                if current_shard.cluster_start == usize::MAX {
                    current_shard.cluster_start = cluster_id;
                }
                current_shard.cluster_end = cluster_id;
            }
            if let Some(last) = current_bucket {
                let _ = std::fs::remove_file(tmp_dir.join(format!("bucket_{last}.bin")));
            }
        }

        if let Err(e) = build_result {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }

        // Seal final shard
        let final_shard = seal_shard(current_shard)?;
        shards_out.push(final_shard);

        let mut idx = Self::from_shards(
            shards_out,
            column.to_string(),
            dim,
            metric,
            centroids,
            quantizer,
            segment_table,
            0,
            total_rows as i64,
        )?;
        idx._temp_dir = Some(tmp_dir);
        Ok(idx)
    }

    /// Build an artifact directly from `(segment_idx, row_id, vector)` records.
    ///
    /// Used by tests and small tables; the streaming path is [`Self::build_from_table`].
    pub fn build_from_records(
        records: Vec<(u32, u32, Vec<f32>)>,
        segment_table: Vec<String>,
        column: &str,
        algo: &IndexAlgorithm,
        k: usize,
        m: usize,
        ef_construction: usize,
    ) -> Result<Self> {
        Self::build_from_records_with_target(
            records,
            segment_table,
            column,
            algo,
            k,
            m,
            ef_construction,
            target_shard_bytes(),
        )
    }

    /// Build an artifact directly from records with an explicit target shard size.
    pub fn build_from_records_with_target(
        records: Vec<(u32, u32, Vec<f32>)>,
        segment_table: Vec<String>,
        column: &str,
        algo: &IndexAlgorithm,
        k: usize,
        m: usize,
        ef_construction: usize,
        target_bytes: usize,
    ) -> Result<Self> {
        if records.is_empty() {
            anyhow::bail!("build_from_records requires at least one record");
        }
        let record_count = records.len() as i64;
        let dim = records[0].2.len();
        let metric = metric_for_algo(algo);
        let vectors: Vec<Vec<f32>> = records.iter().map(|(_, _, v)| v.clone()).collect();
        let mut centroids = global_centroids::train_global(&vectors, k, None)?;
        order_centroids_by_locality(&mut centroids);
        let quantizer = train_quantizer(algo, &vectors, dim, metric)?;
        let labels = assign_to_centroids(&vectors, &centroids, metric)?;

        let mut grouped: HashMap<usize, Vec<(u32, u32, Vec<f32>)>> = HashMap::new();
        for ((seg, row, v), label) in records.into_iter().zip(labels) {
            grouped.entry(label).or_default().push((seg, row, v));
        }

        let mut sorted_cluster_ids: Vec<usize> = grouped.keys().copied().collect();
        sorted_cluster_ids.sort_unstable();

        let mut shards_out: Vec<ClusterShard> = Vec::new();
        struct ActiveShard {
            shard_idx: usize,
            cluster_start: usize,
            cluster_end: usize,
            pending: Vec<BuiltClusterBlobs>,
            staged_bytes: usize,
        }

        let seal_mem_shard = |shard: ActiveShard| -> Result<ClusterShard> {
            let mut writer = PuffinWriter::new(Cursor::new(Vec::new()))?;
            if shard.shard_idx == 0 {
                write_header_blobs(
                    &mut writer,
                    column,
                    &centroids,
                    metric,
                    quantizer.as_ref(),
                    &segment_table,
                )?;
            }
            write_shard_blobs_codes_first(&mut writer, &shard.pending)?;
            let container = Bytes::from(writer.finish()?.into_inner());
            let slices = cluster_slices_from_container(&container)?;
            let c_start = if shard.cluster_start == usize::MAX {
                0
            } else {
                shard.cluster_start
            };
            Ok(ClusterShard {
                shard_idx: shard.shard_idx,
                file_path: None,
                cluster_range: (c_start, shard.cluster_end),
                container,
                cluster_slices: slices,
            })
        };

        let mut current_shard = ActiveShard {
            shard_idx: 0,
            cluster_start: usize::MAX,
            cluster_end: 0,
            pending: Vec::new(),
            staged_bytes: 0,
        };

        for cluster_id in sorted_cluster_ids {
            let members = &grouped[&cluster_id];
            if members.is_empty() {
                continue;
            }

            if !current_shard.pending.is_empty() && current_shard.staged_bytes >= target_bytes {
                let next_idx = current_shard.shard_idx + 1;
                let old_shard = std::mem::replace(
                    &mut current_shard,
                    ActiveShard {
                        shard_idx: next_idx,
                        cluster_start: usize::MAX,
                        cluster_end: 0,
                        pending: Vec::new(),
                        staged_bytes: 0,
                    },
                );
                shards_out.push(seal_mem_shard(old_shard)?);
            }

            if let Some(blobs) = build_cluster_blobs(
                cluster_id,
                members,
                quantizer.as_ref(),
                metric,
                m,
                ef_construction,
            )? {
                current_shard.staged_bytes +=
                    blobs.codes_bytes.len() + blobs.meta_bytes.len() + blobs.graph_bytes.len();
                current_shard.pending.push(blobs);
                if current_shard.cluster_start == usize::MAX {
                    current_shard.cluster_start = cluster_id;
                }
                current_shard.cluster_end = cluster_id;
            }
        }

        shards_out.push(seal_mem_shard(current_shard)?);

        Self::from_shards(
            shards_out,
            column.to_string(),
            dim,
            metric,
            centroids,
            quantizer,
            segment_table,
            0,
            record_count,
        )
    }

    /// Assemble an index from sequential shards.
    #[allow(clippy::too_many_arguments)]
    pub fn from_shards(
        shards: Vec<ClusterShard>,
        column: String,
        dim: usize,
        metric: VectorMetric,
        centroids: Vec<Vec<f32>>,
        quantizer: Option<QuantizerImpl>,
        segment_table: Vec<String>,
        manifest_version: u64,
        record_count: i64,
    ) -> Result<Self> {
        Self::from_shards_with_cache_kib(
            shards,
            column,
            dim,
            metric,
            centroids,
            quantizer,
            segment_table,
            manifest_version,
            record_count,
            None,
        )
    }

    /// Assemble an index from sequential shards with an optional explicit Moka
    /// cache capacity override in KiB (`None` uses `BDB_CACHE_GB / 4`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_shards_with_cache_kib(
        shards: Vec<ClusterShard>,
        column: String,
        dim: usize,
        metric: VectorMetric,
        centroids: Vec<Vec<f32>>,
        quantizer: Option<QuantizerImpl>,
        segment_table: Vec<String>,
        manifest_version: u64,
        record_count: i64,
        cache_capacity_kib: Option<u64>,
    ) -> Result<Self> {
        let mut cluster_to_shard = HashMap::new();
        for (s_idx, shard) in shards.iter().enumerate() {
            if shard.cluster_slices.is_empty() {
                // A remote open leaves shards 1..N unresolved, so the shard's
                // declared cluster range is the only thing that can route a
                // probe to it. Expanding the range costs one map entry per
                // cluster — the same order as the resolved case — and an id that
                // turns out to have no blobs simply resolves to `None` later.
                let (start, end) = shard.cluster_range;
                for cid in start..=end {
                    cluster_to_shard.insert(cid, s_idx);
                }
            } else {
                for cid in shard.cluster_slices.keys() {
                    cluster_to_shard.insert(*cid, s_idx);
                }
            }
        }
        // Shards that arrived with their slices resolved (a local open, or shard 0
        // of a remote one) are seeded here so `shard_slices` has one code path.
        let resolved: HashMap<usize, Arc<HashMap<usize, ClusterSlices>>> = shards
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.cluster_slices.is_empty())
            .map(|(i, s)| (i, Arc::new(s.cluster_slices.clone())))
            .collect();
        #[cfg(unix)]
        let local_files = (0..shards.len())
            .map(|_| std::sync::OnceLock::new())
            .collect();
        Ok(Self {
            column,
            dim,
            metric,
            centroids,
            centroid_graph: std::sync::OnceLock::new(),
            graph_scope: std::sync::atomic::AtomicU8::new(0),
            global_graph: std::sync::OnceLock::new(),
            quantizer,
            segment_table,
            manifest_version,
            record_count,
            shards,
            cluster_to_shard,
            local_root: None,
            #[cfg(unix)]
            local_files,
            // Byte weighed, because an entry count says nothing about memory: one
            // 100M cluster is megabytes of graph and metadata, so `64` was either
            // 0.1% of the index or an OOM depending on the dataset.
            cache: moka::sync::Cache::builder()
                .weigher(|_key: &ClusterCacheKey, value: &CachedClusterEntry| {
                    cache_entry_kib(value)
                })
                .max_capacity(
                    cache_capacity_kib
                        .filter(|&k| k > 0)
                        .unwrap_or_else(cluster_cache_budget_kib),
                )
                .build(),
            remote_slices: std::sync::Mutex::new(resolved),
            inflight_footers: SingleFlight::default(),
            inflight_codes: SingleFlight::default(),
            inflight_meta: SingleFlight::default(),
            inflight_clusters: SingleFlight::default(),
            delete_mask_cache: std::sync::Mutex::new(Vec::new()),
            allow_mask_cache: std::sync::Mutex::new(Vec::new()),
            _temp_dir: None,
        })
    }

    /// Open a sharded artifact without materialising any shard body.
    ///
    /// The open cost is **one shard's footer**, not every shard's. Shard 0 carries
    /// the header blobs and a shard descriptor that names every shard with its
    /// cluster range and object size, so two ranged reads for its footer, two for
    /// the headers and one for the descriptor are enough to construct the index.
    /// Shards 1..N are resolved the first time a query probes one of their
    /// clusters, which reads that shard's footer and caches the slice map. Before
    /// the descriptor existed every shard cost a HEAD plus two ranged reads at
    /// open, which at 100M is 78 shards and 234 requests before the first query.
    ///
    /// An artifact written before the descriptor falls back to reading every
    /// footer, so it still opens; it just pays the old cost.
    async fn load_sharded_remote(
        store: Arc<dyn object_store::ObjectStore>,
        shard_paths: &[String],
        column: &str,
        manifest_version: u64,
        cache_capacity_kib: Option<u64>,
    ) -> Result<Self> {
        let first = shard_paths
            .first()
            .ok_or_else(|| anyhow::anyhow!("cluster index has no shard files"))?;

        let (footer0, size0) = read_remote_footer(&store, first).await?;
        let slices0 = decode_or_err("cluster index shard footer", || {
            cluster_slices_from_footer(&footer0, size0 as usize)
        })?;

        let object = object_store::path::Path::from(first.as_str());
        let (off, len) = blob_range_in_footer(&footer0, PUFFIN_BLOB_HNSW_IVF_CENTROIDS)
            .ok_or_else(|| anyhow::anyhow!("shard 0 '{first}' has no centroids blob"))?;
        let bytes = store.get_range(&object, off..off + len).await?;
        let (centroids, metric, quantizer) = decode_or_err("cluster index centroids", || {
            read_centroids_from_bytes(bytes)
        })?;

        let (soff, slen) = blob_range_in_footer(&footer0, PUFFIN_BLOB_VECTOR_CLUSTER_SEGMENTS)
            .ok_or_else(|| anyhow::anyhow!("shard 0 '{first}' has no segments blob"))?;
        let sbytes = store.get_range(&object, soff..soff + slen).await?;
        let segment_table = decode_or_err("cluster index segment table", || {
            read_segments_from_bytes(sbytes)
        })?;

        let descriptors = read_shard_descriptors(&store, first, &footer0).await?;

        let mut shards: Vec<ClusterShard> = Vec::with_capacity(shard_paths.len());
        // Shard 0 is already read for its headers, so its slices cost nothing.
        let s0_min = slices0.keys().copied().min().unwrap_or(0);
        let s0_max = slices0.keys().copied().max().unwrap_or(0);
        shards.push(ClusterShard {
            shard_idx: 0,
            file_path: Some(first.clone()),
            cluster_range: (s0_min, s0_max),
            container: Bytes::new(),
            cluster_slices: slices0,
        });

        for (i, path) in shard_paths.iter().enumerate().skip(1) {
            // The descriptor entry is only trusted when it names the same object
            // the manifest lists, so a stale descriptor degrades to a footer read
            // instead of routing a probe to the wrong shard.
            let described = descriptors
                .as_ref()
                .and_then(|list| list.get(i))
                .filter(|d| d.path == *path);
            if let Some(d) = described {
                shards.push(ClusterShard {
                    shard_idx: i,
                    file_path: Some(path.clone()),
                    cluster_range: (d.cluster_start, d.cluster_end),
                    container: Bytes::new(),
                    cluster_slices: HashMap::new(),
                });
                continue;
            }

            let (footer, size) = read_remote_footer(&store, path).await?;
            let slices = decode_or_err(&format!("cluster index shard {i} footer"), || {
                cluster_slices_from_footer(&footer, size as usize)
            })?;
            let min = slices.keys().copied().min().unwrap_or(0);
            let max = slices.keys().copied().max().unwrap_or(0);
            shards.push(ClusterShard {
                shard_idx: i,
                file_path: Some(path.clone()),
                cluster_range: (min, max),
                container: Bytes::new(),
                cluster_slices: slices,
            });
        }

        let dim = centroids.first().map(|c| c.len()).unwrap_or(0);
        Self::from_shards_with_cache_kib(
            shards,
            column.to_string(),
            dim,
            metric,
            centroids,
            quantizer,
            segment_table,
            manifest_version,
            0,
            cache_capacity_kib,
        )
    }

    /// Assemble an index from an already-serialized container (single shard).
    pub fn from_container(
        container: Bytes,
        column: String,
        dim: usize,
        metric: VectorMetric,
        centroids: Vec<Vec<f32>>,
        quantizer: Option<QuantizerImpl>,
        segment_table: Vec<String>,
        manifest_version: u64,
        record_count: i64,
    ) -> Result<Self> {
        let cluster_slices = cluster_slices_from_container(&container)?;
        let min_c = cluster_slices.keys().copied().min().unwrap_or(0);
        let max_c = cluster_slices.keys().copied().max().unwrap_or(0);
        let shard = ClusterShard {
            shard_idx: 0,
            file_path: None,
            cluster_range: (min_c, max_c),
            container,
            cluster_slices,
        };
        Self::from_shards(
            vec![shard],
            column,
            dim,
            metric,
            centroids,
            quantizer,
            segment_table,
            manifest_version,
            record_count,
        )
    }

    /// Load an artifact (or sequential shard set) from the object store.
    pub async fn load(
        store: Arc<dyn ObjectStore>,
        path: &str,
        column: &str,
        manifest_version: u64,
    ) -> Result<Self> {
        Self::load_with_cache_kib(store, path, column, manifest_version, None).await
    }

    /// Load an artifact (or sequential shard set) with an optional explicit Moka
    /// cache capacity override in KiB (`None` uses `BDB_CACHE_GB / 4`).
    pub async fn load_with_cache_kib(
        store: Arc<dyn ObjectStore>,
        path: &str,
        column: &str,
        manifest_version: u64,
        cache_capacity_kib: Option<u64>,
    ) -> Result<Self> {
        let object_path = object_store::path::Path::from(path);
        let container = store
            .get(&object_path)
            .await
            .with_context(|| format!("opening cluster index artifact '{path}'"))?
            .bytes()
            .await
            .with_context(|| format!("reading cluster index artifact '{path}'"))?;

        // If this container is shard 0 with a multi-shard descriptor blob, load
        // all shards. Both the footer walk and the descriptor decode run under
        // `decode_or_err`: a corrupt descriptor must not be mistaken for "this
        // is a single-shard artifact", because that loads shard 0 as if it were
        // the whole index and silently returns partial results.
        let shard_meta = decode_or_err("cluster index shard descriptor", || {
            Ok(find_blob(&container, PUFFIN_BLOB_VECTOR_CLUSTER_SHARDS)?
                .map(|(offset, len)| container.slice(offset..offset + len)))
        })?;
        if let Some(shard_meta_bytes) = shard_meta {
            let shard_paths = decode_or_err("cluster index shard descriptor", || {
                Ok(shard_paths_from_descriptor(&shard_meta_bytes))
            })?;
            if let Some(shard_paths) = shard_paths.filter(|paths| paths.len() > 1) {
                return Self::load_sharded_with_cache_kib(
                    store,
                    &shard_paths,
                    column,
                    manifest_version,
                    cache_capacity_kib,
                )
                .await;
            }
        }

        // Decode inside `catch_unwind`: the Puffin readers index into raw bytes,
        // and a truncated or corrupt artifact can make them panic (a
        // user-reachable panic path called out in NO_PANIC_POLICY.md). Catching
        // it here turns a corrupt index into an `Err`, and the read path then
        // falls back to an exact Parquet scan instead of aborting the query.
        let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (centroids, metric, quantizer) = read_centroids_blob(&container)?;
            let segment_table = read_segments_blob(&container)?;
            let dim = centroids.first().map(|c| c.len()).unwrap_or(0);
            let record_count = 0;
            let mut index = Self::from_container(
                container,
                column.to_string(),
                dim,
                metric,
                centroids,
                quantizer,
                segment_table,
                manifest_version,
                record_count,
            )?;
            if let Some(kib) = cache_capacity_kib.filter(|&k| k > 0) {
                index.cache = moka::sync::Cache::builder()
                    .weigher(|_key: &ClusterCacheKey, value: &CachedClusterEntry| {
                        cache_entry_kib(value)
                    })
                    .max_capacity(kib)
                    .build();
            }
            Ok(index)
        }));

        match decoded {
            Ok(result) => result,
            Err(_) => anyhow::bail!(
                "cluster index artifact '{path}' is corrupt (decoder panicked); \
                 treating the index as unavailable so the query can fall back to an exact scan"
            ),
        }
    }

    /// Load a sequential multi-shard index from the object store.
    pub async fn load_sharded(
        store: Arc<dyn ObjectStore>,
        shard_paths: &[String],
        column: &str,
        manifest_version: u64,
    ) -> Result<Self> {
        Self::load_sharded_with_cache_kib(store, shard_paths, column, manifest_version, None).await
    }

    /// Load a sequential multi-shard index with an optional explicit Moka cache
    /// capacity override in KiB (`None` uses `BDB_CACHE_GB / 4`).
    pub async fn load_sharded_with_cache_kib(
        store: Arc<dyn ObjectStore>,
        shard_paths: &[String],
        column: &str,
        manifest_version: u64,
        cache_capacity_kib: Option<u64>,
    ) -> Result<Self> {
        if shard_paths.is_empty() {
            anyhow::bail!("load_sharded requires at least one shard path");
        }

        // A remote store cannot be mapped, and materialising every shard just to
        // read its footer is the difference between 43 GB of egress and a few MB:
        // at 100M one shard is ~600 MB and a query needs ~2 MB of it. Open those
        // from their footers instead and let `hydrate_for_query` range-read the
        // clusters a query actually probes.
        if crate::core::cache::local_store_root(store.as_ref()).is_none() {
            return Self::load_sharded_remote(
                store,
                shard_paths,
                column,
                manifest_version,
                cache_capacity_kib,
            )
            .await;
        }

        // Shard 0 always contains the global centroids and segment table.
        let shard0_path = &shard_paths[0];
        let shard0_container = open_shard_container(store.clone(), shard0_path)
            .await
            .with_context(|| format!("opening shard 0 '{shard0_path}'"))?;

        let (centroids, metric, quantizer, segment_table) =
            decode_or_err("cluster index shard 0", || {
                let (centroids, metric, quantizer) = read_centroids_blob(&shard0_container)?;
                let segment_table = read_segments_blob(&shard0_container)?;
                Ok((centroids, metric, quantizer, segment_table))
            })?;
        let dim = centroids.first().map(|c| c.len()).unwrap_or(0);

        let mut shards: Vec<ClusterShard> = Vec::with_capacity(shard_paths.len());
        let s0_slices = decode_or_err("cluster index shard 0", || {
            cluster_slices_from_container(&shard0_container)
        })?;
        let s0_min = s0_slices.keys().copied().min().unwrap_or(0);
        let s0_max = s0_slices.keys().copied().max().unwrap_or(0);
        shards.push(ClusterShard {
            shard_idx: 0,
            file_path: Some(shard0_path.clone()),
            cluster_range: (s0_min, s0_max),
            container: shard0_container,
            cluster_slices: s0_slices,
        });

        for (i, path) in shard_paths.iter().enumerate().skip(1) {
            let container = open_shard_container(store.clone(), path)
                .await
                .with_context(|| format!("opening shard {i} '{path}'"))?;
            let slices = decode_or_err(&format!("cluster index shard {i}"), || {
                cluster_slices_from_container(&container)
            })?;
            let s_min = slices.keys().copied().min().unwrap_or(0);
            let s_max = slices.keys().copied().max().unwrap_or(0);
            shards.push(ClusterShard {
                shard_idx: i,
                file_path: Some(path.clone()),
                cluster_range: (s_min, s_max),
                container,
                cluster_slices: slices,
            });
        }

        let local_root = crate::core::cache::local_store_root(store.as_ref());
        let mut index = Self::from_shards_with_cache_kib(
            shards,
            column.to_string(),
            dim,
            metric,
            centroids,
            quantizer,
            segment_table,
            manifest_version,
            0,
            cache_capacity_kib,
        )?;
        index.local_root = local_root;
        Ok(index)
    }

    /// Persist the container shards to the object store.
    ///
    /// Single-shard indexes are written directly to `path`.
    /// Multi-shard indexes are partitioned sequentially into 512 MiB shards:
    /// `..._shard_0000.puffin`, `..._shard_0001.puffin`, etc.
    /// Returns the list of persisted shard paths in sequential order.
    pub async fn save(&self, store: Arc<dyn ObjectStore>, path: &str) -> Result<Vec<String>> {
        let mut saved_paths = Vec::new();
        if self.shards.len() <= 1 {
            let object_path = object_store::path::Path::from(path);
            let bytes = if let Some(shard) = self.shards.first() {
                shard.container.clone()
            } else {
                Bytes::new()
            };
            store
                .put(&object_path, bytes.into())
                .await
                .with_context(|| format!("writing cluster index artifact '{path}'"))?;
            saved_paths.push(path.to_string());
        } else {
            let stem = path.strip_suffix(".puffin").unwrap_or(path);
            let shard_names: Vec<String> = (0..self.shards.len())
                .map(|i| format!("{stem}_shard_{:04}.puffin", i))
                .collect();
            // The descriptor is what lets a remote client route a probe to a shard
            // without reading every footer. It carries the cluster range the
            // builder already assigned, which is the assignment itself.
            let descriptors: Vec<ShardDescriptor> = self
                .shards
                .iter()
                .enumerate()
                .map(|(i, shard)| ShardDescriptor {
                    path: shard_names[i].clone(),
                    cluster_start: shard.cluster_range.0,
                    cluster_end: shard.cluster_range.1,
                    bytes: shard.container.len() as u64,
                })
                .collect();

            for (i, shard) in self.shards.iter().enumerate() {
                let shard_path = &shard_names[i];
                let object_path = object_store::path::Path::from(shard_path.as_str());

                let bytes_to_write = if i == 0 {
                    let mut writer = PuffinWriter::new(Cursor::new(Vec::new()))?;
                    let reader = PuffinReader::new(Cursor::new(shard.container.as_ref()))?;
                    for b in reader.footer().blobs.iter() {
                        let offset = b.offset as usize;
                        let length = b.length as usize;
                        let blob_data = &shard.container[offset..offset + length];
                        writer.add_blob(
                            b.r#type.clone(),
                            b.fields.clone(),
                            b.snapshot_id,
                            b.sequence_number,
                            blob_data,
                            b.properties.clone(),
                        )?;
                    }
                    let shard_json = serde_json::to_vec(&descriptors)?;
                    writer.add_blob(
                        PUFFIN_BLOB_VECTOR_CLUSTER_SHARDS.to_string(),
                        Vec::new(),
                        0,
                        1,
                        &shard_json,
                        HashMap::from([(
                            "filename".to_string(),
                            "cluster_shards.json".to_string(),
                        )]),
                    )?;
                    Bytes::from(writer.finish()?.into_inner())
                } else {
                    shard.container.clone()
                };

                store
                    .put(&object_path, bytes_to_write.into())
                    .await
                    .with_context(|| format!("writing cluster index shard '{shard_path}'"))?;
                saved_paths.push(shard_path.clone());
            }
        }
        Ok(saved_paths)
    }

    /// Describe this artifact as a manifest [`TableIndexFile`].
    pub fn to_table_index_file(
        &self,
        path: &str,
        manifest_version: u64,
        algorithm: &str,
    ) -> TableIndexFile {
        let shard_files = if self.shards.len() <= 1 {
            vec![path.to_string()]
        } else {
            let stem = path.strip_suffix(".puffin").unwrap_or(path);
            (0..self.shards.len())
                .map(|i| format!("{stem}_shard_{:04}.puffin", i))
                .collect()
        };
        self.to_table_index_file_with_shards(path, shard_files, manifest_version, algorithm)
    }

    /// Sum of `cluster-codes` payload bytes across all loaded shards.
    pub(crate) fn total_codes_bytes(&self) -> u64 {
        self.shards
            .iter()
            .flat_map(|s| s.cluster_slices.values())
            .filter_map(|sl| sl.codes.map(|(_, len)| len as u64))
            .sum()
    }

    /// Sum of mapped/loaded container bytes across all shards.
    pub(crate) fn total_shard_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.container.len() as u64).sum()
    }

    /// Warm `cluster-codes` blobs sequentially into cache and OS page cache up to `budget_bytes`.
    ///
    /// Returns `(warmed_bytes, total_bytes)` where `total_bytes` is the total `cluster-codes`
    /// footprint (falling back to shard container size for legacy graph-only artifacts).
    pub(crate) fn preload_codes(&self, budget_bytes: u64) -> (u64, u64) {
        let codes_total = self.total_codes_bytes();
        let total_bytes = if codes_total > 0 {
            codes_total
        } else {
            self.total_shard_bytes()
        };
        if budget_bytes == 0 || codes_total == 0 || self.local_root.is_none() {
            return (0, total_bytes);
        }

        let mut warmed_bytes = 0u64;
        #[cfg(unix)]
        let mut per_shard_spans: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();

        for cluster_id in 0..self.centroids.len() {
            let Some(&shard_idx) = self.cluster_to_shard.get(&cluster_id) else {
                continue;
            };
            let Some(shard) = self.shards.get(shard_idx) else {
                continue;
            };
            if shard.container.is_empty() {
                continue;
            }
            let Some(slices) = shard.cluster_slices.get(&cluster_id) else {
                continue;
            };
            let Some((off, len)) = slices.codes else {
                continue;
            };
            let len_u64 = len as u64;
            if warmed_bytes.saturating_add(len_u64) > budget_bytes {
                break;
            }

            let codes_bytes = shard.container.slice(off..off + len);
            let key = ClusterCacheKey::Codes(cluster_id);
            let _ = self.cache.optionally_get_with(key, || {
                let mut parsed = parse_codes_blob(codes_bytes.clone()).ok()?;
                parsed.file_origin = Some((shard_idx, off));
                Some(CachedClusterEntry::Codes(Arc::new(parsed)))
            });

            #[cfg(unix)]
            if let Some(residency) = probe_span_residency(&codes_bytes, off, true) {
                per_shard_spans
                    .entry(shard_idx)
                    .or_default()
                    .extend(residency.missing_runs);
            }

            warmed_bytes = warmed_bytes.saturating_add(len_u64);
        }

        #[cfg(unix)]
        {
            let mut shard_ids: Vec<usize> = per_shard_spans.keys().copied().collect();
            shard_ids.sort_unstable();
            for shard_idx in shard_ids {
                let Some(spans) = per_shard_spans.remove(&shard_idx) else {
                    continue;
                };
                if spans.is_empty() {
                    continue;
                }
                let Some(file) = self.local_shard_file(shard_idx) else {
                    continue;
                };
                let merged = coalesce_spans(spans, PREFETCH_MERGE_GAP);
                let _ = warm_shard_spans(file, &merged);
            }
        }

        (warmed_bytes, total_bytes)
    }

    /// Describe this artifact as a manifest [`TableIndexFile`] with explicit shard files.
    pub fn to_table_index_file_with_shards(
        &self,
        path: &str,
        shard_files: Vec<String>,
        manifest_version: u64,
        algorithm: &str,
    ) -> TableIndexFile {
        TableIndexFile {
            format_version: 2,
            index_id: uuid::Uuid::new_v4().to_string(),
            index_category: "vector".to_string(),
            algorithm: algorithm.to_string(),
            column_name: self.column.clone(),
            source_manifest_version: manifest_version,
            source_segments: self.segment_table.clone(),
            source_record_count: self.record_count,
            index_checksum: None,
            file_path: path.to_string(),
            shard_files,
            blob_type: Some(blob_type_for(self.quantizer.as_ref()).to_string()),
            cluster_count: self.centroids.len(),
            dim: self.dim,
            metric: self.metric.as_str().to_string(),
            compression: "none".to_string(),
        }
    }
}

/// Candidate tracked in the codes-only first-stage max-heap.
///
/// Ordered by ascending distance so [`BinaryHeap::peek`] exposes the worst
/// (largest) distance currently in the top-`k` set.
#[derive(Debug, Clone, Copy)]
struct TopKCandidate {
    dist: f32,
    cluster_id: u32,
    local_id: u32,
}

const _: () = assert!(std::mem::size_of::<TopKCandidate>() == 12);

impl TopKCandidate {
    #[inline(always)]
    fn new(dist: f32, cluster_id: usize, local_id: usize) -> Self {
        Self {
            dist,
            cluster_id: cluster_id as u32,
            local_id: local_id as u32,
        }
    }
}

/// Non-faulting L1 cache prefetch for up to two 64 B cache lines of a code slice.
#[inline(always)]
fn prefetch_code_bytes(bytes: &[u8]) {
    let ptr = bytes.as_ptr();
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if !bytes.is_empty() {
            std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
            if bytes.len() > 64 {
                std::arch::x86_64::_mm_prefetch(
                    ptr.add(64) as *const i8,
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if !bytes.is_empty() {
            core::arch::asm!(
                "prfm pldl1keep, [{ptr}]",
                ptr = in(reg) ptr,
                options(nostack, readonly, preserves_flags)
            );
            if bytes.len() > 64 {
                core::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) ptr.add(64),
                    options(nostack, readonly, preserves_flags)
                );
            }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = ptr;
}

impl PartialEq for TopKCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits()
            && self.cluster_id == other.cluster_id
            && self.local_id == other.local_id
    }
}

impl Eq for TopKCandidate {}

impl PartialOrd for TopKCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopKCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.cluster_id.cmp(&other.cluster_id))
            .then_with(|| self.local_id.cmp(&other.local_id))
    }
}

#[inline]
fn push_top_k(heap: &mut BinaryHeap<TopKCandidate>, k: usize, cand: TopKCandidate) -> f32 {
    if heap.len() < k {
        heap.push(cand);
    } else if let Some(worst) = heap.peek()
        && cand.dist < worst.dist
    {
        heap.pop();
        heap.push(cand);
    }
    if heap.len() >= k {
        heap.peek().map(|c| c.dist).unwrap_or(f32::INFINITY)
    } else {
        f32::INFINITY
    }
}

#[inline]
fn heap_threshold(heap: &BinaryHeap<TopKCandidate>, k: usize) -> f32 {
    if heap.len() >= k {
        heap.peek().map(|c| c.dist).unwrap_or(f32::INFINITY)
    } else {
        f32::INFINITY
    }
}

impl ClusterIndex {
    /// Search the table-level index synchronously.
    ///
    /// Uses the codes-only first stage with pipelined local prefetch whenever
    /// the artifact carries `cluster-codes` blobs (falling back transparently to
    /// HNSW graph traversal on legacy artifacts or when
    /// `ClusterSearchMode::Graph` is passed to [`Self::search_with_mode`]).
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
    ) -> Result<Vec<ScoredResult>> {
        self.search_with_mode(query, k, n_probe, ef_search, ClusterSearchMode::Auto)
    }

    /// Search synchronously with an explicit [`ClusterSearchMode`].
    pub fn search_with_mode(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        mode: ClusterSearchMode,
    ) -> Result<Vec<ScoredResult>> {
        self.search_with_options(query, k, n_probe, ef_search, mode, true, None)
    }

    /// Search synchronously while excluding position-deleted rows supplied in
    /// `deletes`. When `deletes` is `None` or empty, executes the untouched
    /// zero-overhead fast path.
    pub fn search_with_deletes(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        deletes: Option<&ClusterDeleteSet>,
    ) -> Result<Vec<ScoredResult>> {
        self.search_with_mode_and_deletes(
            query,
            k,
            n_probe,
            ef_search,
            ClusterSearchMode::Auto,
            deletes,
        )
    }

    /// Search synchronously with an explicit [`ClusterSearchMode`] and optional
    /// position-delete filter.
    pub fn search_with_mode_and_deletes(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        mode: ClusterSearchMode,
        deletes: Option<&ClusterDeleteSet>,
    ) -> Result<Vec<ScoredResult>> {
        let filter = deletes
            .filter(|d| !d.is_empty())
            .cloned()
            .map(ClusterRowFilter::Exclude);
        self.search_with_mode_and_filter(query, k, n_probe, ef_search, mode, filter.as_ref())
    }

    /// Search synchronously with an explicit [`ClusterSearchMode`] and optional
    /// [`ClusterRowFilter`] (`Exclude` for position deletes or `Allow` for
    /// exact scalar prefilters with deletes already subtracted).
    pub fn search_with_mode_and_filter(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        mode: ClusterSearchMode,
        row_filter: Option<&ClusterRowFilter>,
    ) -> Result<Vec<ScoredResult>> {
        let active_filter = match row_filter {
            Some(ClusterRowFilter::Exclude(d)) if d.is_empty() => None,
            Some(ClusterRowFilter::Allow(a)) if a.is_empty() => return Ok(Vec::new()),
            other => other,
        };
        self.search_with_options(query, k, n_probe, ef_search, mode, true, active_filter)
    }

    fn row_mask_for(&self, fingerprint: u128, is_allow: bool) -> Arc<ClusterDeleteMask> {
        let (mutex, cap) = if is_allow {
            (&self.allow_mask_cache, ALLOW_MASK_CACHE_CAP)
        } else {
            (&self.delete_mask_cache, DELETE_MASK_CACHE_CAP)
        };
        let mut cache = mutex.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = cache.iter().position(|(fp, _)| *fp == fingerprint) {
            let entry = cache.remove(pos);
            let mask = Arc::clone(&entry.1);
            cache.push(entry);
            return mask;
        }
        let mask = Arc::new(ClusterDeleteMask::default());
        if cache.len() >= cap {
            cache.remove(0);
        }
        cache.push((fingerprint, Arc::clone(&mask)));
        mask
    }

    fn missing_mask_clusters(&self, mask: &ClusterDeleteMask, cluster_ids: &[usize]) -> Vec<usize> {
        let guard = mask.by_cluster.read().unwrap_or_else(|e| e.into_inner());
        cluster_ids
            .iter()
            .copied()
            .filter(|cid| !guard.contains_key(cid))
            .collect()
    }

    fn resolve_cluster_row_bitmap(
        &self,
        mask: &ClusterDeleteMask,
        cluster_id: usize,
        row_set: &ClusterDeleteSet,
    ) -> Option<Option<Arc<RoaringBitmap>>> {
        if let Some(cached) = mask
            .by_cluster
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cluster_id)
            .cloned()
        {
            return Some(cached);
        }

        // Compile from `node_meta` (or the legacy cluster bundle when codes
        // are absent). If neither is available, return `None` so the caller
        // fails closed to segment scan rather than returning stale rows.
        let compiled = if let Some(node_meta) = self.get_node_meta(cluster_id) {
            compile_deleted_local_ids(&node_meta.entries, row_set)
        } else if let Some(cluster) = self.get_cluster(cluster_id) {
            compile_deleted_local_ids(&cluster.node_meta, row_set)
        } else {
            return None;
        };

        mask.by_cluster
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(cluster_id, compiled.clone());
        Some(compiled)
    }

    /// Current graph execution scope (default [`ClusterGraphScope::Cluster`]).
    pub fn graph_scope(&self) -> ClusterGraphScope {
        if self.graph_scope.load(AtomicOrdering::Relaxed) == 1 {
            ClusterGraphScope::Global
        } else {
            ClusterGraphScope::Cluster
        }
    }

    /// Set the opt-in graph execution scope on this [`ClusterIndex`].
    ///
    /// Even when set to [`ClusterGraphScope::Global`], queries automatically
    /// fall back to sharded codes-first whenever the index is remote, exceeds
    /// `0.5 * effective_memory_bytes()`, or carries a scalar/delete filter.
    pub fn set_graph_scope(&self, scope: ClusterGraphScope) {
        let val = match scope {
            ClusterGraphScope::Cluster => 0,
            ClusterGraphScope::Global => 1,
        };
        self.graph_scope.store(val, AtomicOrdering::Relaxed);
    }

    /// Whether this index currently satisfies the residency and locality gate
    /// for a disposable global-graph overlay:
    /// 1. Local or in-memory shards (never remote S3/GCS/Azure object storage).
    /// 2. `total_codes_bytes + est_adjacency_bytes <= 0.5 * effective_memory`.
    pub fn global_graph_eligible(&self) -> bool {
        let is_local_or_mem =
            self.local_root.is_some() || self.shards.iter().all(|s| s.file_path.is_none());
        if !is_local_or_mem {
            return false;
        }
        let budget = crate::core::resources::effective_memory_bytes() / 2;
        self.global_graph_eligible_within_budget(budget)
    }

    /// Same eligibility check as [`Self::global_graph_eligible`] against an
    /// explicit byte budget (useful for deterministic testing).
    pub fn global_graph_eligible_within_budget(&self, budget_bytes: u64) -> bool {
        let is_local_or_mem =
            self.local_root.is_some() || self.shards.iter().all(|s| s.file_path.is_none());
        if !is_local_or_mem {
            return false;
        }
        let codes_bytes = self.total_codes_bytes();
        let adj_bytes =
            estimate_global_graph_bytes(self.record_count.max(0) as u64, GLOBAL_GRAPH_DEGREE);
        codes_bytes.saturating_add(adj_bytes) <= budget_bytes
    }

    /// Build and attach the disposable [`GlobalGraphOverlay`] in memory when
    /// eligible. Returns `Ok(false)` (leaving sharded codes-first active) when
    /// the index is remote or exceeds `0.5 * effective_memory_bytes()`.
    pub fn build_global_graph_overlay(&self) -> Result<bool> {
        if !self.global_graph_eligible() {
            tracing::info!(
                column = %self.column,
                "cluster_index: skipping global graph overlay (remote or exceeds 0.5*M); staying on sharded codes-first"
            );
            return Ok(false);
        }
        let mut node_cluster: Vec<u32> = Vec::new();
        let mut node_local: Vec<u32> = Vec::new();
        let mut cluster_offsets: Vec<(usize, usize, usize)> = Vec::new(); // (cid, start, count)
        let mut decoded_vecs: Vec<Vec<f32>> = Vec::new();

        for cid in 0..self.centroids.len() {
            let Some(codes) = self.get_codes(cid) else {
                continue;
            };
            let start = node_cluster.len();
            let data = codes.data();
            let stride = codes.code_len;
            if stride == 0 {
                continue;
            }
            for lid in 0..codes.num_vectors {
                let raw = &data[lid * stride..(lid + 1) * stride];
                let vec_f32 = match &self.quantizer {
                    Some(q) => q.decode(raw),
                    None if stride == self.dim * 4 => {
                        let (chunks, _) = raw.as_chunks::<4>();
                        chunks.iter().map(|&c| f32::from_le_bytes(c)).collect()
                    }
                    None => continue,
                };
                if vec_f32.len() == self.dim {
                    node_cluster.push(cid as u32);
                    node_local.push(lid as u32);
                    decoded_vecs.push(vec_f32);
                }
            }
            let count = node_cluster.len() - start;
            if count > 0 {
                cluster_offsets.push((cid, start, count));
            }
        }

        let n = node_cluster.len();
        if n == 0 {
            return Ok(false);
        }
        let degree = GLOBAL_GRAPH_DEGREE.min(n.saturating_sub(1));
        let mut offsets = Vec::with_capacity(n + 1);
        let mut neighbors = Vec::with_capacity(n * degree);
        offsets.push(0);

        // Precompute nearby cluster ranges for cross-cluster navigation bridges.
        let mut cluster_starts: HashMap<usize, (usize, usize)> =
            HashMap::with_capacity(cluster_offsets.len());
        for &(cid, st, cnt) in &cluster_offsets {
            cluster_starts.insert(cid, (st, cnt));
        }

        let mut cand: Vec<(u32, f32)> = Vec::with_capacity(64);
        for gid in 0..n {
            cand.clear();
            let cid = node_cluster[gid] as usize;
            let v = &decoded_vecs[gid];
            // Intra-cluster candidates + sampled cross-cluster bridges from
            // the nearest 3 centroids.
            let near_clusters = self.rank_probes(&self.centroids[cid], 4);
            for &nb_cid in &near_clusters {
                if let Some(&(st, cnt)) = cluster_starts.get(&nb_cid) {
                    let step = if nb_cid == cid {
                        (cnt / 24).max(1)
                    } else {
                        (cnt / 8).max(1)
                    };
                    let mut j = (gid * 2654435761usize) % step;
                    while j < cnt {
                        let nb_gid = st + j;
                        if nb_gid != gid {
                            cand.push((
                                nb_gid as u32,
                                metric_distance(self.metric, v, &decoded_vecs[nb_gid]),
                            ));
                        }
                        j += step;
                    }
                }
            }
            if cand.len() > degree {
                cand.select_nth_unstable_by(degree - 1, |a, b| a.1.total_cmp(&b.1));
                cand.truncate(degree);
            }
            cand.sort_by(|a, b| a.1.total_cmp(&b.1));
            for (nb, _) in &cand {
                neighbors.push(*nb);
            }
            offsets.push(neighbors.len() as u32);
        }

        let overlay = GlobalGraphOverlay {
            degree,
            offsets,
            neighbors,
            node_cluster,
            node_local,
        };
        let _ = self.global_graph.set(Some(overlay));
        Ok(true)
    }

    /// Run a single beam search over the attached [`GlobalGraphOverlay`].
    fn search_global_graph_overlay(
        &self,
        overlay: &GlobalGraphOverlay,
        query: &[f32],
        k: usize,
        ef: usize,
    ) -> BinaryHeap<TopKCandidate> {
        use std::cmp::Reverse;
        let n = overlay.len();
        let mut out: BinaryHeap<TopKCandidate> = BinaryHeap::with_capacity(k + 1);
        if n == 0 || k == 0 {
            return out;
        }
        let prepared = self
            .quantizer
            .as_ref()
            .map(|q| q.prepare_query(query, self.metric));

        // Cache codes slices by cluster_id for fast random-hop scoring.
        let mut cluster_codes: HashMap<usize, Option<Arc<CachedClusterCodes>>> = HashMap::new();
        let mut f32_scratch: Vec<f32> = Vec::new();
        let mut score_node = |gid: usize| -> f32 {
            let cid = overlay.node_cluster[gid] as usize;
            let lid = overlay.node_local[gid] as usize;
            let Some(codes) = cluster_codes
                .entry(cid)
                .or_insert_with(|| self.get_codes(cid))
                .as_ref()
            else {
                return f32::MAX;
            };
            let stride = codes.code_len;
            let start = lid.saturating_mul(stride);
            let Some(raw) = codes.data().get(start..start.saturating_add(stride)) else {
                return f32::MAX;
            };
            if let Some(ref pq) = prepared {
                pq.distance(raw)
            } else if stride == self.dim * 4 {
                #[cfg(target_endian = "little")]
                if let Ok(all_f32) = bytemuck::try_cast_slice::<u8, f32>(raw) {
                    return metric_distance(self.metric, query, all_f32);
                }
                f32_scratch.resize(self.dim, 0.0);
                let (chunks, _) = raw.as_chunks::<4>();
                for (dst, &chunk) in f32_scratch.iter_mut().zip(chunks) {
                    *dst = f32::from_le_bytes(chunk);
                }
                metric_distance(self.metric, query, &f32_scratch)
            } else {
                f32::MAX
            }
        };

        let beam = ef.max(k).min(n);
        let mut visited = vec![false; n];
        #[derive(Clone, Copy)]
        struct BeamNode(u32, f32);
        impl PartialEq for BeamNode {
            fn eq(&self, other: &Self) -> bool {
                self.1.to_bits() == other.1.to_bits() && self.0 == other.0
            }
        }
        impl Eq for BeamNode {}
        impl PartialOrd for BeamNode {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for BeamNode {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.1
                    .total_cmp(&other.1)
                    .then_with(|| self.0.cmp(&other.0))
            }
        }

        let mut frontier: BinaryHeap<Reverse<BeamNode>> = BinaryHeap::with_capacity(beam);
        let mut best: BinaryHeap<BeamNode> = BinaryHeap::with_capacity(beam + 1);
        let seeds = 8usize.min(n);
        let step = (n / seeds).max(1);
        for s in 0..seeds {
            let gid = (s * step).min(n - 1);
            if !visited[gid] {
                visited[gid] = true;
                let d = score_node(gid);
                let node = BeamNode(gid as u32, d);
                frontier.push(Reverse(node));
                best.push(node);
            }
        }

        while let Some(Reverse(curr)) = frontier.pop() {
            let worst = best.peek().map_or(f32::INFINITY, |b| b.1);
            if best.len() >= beam && curr.1 > worst {
                break;
            }
            let start = overlay.offsets[curr.0 as usize] as usize;
            let end = overlay.offsets[curr.0 as usize + 1] as usize;
            for &nb in &overlay.neighbors[start..end] {
                let nb_idx = nb as usize;
                if visited[nb_idx] {
                    continue;
                }
                visited[nb_idx] = true;
                let d = score_node(nb_idx);
                let worst = best.peek().map_or(f32::INFINITY, |b| b.1);
                if best.len() < beam || d < worst {
                    let node = BeamNode(nb, d);
                    frontier.push(Reverse(node));
                    best.push(node);
                    if best.len() > beam {
                        best.pop();
                    }
                }
            }
        }

        let mut ranked: Vec<BeamNode> = best.into_vec();
        ranked.sort_unstable();
        ranked.truncate(k);
        for node in ranked {
            let gid = node.0 as usize;
            out.push(TopKCandidate::new(
                node.1,
                overlay.node_cluster[gid] as usize,
                overlay.node_local[gid] as usize,
            ));
        }
        out
    }

    /// Search synchronously with explicit [`ClusterSearchOptions`] and optional
    /// [`ClusterRowFilter`].
    #[allow(clippy::too_many_arguments)]
    pub fn search_with_search_options(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        opts: ClusterSearchOptions,
        row_filter: Option<&ClusterRowFilter>,
    ) -> Result<Vec<ScoredResult>> {
        let active_filter = match row_filter {
            Some(ClusterRowFilter::Exclude(d)) if d.is_empty() => None,
            Some(ClusterRowFilter::Allow(a)) if a.is_empty() => return Ok(Vec::new()),
            other => other,
        };
        self.search_with_full_options(query, k, n_probe, ef_search, opts, active_filter)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_with_options(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        mode: ClusterSearchMode,
        selective_meta: bool,
        row_filter: Option<&ClusterRowFilter>,
    ) -> Result<Vec<ScoredResult>> {
        let opts = ClusterSearchOptions {
            mode,
            selective_meta,
            ..Default::default()
        };
        self.search_with_full_options(query, k, n_probe, ef_search, opts, row_filter)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_with_full_options(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        opts: ClusterSearchOptions,
        row_filter: Option<&ClusterRowFilter>,
    ) -> Result<Vec<ScoredResult>> {
        let mode = opts.mode;
        let selective_meta = opts.selective_meta;
        if k == 0 || self.centroids.is_empty() || query.len() != self.dim {
            return Ok(Vec::new());
        }
        if matches!(row_filter, Some(ClusterRowFilter::Allow(a)) if a.is_empty()) {
            return Ok(Vec::new());
        }

        // Disposable opt-in global-graph overlay for local/RAM-resident
        // unfiltered workloads. Falls straight through to sharded codes-first
        // whenever ineligible, filtered, or not built.
        if row_filter.is_none()
            && self.graph_scope() == ClusterGraphScope::Global
            && matches!(mode, ClusterSearchMode::Auto | ClusterSearchMode::Graph)
        {
            if self.global_graph_eligible() {
                if let Some(Some(overlay)) = self.global_graph.get() {
                    let ef = ef_search
                        .unwrap_or_else(|| crate::core::resources::default_ef_search(k, false));
                    let heap = self.search_global_graph_overlay(overlay, query, k, ef);
                    let mut out = Vec::with_capacity(k);
                    self.resolve_codes_winners(heap, &mut out);
                    return Ok(self.finalize_candidates(out, k));
                }
            } else {
                tracing::debug!(
                    column = %self.column,
                    "cluster_index: global graph overlay ineligible (remote or exceeds 0.5*M); falling back to sharded codes-first"
                );
            }
        }

        let probe_ids = self.rank_probes(query, n_probe);
        let prepared_query = self
            .quantizer
            .as_ref()
            .map(|q| q.prepare_query(query, self.metric));
        let fallback_query = VectorValue::Float32(query.to_vec());
        let ef = ef_search.unwrap_or_else(|| crate::core::resources::default_ef_search(k, false));
        let cluster_k = (k * 4).max(ef.min(k * 8));
        let prefer_codes = !matches!(mode, ClusterSearchMode::Graph);
        let row_mask = row_filter.map(|f| self.row_mask_for(f.set().fingerprint(), f.is_allow()));

        let mut codes_heap: BinaryHeap<TopKCandidate> = BinaryHeap::with_capacity(k + 1);
        let mut graph_candidates: Vec<ScoredResult> = Vec::new();
        let mut f32_scratch: Vec<f32> = Vec::new();
        let mut missing_clusters: usize = 0;

        let scan_wave = |wave_ids: &[usize],
                         codes_heap: &mut BinaryHeap<TopKCandidate>,
                         graph_candidates: &mut Vec<ScoredResult>,
                         f32_scratch: &mut Vec<f32>,
                         missing_clusters: &mut usize| {
            // For `Allow` filters, resolve per-cluster bitmaps first so
            // clusters with zero matching rows never prefetch or read codes.
            let mut work: Vec<(usize, Option<Arc<RoaringBitmap>>)> =
                Vec::with_capacity(wave_ids.len());
            if let (Some(filter), Some(mask)) = (row_filter, row_mask.as_deref()) {
                let uncompiled = self.missing_mask_clusters(mask, wave_ids);
                if !uncompiled.is_empty() && opts.prefetch {
                    self.prefetch_node_meta(&uncompiled);
                }
                for &cluster_id in wave_ids {
                    match self.resolve_cluster_row_bitmap(mask, cluster_id, filter.set()) {
                        Some(bm) => {
                            if filter.is_allow() && bm.is_none() {
                                continue;
                            }
                            work.push((cluster_id, bm));
                        }
                        None => {
                            *missing_clusters += 1;
                        }
                    }
                }
            } else {
                for &cluster_id in wave_ids {
                    work.push((cluster_id, None));
                }
            }

            let batches: Vec<&[(usize, Option<Arc<RoaringBitmap>>)]> =
                work.chunks(LOCAL_PREFETCH_BATCH).collect();
            let prefetch_ids = |slice: &[(usize, Option<Arc<RoaringBitmap>>)]| -> Vec<usize> {
                slice.iter().map(|(cid, _)| *cid).collect()
            };
            if opts.prefetch
                && let Some(first_batch) = batches.first()
            {
                self.prefetch_batch(&prefetch_ids(first_batch), prefer_codes);
            }

            for (batch_idx, batch) in batches.iter().enumerate() {
                if opts.prefetch
                    && let Some(next_batch) = batches.get(batch_idx + 1)
                {
                    self.prefetch_batch(&prefetch_ids(next_batch), prefer_codes);
                }
                for (cluster_id, bm) in *batch {
                    let local_mask = match (row_filter, bm.as_deref()) {
                        (Some(ClusterRowFilter::Exclude(_)), Some(bm)) => {
                            ClusterLocalMask::Exclude(bm)
                        }
                        (Some(ClusterRowFilter::Allow(_)), Some(bm)) => ClusterLocalMask::Allow(bm),
                        _ => ClusterLocalMask::None,
                    };
                    if !self.score_probed_cluster_with_options(
                        *cluster_id,
                        query,
                        prepared_query.as_ref(),
                        &fallback_query,
                        k,
                        cluster_k,
                        ef,
                        prefer_codes,
                        opts.streaming,
                        opts.residency_probe,
                        row_filter,
                        local_mask,
                        codes_heap,
                        graph_candidates,
                        f32_scratch,
                    ) {
                        *missing_clusters += 1;
                    }
                    if prefer_codes
                        && !selective_meta
                        && row_filter.is_none()
                        && !self
                            .cache
                            .contains_key(&ClusterCacheKey::Graph(*cluster_id))
                    {
                        let _ = self.get_node_meta_with_options(*cluster_id, opts.streaming);
                    }
                }
            }
        };

        scan_wave(
            &probe_ids,
            &mut codes_heap,
            &mut graph_candidates,
            &mut f32_scratch,
            &mut missing_clusters,
        );

        // If a selective `Allow` filter left fewer than `k` candidates inside
        // the initial probe window, expand to the remaining ranked centroids so
        // rare matching rows in outer clusters are never silently dropped.
        if missing_clusters == 0
            && matches!(row_filter, Some(ClusterRowFilter::Allow(_)))
            && (codes_heap.len() + graph_candidates.len()) < k
            && probe_ids.len() < self.centroids.len()
        {
            let probed: HashSet<usize> = probe_ids.iter().copied().collect();
            let rest: Vec<usize> = self
                .rank_probes(query, self.centroids.len())
                .into_iter()
                .filter(|cid| !probed.contains(cid))
                .collect();
            if !rest.is_empty() {
                scan_wave(
                    &rest,
                    &mut codes_heap,
                    &mut graph_candidates,
                    &mut f32_scratch,
                    &mut missing_clusters,
                );
            }
        }

        if missing_clusters > 0 {
            anyhow::bail!(
                "cluster_index: {missing_clusters} probed cluster(s) had neither valid codes nor graph"
            );
        }

        // Phase 3 (selective metadata resolution): only load `node_meta` for the
        // small set of clusters that actually produced a top-k candidate.
        if !codes_heap.is_empty() {
            if opts.prefetch {
                let winning_clusters = unique_winning_clusters(&codes_heap);
                self.prefetch_node_meta(&winning_clusters);
            }
            self.resolve_codes_winners_with_options(
                codes_heap,
                &mut graph_candidates,
                opts.streaming,
            );
        }

        Ok(self.finalize_candidates(graph_candidates, k))
    }

    /// Search the table-level index asynchronously with full S3-compatible
    /// pipelining, singleflight request deduplication, and selective metadata
    /// hydration.
    ///
    /// On local stores (`local_root.is_some()`), delegates straight to the
    /// synchronous local pipelined path. On remote stores (`local_root.is_none()`),
    /// pipelines batches of codes-only ranged GETs against CPU scanning, then
    /// fetches `node_meta` only for the winning clusters that contributed to the
    /// top-`k` results.
    pub async fn search_async(
        self: &Arc<Self>,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
    ) -> Result<Vec<ScoredResult>> {
        self.search_async_with_mode(store, query, k, n_probe, ef_search, ClusterSearchMode::Auto)
            .await
    }

    /// Async search with an explicit [`ClusterSearchMode`].
    pub async fn search_async_with_mode(
        self: &Arc<Self>,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        mode: ClusterSearchMode,
    ) -> Result<Vec<ScoredResult>> {
        self.search_async_with_mode_and_deletes(store, query, k, n_probe, ef_search, mode, None)
            .await
    }

    /// Async search while excluding position-deleted rows supplied in
    /// `deletes`. When `deletes` is `None` or empty, executes the untouched
    /// zero-overhead fast path with selective metadata hydration.
    pub async fn search_async_with_deletes(
        self: &Arc<Self>,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        deletes: Option<&ClusterDeleteSet>,
    ) -> Result<Vec<ScoredResult>> {
        self.search_async_with_mode_and_deletes(
            store,
            query,
            k,
            n_probe,
            ef_search,
            ClusterSearchMode::Auto,
            deletes,
        )
        .await
    }

    /// Async search with an explicit [`ClusterSearchMode`] and optional
    /// position-delete filter.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_async_with_mode_and_deletes(
        self: &Arc<Self>,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        mode: ClusterSearchMode,
        deletes: Option<&ClusterDeleteSet>,
    ) -> Result<Vec<ScoredResult>> {
        let filter = deletes
            .filter(|d| !d.is_empty())
            .cloned()
            .map(ClusterRowFilter::Exclude);
        self.search_async_with_mode_and_filter(
            store,
            query,
            k,
            n_probe,
            ef_search,
            mode,
            filter.as_ref(),
        )
        .await
    }

    /// Async search with an explicit [`ClusterSearchMode`] and optional
    /// [`ClusterRowFilter`].
    #[allow(clippy::too_many_arguments)]
    pub async fn search_async_with_mode_and_filter(
        self: &Arc<Self>,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        mode: ClusterSearchMode,
        row_filter: Option<&ClusterRowFilter>,
    ) -> Result<Vec<ScoredResult>> {
        self.search_async_with_search_options(
            store,
            query,
            k,
            n_probe,
            ef_search,
            ClusterSearchOptions {
                mode,
                ..Default::default()
            },
            row_filter,
        )
        .await
    }

    /// Async search with explicit [`ClusterSearchOptions`] and optional
    /// [`ClusterRowFilter`].
    #[allow(clippy::too_many_arguments)]
    pub async fn search_async_with_search_options(
        self: &Arc<Self>,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        query: &[f32],
        k: usize,
        n_probe: usize,
        ef_search: Option<usize>,
        opts: ClusterSearchOptions,
        row_filter: Option<&ClusterRowFilter>,
    ) -> Result<Vec<ScoredResult>> {
        let mode = opts.mode;
        let active_filter = match row_filter {
            Some(ClusterRowFilter::Exclude(d)) if d.is_empty() => None,
            Some(ClusterRowFilter::Allow(a)) if a.is_empty() => return Ok(Vec::new()),
            other => other,
        };
        if k == 0 || self.centroids.is_empty() || query.len() != self.dim {
            return Ok(Vec::new());
        }

        if self.local_root.is_some() {
            return self.search_with_search_options(
                query,
                k,
                n_probe,
                ef_search,
                opts,
                active_filter,
            );
        }

        let probe_ids = self.rank_probes(query, n_probe);
        let prepared_query = self
            .quantizer
            .as_ref()
            .map(|q| q.prepare_query(query, self.metric));
        let fallback_query = VectorValue::Float32(query.to_vec());
        let ef = ef_search.unwrap_or_else(|| crate::core::resources::default_ef_search(k, false));
        let cluster_k = (k * 4).max(ef.min(k * 8));
        let prefer_codes = !matches!(mode, ClusterSearchMode::Graph);
        let row_mask =
            active_filter.map(|f| self.row_mask_for(f.set().fingerprint(), f.is_allow()));

        let mut codes_heap: BinaryHeap<TopKCandidate> = BinaryHeap::with_capacity(k + 1);
        let mut graph_candidates: Vec<ScoredResult> = Vec::new();
        let mut f32_scratch: Vec<f32> = Vec::new();
        let mut missing_clusters: usize = 0;

        // Run one wave of probed clusters; for `Allow` filters, clusters with
        // zero matching rows never trigger remote codes GETs.
        let mut waves: Vec<Vec<usize>> = vec![probe_ids.clone()];
        let mut expanded = false;

        while let Some(wave_ids) = waves.pop() {
            let mut work: Vec<(usize, Option<Arc<RoaringBitmap>>)> =
                Vec::with_capacity(wave_ids.len());
            if let (Some(filter), Some(mask)) = (active_filter, row_mask.as_deref()) {
                let uncompiled = self.missing_mask_clusters(mask, &wave_ids);
                if !uncompiled.is_empty() {
                    self.hydrate_node_meta(store, &uncompiled).await;
                }
                for cluster_id in wave_ids {
                    match self.resolve_cluster_row_bitmap(mask, cluster_id, filter.set()) {
                        Some(bm) => {
                            if filter.is_allow() && bm.is_none() {
                                continue;
                            }
                            work.push((cluster_id, bm));
                        }
                        None => {
                            missing_clusters += 1;
                        }
                    }
                }
            } else {
                for cluster_id in wave_ids {
                    work.push((cluster_id, None));
                }
            }

            let batches: Vec<Vec<(usize, Option<Arc<RoaringBitmap>>)>> = work
                .chunks(REMOTE_PIPELINE_BATCH)
                .map(|c| c.to_vec())
                .collect();

            let mut next_prefetch: Option<tokio::task::JoinHandle<()>> =
                if let Some(first) = batches.first() {
                    let idx = Arc::clone(self);
                    let st = Arc::clone(store);
                    let ids: Vec<usize> = first.iter().map(|(cid, _)| *cid).collect();
                    Some(tokio::spawn(async move {
                        idx.hydrate_probe_batch(&st, &ids, prefer_codes).await;
                    }))
                } else {
                    None
                };

            for (batch_idx, batch) in batches.iter().enumerate() {
                if let Some(handle) = next_prefetch.take() {
                    let _ = handle.await;
                }
                if let Some(next_batch) = batches.get(batch_idx + 1) {
                    let idx = Arc::clone(self);
                    let st = Arc::clone(store);
                    let ids: Vec<usize> = next_batch.iter().map(|(cid, _)| *cid).collect();
                    next_prefetch = Some(tokio::spawn(async move {
                        idx.hydrate_probe_batch(&st, &ids, prefer_codes).await;
                    }));
                }

                for (cluster_id, bm) in batch {
                    let local_mask = match (active_filter, bm.as_deref()) {
                        (Some(ClusterRowFilter::Exclude(_)), Some(bm)) => {
                            ClusterLocalMask::Exclude(bm)
                        }
                        (Some(ClusterRowFilter::Allow(_)), Some(bm)) => ClusterLocalMask::Allow(bm),
                        _ => ClusterLocalMask::None,
                    };
                    if !self.score_probed_cluster(
                        *cluster_id,
                        query,
                        prepared_query.as_ref(),
                        &fallback_query,
                        k,
                        cluster_k,
                        ef,
                        prefer_codes,
                        active_filter,
                        local_mask,
                        &mut codes_heap,
                        &mut graph_candidates,
                        &mut f32_scratch,
                    ) {
                        missing_clusters += 1;
                    }
                }
            }

            if !expanded
                && missing_clusters == 0
                && matches!(active_filter, Some(ClusterRowFilter::Allow(_)))
                && (codes_heap.len() + graph_candidates.len()) < k
                && probe_ids.len() < self.centroids.len()
            {
                expanded = true;
                let probed: HashSet<usize> = probe_ids.iter().copied().collect();
                let rest: Vec<usize> = self
                    .rank_probes(query, self.centroids.len())
                    .into_iter()
                    .filter(|cid| !probed.contains(cid))
                    .collect();
                if !rest.is_empty() {
                    waves.push(rest);
                }
            }
        }

        if missing_clusters > 0 {
            anyhow::bail!(
                "cluster_index: {missing_clusters} probed cluster(s) had neither valid codes nor graph"
            );
        }

        // Phase 3: Selective `node_meta` hydration for winning clusters only.
        if !codes_heap.is_empty() {
            let winning_clusters = unique_winning_clusters(&codes_heap);
            self.hydrate_node_meta(store, &winning_clusters).await;
            self.resolve_codes_winners(codes_heap, &mut graph_candidates);
        }

        Ok(self.finalize_candidates(graph_candidates, k))
    }

    /// Score a single probed cluster via codes-only linear scan when available,
    /// falling back to HNSW graph traversal on legacy clusters or `Graph` mode.
    ///
    /// Returns `false` when neither valid codes nor a graph exist (e.g. an
    /// `m == 0` codes-only cluster whose blob failed validation or hydration),
    /// so the caller can surface an error and fall back to segment scan instead
    /// of silently returning fewer results.
    #[allow(clippy::too_many_arguments)]
    fn score_probed_cluster(
        &self,
        cluster_id: usize,
        query: &[f32],
        prepared_query: Option<&PreparedQuantizedQuery<'_>>,
        fallback_query: &VectorValue,
        k: usize,
        cluster_k: usize,
        ef: usize,
        prefer_codes: bool,
        row_filter: Option<&ClusterRowFilter>,
        local_mask: ClusterLocalMask<'_>,
        codes_heap: &mut BinaryHeap<TopKCandidate>,
        graph_candidates: &mut Vec<ScoredResult>,
        f32_scratch: &mut Vec<f32>,
    ) -> bool {
        self.score_probed_cluster_with_options(
            cluster_id,
            query,
            prepared_query,
            fallback_query,
            k,
            cluster_k,
            ef,
            prefer_codes,
            true,
            false,
            row_filter,
            local_mask,
            codes_heap,
            graph_candidates,
            f32_scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn score_probed_cluster_with_options(
        &self,
        cluster_id: usize,
        query: &[f32],
        prepared_query: Option<&PreparedQuantizedQuery<'_>>,
        fallback_query: &VectorValue,
        k: usize,
        cluster_k: usize,
        ef: usize,
        prefer_codes: bool,
        streaming: bool,
        residency_probe: bool,
        row_filter: Option<&ClusterRowFilter>,
        local_mask: ClusterLocalMask<'_>,
        codes_heap: &mut BinaryHeap<TopKCandidate>,
        graph_candidates: &mut Vec<ScoredResult>,
        f32_scratch: &mut Vec<f32>,
    ) -> bool {
        if prefer_codes
            && let Some(codes) = self.get_codes_with_options(cluster_id, streaming, residency_probe)
        {
            let effective_mask = match local_mask {
                ClusterLocalMask::Exclude(bm) if bm.len() as usize >= codes.num_vectors => {
                    return true;
                }
                ClusterLocalMask::Allow(bm) if bm.is_empty() => {
                    return true;
                }
                ClusterLocalMask::Allow(bm) if bm.len() as usize >= codes.num_vectors => {
                    ClusterLocalMask::None
                }
                other => other,
            };
            self.scan_cluster_codes(
                cluster_id,
                &codes,
                query,
                prepared_query,
                k,
                effective_mask,
                codes_heap,
                f32_scratch,
            );
            return true;
        }

        let Some(cluster) = self.get_cluster(cluster_id) else {
            tracing::warn!(
                cluster_id,
                prefer_codes,
                "cluster_index: neither codes nor graph available for probed cluster"
            );
            return false;
        };
        let graph = &cluster.graph;
        let node_meta = &cluster.node_meta;
        match local_mask {
            ClusterLocalMask::Exclude(bm) if bm.len() as usize >= node_meta.len() => return true,
            ClusterLocalMask::Allow(bm) if bm.is_empty() => return true,
            _ => {}
        }
        // The vectors this query could return from this cluster. Summed over
        // the probe set it is the coverage denominator, which is what makes
        // two clusterings comparable at equal work.
        stats::CLUSTER_CORPUS_ROWS.fetch_add(node_meta.len() as u64, AtomicOrdering::Relaxed);
        let (eff_cluster_k, cluster_ef) = match local_mask {
            ClusterLocalMask::Exclude(bm) if !node_meta.is_empty() => {
                let live_frac = (1.0 - (bm.len() as f64 / node_meta.len() as f64)).max(0.05);
                let ek = ((cluster_k as f64 / live_frac).ceil() as usize).min(node_meta.len());
                (ek, ef.min((node_meta.len() * 3) / 4).max(ek))
            }
            ClusterLocalMask::Allow(bm) if !node_meta.is_empty() => {
                let pass_frac = bm.len() as f64 / node_meta.len() as f64;
                if pass_frac < 0.05 {
                    (node_meta.len(), node_meta.len())
                } else {
                    let ek = ((cluster_k as f64 / pass_frac).ceil() as usize).min(node_meta.len());
                    (ek, ef.max(ek).min(node_meta.len()))
                }
            }
            _ => (cluster_k, ef.min((node_meta.len() * 3) / 4).max(cluster_k)),
        };
        for neighbour in graph.search_with_quantizer(
            fallback_query,
            prepared_query,
            eff_cluster_k,
            cluster_ef,
            None,
        ) {
            let local_id = neighbour.d_id;
            match local_mask {
                ClusterLocalMask::Exclude(bm) => {
                    if let Ok(id) = u32::try_from(local_id)
                        && bm.contains(id)
                    {
                        continue;
                    }
                }
                ClusterLocalMask::Allow(bm) => {
                    if let Ok(id) = u32::try_from(local_id) {
                        if !bm.contains(id) {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
                ClusterLocalMask::None => {}
            }
            let Some(meta) = node_meta.get(local_id) else {
                continue;
            };
            if matches!(local_mask, ClusterLocalMask::None)
                && let Some(rf) = row_filter
                && !rf.allows_segment_row(meta.segment_idx, meta.row_id)
            {
                continue;
            }
            let Some(segment_id) = self.segment_table.get(meta.segment_idx as usize) else {
                continue;
            };
            graph_candidates.push(ScoredResult {
                segment_id: segment_id.clone(),
                row_id: meta.row_id,
                score: neighbour.distance,
            });
        }
        true
    }

    /// Linearly scan a cluster's flat `codes` blob into the global top-`k` heap.
    ///
    /// When `local_mask` is [`ClusterLocalMask::None`], the hot inner loop is
    /// completely branch-free of filter/delete checks so unfiltered scans
    /// suffer zero QPS loss. When `Allow` selectivity is `<= 25%`, only the
    /// matching `local_id`s are scored directly.
    #[allow(clippy::too_many_arguments)]
    fn scan_cluster_codes(
        &self,
        cluster_id: usize,
        codes: &CachedClusterCodes,
        query: &[f32],
        prepared_query: Option<&PreparedQuantizedQuery<'_>>,
        k: usize,
        local_mask: ClusterLocalMask<'_>,
        heap: &mut BinaryHeap<TopKCandidate>,
        f32_scratch: &mut Vec<f32>,
    ) {
        stats::CLUSTER_CORPUS_ROWS.fetch_add(codes.num_vectors as u64, AtomicOrdering::Relaxed);
        let code_len = codes.code_len;
        if codes.num_vectors == 0 || code_len == 0 {
            return;
        }
        let data = codes.data();
        let sparse_allow = match local_mask {
            ClusterLocalMask::Allow(bm)
                if (bm.len() as usize).saturating_mul(SPARSE_ALLOW_DENOMINATOR)
                    <= codes.num_vectors.saturating_mul(SPARSE_ALLOW_NUMERATOR) =>
            {
                Some(bm)
            }
            _ => None,
        };
        let eval_count = sparse_allow.map_or(codes.num_vectors as u64, RoaringBitmap::len);

        if prepared_query.is_some() {
            stats::CODES_DECODED.fetch_add(eval_count, AtomicOrdering::Relaxed);
        } else {
            stats::EXACT_DISTANCE_EVALS.fetch_add(eval_count, AtomicOrdering::Relaxed);
        }

        match prepared_query {
            Some(pq) => {
                if let Some(allowed) = sparse_allow {
                    let mut threshold = heap_threshold(heap, k);
                    let mut iter = allowed.iter();
                    let mut cur = iter.next();
                    let mut nxt = iter.next();
                    while let Some(id) = cur {
                        if let Some(pf_id) = nxt {
                            let pf_start = (pf_id as usize).saturating_mul(code_len);
                            if let Some(pf_slice) = data.get(pf_start..pf_start + code_len) {
                                prefetch_code_bytes(pf_slice);
                            }
                        }
                        let local_id = id as usize;
                        let start = local_id.saturating_mul(code_len);
                        if let Some(encoded) = data.get(start..start + code_len) {
                            let dist = pq.distance(encoded);
                            if dist < threshold {
                                threshold = push_top_k(
                                    heap,
                                    k,
                                    TopKCandidate::new(dist, cluster_id, local_id),
                                );
                            }
                        }
                        cur = nxt;
                        nxt = iter.next();
                    }
                    return;
                }
                let initial_thresh = heap_threshold(heap, k);
                match local_mask {
                    ClusterLocalMask::Exclude(deleted) => {
                        pq.scan_codes(data, code_len, initial_thresh, |local_id, dist| {
                            if let Ok(id) = u32::try_from(local_id)
                                && deleted.contains(id)
                            {
                                return heap_threshold(heap, k);
                            }
                            push_top_k(heap, k, TopKCandidate::new(dist, cluster_id, local_id))
                        });
                    }
                    ClusterLocalMask::Allow(allowed) => {
                        pq.scan_codes(data, code_len, initial_thresh, |local_id, dist| {
                            match u32::try_from(local_id) {
                                Ok(id) if allowed.contains(id) => push_top_k(
                                    heap,
                                    k,
                                    TopKCandidate::new(dist, cluster_id, local_id),
                                ),
                                _ => heap_threshold(heap, k),
                            }
                        });
                    }
                    ClusterLocalMask::None => {
                        pq.scan_codes(data, code_len, initial_thresh, |local_id, dist| {
                            push_top_k(heap, k, TopKCandidate::new(dist, cluster_id, local_id))
                        });
                    }
                }
            }
            None => {
                let expected_bytes = self.dim.saturating_mul(4);
                if code_len != expected_bytes {
                    return;
                }
                let mut threshold = heap_threshold(heap, k);
                let is_l2 = self.metric == VectorMetric::L2;
                let to_sq_thresh = |t: f32| -> f32 {
                    if !t.is_finite() {
                        f32::INFINITY
                    } else {
                        t * t * (1.0 + 1e-4) + 1e-6
                    }
                };
                let mut sq_thresh = to_sq_thresh(threshold);

                // Sparse `Allow` fast path: jump straight to matching local_ids.
                if let Some(allowed) = sparse_allow {
                    #[cfg(target_endian = "little")]
                    {
                        if let Ok(all_f32) = bytemuck::try_cast_slice::<u8, f32>(data) {
                            let mut iter = allowed.iter();
                            let mut cur = iter.next();
                            let mut nxt = iter.next();
                            while let Some(id) = cur {
                                if let Some(pf_id) = nxt {
                                    let pf_start = (pf_id as usize).saturating_mul(code_len);
                                    if let Some(pf_slice) = data.get(pf_start..pf_start + code_len)
                                    {
                                        prefetch_code_bytes(pf_slice);
                                    }
                                }
                                let local_id = id as usize;
                                let start = local_id.saturating_mul(self.dim);
                                if let Some(vec_slice) = all_f32.get(start..start + self.dim) {
                                    if is_l2 {
                                        let dist_sq =
                                            crate::core::index::distance::l2_distance_squared(
                                                query, vec_slice,
                                            );
                                        if dist_sq <= sq_thresh {
                                            let dist = dist_sq.max(0.0).sqrt();
                                            if dist < threshold {
                                                threshold = push_top_k(
                                                    heap,
                                                    k,
                                                    TopKCandidate::new(dist, cluster_id, local_id),
                                                );
                                                sq_thresh = to_sq_thresh(threshold);
                                            }
                                        }
                                    } else {
                                        let dist = metric_distance(self.metric, query, vec_slice);
                                        if dist < threshold {
                                            threshold = push_top_k(
                                                heap,
                                                k,
                                                TopKCandidate::new(dist, cluster_id, local_id),
                                            );
                                        }
                                    }
                                }
                                cur = nxt;
                                nxt = iter.next();
                            }
                            return;
                        }
                    }
                    f32_scratch.resize(self.dim, 0.0);
                    for id in allowed.iter() {
                        let local_id = id as usize;
                        let start = local_id.saturating_mul(code_len);
                        let Some(raw) = data.get(start..start + code_len) else {
                            continue;
                        };
                        let (chunks, _) = raw.as_chunks::<4>();
                        for (dst, &chunk) in f32_scratch.iter_mut().zip(chunks) {
                            *dst = f32::from_le_bytes(chunk);
                        }
                        if is_l2 {
                            let dist_sq = crate::core::index::distance::l2_distance_squared(
                                query,
                                f32_scratch,
                            );
                            if dist_sq <= sq_thresh {
                                let dist = dist_sq.max(0.0).sqrt();
                                if dist < threshold {
                                    threshold = push_top_k(
                                        heap,
                                        k,
                                        TopKCandidate::new(dist, cluster_id, local_id),
                                    );
                                    sq_thresh = to_sq_thresh(threshold);
                                }
                            }
                        } else {
                            let dist = metric_distance(self.metric, query, f32_scratch);
                            if dist < threshold {
                                threshold = push_top_k(
                                    heap,
                                    k,
                                    TopKCandidate::new(dist, cluster_id, local_id),
                                );
                            }
                        }
                    }
                    return;
                }

                // Dense `Exclude` or `Allow` sequential scan.
                let mask_opt = match local_mask {
                    ClusterLocalMask::Exclude(bm) => Some((false, bm)),
                    ClusterLocalMask::Allow(bm) => Some((true, bm)),
                    ClusterLocalMask::None => None,
                };
                if let Some((is_allow, bm)) = mask_opt {
                    #[cfg(target_endian = "little")]
                    {
                        if let Ok(all_f32) = bytemuck::try_cast_slice::<u8, f32>(data) {
                            if is_l2 {
                                for (local_id, vec_slice) in
                                    all_f32.chunks_exact(self.dim).enumerate()
                                {
                                    let present =
                                        u32::try_from(local_id).is_ok_and(|id| bm.contains(id));
                                    if present != is_allow {
                                        continue;
                                    }
                                    let dist_sq = crate::core::index::distance::l2_distance_squared(
                                        query, vec_slice,
                                    );
                                    if dist_sq <= sq_thresh {
                                        let dist = dist_sq.max(0.0).sqrt();
                                        if dist < threshold {
                                            threshold = push_top_k(
                                                heap,
                                                k,
                                                TopKCandidate::new(dist, cluster_id, local_id),
                                            );
                                            sq_thresh = to_sq_thresh(threshold);
                                        }
                                    }
                                }
                            } else {
                                for (local_id, vec_slice) in
                                    all_f32.chunks_exact(self.dim).enumerate()
                                {
                                    let present =
                                        u32::try_from(local_id).is_ok_and(|id| bm.contains(id));
                                    if present != is_allow {
                                        continue;
                                    }
                                    let dist = metric_distance(self.metric, query, vec_slice);
                                    if dist < threshold {
                                        threshold = push_top_k(
                                            heap,
                                            k,
                                            TopKCandidate::new(dist, cluster_id, local_id),
                                        );
                                    }
                                }
                            }
                            return;
                        }
                    }
                    f32_scratch.resize(self.dim, 0.0);
                    for (local_id, raw) in data.chunks_exact(code_len).enumerate() {
                        let present = u32::try_from(local_id).is_ok_and(|id| bm.contains(id));
                        if present != is_allow {
                            continue;
                        }
                        let (chunks, _) = raw.as_chunks::<4>();
                        for (dst, &chunk) in f32_scratch.iter_mut().zip(chunks) {
                            *dst = f32::from_le_bytes(chunk);
                        }
                        if is_l2 {
                            let dist_sq = crate::core::index::distance::l2_distance_squared(
                                query,
                                f32_scratch,
                            );
                            if dist_sq <= sq_thresh {
                                let dist = dist_sq.max(0.0).sqrt();
                                if dist < threshold {
                                    threshold = push_top_k(
                                        heap,
                                        k,
                                        TopKCandidate::new(dist, cluster_id, local_id),
                                    );
                                    sq_thresh = to_sq_thresh(threshold);
                                }
                            }
                        } else {
                            let dist = metric_distance(self.metric, query, f32_scratch);
                            if dist < threshold {
                                threshold = push_top_k(
                                    heap,
                                    k,
                                    TopKCandidate::new(dist, cluster_id, local_id),
                                );
                            }
                        }
                    }
                    return;
                }

                // Untouched unfiltered fast loop (zero per-vector filter branches).
                #[cfg(target_endian = "little")]
                {
                    if let Ok(all_f32) = bytemuck::try_cast_slice::<u8, f32>(data) {
                        if is_l2 {
                            for (local_id, vec_slice) in all_f32.chunks_exact(self.dim).enumerate()
                            {
                                let dist_sq = crate::core::index::distance::l2_distance_squared(
                                    query, vec_slice,
                                );
                                if dist_sq <= sq_thresh {
                                    let dist = dist_sq.max(0.0).sqrt();
                                    if dist < threshold {
                                        threshold = push_top_k(
                                            heap,
                                            k,
                                            TopKCandidate::new(dist, cluster_id, local_id),
                                        );
                                        sq_thresh = to_sq_thresh(threshold);
                                    }
                                }
                            }
                        } else {
                            for (local_id, vec_slice) in all_f32.chunks_exact(self.dim).enumerate()
                            {
                                let dist = metric_distance(self.metric, query, vec_slice);
                                if dist < threshold {
                                    threshold = push_top_k(
                                        heap,
                                        k,
                                        TopKCandidate::new(dist, cluster_id, local_id),
                                    );
                                }
                            }
                        }
                        return;
                    }
                }
                f32_scratch.resize(self.dim, 0.0);
                for (local_id, raw) in data.chunks_exact(code_len).enumerate() {
                    let (chunks, _) = raw.as_chunks::<4>();
                    for (dst, &chunk) in f32_scratch.iter_mut().zip(chunks) {
                        *dst = f32::from_le_bytes(chunk);
                    }
                    if is_l2 {
                        let dist_sq =
                            crate::core::index::distance::l2_distance_squared(query, f32_scratch);
                        if dist_sq <= sq_thresh {
                            let dist = dist_sq.max(0.0).sqrt();
                            if dist < threshold {
                                threshold = push_top_k(
                                    heap,
                                    k,
                                    TopKCandidate::new(dist, cluster_id, local_id),
                                );
                                sq_thresh = to_sq_thresh(threshold);
                            }
                        }
                    } else {
                        let dist = metric_distance(self.metric, query, f32_scratch);
                        if dist < threshold {
                            threshold =
                                push_top_k(heap, k, TopKCandidate::new(dist, cluster_id, local_id));
                        }
                    }
                }
            }
        }
    }

    /// Resolve top-`k` codes-only candidates to `(segment_id, row_id)` using
    /// per-cluster `node_meta` loaded only for the winning clusters.
    fn resolve_codes_winners(&self, heap: BinaryHeap<TopKCandidate>, out: &mut Vec<ScoredResult>) {
        self.resolve_codes_winners_with_options(heap, out, true);
    }

    fn resolve_codes_winners_with_options(
        &self,
        heap: BinaryHeap<TopKCandidate>,
        out: &mut Vec<ScoredResult>,
        streaming: bool,
    ) {
        let mut by_cluster: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
        for cand in heap {
            by_cluster
                .entry(cand.cluster_id as usize)
                .or_default()
                .push((cand.local_id as usize, cand.dist));
        }
        for (cluster_id, items) in by_cluster {
            let Some(node_meta) = self.get_node_meta_with_options(cluster_id, streaming) else {
                continue;
            };
            for (local_id, dist) in items {
                let Some(meta) = node_meta.entries.get(local_id) else {
                    continue;
                };
                let Some(segment_id) = self.segment_table.get(meta.segment_idx as usize) else {
                    continue;
                };
                out.push(ScoredResult {
                    segment_id: segment_id.clone(),
                    row_id: meta.row_id,
                    score: dist,
                });
            }
        }
    }

    fn finalize_candidates(
        &self,
        mut candidates: Vec<ScoredResult>,
        k: usize,
    ) -> Vec<ScoredResult> {
        candidates.sort_by(|a, b| a.score.total_cmp(&b.score));
        candidates.dedup_by(|a, b| a.segment_id == b.segment_id && a.row_id == b.row_id);
        crate::core::reader::stats::CANDIDATES_PRODUCED.fetch_add(
            candidates.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        candidates.truncate(k);

        // The table level tier builds no `RowSelection`: it resolves candidates
        // from the shard blobs and the caller materialises exactly those rows.
        // Without this the counters reported zero for the tier that serves
        // 100M, so the index I/O claim could not be stated on it at all.
        crate::core::reader::stats::ROWS_SELECTED.fetch_add(
            candidates.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        crate::core::reader::stats::ROWS_DECODED.fetch_add(
            candidates.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        candidates
    }

    /// Global cluster ids this query would probe, closest centroid first.
    ///
    /// Shared by `search` and by the remote hydration, so the clusters fetched
    /// are exactly the clusters read.
    fn rank_probes(&self, query: &[f32], n_probe: usize) -> Vec<usize> {
        let total = self.centroids.len();
        if total == 0 {
            return Vec::new();
        }
        let probes = n_probe.clamp(1, total);
        if total >= CENTROID_GRAPH_MIN_CLUSTERS && probes * 4 < total {
            let graph = self
                .centroid_graph
                .get_or_init(|| CentroidGraph::build(&self.centroids, self.metric));
            if let Some(g) = graph {
                return g.search(&self.centroids, self.metric, query, probes);
            }
        }
        let mut cluster_distances: Vec<(usize, f32)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(i, c)| (i, metric_distance(self.metric, query, c)))
            .collect();
        if probes < cluster_distances.len() {
            cluster_distances.select_nth_unstable_by(probes - 1, |a, b| a.1.total_cmp(&b.1));
            cluster_distances.truncate(probes);
        }
        cluster_distances.sort_by(|a, b| a.1.total_cmp(&b.1));
        cluster_distances
            .into_iter()
            .map(|(cluster_id, _)| cluster_id)
            .collect()
    }

    /// Fetch this query's probe clusters from a remote store into the cache.
    ///
    /// For callers that invoke `hydrate_for_query` followed by synchronous
    /// `search`, this hydrates codes + metadata (skipping the HNSW graph blob)
    /// whenever the artifact carries `cluster-codes` blobs, and falls back to
    /// graph + metadata on legacy artifacts.
    /// Callers with an `Arc<ClusterIndex>` should prefer [`Self::search_async`],
    /// which pipelines codes hydration and skips `node_meta` for non-winning
    /// clusters altogether.
    pub async fn hydrate_for_query(
        &self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        query: &[f32],
        n_probe: usize,
    ) {
        if self.local_root.is_some() || query.len() != self.dim {
            return;
        }
        let probe_ids = self.rank_probes(query, n_probe);
        self.hydrate_clusters(store, &probe_ids).await;
    }

    /// Hydrate specific clusters from a remote store into the cache.
    ///
    /// Fetches touched shards concurrently with singleflight request
    /// deduplication across concurrent queries. When `cluster-codes` blobs are
    /// present, fetches codes and `node_meta` only (never the HNSW graph).
    pub async fn hydrate_clusters(
        &self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        cluster_ids: &[usize],
    ) {
        self.hydrate_probe_batch(store, cluster_ids, true).await;
        // Ensure `node_meta` is resident for any codes-only cluster so a
        // subsequent synchronous `search()` can resolve winners immediately.
        let codes_clusters: Vec<usize> = cluster_ids
            .iter()
            .copied()
            .filter(|cid| self.cache.contains_key(&ClusterCacheKey::Codes(*cid)))
            .collect();
        if !codes_clusters.is_empty() {
            self.hydrate_node_meta(store, &codes_clusters).await;
        }
    }

    /// Hydrate one probe batch from a remote store: fetches ONLY `codes` blobs
    /// for clusters carrying split codes (when `prefer_codes` is true) and full
    /// `graph + node_meta` only for legacy clusters or `Graph` mode.
    async fn hydrate_probe_batch(
        &self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        cluster_ids: &[usize],
        prefer_codes: bool,
    ) {
        let mut per_shard: HashMap<usize, Vec<usize>> = HashMap::new();
        for &cluster_id in cluster_ids {
            let hit = if prefer_codes {
                self.cache.contains_key(&ClusterCacheKey::Codes(cluster_id))
                    || self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id))
            } else {
                self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id))
            };
            if hit {
                stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
                continue;
            }
            if let Some(&shard_idx) = self.cluster_to_shard.get(&cluster_id) {
                per_shard.entry(shard_idx).or_default().push(cluster_id);
            }
        }

        if per_shard.is_empty() {
            self.record_cache_gauges();
            return;
        }

        futures::stream::iter(per_shard)
            .for_each_concurrent(
                Some(REMOTE_SHARD_CONCURRENCY),
                |(shard_idx, ids)| async move {
                    self.hydrate_shard_probe_ids(store, shard_idx, ids, prefer_codes)
                        .await;
                },
            )
            .await;

        self.record_cache_gauges();
    }

    async fn hydrate_shard_probe_ids(
        &self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        shard_idx: usize,
        ids: Vec<usize>,
        prefer_codes: bool,
    ) {
        let Some(shard) = self.shards.get(shard_idx) else {
            return;
        };
        let Some(path) = shard.file_path.as_deref().map(str::to_string) else {
            return;
        };
        let Some(slices) = self.shard_slices(store, shard_idx).await else {
            return;
        };

        let mut codes_ids = Vec::new();
        let mut graph_ids = Vec::new();
        for cluster_id in ids {
            let Some(cs) = slices.get(&cluster_id) else {
                continue;
            };
            if prefer_codes && cs.codes.is_some() {
                codes_ids.push(cluster_id);
            } else {
                graph_ids.push(cluster_id);
            }
        }

        if !codes_ids.is_empty() {
            self.hydrate_shard_codes(store, shard_idx, &path, &slices, codes_ids)
                .await;
        }
        if !graph_ids.is_empty() {
            self.hydrate_shard_graphs(store, shard_idx, &path, &slices, graph_ids)
                .await;
        }
    }

    /// Fetch `codes` blobs for `ids` within one shard using coalesced ranged GETs
    /// and singleflight deduplication.
    async fn hydrate_shard_codes(
        &self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        shard_idx: usize,
        path: &str,
        slices: &HashMap<usize, ClusterSlices>,
        ids: Vec<usize>,
    ) {
        let mut claimed_ids = Vec::new();
        let mut guards = Vec::new();
        let mut peers = Vec::new();

        for cluster_id in ids {
            if self.cache.contains_key(&ClusterCacheKey::Codes(cluster_id)) {
                stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
                continue;
            }
            match self.inflight_codes.try_claim(cluster_id) {
                SingleFlightClaim::Leader(guard) => {
                    // Re-check cache after claiming to close any check-then-claim race.
                    if self.cache.contains_key(&ClusterCacheKey::Codes(cluster_id)) {
                        drop(guard);
                        stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
                    } else {
                        claimed_ids.push(cluster_id);
                        guards.push(guard);
                    }
                }
                SingleFlightClaim::Follower(rx) => peers.push(rx),
            }
        }

        if !claimed_ids.is_empty() {
            let mut spans = Vec::with_capacity(claimed_ids.len());
            for &cluster_id in &claimed_ids {
                if let Some(codes_range) = slices.get(&cluster_id).and_then(|s| s.codes) {
                    spans.push(codes_range);
                }
            }
            let object = object_store::path::Path::from(path);
            for (offset, len) in coalesce_spans(spans, PREFETCH_MERGE_GAP) {
                let range = offset as u64..(offset + len) as u64;
                let bytes = match store.get_range(&object, range).await {
                    Ok(bytes) => {
                        stats::CLUSTER_RANGE_GETS.fetch_add(1, AtomicOrdering::Relaxed);
                        stats::CLUSTER_RANGE_BYTES
                            .fetch_add(bytes.len() as u64, AtomicOrdering::Relaxed);
                        bytes
                    }
                    Err(e) => {
                        tracing::warn!(shard_idx, offset, len, error = %e, "cluster_index: codes ranged read failed");
                        continue;
                    }
                };
                for &cluster_id in &claimed_ids {
                    if self.cache.contains_key(&ClusterCacheKey::Codes(cluster_id)) {
                        continue;
                    }
                    let Some(codes_range) = slices.get(&cluster_id).and_then(|s| s.codes) else {
                        continue;
                    };
                    if !span_covers(offset, len, codes_range) {
                        // Only a genuine truncation counts: the blob begins
                        // inside this span but runs past its end. This loop
                        // visits every claimed cluster once per span, so a blob
                        // that belongs to a different span is expected here and
                        // is not evidence of a mismatch.
                        if codes_range.0 >= offset && codes_range.0 < offset + len {
                            stats::CLUSTER_CODES_FILL_SKIPS.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        continue;
                    }
                    let codes_bytes =
                        bytes.slice(codes_range.0 - offset..codes_range.0 - offset + codes_range.1);
                    self.cache_codes_bytes(cluster_id, codes_bytes);
                    stats::CLUSTER_CODES_FILLS.fetch_add(1, AtomicOrdering::Relaxed);
                }
            }
        }

        // Release all owned guards BEFORE awaiting peers to prevent deadlocks.
        drop(guards);
        await_singleflight_peers(peers).await;
    }

    /// Fetch `node_meta` blobs only for the specified winning clusters across
    /// remote shards, concurrently and singleflight-deduplicated.
    async fn hydrate_node_meta(
        &self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        cluster_ids: &[usize],
    ) {
        let mut per_shard: HashMap<usize, Vec<usize>> = HashMap::new();
        for &cluster_id in cluster_ids {
            if self
                .cache
                .contains_key(&ClusterCacheKey::NodeMeta(cluster_id))
                || self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id))
            {
                stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
                continue;
            }
            if let Some(&shard_idx) = self.cluster_to_shard.get(&cluster_id) {
                per_shard.entry(shard_idx).or_default().push(cluster_id);
            }
        }

        if per_shard.is_empty() {
            self.record_cache_gauges();
            return;
        }

        futures::stream::iter(per_shard)
            .for_each_concurrent(Some(REMOTE_SHARD_CONCURRENCY), |(shard_idx, ids)| async move {
                let Some(shard) = self.shards.get(shard_idx) else {
                    return;
                };
                let Some(path) = shard.file_path.as_deref().map(str::to_string) else {
                    return;
                };
                let Some(slices) = self.shard_slices(store, shard_idx).await else {
                    return;
                };

                let mut claimed_ids = Vec::new();
                let mut guards = Vec::new();
                let mut peers = Vec::new();

                for cluster_id in ids {
                    if self
                        .cache
                        .contains_key(&ClusterCacheKey::NodeMeta(cluster_id))
                    {
                        stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
                        continue;
                    }
                    match self.inflight_meta.try_claim(cluster_id) {
                        SingleFlightClaim::Leader(guard) => {
                            if self
                                .cache
                                .contains_key(&ClusterCacheKey::NodeMeta(cluster_id))
                            {
                                drop(guard);
                                stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
                            } else {
                                claimed_ids.push(cluster_id);
                                guards.push(guard);
                            }
                        }
                        SingleFlightClaim::Follower(rx) => peers.push(rx),
                    }
                }

                if !claimed_ids.is_empty() {
                    let mut spans = Vec::with_capacity(claimed_ids.len());
                    for &cluster_id in &claimed_ids {
                        if let Some(cs) = slices.get(&cluster_id) {
                            spans.push(cs.node_meta);
                        }
                    }
                    let object = object_store::path::Path::from(path.as_str());
                    for (offset, len) in coalesce_spans(spans, PREFETCH_MERGE_GAP) {
                        let range = offset as u64..(offset + len) as u64;
                        let bytes = match store.get_range(&object, range).await {
                            Ok(bytes) => {
                                stats::CLUSTER_RANGE_GETS.fetch_add(1, AtomicOrdering::Relaxed);
                                stats::CLUSTER_RANGE_BYTES
                                    .fetch_add(bytes.len() as u64, AtomicOrdering::Relaxed);
                                bytes
                            }
                            Err(e) => {
                                tracing::warn!(shard_idx, offset, len, error = %e, "cluster_index: node_meta ranged read failed");
                                continue;
                            }
                        };
                        for &cluster_id in &claimed_ids {
                            if self
                                .cache
                                .contains_key(&ClusterCacheKey::NodeMeta(cluster_id))
                            {
                                continue;
                            }
                            let Some(cs) = slices.get(&cluster_id) else {
                                continue;
                            };
                            if !span_covers(offset, len, cs.node_meta) {
                                continue;
                            }
                            let meta_bytes = bytes.slice(
                                cs.node_meta.0 - offset
                                    ..cs.node_meta.0 - offset + cs.node_meta.1,
                            );
                            self.cache_node_meta_bytes(cluster_id, meta_bytes);
                        }
                    }
                }

                drop(guards);
                await_singleflight_peers(peers).await;
            })
            .await;

        self.record_cache_gauges();
    }

    /// Fetch full graph + node_meta blobs for legacy clusters or `Graph` mode
    /// within one shard using coalesced ranged GETs and singleflight.
    async fn hydrate_shard_graphs(
        &self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        shard_idx: usize,
        path: &str,
        slices: &HashMap<usize, ClusterSlices>,
        ids: Vec<usize>,
    ) {
        let mut claimed_ids = Vec::new();
        let mut guards = Vec::new();
        let mut peers = Vec::new();

        for cluster_id in ids {
            if self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id)) {
                stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
                continue;
            }
            match self.inflight_clusters.try_claim(cluster_id) {
                SingleFlightClaim::Leader(guard) => {
                    if self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id)) {
                        drop(guard);
                        stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
                    } else {
                        claimed_ids.push(cluster_id);
                        guards.push(guard);
                    }
                }
                SingleFlightClaim::Follower(rx) => peers.push(rx),
            }
        }

        if !claimed_ids.is_empty() {
            let mut spans = Vec::with_capacity(claimed_ids.len() * 2);
            for &cluster_id in &claimed_ids {
                if let Some(cs) = slices.get(&cluster_id) {
                    if cs.graph.1 == 0 {
                        continue;
                    }
                    spans.push(cs.graph);
                    spans.push(cs.node_meta);
                }
            }
            let object = object_store::path::Path::from(path);
            for (offset, len) in coalesce_spans(spans, PREFETCH_MERGE_GAP) {
                let range = offset as u64..(offset + len) as u64;
                let bytes = match store.get_range(&object, range).await {
                    Ok(bytes) => {
                        stats::CLUSTER_RANGE_GETS.fetch_add(1, AtomicOrdering::Relaxed);
                        stats::CLUSTER_RANGE_BYTES
                            .fetch_add(bytes.len() as u64, AtomicOrdering::Relaxed);
                        bytes
                    }
                    Err(e) => {
                        tracing::warn!(shard_idx, offset, len, error = %e, "cluster_index: ranged read failed");
                        continue;
                    }
                };
                for &cluster_id in &claimed_ids {
                    if self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id)) {
                        continue;
                    }
                    let Some(cs) = slices.get(&cluster_id) else {
                        continue;
                    };
                    if cs.graph.1 == 0
                        || !span_covers(offset, len, cs.graph)
                        || !span_covers(offset, len, cs.node_meta)
                    {
                        continue;
                    }
                    let graph_bytes =
                        bytes.slice(cs.graph.0 - offset..cs.graph.0 - offset + cs.graph.1);
                    let meta_bytes = bytes
                        .slice(cs.node_meta.0 - offset..cs.node_meta.0 - offset + cs.node_meta.1);
                    self.cache_deserialized(cluster_id, graph_bytes, meta_bytes);
                }
            }

            // Fallback for clusters whose graph and metadata landed in separate spans
            // (which is the normal case in codes-first shards when running in Graph mode).
            for &cluster_id in &claimed_ids {
                if self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id)) {
                    continue;
                }
                let Some(cs) = slices.get(&cluster_id) else {
                    continue;
                };
                if cs.graph.1 == 0 {
                    continue;
                }
                let fetch = |range: (usize, usize)| {
                    store.get_range(&object, range.0 as u64..(range.0 + range.1) as u64)
                };
                let (graph_res, meta_res) =
                    futures::future::join(fetch(cs.graph), fetch(cs.node_meta)).await;
                let graph_bytes = match graph_res {
                    Ok(bytes) => {
                        stats::CLUSTER_RANGE_GETS.fetch_add(1, AtomicOrdering::Relaxed);
                        stats::CLUSTER_RANGE_BYTES
                            .fetch_add(bytes.len() as u64, AtomicOrdering::Relaxed);
                        bytes
                    }
                    Err(e) => {
                        tracing::warn!(cluster_id, error = %e, "cluster_index: graph range read failed");
                        continue;
                    }
                };
                let meta_bytes = match meta_res {
                    Ok(bytes) => {
                        stats::CLUSTER_RANGE_GETS.fetch_add(1, AtomicOrdering::Relaxed);
                        stats::CLUSTER_RANGE_BYTES
                            .fetch_add(bytes.len() as u64, AtomicOrdering::Relaxed);
                        bytes
                    }
                    Err(e) => {
                        tracing::warn!(cluster_id, error = %e, "cluster_index: metadata range read failed");
                        continue;
                    }
                };
                self.cache_deserialized(cluster_id, graph_bytes, meta_bytes);
            }
        }

        drop(guards);
        await_singleflight_peers(peers).await;
    }

    fn record_cache_gauges(&self) {
        stats::CLUSTER_CACHE_ENTRIES.store(self.cache.entry_count(), AtomicOrdering::Relaxed);
        stats::CLUSTER_CACHE_WEIGHTED_KIB
            .store(self.cache.weighted_size(), AtomicOrdering::Relaxed);
    }

    /// Cluster slices for `shard_idx`, reading that shard's footer on first use
    /// with singleflight deduplication so concurrent queries issue one footer
    /// read instead of one per thread.
    async fn shard_slices(
        &self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        shard_idx: usize,
    ) -> Option<Arc<HashMap<usize, ClusterSlices>>> {
        let lookup = || {
            self.remote_slices
                .lock()
                .ok()
                .and_then(|map| map.get(&shard_idx).cloned())
        };
        if let Some(slices) = lookup() {
            return Some(slices);
        }

        match self.inflight_footers.try_claim(shard_idx) {
            SingleFlightClaim::Leader(_guard) => {
                if let Some(slices) = lookup() {
                    return Some(slices);
                }
                let path = self.shards.get(shard_idx)?.file_path.clone()?;
                let (footer, size) = match read_remote_footer(store, &path).await {
                    Ok(resolved) => resolved,
                    Err(e) => {
                        tracing::warn!(shard_idx, error = %e, "cluster_index: shard footer read failed");
                        return None;
                    }
                };
                let Ok(slices) = cluster_slices_from_footer(&footer, size as usize) else {
                    tracing::warn!(
                        shard_idx,
                        "cluster_index: shard footer has no cluster slices"
                    );
                    return None;
                };
                let slices = Arc::new(slices);
                if let Ok(mut map) = self.remote_slices.lock() {
                    map.insert(shard_idx, slices.clone());
                }
                Some(slices)
            }
            SingleFlightClaim::Follower(mut rx) => {
                let _ = rx.wait_for(|&done| done).await;
                lookup()
            }
        }
    }

    /// Deserialize one cluster's full graph + metadata into the unified cache.
    fn cache_deserialized(&self, cluster_id: usize, graph_bytes: Bytes, meta_bytes: Bytes) {
        let bytes = graph_bytes.len() + meta_bytes.len();
        let Ok(graph) = deserialize_graph(graph_bytes, self.quantizer.as_ref(), self.metric) else {
            tracing::warn!(cluster_id, "cluster_index: graph deserialization failed");
            return;
        };
        let Ok(node_meta) = node_meta_from_parquet(meta_bytes) else {
            tracing::warn!(cluster_id, "cluster_index: node metadata parse failed");
            return;
        };
        self.cache.insert(
            ClusterCacheKey::Graph(cluster_id),
            CachedClusterEntry::Graph(Arc::new(CachedCluster {
                graph,
                node_meta,
                bytes,
            })),
        );
    }

    /// Validate and insert one cluster's zero-copy flat codes blob into the cache.
    fn cache_codes_bytes(&self, cluster_id: usize, codes_bytes: Bytes) {
        match parse_codes_blob(codes_bytes) {
            Ok(parsed) => {
                self.cache.insert(
                    ClusterCacheKey::Codes(cluster_id),
                    CachedClusterEntry::Codes(Arc::new(parsed)),
                );
            }
            Err(e) => {
                tracing::warn!(cluster_id, error = %e, "cluster_index: codes blob parse failed");
            }
        }
    }

    /// Parse and insert one cluster's node metadata table into the cache.
    fn cache_node_meta_bytes(&self, cluster_id: usize, meta_bytes: Bytes) {
        let raw_len = meta_bytes.len();
        match node_meta_from_parquet(meta_bytes) {
            Ok(entries) => {
                let weight = (entries
                    .len()
                    .saturating_mul(std::mem::size_of::<NodeMeta>()))
                .max(raw_len);
                self.cache.insert(
                    ClusterCacheKey::NodeMeta(cluster_id),
                    CachedClusterEntry::NodeMeta(Arc::new(CachedNodeMeta {
                        entries,
                        bytes: weight,
                    })),
                );
            }
            Err(e) => {
                tracing::warn!(cluster_id, error = %e, "cluster_index: node metadata parse failed");
            }
        }
    }

    /// Advise the page cache for a batch of probed clusters on a local store.
    ///
    /// When `prefer_codes` is true and a cluster has a `codes` blob, advises
    /// ONLY the codes span (skipping the 3–26x larger HNSW graph and skipping
    /// `node_meta` until winning clusters are known). Legacy clusters without a
    /// `codes` blob advise `graph + node_meta` as before.
    fn prefetch_batch(&self, cluster_ids: &[usize], prefer_codes: bool) {
        #[cfg(unix)]
        {
            if self.local_root.is_none() || cluster_ids.is_empty() {
                return;
            }
            let mut per_shard: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
            for &cluster_id in cluster_ids {
                let Some(&shard_idx) = self.cluster_to_shard.get(&cluster_id) else {
                    continue;
                };
                let Some(shard) = self.shards.get(shard_idx) else {
                    continue;
                };
                let Some(slices) = shard.cluster_slices.get(&cluster_id) else {
                    continue;
                };
                if prefer_codes && let Some(codes_range) = slices.codes {
                    if !self.cache.contains_key(&ClusterCacheKey::Codes(cluster_id)) {
                        per_shard.entry(shard_idx).or_default().push(codes_range);
                    }
                    continue;
                }
                if self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id)) {
                    continue;
                }
                let spans = per_shard.entry(shard_idx).or_default();
                spans.push(slices.graph);
                spans.push(slices.node_meta);
            }
            self.advise_shard_spans(per_shard);
        }
        #[cfg(not(unix))]
        let _ = (cluster_ids, prefer_codes);
    }

    /// Advise the page cache for winning clusters' `node_meta` blobs only.
    fn prefetch_node_meta(&self, cluster_ids: &[usize]) {
        if self.local_root.is_none() || cluster_ids.is_empty() {
            return;
        }
        let mut per_shard: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for &cluster_id in cluster_ids {
            if self
                .cache
                .contains_key(&ClusterCacheKey::NodeMeta(cluster_id))
                || self.cache.contains_key(&ClusterCacheKey::Graph(cluster_id))
            {
                continue;
            }
            let Some(&shard_idx) = self.cluster_to_shard.get(&cluster_id) else {
                continue;
            };
            let Some(shard) = self.shards.get(shard_idx) else {
                continue;
            };
            let Some(slices) = shard.cluster_slices.get(&cluster_id) else {
                continue;
            };
            per_shard
                .entry(shard_idx)
                .or_default()
                .push(slices.node_meta);
        }
        self.advise_shard_spans(per_shard);
    }

    /// Lazily open and cache the local read-only file handle for `shard_idx`.
    /// Unix only: every caller sits inside a `#[cfg(unix)]` residency block.
    #[cfg(unix)]
    fn local_shard_file(&self, shard_idx: usize) -> Option<&std::fs::File> {
        let root = self.local_root.as_ref()?;
        let slot = self.local_files.get(shard_idx)?;
        slot.get_or_init(|| {
            let rel = self.shards.get(shard_idx)?.file_path.as_deref()?;
            std::fs::File::open(root.join(rel)).ok()
        })
        .as_ref()
    }

    fn advise_shard_spans(&self, per_shard: HashMap<usize, Vec<(usize, usize)>>) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            if self.local_root.is_none() {
                return;
            }
            for (shard_idx, spans) in per_shard {
                let Some(file) = self.local_shard_file(shard_idx) else {
                    continue;
                };
                let fd = file.as_raw_fd();
                for (offset, len) in coalesce_spans(spans, PREFETCH_MERGE_GAP) {
                    // SAFETY: the descriptor is open for the duration of the call
                    // and the advisory neither reads nor writes through it.
                    unsafe {
                        #[cfg(target_os = "linux")]
                        libc::posix_fadvise(
                            fd,
                            offset as libc::off_t,
                            len as libc::off_t,
                            libc::POSIX_FADV_WILLNEED,
                        );

                        #[cfg(target_os = "macos")]
                        {
                            let ra = libc::radvisory {
                                ra_offset: offset as libc::off_t,
                                ra_count: len.min(libc::c_int::MAX as usize) as libc::c_int,
                            };
                            libc::fcntl(fd, libc::F_RDADVISE, &ra);
                        }
                    }
                }
            }
        }

        #[cfg(windows)]
        {
            #[repr(C)]
            struct WIN32_MEMORY_RANGE_ENTRY {
                virtual_address: *mut std::ffi::c_void,
                number_of_bytes: usize,
            }
            // SAFETY: kernel32.dll exports these functions with the documented stdcall signatures.
            unsafe extern "system" {
                fn GetCurrentProcess() -> *mut std::ffi::c_void;
                fn PrefetchVirtualMemory(
                    h_process: *mut std::ffi::c_void,
                    number_of_entries: usize,
                    virtual_addresses: *const WIN32_MEMORY_RANGE_ENTRY,
                    flags: u32,
                ) -> i32;
            }

            for (shard_idx, spans) in per_shard {
                let Some(shard) = self.shards.get(shard_idx) else {
                    continue;
                };
                if shard.container.is_empty() {
                    continue;
                }
                let base_ptr = shard.container.as_ptr();
                for (offset, len) in coalesce_spans(spans, PREFETCH_MERGE_GAP) {
                    if offset + len <= shard.container.len() {
                        let entry = WIN32_MEMORY_RANGE_ENTRY {
                            virtual_address: unsafe {
                                base_ptr.add(offset) as *mut std::ffi::c_void
                            },
                            number_of_bytes: len,
                        };
                        unsafe {
                            let proc = GetCurrentProcess();
                            let _ = PrefetchVirtualMemory(proc, 1, &entry, 0);
                        }
                    }
                }
            }
        }
    }

    /// Probe residency of a local mapped codes slice and warm any non-resident
    /// pages into the OS page cache in large sequential reads.
    ///
    /// Keeps the `mmap` view zero-copy (no duplicate heap allocation in Moka)
    /// and skips gracefully when `local_root` is `None` (remote/owned indexes).
    fn ensure_codes_resident(
        &self,
        slice: &[u8],
        shard_idx: usize,
        file_off: usize,
        record_residency: bool,
        streaming: bool,
        residency_probe: bool,
    ) {
        #[cfg(unix)]
        {
            if self.local_root.is_none() || (!streaming && !residency_probe) {
                return;
            }
            let Some(residency) = probe_span_residency(slice, file_off, streaming) else {
                return;
            };
            if record_residency && (residency_probe || streaming) {
                stats::CLUSTER_SPAN_RESIDENT_BYTES
                    .fetch_add(residency.resident_bytes, AtomicOrdering::Relaxed);
                stats::CLUSTER_SPAN_FAULT_BYTES
                    .fetch_add(residency.fault_bytes, AtomicOrdering::Relaxed);
            }
            if !streaming {
                return;
            }
            if residency.missing_runs.is_empty() {
                stats::CLUSTER_STREAM_RESIDENT_SKIPS.fetch_add(1, AtomicOrdering::Relaxed);
                return;
            }
            match self
                .local_shard_file(shard_idx)
                .map(|file| warm_shard_spans(file, &residency.missing_runs))
            {
                Some(Ok(bytes)) => {
                    stats::CLUSTER_STREAM_READS.fetch_add(1, AtomicOrdering::Relaxed);
                    stats::CLUSTER_STREAM_BYTES.fetch_add(bytes, AtomicOrdering::Relaxed);
                }
                Some(Err(e)) => {
                    tracing::warn!(
                        shard_idx,
                        file_off,
                        error = %e,
                        "cluster_index: codes stream warm failed, falling back to mapping"
                    );
                    stats::CLUSTER_STREAM_FALLBACKS.fetch_add(1, AtomicOrdering::Relaxed);
                }
                None => {
                    stats::CLUSTER_STREAM_FALLBACKS.fetch_add(1, AtomicOrdering::Relaxed);
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (
            slice,
            shard_idx,
            file_off,
            record_residency,
            streaming,
            residency_probe,
        );
    }

    /// Warm missing pages of a local mapped slice (used for `node_meta` misses)
    /// without mutating codes-specific streaming counters.
    fn warm_local_slice(&self, slice: &[u8], shard_idx: usize, file_off: usize) {
        #[cfg(unix)]
        {
            if self.local_root.is_none() {
                return;
            }
            let Some(residency) = probe_span_residency(slice, file_off, true) else {
                return;
            };
            if residency.missing_runs.is_empty() {
                return;
            }
            if let Some(file) = self.local_shard_file(shard_idx) {
                let _ = warm_shard_spans(file, &residency.missing_runs);
            }
        }
        #[cfg(not(unix))]
        let _ = (slice, shard_idx, file_off);
    }

    /// Load a cluster's flat codes blob from cache or its local mapped shard,
    /// coalescing concurrent local misses via `moka::sync::Cache::optionally_get_with`.
    fn get_codes(&self, cluster_id: usize) -> Option<Arc<CachedClusterCodes>> {
        self.get_codes_with_options(cluster_id, true, false)
    }

    fn get_codes_with_options(
        &self,
        cluster_id: usize,
        streaming: bool,
        residency_probe: bool,
    ) -> Option<Arc<CachedClusterCodes>> {
        let key = ClusterCacheKey::Codes(cluster_id);
        // Count this lookup too, not only the object-store hydration path.
        // Without it a local mmap table reports zero fills and zero hits while
        // the cache is working, which reads as a bypassed cache rather than as
        // an uninstrumented one. `optionally_get_with` inserts on miss, so a
        // miss that returns Some is a fill and a hit is served from the cache.
        let was_cached = self.cache.contains_key(&key);
        let entry = self.cache.optionally_get_with(key, || {
            let shard_idx = *self.cluster_to_shard.get(&cluster_id)?;
            let shard = self.shards.get(shard_idx)?;
            if shard.container.is_empty() {
                return None;
            }
            let slices = shard.cluster_slices.get(&cluster_id)?;
            let (off, len) = slices.codes?;
            let codes_bytes = shard.container.slice(off..off + len);
            self.ensure_codes_resident(&codes_bytes, shard_idx, off, true, streaming, residency_probe);
            match parse_codes_blob(codes_bytes) {
                Ok(mut parsed) => {
                    if self.local_root.is_some() {
                        parsed.file_origin = Some((shard_idx, off));
                    }
                    Some(CachedClusterEntry::Codes(Arc::new(parsed)))
                }
                Err(e) => {
                    tracing::warn!(cluster_id, shard_idx, error = %e, "cluster_index: codes parse failed");
                    None
                }
            }
        })?;
        if was_cached {
            stats::CLUSTER_CACHE_HITS.fetch_add(1, AtomicOrdering::Relaxed);
            if let CachedClusterEntry::Codes(ref c) = entry
                && let Some((shard_idx, off)) = c.file_origin
            {
                self.ensure_codes_resident(
                    &c.bytes,
                    shard_idx,
                    off,
                    false,
                    streaming,
                    residency_probe,
                );
            }
        } else {
            stats::CLUSTER_CODES_FILLS.fetch_add(1, AtomicOrdering::Relaxed);
        }
        match entry {
            CachedClusterEntry::Codes(c) => Some(c),
            _ => None,
        }
    }

    /// Load a cluster's node metadata from cache or its local mapped shard,
    /// coalescing concurrent misses.
    fn get_node_meta(&self, cluster_id: usize) -> Option<Arc<CachedNodeMeta>> {
        self.get_node_meta_with_options(cluster_id, true)
    }

    fn get_node_meta_with_options(
        &self,
        cluster_id: usize,
        streaming: bool,
    ) -> Option<Arc<CachedNodeMeta>> {
        let key = ClusterCacheKey::NodeMeta(cluster_id);
        let entry = self.cache.optionally_get_with(key, || {
            let shard_idx = *self.cluster_to_shard.get(&cluster_id)?;
            let shard = self.shards.get(shard_idx)?;
            if shard.container.is_empty() {
                return None;
            }
            let slices = shard.cluster_slices.get(&cluster_id)?;
            let meta_bytes = shard
                .container
                .slice(slices.node_meta.0..slices.node_meta.0 + slices.node_meta.1);
            if streaming {
                self.warm_local_slice(&meta_bytes, shard_idx, slices.node_meta.0);
            }
            let raw_len = meta_bytes.len();
            match node_meta_from_parquet(meta_bytes) {
                Ok(entries) => {
                    let weight = (entries
                        .len()
                        .saturating_mul(std::mem::size_of::<NodeMeta>()))
                    .max(raw_len);
                    Some(CachedClusterEntry::NodeMeta(Arc::new(CachedNodeMeta {
                        entries,
                        bytes: weight,
                    })))
                }
                Err(e) => {
                    tracing::warn!(cluster_id, shard_idx, error = %e, "cluster_index: node metadata parse failed");
                    None
                }
            }
        })?;
        match entry {
            CachedClusterEntry::NodeMeta(m) => Some(m),
            _ => None,
        }
    }

    /// Load a cluster's graph and node metadata from its containing shard,
    /// caching the deserialized form with per-key singleflight deduplication.
    fn get_cluster(&self, cluster_id: usize) -> Option<Arc<CachedCluster>> {
        let key = ClusterCacheKey::Graph(cluster_id);
        let entry = self.cache.optionally_get_with(key, || {
            let shard_idx = *self.cluster_to_shard.get(&cluster_id)?;
            let shard = self.shards.get(shard_idx)?;
            // Remote shards carry no container: `hydrate_*` owns fetching their
            // bytes, and reaching here means the cluster was not part of the probe.
            if shard.container.is_empty() {
                return None;
            }
            let slices = shard.cluster_slices.get(&cluster_id)?;
            if slices.graph.1 == 0 {
                return None;
            }
            let graph_bytes = shard
                .container
                .slice(slices.graph.0..slices.graph.0 + slices.graph.1);
            let meta_bytes = shard
                .container
                .slice(slices.node_meta.0..slices.node_meta.0 + slices.node_meta.1);

            let graph = match deserialize_graph(graph_bytes, self.quantizer.as_ref(), self.metric) {
                Ok(graph) => graph,
                Err(e) => {
                    tracing::warn!(cluster_id, shard_idx, error = %e, "cluster_index: graph deserialization failed");
                    return None;
                }
            };
            let node_meta = match node_meta_from_parquet(meta_bytes) {
                Ok(meta) => meta,
                Err(e) => {
                    tracing::warn!(cluster_id, shard_idx, error = %e, "cluster_index: node metadata parse failed");
                    return None;
                }
            };

            Some(CachedClusterEntry::Graph(Arc::new(CachedCluster {
                graph,
                node_meta,
                bytes: slices.graph.1 + slices.node_meta.1,
            })))
        })?;
        match entry {
            CachedClusterEntry::Graph(c) => Some(c),
            _ => None,
        }
    }
}

/// Unique winning cluster IDs present in the top-`k` codes heap, sorted for
/// deterministic shard grouping.
fn unique_winning_clusters(heap: &BinaryHeap<TopKCandidate>) -> Vec<usize> {
    let mut set: HashSet<usize> = HashSet::with_capacity(heap.len());
    for cand in heap.iter() {
        set.insert(cand.cluster_id as usize);
    }
    let mut ids: Vec<usize> = set.into_iter().collect();
    ids.sort_unstable();
    ids
}

// ---------------------------------------------------------------------------
// Build helpers
// ---------------------------------------------------------------------------

/// Segment id convention shared with the query path: basename minus extension.
fn segment_id_of(entry: &ManifestEntry) -> String {
    let name = entry
        .file_path
        .rsplit('/')
        .next()
        .unwrap_or(&entry.file_path);
    let name = name.strip_suffix(".puffin").unwrap_or(name);
    name.strip_suffix(".parquet").unwrap_or(name).to_string()
}

/// Fallback metric for callers that have no configured metric to pass.
///
/// An `IndexAlgorithm` does not carry a metric. This returns L2, which is the
/// per-segment builder's default, and it is only correct for an L2 column.
/// Everything that can read the column's configured metric must pass it to
/// [`ClusterIndex::build_from_table_with_metric`] instead, because a cluster
/// artifact built in the wrong metric routes and scores in the wrong space.
fn metric_for_algo(_algo: &IndexAlgorithm) -> VectorMetric {
    VectorMetric::L2
}

/// Train the quantizer named by `algo` over the sample.
fn train_quantizer(
    algo: &IndexAlgorithm,
    sample: &[Vec<f32>],
    dim: usize,
    metric: VectorMetric,
) -> Result<Option<QuantizerImpl>> {
    use crate::core::index::benoquant::BenoQuantEncoder;
    use crate::core::index::pq::{PqConfig, PqEncoder};
    use crate::core::index::sq::SqEncoder;

    Ok(match algo {
        IndexAlgorithm::HnswTq8 { .. } => Some(QuantizerImpl::BenoQuant(BenoQuantEncoder::train(
            sample, 8, metric,
        )?)),
        IndexAlgorithm::HnswSq8 { .. } => {
            Some(QuantizerImpl::Sq(SqEncoder::train(sample, 8, metric)?))
        }
        IndexAlgorithm::HnswTq4 { calibrate, .. } => {
            let mut encoder = BenoQuantEncoder::train(sample, 4, metric)?;
            if *calibrate {
                encoder.calibrate(sample)?;
            }
            Some(QuantizerImpl::BenoQuant(encoder))
        }
        IndexAlgorithm::HnswPq { compression, .. } => {
            let subspaces = (dim / (*compression).max(1)).max(1);
            Some(QuantizerImpl::Pq(PqEncoder::train(
                sample,
                PqConfig {
                    m: subspaces,
                    k: 256,
                    dim,
                },
            )?))
        }
        _ => None,
    })
}

/// Puffin blob type for the graph payload.
fn blob_type_for(_quantizer: Option<&QuantizerImpl>) -> &'static str {
    PUFFIN_BLOB_VECTOR_HNSW_GRAPH
}

/// Write the centroids and segment-table blobs.
fn write_header_blobs<W: std::io::Write + std::io::Seek>(
    writer: &mut PuffinWriter<W>,
    column: &str,
    centroids: &[Vec<f32>],
    metric: VectorMetric,
    quantizer: Option<&QuantizerImpl>,
    segment_table: &[String],
) -> Result<()> {
    let centroids_bytes = centroids_to_parquet(centroids, metric, quantizer)?;
    // Record the indexed column so readers can scope blobs by column on tables
    // that carry more than one vector index.
    writer.add_blob(
        PUFFIN_BLOB_HNSW_IVF_CENTROIDS.to_string(),
        Vec::new(),
        0,
        1,
        &centroids_bytes,
        HashMap::from([
            ("filename".to_string(), "centroids.parquet".to_string()),
            ("column".to_string(), column.to_string()),
        ]),
    )?;

    let segments_bytes = segments_to_parquet(segment_table)?;
    writer.add_blob(
        PUFFIN_BLOB_VECTOR_CLUSTER_SEGMENTS.to_string(),
        Vec::new(),
        0,
        1,
        &segments_bytes,
        HashMap::from([
            ("filename".to_string(), "segments.parquet".to_string()),
            ("column".to_string(), column.to_string()),
        ]),
    )?;
    Ok(())
}

/// In-memory serialized blobs for a completed cluster graph and node metadata.
/// One cluster's records: (segment index, row id, vector).
type ClusterMembers = Vec<(u32, u32, Vec<f32>)>;

/// One spill bucket's records, grouped by global cluster id.
type GroupedBucket = HashMap<usize, ClusterMembers>;

struct BuiltClusterBlobs {
    cluster_id: usize,
    graph_blob_type: &'static str,
    codes_bytes: Vec<u8>,
    graph_bytes: Vec<u8>,
    meta_bytes: Vec<u8>,
}

/// Construct and serialize one cluster's flat codes, HNSW graph, and node
/// metadata in memory.
///
/// Embarrassingly parallel: takes only immutable references and creates a
/// thread-unique temp dump file before returning the owned byte payloads. When
/// a quantizer is present, every vector is encoded once and shared between the
/// flat `cluster-codes` blob and the HNSW graph build.
fn build_cluster_blobs(
    cluster_id: usize,
    members: &[(u32, u32, Vec<f32>)],
    quantizer: Option<&QuantizerImpl>,
    metric: VectorMetric,
    m: usize,
    ef_construction: usize,
) -> Result<Option<BuiltClusterBlobs>> {
    if members.is_empty() {
        return Ok(None);
    }

    // Order cluster members by `(row_id, segment_idx)` so segments are
    // interleaved deterministically rather than clumped by Pass 2 scan order.
    // Without this, exact quantized-code ties across segments bias a linear
    // codes scan entirely toward whichever segment was streamed first.
    let mut order: Vec<usize> = (0..members.len()).collect();
    order.sort_unstable_by_key(|&i| (members[i].1, members[i].0));

    let vectors: Vec<Vec<f32>> = order.iter().map(|&i| members[i].2.clone()).collect();
    let (codes_bytes, graph_bytes) = if let Some(q) = quantizer {
        let encoded: Vec<Vec<u8>> = vectors.iter().map(|v| q.encode(v)).collect();
        let codes_bytes = encode_codes_blob(&encoded)?;
        let graph_bytes = if m == 0 {
            Vec::new()
        } else {
            let graph = build_graph_from_encoded(&encoded, q, m, ef_construction);
            let tmp_base = std::env::temp_dir().join(format!(
                "bdb-cluster-graph-{}-{}",
                uuid::Uuid::new_v4(),
                cluster_id
            ));
            let tmp_str = tmp_base.to_string_lossy().to_string();
            graph
                .file_dump(&tmp_str)
                .map_err(|e| anyhow::anyhow!("cluster {cluster_id}: HNSW dump failed: {e}"))?;
            let graph_path = format!("{tmp_str}.hnsw.graph");
            let bytes = std::fs::read(&graph_path)
                .with_context(|| format!("reading dumped graph {graph_path}"))?;
            let _ = std::fs::remove_file(&graph_path);
            bytes
        };
        (codes_bytes, graph_bytes)
    } else {
        let codes_bytes = encode_f32_codes_blob(&vectors)?;
        let graph_bytes = if m == 0 {
            Vec::new()
        } else {
            let graph = build_graph(&vectors, None, metric, m, ef_construction);
            let tmp_base = std::env::temp_dir().join(format!(
                "bdb-cluster-graph-{}-{}",
                uuid::Uuid::new_v4(),
                cluster_id
            ));
            let tmp_str = tmp_base.to_string_lossy().to_string();
            graph
                .file_dump(&tmp_str)
                .map_err(|e| anyhow::anyhow!("cluster {cluster_id}: HNSW dump failed: {e}"))?;
            let graph_path = format!("{tmp_str}.hnsw.graph");
            let bytes = std::fs::read(&graph_path)
                .with_context(|| format!("reading dumped graph {graph_path}"))?;
            let _ = std::fs::remove_file(&graph_path);
            bytes
        };
        (codes_bytes, graph_bytes)
    };

    let node_meta: Vec<NodeMeta> = order
        .iter()
        .map(|&i| NodeMeta {
            segment_idx: members[i].0,
            row_id: members[i].1,
        })
        .collect();
    let meta_bytes = node_meta_to_parquet(&node_meta)?;

    Ok(Some(BuiltClusterBlobs {
        cluster_id,
        graph_blob_type: blob_type_for(quantizer),
        codes_bytes,
        graph_bytes,
        meta_bytes,
    }))
}

/// Write a shard's pre-built clusters in codes-first layout:
/// `[all codes blobs] [all node_meta blobs] [all HNSW graph blobs]`.
fn write_shard_blobs_codes_first<W: std::io::Write + std::io::Seek>(
    writer: &mut PuffinWriter<W>,
    clusters: &[BuiltClusterBlobs],
) -> Result<()> {
    for blobs in clusters {
        let codes_props = HashMap::from([
            ("cluster_id".to_string(), blobs.cluster_id.to_string()),
            (
                "filename".to_string(),
                format!("cluster_{}.codes", blobs.cluster_id),
            ),
        ]);
        writer.add_blob(
            PUFFIN_BLOB_VECTOR_CLUSTER_CODES.to_string(),
            Vec::new(),
            0,
            1,
            &blobs.codes_bytes,
            codes_props,
        )?;
    }
    for blobs in clusters {
        let meta_props = HashMap::from([
            ("cluster_id".to_string(), blobs.cluster_id.to_string()),
            (
                "filename".to_string(),
                format!("cluster_{}.node_meta.parquet", blobs.cluster_id),
            ),
        ]);
        writer.add_blob(
            PUFFIN_BLOB_VECTOR_CLUSTER_NODE_META.to_string(),
            Vec::new(),
            0,
            1,
            &blobs.meta_bytes,
            meta_props,
        )?;
    }
    for blobs in clusters {
        if blobs.graph_bytes.is_empty() {
            continue;
        }
        let cluster_props = HashMap::from([
            ("cluster_id".to_string(), blobs.cluster_id.to_string()),
            (
                "filename".to_string(),
                format!("cluster_{}.hnsw.graph", blobs.cluster_id),
            ),
        ]);
        writer.add_blob(
            blobs.graph_blob_type.to_string(),
            Vec::new(),
            0,
            1,
            &blobs.graph_bytes,
            cluster_props,
        )?;
    }
    Ok(())
}

/// Build an HNSW graph from already-quantized byte codes (avoids encoding twice).
fn build_graph_from_encoded(
    encoded: &[Vec<u8>],
    quantizer: &QuantizerImpl,
    m: usize,
    ef_construction: usize,
) -> HnswGraph {
    let max_layers = 16;
    let mut hnsw = match quantizer {
        QuantizerImpl::BenoQuant(tq) => {
            if tq.bits() == 4 {
                HnswGraph::TurboQuant4(Hnsw::new(
                    m,
                    encoded.len(),
                    max_layers,
                    ef_construction,
                    crate::core::index::distance::DistL2u4::from_encoder(tq),
                ))
            } else {
                HnswGraph::TurboQuant8(Hnsw::new(
                    m,
                    encoded.len(),
                    max_layers,
                    ef_construction,
                    crate::core::index::distance::DistL2u8::from_encoder(tq),
                ))
            }
        }
        QuantizerImpl::Sq(q) => HnswGraph::Sq8(Hnsw::new(
            m,
            encoded.len(),
            max_layers,
            ef_construction,
            crate::core::index::sq::DistSq8 {
                encoder: Arc::new(q.clone()),
            },
        )),
        QuantizerImpl::Pq(pq) => {
            let dist = crate::core::index::pq::DistPqSdc {
                pq: Arc::new(pq.clone()),
            };
            HnswGraph::Pq(Hnsw::new(
                m,
                encoded.len(),
                max_layers,
                ef_construction,
                dist,
            ))
        }
    };

    hnsw.set_extend_candidates(true);
    hnsw.set_keeping_pruned(true);
    for (local_id, code) in encoded.iter().enumerate() {
        hnsw.insert((VectorValue::Binary(code.clone()), local_id));
    }
    hnsw
}

/// Build an HNSW graph over one cluster's vectors.
fn build_graph(
    vectors: &[Vec<f32>],
    quantizer: Option<&QuantizerImpl>,
    metric: VectorMetric,
    m: usize,
    ef_construction: usize,
) -> HnswGraph {
    let max_layers = 16;
    let mut hnsw = if let Some(q) = quantizer {
        match q {
            QuantizerImpl::BenoQuant(tq) => {
                if tq.bits() == 4 {
                    HnswGraph::TurboQuant4(Hnsw::new(
                        m,
                        vectors.len(),
                        max_layers,
                        ef_construction,
                        crate::core::index::distance::DistL2u4::from_encoder(tq),
                    ))
                } else {
                    HnswGraph::TurboQuant8(Hnsw::new(
                        m,
                        vectors.len(),
                        max_layers,
                        ef_construction,
                        crate::core::index::distance::DistL2u8::from_encoder(tq),
                    ))
                }
            }
            QuantizerImpl::Sq(q) => HnswGraph::Sq8(Hnsw::new(
                m,
                vectors.len(),
                max_layers,
                ef_construction,
                crate::core::index::sq::DistSq8 {
                    encoder: Arc::new(q.clone()),
                },
            )),
            QuantizerImpl::Pq(pq) => {
                let dist = crate::core::index::pq::DistPqSdc {
                    pq: Arc::new(pq.clone()),
                };
                HnswGraph::Pq(Hnsw::new(
                    m,
                    vectors.len(),
                    max_layers,
                    ef_construction,
                    dist,
                ))
            }
        }
    } else {
        match metric {
            VectorMetric::L2 => HnswGraph::L2(Hnsw::new(
                m,
                vectors.len(),
                max_layers,
                ef_construction,
                DistL2,
            )),
            VectorMetric::Cosine => HnswGraph::Cosine(Hnsw::new(
                m,
                vectors.len(),
                max_layers,
                ef_construction,
                DistCosine,
            )),
            VectorMetric::InnerProduct => HnswGraph::Dot(Hnsw::new(
                m,
                vectors.len(),
                max_layers,
                ef_construction,
                DistDot::norm(),
            )),
            VectorMetric::L1 => HnswGraph::L1(Hnsw::new(
                m,
                vectors.len(),
                max_layers,
                ef_construction,
                DistL1,
            )),
            VectorMetric::Hamming => HnswGraph::Hamming(Hnsw::new(
                m,
                vectors.len(),
                max_layers,
                ef_construction,
                DistHamming,
            )),
            VectorMetric::Jaccard => HnswGraph::Jaccard(Hnsw::new(
                m,
                vectors.len(),
                max_layers,
                ef_construction,
                DistJaccard,
            )),
        }
    };

    hnsw.set_extend_candidates(true);
    hnsw.set_keeping_pruned(true);
    for (local_id, v) in vectors.iter().enumerate() {
        if let Some(q) = quantizer {
            hnsw.insert((VectorValue::Binary(q.encode(v)), local_id));
        } else {
            hnsw.insert((VectorValue::Float32(v.clone()), local_id));
        }
    }
    hnsw
}

/// Deserialize a graph payload, choosing the node type from the quantizer.
fn deserialize_graph(
    bytes: Bytes,
    quantizer: Option<&QuantizerImpl>,
    metric: VectorMetric,
) -> Result<HnswGraph> {
    use crate::core::index::hnsw_rs::arrow_hnsw::ArrowHnsw;

    let graph = if let Some(q) = quantizer {
        match q {
            QuantizerImpl::BenoQuant(tq) => {
                if tq.bits() == 4 {
                    HnswGraph::TurboQuant4Arrow(
                        ArrowHnsw::load_from_bytes_owned(
                            bytes,
                            crate::core::index::distance::DistL2u4::from_encoder(tq),
                        )
                        .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
                    )
                } else {
                    HnswGraph::TurboQuant8Arrow(
                        ArrowHnsw::load_from_bytes_owned(
                            bytes,
                            crate::core::index::distance::DistL2u8::from_encoder(tq),
                        )
                        .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
                    )
                }
            }
            QuantizerImpl::Sq(q) => HnswGraph::Sq8Arrow(
                ArrowHnsw::load_from_bytes_owned(
                    bytes,
                    crate::core::index::sq::DistSq8 {
                        encoder: Arc::new(q.clone()),
                    },
                )
                .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
            ),
            QuantizerImpl::Pq(pq) => {
                let dist = crate::core::index::pq::DistPqSdc {
                    pq: Arc::new(pq.clone()),
                };
                HnswGraph::PqArrow(
                    ArrowHnsw::load_from_bytes_owned(bytes, dist)
                        .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
                )
            }
        }
    } else {
        match metric {
            VectorMetric::L2 => HnswGraph::L2Arrow(
                ArrowHnsw::load_from_bytes_owned(bytes, DistL2)
                    .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
            ),
            VectorMetric::Cosine => HnswGraph::CosineArrow(
                ArrowHnsw::load_from_bytes_owned(bytes, DistCosine)
                    .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
            ),
            VectorMetric::InnerProduct => HnswGraph::DotArrow(
                ArrowHnsw::load_from_bytes_owned(bytes, DistDot::norm())
                    .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
            ),
            VectorMetric::L1 => HnswGraph::L1Arrow(
                ArrowHnsw::load_from_bytes_owned(bytes, DistL1)
                    .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
            ),
            VectorMetric::Hamming => HnswGraph::HammingArrow(
                ArrowHnsw::load_from_bytes_owned(bytes, DistHamming)
                    .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
            ),
            VectorMetric::Jaccard => HnswGraph::JaccardArrow(
                ArrowHnsw::load_from_bytes_owned(bytes, DistJaccard)
                    .map_err(|e| anyhow::anyhow!("HNSW load failed: {e}"))?,
            ),
        }
    };
    Ok(graph)
}

// ---------------------------------------------------------------------------
// Bucket I/O
// ---------------------------------------------------------------------------

/// Append one `[cluster u32][segment u32][row u32][f32 * dim]` record.
fn write_record(
    file: &mut std::fs::File,
    cluster_id: u32,
    segment_idx: u32,
    row_id: u32,
    vector: &[f32],
) -> Result<()> {
    use std::io::Write;
    file.write_all(&cluster_id.to_le_bytes())?;
    file.write_all(&segment_idx.to_le_bytes())?;
    file.write_all(&row_id.to_le_bytes())?;
    let mut buf = Vec::with_capacity(vector.len() * 4);
    for v in vector {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    file.write_all(&buf)?;
    Ok(())
}

/// Group a bucket's records by cluster id.
fn group_bucket(bytes: &[u8], dim: usize) -> Result<HashMap<usize, Vec<(u32, u32, Vec<f32>)>>> {
    let header = 12usize;
    let record = header + dim * 4;
    if record == 0 || !bytes.len().is_multiple_of(record) {
        anyhow::bail!(
            "cluster build bucket is not a whole number of {record}-byte records ({} bytes)",
            bytes.len()
        );
    }
    let mut grouped: HashMap<usize, Vec<(u32, u32, Vec<f32>)>> = HashMap::new();
    for chunk in bytes.chunks_exact(record) {
        let cluster_id = u32::from_le_bytes(chunk[0..4].try_into().unwrap_or([0; 4])) as usize;
        let segment_idx = u32::from_le_bytes(chunk[4..8].try_into().unwrap_or([0; 4]));
        let row_id = u32::from_le_bytes(chunk[8..12].try_into().unwrap_or([0; 4]));
        let mut vector = Vec::with_capacity(dim);
        for i in 0..dim {
            let start = header + i * 4;
            let v = f32::from_le_bytes(chunk[start..start + 4].try_into().unwrap_or([0; 4]));
            vector.push(v);
        }
        grouped
            .entry(cluster_id)
            .or_default()
            .push((segment_idx, row_id, vector));
    }
    Ok(grouped)
}

// ---------------------------------------------------------------------------
// Parquet helpers
// ---------------------------------------------------------------------------

/// Stream a Parquet file's vector column in batches.
///
/// Normalize a manifest `file_path` (either store-relative or a full `file://` /
/// `s3://bucket/...` URI from an external Iceberg manifest) to an
/// [`object_store::path::Path`] relative to the target `ObjectStore` root.
fn object_store_path_for(path: &str) -> object_store::path::Path {
    if path.contains("://")
        && let Ok(url) = url::Url::parse(path)
    {
        return object_store::path::Path::from(url.path().trim_start_matches('/'));
    }
    object_store::path::Path::from(path)
}

/// `on_batch(row_offset, vectors)` is called once per record batch, so the
/// caller never materializes a whole segment.
async fn stream_vector_batches<F>(
    store: &Arc<dyn ObjectStore>,
    path: &str,
    column: &str,
    on_batch: &mut F,
) -> Result<()>
where
    F: FnMut(usize, &[Vec<f32>]) -> Result<()>,
{
    let object_path = object_store_path_for(path);
    let reader = ObjectStoreReader::new(store.clone(), object_path);
    let builder = ParquetRecordBatchStreamBuilder::new(reader)
        .await
        .with_context(|| format!("opening Parquet file '{path}'"))?;

    let col_idx = builder
        .schema()
        .fields()
        .iter()
        .position(|f| f.name() == column)
        .ok_or_else(|| anyhow::anyhow!("column '{column}' not found in '{path}'"))?;

    let mask = ProjectionMask::roots(builder.parquet_schema(), [col_idx]);
    let mut stream = builder
        .with_projection(mask)
        .build()
        .with_context(|| format!("building Parquet stream for '{path}'"))?;

    let mut row_offset = 0usize;
    while let Some(batch) = stream.next().await {
        let batch = batch.with_context(|| format!("reading batch from '{path}'"))?;
        if batch.num_rows() == 0 {
            continue;
        }
        let col = batch.column(0).clone();
        let vectors = extract_vectors(&col)?;
        on_batch(row_offset, &vectors)?;
        row_offset += batch.num_rows();
    }
    Ok(())
}

/// Extract `Vec<Vec<f32>>` from a FixedSizeList or List column.
fn extract_vectors(col: &ArrayRef) -> Result<Vec<Vec<f32>>> {
    match col.data_type() {
        DataType::FixedSizeList(_, _) => {
            let list = col
                .as_any()
                .downcast_ref::<arrow::array::FixedSizeListArray>()
                .context("invalid cast to FixedSizeListArray")?;
            Ok((0..list.len())
                .map(|i| values_to_f32(&list.value(i)))
                .collect())
        }
        DataType::List(_) => {
            let list = col
                .as_any()
                .downcast_ref::<arrow::array::ListArray>()
                .context("invalid cast to ListArray")?;
            Ok((0..list.len())
                .map(|i| values_to_f32(&list.value(i)))
                .collect())
        }
        other => anyhow::bail!("expected a vector column, found {other:?}"),
    }
}

fn values_to_f32(item: &ArrayRef) -> Vec<f32> {
    if let Some(floats) = item.as_any().downcast_ref::<arrow::array::Float32Array>() {
        floats.values().to_vec()
    } else if let Some(doubles) = item.as_any().downcast_ref::<arrow::array::Float64Array>() {
        doubles.values().iter().map(|&d| d as f32).collect()
    } else {
        vec![0.0; item.len()]
    }
}

fn centroids_to_parquet(
    centroids: &[Vec<f32>],
    metric: VectorMetric,
    quantizer: Option<&QuantizerImpl>,
) -> Result<Vec<u8>> {
    let mut builder = ListBuilder::new(Float32Builder::new());
    for centroid in centroids {
        for &v in centroid {
            builder.values().append_value(v);
        }
        builder.append(true);
    }
    let array = Arc::new(builder.finish());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "centroid",
        DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![array])?;

    let props = WriterProperties::builder()
        .set_key_value_metadata(Some(vec![
            parquet::file::metadata::KeyValue {
                key: "vector_metric".to_string(),
                value: Some(metric.as_str().to_string()),
            },
            parquet::file::metadata::KeyValue {
                key: "quantizer_config".to_string(),
                value: quantizer.and_then(|q| serde_json::to_string(q).ok()),
            },
        ]))
        .build();
    write_parquet_in_memory(schema, &batch, props)
}

fn segments_to_parquet(segment_table: &[String]) -> Result<Vec<u8>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("segment_idx", DataType::UInt32, false),
        Field::new("segment_id", DataType::Utf8, false),
    ]));
    let idx = UInt32Array::from((0..segment_table.len() as u32).collect::<Vec<_>>());
    let ids = StringArray::from(segment_table.to_vec());
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(idx), Arc::new(ids)])?;
    write_parquet_in_memory(schema, &batch, WriterProperties::builder().build())
}

fn node_meta_to_parquet(meta: &[NodeMeta]) -> Result<Vec<u8>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("segment_idx", DataType::UInt32, false),
        Field::new("row_id", DataType::UInt32, false),
    ]));
    let seg = UInt32Array::from(meta.iter().map(|m| m.segment_idx).collect::<Vec<_>>());
    let row = UInt32Array::from(meta.iter().map(|m| m.row_id).collect::<Vec<_>>());
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(seg), Arc::new(row)])?;
    write_parquet_in_memory(schema, &batch, WriterProperties::builder().build())
}

fn write_parquet_in_memory(
    schema: Arc<Schema>,
    batch: &RecordBatch,
    props: WriterProperties,
) -> Result<Vec<u8>> {
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props))?;
        writer.write(batch)?;
        writer.close()?;
    }
    Ok(buf)
}

fn node_meta_from_parquet(bytes: Bytes) -> Result<Vec<NodeMeta>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    let reader = builder.build()?;
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch?;
        let seg = batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .context("node_meta: segment_idx is not UInt32")?;
        let row = batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .context("node_meta: row_id is not UInt32")?;
        for i in 0..batch.num_rows() {
            out.push(NodeMeta {
                segment_idx: seg.value(i),
                row_id: row.value(i),
            });
        }
    }
    Ok(out)
}

/// Byte range of the first blob of `blob_type`, from a footer that was read
/// without materialising the container.
fn blob_range_in_footer(
    footer: &crate::core::puffin::PuffinFooter,
    blob_type: &str,
) -> Option<(u64, u64)> {
    footer
        .blobs
        .iter()
        .find(|b| b.r#type == blob_type)
        .and_then(|b| {
            let offset = u64::try_from(b.offset).ok()?;
            let length = u64::try_from(b.length).ok()?;
            Some((offset, length))
        })
}

fn read_centroids_blob(
    container: &Bytes,
) -> Result<(Vec<Vec<f32>>, VectorMetric, Option<QuantizerImpl>)> {
    let (offset, length) = find_blob(container, PUFFIN_BLOB_HNSW_IVF_CENTROIDS)?
        .ok_or_else(|| anyhow::anyhow!("cluster index container has no centroids blob"))?;
    read_centroids_from_bytes(container.slice(offset..offset + length))
}

/// Parse the centroids blob from its own bytes, which a remote reader gets with
/// a ranged GET instead of holding the shard.
fn read_centroids_from_bytes(
    bytes: Bytes,
) -> Result<(Vec<Vec<f32>>, VectorMetric, Option<QuantizerImpl>)> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())?;
    let reader = builder.build()?;
    let mut centroids = Vec::new();
    for batch in reader {
        let batch = batch?;
        if batch.num_columns() == 0 {
            continue;
        }
        centroids.extend(extract_vectors(&batch.column(0).clone())?);
    }

    let mut metric = VectorMetric::L2;
    let mut quantizer = None;
    let file_reader = parquet::file::reader::SerializedFileReader::new(bytes)?;
    if let Some(kv) = file_reader.metadata().file_metadata().key_value_metadata() {
        for entry in kv {
            match entry.key.as_str() {
                "vector_metric" => {
                    if let Some(v) = &entry.value {
                        metric = v.parse::<VectorMetric>().unwrap_or(VectorMetric::L2);
                    }
                }
                "quantizer_config" => {
                    if let Some(v) = &entry.value
                        && let Ok(mut q) = serde_json::from_str::<QuantizerImpl>(v)
                    {
                        if let QuantizerImpl::Pq(ref mut pq) = q {
                            pq.init_lut();
                        }
                        quantizer = Some(q);
                    }
                }
                _ => {}
            }
        }
    }
    Ok((centroids, metric, quantizer))
}

fn read_segments_blob(container: &Bytes) -> Result<Vec<String>> {
    let (offset, length) = find_blob(container, PUFFIN_BLOB_VECTOR_CLUSTER_SEGMENTS)?
        .ok_or_else(|| anyhow::anyhow!("cluster index container has no segments blob"))?;
    read_segments_from_bytes(container.slice(offset..offset + length))
}

/// Parse the segment table from its own bytes.
fn read_segments_from_bytes(bytes: Bytes) -> Result<Vec<String>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    let reader = builder.build()?;
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch?;
        let ids = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .context("segments: segment_id is not Utf8")?;
        for i in 0..batch.num_rows() {
            out.push(ids.value(i).to_string());
        }
    }
    Ok(out)
}

/// Find a blob's `(offset, length)` by type.
/// Run a byte decoder, turning a panic into an `Err`.
///
/// The Puffin readers index into raw bytes, so a truncated or corrupt artifact
/// can panic instead of returning an error. Every entry point that parses an
/// artifact from storage runs its decoding through here, so a corrupt index
/// degrades to "unavailable" and the read path falls back to an exact Parquet
/// scan rather than aborting the query. `AssertUnwindSafe` is deliberate: these
/// closures only borrow immutable bytes, and the alternative is an aborted
/// process.
fn decode_or_err<T>(what: &str, decode: impl FnOnce() -> Result<T>) -> Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode)) {
        Ok(result) => result,
        Err(_) => anyhow::bail!(
            "{what} is corrupt (decoder panicked); treating the index as unavailable \
             so the query can fall back to an exact scan"
        ),
    }
}

fn find_blob(container: &Bytes, blob_type: &str) -> Result<Option<(usize, usize)>> {
    let reader = PuffinReader::new(Cursor::new(container.as_ref()))?;
    for blob in reader.footer().blobs.iter() {
        if blob.r#type == blob_type {
            let offset = usize::try_from(blob.offset)
                .map_err(|_| anyhow::anyhow!("negative blob offset"))?;
            let length = usize::try_from(blob.length)
                .map_err(|_| anyhow::anyhow!("negative blob length"))?;
            if offset
                .checked_add(length)
                .is_none_or(|end| end > container.len())
            {
                anyhow::bail!("blob '{blob_type}' exceeds container size");
            }
            return Ok(Some((offset, length)));
        }
    }
    Ok(None)
}

/// Pair each cluster's graph blob with its node-metadata blob.
fn cluster_slices_from_container(container: &Bytes) -> Result<HashMap<usize, ClusterSlices>> {
    let reader = PuffinReader::new(Cursor::new(container.as_ref()))?;
    cluster_slices_from_footer(reader.footer(), container.len())
}

/// Cluster byte ranges from a footer alone.
///
/// `object_len` is the size of the container the offsets are relative to. For a
/// local shard that is the mapped length; for a remote one it comes from `head`,
/// so a footer read with a ranged GET can still validate its offsets without the
/// container being resident.
fn cluster_slices_from_footer(
    footer: &crate::core::puffin::PuffinFooter,
    object_len: usize,
) -> Result<HashMap<usize, ClusterSlices>> {
    let mut graphs: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut metas: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut codes: HashMap<usize, (usize, usize)> = HashMap::new();

    for blob in footer.blobs.iter() {
        let Some(cluster_id) = blob
            .properties
            .get("cluster_id")
            .and_then(|v| v.parse::<usize>().ok())
        else {
            continue;
        };
        let offset =
            usize::try_from(blob.offset).map_err(|_| anyhow::anyhow!("negative blob offset"))?;
        let length =
            usize::try_from(blob.length).map_err(|_| anyhow::anyhow!("negative blob length"))?;
        if offset
            .checked_add(length)
            .is_none_or(|end| end > object_len)
        {
            anyhow::bail!("cluster {cluster_id} blob exceeds container size");
        }
        if blob.r#type == PUFFIN_BLOB_VECTOR_CLUSTER_NODE_META {
            metas.insert(cluster_id, (offset, length));
        } else if blob.r#type == PUFFIN_BLOB_VECTOR_HNSW_GRAPH {
            graphs.insert(cluster_id, (offset, length));
        } else if blob.r#type == PUFFIN_BLOB_VECTOR_CLUSTER_CODES {
            codes.insert(cluster_id, (offset, length));
        }
    }

    let mut out = HashMap::new();
    for (cluster_id, node_meta) in metas {
        let graph = graphs.get(&cluster_id).copied();
        let code = codes.get(&cluster_id).copied();
        // Accept both legacy graph-only clusters and codes-only clusters (no HNSW graph blob).
        if graph.is_some() || code.is_some() {
            out.insert(
                cluster_id,
                ClusterSlices {
                    graph: graph.unwrap_or((0, 0)),
                    node_meta,
                    codes: code,
                },
            );
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// Distance under the artifact's metric, "smaller is closer".
fn metric_distance(metric: VectorMetric, q: &[f32], c: &[f32]) -> f32 {
    use crate::core::index::distance;
    match metric {
        VectorMetric::L2 => distance::l2_distance(q, c),
        VectorMetric::Cosine => distance::cosine_distance(q, c),
        VectorMetric::InnerProduct => -distance::dot_product(q, c),
        VectorMetric::L1 => distance::l1_distance(q, c),
        VectorMetric::Hamming => distance::hamming_distance(q, c),
        VectorMetric::Jaccard => distance::jaccard_distance(q, c),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::core::index::residency::os_page_size;

    #[test]
    fn coalesce_spans_merges_adjacent_ranges() {
        // A cluster's graph immediately followed by its node metadata.
        assert_eq!(
            coalesce_spans(vec![(0, 100), (100, 100)], 0),
            vec![(0, 200)]
        );
    }

    #[test]
    fn coalesce_spans_merges_overlaps() {
        assert_eq!(coalesce_spans(vec![(0, 100), (50, 100)], 0), vec![(0, 150)]);
    }

    #[test]
    fn coalesce_spans_respects_the_gap() {
        // 50 bytes of slack with a 100 byte allowance merges; 150 does not.
        assert_eq!(
            coalesce_spans(vec![(0, 100), (150, 100)], 100),
            vec![(0, 250)]
        );
        assert_eq!(
            coalesce_spans(vec![(0, 100), (250, 100)], 100),
            vec![(0, 100), (250, 100)]
        );
    }

    #[test]
    fn coalesce_spans_orders_and_drops_empty_ranges() {
        // Gap 0 keeps the two distant ranges apart while the zero-length range
        // disappears: it covers nothing and must not become a span at offset 30.
        assert_eq!(
            coalesce_spans(vec![(250, 100), (0, 10), (30, 0)], 0),
            vec![(0, 10), (250, 100)]
        );
        assert!(coalesce_spans(vec![(0, 0), (5, 0)], 0).is_empty());
    }

    #[test]
    fn coalesce_spans_collapses_a_probe_that_lands_in_one_shard() {
        // Two clusters in one shard, each contributing a graph and metadata blob
        // a few KiB apart: the whole probe becomes one advisory read.
        let spans = vec![
            (0, 2_000_000),
            (2_000_000, 8_192),
            (2_100_000, 2_000_000),
            (4_100_000, 8_192),
        ];
        assert_eq!(
            coalesce_spans(spans, PREFETCH_MERGE_GAP),
            vec![(0, 4_108_192)]
        );
    }

    #[test]
    fn cluster_cache_budget_is_bytes_not_entries() {
        // The regression this guards: a fixed entry cap of 64 against 40,100
        // clusters. Any non-trivial budget has to be far larger than an entry
        // count, and a byte weighed entry has to be at least 1 KiB.
        assert!(cluster_cache_budget_kib() >= 1024);
    }

    #[test]
    fn cache_entry_is_weighed_by_fetched_bytes() {
        // The regression this guards: weighing the decoded graph instead of the
        // fetched blobs. On the measured arm a cluster's two blobs are ~900 KiB,
        // while Arrow's `get_array_memory_size` reported ~6.8 MiB for the same
        // graph, so the budget admitted a fifth of the clusters it could hold.
        let vectors: Vec<Vec<f32>> = blob(16, 8, 0.0).into_iter().map(|(_, _, v)| v).collect();
        let graph = build_graph(&vectors, None, VectorMetric::L2, 8, 32);
        let entry = Arc::new(CachedCluster {
            graph,
            node_meta: Vec::new(),
            bytes: 900 * 1024,
        });
        assert_eq!(cache_entry_kib(&CachedClusterEntry::Graph(entry)), 900);
        let codes = Arc::new(CachedClusterCodes {
            bytes: Bytes::from(vec![0u8; 128 * 1024]),
            num_vectors: 1000,
            code_len: 128,
            file_origin: None,
        });
        assert_eq!(cache_entry_kib(&CachedClusterEntry::Codes(codes)), 128);
    }

    #[test]
    fn descriptor_names_every_shard_with_its_range() {
        // The descriptor is what a remote open reads instead of every footer, so
        // both of its forms have to survive the round trip: the range form for a
        // new artifact, and the bare path list for one written before it existed.
        let descriptors = vec![
            ShardDescriptor {
                path: "idx_shard_0000.puffin".to_string(),
                cluster_start: 0,
                cluster_end: 40,
                bytes: 1024,
            },
            ShardDescriptor {
                path: "idx_shard_0001.puffin".to_string(),
                cluster_start: 41,
                cluster_end: 77,
                bytes: 2048,
            },
        ];
        let encoded = serde_json::to_vec(&descriptors).unwrap();
        let paths = shard_paths_from_descriptor(&encoded).unwrap();
        assert_eq!(
            paths,
            vec![
                "idx_shard_0000.puffin".to_string(),
                "idx_shard_0001.puffin".to_string()
            ]
        );

        let legacy = serde_json::to_vec(&paths).unwrap();
        assert_eq!(shard_paths_from_descriptor(&legacy).unwrap(), paths);
        assert!(shard_paths_from_descriptor(b"not json").is_none());
    }

    #[test]
    fn an_unresolved_shard_still_routes_its_clusters() {
        // A remote open leaves shards 1..N without slice maps, so the declared
        // range is the only routing table. Without this expansion those clusters
        // would resolve to no shard and the probes that hit them would be dropped.
        let resolved = HashMap::from([(
            0usize,
            ClusterSlices {
                graph: (0, 4),
                node_meta: (4, 8),
                codes: None,
            },
        )]);
        let shards = vec![
            ClusterShard {
                shard_idx: 0,
                file_path: Some("shard_0.puffin".to_string()),
                cluster_range: (0, 0),
                container: Bytes::new(),
                cluster_slices: resolved,
            },
            ClusterShard {
                shard_idx: 1,
                file_path: Some("shard_1.puffin".to_string()),
                cluster_range: (1, 3),
                container: Bytes::new(),
                cluster_slices: HashMap::new(),
            },
        ];
        let index = ClusterIndex::from_shards(
            shards,
            "embedding".to_string(),
            8,
            VectorMetric::L2,
            vec![vec![0.0; 8]; 4],
            None,
            segments(),
            1,
            0,
        )
        .unwrap();
        assert_eq!(index.cluster_to_shard.get(&0), Some(&0));
        for cid in 1..=3 {
            assert_eq!(
                index.cluster_to_shard.get(&cid),
                Some(&1),
                "cluster {cid} must route to the shard whose range declares it"
            );
        }
    }

    fn blob(n: usize, dim: usize, offset: f32) -> Vec<(u32, u32, Vec<f32>)> {
        (0..n)
            .map(|i| {
                let v: Vec<f32> = (0..dim)
                    .map(|d| offset + (i as f32) * 0.01 + (d as f32) * 0.001)
                    .collect();
                ((i % 3) as u32, i as u32, v)
            })
            .collect()
    }

    fn segments() -> Vec<String> {
        vec![
            "seg_0".to_string(),
            "seg_1".to_string(),
            "seg_2".to_string(),
        ]
    }

    #[test]
    fn build_and_search_round_trip() {
        let records = blob(300, 8, 0.0);
        let index = ClusterIndex::build_from_records(
            records,
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw().with_complexity(16).with_quality(200),
            8,
            16,
            100,
        )
        .unwrap();

        assert_eq!(index.cluster_count(), 8);
        assert_eq!(index.dim, 8);
        assert_eq!(index.segment_count(), 3);

        let query = vec![0.0; 8];
        let results = index.search(&query, 5, 4, Some(64)).unwrap();
        assert!(!results.is_empty(), "search returned no results");
        assert!(results.len() <= 5);
        // Scores must be ascending (distance).
        for pair in results.windows(2) {
            assert!(pair[0].score <= pair[1].score + 1e-6);
        }
        // Every hit must resolve to a real segment.
        for r in &results {
            assert!(index.segment_table.contains(&r.segment_id));
        }
    }

    #[test]
    fn search_rejects_wrong_dimension() {
        let index = ClusterIndex::build_from_records(
            blob(50, 4, 0.0),
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw().with_complexity(16).with_quality(100),
            4,
            8,
            50,
        )
        .unwrap();
        assert!(index.search(&[0.0; 3], 5, 2, None).unwrap().is_empty());
        assert!(index.search(&[0.0; 4], 0, 2, None).unwrap().is_empty());
    }

    #[test]
    fn node_meta_parquet_round_trip() {
        let meta = vec![
            NodeMeta {
                segment_idx: 0,
                row_id: 7,
            },
            NodeMeta {
                segment_idx: 2,
                row_id: 42,
            },
        ];
        let bytes = node_meta_to_parquet(&meta).unwrap();
        let decoded = node_meta_from_parquet(Bytes::from(bytes)).unwrap();
        assert_eq!(decoded, meta);
    }

    #[test]
    fn segments_parquet_round_trip() {
        let segs = segments();
        let bytes = segments_to_parquet(&segs).unwrap();
        let container = wrap_blob(PUFFIN_BLOB_VECTOR_CLUSTER_SEGMENTS, &bytes);
        assert_eq!(read_segments_blob(&container).unwrap(), segs);
    }

    #[test]
    fn bucket_grouping_preserves_records() {
        let dim = 3;
        let mut buf = Vec::new();
        let mut file = tempfile::tempfile().unwrap();
        write_record(&mut file, 5, 1, 9, &[1.0, 2.0, 3.0]).unwrap();
        write_record(&mut file, 5, 2, 10, &[4.0, 5.0, 6.0]).unwrap();
        write_record(&mut file, 7, 0, 1, &[7.0, 8.0, 9.0]).unwrap();
        use std::io::{Read, Seek, SeekFrom};
        file.seek(SeekFrom::Start(0)).unwrap();
        file.read_to_end(&mut buf).unwrap();

        let grouped = group_bucket(&buf, dim).unwrap();
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[&5].len(), 2);
        assert_eq!(grouped[&5][0], (1, 9, vec![1.0, 2.0, 3.0]));
        assert_eq!(grouped[&7][0], (0, 1, vec![7.0, 8.0, 9.0]));
    }

    #[test]
    fn table_index_file_covers_segments() {
        let index = ClusterIndex::build_from_records(
            blob(30, 4, 0.0),
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw().with_complexity(16).with_quality(50),
            4,
            8,
            50,
        )
        .unwrap();
        let file = index.to_table_index_file("idx/cluster.puffin", 7, "cluster_hnsw");
        assert_eq!(file.cluster_count, 4);
        assert_eq!(file.dim, 4);
        assert_eq!(file.source_manifest_version, 7);
        assert!(file.covers_segments(&segments()));
        assert!(!file.covers_segments(&["seg_0".to_string()]));
    }

    #[test]
    fn table_index_file_is_valid_base_for() {
        let index = ClusterIndex::build_from_records(
            blob(30, 4, 0.0),
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw().with_complexity(16).with_quality(50),
            4,
            8,
            50,
        )
        .unwrap();
        let file = index.to_table_index_file("idx/cluster.puffin", 7, "cluster_hnsw");
        // Exact match is valid
        assert!(file.is_valid_base_for(&segments()));
        // Superset (new delta segment added) is valid in LSM model
        let mut superset = segments();
        superset.push("seg_new_delta".to_string());
        assert!(file.is_valid_base_for(&superset));
        // Subset (one base segment missing/deleted) is invalid
        assert!(!file.is_valid_base_for(&["seg_0".to_string()]));
        assert!(!file.is_valid_base_for(&[]));
    }

    #[test]
    fn quantized_cluster_index_calibrated_search_round_trip() {
        let records: Vec<(u32, u32, Vec<f32>)> = (0..120usize)
            .map(|i| {
                let seg = (i % 3) as u32;
                let row = i as u32;
                let v = vec![i as f32; 8];
                (seg, row, v)
            })
            .collect();

        for algo in [IndexAlgorithm::hnsw_tq8(), IndexAlgorithm::hnsw_sq8()] {
            let index = ClusterIndex::build_from_records(
                records.clone(),
                segments(),
                "embedding",
                &algo,
                4,
                16,
                100,
            )
            .unwrap();

            let query = vec![119.0f32; 8];
            let results = index.search(&query, 5, 4, Some(64)).unwrap();
            assert!(!results.is_empty(), "quantized cluster search empty");
            assert!(
                results.iter().any(|r| r.row_id == 119),
                "expected nearest row 119 in top-5 for {algo:?}, got {results:?}"
            );
            for pair in results.windows(2) {
                assert!(pair[0].score <= pair[1].score + 1e-6);
            }
        }
    }

    #[test]
    fn order_centroids_by_locality_groups_spatial_clusters() {
        // Two well-separated spatial groups interleaved in the input.
        let mut centroids = vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![100.0, 100.0, 100.0, 100.0],
            vec![0.5, 0.2, 0.1, 0.0],
            vec![100.4, 99.8, 100.1, 100.2],
            vec![1.0, 0.5, 0.3, 0.2],
            vec![99.5, 100.3, 99.9, 100.0],
            vec![0.2, 0.8, 0.1, 0.4],
            vec![100.1, 100.5, 99.7, 100.3],
        ];
        order_centroids_by_locality(&mut centroids);

        assert_eq!(centroids.len(), 8);
        // First 4 must all belong to the same spatial group, and last 4 to the other.
        let first_half_high = centroids[..4].iter().filter(|c| c[0] > 50.0).count();
        assert!(
            first_half_high == 0 || first_half_high == 4,
            "locality order must not split spatial groups across halves: {centroids:?}"
        );
    }

    #[test]
    fn codes_blob_round_trip_and_validation() {
        let encoded = vec![vec![1u8, 2, 3, 4], vec![5, 6, 7, 8], vec![9, 10, 11, 12]];
        let blob = encode_codes_blob(&encoded).unwrap();
        let parsed = parse_codes_blob(Bytes::from(blob)).unwrap();
        assert_eq!(parsed.num_vectors, 3);
        assert_eq!(parsed.code_len, 4);
        assert_eq!(parsed.data(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);

        // Truncated or bad magic must be rejected cleanly.
        assert!(parse_codes_blob(Bytes::from_static(b"short")).is_err());
        assert!(parse_codes_blob(Bytes::from_static(b"XXXX000000000000")).is_err());

        // Raw f32 round-trip.
        let vecs = vec![vec![1.0f32, 2.5], vec![-3.0, 4.25]];
        let f32_blob = encode_f32_codes_blob(&vecs).unwrap();
        let f32_parsed = parse_codes_blob(Bytes::from(f32_blob)).unwrap();
        assert_eq!(f32_parsed.num_vectors, 2);
        assert_eq!(f32_parsed.code_len, 8);
    }

    #[test]
    fn codes_first_shard_layout_packs_codes_before_meta_and_graphs() {
        let records = blob(240, 16, 0.0);
        let index = ClusterIndex::build_from_records(
            records,
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            8,
            16,
            64,
        )
        .unwrap();

        assert_eq!(index.shards.len(), 1);
        let container = &index.shards[0].container;
        let reader = PuffinReader::new(Cursor::new(container.as_ref())).unwrap();

        let mut max_codes_end = 0i64;
        let mut min_meta_start = i64::MAX;
        let mut max_meta_end = 0i64;
        let mut min_graph_start = i64::MAX;
        let mut codes_count = 0usize;

        for b in &reader.footer().blobs {
            if b.r#type == PUFFIN_BLOB_VECTOR_CLUSTER_CODES {
                codes_count += 1;
                max_codes_end = max_codes_end.max(b.offset + b.length);
            } else if b.r#type == PUFFIN_BLOB_VECTOR_CLUSTER_NODE_META {
                min_meta_start = min_meta_start.min(b.offset);
                max_meta_end = max_meta_end.max(b.offset + b.length);
            } else if b.r#type == PUFFIN_BLOB_VECTOR_HNSW_GRAPH {
                min_graph_start = min_graph_start.min(b.offset);
            }
        }

        assert!(codes_count >= 2, "expected multiple codes blobs");
        assert!(
            max_codes_end <= min_meta_start,
            "all codes blobs ({max_codes_end}) must precede all node_meta blobs ({min_meta_start})"
        );
        assert!(
            max_meta_end <= min_graph_start,
            "all node_meta blobs ({max_meta_end}) must precede all graph blobs ({min_graph_start})"
        );
    }

    #[test]
    fn codes_only_search_matches_or_exceeds_graph_search_across_quantizers() {
        let records: Vec<(u32, u32, Vec<f32>)> = (0..160usize)
            .map(|i| {
                let seg = (i % 3) as u32;
                let row = i as u32;
                let v: Vec<f32> = (0..16)
                    .map(|d| (i as f32) * 0.5 + ((i * 7 + d * 13) % 11) as f32 * 0.05)
                    .collect();
                (seg, row, v)
            })
            .collect();

        for algo in [
            IndexAlgorithm::hnsw_tq8(),
            IndexAlgorithm::hnsw_tq4(),
            IndexAlgorithm::hnsw_tq4_calibrated(),
            IndexAlgorithm::hnsw_sq8(),
            IndexAlgorithm::hnsw().with_complexity(16).with_quality(100),
        ] {
            let index = ClusterIndex::build_from_records(
                records.clone(),
                segments(),
                "embedding",
                &algo,
                6,
                16,
                100,
            )
            .unwrap();

            let query = records[155].2.clone();
            let codes_res = index
                .search_with_mode(&query, 5, 6, Some(64), ClusterSearchMode::Codes)
                .unwrap();
            let graph_res = index
                .search_with_mode(&query, 5, 6, Some(64), ClusterSearchMode::Graph)
                .unwrap();

            assert!(!codes_res.is_empty(), "codes search empty for {algo:?}");
            assert!(!graph_res.is_empty(), "graph search empty for {algo:?}");
            assert!(
                codes_res.iter().any(|r| r.row_id == 155),
                "codes search missed exact target row 155 for {algo:?}: {codes_res:?}"
            );
            // Codes-only exact scan over probed clusters must find a top-1
            // distance at least as good as (<=) approximate HNSW traversal.
            assert!(
                codes_res[0].score <= graph_res[0].score + 1e-3,
                "codes top-1 ({}) worse than graph top-1 ({}) for {algo:?}",
                codes_res[0].score,
                graph_res[0].score
            );
        }
    }

    #[test]
    fn legacy_artifact_without_codes_blob_falls_back_to_graph() {
        let records = blob(120, 8, 0.0);
        let mut index = ClusterIndex::build_from_records(
            records,
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            4,
            16,
            64,
        )
        .unwrap();

        // Simulate a legacy artifact by removing every `codes` slice from the shard map.
        for shard in &mut index.shards {
            for slices in shard.cluster_slices.values_mut() {
                slices.codes = None;
            }
        }

        let query = vec![0.0; 8];
        let results = index
            .search_with_mode(&query, 5, 4, Some(64), ClusterSearchMode::Auto)
            .unwrap();
        assert!(!results.is_empty(), "legacy fallback returned no results");
        assert!(
            index
                .cache
                .contains_key(&ClusterCacheKey::Graph(index.rank_probes(&query, 1)[0])),
            "legacy artifact must populate Graph cache entry"
        );
    }

    #[tokio::test]
    async fn remote_s3_search_async_fetches_only_codes_and_winning_meta() {
        // Build a multi-shard TQ8 index with 8 well-separated clusters so only 1
        // cluster holds the true nearest neighbors while the query probes all 8.
        let dim = 16usize;
        let mut records = Vec::new();
        for cluster_i in 0..8usize {
            let center = (cluster_i as f32) * 50.0;
            for j in 0..25usize {
                let row = (cluster_i * 25 + j) as u32;
                let seg = row % 3;
                let v: Vec<f32> = (0..dim)
                    .map(|d| center + (j as f32) * 0.05 + (d as f32) * 0.001)
                    .collect();
                records.push((seg, row, v));
            }
        }

        let built = ClusterIndex::build_from_records_with_target(
            records,
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            8,
            16,
            64,
            8_000, // Force multiple shards
        )
        .unwrap();
        assert!(
            built.shards.len() >= 2,
            "test requires multi-shard layout, got {} shards",
            built.shards.len()
        );

        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let saved_paths = built
            .save(store.clone(), "idx/cluster.puffin")
            .await
            .unwrap();

        // Open through `load_sharded`: `InMemory` has no local root, so this
        // exercises the exact S3 remote path (`load_sharded_remote`).
        let remote = Arc::new(
            ClusterIndex::load_sharded(store.clone(), &saved_paths, "embedding", 1)
                .await
                .unwrap(),
        );
        assert!(remote.local_root.is_none());

        let query = vec![0.1f32; dim];
        let hits = remote
            .search_async(&store, &query, 5, 8, Some(64))
            .await
            .unwrap();
        assert_eq!(hits.len(), 5);
        for h in &hits {
            assert!(
                h.row_id < 25,
                "expected cluster 0 hits (row_id < 25), got row_id={}",
                h.row_id
            );
        }

        // Verify architectural invariants:
        // 1. ZERO Graph entries were deserialized or downloaded!
        for cid in 0..8usize {
            assert!(
                !remote.cache.contains_key(&ClusterCacheKey::Graph(cid)),
                "codes-only remote search must not hydrate graph for cluster {cid}"
            );
        }
        // 2. Codes entries were hydrated for all 8 probed clusters.
        let codes_cached = (0..8usize)
            .filter(|&cid| remote.cache.contains_key(&ClusterCacheKey::Codes(cid)))
            .count();
        assert_eq!(codes_cached, 8, "all 8 probed clusters should cache codes");

        // 3. ONLY the winning cluster(s) hydrated `node_meta` (selective Phase 3)!
        let meta_cached = (0..8usize)
            .filter(|&cid| remote.cache.contains_key(&ClusterCacheKey::NodeMeta(cid)))
            .count();
        assert!(
            meta_cached <= 2,
            "selective Phase 3 should hydrate node_meta for only winning clusters, got {meta_cached}/8"
        );
    }

    #[tokio::test]
    async fn remote_singleflight_coalesces_concurrent_queries() {
        let dim = 16usize;
        let records = blob(160, dim, 0.0);
        let built = ClusterIndex::build_from_records_with_target(
            records,
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            6,
            16,
            64,
            6_000,
        )
        .unwrap();

        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let saved_paths = built
            .save(store.clone(), "idx/singleflight.puffin")
            .await
            .unwrap();

        let barrier = Arc::new(tokio::sync::Barrier::new(8));
        let query = vec![0.5f32; dim];

        // Wrap `InMemory` to count exact object-store `get_range` requests and bytes.
        #[derive(Debug)]
        struct CountingStore {
            inner: Arc<dyn ObjectStore>,
            range_gets: Arc<std::sync::atomic::AtomicU64>,
            range_bytes: Arc<std::sync::atomic::AtomicU64>,
        }
        impl std::fmt::Display for CountingStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "CountingStore")
            }
        }
        #[async_trait::async_trait]
        impl ObjectStore for CountingStore {
            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    object_store::Result<object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
            {
                self.inner.delete_stream(locations)
            }

            async fn copy_opts(
                &self,
                from: &object_store::path::Path,
                to: &object_store::path::Path,
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
            async fn put_opts(
                &self,
                location: &object_store::path::Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }
            async fn put_multipart_opts(
                &self,
                location: &object_store::path::Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }
            async fn get_opts(
                &self,
                location: &object_store::path::Path,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                // `ObjectStoreExt::get_range` routes through `get_opts` with a
                // range, so range-read accounting lives here.
                if options.range.is_some() {
                    self.range_gets.fetch_add(1, AtomicOrdering::Relaxed);
                }
                let range_len = options.range.as_ref().map(|r| match r {
                    object_store::GetRange::Bounded(range) => range.end - range.start,
                    object_store::GetRange::Offset(offset) => u64::MAX - offset,
                    object_store::GetRange::Suffix(suffix) => *suffix,
                });
                let out = self.inner.get_opts(location, options).await?;
                if let Some(len) = range_len {
                    self.range_bytes.fetch_add(len, AtomicOrdering::Relaxed);
                }
                Ok(out)
            }
            fn list(
                &self,
                prefix: Option<&object_store::path::Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }
            async fn list_with_delimiter(
                &self,
                prefix: Option<&object_store::path::Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }
        }

        let range_gets = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let range_bytes = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let counted: Arc<dyn ObjectStore> = Arc::new(CountingStore {
            inner: store.clone(),
            range_gets: range_gets.clone(),
            range_bytes: range_bytes.clone(),
        });

        // Open a fresh remote index so all footers and cluster blobs start cold.
        let remote = Arc::new(
            ClusterIndex::load_sharded(counted.clone(), &saved_paths, "embedding", 1)
                .await
                .unwrap(),
        );
        let open_gets = range_gets.swap(0, AtomicOrdering::Relaxed);
        let _ = open_gets;
        let _ = range_bytes.swap(0, AtomicOrdering::Relaxed);

        let mut tasks = Vec::with_capacity(8);
        for _ in 0..8 {
            let idx = Arc::clone(&remote);
            let st = Arc::clone(&counted);
            let b = Arc::clone(&barrier);
            let q = query.clone();
            tasks.push(tokio::spawn(async move {
                b.wait().await;
                idx.search_async_with_mode(&st, &q, 5, 6, Some(64), ClusterSearchMode::Codes)
                    .await
                    .unwrap()
            }));
        }

        let mut all_results = Vec::new();
        for t in tasks {
            all_results.push(t.await.unwrap());
        }
        let concurrent_codes_gets = range_gets.load(AtomicOrdering::Relaxed);
        let concurrent_codes_bytes = range_bytes.load(AtomicOrdering::Relaxed);

        for res in &all_results {
            assert_eq!(res.len(), 5);
            assert_eq!(
                res.iter().map(|r| r.row_id).collect::<Vec<_>>(),
                all_results[0].iter().map(|r| r.row_id).collect::<Vec<_>>(),
                "all concurrent queries must observe identical top-k hits"
            );
        }

        // Compare against Graph mode on a fresh cold open of the exact same artifact.
        let remote_graph = Arc::new(
            ClusterIndex::load_sharded(counted.clone(), &saved_paths, "embedding", 1)
                .await
                .unwrap(),
        );
        range_gets.store(0, AtomicOrdering::Relaxed);
        range_bytes.store(0, AtomicOrdering::Relaxed);
        let graph_res = remote_graph
            .search_async_with_mode(&counted, &query, 5, 6, Some(64), ClusterSearchMode::Graph)
            .await
            .unwrap();
        let single_graph_bytes = range_bytes.load(AtomicOrdering::Relaxed);
        assert_eq!(graph_res.len(), 5);

        // 8 concurrent codes-only queries must transfer strictly fewer bytes than
        // even a SINGLE graph-mode query, and singleflight must keep GETs well
        // below 8x fan-out.
        assert!(
            concurrent_codes_bytes < single_graph_bytes,
            "8 concurrent codes-only queries ({concurrent_codes_bytes} B) must transfer fewer bytes than 1 graph query ({single_graph_bytes} B)"
        );
        // Each shard needs at most 2 footer GETs + 1 coalesced codes GET + 1 meta GET = 4 GETs.
        // Without singleflight, 8 concurrent threads would issue up to 8x that.
        let max_expected_singleflight_gets = (remote.shards.len() as u64) * 4 + 2;
        assert!(
            concurrent_codes_gets <= max_expected_singleflight_gets,
            "singleflight must coalesce 8 concurrent queries: got {concurrent_codes_gets} GETs (max expected {max_expected_singleflight_gets})"
        );
    }

    #[test]
    fn selective_meta_hydrates_fewer_clusters() {
        let records: Vec<(u32, u32, Vec<f32>)> = (0..180usize)
            .map(|i| {
                let seg = (i % 3) as u32;
                let row = i as u32;
                let v: Vec<f32> = (0..16)
                    .map(|d| (i as f32) * 0.5 + ((i * 7 + d * 13) % 11) as f32 * 0.05)
                    .collect();
                (seg, row, v)
            })
            .collect();
        let query = records[175].2.clone();

        let selective_idx = ClusterIndex::build_from_records(
            records.clone(),
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            8,
            16,
            64,
        )
        .unwrap();
        let selective_res = selective_idx
            .search_with_options(&query, 2, 6, Some(64), ClusterSearchMode::Codes, true, None)
            .unwrap();
        assert_eq!(selective_res.len(), 2);
        let selective_meta_count = (0..8usize)
            .filter(|cid| {
                selective_idx
                    .cache
                    .contains_key(&ClusterCacheKey::NodeMeta(*cid))
            })
            .count();

        let eager_idx = ClusterIndex::build_from_records(
            records,
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            8,
            16,
            64,
        )
        .unwrap();
        let eager_res = eager_idx
            .search_with_options(
                &query,
                2,
                6,
                Some(64),
                ClusterSearchMode::Codes,
                false,
                None,
            )
            .unwrap();
        assert_eq!(eager_res.len(), 2);
        let eager_meta_count = (0..8usize)
            .filter(|cid| {
                eager_idx
                    .cache
                    .contains_key(&ClusterCacheKey::NodeMeta(*cid))
            })
            .count();

        assert_eq!(
            eager_meta_count, 6,
            "eager mode must load node_meta for all 6 probed clusters"
        );
        assert!(
            selective_meta_count <= 2 && selective_meta_count < eager_meta_count,
            "selective mode should hydrate at most winning clusters (got {selective_meta_count} vs eager {eager_meta_count})"
        );
    }

    #[tokio::test]
    async fn corrupt_artifact_returns_error_instead_of_panicking() {
        // A truncated/garbage Puffin file must surface as an `Err` from `load`
        // so the read path can fall back to an exact scan. Before the decode
        // boundary guard, the Puffin readers could panic on bad offsets.
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        store
            .put(
                &object_store::path::Path::from("corrupt.puffin"),
                vec![0u8; 64].into(),
            )
            .await
            .expect("put corrupt artifact");

        let result = ClusterIndex::load(store, "corrupt.puffin", "embedding", 1).await;
        assert!(
            result.is_err(),
            "a corrupt index artifact must degrade to an error, not unwind"
        );
    }

    #[test]
    fn warm_shard_spans_reads_exact_byte_totals_across_chunks() {
        #[cfg(unix)]
        {
            use std::io::Write;
            let mut tmp = tempfile::NamedTempFile::new().unwrap();
            let payload = vec![0xABu8; 5 * 1024 * 1024 + 123];
            tmp.write_all(&payload).unwrap();
            tmp.flush().unwrap();
            let file = std::fs::File::open(tmp.path()).unwrap();

            // Exercises both a small partial range and a >4 MiB multi-chunk range.
            let spans = vec![(64, 4096), (4096, 4 * 1024 * 1024 + 8192)];
            let read_bytes = warm_shard_spans(&file, &spans).unwrap();
            assert_eq!(read_bytes, (4096 + 4 * 1024 * 1024 + 8192) as u64);
            assert_eq!(warm_shard_spans(&file, &[]).unwrap(), 0);
        }
    }

    #[test]
    fn probe_span_residency_bounds_runs_to_requested_slice() {
        #[cfg(unix)]
        {
            use std::io::Write;
            let mut tmp = tempfile::NamedTempFile::new().unwrap();
            let data = vec![7u8; 64 * 1024];
            tmp.write_all(&data).unwrap();
            tmp.as_file().sync_all().unwrap();
            let file = std::fs::File::open(tmp.path()).unwrap();
            let mmap = unsafe { memmap2::MmapOptions::new().map(&file).unwrap() };

            let file_off = 123usize;
            let len = 32 * 1024 + 500;
            let slice = &mmap[file_off..file_off + len];
            let res = probe_span_residency(slice, file_off, true).unwrap();
            let page = os_page_size().unwrap() as u64;
            assert_eq!((res.resident_bytes + res.fault_bytes) % page, 0);
            assert!(res.resident_bytes + res.fault_bytes >= len as u64);
            for (run_off, run_len) in res.missing_runs {
                assert!(run_off >= file_off);
                assert!(run_off + run_len <= file_off + len);
                assert!(run_len > 0);
            }
        }
    }

    #[tokio::test]
    async fn local_mmap_codes_cache_aliases_shard_without_heap_duplication() {
        use object_store::local::LocalFileSystem;

        let dir = tempfile::tempdir().unwrap();
        let store: Arc<dyn ObjectStore> =
            Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());

        let dim = 16usize;
        let records = blob(160, dim, 0.0);
        let built = ClusterIndex::build_from_records_with_target(
            records,
            segments(),
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            6,
            16,
            64,
            6_000,
        )
        .unwrap();
        let saved_paths = built.save(store.clone(), "idx/local.puffin").await.unwrap();
        assert!(saved_paths.len() >= 2);

        let local_idx = ClusterIndex::load_sharded(store, &saved_paths, "embedding", 1)
            .await
            .unwrap();
        assert!(local_idx.local_root.is_some());

        // First lookup populates Moka with a zero-copy mmap alias (not an owned Vec).
        let cid = 0usize;
        let shard_idx = local_idx.cluster_to_shard[&cid];
        let shard = &local_idx.shards[shard_idx];
        let shard_start = shard.container.as_ptr() as usize;
        let shard_end = shard_start + shard.container.len();

        let first = local_idx.get_codes(cid).unwrap();
        let first_ptr = first.bytes.as_ptr() as usize;
        assert!(
            first_ptr >= shard_start && first_ptr + first.bytes.len() <= shard_end,
            "cached codes must alias the shard mmap without copying onto the heap"
        );
        assert_eq!(
            first.file_origin,
            Some((shard_idx, shard.cluster_slices[&cid].codes.unwrap().0))
        );

        // Second lookup hits Moka and gracefully re-checks residency on the same alias.
        let second = local_idx.get_codes(cid).unwrap();
        assert_eq!(second.bytes.as_ptr(), first.bytes.as_ptr());

        // End-to-end codes search works identically through the local mmap + streaming path.
        let query = vec![0.5f32; dim];
        let hits = local_idx
            .search_with_options(&query, 5, 6, Some(64), ClusterSearchMode::Codes, true, None)
            .unwrap();
        assert_eq!(hits.len(), 5);
    }

    #[test]
    fn auto_cluster_count_scales_and_bounds() {
        assert_eq!(auto_cluster_count(0), 1);
        assert_eq!(auto_cluster_count(1), 1);
        assert_eq!(auto_cluster_count(10), 10);
        assert_eq!(auto_cluster_count(16), 16);
        assert_eq!(auto_cluster_count(1_000), 16);
        assert_eq!(auto_cluster_count(20_000), 71);
        assert_eq!(auto_cluster_count(1_000_000), 500);
        assert_eq!(auto_cluster_count(10_000_000), 1_581);
        assert_eq!(auto_cluster_count(100_000_000), 5_000);
        assert_eq!(auto_cluster_count(1_000_000_000), 15_811);
        assert_eq!(auto_cluster_count(10_000_000_000), 50_000);
        assert_eq!(
            auto_cluster_count(20_000_000_000),
            DEFAULT_CLUSTER_MAX_COUNT
        );
    }

    #[test]
    fn centroid_graph_routes_high_recall_for_large_k() {
        let k = CENTROID_GRAPH_MIN_CLUSTERS;
        let dim = 16usize;
        let mut rng_state: u64 = 0xCE07_0001;
        let mut rand_f32 = || {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng_state >> 33) as f32 / (1u32 << 31) as f32) * 2.0 - 1.0
        };
        let mut centroids: Vec<Vec<f32>> = (0..k)
            .map(|_| (0..dim).map(|_| rand_f32()).collect())
            .collect();
        order_centroids_by_locality(&mut centroids);
        let graph = CentroidGraph::build(&centroids, VectorMetric::L2).unwrap();

        let probes = 16usize;
        let mut total_hits = 0usize;
        let n_queries = 10usize;
        for q_idx in 0..n_queries {
            let mut q = centroids[q_idx * 97].clone();
            for x in &mut q {
                *x += rand_f32() * 0.05;
            }
            let got = graph.search(&centroids, VectorMetric::L2, &q, probes);
            assert_eq!(got.len(), probes);
            let mut exact: Vec<(usize, f32)> = centroids
                .iter()
                .enumerate()
                .map(|(i, c)| (i, metric_distance(VectorMetric::L2, &q, c)))
                .collect();
            exact.sort_by(|a, b| a.1.total_cmp(&b.1));
            let exact_ids: Vec<usize> = exact.iter().take(probes).map(|(i, _)| *i).collect();
            total_hits += exact_ids.iter().filter(|id| got.contains(id)).count();
        }
        let recall = total_hits as f32 / (n_queries * probes) as f32;
        assert!(
            recall >= 0.75,
            "centroid graph recall@{probes} too low: {recall:.3}"
        );
    }

    #[test]
    fn global_graph_overlay_round_trip_gate_and_search() {
        let dim = 16usize;
        let records: Vec<(u32, u32, Vec<f32>)> = (0..120u32)
            .map(|i| {
                let v = (0..dim)
                    .map(|d| ((i as usize * 17 + d * 31) % 97) as f32 / 97.0)
                    .collect();
                (0u32, i, v)
            })
            .collect();
        let idx = ClusterIndex::build_from_records(
            records.clone(),
            vec!["seg0".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw(),
            8,
            0,
            100,
        )
        .unwrap();

        // Gate refuses when budget is too small.
        assert!(idx.global_graph_eligible());
        assert!(!idx.global_graph_eligible_within_budget(1024));

        // Build and enable disposable global-graph overlay.
        assert!(idx.build_global_graph_overlay().unwrap());
        idx.set_graph_scope(ClusterGraphScope::Global);
        assert_eq!(idx.graph_scope(), ClusterGraphScope::Global);

        // Serialization round-trip & corrupt-header rejection.
        let overlay = idx.global_graph.get().unwrap().as_ref().unwrap();
        let encoded = overlay.to_bytes();
        let decoded = GlobalGraphOverlay::from_bytes(&encoded).unwrap();
        assert_eq!(decoded.len(), overlay.len());
        assert_eq!(decoded.offsets, overlay.offsets);
        assert_eq!(decoded.neighbors, overlay.neighbors);
        assert!(GlobalGraphOverlay::from_bytes(b"NOPE").is_none());

        // Exact self-query ranks the queried row first via the overlay.
        let q = &records[37].2;
        let hits = idx.search(q, 5, 4, Some(64)).unwrap();
        assert_eq!(hits.len(), 5);
        assert_eq!(hits[0].row_id, 37);

        // Filtered queries bypass global-graph overlay cleanly to codes-first.
        let mut bm = RoaringBitmap::new();
        bm.insert(12);
        bm.insert(37);
        let mut by_seg = HashMap::new();
        by_seg.insert(0u32, bm);
        let allow = ClusterDeleteSet::from_segment_bitmaps(by_seg, 0xCAFE_BABE);
        let filtered = idx
            .search_with_mode_and_filter(
                q,
                5,
                4,
                Some(64),
                ClusterSearchMode::Auto,
                Some(&ClusterRowFilter::Allow(allow)),
            )
            .unwrap();
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].row_id, 37);
    }

    #[test]
    fn codes_only_cluster_index_omits_graphs_and_searches() {
        let dim = 16usize;
        let records: Vec<(u32, u32, Vec<f32>)> = (0..120u32)
            .map(|i| (0u32, i, vec![i as f32 / 120.0; dim]))
            .collect();
        let idx = ClusterIndex::build_from_records(
            records,
            vec!["seg0".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            4,
            0,
            0,
        )
        .unwrap();

        let reader = PuffinReader::new(Cursor::new(idx.shards[0].container.as_ref())).unwrap();
        let graph_blobs = reader
            .footer()
            .blobs
            .iter()
            .filter(|b| b.r#type == PUFFIN_BLOB_VECTOR_HNSW_GRAPH)
            .count();
        assert_eq!(graph_blobs, 0, "m=0 must omit all HNSW graph blobs");
        assert!(!idx.shards[0].cluster_slices.is_empty());
        assert!(
            idx.shards[0]
                .cluster_slices
                .values()
                .all(|cs| cs.graph == (0, 0) && cs.codes.is_some())
        );

        let hits = idx
            .search_with_options(
                &vec![0.5f32; dim],
                5,
                4,
                None,
                ClusterSearchMode::Auto,
                true,
                None,
            )
            .unwrap();
        assert_eq!(hits.len(), 5);
        assert!(
            idx.get_cluster(hits[0].segment_id.parse().unwrap_or(0))
                .is_none()
        );
    }

    #[test]
    fn f32_codes_only_search_excludes_position_deletes_and_full_clusters() {
        let dim = 8usize;
        // Two well-separated clusters: rows 0..10 near 0.0, rows 10..20 near 10.0.
        let mut records = Vec::new();
        for i in 0..10u32 {
            records.push((0u32, i, vec![i as f32 * 0.1; dim]));
        }
        for i in 10..20u32 {
            records.push((1u32, i, vec![10.0 + (i - 10) as f32 * 0.1; dim]));
        }
        let idx = ClusterIndex::build_from_records(
            records,
            vec!["seg0".to_string(), "seg1".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw(),
            2,
            0,
            0,
        )
        .unwrap();

        let query = vec![0.0f32; dim];
        let unfiltered = idx.search_with_deletes(&query, 3, 2, None, None).unwrap();
        let unfiltered_rows: Vec<u32> = unfiltered.iter().map(|r| r.row_id).collect();
        assert_eq!(unfiltered_rows, vec![0, 1, 2]);

        // Empty delete set takes the untouched fast path and returns identical rows.
        let empty = ClusterDeleteSet::from_segment_bitmaps(HashMap::new(), 1);
        let with_empty = idx
            .search_with_deletes(&query, 3, 2, None, Some(&empty))
            .unwrap();
        assert_eq!(
            with_empty.iter().map(|r| r.row_id).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        // Delete nearest two rows (0, 2) -> surviving top-3 are (1, 3, 4).
        let mut bm0 = RoaringBitmap::new();
        bm0.insert(0);
        bm0.insert(2);
        let mut by_seg = HashMap::new();
        by_seg.insert(0u32, bm0);
        let deletes = ClusterDeleteSet::from_segment_bitmaps(by_seg, 2);
        let filtered = idx
            .search_with_deletes(&query, 3, 2, None, Some(&deletes))
            .unwrap();
        assert_eq!(
            filtered.iter().map(|r| r.row_id).collect::<Vec<_>>(),
            vec![1, 3, 4]
        );
        // Cached mask populated for fingerprint 2.
        assert_eq!(idx.delete_mask_cache.lock().unwrap().len(), 1);

        // Delete the entire first cluster (all rows in seg0) -> spills into seg1 rows 10, 11, 12.
        let mut bm_all = RoaringBitmap::new();
        for r in 0..10u32 {
            bm_all.insert(r);
        }
        let mut by_seg_full = HashMap::new();
        by_seg_full.insert(0u32, bm_all);
        let full_del = ClusterDeleteSet::from_segment_bitmaps(by_seg_full, 3);
        let spilled = idx
            .search_with_deletes(&query, 3, 2, None, Some(&full_del))
            .unwrap();
        assert_eq!(
            spilled.iter().map(|r| r.row_id).collect::<Vec<_>>(),
            vec![10, 11, 12]
        );
    }

    #[test]
    fn tq8_codes_only_search_excludes_position_deletes() {
        let dim = 16usize;
        let records: Vec<(u32, u32, Vec<f32>)> = (0..120u32)
            .map(|i| (0u32, i, vec![i as f32 / 120.0; dim]))
            .collect();
        let idx = ClusterIndex::build_from_records(
            records,
            vec!["seg0".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            4,
            0,
            0,
        )
        .unwrap();

        let query = vec![0.5f32; dim];
        let baseline = idx.search_with_deletes(&query, 5, 4, None, None).unwrap();
        assert_eq!(baseline.len(), 5);

        let mut bm = RoaringBitmap::new();
        for r in &baseline {
            bm.insert(r.row_id);
        }
        let mut by_seg = HashMap::new();
        by_seg.insert(0u32, bm);
        let deletes = ClusterDeleteSet::from_segment_bitmaps(by_seg, 99);

        let after = idx
            .search_with_deletes(&query, 5, 4, None, Some(&deletes))
            .unwrap();
        assert_eq!(after.len(), 5);
        for hit in &after {
            assert!(
                !baseline.iter().any(|b| b.row_id == hit.row_id),
                "deleted row {} resurrected from tq8 codes scan",
                hit.row_id
            );
        }
    }

    #[test]
    fn graph_mode_search_excludes_position_deletes_with_oversampling() {
        let dim = 8usize;
        let records: Vec<(u32, u32, Vec<f32>)> = (0..60u32)
            .map(|i| (0u32, i, vec![i as f32 * 0.2; dim]))
            .collect();
        let idx = ClusterIndex::build_from_records(
            records,
            vec!["seg0".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw(),
            2,
            16,
            64,
        )
        .unwrap();

        let query = vec![0.0f32; dim];
        let mut bm = RoaringBitmap::new();
        for r in 0..10u32 {
            bm.insert(r);
        }
        let mut by_seg = HashMap::new();
        by_seg.insert(0u32, bm);
        let deletes = ClusterDeleteSet::from_segment_bitmaps(by_seg, 42);

        let after = idx
            .search_with_mode_and_deletes(
                &query,
                5,
                2,
                Some(64),
                ClusterSearchMode::Graph,
                Some(&deletes),
            )
            .unwrap();
        assert_eq!(after.len(), 5);
        for hit in &after {
            assert!(
                hit.row_id >= 10,
                "deleted row {} resurrected from graph fallback",
                hit.row_id
            );
        }
    }

    #[tokio::test]
    async fn remote_s3_search_async_excludes_position_deletes_and_caches_mask() {
        let dim = 16usize;
        let mut records = Vec::new();
        for cluster_i in 0..4usize {
            let center = (cluster_i as f32) * 50.0;
            for j in 0..20usize {
                let row = (cluster_i * 20 + j) as u32;
                let seg = row % 2;
                let v: Vec<f32> = (0..dim)
                    .map(|d| center + (j as f32) * 0.05 + (d as f32) * 0.001)
                    .collect();
                records.push((seg, row, v));
            }
        }
        let built = ClusterIndex::build_from_records_with_target(
            records,
            vec!["seg0".to_string(), "seg1".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            4,
            0,
            0,
            8_000,
        )
        .unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let saved_paths = built
            .save(store.clone(), "idx/del_cluster.puffin")
            .await
            .unwrap();
        let remote = Arc::new(
            ClusterIndex::load_sharded(store.clone(), &saved_paths, "embedding", 1)
                .await
                .unwrap(),
        );

        let query = vec![0.0f32; dim];
        let baseline = remote
            .search_async_with_deletes(&store, &query, 4, 4, None, None)
            .await
            .unwrap();
        assert_eq!(baseline.len(), 4);

        let mut by_seg: HashMap<u32, RoaringBitmap> = HashMap::new();
        for hit in &baseline {
            let seg_idx = if hit.segment_id == "seg0" { 0u32 } else { 1u32 };
            by_seg.entry(seg_idx).or_default().insert(hit.row_id);
        }
        let deletes = ClusterDeleteSet::from_segment_bitmaps(by_seg, 777);

        let after = remote
            .search_async_with_deletes(&store, &query, 4, 4, None, Some(&deletes))
            .await
            .unwrap();
        assert_eq!(after.len(), 4);
        for hit in &after {
            assert!(
                !baseline
                    .iter()
                    .any(|b| b.segment_id == hit.segment_id && b.row_id == hit.row_id),
                "deleted ({}, {}) resurrected from remote cluster search",
                hit.segment_id,
                hit.row_id
            );
        }
        // Repeat query hits the cached delete mask.
        let cached_after = remote
            .search_async_with_deletes(&store, &query, 4, 4, None, Some(&deletes))
            .await
            .unwrap();
        assert_eq!(
            cached_after
                .iter()
                .map(|r| (r.segment_id.as_str(), r.row_id))
                .collect::<Vec<_>>(),
            after
                .iter()
                .map(|r| (r.segment_id.as_str(), r.row_id))
                .collect::<Vec<_>>()
        );
        assert_eq!(remote.delete_mask_cache.lock().unwrap().len(), 1);
    }

    #[test]
    fn f32_codes_only_allow_filter_sparse_dense_and_empty() {
        let dim = 8usize;
        let mut records = Vec::new();
        for i in 0..20u32 {
            records.push((0u32, i, vec![i as f32 * 0.1; dim]));
        }
        for i in 20..40u32 {
            records.push((1u32, i, vec![20.0 + (i - 20) as f32 * 0.1; dim]));
        }
        let idx = ClusterIndex::build_from_records(
            records,
            vec!["seg0".to_string(), "seg1".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw(),
            2,
            0,
            0,
        )
        .unwrap();

        let query = vec![0.0f32; dim];

        // Empty `Allow` returns zero hits immediately.
        let empty =
            ClusterRowFilter::Allow(ClusterDeleteSet::from_segment_bitmaps(HashMap::new(), 10));
        assert!(
            idx.search_with_mode_and_filter(
                &query,
                3,
                2,
                None,
                ClusterSearchMode::Auto,
                Some(&empty)
            )
            .unwrap()
            .is_empty()
        );

        // Sparse `Allow` (<= 25%): only rows 22 and 25 in the *outer* cluster (seg1).
        // With n_probe=1, initial probe misses seg1 and must expand to find both rows.
        let mut sparse_bm = RoaringBitmap::new();
        sparse_bm.insert(22);
        sparse_bm.insert(25);
        let mut sparse_map = HashMap::new();
        sparse_map.insert(1u32, sparse_bm);
        let sparse =
            ClusterRowFilter::Allow(ClusterDeleteSet::from_segment_bitmaps(sparse_map, 11));
        let sparse_hits = idx
            .search_with_mode_and_filter(&query, 2, 1, None, ClusterSearchMode::Auto, Some(&sparse))
            .unwrap();
        assert_eq!(
            sparse_hits.iter().map(|r| r.row_id).collect::<Vec<_>>(),
            vec![22, 25]
        );
        // Stored separately from delete_mask_cache.
        assert_eq!(idx.allow_mask_cache.lock().unwrap().len(), 1);
        assert_eq!(idx.delete_mask_cache.lock().unwrap().len(), 0);

        // Dense `Allow` (> 25%): even rows in seg0 -> nearest 3 are 0, 2, 4.
        let mut dense_bm = RoaringBitmap::new();
        for r in (0..20u32).step_by(2) {
            dense_bm.insert(r);
        }
        let mut dense_map = HashMap::new();
        dense_map.insert(0u32, dense_bm);
        let dense = ClusterRowFilter::Allow(ClusterDeleteSet::from_segment_bitmaps(dense_map, 12));
        let dense_hits = idx
            .search_with_mode_and_filter(&query, 3, 2, None, ClusterSearchMode::Auto, Some(&dense))
            .unwrap();
        assert_eq!(
            dense_hits.iter().map(|r| r.row_id).collect::<Vec<_>>(),
            vec![0, 2, 4]
        );
    }

    #[test]
    fn tq8_codes_only_allow_filter_sparse_and_dense() {
        let dim = 16usize;
        let records: Vec<(u32, u32, Vec<f32>)> = (0..120u32)
            .map(|i| (0u32, i, vec![i as f32 / 120.0; dim]))
            .collect();
        let idx = ClusterIndex::build_from_records(
            records,
            vec!["seg0".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            4,
            0,
            0,
        )
        .unwrap();

        let query = vec![0.5f32; dim];

        // Sparse allow (3 of 120 = 2.5% -> hits direct `pq.distance` branch).
        let mut sparse_bm = RoaringBitmap::new();
        sparse_bm.insert(10);
        sparse_bm.insert(60);
        sparse_bm.insert(95);
        let mut sparse_map = HashMap::new();
        sparse_map.insert(0u32, sparse_bm);
        let sparse =
            ClusterRowFilter::Allow(ClusterDeleteSet::from_segment_bitmaps(sparse_map, 21));
        let sparse_hits = idx
            .search_with_mode_and_filter(&query, 3, 2, None, ClusterSearchMode::Auto, Some(&sparse))
            .unwrap();
        let mut sparse_rows: Vec<u32> = sparse_hits.iter().map(|r| r.row_id).collect();
        sparse_rows.sort_unstable();
        assert_eq!(sparse_rows, vec![10, 60, 95]);

        // Dense allow (60 of 120 = 50% -> hits batched `pq.scan_codes` `on_hit` branch).
        let mut dense_bm = RoaringBitmap::new();
        for r in (0..120u32).step_by(2) {
            dense_bm.insert(r);
        }
        let mut dense_map = HashMap::new();
        dense_map.insert(0u32, dense_bm);
        let dense = ClusterRowFilter::Allow(ClusterDeleteSet::from_segment_bitmaps(dense_map, 22));
        let dense_hits = idx
            .search_with_mode_and_filter(&query, 5, 4, None, ClusterSearchMode::Auto, Some(&dense))
            .unwrap();
        assert_eq!(dense_hits.len(), 5);
        assert!(dense_hits.iter().all(|h| h.row_id % 2 == 0));
    }

    #[test]
    fn graph_mode_allow_filter_selective_returns_rare_rows() {
        let dim = 8usize;
        let records: Vec<(u32, u32, Vec<f32>)> = (0..100u32)
            .map(|i| (0u32, i, vec![i as f32 * 0.2; dim]))
            .collect();
        let idx = ClusterIndex::build_from_records(
            records,
            vec!["seg0".to_string()],
            "embedding",
            &IndexAlgorithm::hnsw(),
            2,
            16,
            64,
        )
        .unwrap();

        let query = vec![0.0f32; dim];
        let mut bm = RoaringBitmap::new();
        bm.insert(88);
        bm.insert(92);
        let mut by_seg = HashMap::new();
        by_seg.insert(0u32, bm);
        let allow = ClusterRowFilter::Allow(ClusterDeleteSet::from_segment_bitmaps(by_seg, 31));
        let hits = idx
            .search_with_mode_and_filter(
                &query,
                2,
                1,
                Some(32),
                ClusterSearchMode::Graph,
                Some(&allow),
            )
            .unwrap();
        let mut rows: Vec<u32> = hits.iter().map(|r| r.row_id).collect();
        rows.sort_unstable();
        assert_eq!(rows, vec![88, 92]);
    }

    #[tokio::test]
    async fn remote_s3_allow_filter_skips_non_matching_cluster_codes_gets() {
        let dim = 16usize;
        let mut records = Vec::new();
        for cluster_i in 0..4usize {
            let center = (cluster_i as f32) * 50.0;
            for j in 0..20usize {
                let row = (cluster_i * 20 + j) as u32;
                let seg = cluster_i as u32;
                let v: Vec<f32> = (0..dim)
                    .map(|d| center + (j as f32) * 0.05 + (d as f32) * 0.001)
                    .collect();
                records.push((seg, row, v));
            }
        }
        let built = ClusterIndex::build_from_records_with_target(
            records,
            vec![
                "seg0".to_string(),
                "seg1".to_string(),
                "seg2".to_string(),
                "seg3".to_string(),
            ],
            "embedding",
            &IndexAlgorithm::hnsw_tq8(),
            4,
            0,
            0,
            8_000,
        )
        .unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let saved_paths = built
            .save(store.clone(), "idx/allow_cluster.puffin")
            .await
            .unwrap();
        let remote = Arc::new(
            ClusterIndex::load_sharded(store.clone(), &saved_paths, "embedding", 1)
                .await
                .unwrap(),
        );

        // Allow only rows in segment 3 (the farthest cluster from query [0.0; dim]).
        let mut bm3 = RoaringBitmap::new();
        bm3.insert(60);
        bm3.insert(61);
        bm3.insert(62);
        let mut by_seg = HashMap::new();
        by_seg.insert(3u32, bm3);
        let allow = ClusterRowFilter::Allow(ClusterDeleteSet::from_segment_bitmaps(by_seg, 888));

        let query = vec![0.0f32; dim];
        let hits = remote
            .search_async_with_mode_and_filter(
                &store,
                &query,
                3,
                2,
                None,
                ClusterSearchMode::Auto,
                Some(&allow),
            )
            .await
            .unwrap();
        assert_eq!(hits.len(), 3);
        assert!(hits.iter().all(|h| h.segment_id == "seg3"));

        // ONLY the single matching cluster should have hydrated a `Codes` blob!
        let codes_cached = (0..4usize)
            .filter(|&cid| remote.cache.contains_key(&ClusterCacheKey::Codes(cid)))
            .count();
        assert_eq!(
            codes_cached, 1,
            "zero-match clusters must not download codes blobs, got {codes_cached}"
        );
        assert_eq!(remote.allow_mask_cache.lock().unwrap().len(), 1);
    }

    /// Wrap a single blob in a minimal Puffin container for reader tests.
    fn wrap_blob(blob_type: &str, data: &[u8]) -> Bytes {
        let mut writer = PuffinWriter::new(Cursor::new(Vec::new())).unwrap();
        writer
            .add_blob(
                blob_type.to_string(),
                Vec::new(),
                0,
                1,
                data,
                HashMap::new(),
            )
            .unwrap();
        Bytes::from(writer.finish().unwrap().into_inner())
    }
}
