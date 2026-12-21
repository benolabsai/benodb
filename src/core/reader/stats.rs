// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Counters for the candidate rerank read path.
//!
//! A claim that sparse `RowSelection` skips work rather than filtering after
//! the read cannot be checked from wall clock time alone: a filter and a skip
//! can produce the same latency on a warm cache. These counters record what the
//! reader was asked for (`ROWS_SELECTED`), what it actually emitted
//! (`ROWS_DECODED`), and how many row groups it opened. If the decoded count
//! tracks the selected count, the reader materialised the candidates and
//! nothing else. If it tracks the file row count, the selection is decorative
//! and the I/O claim is false.
//!
//! The counters are process wide atomics, reset by the benchmark harness before
//! each pass through `bdb.reset_reader_stats()`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Segment reads that reached the candidate read path.
pub static READS: AtomicU64 = AtomicU64::new(0);
/// Rows in the file, summed over the reads.
pub static ROWS_REQUESTED: AtomicU64 = AtomicU64::new(0);
/// Rows the `RowSelection` asked for.
pub static ROWS_SELECTED: AtomicU64 = AtomicU64::new(0);
/// Rows the reader actually emitted, before equality deletes are applied.
pub static ROWS_DECODED: AtomicU64 = AtomicU64::new(0);
/// Row groups opened, summed over the reads.
pub static ROW_GROUPS_READ: AtomicU64 = AtomicU64::new(0);
/// Row groups available in the files that were read.
pub static ROW_GROUPS_TOTAL: AtomicU64 = AtomicU64::new(0);

// Cluster-file counters for the object-store path. On a remote store the table
// tier's `search` is synchronous, so a query's probe clusters are fetched ahead
// of it (`hydrate_for_query`) with one coalesced ranged GET per shard span. What
// that costs is requests and bytes, not latency: an object store bills per
// request and per byte, and a cache miss is the only thing that produces either.
// Without these counters a request-count claim is an inference from egress.
/// Range GETs issued to fetch cluster bytes.
pub static CLUSTER_RANGE_GETS: AtomicU64 = AtomicU64::new(0);
/// Bytes those range GETs returned.
pub static CLUSTER_RANGE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Probe clusters served from the cache without a fetch.
///
/// Counted on both read paths: the object-store hydration path and the local
/// `get_codes` lookup. A local table that reports zero here is uninstrumented,
/// not cacheless.
pub static CLUSTER_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
/// Vectors in the clusters a query actually scanned, summed over queries.
///
/// This is the coverage denominator that a probe count cannot supply. Two
/// clusterings of the same corpus can have very different cluster sizes, so
/// `nprobe = 16` examines a different number of vectors under each; recall at
/// equal `nprobe` therefore compares two different amounts of work. Recall at
/// equal `CLUSTER_CORPUS_ROWS` compares the same amount of work.
pub static CLUSTER_CORPUS_ROWS: AtomicU64 = AtomicU64::new(0);
/// Clusters resident in the cache after the most recent hydration (a gauge).
pub static CLUSTER_CACHE_ENTRIES: AtomicU64 = AtomicU64::new(0);
/// Weighed KiB the cache holds after the most recent hydration (a gauge).
///
/// Compared against [`CLUSTER_CACHE_ENTRIES`] this gives the cache's own view of
/// an entry's size, which is what decides how many clusters the budget can
/// retain. Compared against [`CLUSTER_RANGE_BYTES`] it says whether that view
/// agrees with the bytes the store actually returned.
pub static CLUSTER_CACHE_WEIGHTED_KIB: AtomicU64 = AtomicU64::new(0);
/// Codes blobs inserted into the cache on a miss.
///
/// Counted on both read paths: a ranged read that hydrated the blob, and a local
/// `get_codes` miss that parsed it out of the shard mapping. Together with
/// [`CLUSTER_CODES_FILL_SKIPS`] this says whether the cache is actually being
/// populated when the shard is read. A cache whose budget sits unused while the
/// same spans refault is a population bug, not a budget bug.
pub static CLUSTER_CODES_FILLS: AtomicU64 = AtomicU64::new(0);
/// Codes blobs that were read but not cached because the fetched span did not
/// cover the blob.
///
/// This is the diagnostic for a coordinate space mismatch between the coalesced
/// prefetch span and the blob offsets recorded in the shard directory: it is
/// silent, costs no request of its own, and converts every later query into a
/// fresh read of the same bytes.
pub static CLUSTER_CODES_FILL_SKIPS: AtomicU64 = AtomicU64::new(0);
/// Bytes of a probed codes span that `mincore` reported as already resident.
///
/// Behind `BDB_INDEX_RESIDENCY_PROBE=1`, because it costs one syscall per probed
/// cluster. Paired with [`CLUSTER_SPAN_FAULT_BYTES`], it says how much of the
/// codes a query must actually fetch: resident bytes need no I/O at all, and the
/// fault bytes are the demand a streaming reader would issue as large reads
/// instead of letting them arrive as 4 KiB page faults.
pub static CLUSTER_SPAN_RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes of a probed codes span that were not resident, i.e. the real demand.
pub static CLUSTER_SPAN_FAULT_BYTES: AtomicU64 = AtomicU64::new(0);
/// Codes blobs warmed with explicit sequential reads instead of single page faults.
///
/// Controlled by `BDB_CLUSTER_STREAMING` (enabled by default; set `0` to
/// disable). On a device that serves 4 KiB requests at about 20,000 IOPS, one
/// coalesced read replaces `len / 4096` faults and takes the request size from
/// a page to megabytes, which is the whole point.
pub static CLUSTER_STREAM_READS: AtomicU64 = AtomicU64::new(0);
/// Bytes those explicit reads fetched.
pub static CLUSTER_STREAM_BYTES: AtomicU64 = AtomicU64::new(0);
/// Codes blobs skipped the read because `mincore` said the span was resident.
///
/// This is the hybrid's value: a pure streaming reader would fetch these bytes
/// again, and the count says how much of the demand the mapping already serves.
pub static CLUSTER_STREAM_RESIDENT_SKIPS: AtomicU64 = AtomicU64::new(0);
/// Codes blobs that fell back to the mapping because the read failed.
pub static CLUSTER_STREAM_FALLBACKS: AtomicU64 = AtomicU64::new(0);

// -------------------------------------------------------------------------
// Query work counters (graph / codes / candidates / exact rerank)
// -------------------------------------------------------------------------
//
// Latency alone cannot say why a query got slower: a graph traversal that
// visits twice as many nodes and a quantized scan that decodes twice as many
// codes can produce the same p50 on a warm cache. These counters are the work
// actually performed by the retrieval stages, reset with the rest of
// `ReaderCounters` before a measured pass.

/// HNSW graph nodes expanded (popped from the candidate set) during traversal.
pub static GRAPH_NODES_VISITED: AtomicU64 = AtomicU64::new(0);
/// Distance evaluations performed during HNSW graph traversal.
pub static GRAPH_DISTANCE_EVALS: AtomicU64 = AtomicU64::new(0);
/// Quantized vector codes decoded and scored by the cluster index.
pub static CODES_DECODED: AtomicU64 = AtomicU64::new(0);
/// Candidates produced by the ANN stage before the final top-k truncation.
pub static CANDIDATES_PRODUCED: AtomicU64 = AtomicU64::new(0);
/// Exact float32 distance evaluations (Parquet rerank and unquantized fallback).
pub static EXACT_DISTANCE_EVALS: AtomicU64 = AtomicU64::new(0);

/// A consistent read of every counter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReaderCounters {
    pub reads: u64,
    pub rows_requested: u64,
    pub rows_selected: u64,
    pub rows_decoded: u64,
    pub row_groups_read: u64,
    pub row_groups_total: u64,
    pub cluster_range_gets: u64,
    pub cluster_range_bytes: u64,
    pub cluster_cache_hits: u64,
    pub cluster_corpus_rows: u64,
    pub cluster_cache_entries: u64,
    pub cluster_cache_weighted_kib: u64,
    pub cluster_codes_fills: u64,
    pub cluster_codes_fill_skips: u64,
    pub cluster_span_resident_bytes: u64,
    pub cluster_span_fault_bytes: u64,
    pub cluster_stream_reads: u64,
    pub cluster_stream_bytes: u64,
    pub cluster_stream_resident_skips: u64,
    pub cluster_stream_fallbacks: u64,
    pub graph_nodes_visited: u64,
    pub graph_distance_evals: u64,
    pub codes_decoded: u64,
    pub candidates_produced: u64,
    pub exact_distance_evals: u64,
}

impl ReaderCounters {
    /// Load every counter with relaxed ordering.
    ///
    /// Relaxed is sufficient because the harness reads these after the pass has
    /// completed and the threads have joined; there is no concurrent consumer
    /// that needs a happens before edge on an individual counter.
    pub fn load() -> Self {
        Self {
            reads: READS.load(Ordering::Relaxed),
            rows_requested: ROWS_REQUESTED.load(Ordering::Relaxed),
            rows_selected: ROWS_SELECTED.load(Ordering::Relaxed),
            rows_decoded: ROWS_DECODED.load(Ordering::Relaxed),
            row_groups_read: ROW_GROUPS_READ.load(Ordering::Relaxed),
            row_groups_total: ROW_GROUPS_TOTAL.load(Ordering::Relaxed),
            cluster_range_gets: CLUSTER_RANGE_GETS.load(Ordering::Relaxed),
            cluster_range_bytes: CLUSTER_RANGE_BYTES.load(Ordering::Relaxed),
            cluster_cache_hits: CLUSTER_CACHE_HITS.load(Ordering::Relaxed),
            cluster_corpus_rows: CLUSTER_CORPUS_ROWS.load(Ordering::Relaxed),
            cluster_cache_entries: CLUSTER_CACHE_ENTRIES.load(Ordering::Relaxed),
            cluster_cache_weighted_kib: CLUSTER_CACHE_WEIGHTED_KIB.load(Ordering::Relaxed),
            cluster_codes_fills: CLUSTER_CODES_FILLS.load(Ordering::Relaxed),
            cluster_codes_fill_skips: CLUSTER_CODES_FILL_SKIPS.load(Ordering::Relaxed),
            cluster_span_resident_bytes: CLUSTER_SPAN_RESIDENT_BYTES.load(Ordering::Relaxed),
            cluster_span_fault_bytes: CLUSTER_SPAN_FAULT_BYTES.load(Ordering::Relaxed),
            cluster_stream_reads: CLUSTER_STREAM_READS.load(Ordering::Relaxed),
            cluster_stream_bytes: CLUSTER_STREAM_BYTES.load(Ordering::Relaxed),
            cluster_stream_resident_skips: CLUSTER_STREAM_RESIDENT_SKIPS.load(Ordering::Relaxed),
            cluster_stream_fallbacks: CLUSTER_STREAM_FALLBACKS.load(Ordering::Relaxed),
            graph_nodes_visited: GRAPH_NODES_VISITED.load(Ordering::Relaxed),
            graph_distance_evals: GRAPH_DISTANCE_EVALS.load(Ordering::Relaxed),
            codes_decoded: CODES_DECODED.load(Ordering::Relaxed),
            candidates_produced: CANDIDATES_PRODUCED.load(Ordering::Relaxed),
            exact_distance_evals: EXACT_DISTANCE_EVALS.load(Ordering::Relaxed),
        }
    }

    /// Zero every counter.
    pub fn reset() {
        for counter in [
            &READS,
            &ROWS_REQUESTED,
            &ROWS_SELECTED,
            &ROWS_DECODED,
            &ROW_GROUPS_READ,
            &ROW_GROUPS_TOTAL,
            &CLUSTER_RANGE_GETS,
            &CLUSTER_RANGE_BYTES,
            &CLUSTER_CACHE_HITS,
            &CLUSTER_CORPUS_ROWS,
            &CLUSTER_CACHE_ENTRIES,
            &CLUSTER_CACHE_WEIGHTED_KIB,
            &CLUSTER_CODES_FILLS,
            &CLUSTER_CODES_FILL_SKIPS,
            &CLUSTER_SPAN_RESIDENT_BYTES,
            &CLUSTER_SPAN_FAULT_BYTES,
            &CLUSTER_STREAM_READS,
            &CLUSTER_STREAM_BYTES,
            &CLUSTER_STREAM_RESIDENT_SKIPS,
            &CLUSTER_STREAM_FALLBACKS,
            &GRAPH_NODES_VISITED,
            &GRAPH_DISTANCE_EVALS,
            &CODES_DECODED,
            &CANDIDATES_PRODUCED,
            &EXACT_DISTANCE_EVALS,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }

    /// Fraction of the file the reader emitted, when the read had any rows.
    pub fn decoded_fraction(&self) -> Option<f64> {
        if self.rows_requested == 0 {
            return None;
        }
        Some(self.rows_decoded as f64 / self.rows_requested as f64)
    }
}

/// Whether the reader is allowed to build a page skipping `RowSelection`.
///
/// `BDB_READER_SKIP=0` forces a full selection, which is the control arm for
/// the rerank I/O ablation: same quantizer, same projection, same candidate
/// count, but every row group read to the end. Read once per process so a run
/// cannot drift between arms mid pass.
pub fn skip_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("BDB_READER_SKIP")
            .map(|value| value.trim() != "0")
            .unwrap_or(true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_reset_roundtrip() {
        ReaderCounters::reset();
        READS.fetch_add(2, Ordering::Relaxed);
        ROWS_REQUESTED.fetch_add(1_000, Ordering::Relaxed);
        ROWS_SELECTED.fetch_add(40, Ordering::Relaxed);
        ROWS_DECODED.fetch_add(40, Ordering::Relaxed);
        ROW_GROUPS_READ.fetch_add(1, Ordering::Relaxed);
        ROW_GROUPS_TOTAL.fetch_add(5, Ordering::Relaxed);

        let snapshot = ReaderCounters::load();
        assert_eq!(snapshot.reads, 2);
        assert_eq!(snapshot.rows_selected, 40);
        assert_eq!(snapshot.rows_decoded, 40);
        assert_eq!(snapshot.rows_decoded, snapshot.rows_selected);
        assert_eq!(snapshot.decoded_fraction(), Some(0.04));

        ReaderCounters::reset();
        assert_eq!(ReaderCounters::load(), ReaderCounters::default());
        assert_eq!(ReaderCounters::default().decoded_fraction(), None);
    }

    #[test]
    fn query_work_counters_roundtrip() {
        ReaderCounters::reset();
        GRAPH_NODES_VISITED.fetch_add(7, Ordering::Relaxed);
        GRAPH_DISTANCE_EVALS.fetch_add(21, Ordering::Relaxed);
        CODES_DECODED.fetch_add(100, Ordering::Relaxed);
        CANDIDATES_PRODUCED.fetch_add(40, Ordering::Relaxed);
        EXACT_DISTANCE_EVALS.fetch_add(40, Ordering::Relaxed);

        let snapshot = ReaderCounters::load();
        assert_eq!(snapshot.graph_nodes_visited, 7);
        assert_eq!(snapshot.graph_distance_evals, 21);
        assert_eq!(snapshot.codes_decoded, 100);
        assert_eq!(snapshot.candidates_produced, 40);
        assert_eq!(snapshot.exact_distance_evals, 40);

        ReaderCounters::reset();
        assert_eq!(ReaderCounters::load(), ReaderCounters::default());
    }
}
