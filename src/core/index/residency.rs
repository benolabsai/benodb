// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Shared residency helpers for memory-mapped index containers.
//!
//! `bytes::Bytes::from_owner` needs `AsRef<[u8]>`, which `Arc<memmap2::Mmap>`
//! does not implement. [`MmapOwner`] supplies it and keeps the mapping alive as
//! long as any slice derived from it is held, so a mapped index stays
//! zero-copy and evictable instead of being copied into anonymous memory.
//! Both the table-level [`super::cluster_index`] and the per-segment
//! [`super::hnsw_ivf`] loaders use these helpers.

use std::sync::Arc;

/// Owns a memory map so `bytes::Bytes` can alias it without copying.
pub(crate) struct MmapOwner(pub(crate) Arc<memmap2::Mmap>);

impl AsRef<[u8]> for MmapOwner {
    fn as_ref(&self) -> &[u8] {
        self.0.as_ref().as_ref()
    }
}

/// Alias a memory map as [`bytes::Bytes`] without copying.
pub(crate) fn bytes_from_mmap(mmap: Arc<memmap2::Mmap>) -> bytes::Bytes {
    bytes::Bytes::from_owner(MmapOwner(mmap))
}

// ---------------------------------------------------------------------------
// mincore residency probe + coalesced warm spans (shared by index families)
// ---------------------------------------------------------------------------

/// Gap below which two byte ranges are merged into one read.
///
/// A cluster's graph and its node metadata are separate Puffin blobs, and
/// adjacent clusters sit next to each other inside a shard, so one query often
/// wants ranges a few KiB apart. Reading the gap is cheaper than asking for it
/// separately: locally the cost is the syscall and the queue slot, and on S3 it
/// is the per-request charge plus a round trip. 256 KiB of slack against a 2 MiB
/// cluster payload is at most 12% of extra bytes for one fewer request.
pub(crate) const PREFETCH_MERGE_GAP: usize = 256 * 1024;
/// Merge byte ranges into the fewest spans that cover them.
///
/// Ranges are sorted by offset and extended while the next starts within
/// `max_gap` of the current span's end; overlaps collapse to their union.
/// Zero-length ranges are dropped, since they cover nothing and would otherwise
/// produce a spurious span at offset 0.
pub(crate) fn coalesce_spans(
    mut spans: Vec<(usize, usize)>,
    max_gap: usize,
) -> Vec<(usize, usize)> {
    spans.retain(|(_, len)| *len > 0);
    spans.sort_unstable_by_key(|(offset, _)| *offset);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (offset, len) in spans {
        match merged.last_mut() {
            Some((start, cur_len)) if offset <= *start + *cur_len + max_gap => {
                let end = (offset + len).max(*start + *cur_len);
                *cur_len = end - *start;
            }
            _ => merged.push((offset, len)),
        }
    }
    merged
}
/// Residency breakdown and coalesced non-resident runs for a mapped slice.
#[cfg(unix)]
pub(crate) struct SpanResidency {
    pub(crate) resident_bytes: u64,
    pub(crate) fault_bytes: u64,
    pub(crate) missing_runs: Vec<(usize, usize)>,
}
/// Cached OS page size in bytes.
#[cfg(unix)]
pub(crate) fn os_page_size() -> Option<usize> {
    static PAGE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        // SAFETY: sysconf has no preconditions and only reports a constant.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        (page_size > 0).then_some(page_size as usize)
    })
}
/// Resident and non-resident bytes of a mapped slice, plus coalesced file runs
/// for any non-resident pages when `collect_runs` is true.
///
/// Uses a small stack buffer up to 1 MiB (256 x 4 KiB pages) so resident
/// probes on small clusters avoid heap allocations altogether.
#[cfg(unix)]
pub(crate) fn probe_span_residency(
    slice: &[u8],
    file_off: usize,
    collect_runs: bool,
) -> Option<SpanResidency> {
    let len = slice.len();
    if len == 0 {
        return None;
    }
    let page = os_page_size()?;
    let base = slice.as_ptr() as usize;
    let start = base & !(page - 1);
    let end = base.checked_add(len)?.checked_add(page - 1)? & !(page - 1);
    let span = end.checked_sub(start)?;
    if span == 0 {
        return None;
    }
    let pages = span / page;
    let mut stack = [0u8; 256];
    let mut heap = Vec::new();
    let status: &mut [u8] = if pages <= stack.len() {
        &mut stack[..pages]
    } else {
        heap.resize(pages, 0);
        &mut heap[..]
    };
    // SAFETY: `start` is page aligned, `span` covers whole pages inside the
    // mapping, and mincore writes exactly one status byte per page. The vector
    // parameter is `*mut c_uchar` on Linux and `*mut c_char` on Apple/BSD, so
    // the cast follows the target.
    #[cfg(target_os = "macos")]
    let vec_ptr = status.as_mut_ptr() as *mut libc::c_char;
    #[cfg(not(target_os = "macos"))]
    let vec_ptr = status.as_mut_ptr() as *mut libc::c_uchar;
    let rc = unsafe { libc::mincore(start as *mut libc::c_void, span, vec_ptr) };
    if rc != 0 {
        return None;
    }
    let resident = status.iter().filter(|s| **s & 1 == 1).count() as u64;
    let total = pages as u64;
    let fault_pages = total - resident;
    let missing_runs = if collect_runs && fault_pages > 0 {
        let mut raw_runs = Vec::new();
        let mut i = 0;
        while i < pages {
            if status[i] & 1 == 1 {
                i += 1;
                continue;
            }
            let run_start = i;
            while i < pages && status[i] & 1 == 0 {
                i += 1;
            }
            let page_start_va = start + run_start * page;
            let page_end_va = start + i * page;
            let rel_start = page_start_va.saturating_sub(base);
            let rel_end = page_end_va.saturating_sub(base).min(len);
            if rel_end > rel_start {
                raw_runs.push((file_off + rel_start, rel_end - rel_start));
            }
        }
        coalesce_spans(raw_runs, PREFETCH_MERGE_GAP)
    } else {
        Vec::new()
    };
    Some(SpanResidency {
        resident_bytes: resident * page as u64,
        fault_bytes: fault_pages * page as u64,
        missing_runs,
    })
}

/// Whether `BDB_INDEX_RESIDENCY_PROBE` is enabled (cached per process).
///
/// Off by default: one `mincore` syscall per probed span. Shared so every index
/// family gates the probe the same way the cluster index does.
#[cfg(unix)]
pub(crate) fn residency_probe_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("BDB_INDEX_RESIDENCY_PROBE")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes"
                )
            })
            .unwrap_or(false)
    })
}

/// Probe a mapped slice at `file_off` and add its resident / fault bytes to the
/// process-wide residency counters (the same counters the cluster-index probe
/// charges), recording whether the mapping is already in the page cache.
#[cfg(unix)]
pub(crate) fn record_span_residency(slice: &[u8], file_off: usize) {
    if let Some(residency) = probe_span_residency(slice, file_off, false) {
        use std::sync::atomic::Ordering;
        crate::core::reader::stats::CLUSTER_SPAN_RESIDENT_BYTES
            .fetch_add(residency.resident_bytes, Ordering::Relaxed);
        crate::core::reader::stats::CLUSTER_SPAN_FAULT_BYTES
            .fetch_add(residency.fault_bytes, Ordering::Relaxed);
    }
}
