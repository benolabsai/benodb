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
