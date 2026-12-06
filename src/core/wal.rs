// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use anyhow::Context;
use anyhow::Result;
use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use arrow::record_batch::RecordBatch;
use object_store::ObjectStoreExt as _;
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

static WAL_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_wal_filename(dir: &Path) -> PathBuf {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = WAL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    dir.join(format!("log_{:020}_{:06}_{:08}.arrow", ts, pid, seq))
}

/// Flush directory metadata so preceding renames and unlinks survive host power loss.
pub(crate) fn sync_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        match File::open(dir) {
            Ok(d) => {
                if let Err(e) = d.sync_all() {
                    if e.kind() != std::io::ErrorKind::InvalidInput {
                        return Err(e.into());
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct WalSegmentEntry {
    path: PathBuf,
    txs: HashSet<uuid::Uuid>,
    has_untagged: bool,
}

#[derive(Debug, Default)]
struct WalSegmentRegistry {
    active: Option<WalSegmentEntry>,
    sealed: Vec<WalSegmentEntry>,
}

impl WalSegmentRegistry {
    /// Number of sealed segments currently retained.
    fn sealed_count(&self) -> usize {
        self.sealed.len()
    }

    /// Total on-disk bytes held by sealed segments. Missing files count as 0
    /// bytes; they are pruned by the next `prune_committed_segments` pass.
    fn sealed_bytes(&self) -> u64 {
        self.sealed
            .iter()
            .filter_map(|e| std::fs::metadata(&e.path).ok())
            .map(|m| m.len())
            .sum()
    }
}

/// Publish the sealed-segment backlog gauges.
///
/// Called whenever the sealed set changes (seal, recover, prune, truncate) so
/// an operator scraping between commits still sees the current backlog. The
/// registry lock is held by every caller, so this must stay cheap: it only
/// stats the sealed files, which are few (one per WAL rotation not yet pruned).
fn observe_wal_backlog(reg: &WalSegmentRegistry) {
    use crate::telemetry::metrics::{WAL_SEALED_SEGMENTS_GAUGE, WAL_UNPRUNED_BYTES_GAUGE};
    WAL_SEALED_SEGMENTS_GAUGE.set(reg.sealed_count() as i64);
    WAL_UNPRUNED_BYTES_GAUGE.set(reg.sealed_bytes() as i64);
}

/// Durable copy of the write-ahead log for a table that lives in an object store.
///
/// The local WAL directory is staging: it is what the Arrow writer appends to
/// and what compaction rewrites. It survives a process crash and nothing else.
/// When the table itself lives in an object store, a write that was
/// acknowledged has to exist in that store too, or losing the host discards
/// writes the client was told were durable. A local WAL is therefore not a
/// valid primary for a remote table.
///
/// Each sync barrier uploads the batches it is about to acknowledge as one
/// immutable Arrow IPC *file* under `_wal/<segment>/part-<seq>.arrow`. Parts are
/// written once and never appended to, so recovery needs no torn-tail handling.
/// Replay prefers the local copy of a segment and falls back to the parts only
/// for a segment name with no local file, which is exactly the host-loss case:
/// staging is gone, the bucket is not.
pub(crate) struct WalMirror {
    store: Arc<dyn object_store::ObjectStore>,
    prefix: object_store::path::Path,
    /// Generation the next upload writes into. Compaction moves it forward; it
    /// is cached here because uploads and compaction both run on the WAL worker.
    generation: AtomicU64,
    next_part: AtomicU64,
    /// Staging instance this mirror belongs to; every key is scoped to it.
    instance: String,
    /// Transactions carried by each part this process uploaded.
    ///
    /// A part can only be reclaimed once every transaction it carries is
    /// committed. Reclaiming at commit time — rather than when the local segment
    /// happens to be pruned — is what keeps a committed batch from being
    /// downloaded and replayed by a process that starts afterwards.
    part_txs: parking_lot::Mutex<HashMap<object_store::path::Path, HashSet<uuid::Uuid>>>,
    /// Writer lease time-to-live, in seconds.
    lease_ttl_secs: u64,
    /// This incarnation's owner token and the fencing epoch it holds.
    owner_token: String,
    lease_epoch: AtomicU64,
    /// The e_tag of this writer's last successful lease write; `None` before
    /// the first acquisition.
    lease_etag: parking_lot::Mutex<Option<String>>,
    /// Set when this writer loses its lease: uploads and publication are
    /// rejected from then on.
    fenced: AtomicBool,
    /// Unix-second timestamp of the last successful lease renewal, used to
    /// throttle the worker's periodic heartbeat for an idle writer.
    last_lease_refresh: AtomicU64,
    /// Leases this writer claimed from abandoned namespaces during recovery,
    /// keyed by instance id. The worker heartbeats them alongside its own:
    /// without that, a claimed namespace's lease would expire while the
    /// claimant is still alive, and another writer would re-claim and
    /// re-recover it.
    claimed_leases: parking_lot::Mutex<HashMap<String, ClaimedLease>>,
}

/// One claimed abandoned namespace's lease state.
#[derive(Debug, Clone)]
struct ClaimedLease {
    etag: Option<String>,
    epoch: u64,
}

/// The outcome of one abandoned-writer recovery pass.
#[derive(Debug, Default)]
pub struct AbandonedRecovery {
    /// Segments materialized into this writer's staging.
    pub segments: usize,
    /// The namespaces claimed during the pass, with the fencing epochs their
    /// leases now hold. The caller publishes these into the manifest's
    /// `benodb.wal_fences` map, which is what fences the previous owner at
    /// the publication boundary.
    pub claims: Vec<(String, u64)>,
}

/// One uploaded part: its sequence number and its object key.
type MirroredPart = (u64, object_store::path::Path);

/// Key holding the published generation.
const CURRENT_GENERATION_OBJECT: &str = "CURRENT";

/// Object holding a writer namespace's lease: the owner token, the fencing
/// epoch, and the last heartbeat, as JSON.
const WRITER_LEASE_OBJECT: &str = "LEASE";

/// Directory holding a namespace's recovery-intent records, one per claimant
/// and epoch, written before the lease CAS and never overwritten.
const RECOVERY_RECORDS_DIR: &str = "RECOVERY";

/// The key of one recovery-intent record: immutable per claimant and epoch,
/// so concurrent claimants of the same expired lease never overwrite one
/// another's durable state.
fn recovery_record_key(
    base: &object_store::path::Path,
    claimant: &str,
    epoch: u64,
) -> object_store::path::Path {
    base.clone()
        .join(RECOVERY_RECORDS_DIR)
        .clone()
        .join(format!("{claimant}-{epoch}.json"))
}

/// A writer namespace's lease.
///
/// `owner` is a per-incarnation token: two processes on one staging path
/// cannot both hold the lease, and a resumed writer whose lease was taken
/// over while it was paused fails its next renewal and is fenced. `epoch`
/// increments on every takeover, so ownership order is monotonic. The lease
/// is written with e_tag-conditional puts: acquisition uses `Create`, renewal
/// and takeover use `Update` against the etag they read, so a stale writer's
/// renewal fails once another writer holds the lease.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct WalLease {
    owner: String,
    epoch: u64,
    heartbeat: u64,
}

fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Writer lease time-to-live, in seconds. Resolved once per process; the
/// parser and its documentation live here next to the lease protocol.
fn wal_lease_ttl_secs() -> u64 {
    std::env::var("BDB_WAL_LEASE_TTL_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&v| v >= 1)
        .unwrap_or(120)
}

/// Stable identifier for one staging directory.
///
/// The mirror is scoped to the *staging instance*, not to the table. Two
/// processes writing the same table each have their own staging directory, and
/// neither may recover the other's in-flight work: doing so replays a live
/// writer's uncommitted batches here, and they get committed twice. A restart on
/// the same staging path keeps the same identifier, which is exactly the case
/// recovery exists for. FNV-1a keeps it deterministic and filesystem-safe.
pub fn instance_id_for_staging(dir: &Path) -> String {
    let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in canonical.to_string_lossy().as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("i{hash:016x}")
}

impl WalMirror {
    pub(crate) fn new(
        store: Arc<dyn object_store::ObjectStore>,
        prefix: object_store::path::Path,
        instance: String,
    ) -> Self {
        Self {
            store,
            prefix,
            instance,
            generation: AtomicU64::new(0),
            // Seed from the clock so parts written by successive processes into
            // the same generation never collide, and still sort in write order.
            next_part: AtomicU64::new(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0),
            ),
            lease_ttl_secs: wal_lease_ttl_secs(),
            owner_token: uuid::Uuid::new_v4().to_string(),
            lease_epoch: AtomicU64::new(0),
            lease_etag: parking_lot::Mutex::new(None),
            fenced: AtomicBool::new(false),
            last_lease_refresh: AtomicU64::new(0),
            claimed_leases: parking_lot::Mutex::new(HashMap::new()),
            part_txs: parking_lot::Mutex::new(HashMap::new()),
        }
    }

    /// Root of one staging instance's mirror state.
    ///
    /// The pointer and every generation live under it, so a compaction by one
    /// writer cannot move another writer's recovery namespace: three identities
    /// (table, instance, generation) nest instead of sharing a global pointer.
    fn instance_base(&self) -> object_store::path::Path {
        self.prefix
            .clone()
            .join("instances")
            .clone()
            .join(self.instance.as_str())
    }

    fn generation_root(&self, generation: u64) -> object_store::path::Path {
        self.instance_base()
            .clone()
            .join(format!("g{generation:012}"))
    }

    fn current_key(&self) -> object_store::path::Path {
        self.instance_base().clone().join(CURRENT_GENERATION_OBJECT)
    }

    fn part_key(&self, generation: u64, segment_name: &str, seq: u64) -> object_store::path::Path {
        self.generation_root(generation)
            .clone()
            .join(segment_name)
            .clone()
            .join(format!("part-{seq:020}.arrow"))
    }

    /// Upload `batches` as immutable parts of their owning segments in the
    /// current generation.
    ///
    /// Each entry carries the staging segment the batch was written to, so a
    /// part lands under the segment that owns it and pruning one segment
    /// reclaims exactly its own parts. Within a segment, batches are grouped
    /// by exact schema: an IPC file carries a single schema, and the
    /// per-batch transaction tags live in that schema's metadata, so encoding
    /// batches with different tags under the first batch's schema would
    /// homogenize their identities, and recovery's dedup by
    /// `(tx_id, sequence)` would then drop every batch but the first.
    ///
    /// The caller only treats a write as acknowledged after this returns
    /// `Ok`: the object store, not staging, is what makes it durable.
    ///
    /// Consistency contract: the two ownership checks (before the writes and
    /// after them) bound the takeover race only if a completed part PUT is
    /// visible to a recovery listing that starts afterwards — read-after-
    /// write and list consistency for completed puts. Every backend
    /// `create_object_store` supports is required to provide this: S3 has
    /// offered strong read-after-write and list consistency since December
    /// 2020, Azure Blob and GCS provide it, and the in-memory and local
    /// filesystem stores are trivially consistent. A backend without that
    /// guarantee would need an explicit upload-completion watermark in the
    /// recovery protocol instead of the two-check protocol.
    async fn upload(&self, batches: &[(String, RecordBatch)]) -> Result<()> {
        if batches.is_empty() {
            return Ok(());
        }
        // Verify ownership on every barrier: a writer that lost its lease to
        // another writer's takeover is fenced, and its uploads are rejected.
        // The check is a read, not a write, so a store that fails a fraction
        // of writes cannot starve the barrier; lease freshness itself is the
        // worker heartbeat's job, and the publication boundary re-verifies
        // ownership before any manifest commit lands.
        self.verify_lease_owner().await?;
        let generation = self.generation.load(Ordering::Relaxed);
        let mut groups: Vec<(String, SchemaRef, Vec<RecordBatch>)> = Vec::new();
        for (segment, batch) in batches {
            let schema = batch.schema();
            if let Some((_, _, group)) = groups
                .iter_mut()
                .find(|(s, sch, _)| s == segment && sch.as_ref() == schema.as_ref())
            {
                group.push(batch.clone());
            } else {
                groups.push((segment.clone(), schema, vec![batch.clone()]));
            }
        }
        for (segment, _, group) in groups {
            let seq = self.next_part.fetch_add(1, Ordering::Relaxed);
            let key = self.part_key(generation, &segment, seq);
            let bytes = encode_wal_part(&group)?;
            self.store
                .put(&key, bytes.into())
                .await
                .with_context(|| format!("upload WAL part for segment '{segment}'"))?;
            // A per-part summary of the transaction identities the part
            // carries. Recovery compares it against the local segment without
            // downloading the parts themselves; a part whose summary is
            // missing or unparseable is decoded in full instead. A failed
            // summary upload fails the whole upload, so an acknowledged part
            // always has its summary.
            let summary_key = sidecar_key(&key);
            self.store
                .put(&summary_key, encode_part_summary(&group).into())
                .await
                .with_context(|| format!("upload WAL part summary for segment '{segment}'"))?;
            let txs: HashSet<uuid::Uuid> = group
                .iter()
                .filter_map(|b| extract_wal_tx(b).map(|hdr| hdr.tx_id))
                .collect();
            if !txs.is_empty() {
                self.part_txs.lock().insert(key, txs);
            }
        }
        // Post-upload ownership check, immediately before the caller may
        // acknowledge the barrier. The pre-upload check and the writes are
        // not atomic: a takeover that lands between them means another
        // writer is listing this namespace and copying its parts right now,
        // and a part uploaded after its listing would be acknowledged while
        // missing from the takeover's recovered copy. Re-verifying after the
        // writes closes that window under the object store's read-after-write
        // and list consistency for completed puts.
        self.verify_lease_owner().await?;
        Ok(())
    }

    /// List every part of one generation, grouped by segment and ordered.
    async fn list_parts_of(
        &self,
        generation: u64,
    ) -> Result<std::collections::BTreeMap<String, Vec<MirroredPart>>> {
        self.group_parts(Some(&self.generation_root(generation)))
            .await
    }

    /// Group parts under one prefix (a generation root, or the mirror prefix for
    /// the flat layout written before generations existed).
    async fn group_parts(
        &self,
        under: Option<&object_store::path::Path>,
    ) -> Result<std::collections::BTreeMap<String, Vec<MirroredPart>>> {
        let mut grouped: std::collections::BTreeMap<String, Vec<MirroredPart>> =
            std::collections::BTreeMap::new();
        let mut stream = self.store.list(under);
        loop {
            match futures::TryStreamExt::try_next(&mut stream).await {
                Ok(Some(meta)) => {
                    let segments: Vec<String> = meta
                        .location
                        .parts()
                        .map(|p| p.as_ref().to_string())
                        .collect();
                    // `<prefix…>/<segment>/part-<seq>.arrow`. The mirror prefix is
                    // the table root plus `_wal`, so it holds more than one
                    // component; keying off the first two silently parsed every
                    // object of a prefixed table as "not a part".
                    if segments.len() < 2 {
                        continue;
                    }
                    let name = segments[segments.len() - 2].clone();
                    let file = segments[segments.len() - 1].clone();
                    let Some(seq) = file
                        .strip_prefix("part-")
                        .and_then(|s| s.strip_suffix(".arrow"))
                        .and_then(|s| s.parse::<u64>().ok())
                    else {
                        continue;
                    };
                    grouped
                        .entry(name)
                        .or_default()
                        .push((seq, meta.location.clone()));
                }
                Ok(None) => break,
                Err(object_store::Error::NotFound { .. }) => break,
                Err(e) => return Err(e.into()),
            }
        }
        for parts in grouped.values_mut() {
            parts.sort_by_key(|(seq, _)| *seq);
        }
        Ok(grouped)
    }

    /// Transaction identities one segment's mirror parts represent, read from
    /// the small per-part summary objects.
    ///
    /// A part whose summary is missing (written before summaries existed) or
    /// unparseable is downloaded and decoded in full instead. Untagged batches
    /// carry no identity and cannot be compared; they are still restored when
    /// the tagged comparison fails and the segment is rewritten from the
    /// mirror.
    async fn mirror_part_tx_keys(
        &self,
        parts: &[MirroredPart],
    ) -> Result<HashSet<(uuid::Uuid, u64)>> {
        let mut keys: HashSet<(uuid::Uuid, u64)> = HashSet::new();
        for (_, key) in parts {
            let summary_key = sidecar_key(key);
            let summary = match self.store.get(&summary_key).await {
                Ok(result) => Some(result.bytes().await?),
                Err(object_store::Error::NotFound { .. }) => None,
                Err(e) => return Err(e.into()),
            };
            let parsed = match summary {
                Some(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    let mut part_keys: HashSet<(uuid::Uuid, u64)> = HashSet::new();
                    let mut part_untagged = false;
                    let mut parse_failed = false;
                    for line in text.lines() {
                        if line.trim().is_empty() {
                            continue;
                        }
                        let mut fields = line.split_whitespace();
                        match (fields.next(), fields.next()) {
                            (Some("u"), _) => part_untagged = true,
                            (Some(tx), Some(seq)) => {
                                match (uuid::Uuid::parse_str(tx), seq.parse::<u64>()) {
                                    (Ok(tx), Ok(seq)) => {
                                        part_keys.insert((tx, seq));
                                    }
                                    _ => parse_failed = true,
                                }
                            }
                            _ => parse_failed = true,
                        }
                    }
                    if parse_failed {
                        None
                    } else {
                        Some((part_keys, part_untagged))
                    }
                }
                None => None,
            };
            match parsed {
                Some((part_keys, _part_untagged)) => {
                    keys.extend(part_keys);
                }
                None => {
                    let bytes = self.store.get(key).await?.bytes().await?;
                    for batch in decode_wal_part(&bytes)? {
                        if let Some(hdr) = extract_wal_tx(&batch) {
                            keys.insert((hdr.tx_id, hdr.sequence_number));
                        }
                    }
                }
            }
        }
        Ok(keys)
    }

    /// Parts written by the flat layout that predates generations and
    /// instance namespaces: `<prefix>/<segment>/part-<seq>.arrow`.
    ///
    /// The scan accepts only that exact two-component shape under the mirror
    /// prefix. [`Self::group_parts`] cannot be reused here: it keys off the
    /// last two path components, which also parses
    /// `<prefix>/instances/<id>/g…/<segment>/part-…` as a flat part and would
    /// let one writer read or delete another writer's mirror.
    async fn legacy_flat_parts(
        &self,
    ) -> Result<std::collections::BTreeMap<String, Vec<MirroredPart>>> {
        let prefix_parts: Vec<String> = self
            .prefix
            .parts()
            .map(|p| p.as_ref().to_string())
            .collect();
        let mut grouped: std::collections::BTreeMap<String, Vec<MirroredPart>> =
            std::collections::BTreeMap::new();
        let mut stream = self.store.list(Some(&self.prefix));
        loop {
            match futures::TryStreamExt::try_next(&mut stream).await {
                Ok(Some(meta)) => {
                    let parts: Vec<String> = meta
                        .location
                        .parts()
                        .map(|p| p.as_ref().to_string())
                        .collect();
                    if parts.len() != prefix_parts.len() + 2 || !parts.starts_with(&prefix_parts) {
                        continue;
                    }
                    let segment = parts[prefix_parts.len()].clone();
                    let file = parts[prefix_parts.len() + 1].clone();
                    let Some(seq) = file
                        .strip_prefix("part-")
                        .and_then(|s| s.strip_suffix(".arrow"))
                        .and_then(|s| s.parse::<u64>().ok())
                    else {
                        continue;
                    };
                    grouped
                        .entry(segment)
                        .or_default()
                        .push((seq, meta.location.clone()));
                }
                Ok(None) => break,
                Err(object_store::Error::NotFound { .. }) => break,
                Err(e) => return Err(e.into()),
            }
        }
        for parts in grouped.values_mut() {
            parts.sort_by_key(|(seq, _)| *seq);
        }
        Ok(grouped)
    }

    /// The generation a reader should trust.
    ///
    /// `CURRENT` is written only after a replacement generation is verified
    /// complete, so it is the authority whenever it exists. Without it, the
    /// highest numbered generation is the best available: uploads never delete
    /// anything, so the newest one is whole. With neither, fall back to the flat
    /// layout that predates generations.
    /// Adopt the published generation before the first upload.
    ///
    /// A new mirror starts at generation 0, but `CURRENT` may point at 5 after a
    /// compaction by an earlier process. Uploading into 0 while recovery reads 5
    /// makes every post-restart acknowledged write invisible, so initialization
    /// has to happen before the worker accepts a write.
    pub(crate) async fn adopt_published_generation(&self) -> Result<u64> {
        let generation = self.readable_generation().await?.unwrap_or(0);
        self.generation.store(generation, Ordering::Relaxed);
        // Acquire the namespace's lease: a namespace whose lease expires is
        // considered abandoned, and other writers claim and recover its
        // acknowledged transactions.
        self.acquire_lease().await?;
        // Reconstruct recovery ownership from RECOVERY records: a previous
        // incarnation of this writer may have claimed abandoned namespaces
        // and died mid-recovery. Records naming this writer (by its stable
        // staging identity, the `destination` field) are re-claimed — the
        // previous incarnation is dead, this is its restart — and tracked
        // again, so the claimed namespaces stay heartbeated and cannot be
        // re-taken-over while this writer runs.
        self.reclaim_owned_recoveries().await?;
        Ok(generation)
    }

    /// Re-claim the abandoned namespaces a previous incarnation of this
    /// writer had claimed, identified by the `destination` field of their
    /// RECOVERY records.
    async fn reclaim_owned_recoveries(&self) -> Result<()> {
        let instances_root = self.prefix.clone().join("instances");
        let listing = match self.store.list_with_delimiter(Some(&instances_root)).await {
            Ok(listing) => listing,
            Err(object_store::Error::NotFound { .. }) => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        for prefix in listing.common_prefixes {
            let Some(instance_id) = prefix.parts().next_back() else {
                continue;
            };
            let instance_id = instance_id.as_ref();
            if instance_id == self.instance.as_str() {
                continue;
            }
            let base = instances_root.clone().join(instance_id);
            // Recovery-intent records are immutable and keyed per claimant
            // and epoch, so concurrent claimants never overwrite one
            // another's durable state. Every record naming this writer is
            // validated against the authoritative lease: only a record whose
            // claimant and epoch match the lease's owner and epoch
            // authorizes a reclaim — a record from a claimant that lost the
            // lease CAS, or that the lease has since moved past, is ignored.
            let mut record_stream = self
                .store
                .list(Some(&base.clone().join(RECOVERY_RECORDS_DIR)));
            let mut records = Vec::new();
            loop {
                match futures::TryStreamExt::try_next(&mut record_stream).await {
                    Ok(Some(meta)) => records.push(meta),
                    Ok(None) => break,
                    Err(object_store::Error::NotFound { .. }) => break,
                    Err(e) => return Err(e.into()),
                }
            }
            for record_meta in records {
                let record_bytes = match self.store.get(&record_meta.location).await {
                    Ok(result) => result.bytes().await?,
                    Err(object_store::Error::NotFound { .. }) => continue,
                    Err(e) => return Err(e.into()),
                };
                let record: serde_json::Value = match serde_json::from_slice(&record_bytes) {
                    Ok(record) => record,
                    Err(e) => {
                        tracing::warn!(
                            path = %record_meta.location,
                            error = %e,
                            "Corrupt recovery-intent record; ignoring it"
                        );
                        continue;
                    }
                };
                if record["destination"].as_str() != Some(self.instance.as_str()) {
                    continue;
                }
                let (Some(record_claimant), Some(record_epoch)) =
                    (record["claimant"].as_str(), record["epoch"].as_u64())
                else {
                    tracing::warn!(
                        path = %record_meta.location,
                        "Recovery-intent record is missing its claimant or epoch; ignoring it"
                    );
                    continue;
                };
                let (etag, lease) = match self
                    .store
                    .get(&base.clone().join(WRITER_LEASE_OBJECT))
                    .await
                {
                    Ok(result) => {
                        let etag = result.meta.e_tag.clone();
                        let bytes = result.bytes().await?;
                        let lease = serde_json::from_slice::<WalLease>(&bytes).ok();
                        (etag, lease)
                    }
                    Err(object_store::Error::NotFound { .. }) => continue,
                    Err(e) => return Err(e.into()),
                };
                let Some(lease) = lease else {
                    continue;
                };
                if lease.owner != record_claimant || lease.epoch != record_epoch {
                    tracing::debug!(
                        namespace = %base,
                        lease_owner = %lease.owner,
                        lease_epoch = lease.epoch,
                        record_claimant = %record_claimant,
                        record_epoch,
                        "Recovery-intent record does not match the lease; ignoring it"
                    );
                    continue;
                }
                // The lease still belongs to this writer's previous incarnation
                // at the recorded epoch: the incarnation is dead — this is its
                // restart — so take the lease over and track it again.
                if !self.take_over_lease(&base, etag, lease.epoch).await? {
                    continue;
                }
                tracing::warn!(
                    instance = %instance_id,
                    epoch = lease.epoch + 1,
                    "Re-claimed an abandoned namespace this writer was recovering before it died"
                );
            }
        }
        Ok(())
    }

    async fn readable_generation(&self) -> Result<Option<u64>> {
        self.readable_generation_at(&self.instance_base()).await
    }

    /// The generation the namespace at `base` should trust, using the same
    /// rules as [`Self::readable_generation`].
    async fn readable_generation_at(&self, base: &object_store::path::Path) -> Result<Option<u64>> {
        let current = base.clone().join(CURRENT_GENERATION_OBJECT);
        match self.store.get(&current).await {
            Ok(result) => {
                // A pointer that exists but cannot be parsed is corruption of
                // durable recovery metadata, not an empty WAL. Falling back to
                // generation discovery here would silently recover a stale
                // generation and lose every acknowledged write since; startup
                // fails closed instead.
                let bytes = result.bytes().await?;
                let text = std::str::from_utf8(&bytes).with_context(|| {
                    format!("WAL CURRENT pointer at '{current}' is not valid UTF-8")
                })?;
                let generation = text.trim().parse::<u64>().with_context(|| {
                    format!("WAL CURRENT pointer at '{current}' holds an invalid generation")
                })?;
                return Ok(Some(generation));
            }
            Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => return Err(e.into()),
        }

        // No pointer: this instance has never compacted. Its live generation is
        // the lowest one present (uploads only ever target the generation the
        // pointer names, so without a pointer that is 0). A higher generation can
        // only be a replacement a crash interrupted before publication, and is
        // therefore the one generation that must not be chosen.
        let mut lowest: Option<u64> = None;
        let mut stream = self.store.list(Some(base));
        loop {
            match futures::TryStreamExt::try_next(&mut stream).await {
                Ok(Some(meta)) => {
                    for part in meta.location.parts() {
                        let name = part.as_ref();
                        if let Some(digits) = name.strip_prefix('g') {
                            if digits.len() == 12 {
                                if let Ok(gen) = digits.parse::<u64>() {
                                    lowest = Some(lowest.map_or(gen, |l: u64| l.min(gen)));
                                }
                            }
                        }
                    }
                }
                Ok(None) => break,
                Err(object_store::Error::NotFound { .. }) => break,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(lowest)
    }

    /// Download every segment of the readable generation into `dir`.
    ///
    /// A local segment is trusted only after a strict decode confirms it is
    /// complete and holds every transaction identity the mirror's parts
    /// represent; anything else is replaced from the mirror. Batches are
    /// deduplicated by `(tx_id, sequence)` because a compaction rewrites a
    /// segment under a new name while the parts of the segments it replaced
    /// can still be present until the previous generation is dropped.
    async fn restore(&self, dir: &Path) -> Result<usize> {
        let grouped = match self.readable_generation().await? {
            Some(generation) => self.list_parts_of(generation).await?,
            // No CURRENT and no generation directories: the flat layout that
            // predates both, matched by its exact key shape so another
            // instance's parts are never picked up.
            None => self.legacy_flat_parts().await?,
        };
        let mut restored = 0usize;
        let mut seen: HashSet<(uuid::Uuid, u64)> = HashSet::new();
        for (name, parts) in grouped {
            let local = dir.join(&name);
            if local.exists() {
                // A crash can damage a staging segment in two ways: bytes that
                // do not parse at all, and a trailing frame cut mid-write. The
                // tolerant replay path treats both as "stop at the last
                // complete batch", which is right for replay but not for
                // recovery: a segment whose header parses can still have lost
                // its trailing acknowledged records, and the mirror — whose
                // parts are immutable and complete — is the authority on what
                // was acknowledged.
                //
                // So a local segment is kept only when a strict decode shows a
                // clean tail, no repeated transaction sequence, and every
                // transaction identity the mirror's summaries represent.
                // Untagged batches carry no identity to compare, but their
                // presence never disables the tagged comparison: a segment
                // holding untagged batches is still repaired when a tagged
                // transaction is missing. This is safe because the mirror is
                // scoped to *this staging instance*: no other live writer's
                // parts are visible here, and restore runs at open, before
                // this process accepts a write. Batches the mirror does not
                // hold were never acknowledged and are owned by nobody.
                match validate_wal_segment_for_recovery(&local) {
                    Ok(strict) if !strict.torn_tail && !strict.duplicate_keys => {
                        let mirror_keys = self.mirror_part_tx_keys(&parts).await?;
                        if mirror_keys.is_subset(&strict.tx_keys) {
                            continue;
                        }
                        tracing::warn!(
                            segment = %name,
                            missing = mirror_keys.difference(&strict.tx_keys).count(),
                            "Local WAL segment is missing acknowledged transactions; repairing it from the mirror"
                        );
                    }
                    // Torn tail: the mirror may hold the completed frame the
                    // local copy lost.
                    Ok(strict) if strict.torn_tail => {
                        tracing::warn!(
                            segment = %name,
                            "Local WAL segment ends in a torn frame; repairing it from the mirror"
                        );
                    }
                    Ok(_) => {
                        tracing::warn!(
                            segment = %name,
                            "Local WAL segment repeats a transaction sequence; repairing it from the mirror"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            segment = %name,
                            error = %e,
                            "Local WAL segment failed strict validation; repairing it from the mirror"
                        );
                    }
                }
            }
            if self
                .materialize_segment(dir, &name, &parts, &mut seen)
                .await?
            {
                restored += 1;
            }
        }
        Ok(restored)
    }

    /// Acquire or take over this namespace's lease at registration.
    ///
    /// The namespace is this writer's own — the instance id is derived from
    /// its staging path — so taking over an existing lease, including one
    /// held by a previous incarnation that died, is always legitimate. The
    /// fencing epoch increments on every takeover, and the previous
    /// incarnation's next renewal fails its e_tag precondition, which fences
    /// it: a writer that was paused past the lease TTL cannot resume writing
    /// after another writer took over.
    async fn acquire_lease(&self) -> Result<()> {
        let key = self.instance_base().clone().join(WRITER_LEASE_OBJECT);
        for _ in 0..3 {
            let (etag, existing) = match self.store.get(&key).await {
                Ok(result) => {
                    let etag = result.meta.e_tag.clone();
                    let bytes = result.bytes().await?;
                    let existing = serde_json::from_slice::<WalLease>(&bytes).ok();
                    (etag, existing)
                }
                Err(object_store::Error::NotFound { .. }) => (None, None),
                Err(e) => return Err(e.into()),
            };
            let epoch = match existing.as_ref() {
                Some(l) => l
                    .epoch
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("WAL writer lease fencing epoch overflow"))?,
                None => 0,
            };
            let lease = WalLease {
                owner: self.owner_token.clone(),
                epoch,
                heartbeat: unix_secs(),
            };
            self.lease_epoch.store(lease.epoch, Ordering::Relaxed);
            let opts = match &etag {
                Some(etag) => object_store::PutOptions {
                    mode: object_store::PutMode::Update(object_store::UpdateVersion {
                        e_tag: Some(etag.clone()),
                        version: None,
                    }),
                    ..Default::default()
                },
                None => object_store::PutOptions {
                    mode: object_store::PutMode::Create,
                    ..Default::default()
                },
            };
            match self
                .store
                .put_opts(&key, serde_json::to_vec(&lease)?.into(), opts)
                .await
            {
                Ok(result) => {
                    *self.lease_etag.lock() = result.e_tag;
                    self.fenced.store(false, Ordering::Relaxed);
                    return Ok(());
                }
                // Raced with a concurrent claimant: re-read and retry.
                Err(_) => continue,
            }
        }
        anyhow::bail!(
            "Could not acquire the WAL writer lease at '{key}' after 3 attempts; \
             another writer holds this staging namespace"
        )
    }

    /// Renew the lease with an e_tag-conditional put.
    ///
    /// A failed renewal fences this writer: another writer owns the namespace
    /// now, and its uploads and publication must stop.
    async fn renew_lease(&self) -> Result<()> {
        if self.fenced.load(Ordering::Relaxed) {
            anyhow::bail!("WAL writer is fenced: the namespace lease was taken over");
        }
        let key = self.instance_base().clone().join(WRITER_LEASE_OBJECT);
        let etag = self.lease_etag.lock().clone();
        let Some(etag) = etag else {
            // Never acquired (a mirror that uploads without adoption):
            // acquire instead of renewing.
            return self.acquire_lease().await;
        };
        let lease = WalLease {
            owner: self.owner_token.clone(),
            epoch: self.lease_epoch.load(Ordering::Relaxed),
            heartbeat: unix_secs(),
        };
        let opts = object_store::PutOptions {
            mode: object_store::PutMode::Update(object_store::UpdateVersion {
                e_tag: Some(etag),
                version: None,
            }),
            ..Default::default()
        };
        match self
            .store
            .put_opts(&key, serde_json::to_vec(&lease)?.into(), opts)
            .await
        {
            Ok(result) => {
                *self.lease_etag.lock() = result.e_tag;
                self.last_lease_refresh
                    .store(unix_secs(), Ordering::Relaxed);
                Ok(())
            }
            Err(e) => {
                // Only an ownership conflict fences the writer: the e_tag
                // precondition failed because another writer rewrote the
                // lease. A transient store failure leaves the writer
                // unfenced — the next renewal retries, and a takeover that
                // happened meanwhile fails that renewal's precondition
                // instead.
                if matches!(
                    e,
                    object_store::Error::Precondition { .. }
                        | object_store::Error::AlreadyExists { .. }
                ) {
                    self.fenced.store(true, Ordering::Relaxed);
                    Err(anyhow::anyhow!(
                        "WAL writer lease renewal failed; the namespace was taken over: {e}"
                    ))
                } else {
                    Err(anyhow::anyhow!(
                        "WAL writer lease renewal failed transiently; the write was not acknowledged: {e}"
                    ))
                }
            }
        }
    }

    /// Verify that this writer still owns its namespace's lease.
    ///
    /// Used on every upload barrier and at the publication boundary. A writer
    /// that lost its lease to a takeover is fenced from then on: its uploads
    /// and publication are rejected, because the takeover may have recovered
    /// the transactions it buffered.
    async fn verify_lease_owner(&self) -> Result<()> {
        if self.fenced.load(Ordering::Relaxed) {
            anyhow::bail!("WAL writer is fenced: the namespace lease was taken over");
        }
        let key = self.instance_base().clone().join(WRITER_LEASE_OBJECT);
        let bytes = match self.store.get(&key).await {
            Ok(result) => result.bytes().await?,
            // A writer that uploads without having adopted (no lease yet)
            // acquires one here; a lease cannot be missing while owned.
            Err(object_store::Error::NotFound { .. }) => {
                self.acquire_lease().await?;
                return Ok(());
            }
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "WAL writer lease unreadable at the ownership check: {e}"
                ))
            }
        };
        let lease: WalLease = serde_json::from_slice(&bytes).map_err(|e| {
            anyhow::anyhow!("WAL writer lease is corrupt at the ownership check: {e}")
        })?;
        if lease.owner != self.owner_token {
            self.fenced.store(true, Ordering::Relaxed);
            anyhow::bail!(
                "WAL writer lost its namespace lease to another owner; refusing to upload or publish"
            );
        }
        Ok(())
    }

    /// Whether the writer namespace at `base` is abandoned, and if so, claim
    /// it by taking over its lease with a bumped fencing epoch.
    ///
    /// A namespace without a lease is never claimed: an old-version writer
    /// running during a rolling upgrade writes no lease, and its liveness
    /// cannot be proven or disproven. A corrupt lease cannot prove liveness
    /// either — a live writer rewrites it on its next heartbeat — so it reads
    /// as abandoned. The claim is an e_tag-conditional put: a raced claimant
    /// (another recoverer, or the owner's own renewal) loses and reports the
    /// namespace as not abandoned.
    async fn claim_abandoned(&self, base: &object_store::path::Path) -> Result<bool> {
        let key = base.clone().join(WRITER_LEASE_OBJECT);
        let (etag, lease) = match self.store.get(&key).await {
            Ok(result) => {
                let etag = result.meta.e_tag.clone();
                let bytes = result.bytes().await?;
                let lease = serde_json::from_slice::<WalLease>(&bytes).ok();
                (etag, lease)
            }
            Err(object_store::Error::NotFound { .. }) => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        let Some(lease) = lease else {
            // A corrupt lease cannot establish the prior fencing epoch, so an
            // automatic takeover could claim an epoch that does not advance
            // the manifest fence — leaving the previous owner's epoch valid.
            // Refuse and require an explicit recovery path instead.
            tracing::warn!(
                namespace = %base,
                "Corrupt WAL writer lease; refusing automatic takeover"
            );
            return Ok(false);
        };
        if unix_secs().saturating_sub(lease.heartbeat) <= self.lease_ttl_secs {
            return Ok(false);
        }
        self.take_over_lease(base, etag, lease.epoch).await
    }

    /// Write this writer's lease over an expired one, conditionally on the
    /// etag that was read.
    async fn take_over_lease(
        &self,
        base: &object_store::path::Path,
        etag: Option<String>,
        previous_epoch: u64,
    ) -> Result<bool> {
        let Some(etag) = etag else {
            return Ok(false);
        };
        let key = base.clone().join(WRITER_LEASE_OBJECT);
        let epoch = previous_epoch
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("WAL writer lease fencing epoch overflow"))?;
        // Durable recovery ownership is part of the claim protocol: the
        // recovery-intent record is written BEFORE the lease changes hands. A
        // failed record write aborts the takeover before the lease is
        // touched, so a claim is never established without its durable
        // ownership record.
        //
        // The record is keyed by claimant and epoch and never overwritten:
        // concurrent claimants of the same expired lease each write their own
        // record, so the losing claimant cannot clobber the winner's durable
        // state. Ownership reconstruction validates every record against the
        // authoritative lease — only a record whose claimant and epoch match
        // the lease's owner and epoch authorizes a reclaim — and ignores the
        // losers. Superseded records are left in place: they are small, and
        // deleting them safely requires knowing the claimant's copies are
        // durable, which the record alone cannot show.
        let recovery = serde_json::json!({
            "claimant": self.owner_token,
            "epoch": epoch,
            "destination": self.instance.as_str(),
        });
        let record_key = recovery_record_key(base, &self.owner_token, epoch);
        if let Err(e) = self
            .store
            .put(&record_key, serde_json::to_vec(&recovery)?.into())
            .await
        {
            tracing::warn!(
                namespace = %base,
                error = %e,
                "Failed to persist the recovery ownership record; aborting the takeover"
            );
            return Ok(false);
        }
        let lease = WalLease {
            owner: self.owner_token.clone(),
            epoch,
            heartbeat: unix_secs(),
        };
        let opts = object_store::PutOptions {
            mode: object_store::PutMode::Update(object_store::UpdateVersion {
                e_tag: Some(etag),
                version: None,
            }),
            ..Default::default()
        };
        match self
            .store
            .put_opts(&key, serde_json::to_vec(&lease)?.into(), opts)
            .await
        {
            Ok(result) => {
                // Track the claimed lease so this writer's heartbeat keeps it
                // alive. The RECOVERY marker written above makes the handoff
                // restartable: it shows which writer owns the source
                // namespace and where its transactions went.
                self.claimed_leases.lock().insert(
                    base.to_string(),
                    ClaimedLease {
                        etag: result.e_tag,
                        epoch: lease.epoch,
                    },
                );
                Ok(true)
            }
            // Raced with another claimant or the owner's own renewal. The
            // orphan marker is harmless: ownership reconstruction matches the
            // lease's owner and epoch against the marker's claimant and
            // epoch, and this lease still names the previous owner.
            Err(_) => Ok(false),
        }
    }

    /// Heartbeat the leases of namespaces this writer claimed during
    /// recovery, alongside its own.
    ///
    /// A claimed namespace whose lease expired would be claimed again by
    /// another writer even though this writer already recovered its
    /// transactions; re-recovery is safe (the copies deduplicate) but
    /// wasteful, and for legacy untagged records it can duplicate rows. The
    /// heartbeat keeps the claim alive while this writer runs. A claim lost
    /// to another writer's takeover is dropped from the set.
    async fn heartbeat_claimed_leases(&self) -> Result<()> {
        let claims = self.claimed_leases.lock().clone();
        for (base, claimed) in claims {
            let key = object_store::path::Path::from(format!("{base}/LEASE"));
            let Some(etag) = claimed.etag else { continue };
            let lease = WalLease {
                owner: self.owner_token.clone(),
                epoch: claimed.epoch,
                heartbeat: unix_secs(),
            };
            let opts = object_store::PutOptions {
                mode: object_store::PutMode::Update(object_store::UpdateVersion {
                    e_tag: Some(etag.clone()),
                    version: None,
                }),
                ..Default::default()
            };
            match self
                .store
                .put_opts(&key, serde_json::to_vec(&lease)?.into(), opts)
                .await
            {
                Ok(result) => {
                    if let Some(claimed) = self.claimed_leases.lock().get_mut(&base) {
                        claimed.etag = result.e_tag;
                    }
                    // The recovery-intent record is immutable and needs no
                    // refresh: its claimant and epoch are what ownership
                    // reconstruction validates against the lease, and neither
                    // changes while this writer holds the claim. The lease
                    // heartbeat above is what keeps the claim alive.
                }
                Err(e) => {
                    // Lost the claim to another writer's takeover: stop
                    // heartbeating it. Re-recovery of the namespace is safe.
                    if matches!(
                        e,
                        object_store::Error::Precondition { .. }
                            | object_store::Error::AlreadyExists { .. }
                    ) {
                        tracing::warn!(
                            namespace = %base,
                            "Lost a claimed namespace's lease to another writer; dropping it"
                        );
                        self.claimed_leases.lock().remove(&base);
                    }
                }
            }
        }
        Ok(())
    }

    /// Recover the mirror parts of abandoned writer namespaces into `dir`.
    ///
    /// A namespace whose lease has expired belongs to a writer that is either
    /// dead or replaced. Its acknowledged, uncommitted transactions would
    /// otherwise be stranded: no process owns that namespace any more, so
    /// nothing would ever commit them.
    ///
    /// Recovery is a durable ownership transfer, not a download-and-delete:
    /// the claim takes over the namespace's lease with a bumped fencing epoch,
    /// every part is copied into THIS writer's namespace and verified, and the
    /// staging files are materialized from the durable copies. The source
    /// namespace is left intact — deleting it while the recovered transactions
    /// exist only in this process's staging would lose them if this process
    /// died before its first manifest commit. The copies are registered for
    /// commit-time reclamation like any part this writer uploaded, and the
    /// claimed source namespace is inert: its lease reads fresh under this
    /// writer's ownership, so no other writer re-recovers it.
    ///
    /// Namespaces with an unexpired lease are never touched.
    ///
    /// Returns the segments restored and the namespaces claimed, with the
    /// fencing epochs their leases now hold; the caller publishes the claims
    /// into the manifest's `benodb.wal_fences` map, which is what fences the
    /// previous owner at the publication boundary.
    async fn recover_abandoned_writers(&self, dir: &Path) -> Result<AbandonedRecovery> {
        let instances_root = self.prefix.clone().join("instances");
        let listing = match self.store.list_with_delimiter(Some(&instances_root)).await {
            Ok(listing) => listing,
            Err(object_store::Error::NotFound { .. }) => return Ok(AbandonedRecovery::default()),
            Err(e) => return Err(e.into()),
        };
        let mut recovery = AbandonedRecovery::default();
        let mut seen: HashSet<(uuid::Uuid, u64)> = HashSet::new();
        for prefix in listing.common_prefixes {
            let Some(instance_id) = prefix.parts().next_back() else {
                continue;
            };
            let instance_id = instance_id.as_ref();
            if instance_id == self.instance.as_str() {
                continue;
            }
            let base = instances_root.clone().join(instance_id);
            if !self.claim_abandoned(&base).await? {
                continue;
            }
            let claimed_epoch = self
                .claimed_leases
                .lock()
                .get(&base.to_string())
                .map(|c| c.epoch)
                .unwrap_or(0);
            recovery
                .claims
                .push((instance_id.to_string(), claimed_epoch));
            tracing::warn!(
                instance = %instance_id,
                "Claimed an abandoned writer namespace; copying its acknowledged transactions"
            );
            let Some(generation) = self.readable_generation_at(&base).await? else {
                continue;
            };
            let grouped = self
                .group_parts(Some(&base.clone().join(format!("g{generation:012}"))))
                .await?;
            for (name, parts) in grouped {
                // Copy every part into this writer's namespace, verified, and
                // register the copies for commit-time reclamation.
                let mut copied: Vec<MirroredPart> = Vec::new();
                for (_, key) in parts {
                    let part_bytes = self
                        .store
                        .get(&key)
                        .await
                        .with_context(|| format!("copy abandoned WAL part {}", key))?
                        .bytes()
                        .await?;
                    let batches = decode_wal_part(&part_bytes)?;
                    let summary = match self.store.get(&sidecar_key(&key)).await {
                        Ok(result) => Some(result.bytes().await?),
                        Err(object_store::Error::NotFound { .. }) => None,
                        Err(e) => return Err(e.into()),
                    };
                    let summary = match summary {
                        Some(bytes) => bytes.to_vec(),
                        None => encode_part_summary(&batches),
                    };
                    let seq = self.next_part.fetch_add(1, Ordering::Relaxed);
                    let copy_key =
                        self.part_key(self.generation.load(Ordering::Relaxed), &name, seq);
                    self.store
                        .put(&copy_key, part_bytes.into())
                        .await
                        .with_context(|| format!("copy abandoned WAL part into {}", copy_key))?;
                    self.store
                        .put(&sidecar_key(&copy_key), summary.into())
                        .await
                        .with_context(|| {
                            format!("copy abandoned WAL part summary into {}", copy_key)
                        })?;
                    let txs: HashSet<uuid::Uuid> = batches
                        .iter()
                        .filter_map(|b| extract_wal_tx(b).map(|hdr| hdr.tx_id))
                        .collect();
                    if !txs.is_empty() {
                        self.part_txs.lock().insert(copy_key.clone(), txs);
                    }
                    copied.push((seq, copy_key));
                }
                if self
                    .materialize_segment(dir, &name, &copied, &mut seen)
                    .await?
                {
                    recovery.segments += 1;
                }
            }
        }
        Ok(recovery)
    }

    /// Download one segment's mirror parts and write them into `dir` as a
    /// staging segment, deduplicating by `(tx_id, sequence)` against `seen`.
    ///
    /// Untagged batches cannot be deduplicated by identity, so across segments
    /// only the first segment contributing untagged batches keeps them: two
    /// segments holding the same untagged rows cannot be told apart. Within
    /// one segment they are kept together — dropping an untagged batch because
    /// a tagged batch was restored earlier in the same segment would lose
    /// acknowledged data.
    ///
    /// Returns whether a segment file was written.
    async fn materialize_segment(
        &self,
        dir: &Path,
        name: &str,
        parts: &[MirroredPart],
        seen: &mut HashSet<(uuid::Uuid, u64)>,
    ) -> Result<bool> {
        let mut batches = Vec::new();
        for (_, key) in parts {
            let bytes = self
                .store
                .get(key)
                .await
                .with_context(|| format!("download WAL part {}", key))?
                .bytes()
                .await?;
            batches.extend(decode_wal_part(&bytes)?);
        }
        batches.retain(|b| match extract_wal_tx(b) {
            Some(hdr) => seen.insert((hdr.tx_id, hdr.sequence_number)),
            // Untagged batches carry no identity to deduplicate by, and they
            // are preserved: dropping them would silently discard
            // acknowledged writes. The duplicate risk — the same untagged
            // rows under two segment names — only arises for legacy
            // flat-layout data, and a duplicated legacy row is recoverable
            // state, not lost state.
            None => true,
        });
        if batches.is_empty() {
            return Ok(false);
        }
        // Staging segments are Arrow IPC *streams*; parts are IPC *files*.
        // The restore writes the format `open_wal_segment` reads, so the
        // ordinary replay path needs no special case.
        let target = dir.join(name);
        let schema = batches[0].schema();
        let file = File::create(&target)
            .with_context(|| format!("create restored WAL segment {}", target.display()))?;
        {
            let mut writer = StreamWriter::try_new(file, &schema)?;
            for b in &batches {
                writer.write(b)?;
            }
            writer.finish()?;
            writer
                .into_inner()
                .map_err(|e| anyhow::anyhow!("restored WAL segment flush error: {e}"))?
                .sync_all()?;
        }
        sync_dir(dir)?;
        Ok(true)
    }

    /// Delete the parts whose transactions are all committed.
    ///
    /// The mirror is the durable copy, so a committed part is dead weight that is
    /// also a hazard: a process that opens the table later would restore it, and
    /// the replay filter that drops committed transactions is a bounded window.
    /// Reclaiming at commit time closes the window instead of relying on it.
    /// Parts written by another process are left to that process.
    async fn prune_committed_parts(&self, committed: &HashSet<uuid::Uuid>) -> Result<usize> {
        let victims: Vec<object_store::path::Path> = {
            let parts = self.part_txs.lock();
            parts
                .iter()
                .filter(|(_, txs)| !txs.is_empty() && txs.is_subset(committed))
                .map(|(key, _)| key.clone())
                .collect()
        };
        let mut removed = 0usize;
        for key in victims {
            match self.store.delete(&key).await {
                Ok(()) => {}
                Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => {
                    tracing::warn!(part = %key, error = %e, "Failed to reclaim a committed WAL part");
                    continue;
                }
            }
            let summary = sidecar_key(&key);
            match self.store.delete(&summary).await {
                Ok(()) => {}
                Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => {
                    tracing::warn!(
                        part = %summary,
                        error = %e,
                        "Failed to reclaim a committed WAL part summary"
                    );
                }
            }
            self.part_txs.lock().remove(&key);
            removed += 1;
        }
        Ok(removed)
    }

    /// Delete every uploaded part of one segment in the readable generation.
    async fn delete_segment(&self, segment: &Path) -> Result<()> {
        let Some(name) = segment.file_name().and_then(|n| n.to_str()) else {
            return Ok(());
        };
        let generation = self.generation.load(Ordering::Relaxed);
        let mut keys: Vec<object_store::path::Path> =
            match self.list_parts_of(generation).await?.get(name) {
                Some(parts) => parts.iter().map(|(_, k)| k.clone()).collect(),
                None => Vec::new(),
            };
        // Also drop a flat-layout copy left by a pre-generation release. The
        // scan accepts only the exact legacy key shape, so it can never match
        // another instance's parts or another generation's parts.
        if let Some(parts) = self.legacy_flat_parts().await?.get(name) {
            keys.extend(parts.iter().map(|(_, k)| k.clone()));
        }
        for key in keys {
            match self.store.delete(&key).await {
                Ok(()) => {}
                Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => return Err(e.into()),
            }
            let summary = sidecar_key(&key);
            match self.store.delete(&summary).await {
                Ok(()) => {}
                Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => {
                    tracing::warn!(
                        part = %summary,
                        error = %e,
                        "Failed to delete a WAL part summary"
                    );
                }
            }
        }
        Ok(())
    }

    /// Replace the readable generation with the current contents of `dir`.
    ///
    /// Compaction rewrites staging, so the parts that describe the previous
    /// segmentation have to be replaced. Ordering matters: the new generation is
    /// uploaded and verified *before* `CURRENT` moves, and the previous
    /// generation is deleted only afterwards. A crash at any point therefore
    /// leaves at least one complete generation readable, which is the property
    /// that makes the mirror a durability guarantee rather than a best effort —
    /// the writes in staging at compaction time were already acknowledged.
    async fn replace_all(&self, dir: &Path) -> Result<()> {
        let from = self.readable_generation().await?;
        let to = from.map_or(0, |g| g + 1);

        let mut files = Vec::new();
        match std::fs::read_dir(dir) {
            Ok(entries) => {
                for entry in entries {
                    let path = entry?.path();
                    if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("arrow")
                    {
                        files.push(path);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        files.sort();

        // Stage one part per segment, each with its transaction-identity
        // summary, and remember what was uploaded so publication can be
        // verified against content rather than segment counts.
        let mut staged_segments: std::collections::BTreeMap<
            String,
            Vec<(object_store::path::Path, usize, Vec<u8>)>,
        > = std::collections::BTreeMap::new();
        for path in &files {
            let mut batches = Vec::new();
            match open_wal_segment(path)? {
                OpenedWalSegment::Vanished | OpenedWalSegment::Empty => continue,
                OpenedWalSegment::Reader(reader) => {
                    for b in reader {
                        batches.push(b?);
                    }
                }
            }
            if batches.is_empty() {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| anyhow::anyhow!("WAL segment path has no file name"))?;
            // One part per exact schema, for the same reason as `upload`: an
            // IPC file carries a single schema and the per-batch transaction
            // tags live in that schema's metadata.
            let mut groups: Vec<(SchemaRef, Vec<RecordBatch>)> = Vec::new();
            for batch in batches {
                let schema = batch.schema();
                if let Some((_, group)) = groups
                    .iter_mut()
                    .find(|(s, _)| s.as_ref() == schema.as_ref())
                {
                    group.push(batch);
                } else {
                    groups.push((schema, vec![batch]));
                }
            }
            for (_, group) in groups {
                let seq = self.next_part.fetch_add(1, Ordering::Relaxed);
                let key = self.part_key(to, name, seq);
                let bytes = encode_wal_part(&group)?;
                let byte_len = bytes.len();
                let summary = encode_part_summary(&group);
                self.store
                    .put(&key, bytes.into())
                    .await
                    .with_context(|| format!("upload WAL part for segment '{name}'"))?;
                self.store
                    .put(&sidecar_key(&key), summary.clone().into())
                    .await
                    .with_context(|| format!("upload WAL part summary for segment '{name}'"))?;
                staged_segments
                    .entry(name.to_string())
                    .or_default()
                    .push((key, byte_len, summary));
            }
        }

        // Verify before publishing: a generation that is missing a segment,
        // short a part, or carrying bytes that do not match what was staged is
        // never made readable. The previous generation stays readable either
        // way, so a failed verification costs compaction, not durability.
        let listed = self.list_parts_of(to).await?;
        if listed.len() != staged_segments.len() {
            anyhow::bail!(
                "WAL mirror generation {to} is incomplete ({} of {} segments uploaded); \
                 refusing to publish it, the previous generation stays readable",
                listed.len(),
                staged_segments.len()
            );
        }
        for (name, parts) in &staged_segments {
            let Some(uploaded) = listed.get(name) else {
                anyhow::bail!(
                    "WAL mirror generation {to} is missing segment '{name}'; \
                     refusing to publish it, the previous generation stays readable"
                );
            };
            if uploaded.len() != parts.len() {
                anyhow::bail!(
                    "WAL mirror generation {to} holds {} parts for segment '{name}' but {} were staged; \
                     refusing to publish it, the previous generation stays readable",
                    uploaded.len(),
                    parts.len()
                );
            }
            for (key, byte_len, summary) in parts {
                let meta = self.store.head(key).await.with_context(|| {
                    format!("verify WAL mirror generation {to}: part {key} is missing")
                })?;
                if meta.size != *byte_len as u64 {
                    anyhow::bail!(
                        "WAL mirror generation {to}: part {key} holds {} bytes but {} were staged; \
                         refusing to publish it, the previous generation stays readable",
                        meta.size,
                        byte_len
                    );
                }
                let stored_summary = self
                    .store
                    .get(&sidecar_key(key))
                    .await
                    .with_context(|| {
                        format!(
                            "verify WAL mirror generation {to}: summary for part {key} is missing"
                        )
                    })?
                    .bytes()
                    .await?;
                if stored_summary.as_ref() != summary.as_slice() {
                    anyhow::bail!(
                        "WAL mirror generation {to}: summary for part {key} does not match the staged transactions; \
                         refusing to publish it, the previous generation stays readable"
                    );
                }
            }
        }

        let current = self.current_key();
        self.store
            .put(&current, to.to_string().into_bytes().into())
            .await
            .with_context(|| format!("publish WAL mirror generation {to}"))?;
        self.generation.store(to, Ordering::Relaxed);

        // The previous generation is unreachable now; reclaim it. Failure is not
        // a durability problem — the objects are unreferenced.
        if let Some(previous) = from {
            if let Err(e) = self.delete_generation(previous).await {
                tracing::warn!(
                    generation = previous,
                    error = %e,
                    "Failed to reclaim the previous WAL mirror generation; it is unreferenced"
                );
            }
        }
        Ok(())
    }

    async fn delete_generation(&self, generation: u64) -> Result<()> {
        let mut keys = Vec::new();
        // Only this instance's subtree: another writer may still own parts in the
        // same generation, and its recovery depends on them.
        let mut stream = self.store.list(Some(&self.generation_root(generation)));
        loop {
            match futures::TryStreamExt::try_next(&mut stream).await {
                Ok(Some(meta)) => keys.push(meta.location.clone()),
                Ok(None) => break,
                Err(object_store::Error::NotFound { .. }) => break,
                Err(e) => return Err(e.into()),
            }
        }
        for key in keys {
            match self.store.delete(&key).await {
                Ok(()) => {}
                Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    /// Delete every uploaded part. Safe only after a commit: nothing
    /// acknowledged is outstanding at that point.
    async fn delete_all(&self) -> Result<()> {
        // Clear every generation of *this instance* and leave `CURRENT` alone.
        // Resetting the in-memory generation while the pointer still named the old
        // one sent later uploads into a generation recovery never reads; keeping
        // both aligned means the next write lands where the next restart looks.
        let mut keys = Vec::new();
        let mut stream = self.store.list(Some(&self.instance_base()));
        loop {
            match futures::TryStreamExt::try_next(&mut stream).await {
                Ok(Some(meta)) => {
                    if meta
                        .location
                        .parts()
                        .next_back()
                        .map(|p| {
                            p.as_ref() == CURRENT_GENERATION_OBJECT
                                || p.as_ref() == WRITER_LEASE_OBJECT
                        })
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    keys.push(meta.location.clone());
                }
                Ok(None) => break,
                Err(object_store::Error::NotFound { .. }) => break,
                Err(e) => return Err(e.into()),
            }
        }
        for key in keys {
            match self.store.delete(&key).await {
                Ok(()) => {}
                Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }
}

/// Serialize `batches` into one self-contained Arrow IPC file.
fn encode_wal_part(batches: &[RecordBatch]) -> Result<Vec<u8>> {
    let schema = batches
        .first()
        .ok_or_else(|| anyhow::anyhow!("cannot encode an empty WAL part"))?
        .schema();
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut writer = arrow::ipc::writer::FileWriter::try_new(&mut buf, &schema)?;
        for b in batches {
            writer.write(b)?;
        }
        writer.finish()?;
    }
    Ok(buf)
}

/// Decode one Arrow IPC file produced by [`encode_wal_part`].
fn decode_wal_part(bytes: &[u8]) -> Result<Vec<RecordBatch>> {
    let reader =
        arrow::ipc::reader::FileReader::try_new(std::io::Cursor::new(bytes.to_vec()), None)
            .context("WAL part is not a readable Arrow IPC file")?;
    let mut out = Vec::new();
    for b in reader {
        out.push(b?);
    }
    Ok(out)
}

/// Object key of a part's transaction-identity summary.
fn sidecar_key(key: &object_store::path::Path) -> object_store::path::Path {
    object_store::path::Path::from(format!("{}.sum", key.as_ref()))
}

/// Serialize the transaction identities of one part's batches.
///
/// One `tx_id sequence` pair per tagged batch, `u -` for an untagged batch.
/// The summary is what recovery compares against a local segment without
/// downloading the parts themselves.
fn encode_part_summary(batches: &[RecordBatch]) -> Vec<u8> {
    let mut summary = String::new();
    for batch in batches {
        match extract_wal_tx(batch) {
            Some(hdr) => summary.push_str(&format!("{} {}\n", hdr.tx_id, hdr.sequence_number)),
            None => summary.push_str("u -\n"),
        }
    }
    summary.into_bytes()
}

/// Recovered batches grouped by source WAL segment file.
#[derive(Debug, Clone)]
pub struct WalRecoveredSegment {
    pub path: PathBuf,
    pub batches: Vec<RecordBatch>,
}

const IPC_CONTINUATION_MARKER: [u8; 4] = [0xFF; 4];
const MAX_WAL_SCHEMA_META_BYTES: u64 = 64 * 1024 * 1024;

enum OpenedWalSegment {
    /// Segment file was deleted concurrently before opening.
    Vanished,
    /// Segment contains no complete batches (0-byte or crashed mid-schema-header).
    Empty,
    /// Segment opened at its first record batch with torn-EOF tail protection.
    Reader(Box<SafeIpcStreamIter<File>>),
}

enum OpenedWalStream<R: std::io::Read> {
    /// Stream contains no complete batches (0-byte or crashed mid-schema-header).
    Empty,
    /// Stream opened at its first record batch with torn-EOF tail protection.
    Reader(Box<SafeIpcStreamIter<R>>),
}

struct SafeIpcStreamIter<R: std::io::Read> {
    label: String,
    inner: StreamReader<BufReader<R>>,
    finished: bool,
}

impl<R: std::io::Read> Iterator for SafeIpcStreamIter<R> {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        match self.inner.next() {
            None => {
                self.finished = true;
                None
            }
            Some(Ok(batch)) => Some(Ok(batch)),
            Some(Err(arrow::error::ArrowError::IoError(_, ref io_err)))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                tracing::warn!(
                    path = %self.label,
                    error = %io_err,
                    "Truncated trailing WAL IPC frame at EOF after ungraceful shutdown; preserving prior complete batches"
                );
                self.finished = true;
                None
            }
            Some(Err(e)) => {
                self.finished = true;
                Some(Err(anyhow::Error::from(e)))
            }
        }
    }
}

fn open_wal_reader<R: std::io::Read>(
    label: &str,
    length: u64,
    inner_reader: R,
) -> Result<OpenedWalStream<R>> {
    if length == 0 {
        return Ok(OpenedWalStream::Empty);
    }

    let mut reader = BufReader::new(inner_reader);
    let prefix = reader.fill_buf()?;
    if prefix.is_empty() {
        return Ok(OpenedWalStream::Empty);
    }

    let Some(first4) = prefix.get(..4) else {
        if IPC_CONTINUATION_MARKER.starts_with(prefix) || prefix.iter().all(|&b| b == 0) {
            tracing::warn!(
                path = %label,
                length,
                "WAL segment has truncated IPC header (< 4 bytes); ignoring torn header"
            );
            return Ok(OpenedWalStream::Empty);
        }
        anyhow::bail!(
            "Corrupt WAL segment {}: invalid {}-byte header",
            label,
            prefix.len()
        );
    };

    if first4 != IPC_CONTINUATION_MARKER {
        if length <= 8 && prefix.iter().all(|&b| b == 0) {
            tracing::warn!(
                path = %label,
                length,
                "WAL segment contains only zeroed header bytes; ignoring empty preallocated header"
            );
            return Ok(OpenedWalStream::Empty);
        }
        anyhow::bail!(
            "Corrupt WAL segment {}: missing Arrow IPC continuation marker",
            label
        );
    }

    let Some(meta_slice) = prefix.get(4..8) else {
        tracing::warn!(
            path = %label,
            length,
            "WAL segment truncated mid-schema length (< 8 bytes); ignoring torn header"
        );
        return Ok(OpenedWalStream::Empty);
    };
    let meta_arr: [u8; 4] = meta_slice
        .try_into()
        .map_err(|_| anyhow::anyhow!("Invalid WAL metadata length slice"))?;
    let meta_len = i32::from_le_bytes(meta_arr);
    if meta_len == 0 {
        return Ok(OpenedWalStream::Empty);
    }
    if meta_len < 0 || (meta_len as u64) > MAX_WAL_SCHEMA_META_BYTES {
        anyhow::bail!(
            "Corrupt WAL segment {}: invalid schema metadata length {meta_len}",
            label
        );
    }

    match StreamReader::try_new(reader, None) {
        Ok(ipc_reader) => Ok(OpenedWalStream::Reader(Box::new(SafeIpcStreamIter {
            label: label.to_string(),
            inner: ipc_reader,
            finished: false,
        }))),
        Err(arrow::error::ArrowError::IoError(_, ref io_err))
            if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
        {
            tracing::warn!(
                path = %label,
                length,
                error = %io_err,
                "WAL segment schema header truncated at EOF; ignoring torn segment"
            );
            Ok(OpenedWalStream::Empty)
        }
        Err(e) => Err(anyhow::Error::from(e)),
    }
}

/// Strict decode of a staging segment for recovery.
struct StrictSegmentRead {
    batches: Vec<RecordBatch>,
    tx_keys: HashSet<(uuid::Uuid, u64)>,
    /// The same `(tx_id, sequence)` appears twice, which the write path never
    /// produces: every batch of one transaction carries a distinct sequence.
    duplicate_keys: bool,
    /// The stream ended in a truncated frame. [`SafeIpcStreamIter`] tolerates
    /// this for replay; recovery must not, because the mirror may hold the
    /// completed frame the local copy lost.
    torn_tail: bool,
}

/// Decode a staging segment strictly for recovery.
///
/// Unlike [`open_wal_segment`], this consumes the whole stream: a valid IPC
/// header alone does not establish that the segment is intact, and a trailing
/// frame cut by a crash is reported through `torn_tail` instead of being
/// silently swallowed.
fn validate_wal_segment_for_recovery(path: &Path) -> Result<StrictSegmentRead> {
    let file = File::open(path)?;
    let length = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut out = StrictSegmentRead {
        batches: Vec::new(),
        tx_keys: HashSet::new(),
        duplicate_keys: false,
        torn_tail: false,
    };
    if length == 0 {
        return Ok(out);
    }
    let mut reader = match StreamReader::try_new(BufReader::new(file), None) {
        Ok(reader) => reader,
        Err(arrow::error::ArrowError::IoError(_, ref io_err))
            if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
        {
            out.torn_tail = true;
            return Ok(out);
        }
        Err(e) => return Err(e.into()),
    };
    for item in reader.by_ref() {
        match item {
            Ok(batch) => {
                if let Some(hdr) = extract_wal_tx(&batch) {
                    if !out.tx_keys.insert((hdr.tx_id, hdr.sequence_number)) {
                        out.duplicate_keys = true;
                    }
                }
                out.batches.push(batch);
            }
            Err(arrow::error::ArrowError::IoError(_, ref io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                out.torn_tail = true;
                break;
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(out)
}

fn open_wal_segment(path: &Path) -> Result<OpenedWalSegment> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(
                path = %path.display(),
                "WAL segment vanished before replay (concurrently truncated); skipping"
            );
            return Ok(OpenedWalSegment::Vanished);
        }
        Err(e) => return Err(e.into()),
    };

    let length = match file.metadata() {
        Ok(metadata) => metadata.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(
                path = %path.display(),
                "WAL segment vanished before metadata read (concurrently truncated); skipping"
            );
            return Ok(OpenedWalSegment::Vanished);
        }
        Err(e) => return Err(e.into()),
    };

    let label = path.display().to_string();
    match open_wal_reader(&label, length, file)? {
        OpenedWalStream::Empty => Ok(OpenedWalSegment::Empty),
        OpenedWalStream::Reader(iter) => Ok(OpenedWalSegment::Reader(iter)),
    }
}

/// Replay raw WAL segment bytes in-memory without touching the filesystem.
///
/// Exposed for libFuzzer coverage of header validation, torn-EOF recovery, and
/// `benodb:tx_id` metadata parsing; never part of the stable public API.
#[doc(hidden)]
pub fn fuzz_replay_wal_bytes(data: &[u8]) -> Result<Vec<RecordBatch>> {
    match open_wal_reader(
        "<fuzz-wal-segment>",
        data.len() as u64,
        std::io::Cursor::new(data),
    )? {
        OpenedWalStream::Empty => Ok(Vec::new()),
        OpenedWalStream::Reader(iter) => {
            let mut batches = Vec::new();
            for item in iter {
                let batch = item?;
                let _ = extract_wal_tx(&batch);
                batches.push(batch);
            }
            Ok(batches)
        }
    }
}

/// Flush the WAL writer's buffered bytes to stable storage.
///
/// Prefers `fdatasync` (`File::sync_data`); if that fails, falls back to a full
/// `fsync` (`File::sync_all`). Returns `Err` only when *both* fail — the caller
/// must then acknowledge the write as **failed**, never as durable, so a failed
/// fsync can never be reported as a successful commit.
fn sync_wal(writer: &mut StreamWriter<File>) -> Result<()> {
    match writer.get_ref().sync_data() {
        Ok(()) => Ok(()),
        Err(e) => {
            tracing::warn!("WAL sync_data failed ({e}); falling back to sync_all");
            writer
                .get_ref()
                .sync_all()
                .map_err(|e2| anyhow::anyhow!("WAL fsync failed — sync_data: {e}; sync_all: {e2}"))
        }
    }
}

/// Write-Ahead Log for durability of in-memory writes.
/// Uses Arrow IPC Stream format for append-only logging.
/// Supports multiple processes by using unique log files in a shared directory.
pub struct WriteAheadLog {
    dir: PathBuf,
    path: PathBuf,
    writer: Option<StreamWriter<File>>,
    schema: Option<SchemaRef>,
    tx: Option<mpsc::Sender<LogOp>>,
    config: WalConfig,
    segments: Arc<parking_lot::Mutex<WalSegmentRegistry>>,
    /// Durable copy of the log in the table's own object store, when the table
    /// is remote. `None` for a local table, where `dir` *is* the durable store.
    mirror: Option<Arc<WalMirror>>,
    /// Overrides the writer lease TTL for mirrors created after this is set.
    /// Tests use it to exercise the expiry boundary without waiting for the
    /// default 120 seconds.
    lease_ttl_override: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct WalConfig {
    pub compact_threshold_mb: u64,
    pub sync_batch_size: usize,
    pub sync_interval_ms: u64,
}

impl WriteAheadLog {
    /// Mirror every acknowledged append into `store` under `prefix`.
    ///
    /// A local WAL directory cannot be the durable copy for a table whose data
    /// lives in an object store: staging survives a process crash and nothing
    /// else, so a host loss would discard writes that were already acknowledged.
    /// With a mirror the sync barrier uploads before replying, and startup
    /// restores any segment the bucket has and staging does not.
    pub fn with_object_store_mirror(
        mut self,
        store: Arc<dyn object_store::ObjectStore>,
        prefix: object_store::path::Path,
    ) -> Self {
        let instance = instance_id_for_staging(&self.dir);
        let mut mirror = WalMirror::new(store, prefix, instance);
        if let Some(ttl) = self.lease_ttl_override {
            mirror.lease_ttl_secs = ttl;
        }
        self.mirror = Some(Arc::new(mirror));
        self
    }

    /// Adopt the published mirror generation before the worker accepts a write.
    ///
    /// Returns the generation in force (0 for a local table). Must run before
    /// `spawn_worker`: an upload that ignores `_wal/CURRENT` writes into a
    /// generation recovery never reads.
    pub async fn adopt_published_generation(&self) -> Result<u64> {
        match &self.mirror {
            Some(mirror) => mirror.adopt_published_generation().await,
            None => Ok(0),
        }
    }

    /// Restore segments that exist only in the mirror into the local staging
    /// directory, so the ordinary replay path can read them.
    ///
    /// Returns the number of segments restored. Zero means staging already had
    /// everything, which is the normal same-host restart.
    pub async fn restore_from_mirror(&self) -> Result<usize> {
        match &self.mirror {
            Some(mirror) => mirror.restore(&self.dir).await,
            None => Ok(0),
        }
    }

    /// A publication fence that verifies this writer still owns its
    /// namespace's lease, enforced at the manifest publication boundary.
    ///
    /// A writer that lost its lease to a takeover must not publish: its
    /// buffered batches belong to a namespace another writer now owns, and
    /// the takeover may have recovered those batches already. `None` for a
    /// local table, which has no mirror and no lease.
    pub fn publication_fence(
        &self,
    ) -> Option<Arc<dyn Fn() -> futures::future::BoxFuture<'static, Result<()>> + Send + Sync>>
    {
        let mirror = self.mirror.clone()?;
        Some(Arc::new(move || {
            let mirror = mirror.clone();
            Box::pin(async move { mirror.verify_lease_owner().await })
                as futures::future::BoxFuture<'static, Result<()>>
        }))
    }

    /// Recover the mirror parts of abandoned writer namespaces into staging.
    ///
    /// A namespace whose lease has expired belongs to a writer that is either
    /// dead or replaced — the host-replacement case the instance identity
    /// cannot cover on its own, since a replacement host stages under a fresh
    /// path and therefore a fresh identity. Its acknowledged, uncommitted
    /// transactions are restored here and committed by this writer; live
    /// writers (unexpired lease) are never touched.
    ///
    /// Returns the segments restored and the namespaces claimed. A local table
    /// has no mirror, so this is a no-op for it.
    pub async fn recover_abandoned_writers(&self) -> Result<crate::core::wal::AbandonedRecovery> {
        match &self.mirror {
            Some(mirror) => mirror.recover_abandoned_writers(&self.dir).await,
            None => Ok(crate::core::wal::AbandonedRecovery::default()),
        }
    }

    /// This writer's staging-namespace identity and the fencing epoch its
    /// lease currently holds, for the manifest publication fence.
    pub fn fence_identity(&self) -> Option<(String, u64)> {
        let mirror = self.mirror.as_ref()?;
        Some((
            mirror.instance.clone(),
            mirror.lease_epoch.load(Ordering::Relaxed),
        ))
    }

    /// Reclaim the mirror parts whose transactions have all committed.
    ///
    /// Returns the number of parts removed. A local table has no mirror, so this
    /// is a no-op for it.
    pub async fn prune_mirror_committed(&self, committed: &HashSet<uuid::Uuid>) -> Result<usize> {
        match &self.mirror {
            Some(mirror) => mirror.prune_committed_parts(committed).await,
            None => Ok(0),
        }
    }

    /// Prune committed segments, deleting their uploaded parts as well.
    ///
    /// The synchronous variant only knows about staging; a remote table must
    /// drop the object-store copy too or the bucket keeps every acknowledged
    /// write forever.
    pub async fn prune_committed_segments_async(
        &self,
        committed: &HashSet<uuid::Uuid>,
    ) -> Result<Vec<PathBuf>> {
        let removed = self.prune_committed_segments(committed)?;
        if let Some(mirror) = &self.mirror {
            for path in &removed {
                if let Err(e) = mirror.delete_segment(path).await {
                    crate::telemetry::metrics::WAL_PRUNE_FAILURES_TOTAL.inc();
                    tracing::warn!(
                        segment = %path.display(),
                        error = %e,
                        "Failed to delete a pruned WAL segment from the object store"
                    );
                }
            }
        }
        Ok(removed)
    }
}

impl Default for WalConfig {
    fn default() -> Self {
        Self {
            compact_threshold_mb: 1024,
            sync_batch_size: 10,
            sync_interval_ms: 100,
        }
    }
}

impl WalConfig {
    pub fn from_env() -> Self {
        Self {
            compact_threshold_mb: std::env::var("BDB_WAL_COMPACT_MB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1024),
            sync_batch_size: std::env::var("BDB_WAL_SYNC_BATCH_SIZE")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(10),
            sync_interval_ms: std::env::var("BDB_WAL_SYNC_INTERVAL_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(100),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecordHeader {
    pub tx_id: uuid::Uuid,
    pub sequence_number: u64,
}

/// Tag an Arrow RecordBatch with transaction identity metadata for the WAL.
pub fn tag_batch_with_wal_tx(
    batch: &RecordBatch,
    tx_id: uuid::Uuid,
    seq: u64,
) -> Result<RecordBatch> {
    let mut metadata = batch.schema().metadata().clone();
    metadata.insert("benodb:tx_id".to_string(), tx_id.to_string());
    metadata.insert("benodb:seq".to_string(), seq.to_string());
    let schema = Arc::new(batch.schema().as_ref().clone().with_metadata(metadata));
    RecordBatch::try_new(schema, batch.columns().to_vec()).map_err(Into::into)
}

/// Stamp a batch with the table epoch it was buffered under.
///
/// The epoch rides in the schema metadata next to `benodb:tx_id`, so it
/// survives the WAL and replay: recovery fences batches stamped before the
/// current table epoch, which is how a truncate by one writer keeps a
/// concurrent writer from resurrecting truncated rows.
pub fn with_wal_epoch(batch: &RecordBatch, epoch: u64) -> Result<RecordBatch> {
    let mut metadata = batch.schema().metadata().clone();
    metadata.insert("benodb:epoch".to_string(), epoch.to_string());
    let schema = Arc::new(batch.schema().as_ref().clone().with_metadata(metadata));
    RecordBatch::try_new(schema, batch.columns().to_vec()).map_err(Into::into)
}

/// Extract the table epoch a batch was buffered under, if stamped.
///
/// Unstamped batches (written before epoch fencing existed) read as epoch 0,
/// which is the epoch of a table that was never truncated.
pub fn extract_wal_epoch(batch: &RecordBatch) -> Option<u64> {
    batch
        .schema()
        .metadata()
        .get("benodb:epoch")
        .and_then(|s| s.parse::<u64>().ok())
}

/// Extract transaction identity metadata from an Arrow RecordBatch if present.
pub fn extract_wal_tx(batch: &RecordBatch) -> Option<WalRecordHeader> {
    let schema = batch.schema();
    let meta = schema.metadata();
    let tx_id_str = meta.get("benodb:tx_id")?;
    let seq_str = meta.get("benodb:seq")?;
    let tx_id = uuid::Uuid::parse_str(tx_id_str).ok()?;
    let sequence_number = seq_str.parse::<u64>().ok()?;
    Some(WalRecordHeader {
        tx_id,
        sequence_number,
    })
}

enum LogOp {
    Append(RecordBatch, oneshot::Sender<Result<()>>),
    AppendSync(RecordBatch, oneshot::Sender<Result<()>>),
    Flush(oneshot::Sender<Result<()>>),
    Rotate(oneshot::Sender<Result<()>>),
    TruncateAll(oneshot::Sender<Result<()>>),
    Compact(oneshot::Sender<Result<()>>),
}

fn seal_active_writer(
    writer_opt: &mut Option<StreamWriter<File>>,
    current_schema: &mut Option<SchemaRef>,
    segments: &Arc<parking_lot::Mutex<WalSegmentRegistry>>,
) {
    if let Some(mut old_w) = writer_opt.take() {
        let _ = old_w.finish();
        let _ = old_w.get_ref().sync_data();
    }
    *current_schema = None;
    let mut reg = segments.lock();
    if let Some(active) = reg.active.take() {
        reg.sealed.push(active);
    }
    observe_wal_backlog(&reg);
}

/// Flush staging, upload what this flush covers, then acknowledge.
///
/// The order is the durability contract: a caller waiting on a sync reply must
/// not observe `Ok` until the batch is in the mirror (when one is configured)
/// as well as in staging. A failed upload leaves the batches queued, so the
/// next flush retries them rather than losing them.
async fn sync_and_notify_pending(
    writer_opt: &mut Option<StreamWriter<File>>,
    pending_syncs: &mut Vec<oneshot::Sender<Result<()>>>,
    mirror: Option<&Arc<WalMirror>>,
    _segments: &Arc<parking_lot::Mutex<WalSegmentRegistry>>,
    pending_mirror: &mut Vec<(String, RecordBatch)>,
) -> Result<()> {
    let mut outcome = match writer_opt.as_mut() {
        Some(wal_writer) => sync_wal(wal_writer),
        None => Ok(()),
    };

    if outcome.is_ok() {
        if let (Some(mirror), false) = (mirror, pending_mirror.is_empty()) {
            // Every pending batch is already attributed to the segment that
            // owns it, so the upload needs no registry state.
            outcome = mirror.upload(pending_mirror).await;
        }
    }

    match outcome {
        Ok(()) => {
            pending_mirror.clear();
            for tx in pending_syncs.drain(..) {
                let _ = tx.send(Ok(()));
            }
            Ok(())
        }
        Err(e) => {
            let msg = e.to_string();
            for tx in pending_syncs.drain(..) {
                let _ = tx.send(Err(anyhow::anyhow!("{msg}")));
            }
            Err(anyhow::anyhow!("{msg}"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn ensure_worker_writer<'a>(
    dir: &Path,
    batch_schema: &SchemaRef,
    writer_opt: &'a mut Option<StreamWriter<File>>,
    current_schema: &mut Option<SchemaRef>,
    pending_syncs: &mut Vec<oneshot::Sender<Result<()>>>,
    batch_count: &mut usize,
    segments: &Arc<parking_lot::Mutex<WalSegmentRegistry>>,
    mirror: Option<&Arc<WalMirror>>,
    pending_mirror: &mut Vec<(String, RecordBatch)>,
) -> Result<&'a mut StreamWriter<File>> {
    let schema_changed = match current_schema {
        None => true,
        Some(curr) => curr.as_ref() != batch_schema.as_ref(),
    };

    if schema_changed || writer_opt.is_none() {
        if writer_opt.is_some() {
            let sync_res = sync_and_notify_pending(
                writer_opt,
                pending_syncs,
                mirror,
                segments,
                pending_mirror,
            )
            .await;
            *batch_count = 0;
            seal_active_writer(writer_opt, current_schema, segments);
            sync_res?;
        }
        let target_path = next_wal_filename(dir);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&target_path)
            .map_err(|e| anyhow::anyhow!("Failed to open WAL: {}", e))?;
        let writer = StreamWriter::try_new(file, batch_schema)
            .map_err(|e| anyhow::anyhow!("Failed to create WAL writer: {}", e))?;
        *current_schema = Some(batch_schema.clone());
        {
            let mut reg = segments.lock();
            reg.active = Some(WalSegmentEntry {
                path: target_path,
                txs: HashSet::new(),
                has_untagged: false,
            });
        }
        *writer_opt = Some(writer);
    }

    writer_opt
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("WAL writer unexpectedly absent after initialization"))
}

/// Attribute a written batch to the active staging segment for mirror upload.
///
/// Returns `Err` when no active segment exists: the batch is in staging, but
/// a mirror copy cannot be attributed to an owner, so the write must not be
/// acknowledged — a misattributed copy could be reclaimed by another
/// segment's prune while this batch is still uncommitted.
fn attribute_batch_to_active_segment(
    batch: RecordBatch,
    segments: &Arc<parking_lot::Mutex<WalSegmentRegistry>>,
) -> Result<(String, RecordBatch)> {
    let name = {
        let reg = segments.lock();
        reg.active
            .as_ref()
            .and_then(|e| e.path.file_name())
            .and_then(|n| n.to_str())
            .map(|s| s.to_string())
    };
    match name {
        Some(name) => Ok((name, batch)),
        None => Err(anyhow::anyhow!(
            "WAL mirror: no active segment to attribute the written batch to"
        )),
    }
}

fn record_batch_tx(batch: &RecordBatch, segments: &Arc<parking_lot::Mutex<WalSegmentRegistry>>) {
    let mut reg = segments.lock();
    if let Some(active) = reg.active.as_mut() {
        if let Some(hdr) = extract_wal_tx(batch) {
            active.txs.insert(hdr.tx_id);
        } else {
            active.has_untagged = true;
        }
    }
}

fn remove_all_wal_files(dir: &Path) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("arrow") {
            match std::fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}

fn compact_wal_directory(
    dir: &Path,
    segments: &Arc<parking_lot::Mutex<WalSegmentRegistry>>,
) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }

    let mut wal_files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("arrow") {
            wal_files.push(path);
        }
    }
    wal_files.sort();

    if wal_files.is_empty() {
        return Ok(());
    }

    let mut all_batches = Vec::new();
    for path in &wal_files {
        match open_wal_segment(path)? {
            OpenedWalSegment::Vanished | OpenedWalSegment::Empty => continue,
            OpenedWalSegment::Reader(ipc_reader) => {
                for b in ipc_reader {
                    all_batches.push(b?);
                }
            }
        }
    }

    if all_batches.len() <= 1 && wal_files.len() <= 1 {
        return Ok(());
    }
    if all_batches.is_empty() {
        for path in &wal_files {
            let _ = std::fs::remove_file(path);
        }
        let mut reg = segments.lock();
        reg.sealed.retain(|e| !wal_files.contains(&e.path));
        return Ok(());
    }

    // Group batches sharing an exact schema (including WAL tx metadata) so compaction
    // consolidates batches without ever stripping or mixing per-tx `benodb:tx_id` tags.
    let mut new_entries: Vec<(PathBuf, RecordBatch)> = Vec::new();
    let mut grouped: Vec<(SchemaRef, Vec<RecordBatch>)> = Vec::new();
    for batch in all_batches {
        let schema = batch.schema();
        if let Some((_, group)) = grouped
            .iter_mut()
            .find(|(s, _)| s.as_ref() == schema.as_ref())
        {
            group.push(batch);
        } else {
            grouped.push((schema, vec![batch]));
        }
    }

    let single_schema_multiple_batches = grouped.len() == 1 && grouped[0].1.len() > 1;
    let has_multi_batch_group = grouped.iter().any(|(_, g)| g.len() > 1);
    if !has_multi_batch_group && wal_files.len() <= grouped.len() {
        return Ok(());
    }

    for (schema, group) in grouped {
        let consolidated = if group.len() == 1 {
            group
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("empty group"))?
        } else {
            arrow::compute::concat_batches(&schema, &group)
                .context("Failed to concatenate batches during WAL compaction")?
        };
        let target_path = next_wal_filename(dir);
        let temp_path = target_path.with_extension("arrow.tmp");
        {
            let temp_file = File::create(&temp_path).context("Failed to create temp WAL file")?;
            let mut temp_writer = StreamWriter::try_new(temp_file, &schema)?;
            temp_writer.write(&consolidated)?;
            temp_writer.finish()?;
            temp_writer
                .into_inner()
                .map_err(|e| anyhow::anyhow!("WAL compaction flush error: {e}"))?
                .sync_all()?;
        }
        std::fs::rename(&temp_path, &target_path).context("Failed to replace WAL file")?;
        new_entries.push((target_path, consolidated));
    }

    for stale_path in &wal_files {
        match std::fs::remove_file(stale_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    sync_dir(dir)?;

    {
        let mut reg = segments.lock();
        reg.sealed.retain(|e| !wal_files.contains(&e.path));
        for (path, batch) in &new_entries {
            let mut txs = HashSet::new();
            let mut has_untagged = false;
            if let Some(hdr) = extract_wal_tx(batch) {
                txs.insert(hdr.tx_id);
            } else {
                has_untagged = true;
            }
            reg.sealed.push(WalSegmentEntry {
                path: path.clone(),
                txs,
                has_untagged,
            });
        }
    }

    if single_schema_multiple_batches {
        tracing::info!("WAL: Compacted multiple batches into 1 batch");
    } else {
        tracing::info!(
            "WAL: Compacted {} file(s) into {} file(s)",
            wal_files.len(),
            new_entries.len()
        );
    }

    Ok(())
}

impl std::fmt::Debug for WriteAheadLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriteAheadLog")
            .field("dir", &self.dir)
            .field("path", &self.path)
            .field("schema", &self.schema)
            .finish()
    }
}

impl WriteAheadLog {
    /// Open or create a WAL directory.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        let path = next_wal_filename(&dir);

        Self {
            dir,
            path,
            writer: None,
            schema: None,
            tx: None,
            config: WalConfig::default(),
            segments: Arc::new(parking_lot::Mutex::new(WalSegmentRegistry::default())),
            mirror: None,
            lease_ttl_override: None,
        }
    }

    /// Override the writer lease TTL for the mirror created by a subsequent
    /// `with_object_store_mirror`. Tests use this to exercise the expiry
    /// boundary without waiting for the default 120 seconds.
    pub fn with_lease_ttl(mut self, secs: u64) -> Self {
        self.lease_ttl_override = Some(secs);
        self
    }

    pub fn with_config(mut self, config: WalConfig) -> Self {
        self.config = config;
        self
    }

    /// Return the set of transaction UUIDs belonging to sealed WAL segments still on disk.
    pub fn sealed_txs(&self) -> HashSet<uuid::Uuid> {
        let reg = self.segments.lock();
        reg.sealed
            .iter()
            .flat_map(|e| e.txs.iter().copied())
            .collect()
    }

    /// Register a WAL segment recovered on startup so watermark pruning can delete it
    /// once all its transactions (including assigned synthetic UUIDs for legacy untagged
    /// records) have committed to the manifest.
    pub fn register_recovered_segment(&self, path: PathBuf, txs: HashSet<uuid::Uuid>) {
        let mut reg = self.segments.lock();
        if let Some(existing) = reg.sealed.iter_mut().find(|e| e.path == path) {
            existing.txs.extend(txs);
        } else {
            reg.sealed.push(WalSegmentEntry {
                path,
                txs,
                has_untagged: false,
            });
        }
        observe_wal_backlog(&reg);
    }

    /// Prune sealed WAL segments whose transaction sets are completely contained in
    /// `committed`. Active in-progress segments and sealed segments containing uncommitted
    /// or untagged writes are never deleted.
    pub fn prune_committed_segments(
        &self,
        committed: &HashSet<uuid::Uuid>,
    ) -> Result<Vec<PathBuf>> {
        let candidates: Vec<WalSegmentEntry> = {
            let mut reg = self.segments.lock();
            let mut keep = Vec::with_capacity(reg.sealed.len());
            let mut prune = Vec::new();
            for entry in reg.sealed.drain(..) {
                if !entry.has_untagged && entry.txs.is_subset(committed) {
                    prune.push(entry);
                } else {
                    keep.push(entry);
                }
            }
            reg.sealed = keep;
            prune
        };

        let mut removed = Vec::new();
        let mut failed = Vec::new();
        let mut first_err: Option<anyhow::Error> = None;

        for entry in candidates {
            match std::fs::remove_file(&entry.path) {
                Ok(()) => removed.push(entry.path),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    removed.push(entry.path);
                }
                Err(e) => {
                    crate::telemetry::metrics::WAL_PRUNE_FAILURES_TOTAL.inc();
                    if first_err.is_none() {
                        first_err = Some(anyhow::Error::from(e));
                    }
                    failed.push(entry);
                }
            }
        }

        {
            let mut reg = self.segments.lock();
            if !failed.is_empty() {
                reg.sealed.extend(failed);
            }
            observe_wal_backlog(&reg);
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        Ok(removed)
    }

    /// Start a background worker for asynchronous writes.
    pub fn spawn_worker(&mut self) -> Result<()> {
        if self.tx.is_some() {
            return Ok(());
        }

        let (tx, mut rx) = mpsc::channel::<LogOp>(1024);
        self.tx = Some(tx);

        // Move state into worker
        let dir = self.dir.clone();
        let mut writer_opt: Option<StreamWriter<File>> = self.writer.take();
        let config = self.config.clone();
        let mut current_schema: Option<SchemaRef> = self.schema.take();
        let segments = self.segments.clone();
        let mirror = self.mirror.clone();
        let mut pending_mirror: Vec<(String, RecordBatch)> = Vec::new();

        tokio::spawn(async move {
            let mut pending_syncs: Vec<oneshot::Sender<Result<()>>> = Vec::new();
            let mut batch_count: usize = 0;

            let sync_batch_size = config.sync_batch_size;
            let sync_interval_ms = config.sync_interval_ms;

            loop {
                let timeout =
                    tokio::time::sleep(std::time::Duration::from_millis(sync_interval_ms));

                tokio::select! {
                    msg = rx.recv() => {
                        match msg {
                            Some(LogOp::Append(batch, reply_tx)) => {
                                let writer = match ensure_worker_writer(
                                    &dir,
                                    &batch.schema(),
                                    &mut writer_opt,
                                    &mut current_schema,
                                    &mut pending_syncs,
                                    &mut batch_count,
                                    &segments,
                                    mirror.as_ref(),
                                    &mut pending_mirror,
                                ).await {
                                    Ok(w) => w,
                                    Err(e) => {
                                        let _ = reply_tx.send(Err(e));
                                        continue;
                                    }
                                };

                                let t_wal_write = std::time::Instant::now();
                                let rows = batch.num_rows();
                                if let Err(e) = writer.write(&batch) {
                                    let _ = reply_tx.send(Err(anyhow::anyhow!("WAL write failed: {}", e)));
                                } else {
                                    record_batch_tx(&batch, &segments);
                                    if mirror.is_some() {
                                        match attribute_batch_to_active_segment(batch, &segments)
                                        {
                                            Ok(attributed) => pending_mirror.push(attributed),
                                            Err(e) => {
                                                let _ = reply_tx.send(Err(e));
                                                continue;
                                            }
                                        }
                                    }
                                    tracing::debug!(
                                        rows,
                                        wal_writer_write_ms = t_wal_write.elapsed().as_millis(),
                                        "wal_writer write timing"
                                    );
                                    pending_syncs.push(reply_tx);
                                    batch_count += 1;

                                    if batch_count >= sync_batch_size {
                                        let _ = sync_and_notify_pending(&mut writer_opt, &mut pending_syncs, mirror.as_ref(), &segments, &mut pending_mirror).await;
                                        batch_count = 0;
                                    }
                                }
                            }
                            Some(LogOp::AppendSync(batch, reply_tx)) => {
                                let writer = match ensure_worker_writer(
                                    &dir,
                                    &batch.schema(),
                                    &mut writer_opt,
                                    &mut current_schema,
                                    &mut pending_syncs,
                                    &mut batch_count,
                                    &segments,
                                    mirror.as_ref(),
                                    &mut pending_mirror,
                                ).await {
                                    Ok(w) => w,
                                    Err(e) => {
                                        let _ = reply_tx.send(Err(e));
                                        continue;
                                    }
                                };

                                if let Err(e) = writer.write(&batch) {
                                    let _ = reply_tx.send(Err(anyhow::anyhow!("WAL write failed: {}", e)));
                                } else {
                                    record_batch_tx(&batch, &segments);
                                    if mirror.is_some() {
                                        match attribute_batch_to_active_segment(batch, &segments)
                                        {
                                            Ok(attributed) => pending_mirror.push(attributed),
                                            Err(e) => {
                                                let _ = reply_tx.send(Err(e));
                                                continue;
                                            }
                                        }
                                    }
                                    pending_syncs.push(reply_tx);
                                    let _ = sync_and_notify_pending(&mut writer_opt, &mut pending_syncs, mirror.as_ref(), &segments, &mut pending_mirror).await;
                                    batch_count = 0;
                                }
                            }
                            Some(LogOp::Flush(reply_tx)) => {
                                let res = sync_and_notify_pending(&mut writer_opt, &mut pending_syncs, mirror.as_ref(), &segments, &mut pending_mirror).await;
                                batch_count = 0;
                                let _ = reply_tx.send(res);
                            }
                            Some(LogOp::Rotate(reply_tx)) => {
                                let sync_res = sync_and_notify_pending(&mut writer_opt, &mut pending_syncs, mirror.as_ref(), &segments, &mut pending_mirror).await;
                                batch_count = 0;
                                seal_active_writer(&mut writer_opt, &mut current_schema, &segments);
                                let _ = reply_tx.send(sync_res);
                            }
                            Some(LogOp::TruncateAll(reply_tx)) => {
                                seal_active_writer(&mut writer_opt, &mut current_schema, &segments);
                                for tx in pending_syncs.drain(..) {
                                    let _ = tx.send(Ok(()));
                                }
                                batch_count = 0;
                                {
                                    let mut reg = segments.lock();
                                    reg.active = None;
                                    reg.sealed.clear();
                                }
                                pending_mirror.clear();
                                let res = match remove_all_wal_files(&dir) {
                                    Ok(()) => match mirror.as_ref() {
                                        Some(m) => m.delete_all().await,
                                        None => Ok(()),
                                    },
                                    Err(e) => Err(e),
                                };
                                let _ = reply_tx.send(res);
                            }
                            Some(LogOp::Compact(reply_tx)) => {
                                let sync_res = sync_and_notify_pending(&mut writer_opt, &mut pending_syncs, mirror.as_ref(), &segments, &mut pending_mirror).await;
                                batch_count = 0;
                                seal_active_writer(&mut writer_opt, &mut current_schema, &segments);
                                let res = match sync_res {
                                    Ok(()) => compact_wal_directory(&dir, &segments),
                                    Err(e) => Err(e),
                                };
                                // Compaction rewrote the segments, so the parts that
                                // described the old layout no longer describe staging.
                                let res = match res {
                                    Ok(()) => match mirror.as_ref() {
                                        Some(m) => m.replace_all(&dir).await.map_err(|e| {
                                            anyhow::anyhow!(
                                                "WAL compaction rewrote staging but the object-store mirror was not refreshed; the previous generation stays readable: {e}"
                                            )
                                        }),
                                        None => Ok(()),
                                    },
                                    Err(e) => Err(e),
                                };
                                let _ = reply_tx.send(res);
                            }
                            None => break,
                        }
                    }
                    _ = timeout => {
                        if !pending_syncs.is_empty() {
                            let _ = sync_and_notify_pending(&mut writer_opt, &mut pending_syncs, mirror.as_ref(), &segments, &mut pending_mirror).await;
                            batch_count = 0;
                        }
                       // Lease heartbeat independent of write traffic: an
                       // idle writer must keep its lease fresh, or another
                       // writer would declare its namespace abandoned and
                       // recover its acknowledged transactions. Claimed
                       // abandoned namespaces are heartbeated too, so a
                       // live claimant is not re-taken-over.
                       if let Some(mirror) = mirror.as_ref() {
                           let now = unix_secs();
                           let last = mirror.last_lease_refresh.load(Ordering::Relaxed);
                           if now.saturating_sub(last) >= mirror.lease_ttl_secs / 3 {
                               if let Err(e) = mirror.renew_lease().await {
                                   tracing::warn!(
                                       error = %e,
                                       "WAL writer lease renewal failed; the writer is fenced"
                                   );
                               }
                               if let Err(e) = mirror.heartbeat_claimed_leases().await {
                                   tracing::warn!(
                                       error = %e,
                                       "Failed to heartbeat a claimed namespace's lease"
                                   );
                               }
                           }
                       }
                   }
                }
            }

            // Final cleanup when channel closes — drain any remaining queued messages.
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    LogOp::Append(batch, reply_tx) | LogOp::AppendSync(batch, reply_tx) => {
                        match ensure_worker_writer(
                            &dir,
                            &batch.schema(),
                            &mut writer_opt,
                            &mut current_schema,
                            &mut pending_syncs,
                            &mut batch_count,
                            &segments,
                            mirror.as_ref(),
                            &mut pending_mirror,
                        )
                        .await
                        {
                            Ok(writer) => {
                                if let Err(e) = writer.write(&batch) {
                                    let _ = reply_tx
                                        .send(Err(anyhow::anyhow!("WAL write failed: {}", e)));
                                } else {
                                    record_batch_tx(&batch, &segments);
                                    if mirror.is_some() {
                                        match attribute_batch_to_active_segment(batch, &segments) {
                                            Ok(attributed) => pending_mirror.push(attributed),
                                            Err(e) => {
                                                let _ = reply_tx.send(Err(e));
                                                continue;
                                            }
                                        }
                                    }
                                    pending_syncs.push(reply_tx);
                                }
                            }
                            Err(e) => {
                                let _ = reply_tx.send(Err(e));
                            }
                        }
                    }
                    LogOp::Flush(reply_tx) => {
                        let res = sync_and_notify_pending(
                            &mut writer_opt,
                            &mut pending_syncs,
                            mirror.as_ref(),
                            &segments,
                            &mut pending_mirror,
                        )
                        .await;
                        let _ = reply_tx.send(res);
                    }
                    LogOp::Rotate(reply_tx) => {
                        let res = sync_and_notify_pending(
                            &mut writer_opt,
                            &mut pending_syncs,
                            mirror.as_ref(),
                            &segments,
                            &mut pending_mirror,
                        )
                        .await;
                        seal_active_writer(&mut writer_opt, &mut current_schema, &segments);
                        let _ = reply_tx.send(res);
                    }
                    LogOp::TruncateAll(reply_tx) => {
                        seal_active_writer(&mut writer_opt, &mut current_schema, &segments);
                        for tx in pending_syncs.drain(..) {
                            let _ = tx.send(Ok(()));
                        }
                        {
                            let mut reg = segments.lock();
                            reg.active = None;
                            reg.sealed.clear();
                        }
                        pending_mirror.clear();
                        let res = match remove_all_wal_files(&dir) {
                            Ok(()) => match mirror.as_ref() {
                                Some(m) => m.delete_all().await,
                                None => Ok(()),
                            },
                            Err(e) => Err(e),
                        };
                        let _ = reply_tx.send(res);
                    }
                    LogOp::Compact(reply_tx) => {
                        let sync_res = sync_and_notify_pending(
                            &mut writer_opt,
                            &mut pending_syncs,
                            mirror.as_ref(),
                            &segments,
                            &mut pending_mirror,
                        )
                        .await;
                        seal_active_writer(&mut writer_opt, &mut current_schema, &segments);
                        let res = match sync_res {
                            Ok(()) => compact_wal_directory(&dir, &segments),
                            Err(e) => Err(e),
                        };
                        let res = match res {
                            Ok(()) => match mirror.as_ref() {
                                Some(m) => m.replace_all(&dir).await.map_err(|e| {
                                    anyhow::anyhow!(
                                        "WAL compaction rewrote staging but the object-store mirror was not refreshed; the previous generation stays readable: {e}"
                                    )
                                }),
                                None => Ok(()),
                            },
                            Err(e) => Err(e),
                        };
                        let _ = reply_tx.send(res);
                    }
                }
            }

            let _ = sync_and_notify_pending(
                &mut writer_opt,
                &mut pending_syncs,
                mirror.as_ref(),
                &segments,
                &mut pending_mirror,
            )
            .await;
            if let Some(mut writer) = writer_opt {
                let _ = writer.finish();
                if let Err(e) = writer.get_ref().sync_all() {
                    tracing::error!("Final WAL sync failed: {}", e);
                }
            }
        });

        Ok(())
    }

    /// Append a batch to the log asynchronously.
    pub async fn append_async(&self, batch: RecordBatch) -> Result<()> {
        if let Some(tx) = &self.tx {
            let (reply_tx, reply_rx) = oneshot::channel();
            tx.send(LogOp::Append(batch, reply_tx))
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker channel closed"))?;

            reply_rx
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker dropped request"))?
        } else {
            // Fallback to sync? Or error?
            anyhow::bail!("WAL worker not started. Call spawn_worker() first.");
        }
    }

    /// Append a batch to the WAL without waiting for the fsync reply.
    /// Returns as soon as the batch is handed off to the WAL worker channel.
    /// The worker still persists and syncs on its own schedule — durability is maintained
    /// but the write path is not blocked by disk I/O latency.
    pub async fn append_fire_and_forget(&self, batch: RecordBatch) -> Result<()> {
        if let Some(tx) = &self.tx {
            // We still create a reply channel so the WAL worker can function normally,
            // but we intentionally drop reply_rx — the worker reply will silently fail,
            // which is fine because we don't need to wait for it.
            let (reply_tx, _reply_rx) = oneshot::channel();
            tx.send(LogOp::Append(batch, reply_tx))
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker channel closed"))?;
            Ok(())
        } else {
            anyhow::bail!("WAL worker not started. Call spawn_worker() first.");
        }
    }

    /// Append a batch to the WAL and immediately sync to disk before returning.
    /// This provides strict synchronous durability guarantees.
    pub async fn append_sync(&self, batch: RecordBatch) -> Result<()> {
        if let Some(tx) = &self.tx {
            let (reply_tx, reply_rx) = oneshot::channel();
            tx.send(LogOp::AppendSync(batch, reply_tx))
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker channel closed"))?;

            reply_rx
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker dropped request"))?
        } else {
            anyhow::bail!("WAL worker not started. Call spawn_worker() first.");
        }
    }

    /// Explicitly flush and sync all pending WAL writes to durable storage.
    pub async fn flush_async(&self) -> Result<()> {
        if let Some(tx) = &self.tx {
            let (reply_tx, reply_rx) = oneshot::channel();
            tx.send(LogOp::Flush(reply_tx))
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker channel closed"))?;

            reply_rx
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker dropped request"))?
        } else {
            Ok(())
        }
    }

    /// Flush, finish, and seal the active WAL writer segment so subsequent
    /// writes open a new segment file and the sealed segment can be safely
    /// watermark-pruned after commit without dropping concurrent writes.
    pub async fn rotate_async(&self) -> Result<()> {
        if let Some(tx) = &self.tx {
            let (reply_tx, reply_rx) = oneshot::channel();
            tx.send(LogOp::Rotate(reply_tx))
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker channel closed"))?;

            reply_rx
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker dropped request"))?
        } else {
            Ok(())
        }
    }

    /// Synchronize with the worker to seal and remove every WAL segment file
    /// (used on full table truncate).
    pub async fn truncate_all_async(&self) -> Result<()> {
        if let Some(tx) = &self.tx {
            let (reply_tx, reply_rx) = oneshot::channel();
            tx.send(LogOp::TruncateAll(reply_tx))
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker channel closed"))?;

            reply_rx
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker dropped request"))?
        } else {
            {
                let mut reg = self.segments.lock();
                reg.active = None;
                reg.sealed.clear();
            }
            remove_all_wal_files(&self.dir)
        }
    }

    /// Consolidate WAL segments through the owning worker so active writer fds
    /// are closed cleanly prior to compaction.
    pub async fn compact_async(&self) -> Result<()> {
        if let Some(tx) = &self.tx {
            let (reply_tx, reply_rx) = oneshot::channel();
            tx.send(LogOp::Compact(reply_tx))
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker channel closed"))?;

            reply_rx
                .await
                .map_err(|_| anyhow::anyhow!("WAL worker dropped request"))?
        } else {
            compact_wal_directory(&self.dir, &self.segments)
        }
    }

    /// Replay all log files in the WAL directory, preserving per-segment paths and batches.
    pub fn replay_with_segments(&self) -> Result<(Vec<RecordBatch>, Vec<WalRecoveredSegment>)> {
        if !self.dir.exists() {
            return Ok((Vec::new(), Vec::new()));
        }

        let entries = match std::fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok((Vec::new(), Vec::new()));
            }
            Err(e) => return Err(e.into()),
        };

        let mut wal_files = Vec::new();
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("arrow") {
                wal_files.push(path);
            }
        }
        wal_files.sort();

        let mut all_batches = Vec::new();
        let mut segments = Vec::with_capacity(wal_files.len());

        for path in wal_files {
            match open_wal_segment(&path)? {
                OpenedWalSegment::Vanished => continue,
                OpenedWalSegment::Empty => {
                    segments.push(WalRecoveredSegment {
                        path,
                        batches: Vec::new(),
                    });
                }
                OpenedWalSegment::Reader(ipc_reader) => {
                    let mut seg_batches = Vec::new();
                    for item in ipc_reader {
                        let b = item?;
                        all_batches.push(b.clone());
                        seg_batches.push(b);
                    }
                    segments.push(WalRecoveredSegment {
                        path,
                        batches: seg_batches,
                    });
                }
            }
        }

        Ok((all_batches, segments))
    }

    /// Replay all log files in the WAL directory and return an iterator of batches.
    /// This should be used on startup for memory-efficient recovery.
    pub fn replay_stream(&self) -> Result<Box<dyn Iterator<Item = Result<RecordBatch>>>> {
        if !self.dir.exists() {
            return Ok(Box::new(std::iter::empty()));
        }

        // 1. List all .arrow files in the directory
        let entries = match std::fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Box::new(std::iter::empty()));
            }
            Err(e) => return Err(e.into()),
        };
        let mut wal_files = Vec::new();

        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("arrow") {
                wal_files.push(path);
            }
        }

        // Sort for deterministic replay
        wal_files.sort();

        let mut all_iterators = Vec::new();

        for path in wal_files {
            // A concurrent commit truncates the log after applying it, so a
            // segment can disappear between the directory scan above and this
            // open. That is a *completed* segment, not corruption — reporting it
            // as corruption told the caller to intervene manually in a scenario
            // the multi-process tests exercise routinely.
            match open_wal_segment(&path)? {
                OpenedWalSegment::Vanished | OpenedWalSegment::Empty => continue,
                OpenedWalSegment::Reader(ipc_reader) => {
                    all_iterators.push(*ipc_reader);
                }
            }
        }

        Ok(Box::new(all_iterators.into_iter().flatten()))
    }

    /// Replay all log files in the WAL directory and return all batches.
    /// Legacy method, consider using replay_stream for large logs.
    pub fn replay(&self) -> Result<(Vec<RecordBatch>, Vec<String>)> {
        let stream = self.replay_stream()?;
        let mut batches = Vec::new();
        for b in stream {
            batches.push(b?);
        }

        // Return paths for cleanup (simplified for now)
        let mut paths = Vec::new();
        if self.dir.exists() {
            // Same race as `replay_stream`: a concurrent truncate can remove the
            // directory between the existence check and the scan.
            let entries = match std::fs::read_dir(&self.dir) {
                Ok(entries) => Some(entries),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(e.into()),
            };
            for entry in entries.into_iter().flatten() {
                let entry = entry?;
                let path = entry.path();
                if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("arrow") {
                    paths.push(path.to_str().context("Invalid UTF-8 in path")?.to_string());
                }
            }
        }

        Ok((batches, paths))
    }

    /// Initialize the writer with a schema.
    /// Must be called before first append.
    fn ensure_writer(&mut self, schema: SchemaRef) -> Result<()> {
        if self.writer.is_some() {
            return Ok(());
        }

        self.schema = Some(schema.clone());

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .context("Failed to open WAL file")?;

        let writer = StreamWriter::try_new(file, &schema)?;
        self.writer = Some(writer);
        Ok(())
    }

    pub fn append(&mut self, batch: &RecordBatch) -> Result<()> {
        // Ensure writer exists
        self.ensure_writer(batch.schema())?;

        if let Some(writer) = &mut self.writer {
            writer.write(batch)?;
            // Sync to disk for durability!
            writer.get_ref().sync_all()?;
        }
        Ok(())
    }

    /// Clear the log files owned by this WAL directory.
    /// Should be called after data is successfully persisted (flushed) to main storage.
    pub fn truncate(&mut self) -> Result<()> {
        if let Some(mut writer) = self.writer.take() {
            let _ = writer.finish();
        }
        self.schema = None;
        {
            let mut reg = self.segments.lock();
            reg.active = None;
            reg.sealed.clear();
            observe_wal_backlog(&reg);
        }
        remove_all_wal_files(&self.dir)
    }

    /// Delete specific log files (e.g. after replaying old logs on startup)
    pub fn cleanup_files(&self, paths: &[PathBuf]) -> Result<()> {
        for path in paths {
            if path.exists() {
                std::fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    /// Check if WAL should be compacted based on total size of all log files in the directory.
    /// Previous implementation only checked the current instance's file, missing stale logs
    /// from earlier instances that accumulate after crashes.
    pub fn should_compact(&self) -> Result<bool> {
        if !self.dir.exists() {
            return Ok(false);
        }

        let mut total_bytes: u64 = 0;
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("arrow") {
                total_bytes += entry.metadata()?.len();
            }
        }

        let threshold_bytes = self.config.compact_threshold_mb * 1024 * 1024;
        Ok(total_bytes > threshold_bytes)
    }

    /// Compact WAL by consolidating all batches into one (synchronous mode).
    pub fn compact(&mut self) -> Result<()> {
        if let Some(mut writer) = self.writer.take() {
            writer
                .finish()
                .context("Failed to finish WAL writer before compaction")?;
            writer
                .get_ref()
                .sync_all()
                .context("Failed to sync WAL writer before compaction")?;
        }
        self.schema = None;

        // 1. Replay all batches
        let (batches, _) = self.replay()?;
        if batches.is_empty() || batches.len() == 1 {
            return Ok(());
        }

        // 2. Concatenate batches
        let schema = batches[0].schema();
        let consolidated = arrow::compute::concat_batches(&schema, &batches)
            .context("Failed to concatenate batches during WAL compaction")?;

        // 3. Write to temp file and fsync before atomic rename
        let temp_path = self.path.with_extension("arrow.tmp");
        {
            let temp_file = File::create(&temp_path).context("Failed to create temp WAL file")?;
            let mut temp_writer = StreamWriter::try_new(temp_file, &schema)?;
            temp_writer.write(&consolidated)?;
            temp_writer.finish()?;
            temp_writer
                .into_inner()
                .map_err(|e| anyhow::anyhow!("WAL compaction flush error: {e}"))?
                .sync_all()
                .context("Failed to sync compacted WAL temp file")?;
        }

        // 4. Atomic replace
        std::fs::rename(&temp_path, &self.path).context("Failed to replace WAL file")?;

        // 5. Delete stale .arrow files from previous WAL instances.
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let stale_path = entry.path();
            if stale_path.is_file()
                && stale_path.extension().and_then(|s| s.to_str()) == Some("arrow")
                && stale_path != self.path
            {
                tracing::debug!("WAL: Removing stale log file: {:?}", stale_path);
                std::fs::remove_file(&stale_path)?;
            }
        }
        sync_dir(&self.dir)?;

        self.writer = None;

        tracing::info!("WAL: Compacted {} batches into 1 batch", batches.len());
        Ok(())
    }
}

impl Drop for WriteAheadLog {
    fn drop(&mut self) {
        // Only finish if we have a direct writer (synchronous mode)
        // If tx is Some, the worker handles the finish.
        if self.tx.is_none() {
            if let Some(mut writer) = self.writer.take() {
                let _ = writer.finish();
                if let Ok(file) = writer.into_inner() {
                    let _ = file.sync_all();
                }
            }
        }
    }
}

/// A StreamingBuffer aggregates a continuous stream of row batches and periodically flushes them
/// via the Table's WAL and commits to Iceberg snapshots based on a size threshold or time interval.
pub struct StreamingBuffer {
    tx: mpsc::Sender<RecordBatch>,
}

impl StreamingBuffer {
    pub fn new(
        table: Arc<crate::core::table::Table>,
        batch_size_threshold: usize,
        interval_ms: u64,
    ) -> Self {
        let (tx, mut rx) = mpsc::channel::<RecordBatch>(1024);

        tokio::spawn(async move {
            let mut tick = tokio::time::interval(tokio::time::Duration::from_millis(interval_ms));
            let mut buffered_rows = 0;

            loop {
                tokio::select! {
                    Some(batch) = rx.recv() => {
                        let rows = batch.num_rows();
                        if let Err(e) = table.write_async(vec![batch]).await {
                            tracing::error!("StreamingBuffer write error: {}", e);
                        }
                        buffered_rows += rows;

                        if buffered_rows >= batch_size_threshold {
                            if let Err(e) = table.commit_async().await {
                                tracing::error!("StreamingBuffer commit error: {}", e);
                            }
                            buffered_rows = 0;
                        }
                    }
                    _ = tick.tick() => {
                        if buffered_rows > 0 {
                            if let Err(e) = table.commit_async().await {
                                tracing::error!("StreamingBuffer commit error: {}", e);
                            }
                            buffered_rows = 0;
                        }
                    }
                }
            }
        });

        Self { tx }
    }

    pub async fn insert(&self, batch: RecordBatch) -> Result<()> {
        self.tx
            .send(batch)
            .await
            .map_err(|_| anyhow::anyhow!("StreamingBuffer channel closed"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;
    use tempfile::tempdir;

    fn create_test_batch(start: i32, count: i32) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let ids = Int32Array::from((start..start + count).collect::<Vec<i32>>());
        RecordBatch::try_new(schema, vec![Arc::new(ids)]).unwrap()
    }

    #[test]
    fn sealed_segment_stats_count_and_size() -> Result<()> {
        // The backlog gauges read from these helpers; keep them exact. The
        // gauges themselves are process-global, so this test asserts the pure
        // inputs rather than racing other tests on the global value.
        let temp_dir = tempdir()?;
        let a = temp_dir.path().join("a.wal");
        let b = temp_dir.path().join("b.wal");
        std::fs::write(&a, vec![0u8; 100])?;
        std::fs::write(&b, vec![0u8; 250])?;

        let reg = WalSegmentRegistry {
            active: None,
            sealed: vec![
                WalSegmentEntry {
                    path: a,
                    txs: HashSet::new(),
                    has_untagged: false,
                },
                WalSegmentEntry {
                    path: b,
                    txs: HashSet::new(),
                    has_untagged: false,
                },
            ],
        };

        assert_eq!(reg.sealed_count(), 2);
        assert_eq!(reg.sealed_bytes(), 350);
        Ok(())
    }

    #[test]
    fn test_wal_basic_operations() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("test_wal");
        std::fs::create_dir_all(&wal_dir)?;

        // Test 1: Create new WAL and append
        let mut wal = WriteAheadLog::new(&wal_dir);
        let batch1 = create_test_batch(0, 10);
        wal.append(&batch1)?;

        // Test 2: Replay should return the batch
        let (replayed, _) = wal.replay()?;
        assert_eq!(replayed.len(), 1);
        assert_eq!(replayed[0].num_rows(), 10);

        // Test 3: Append another batch
        let batch2 = create_test_batch(10, 10);
        wal.append(&batch2)?;

        // Test 4: Replay should return both batches
        let (replayed, _) = wal.replay()?;
        assert_eq!(replayed.len(), 2);
        assert_eq!(replayed[0].num_rows(), 10);
        assert_eq!(replayed[1].num_rows(), 10);

        // Test 5: Truncate should clear the log
        wal.truncate()?;
        let (replayed, _) = wal.replay()?;
        assert_eq!(replayed.len(), 0);

        Ok(())
    }

    #[test]
    fn test_wal_compaction() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("test_compact_wal");
        std::fs::create_dir_all(&wal_dir)?;

        let mut wal = WriteAheadLog::new(&wal_dir);

        // Write multiple small batches
        for i in 0..5 {
            let batch = create_test_batch(i * 10, 10);
            wal.append(&batch)?;
        }

        // Verify we have 5 batches
        let (before_compact, _) = wal.replay()?;
        assert_eq!(before_compact.len(), 5);

        // Compact the WAL
        wal.compact()?;

        // After compaction, should have 1 batch with all rows
        let (after_compact, _) = wal.replay()?;
        assert_eq!(after_compact.len(), 1);
        assert_eq!(after_compact[0].num_rows(), 50);

        Ok(())
    }

    #[test]
    fn test_wal_crash_recovery() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("test_crash_wal");
        std::fs::create_dir_all(&wal_dir)?;

        // Simulate: Write some data and "crash" (drop the WAL)
        {
            let mut wal = WriteAheadLog::new(&wal_dir);
            let batch1 = create_test_batch(0, 100);
            wal.append(&batch1)?;
            let batch2 = create_test_batch(100, 100);
            wal.append(&batch2)?;
            // WAL goes out of scope here (simulating crash)
        }

        // Simulate: Restart and replay
        {
            let wal = WriteAheadLog::new(&wal_dir);
            let (recovered, _) = wal.replay()?;
            assert_eq!(recovered.len(), 2);
            assert_eq!(recovered[0].num_rows(), 100);
            assert_eq!(recovered[1].num_rows(), 100);
        }

        Ok(())
    }

    #[test]
    fn test_wal_empty_dir() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("empty_wal");
        std::fs::create_dir_all(&wal_dir)?;

        let wal = WriteAheadLog::new(&wal_dir);
        let (replayed, _) = wal.replay()?;
        assert_eq!(replayed.len(), 0);

        Ok(())
    }

    #[test]
    fn test_wal_nonexistent_dir() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("nonexistent_wal");

        let wal = WriteAheadLog::new(&wal_dir);
        let (replayed, _) = wal.replay()?;
        assert_eq!(replayed.len(), 0);

        Ok(())
    }

    #[test]
    fn test_wal_large_batches() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("large_wal");
        std::fs::create_dir_all(&wal_dir)?;

        let mut wal = WriteAheadLog::new(&wal_dir);

        // Write a large batch (100K rows)
        let large_batch = create_test_batch(0, 100_000);
        wal.append(&large_batch)?;

        // Verify replay
        let (replayed, _) = wal.replay()?;
        assert_eq!(replayed.len(), 1);
        assert_eq!(replayed[0].num_rows(), 100_000);

        Ok(())
    }

    #[test]
    fn test_wal_should_compact() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("should_compact_wal");
        std::fs::create_dir_all(&wal_dir)?;

        let config = WalConfig {
            compact_threshold_mb: 100,
            ..Default::default()
        };
        let mut wal = WriteAheadLog::new(&wal_dir).with_config(config);

        // Initially should not need compaction
        assert!(!wal.should_compact()?);

        // Write many batches to exceed 100MB threshold
        // Each batch is ~400KB (100K i32 values), so we need ~250 batches
        for i in 0..260 {
            let batch = create_test_batch(i * 100_000, 100_000);
            wal.append(&batch)?;
        }

        // Now should need compaction
        assert!(wal.should_compact()?);

        Ok(())
    }

    #[test]
    fn test_wal_multiple_schemas() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("multi_schema_wal");
        std::fs::create_dir_all(&wal_dir)?;

        let mut wal = WriteAheadLog::new(&wal_dir);

        // Write batch with one schema
        let schema1 = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch1 =
            RecordBatch::try_new(schema1, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))])?;
        wal.append(&batch1)?;

        // Truncate and start fresh
        wal.truncate()?;

        // Write batch with different schema
        let schema2 = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )]));
        let batch2 =
            RecordBatch::try_new(schema2, vec![Arc::new(Int32Array::from(vec![10, 20, 30]))])?;
        wal.append(&batch2)?;

        let (replayed, _) = wal.replay()?;
        assert_eq!(replayed.len(), 1);
        assert_eq!(replayed[0].schema().field(0).name(), "value");

        Ok(())
    }

    #[test]
    fn test_wal_compaction_preserves_data() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("compact_preserve_wal");
        std::fs::create_dir_all(&wal_dir)?;

        let mut wal = WriteAheadLog::new(&wal_dir);

        // Write specific data
        let expected_values: Vec<i32> = (0..100).collect();
        for chunk in expected_values.chunks(10) {
            let batch = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)])),
                vec![Arc::new(Int32Array::from(chunk.to_vec()))],
            )?;
            wal.append(&batch)?;
        }

        // Compact
        wal.compact()?;

        // Verify all data is preserved
        let (replayed, _) = wal.replay()?;
        assert_eq!(replayed.len(), 1);
        let ids = replayed[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();

        let actual_values: Vec<i32> = (0..ids.len()).map(|i| ids.value(i)).collect();
        assert_eq!(actual_values, expected_values);

        Ok(())
    }

    #[test]
    fn test_wal_truncated_eof_tail_preserves_complete_prefix() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("torn_tail_wal");
        std::fs::create_dir_all(&wal_dir)?;

        let batch1 = create_test_batch(0, 10);
        let batch2 = create_test_batch(10, 50);

        let mut one_batch_buf = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut one_batch_buf, &batch1.schema())?;
            w.write(&batch1)?;
        }
        let one_batch_len = one_batch_buf.len();

        let mut two_batch_buf = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut two_batch_buf, &batch1.schema())?;
            w.write(&batch1)?;
            w.write(&batch2)?;
        }
        assert!(two_batch_buf.len() > one_batch_len + 32);

        // Truncate inside the second frame across continuation, meta_len, flatbuffer, and body cuts.
        for cut_offset in [
            one_batch_len + 2,
            one_batch_len + 6,
            one_batch_len + 24,
            two_batch_buf.len() - 4,
        ] {
            let sub_dir = wal_dir.join(format!("cut_{cut_offset}"));
            std::fs::create_dir_all(&sub_dir)?;
            let seg_path = sub_dir.join("log_0001.arrow");
            std::fs::write(&seg_path, &two_batch_buf[..cut_offset])?;

            let wal = WriteAheadLog::new(&sub_dir);
            let (batches, segs) = wal.replay_with_segments()?;
            assert_eq!(
                batches.len(),
                1,
                "cut_offset={cut_offset} must preserve batch1"
            );
            assert_eq!(batches[0].num_rows(), 10);
            assert_eq!(segs.len(), 1);
            assert_eq!(segs[0].batches.len(), 1);

            let (stream_batches, _) = wal.replay()?;
            assert_eq!(stream_batches.len(), 1);
            assert_eq!(stream_batches[0].num_rows(), 10);

            let dummy_reg = Arc::new(parking_lot::Mutex::new(WalSegmentRegistry::default()));
            compact_wal_directory(&sub_dir, &dummy_reg)?;
        }

        Ok(())
    }

    #[test]
    fn test_wal_truncated_schema_header_yields_empty() -> Result<()> {
        let temp_dir = tempdir()?;
        let wal_dir = temp_dir.path().join("torn_header_wal");
        std::fs::create_dir_all(&wal_dir)?;

        let batch = create_test_batch(0, 5);
        let mut full = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut full, &batch.schema())?;
            w.write(&batch)?;
        }

        for header_cut in [0usize, 3, 6, 20] {
            let sub_dir = wal_dir.join(format!("hdr_{header_cut}"));
            std::fs::create_dir_all(&sub_dir)?;
            std::fs::write(sub_dir.join("log_0001.arrow"), &full[..header_cut])?;

            let wal = WriteAheadLog::new(&sub_dir);
            let (batches, segs) = wal.replay_with_segments()?;
            assert!(batches.is_empty(), "header_cut={header_cut}");
            assert_eq!(segs.len(), 1);
            assert!(segs[0].batches.is_empty());

            let (stream_batches, _) = wal.replay()?;
            assert!(stream_batches.is_empty());
        }

        Ok(())
    }

    #[test]
    fn test_wal_corrupt_middle_or_header_errors() -> Result<()> {
        // Case 1: garbage non-IPC header fails instead of being treated as torn EOF.
        let dir1 = tempdir()?;
        std::fs::write(dir1.path().join("log_0001.arrow"), b"CORRUPT_HEADER_BYTES")?;
        let wal1 = WriteAheadLog::new(dir1.path());
        assert!(wal1.replay_with_segments().is_err());
        assert!(wal1.replay().is_err());

        // Case 2: corrupted middle flatbuffer bytes inside batch 1 must fail.
        let dir2 = tempdir()?;
        let batch1 = create_test_batch(0, 10);
        let batch2 = create_test_batch(10, 10);

        let mut header_only = Vec::new();
        {
            let _w = StreamWriter::try_new(&mut header_only, &batch1.schema())?;
        }
        let header_len = header_only.len();

        let mut two_batches = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut two_batches, &batch1.schema())?;
            w.write(&batch1)?;
            w.write(&batch2)?;
            w.finish()?;
        }
        // Overwrite batch 1's flatbuffer bytes right after its [CONTINUATION(4), meta_len(4)].
        let flatbuf_start = header_len + 8;
        for byte in &mut two_batches[flatbuf_start..flatbuf_start + 16] {
            *byte = 0xAA;
        }
        std::fs::write(dir2.path().join("log_0001.arrow"), &two_batches)?;

        let wal2 = WriteAheadLog::new(dir2.path());
        assert!(wal2.replay_with_segments().is_err());
        assert!(wal2.replay().is_err());

        Ok(())
    }

    #[test]
    fn test_fuzz_replay_wal_bytes_handles_edge_cases() -> Result<()> {
        // Empty, truncated continuation/zero headers, and zeroed preallocated <=8B frames.
        assert!(fuzz_replay_wal_bytes(&[])?.is_empty());
        assert!(fuzz_replay_wal_bytes(&[0xFF, 0xFF])?.is_empty());
        assert!(fuzz_replay_wal_bytes(&[0x00, 0x00])?.is_empty());
        assert!(fuzz_replay_wal_bytes(&[0xFF, 0xFF, 0xFF, 0xFF, 0x10])?.is_empty());
        assert!(fuzz_replay_wal_bytes(&[0x00; 8])?.is_empty());
        // Zero schema metadata length (EOS marker immediately after continuation)
        assert!(fuzz_replay_wal_bytes(&[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0])?.is_empty());

        // Reject invalid continuation marker, negative metadata length, and oversized metadata (>64 MiB).
        assert!(fuzz_replay_wal_bytes(b"NOT_ARROW_IPC").is_err());
        assert!(fuzz_replay_wal_bytes(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]).is_err());
        let oversized = (65u32 * 1024 * 1024).to_le_bytes();
        assert!(fuzz_replay_wal_bytes(&[
            0xFF,
            0xFF,
            0xFF,
            0xFF,
            oversized[0],
            oversized[1],
            oversized[2],
            oversized[3]
        ])
        .is_err());

        // Valid multi-batch WAL stream with tx tags + truncated EOF tail preserves prefix batch cleanly.
        let tx_id = uuid::Uuid::new_v4();
        let b1 = tag_batch_with_wal_tx(&create_test_batch(0, 5), tx_id, 1)?;
        let b2 = tag_batch_with_wal_tx(&create_test_batch(5, 7), tx_id, 1)?;

        let mut one = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut one, &b1.schema())?;
            w.write(&b1)?;
        }
        let mut two = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut two, &b1.schema())?;
            w.write(&b1)?;
            w.write(&b2)?;
            w.finish()?;
        }

        let full = fuzz_replay_wal_bytes(&two)?;
        assert_eq!(full.len(), 2);
        assert_eq!(extract_wal_tx(&full[0]).unwrap().tx_id, tx_id);
        assert_eq!(extract_wal_tx(&full[1]).unwrap().sequence_number, 1);

        let torn = fuzz_replay_wal_bytes(&two[..one.len() + 12])?;
        assert_eq!(torn.len(), 1);
        assert_eq!(torn[0].num_rows(), 5);

        Ok(())
    }

    /// An acknowledged write has to survive the loss of staging.
    ///
    /// The local directory is staging. Simulating a host loss means throwing it
    /// away and opening a new one against the same bucket; everything that was
    /// acknowledged must still replay.
    #[tokio::test]
    async fn mirrored_wal_survives_losing_staging() -> Result<()> {
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        let staging_a = tempdir()?;
        let mut wal = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(store.clone(), prefix.clone());
        wal.spawn_worker()?;

        let tx = uuid::Uuid::new_v4();
        let tagged = tag_batch_with_wal_tx(&create_test_batch(0, 10), tx, 0)?;
        wal.append_sync(tagged).await?;
        assert!(
            !std::fs::read_dir(staging_a.path())?.next().is_none(),
            "staging must hold the segment the write was acknowledged against"
        );

        // Host loss: new staging, same bucket.
        wipe_staging(staging_a.path())?;
        let recovered =
            WriteAheadLog::new(staging_a.path()).with_object_store_mirror(store.clone(), prefix);
        assert_eq!(
            recovered.restore_from_mirror().await?,
            1,
            "the acknowledged segment must be recoverable from the bucket"
        );
        let (batches, segments) = recovered.replay_with_segments()?;
        assert_eq!(segments.len(), 1);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 10);
        Ok(())
    }

    /// No acknowledgement before the bucket has the batch.
    ///
    /// A store that refuses writes has to fail the append, not report success
    /// against staging alone, or a caller is told a write is durable when the
    /// only copy is on a disk that is about to disappear.
    #[tokio::test]
    async fn mirrored_wal_does_not_acknowledge_when_the_upload_fails() -> Result<()> {
        #[derive(Debug)]
        struct PutFailingStore;

        impl std::fmt::Display for PutFailingStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "PutFailingStore")
            }
        }

        #[async_trait::async_trait]
        impl object_store::ObjectStore for PutFailingStore {
            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    object_store::Result<object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
            {
                use futures::StreamExt;
                Box::pin(locations.map(|loc| {
                    let _ = loc;
                    Err(object_store::Error::NotSupported {
                        source: "delete not supported".into(),
                    })
                }))
            }

            async fn copy_opts(
                &self,
                _from: &object_store::path::Path,
                _to: &object_store::path::Path,
                _options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                Err(object_store::Error::NotSupported {
                    source: "copy not supported".into(),
                })
            }
            async fn put_opts(
                &self,
                _location: &object_store::path::Path,
                _payload: object_store::PutPayload,
                _opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                Err(object_store::Error::Generic {
                    store: "put-failing",
                    source: Box::new(std::io::Error::other("BucketUnavailable")),
                })
            }
            async fn put_multipart_opts(
                &self,
                _location: &object_store::path::Path,
                _opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                Err(object_store::Error::Generic {
                    store: "put-failing",
                    source: Box::new(std::io::Error::other("BucketUnavailable")),
                })
            }
            async fn get_opts(
                &self,
                _location: &object_store::path::Path,
                _options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                Err(object_store::Error::NotFound {
                    path: String::new(),
                    source: Box::new(std::io::Error::other("not found")),
                })
            }
            fn list(
                &self,
                _prefix: Option<&object_store::path::Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                Box::pin(futures::stream::empty())
            }
            async fn list_with_delimiter(
                &self,
                _prefix: Option<&object_store::path::Path>,
            ) -> object_store::Result<object_store::ListResult> {
                Ok(object_store::ListResult {
                    common_prefixes: Vec::new(),
                    objects: Vec::new(),
                })
            }
        }

        let staging = tempdir()?;
        let mut wal = WriteAheadLog::new(staging.path()).with_object_store_mirror(
            Arc::new(PutFailingStore),
            object_store::path::Path::from("_wal"),
        );
        wal.spawn_worker()?;

        let tagged = tag_batch_with_wal_tx(&create_test_batch(0, 4), uuid::Uuid::new_v4(), 0)?;
        let outcome = wal.append_sync(tagged).await;
        assert!(
            outcome.is_err(),
            "an append whose upload failed must not be acknowledged"
        );
        Ok(())
    }

    /// The same durability contract over a real S3-compatible store.
    ///
    /// An in-memory store cannot show that the parts are visible through HTTP
    /// `put`/`list`/`get`, that the prefix layout survives path-style requests,
    /// or that a second process sees them. Gated on `AWS_ENDPOINT_URL`
    /// (RustFS: `docker compose -f docker-compose-rustfs-nessie.yml up -d`).
    #[tokio::test]
    async fn mirrored_wal_survives_losing_staging_on_s3() -> Result<()> {
        if std::env::var("AWS_ENDPOINT_URL").is_err() {
            // CI sets BDB_REQUIRE_S3_TESTS so a skipped run cannot be mistaken
            // for a passing one; a developer run still skips cleanly.
            if std::env::var("BDB_REQUIRE_S3_TESTS").as_deref() == Ok("1") {
                anyhow::bail!("BDB_REQUIRE_S3_TESTS=1 but AWS_ENDPOINT_URL is not set");
            }
            eprintln!("skipping: AWS_ENDPOINT_URL not set (see docker-compose-rustfs-nessie.yml)");
            return Ok(());
        }
        let bucket = std::env::var("BDB_TEST_S3_BUCKET").unwrap_or_else(|_| "benodb-test".into());
        let prefix = format!(
            "wal-mirror-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let uri = format!("s3://{bucket}/{prefix}");
        let store = crate::core::storage::create_object_store(&uri)?;
        let table_prefix = object_store::path::Path::from(format!("{prefix}/_wal"));

        let staging_a = tempdir()?;
        let mut wal = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(store.clone(), table_prefix.clone());
        wal.spawn_worker()?;
        let tagged = tag_batch_with_wal_tx(&create_test_batch(0, 7), uuid::Uuid::new_v4(), 0)?;
        wal.append_sync(tagged).await?;

        // Host loss: staging is gone, the bucket is the only copy. The second WAL
        // is a separate process-equivalent with its own staging directory.
        wipe_staging(staging_a.path())?;
        let recovered = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(store.clone(), table_prefix.clone());
        assert_eq!(
            recovered.restore_from_mirror().await?,
            1,
            "the part uploaded over S3 must be visible to a new staging directory"
        );
        let (batches, segments) = recovered.replay_with_segments()?;
        assert_eq!(segments.len(), 1, "exactly one recovered segment");
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 7);

        // Leave the bucket as we found it.
        let mut stream = store.list(Some(&table_prefix));
        let mut keys = Vec::new();
        while let Some(meta) = futures::TryStreamExt::try_next(&mut stream).await? {
            keys.push(meta.location.clone());
        }
        for key in keys {
            let _ = store.delete(&key).await;
        }
        Ok(())
    }

    /// Delegates to an inner store, but fails `put` for keys the predicate rejects.
    struct PutFilterStore {
        inner: Arc<dyn object_store::ObjectStore>,
        reject: Box<dyn Fn(&object_store::path::Path) -> bool + Send + Sync>,
    }

    impl std::fmt::Debug for PutFilterStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PutFilterStore")
        }
    }

    impl std::fmt::Display for PutFilterStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PutFilterStore")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for PutFilterStore {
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
            if (self.reject)(location) {
                return Err(object_store::Error::Generic {
                    store: "put-filter",
                    source: Box::new(std::io::Error::other("injected upload failure")),
                });
            }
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
            self.inner.get_opts(location, options).await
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

    /// Empties a staging directory without changing its path.
    ///
    /// Host loss destroys the contents of the staging volume, not the mount
    /// point: the mirror's instance id is derived from the path, so recovery is
    /// scoped to it. A test that used a *different* directory would be modelling
    /// a different deployment, not a restart.
    fn wipe_staging(dir: &Path) -> Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                std::fs::remove_dir_all(&path)?;
            } else {
                std::fs::remove_file(&path)?;
            }
        }
        Ok(())
    }

    fn filtered_store(
        inner: Arc<dyn object_store::ObjectStore>,
        reject: impl Fn(&object_store::path::Path) -> bool + Send + Sync + 'static,
    ) -> Arc<dyn object_store::ObjectStore> {
        Arc::new(PutFilterStore {
            inner,
            reject: Box::new(reject),
        })
    }

    /// A compaction whose mirror upload fails must not cost an acknowledged write.
    ///
    /// Replacement publishes a new generation only after verifying it; the
    /// previous generation stays readable until then. Failing the upload of the
    /// new generation therefore leaves every acknowledged batch recoverable,
    /// which is the property the deletion-first implementation did not have.
    #[tokio::test]
    async fn failed_compaction_keeps_the_previous_generation_restorable() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        // Generation 0 (the live uploads) succeeds; generation 1 (the compaction
        // rewrite) cannot be written.
        let failing = filtered_store(bucket.clone(), |p| p.as_ref().contains("g000000000001"));

        let staging_a = tempdir()?;
        let mut wal =
            WriteAheadLog::new(staging_a.path()).with_object_store_mirror(failing, prefix.clone());
        wal.spawn_worker()?;
        let tx = uuid::Uuid::new_v4();
        wal.append_sync(tag_batch_with_wal_tx(&create_test_batch(0, 5), tx, 0)?)
            .await?;
        wal.append_sync(tag_batch_with_wal_tx(&create_test_batch(5, 5), tx, 1)?)
            .await?;

        let compact = wal.compact_async().await;
        assert!(
            compact.is_err(),
            "compaction must report that the durable copy was not refreshed"
        );

        // Host loss after the failed compaction: staging is gone, and the
        // published generation must still hold both acknowledged batches.
        wipe_staging(staging_a.path())?;
        let recovered =
            WriteAheadLog::new(staging_a.path()).with_object_store_mirror(bucket, prefix);
        recovered.restore_from_mirror().await?;
        let (batches, _) = recovered.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, 10,
            "both acknowledged batches must still be recoverable"
        );
        Ok(())
    }

    /// A torn staging segment is repaired from the mirror.
    ///
    /// The crash that makes recovery necessary can also truncate the local file.
    /// An unreadable segment is replaced by the immutable mirror copy; a readable
    /// one is left alone, so a valid older staging file is never overwritten.
    #[tokio::test]
    async fn torn_local_segment_is_repaired_from_the_mirror() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let mut wal = WriteAheadLog::new(staging.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal.spawn_worker()?;
        let tagged = tag_batch_with_wal_tx(&create_test_batch(0, 6), uuid::Uuid::new_v4(), 0)?;
        wal.append_sync(tagged).await?;

        // Simulate a crash mid-write: the segment keeps its name and loses its body.
        let segment = std::fs::read_dir(staging.path())?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("arrow"))
            .expect("a staging segment");
        std::fs::write(&segment, b"")?;

        let reopened = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        assert_eq!(
            reopened.restore_from_mirror().await?,
            1,
            "a torn local segment must be repaired from the mirror"
        );
        let (batches, _) = reopened.replay_with_segments()?;
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 6);
        Ok(())
    }

    /// A restart must adopt the published generation before uploading.
    ///
    /// A mirror that starts at generation 0 while `_wal/CURRENT` names 1 writes
    /// post-restart acknowledgements into a generation recovery never reads.
    #[tokio::test]
    async fn restart_adopts_the_published_generation() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        let staging_a = tempdir()?;
        let mut first = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        first.adopt_published_generation().await?;
        first.spawn_worker()?;
        first
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 4),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;
        first.compact_async().await?;

        // Restart.
        wipe_staging(staging_a.path())?;
        let mut second = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        assert_eq!(
            second.adopt_published_generation().await?,
            1,
            "the mirror must adopt the published generation, not restart at 0"
        );
        second.spawn_worker()?;
        second
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(4, 4),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;

        // Lose staging for both processes; the bucket has to hold both writes.
        wipe_staging(staging_a.path())?;
        let recovered =
            WriteAheadLog::new(staging_a.path()).with_object_store_mirror(bucket, prefix);
        recovered.restore_from_mirror().await?;
        let (batches, _) = recovered.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, 8,
            "both the pre-restart and the post-restart acknowledged batch must recover"
        );
        Ok(())
    }

    /// An unpublished replacement generation is never selected.
    ///
    /// The first compaction uploads generation 1 and then publishes `CURRENT`.
    /// A crash in between leaves a partial generation 1 and a complete
    /// generation 0; recovery must read 0.
    #[tokio::test]
    async fn unpublished_generation_is_never_preferred() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        let staging_a = tempdir()?;
        let mut wal = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal.adopt_published_generation().await?;
        wal.spawn_worker()?;
        wal.append_sync(tag_batch_with_wal_tx(
            &create_test_batch(0, 3),
            uuid::Uuid::new_v4(),
            0,
        )?)
        .await?;

        // Simulate an interrupted replacement: a partial generation 1, no
        // CURRENT. The partial generation lives in this instance's namespace,
        // which is where this instance's own compaction would have written it.
        let instance = instance_id_for_staging(staging_a.path());
        let partial = object_store::path::Path::from(format!(
            "_wal/instances/{instance}/g000000000001/log_partial/part-00000000000000000001.arrow"
        ));
        let bytes = encode_wal_part(&[create_test_batch(90, 1)])?;
        bucket.put(&partial, bytes.into()).await?;

        wipe_staging(staging_a.path())?;
        let recovered =
            WriteAheadLog::new(staging_a.path()).with_object_store_mirror(bucket, prefix);
        recovered.restore_from_mirror().await?;
        let (batches, _) = recovered.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, 3,
            "recovery must read the complete generation 0, not the partial generation 1"
        );
        Ok(())
    }

    /// A committed part is reclaimed at commit time.
    ///
    /// Leaving it behind makes committed rows restorable by a process that opens
    /// the table later, and the replay filter that would drop them is a bounded
    /// window — which is how a committed batch gets applied twice.
    #[tokio::test]
    async fn committed_parts_are_reclaimed_at_commit_time() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let mut wal = WriteAheadLog::new(staging.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal.adopt_published_generation().await?;
        wal.spawn_worker()?;

        let committed_tx = uuid::Uuid::new_v4();
        let pending_tx = uuid::Uuid::new_v4();
        wal.append_sync(tag_batch_with_wal_tx(
            &create_test_batch(0, 2),
            committed_tx,
            0,
        )?)
        .await?;
        wal.append_sync(tag_batch_with_wal_tx(
            &create_test_batch(2, 2),
            pending_tx,
            0,
        )?)
        .await?;

        let committed: HashSet<uuid::Uuid> = std::iter::once(committed_tx).collect();
        assert_eq!(
            wal.prune_mirror_committed(&committed).await?,
            1,
            "the part carrying only the committed transaction must be reclaimed"
        );

        wipe_staging(staging.path())?;
        let recovered = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        recovered.restore_from_mirror().await?;
        let (batches, _) = recovered.replay_with_segments()?;
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(
                |b| match b.column(0).as_any().downcast_ref::<Int32Array>() {
                    Some(col) => col.values().to_vec(),
                    None => Vec::new(),
                },
            )
            .collect();
        assert_eq!(
            ids,
            vec![2, 3],
            "only the uncommitted transaction may be restorable"
        );
        Ok(())
    }

    /// Add one mirror part (and its summary) under `segment` in generation 0
    /// of the staging directory's instance namespace, as if it had been
    /// acknowledged by the upload barrier.
    async fn add_mirror_part(
        bucket: &Arc<dyn object_store::ObjectStore>,
        staging: &std::path::Path,
        segment_name: &str,
        seq: u64,
        batches: &[RecordBatch],
    ) -> Result<object_store::path::Path> {
        let instance = instance_id_for_staging(staging);
        // Group by exact schema, mirroring what `upload` does: an IPC file
        // carries one schema and the per-batch transaction tags live in that
        // schema's metadata.
        let mut groups: Vec<(SchemaRef, Vec<RecordBatch>)> = Vec::new();
        for batch in batches {
            let schema = batch.schema();
            if let Some((_, group)) = groups
                .iter_mut()
                .find(|(s, _)| s.as_ref() == schema.as_ref())
            {
                group.push(batch.clone());
            } else {
                groups.push((schema, vec![batch.clone()]));
            }
        }
        let mut last_key = None;
        for (offset, (_, group)) in groups.into_iter().enumerate() {
            let key = object_store::path::Path::from(format!(
                "_wal/instances/{instance}/g000000000000/{segment_name}/part-{:020}.arrow",
                seq + offset as u64
            ));
            bucket.put(&key, encode_wal_part(&group)?.into()).await?;
            let summary = object_store::path::Path::from(format!("{}.sum", key));
            bucket
                .put(&summary, encode_part_summary(&group).into())
                .await?;
            last_key = Some(key);
        }
        last_key.ok_or_else(|| anyhow::anyhow!("no batches to mirror"))
    }

    fn staging_segment_path(dir: &std::path::Path) -> std::path::PathBuf {
        std::fs::read_dir(dir)
            .expect("staging directory")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("arrow"))
            .expect("a staging segment")
    }

    /// A local segment that parses but lost its trailing acknowledged records
    /// is repaired from the mirror.
    ///
    /// A valid IPC header does not establish that a segment is intact: the
    /// tolerant replay path stops at the last complete batch, so a torn tail
    /// parses fine and would silently drop the acknowledged batch the mirror
    /// holds. Recovery compares transaction identities instead.
    #[tokio::test]
    async fn torn_tail_local_segment_is_repaired_even_though_it_parses() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let mut wal = WriteAheadLog::new(staging.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal.spawn_worker()?;
        let tx = uuid::Uuid::new_v4();
        let batch1 = tag_batch_with_wal_tx(&create_test_batch(0, 5), tx, 0)?;
        let batch2 = tag_batch_with_wal_tx(&create_test_batch(5, 5), tx, 1)?;
        wal.append_sync(batch1.clone()).await?;

        let segment = staging_segment_path(staging.path());
        let name = segment.file_name().unwrap().to_string_lossy().to_string();
        // The mirror holds a second acknowledged batch for the same segment
        // that the local copy no longer has.
        add_mirror_part(&bucket, staging.path(), &name, 1, &[batch2]).await?;

        // Tear the local tail: a frame header with no body after the last
        // complete batch. The tolerant replay path would keep batch1 and stop;
        // recovery must repair the segment from the mirror instead.
        let mut bytes = std::fs::read(&segment)?;
        bytes.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        std::fs::write(&segment, &bytes)?;

        let reopened = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        reopened.restore_from_mirror().await?;
        let (batches, _) = reopened.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, 10,
            "both acknowledged batches must be recovered, not just the prefix the torn local copy holds"
        );
        Ok(())
    }

    /// A local segment with a clean tail that is nonetheless missing
    /// acknowledged transactions is repaired from the mirror.
    ///
    /// This is the silent-loss case: the file parses end to end, so only the
    /// comparison against the mirror's transaction identities can catch it.
    #[tokio::test]
    async fn clean_local_segment_missing_mirror_transactions_is_repaired() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let mut wal = WriteAheadLog::new(staging.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal.spawn_worker()?;
        let tx = uuid::Uuid::new_v4();
        let batch1 = tag_batch_with_wal_tx(&create_test_batch(0, 5), tx, 0)?;
        let batch2 = tag_batch_with_wal_tx(&create_test_batch(5, 5), tx, 1)?;
        wal.append_sync(batch1.clone()).await?;

        let segment = staging_segment_path(staging.path());
        let name = segment.file_name().unwrap().to_string_lossy().to_string();
        add_mirror_part(&bucket, staging.path(), &name, 1, &[batch2]).await?;

        // Rewrite the local segment as a clean stream holding only the first
        // batch, as if the trailing acknowledged records had vanished without
        // leaving a torn frame behind.
        let mut truncated = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut truncated, batch1.schema().as_ref())?;
            w.write(&batch1)?;
            w.finish()?;
        }
        std::fs::write(&segment, &truncated)?;

        let reopened = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        reopened.restore_from_mirror().await?;
        let (batches, _) = reopened.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, 10, "the acknowledged trailing batch must be restored");
        Ok(())
    }

    /// Pruning one instance's segment never touches another instance's part
    /// with the same segment filename.
    ///
    /// The legacy-layout cleanup used to scan the whole mirror prefix and key
    /// off the last two path components, which matched generation-scoped parts
    /// of other instances as if they were flat-layout objects.
    #[tokio::test]
    async fn segment_pruning_never_touches_another_instance() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.spawn_worker()?;
        let tx_a = uuid::Uuid::new_v4();
        wal_a
            .append_sync(tag_batch_with_wal_tx(&create_test_batch(0, 3), tx_a, 0)?)
            .await?;
        wal_a.rotate_async().await?;

        let staging_b = tempdir()?;
        let mut wal_b = WriteAheadLog::new(staging_b.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.spawn_worker()?;
        wal_b
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 4),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;

        // Force the filename collision the timestamp/PID naming makes unlikely
        // but the deletion scope must not depend on: copy B's part under A's
        // segment name, inside B's own namespace.
        let instance_b = instance_id_for_staging(staging_b.path());
        let gen_root_b =
            object_store::path::Path::from(format!("_wal/instances/{instance_b}/g000000000000"));
        let mut stream = bucket.list(Some(&gen_root_b));
        let mut b_parts = Vec::new();
        while let Some(meta) = futures::TryStreamExt::try_next(&mut stream).await? {
            if meta.location.to_string().ends_with(".arrow") {
                b_parts.push(meta.location.clone());
            }
        }
        assert_eq!(b_parts.len(), 1);
        let src = b_parts.pop().unwrap();
        let name_a = std::fs::read_dir(staging_a.path())?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("arrow"))
            .expect("a staging segment")
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        let dst = object_store::path::Path::from(format!(
            "_wal/instances/{instance_b}/g000000000000/{name_a}/{}",
            src.filename().unwrap()
        ));
        let part_bytes = bucket.get(&src).await?.bytes().await?;
        bucket.put(&dst, part_bytes.into()).await?;
        let summary_src = object_store::path::Path::from(format!("{}.sum", src));
        let summary_dst = object_store::path::Path::from(format!("{}.sum", dst));
        let summary_bytes = bucket.get(&summary_src).await?.bytes().await?;
        bucket.put(&summary_dst, summary_bytes.into()).await?;

        // Prune A's committed segment.
        let committed: HashSet<uuid::Uuid> = std::iter::once(tx_a).collect();
        let removed = wal_a.prune_committed_segments_async(&committed).await?;
        assert_eq!(removed.len(), 1, "A's committed segment must be pruned");

        assert!(
            bucket.head(&dst).await.is_ok(),
            "another instance's part with the same segment filename must survive the prune"
        );
        assert!(
            bucket.head(&summary_dst).await.is_ok(),
            "another instance's part summary must survive the prune"
        );
        Ok(())
    }

    /// A full table truncate keeps the published generation aligned with new
    /// writes.
    ///
    /// Truncate clears every part of this instance's mirror but leaves the
    /// `CURRENT` pointer alone: resetting the in-memory generation while the
    /// pointer still named the old one sent post-truncate writes into a
    /// generation recovery never reads.
    #[tokio::test]
    async fn truncate_keeps_new_writes_recoverable() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let mut wal = WriteAheadLog::new(staging.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal.adopt_published_generation().await?;
        wal.spawn_worker()?;
        wal.append_sync(tag_batch_with_wal_tx(
            &create_test_batch(0, 5),
            uuid::Uuid::new_v4(),
            0,
        )?)
        .await?;
        wal.compact_async().await?;

        // Full table truncate, then a new acknowledged batch.
        wal.truncate_all_async().await?;
        wal.append_sync(tag_batch_with_wal_tx(
            &create_test_batch(100, 5),
            uuid::Uuid::new_v4(),
            0,
        )?)
        .await?;

        // Restart on a wiped staging directory: the pre-truncate data is gone
        // by design, and the post-truncate batch must be the only thing left.
        wipe_staging(staging.path())?;
        let recovered = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        recovered.adopt_published_generation().await?;
        recovered.restore_from_mirror().await?;
        let (batches, _) = recovered.replay_with_segments()?;
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(
                |b| match b.column(0).as_any().downcast_ref::<Int32Array>() {
                    Some(col) => col.values().to_vec(),
                    None => Vec::new(),
                },
            )
            .collect();
        assert_eq!(
            ids,
            vec![100, 101, 102, 103, 104],
            "the post-truncate batch must recover and pre-truncate data must stay absent"
        );
        Ok(())
    }

    /// A corrupt `CURRENT` pointer fails startup instead of falling back.
    ///
    /// Corruption of durable recovery metadata is not an empty WAL: silently
    /// recovering a stale generation would lose every acknowledged write since.
    #[tokio::test]
    async fn corrupt_current_pointer_fails_startup() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let instance = instance_id_for_staging(staging.path());
        let current = object_store::path::Path::from(format!("_wal/instances/{instance}/CURRENT"));
        bucket
            .put(&current, b"not-a-generation".to_vec().into())
            .await?;
        let wal = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        assert!(
            wal.adopt_published_generation().await.is_err(),
            "a corrupt CURRENT pointer must fail startup, not fall back to generation discovery"
        );
        Ok(())
    }

    /// Untagged batches in the mirror never disable the tagged comparison.
    ///
    /// A mirror segment holding tagged transactions A and B plus one untagged
    /// batch must still be compared against a local segment holding only A:
    /// trusting the local copy would silently lose B.
    #[tokio::test]
    async fn untagged_mirror_batches_do_not_bypass_tagged_validation() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let mut wal = WriteAheadLog::new(staging.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal.spawn_worker()?;
        let tx = uuid::Uuid::new_v4();
        let batch_a = tag_batch_with_wal_tx(&create_test_batch(0, 5), tx, 0)?;
        let untagged = create_test_batch(5, 5);
        let batch_b = tag_batch_with_wal_tx(&create_test_batch(10, 5), tx, 1)?;
        wal.append_sync(batch_a.clone()).await?;

        let segment = staging_segment_path(staging.path());
        let name = segment.file_name().unwrap().to_string_lossy().to_string();
        add_mirror_part(
            &bucket,
            staging.path(),
            &name,
            1,
            &[batch_a.clone(), untagged, batch_b],
        )
        .await?;

        // The local copy is a clean stream holding only A.
        let mut truncated = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut truncated, batch_a.schema().as_ref())?;
            w.write(&batch_a)?;
            w.finish()?;
        }
        std::fs::write(&segment, &truncated)?;

        let reopened = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        reopened.restore_from_mirror().await?;
        let (batches, _) = reopened.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, 15,
            "the tagged transaction beside an untagged batch must still be recovered"
        );
        Ok(())
    }

    /// Writes every put through with truncated payloads for one generation,
    /// modelling a part that lands short or with corrupted content.
    #[derive(Debug)]
    struct TruncatingStore {
        inner: Arc<dyn object_store::ObjectStore>,
        generation_marker: &'static str,
    }

    impl std::fmt::Display for TruncatingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "truncating")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for TruncatingStore {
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
            let bytes: Vec<u8> = payload.iter().flatten().copied().collect();
            let stored: object_store::PutPayload =
                if location.as_ref().contains(self.generation_marker) && bytes.len() > 32 {
                    object_store::PutPayload::from(bytes[..bytes.len() / 2].to_vec())
                } else {
                    object_store::PutPayload::from(bytes)
                };
            self.inner.put_opts(location, stored, opts).await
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
            self.inner.get_opts(location, options).await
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

    /// A replacement part that lands short or with a mismatched summary fails
    /// compaction closed; the previous generation stays restorable.
    #[tokio::test]
    async fn corrupt_replacement_part_fails_compaction_closed() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        // Generation 0 uploads succeed; generation 1 (the compaction rewrite)
        // lands truncated.
        let truncating = Arc::new(TruncatingStore {
            inner: bucket.clone(),
            generation_marker: "g000000000001",
        });

        let staging = tempdir()?;
        let mut wal =
            WriteAheadLog::new(staging.path()).with_object_store_mirror(truncating, prefix.clone());
        wal.adopt_published_generation().await?;
        wal.spawn_worker()?;
        let tx = uuid::Uuid::new_v4();
        wal.append_sync(tag_batch_with_wal_tx(&create_test_batch(0, 5), tx, 0)?)
            .await?;
        wal.append_sync(tag_batch_with_wal_tx(&create_test_batch(5, 5), tx, 1)?)
            .await?;

        let compact = wal.compact_async().await;
        assert!(
            compact.is_err(),
            "a replacement generation that does not match the staged content must not be published"
        );

        // The previous generation is still the readable one: after host loss,
        // both acknowledged batches recover from it.
        wipe_staging(staging.path())?;
        let recovered = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        recovered.restore_from_mirror().await?;
        let (batches, _) = recovered.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, 10,
            "both acknowledged batches must remain recoverable"
        );
        Ok(())
    }

    /// A replacement host recovers an abandoned writer's acknowledged writes.
    ///
    /// The instance identity is derived from the staging path, so a replacement
    /// host staging under a fresh path gets a fresh identity and cannot reach
    /// the previous writer's namespace directly. Lease expiry is what marks the
    /// previous writer's namespace abandoned and makes its acknowledged,
    /// uncommitted transactions recoverable; a live writer's namespace is
    /// never touched.
    #[tokio::test]
    async fn abandoned_writer_namespace_is_recovered_after_host_replacement() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        // Writer A acknowledges a write; its mirror lives under its own
        // instance namespace.
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;

        // The host dies: backdate A's lease so the namespace reads abandoned.
        let instance_a = instance_id_for_staging(staging_a.path());
        let lease_key =
            object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
        let expired_lease = serde_json::json!({
            "owner": "dead-writer",
            "epoch": 3,
            "heartbeat": 0
        });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired_lease)?.into())
            .await?;

        // Host replacement: fresh staging, same bucket, fresh identity.
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.adopt_published_generation().await?;
        let recovery = wal_b.recover_abandoned_writers().await?;
        assert_eq!(
            recovery.segments, 1,
            "the abandoned writer's acknowledged segment must be recovered"
        );
        assert_eq!(
            recovery.claims.len(),
            1,
            "the claim must be reported for publication"
        );
        let (batches, _) = wal_b.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, 5,
            "the abandoned writer's acknowledged transaction must replay"
        );

        // The reclaimed namespace is gone; a second recovery pass is a no-op.
        assert_eq!(wal_b.recover_abandoned_writers().await?.segments, 0);
        Ok(())
    }

    /// A live writer's namespace is never recovered by another writer.
    #[tokio::test]
    async fn live_writer_namespace_is_never_recovered() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;

        // Writer B opens the same table with its own staging: A's lease is
        // fresh, so A is live and its namespace stays untouched.
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path()).with_object_store_mirror(bucket, prefix);
        wal_b.adopt_published_generation().await?;
        assert_eq!(
            wal_b.recover_abandoned_writers().await?.segments,
            0,
            "a live writer's namespace must not be recovered"
        );
        let (batches, _) = wal_b.replay_with_segments()?;
        assert!(
            batches.is_empty(),
            "no other writer's batches may replay into a live peer"
        );
        Ok(())
    }

    /// A writer that resumes after its lease was taken over is fenced: its
    /// next upload fails the e_tag renewal and is rejected.
    #[tokio::test]
    async fn paused_writer_resuming_after_takeover_is_fenced() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 3),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;

        // A pauses. Its lease expires and another writer takes the namespace
        // over with a bumped fencing epoch.
        let instance_a = instance_id_for_staging(staging_a.path());
        let lease_key =
            object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
        let current: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        let expired = serde_json::json!({
            "owner": current["owner"],
            "epoch": current["epoch"],
            "heartbeat": 0
        });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired)?.into())
            .await?;
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.adopt_published_generation().await?;
        assert_eq!(
            wal_b.recover_abandoned_writers().await?.segments,
            1,
            "the expired namespace must be claimable"
        );

        // A resumes: its renewal fails the e_tag precondition, the writer is
        // fenced, and its uploads are rejected.
        let resumed = wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(3, 3),
                uuid::Uuid::new_v4(),
                1,
            )?)
            .await;
        assert!(
            resumed.is_err(),
            "a writer that lost its lease must not be able to keep uploading"
        );
        Ok(())
    }

    /// An idle writer's lease stays fresh: the worker heartbeats
    /// independently of write traffic.
    #[tokio::test]
    async fn idle_writer_keeps_its_lease_fresh() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let mut wal = WriteAheadLog::new(staging.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal.adopt_published_generation().await?;
        wal.spawn_worker()?;
        let before = unix_secs();

        // No writes at all — the worker's periodic heartbeat must keep the
        // lease current.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;

        let instance = instance_id_for_staging(staging.path());
        let lease_key = object_store::path::Path::from(format!("_wal/instances/{instance}/LEASE"));
        let lease: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        assert!(
            lease["heartbeat"].as_u64().unwrap_or(0) >= before,
            "the worker must heartbeat the lease without write traffic"
        );
        Ok(())
    }

    /// A namespace without a lease is never recovered: an old-version writer
    /// running during a rolling upgrade writes no lease, and its liveness
    /// cannot be proven or disproven.
    #[tokio::test]
    async fn namespace_without_a_lease_is_never_recovered() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;

        // A pre-lease-era namespace: parts under an instance id, no LEASE.
        let legacy_instance = "i0000000000000legacy";
        let part_key = object_store::path::Path::from(format!(
            "_wal/instances/{legacy_instance}/g000000000000/log_legacy/part-00000000000000000000.arrow"
        ));
        bucket
            .put(
                &part_key,
                encode_wal_part(&[create_test_batch(0, 5)])?.into(),
            )
            .await?;

        let wal = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        wal.adopt_published_generation().await?;
        assert_eq!(
            wal.recover_abandoned_writers().await?.segments,
            0,
            "a namespace without a lease must not be taken over"
        );
        let (batches, _) = wal.replay_with_segments()?;
        assert!(batches.is_empty());
        Ok(())
    }

    /// Two abandoned writers with different untagged batches lose neither.
    #[tokio::test]
    async fn two_abandoned_writers_with_different_untagged_batches_lose_neither() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;

        for (instance, segment, start) in [
            ("i00000000000000dead1", "log_dead1.arrow", 0),
            ("i00000000000000dead2", "log_dead2.arrow", 10),
        ] {
            let part_key = object_store::path::Path::from(format!(
                "_wal/instances/{instance}/g000000000000/{segment}/part-00000000000000000000.arrow"
            ));
            let batches = [create_test_batch(start, 5)];
            bucket
                .put(&part_key, encode_wal_part(&batches)?.into())
                .await?;
            let lease_key =
                object_store::path::Path::from(format!("_wal/instances/{instance}/LEASE"));
            let expired = serde_json::json!({
                "owner": format!("dead-{instance}"),
                "epoch": 1,
                "heartbeat": 0
            });
            bucket
                .put(&lease_key, serde_json::to_vec(&expired)?.into())
                .await?;
        }

        let wal = WriteAheadLog::new(staging.path()).with_object_store_mirror(bucket, prefix);
        wal.adopt_published_generation().await?;
        assert_eq!(
            wal.recover_abandoned_writers().await?.segments,
            2,
            "both abandoned namespaces must be recovered"
        );
        let (batches, _) = wal.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, 10, "neither writer's untagged batch may be discarded");
        Ok(())
    }

    /// A replacement writer that dies after claiming an abandoned namespace,
    /// before its first manifest commit, leaves the source recoverable: the
    /// source namespace is copied, never deleted.
    #[tokio::test]
    async fn crash_after_abandoned_copy_leaves_the_source_recoverable() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        // Writer A acknowledges a write; its host dies.
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;
        let instance_a = instance_id_for_staging(staging_a.path());
        let lease_key =
            object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
        let expired = serde_json::json!({ "owner": "dead-writer", "epoch": 3, "heartbeat": 0 });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired)?.into())
            .await?;

        // Replacement writer B claims the namespace, copies the parts, and
        // dies before committing anything.
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.adopt_published_generation().await?;
        assert_eq!(wal_b.recover_abandoned_writers().await?.segments, 1);
        drop(wal_b);
        wipe_staging(staging_b.path())?;

        // Replacement writer C: A's namespace lease was re-heartbeated by B's
        // claim, so backdate it again to model B's death, then recover.
        let expired_again =
            serde_json::json!({ "owner": "dead-writer", "epoch": 9, "heartbeat": 0 });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired_again)?.into())
            .await?;
        let staging_c = tempdir()?;
        let wal_c = WriteAheadLog::new(staging_c.path()).with_object_store_mirror(bucket, prefix);
        wal_c.adopt_published_generation().await?;
        assert_eq!(
            wal_c.recover_abandoned_writers().await?.segments,
            1,
            "the source namespace must remain recoverable after the replacement died"
        );
        let (batches, _) = wal_c.replay_with_segments()?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, 5, "the acknowledged transaction must not be lost");
        Ok(())
    }

    /// A live claimant keeps a claimed namespace's lease alive: another
    /// writer cannot re-claim and re-recover it while the claimant runs.
    #[tokio::test]
    async fn live_claimant_prevents_repeated_takeover() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        // Writer A acknowledges a write; its host dies.
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;
        let instance_a = instance_id_for_staging(staging_a.path());
        let lease_key =
            object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
        let expired = serde_json::json!({ "owner": "dead-writer", "epoch": 3, "heartbeat": 0 });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired)?.into())
            .await?;

        // Writer B claims the namespace and stays alive; its worker
        // heartbeats the claimed lease.
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.adopt_published_generation().await?;
        assert_eq!(wal_b.recover_abandoned_writers().await?.segments, 1);

        // Model TTL passage with a real time gap, then run B's claimed-lease
        // heartbeat directly (the worker runs it on its TTL/3 throttle). The
        // claimed lease's heartbeat is the observable marker of the claimant
        // keeping its ownership alive.
        let claimed_at: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        tokio::time::sleep(std::time::Duration::from_millis(1100)).await;
        let mirror_b = wal_b.mirror.as_ref().unwrap();
        mirror_b.heartbeat_claimed_leases().await?;
        let heartbeated: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        assert_eq!(
            heartbeated["owner"].as_str(),
            claimed_at["owner"].as_str(),
            "the claimant must still own the claimed namespace"
        );
        assert!(
            heartbeated["heartbeat"].as_u64().unwrap_or(0)
                > claimed_at["heartbeat"].as_u64().unwrap_or(0),
            "the claimant must keep the claimed namespace's ownership alive"
        );

        // Writer C: the claimed lease is fresh again under B's ownership, so
        // the namespace is not re-claimed.
        let staging_c = tempdir()?;
        let wal_c = WriteAheadLog::new(staging_c.path()).with_object_store_mirror(bucket, prefix);
        wal_c.adopt_published_generation().await?;
        assert_eq!(
            wal_c.recover_abandoned_writers().await?.segments,
            0,
            "a live claimant's namespace must not be re-taken-over"
        );
        Ok(())
    }

    /// Two writers on one staging path: the staging namespace has exactly one
    /// active writer. The newest incarnation acquires the lease and the
    /// previous one is fenced on its next ownership check — enforced, not
    /// silent concurrent writing.
    #[tokio::test]
    async fn two_writers_on_one_staging_path_fence_the_older_one() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let shared = tempdir()?;

        let mut first = WriteAheadLog::new(shared.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        first.adopt_published_generation().await?;
        first.spawn_worker()?;
        first
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 3),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;

        // A second incarnation on the same staging path takes the lease over.
        let second = WriteAheadLog::new(shared.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        second.adopt_published_generation().await?;

        // The first incarnation's next upload fails the ownership check.
        let outcome = first
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(3, 3),
                uuid::Uuid::new_v4(),
                1,
            )?)
            .await;
        assert!(
            outcome.is_err(),
            "the older incarnation must be fenced once the newer one holds the lease"
        );
        Ok(())
    }

    /// A takeover that lands while an upload is in flight fails the barrier:
    /// the post-upload ownership check refuses to acknowledge a transaction
    /// the takeover's recovery may not have seen.
    #[tokio::test]
    async fn takeover_during_upload_fails_the_barrier() -> Result<()> {
        #[derive(Debug)]
        struct TakeoverDuringPutStore {
            inner: Arc<dyn object_store::ObjectStore>,
            instance: String,
            armed: std::sync::atomic::AtomicBool,
        }

        impl std::fmt::Display for TakeoverDuringPutStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "takeover-during-put")
            }
        }

        #[async_trait::async_trait]
        impl object_store::ObjectStore for TakeoverDuringPutStore {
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
                // Model the takeover racing the upload: while the part PUT is
                // in flight, another writer claims the expired lease.
                if location.as_ref().contains("/part-")
                    && self.armed.swap(false, std::sync::atomic::Ordering::SeqCst)
                {
                    let lease = serde_json::json!({
                        "owner": "takeover-writer",
                        "epoch": 99,
                        "heartbeat": unix_secs()
                    });
                    let lease_bytes =
                        serde_json::to_vec(&lease).map_err(|e| object_store::Error::Generic {
                            store: "takeover-during-put",
                            source: Box::new(e),
                        })?;
                    self.inner
                        .put(
                            &object_store::path::Path::from(format!(
                                "_wal/instances/{}/LEASE",
                                self.instance
                            )),
                            lease_bytes.into(),
                        )
                        .await?;
                }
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
                self.inner.get_opts(location, options).await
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

        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");
        let staging = tempdir()?;
        let instance = instance_id_for_staging(staging.path());
        let faulty = Arc::new(TakeoverDuringPutStore {
            inner: bucket.clone(),
            instance: instance.clone(),
            armed: std::sync::atomic::AtomicBool::new(true),
        });

        let mut wal =
            WriteAheadLog::new(staging.path()).with_object_store_mirror(faulty, prefix.clone());
        wal.adopt_published_generation().await?;
        wal.spawn_worker()?;

        // The part lands, but the takeover happened mid-upload: the
        // post-upload ownership check must fail the barrier instead of
        // acknowledging a transaction the takeover's recovery may not have
        // seen.
        let outcome = wal
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await;
        assert!(
            outcome.is_err(),
            "an upload whose namespace was taken over mid-flight must not be acknowledged"
        );
        Ok(())
    }

    /// With a short lease TTL, a live claimant's heartbeat keeps the claimed
    /// namespace's lease past the expiry boundary: without the heartbeat the
    /// lease would expire and be re-claimable.
    #[tokio::test]
    async fn claimant_heartbeat_survives_the_expiry_boundary() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        // Writer A acknowledges a write; its host dies.
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;
        let instance_a = instance_id_for_staging(staging_a.path());
        let lease_key =
            object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
        let expired = serde_json::json!({ "owner": "dead-writer", "epoch": 3, "heartbeat": 0 });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired)?.into())
            .await?;

        // Writer B claims the namespace with a 1-second lease TTL and stays
        // alive; its worker heartbeats the claimed lease on every tick.
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path())
            .with_lease_ttl(1)
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.adopt_published_generation().await?;
        assert_eq!(wal_b.recover_abandoned_writers().await?.segments, 1);

        // Wait past the expiry boundary: without the heartbeat the claimed
        // lease would be expired and re-claimable.
        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;

        // Writer C: the claimed lease is still fresh under B's ownership.
        let staging_c = tempdir()?;
        let wal_c = WriteAheadLog::new(staging_c.path()).with_object_store_mirror(bucket, prefix);
        wal_c.adopt_published_generation().await?;
        assert_eq!(
            wal_c.recover_abandoned_writers().await?.segments,
            0,
            "the claimant's heartbeat must keep the claimed lease past the expiry boundary"
        );
        Ok(())
    }

    /// A restarted claimant reconstructs its recovery ownership from the
    /// RECOVERY records: the claimed namespaces are re-claimed and stay
    /// heartbeated, so another writer cannot re-take them over.
    #[tokio::test]
    async fn restarted_claimant_reconstructs_recovery_ownership() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        // Writer A acknowledges a write; its host dies.
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;
        let instance_a = instance_id_for_staging(staging_a.path());
        let lease_key =
            object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
        let expired = serde_json::json!({ "owner": "dead-writer", "epoch": 3, "heartbeat": 0 });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired)?.into())
            .await?;

        // Writer B claims the namespace, then restarts on the same staging
        // path (same staging identity, new incarnation) with a 1-second lease
        // TTL: without reconstructed ownership the claimed lease would expire
        // and be re-claimable.
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.adopt_published_generation().await?;
        assert_eq!(wal_b.recover_abandoned_writers().await?.segments, 1);
        drop(wal_b);
        let wal_b2 = WriteAheadLog::new(staging_b.path())
            .with_lease_ttl(1)
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b2.adopt_published_generation().await?;

        // The reconstruction re-claimed the namespace: the lease now belongs
        // to B2's incarnation at a bumped epoch.
        let reconstructed: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        assert_eq!(
            reconstructed["epoch"].as_u64().unwrap_or(0),
            5,
            "the restarted claimant must re-claim its recovery ownership with a bumped epoch"
        );

        // Wait past the expiry boundary: B2's worker heartbeats the claimed
        // lease, keeping it alive.
        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;

        // Writer C: B2's reconstructed ownership keeps the claim alive.
        let staging_c = tempdir()?;
        let wal_c = WriteAheadLog::new(staging_c.path()).with_object_store_mirror(bucket, prefix);
        wal_c.adopt_published_generation().await?;
        assert_eq!(
            wal_c.recover_abandoned_writers().await?.segments,
            0,
            "the restarted claimant must keep its recovery ownership alive"
        );
        Ok(())
    }

    /// A stale RECOVERY record never authorizes takeover of a newer lease:
    /// another writer may have claimed the namespace after this writer died,
    /// and its own RECOVERY record may not be written yet.
    #[tokio::test]
    async fn stale_recovery_record_never_steals_a_newer_lease() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        // Writer A acknowledges a write; its host dies.
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;
        let instance_a = instance_id_for_staging(staging_a.path());
        let lease_key =
            object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
        let expired = serde_json::json!({ "owner": "dead-writer", "epoch": 3, "heartbeat": 0 });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired)?.into())
            .await?;

        // Writer B claims the namespace; its RECOVERY record names B's
        // incarnation.
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.adopt_published_generation().await?;
        assert_eq!(wal_b.recover_abandoned_writers().await?.segments, 1);
        let b_token = wal_b.mirror.as_ref().unwrap().owner_token.clone();
        let b_record: serde_json::Value = serde_json::from_slice(
            &bucket
                .get(&recovery_record_key(
                    &object_store::path::Path::from(format!("_wal/instances/{instance_a}")),
                    &b_token,
                    4,
                ))
                .await?
                .bytes()
                .await?,
        )?;
        assert_eq!(
            b_record["claimant"].as_str(),
            Some(b_token.as_str()),
            "B's recovery record must name its claimant"
        );
        drop(wal_b);

        // Writer C claims the namespace: a newer lease at a higher epoch. C
        // has updated the LEASE but not yet written its own RECOVERY record,
        // so B's stale record is still the only one present.
        let c_lease = serde_json::json!({
            "owner": "claimant-c",
            "epoch": b_record["epoch"].as_u64().unwrap_or(0) + 1,
            "heartbeat": unix_secs()
        });
        bucket
            .put(&lease_key, serde_json::to_vec(&c_lease)?.into())
            .await?;

        // B restarts on the same staging path: its stale record names itself,
        // but the lease now belongs to C. The reconstruction must refuse.
        let staging_b2 = tempdir()?;
        let wal_b2 = WriteAheadLog::new(staging_b2.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b2.adopt_published_generation().await?;

        // The lease still belongs to C at C's epoch: B2 did not steal it.
        let lease_after: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        assert_eq!(
            lease_after["owner"].as_str(),
            Some("claimant-c"),
            "a stale RECOVERY record must never authorize takeover of a newer lease"
        );
        assert_eq!(
            lease_after["epoch"].as_u64(),
            c_lease["epoch"].as_u64(),
            "the competing claimant's fencing epoch must be preserved"
        );
        Ok(())
    }
    /// A failed RECOVERY marker write aborts the takeover before the lease
    /// changes hands: a claim is never established without its durable
    /// ownership record.
    #[tokio::test]
    async fn recovery_marker_failure_aborts_the_takeover() -> Result<()> {
        #[derive(Debug)]
        struct RecoveryPutFailingStore {
            inner: Arc<dyn object_store::ObjectStore>,
            armed: std::sync::atomic::AtomicBool,
        }

        impl std::fmt::Display for RecoveryPutFailingStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "recovery-put-failing")
            }
        }

        #[async_trait::async_trait]
        impl object_store::ObjectStore for RecoveryPutFailingStore {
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
                if location.as_ref().contains("/RECOVERY/")
                    && self.armed.swap(false, std::sync::atomic::Ordering::SeqCst)
                {
                    return Err(object_store::Error::Generic {
                        store: "recovery-put-failing",
                        source: Box::new(std::io::Error::other("injected marker failure")),
                    });
                }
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
                self.inner.get_opts(location, options).await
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

        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        // Writer A acknowledges a write; its host dies.
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;
        let instance_a = instance_id_for_staging(staging_a.path());
        let lease_key =
            object_store::path::Path::from(format!("_wal/instances/{instance_a}/LEASE"));
        let expired = serde_json::json!({ "owner": "dead-writer", "epoch": 3, "heartbeat": 0 });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired)?.into())
            .await?;

        // Writer B tries to claim the namespace, but the RECOVERY marker
        // write fails: the takeover must abort before the lease changes
        // hands.
        let faulty = Arc::new(RecoveryPutFailingStore {
            inner: bucket.clone(),
            armed: std::sync::atomic::AtomicBool::new(true),
        });
        let staging_b = tempdir()?;
        let wal_b = WriteAheadLog::new(staging_b.path())
            .with_lease_ttl(1)
            .with_object_store_mirror(faulty, prefix.clone());
        wal_b.adopt_published_generation().await?;
        assert_eq!(
            wal_b.recover_abandoned_writers().await?.segments,
            0,
            "a claim whose ownership record could not be persisted must not be established"
        );

        // The lease still names the dead writer at its old epoch: the
        // takeover never happened.
        let lease_after: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        assert_eq!(lease_after["owner"].as_str(), Some("dead-writer"));
        assert_eq!(lease_after["epoch"].as_u64(), Some(3));

        // A later writer can still claim it cleanly.
        let staging_c = tempdir()?;
        let wal_c = WriteAheadLog::new(staging_c.path()).with_object_store_mirror(bucket, prefix);
        wal_c.adopt_published_generation().await?;
        assert_eq!(
            wal_c.recover_abandoned_writers().await?.segments,
            1,
            "the namespace must remain claimable after the aborted takeover"
        );
        Ok(())
    }

    /// Two concurrent claimants of one expired lease never overwrite the
    /// winner's recovery-intent record: the records are keyed per claimant
    /// and epoch, and the loser's record does not match the lease, so the
    /// winner's ownership stays reconstructible after a restart.
    ///
    /// The interleaving is made genuinely concurrent and controlled: a
    /// barrier-enabled store parks each claimant's intent-record put until
    /// BOTH records are persisted, then releases both claimants to race the
    /// lease CAS. Exactly one wins, and the winner's identity reconstructs
    /// ownership.
    #[tokio::test]
    async fn concurrent_claimants_keep_the_winners_recovery_record() -> Result<()> {
        /// Parks every recovery-intent put until both claimants' records are
        /// persisted, then releases them together.
        #[derive(Debug)]
        struct IntentBarrierStore {
            inner: Arc<dyn object_store::ObjectStore>,
            arrived: std::sync::atomic::AtomicUsize,
            expected: usize,
        }

        impl std::fmt::Display for IntentBarrierStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "intent-barrier")
            }
        }

        impl IntentBarrierStore {
            async fn wait_for_all(&self) {
                let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
                while tokio::time::Instant::now() < deadline {
                    if self.arrived.load(std::sync::atomic::Ordering::SeqCst) >= self.expected {
                        return;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                }
            }
        }

        #[async_trait::async_trait]
        impl object_store::ObjectStore for IntentBarrierStore {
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
                if location.as_ref().contains("/RECOVERY/") {
                    self.arrived
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    // Both claimants' intent records are persisted before
                    // either proceeds to the lease CAS.
                    self.wait_for_all().await;
                }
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
                self.inner.get_opts(location, options).await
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
        let inner: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        // The claimants' intent-record puts pass through the barrier store:
        // both records are persisted before either claimant reaches the
        // lease CAS.
        let bucket: Arc<dyn object_store::ObjectStore> = Arc::new(IntentBarrierStore {
            inner: inner.clone(),
            arrived: std::sync::atomic::AtomicUsize::new(0),
            expected: 2,
        });
        let prefix = object_store::path::Path::from("_wal");

        // Writer A acknowledges a write; its host dies.
        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(
                &create_test_batch(0, 5),
                uuid::Uuid::new_v4(),
                0,
            )?)
            .await?;
        let instance_a = instance_id_for_staging(staging_a.path());
        let base = object_store::path::Path::from(format!("_wal/instances/{instance_a}"));
        let lease_key = base.clone().join(WRITER_LEASE_OBJECT);
        let expired = serde_json::json!({ "owner": "dead-writer", "epoch": 3, "heartbeat": 0 });
        bucket
            .put(&lease_key, serde_json::to_vec(&expired)?.into())
            .await?;

        // Two recoverers read the same expired lease (same etag, epoch 3),
        // both persist their recovery-intent records through the barrier
        // store, and both then race the lease CAS concurrently. The records
        // are keyed per claimant, so neither overwrites the other, and the
        // CAS is atomic, so exactly one wins.
        let mirror_1 = Arc::new(WalMirror::new(
            bucket.clone(),
            prefix.clone(),
            "i-recoverer-1".into(),
        ));
        let mirror_2 = Arc::new(WalMirror::new(
            bucket.clone(),
            prefix.clone(),
            "i-recoverer-2".into(),
        ));
        let (etag, lease) = match bucket.get(&lease_key).await {
            Ok(result) => {
                let etag = result.meta.e_tag.clone();
                let bytes = result.bytes().await?;
                (etag, serde_json::from_slice::<WalLease>(&bytes).ok())
            }
            Err(e) => return Err(e.into()),
        };
        assert!(lease.is_some());
        let base_1 = base.clone();
        let base_2 = base.clone();
        let etag_1 = etag.clone();
        let mirror_1_for_task = Arc::clone(&mirror_1);
        let mirror_2_for_task = Arc::clone(&mirror_2);
        let (won_1, won_2) = tokio::join!(
            async move { mirror_1_for_task.take_over_lease(&base_1, etag_1, 3).await },
            async move { mirror_2_for_task.take_over_lease(&base_2, etag, 3).await },
        );
        let won_1 = won_1?;
        let won_2 = won_2?;
        assert!(
            won_1 ^ won_2,
            "exactly one claimant must win the lease CAS: won_1={won_1}, won_2={won_2}"
        );

        // Both records exist, keyed per claimant: the loser could not
        // overwrite the winner's.
        let winner_record = bucket
            .get(&recovery_record_key(
                &base,
                mirror_1.owner_token.as_str(),
                4,
            ))
            .await?;
        let winner: serde_json::Value = serde_json::from_slice(&winner_record.bytes().await?)?;
        assert_eq!(
            winner["claimant"].as_str(),
            Some(mirror_1.owner_token.as_str())
        );
        let loser_record = bucket
            .get(&recovery_record_key(
                &base,
                mirror_2.owner_token.as_str(),
                4,
            ))
            .await?;
        let loser: serde_json::Value = serde_json::from_slice(&loser_record.bytes().await?)?;
        assert_eq!(
            loser["claimant"].as_str(),
            Some(mirror_2.owner_token.as_str())
        );

        // The lease names the winner at epoch 4: only the winner's record
        // matches it. Ownership reconstruction run by the winner's identity
        // re-claims the namespace; the loser's record does not match the
        // lease and is ignored.
        let lease_now: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        let winner = if lease_now["owner"].as_str() == Some(mirror_1.owner_token.as_str()) {
            &mirror_1
        } else {
            assert_eq!(
                lease_now["owner"].as_str(),
                Some(mirror_2.owner_token.as_str()),
                "the lease must name one of the two claimants"
            );
            &mirror_2
        };
        winner.reclaim_owned_recoveries().await?;
        let lease_after: serde_json::Value =
            serde_json::from_slice(&bucket.get(&lease_key).await?.bytes().await?)?;
        assert_eq!(
            lease_after["owner"].as_str(),
            Some(winner.owner_token.as_str()),
            "the winner's claim must be reconstructible after the loser's record write"
        );
        assert_eq!(lease_after["epoch"].as_u64(), Some(5));
        Ok(())
    }

    ///
    /// Each writer publishes its own generation in its own namespace, so a
    /// compaction by one cannot move another writer's recovery state.
    #[tokio::test]
    async fn two_writers_compacting_simultaneously_keep_both_wals() -> Result<()> {
        let bucket: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let prefix = object_store::path::Path::from("_wal");

        let staging_a = tempdir()?;
        let mut wal_a = WriteAheadLog::new(staging_a.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_a.adopt_published_generation().await?;
        wal_a.spawn_worker()?;
        let tx_a = uuid::Uuid::new_v4();
        wal_a
            .append_sync(tag_batch_with_wal_tx(&create_test_batch(0, 2), tx_a, 0)?)
            .await?;
        wal_a
            .append_sync(tag_batch_with_wal_tx(&create_test_batch(2, 2), tx_a, 1)?)
            .await?;

        let staging_b = tempdir()?;
        let mut wal_b = WriteAheadLog::new(staging_b.path())
            .with_object_store_mirror(bucket.clone(), prefix.clone());
        wal_b.adopt_published_generation().await?;
        wal_b.spawn_worker()?;
        let tx_b = uuid::Uuid::new_v4();
        wal_b
            .append_sync(tag_batch_with_wal_tx(&create_test_batch(10, 2), tx_b, 0)?)
            .await?;
        wal_b
            .append_sync(tag_batch_with_wal_tx(&create_test_batch(12, 2), tx_b, 1)?)
            .await?;

        // Both compactions publish a replacement generation in their own
        // namespace, concurrently.
        let (ra, rb) = tokio::join!(wal_a.compact_async(), wal_b.compact_async());
        ra?;
        rb?;

        // Each namespace must still recover exactly its own writes.
        for (staging, expected) in [
            (staging_a, vec![0, 1, 2, 3]),
            (staging_b, vec![10, 11, 12, 13]),
        ] {
            wipe_staging(staging.path())?;
            let recovered = WriteAheadLog::new(staging.path())
                .with_object_store_mirror(bucket.clone(), prefix.clone());
            recovered.adopt_published_generation().await?;
            recovered.restore_from_mirror().await?;
            let (batches, _) = recovered.replay_with_segments()?;
            let ids: Vec<i32> = batches
                .iter()
                .flat_map(
                    |b| match b.column(0).as_any().downcast_ref::<Int32Array>() {
                        Some(col) => col.values().to_vec(),
                        None => Vec::new(),
                    },
                )
                .collect();
            assert_eq!(
                ids, expected,
                "compaction by one writer must not touch the other's namespace"
            );
        }
        Ok(())
    }
}
