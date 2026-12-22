// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Multi-machine work coordination for the ingest orchestrator (A4).
//!
//! The single-machine path ([`Table::ingest_async`](crate::core::table::Table::ingest_async))
//! plans a static unit list and runs it through a bounded pool. Multi-machine
//! mode lets N independent processes (on N machines) share one work queue: each
//! claims a unit under an object-store lease, builds it, commits via the OCC
//! CAS, and marks it done. A dead node's lease expires and another node steals
//! it.
//!
//! The lease primitive is the existing [`FileBasedLock`] (object-store CAS with
//! heartbeats and expiry-steal) — the same "custom coordination" the incumbents
//! build with Raft, minus the cluster. No broker, no etcd, no consensus service.
//!
//! ## Correctness notes
//! - **At-least-once**: a stolen or retried unit may be built twice. The OCC
//!   manifest CAS serializes commits, and the shared `_ingest_done` markers
//!   dedupe completed units, so a re-run skips them.
//! - **Fencing**: a stale owner's commit fails on manifest version conflict.
//! - **Local filesystem caveat**: `FileBasedLock`'s expiry-steal falls back to a
//!   non-atomic delete→create on stores without conditional update (e.g. local
//!   FS). Use S3/GCS/Azure for production multi-machine coordination.

use anyhow::Result;
use async_trait::async_trait;
use futures::TryStreamExt;
use object_store::ObjectStore;
use object_store::path::Path;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use crate::core::lock::{FileBasedLock, LockGuard};
use object_store::ObjectStoreExt as _;

/// A unit of ingest work: a row range within one input file.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WorkUnit {
    /// Input file path.
    pub path: String,
    /// Inclusive start row.
    pub row_start: usize,
    /// Exclusive end row (`0` for whole-file streaming formats).
    pub row_end: usize,
}

impl WorkUnit {
    /// Construct a work unit.
    pub fn new(path: impl Into<String>, row_start: usize, row_end: usize) -> Self {
        Self {
            path: path.into(),
            row_start,
            row_end,
        }
    }

    /// Stable identity of this unit (used for the resume sidecar and markers).
    pub fn key(&self) -> String {
        format!("{}:{}:{}", self.path, self.row_start, self.row_end)
    }

    /// Filesystem-safe, deterministic name for this unit's lease/marker object.
    ///
    /// FNV-1a over the key: deterministic across machines and Rust versions
    /// (unlike `DefaultHasher`), and fixed-length so long paths don't overflow
    /// object-name limits.
    pub fn slug(&self) -> String {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for b in self.key().as_bytes() {
            hash ^= *b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{hash:016x}")
    }
}

/// A claimed work unit, held under an object-store lease.
///
/// Dropping the lease (via [`WorkCoordinator::release`] or on error) releases
/// the underlying lock so another node can claim the unit.
pub struct Lease {
    /// The claimed unit.
    pub unit: WorkUnit,
    pub generation: u64,
    pub attempt_id: String,
    guard: LockGuard,
}

impl std::fmt::Debug for Lease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lease")
            .field("unit", &self.unit)
            .field("generation", &self.generation)
            .field("attempt_id", &self.attempt_id)
            .finish()
    }
}

impl Lease {
    pub fn new(unit: WorkUnit, guard: LockGuard) -> Self {
        let generation = guard.generation();
        let owner = guard.owner();
        let suffix = &owner[..8.min(owner.len())];
        let attempt_id = format!("gen{generation}_{suffix}");
        Self {
            unit,
            generation,
            attempt_id,
            guard,
        }
    }

    /// Produce an atomic publication fencing validator bound to this lease's lock guard.
    pub fn fencing_verifier(
        &self,
    ) -> Arc<dyn Fn() -> futures::future::BoxFuture<'static, Result<()>> + Send + Sync> {
        self.guard.fencing_verifier()
    }
}

/// Outcome of attempting to claim a work unit from a [`WorkCoordinator`].
#[derive(Debug)]
pub enum ClaimOutcome {
    /// Successfully acquired a lease for a unit of work.
    Claimed(Lease),
    /// All remaining incomplete units are currently leased by other workers.
    Busy,
    /// Every unit in the queue has been completed.
    AllCompleted,
}

/// Lease-based work coordination across machines.
#[async_trait]
pub trait WorkCoordinator: Send + Sync {
    /// Total number of units in the queue.
    fn total_units(&self) -> usize;

    /// Claim the next unleased, incomplete unit, distinguishing between
    /// "all remaining units are currently leased (`Busy`)" and "`AllCompleted`".
    async fn try_claim(&self, completed: &HashSet<String>) -> Result<ClaimOutcome> {
        if let Some(lease) = self.claim(completed).await? {
            return Ok(ClaimOutcome::Claimed(lease));
        }
        let done = self.completed().await?;
        if done.len() < self.total_units() {
            Ok(ClaimOutcome::Busy)
        } else {
            Ok(ClaimOutcome::AllCompleted)
        }
    }

    /// Claim the next unleased, incomplete unit. `None` means the queue is
    /// currently drained (`Busy` or `AllCompleted`).
    async fn claim(&self, completed: &HashSet<String>) -> Result<Option<Lease>>;

    /// Verify that the lease is still validly held and has not expired or been fenced out.
    async fn verify_lease(&self, lease: &Lease) -> Result<()>;

    /// Mark a unit complete and release its lease.
    async fn complete(&self, lease: Lease) -> Result<()>;

    /// Release a lease without completing it (the unit becomes retryable).
    fn release(&self, lease: Lease);

    /// Units already marked complete (shared across machines).
    async fn completed(&self) -> Result<HashSet<String>>;

    /// Check if a unit is already completed in shared storage.
    async fn is_completed(&self, unit: &WorkUnit) -> Result<bool>;
}

/// Object-store lease backend: the default, zero-dependency coordinator.
///
/// Each unit is guarded by a [`FileBasedLock`] at `_ingest_leases/<slug>.lock`;
/// completion is recorded as a marker object at `_ingest_done/<slug>.done`
/// whose body is the unit key.
///
/// **Coordination strength is a property of the backend.** The lease primitive
/// needs two primitives: an atomic create (every backend here has one, including
/// the local filesystem) and an atomic conditional update (S3/GCS/Azure do; the
/// local filesystem reports `NotImplemented`). Without the second, releasing a
/// lock falls back to an unconditional delete, which can drop a lease that
/// another process acquired in the window between the expiry check and the
/// delete. A remote store is therefore probed at first claim and refused if it
/// cannot do conditional updates; a local store is treated as single-node local
/// coordination, and `allowing_non_atomic_release()` (or
/// `BDB_ALLOW_NON_CAS_COORDINATION=1`) acknowledges the narrower guarantee.
pub struct ObjectStoreCoordinator {
    store: Arc<dyn ObjectStore>,
    units: Vec<WorkUnit>,
    lease_prefix: Path,
    done_prefix: Path,
    ttl: Duration,
    clock_skew_ms: u64,
    require_conditional_update: bool,
    /// Result of the one-time capability probe, memoised per coordinator.
    capability: tokio::sync::OnceCell<std::result::Result<(), String>>,
}

impl ObjectStoreCoordinator {
    /// Create a coordinator over `units`, leasing with `ttl`.
    pub fn new(store: Arc<dyn ObjectStore>, units: Vec<WorkUnit>, ttl: Duration) -> Self {
        let require = std::env::var("BDB_ALLOW_NON_CAS_COORDINATION")
            .map(|v| !(v == "1" || v.eq_ignore_ascii_case("true")))
            .unwrap_or(true);
        Self {
            store,
            units,
            lease_prefix: Path::from("_ingest_leases"),
            done_prefix: Path::from("_ingest_done"),
            ttl,
            clock_skew_ms: 5_000,
            require_conditional_update: require,
            capability: tokio::sync::OnceCell::new(),
        }
    }

    /// Accept a backend whose conditional update is unavailable.
    ///
    /// The lease release then degrades to an unconditional delete, which is
    /// correct for one process coordinating against itself and is not safe
    /// across independent machines sharing a filesystem. Callers opt in
    /// explicitly rather than receiving that silently.
    pub fn allowing_non_atomic_release(mut self) -> Self {
        self.require_conditional_update = false;
        self
    }

    /// Override the NTP clock-skew allowance (ms) used when judging expiry.
    pub fn with_clock_skew(mut self, ms: u64) -> Self {
        self.clock_skew_ms = ms;
        self
    }

    fn lease_path(&self, unit: &WorkUnit) -> Path {
        Path::from(format!("{}/{}.lock", self.lease_prefix, unit.slug()))
    }

    fn done_path(&self, unit: &WorkUnit) -> Path {
        Path::from(format!("{}/{}.done", self.done_prefix, unit.slug()))
    }

    /// Refuse a backend that cannot perform an atomic conditional update.
    ///
    /// Probed once per coordinator: a backend without the primitive is a
    /// deployment error, not a per-claim condition.
    async fn ensure_coordination_backend(&self) -> Result<()> {
        if !self.require_conditional_update {
            return Ok(());
        }
        // A local filesystem is legitimate single-node coordination. One process
        // cannot race itself, so the fallback release is exact there.
        if crate::core::cache::local_store_root(self.store.as_ref()).is_some() {
            return Ok(());
        }
        let checked = self
            .capability
            .get_or_init(|| async {
                probe_conditional_update(self.store.as_ref())
                    .await
                    .map_err(|e| e.to_string())
            })
            .await;
        match checked {
            Ok(()) => Ok(()),
            Err(message) => Err(anyhow::anyhow!("{message}")),
        }
    }
}

/// Verify that `store` supports an atomic conditional update.
///
/// The probe is a create followed by an update against the version it returned,
/// which is the pair [`FileBasedLock`] needs in order to release a lease without
/// clobbering a newer owner.
async fn probe_conditional_update(store: &dyn ObjectStore) -> Result<()> {
    use object_store::{PutMode, PutOptions, UpdateVersion};

    // One key per probe. A fixed key made concurrent startup a race: two
    // processes create the same object, one gets `AlreadyExists`, and both then
    // conditionally update against the same version, so the loser saw a version
    // conflict and concluded a capable backend was incapable. It also made the
    // cleanup unconditional across processes.
    let key = Path::from(format!(
        "_ingest_leases/.capability-probe/{}",
        uuid::Uuid::new_v4()
    ));
    let created = match store
        .put_opts(
            &key,
            b"probe".to_vec().into(),
            PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            },
        )
        .await
    {
        Ok(result) => result,
        Err(e) => return Err(anyhow::anyhow!("coordination capability probe failed: {e}")),
    };

    let outcome = store
        .put_opts(
            &key,
            b"probe-2".to_vec().into(),
            PutOptions {
                mode: PutMode::Update(UpdateVersion {
                    e_tag: created.e_tag.clone(),
                    version: created.version.clone(),
                }),
                ..Default::default()
            },
        )
        .await;

    // Deleting our own probe object says nothing about the backend's capability:
    // a lifecycle policy or a transient error must not fail startup.
    if let Err(e) = store.delete(&key).await {
        tracing::warn!(
            probe = %key,
            error = %e,
            "Coordination capability probe object could not be deleted; it is unreferenced and expires with the prefix"
        );
    }

    match outcome {
        Ok(_) => Ok(()),
        Err(object_store::Error::NotImplemented { .. }) => Err(anyhow::anyhow!(
            "multi-machine coordination requires a store with an atomic conditional update (S3, GCS, Azure). \
             A local filesystem is single-node coordination only; set BDB_ALLOW_NON_CAS_COORDINATION=1 or call \
             ObjectStoreCoordinator::allowing_non_atomic_release() to accept that narrower guarantee."
        )),
        // A version conflict here can only mean the object changed under us,
        // which a unique key rules out; report it as a probe failure rather than
        // as a missing capability.
        Err(e) => Err(anyhow::anyhow!("coordination capability probe failed: {e}")),
    }
}

#[async_trait]
impl WorkCoordinator for ObjectStoreCoordinator {
    fn total_units(&self) -> usize {
        self.units.len()
    }

    async fn try_claim(&self, completed: &HashSet<String>) -> Result<ClaimOutcome> {
        self.ensure_coordination_backend().await?;
        let mut saw_busy = false;
        for unit in &self.units {
            if completed.contains(&unit.key()) {
                continue;
            }
            // Check if another worker marked this unit complete in shared storage.
            // Propagate errors instead of treating transient storage errors as uncompleted.
            if self.is_completed(unit).await? {
                continue;
            }
            // Clamp to a 1-second minimum: a 0-second TTL would make the
            // heartbeat spin and race its own CAS renewals.
            let lock = FileBasedLock::new(
                self.store.clone(),
                self.lease_path(unit),
                self.ttl.as_secs().max(1),
            )
            .with_clock_skew(self.clock_skew_ms);
            match lock.try_acquire().await? {
                Some(guard) => {
                    // Double-check the completion marker under the acquired lease
                    if self.is_completed(unit).await? {
                        drop(guard);
                        continue;
                    }
                    return Ok(ClaimOutcome::Claimed(Lease::new(unit.clone(), guard)));
                }
                _ => {
                    saw_busy = true;
                }
            }
        }
        if saw_busy {
            Ok(ClaimOutcome::Busy)
        } else {
            Ok(ClaimOutcome::AllCompleted)
        }
    }

    async fn claim(&self, completed: &HashSet<String>) -> Result<Option<Lease>> {
        match self.try_claim(completed).await? {
            ClaimOutcome::Claimed(lease) => Ok(Some(lease)),
            ClaimOutcome::Busy | ClaimOutcome::AllCompleted => Ok(None),
        }
    }

    async fn verify_lease(&self, lease: &Lease) -> Result<()> {
        lease.guard.verify_valid().await
    }

    async fn complete(&self, lease: Lease) -> Result<()> {
        // Enforce lease validity before recording completion
        lease.guard.verify_valid().await?;
        let key = lease.unit.key();
        self.store
            .put(&self.done_path(&lease.unit), key.into_bytes().into())
            .await?;
        // Dropping the guard releases the lease (and stops its heartbeat).
        drop(lease.guard);
        Ok(())
    }

    fn release(&self, lease: Lease) {
        drop(lease.guard);
    }

    async fn is_completed(&self, unit: &WorkUnit) -> Result<bool> {
        match self.store.head(&self.done_path(unit)).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    async fn completed(&self) -> Result<HashSet<String>> {
        let mut done = HashSet::new();
        let mut stream = self.store.list(Some(&self.done_prefix));
        loop {
            match stream.try_next().await {
                Ok(Some(meta)) => {
                    if let Ok(res) = self.store.get(&meta.location).await
                        && let Ok(bytes) = res.bytes().await
                        && let Ok(key) = String::from_utf8(bytes.to_vec())
                    {
                        done.insert(key);
                    }
                }
                Ok(None) => break,
                // A missing prefix simply means nothing is done yet.
                Err(object_store::Error::NotFound { .. }) => break,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn units() -> Vec<WorkUnit> {
        vec![
            WorkUnit::new("a.parquet", 0, 100),
            WorkUnit::new("a.parquet", 100, 200),
            WorkUnit::new("b.parquet", 0, 50),
        ]
    }

    fn store() -> Arc<dyn ObjectStore> {
        Arc::new(InMemory::new())
    }

    #[test]
    fn slug_is_deterministic_and_fixed_length() {
        let u = WorkUnit::new(
            "some/very/long/path/to/a/file.parquet",
            1_000_000,
            2_000_000,
        );
        assert_eq!(u.slug(), u.slug());
        assert_eq!(u.slug().len(), 16);
        assert_ne!(u.slug(), WorkUnit::new("other.parquet", 0, 1).slug());
    }

    #[tokio::test]
    async fn claims_are_disjoint_across_coordinators() {
        let s = store();
        let c1 = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let c2 = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let done = HashSet::new();
        let l1 = c1.claim(&done).await.unwrap().unwrap();
        let l2 = c2.claim(&done).await.unwrap().unwrap();
        assert_ne!(
            l1.unit.key(),
            l2.unit.key(),
            "two coordinators must not claim the same unit"
        );
    }

    #[tokio::test]
    async fn completed_units_are_skipped() {
        let s = store();
        let c = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let done = HashSet::new();
        let lease = c.claim(&done).await.unwrap().unwrap();
        let key = lease.unit.key();
        c.complete(lease).await.unwrap();

        let done = c.completed().await.unwrap();
        assert!(done.contains(&key), "completed marker should be visible");

        // A fresh coordinator must not re-claim the completed unit.
        let c2 = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let l2 = c2.claim(&done).await.unwrap().unwrap();
        assert_ne!(l2.unit.key(), key);
    }

    #[tokio::test]
    async fn completed_unit_is_skipped_even_with_stale_completed_set() {
        let s = store();
        let c1 = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let c2 = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));

        // c1 and c2 both start with an empty completed set
        let stale_done = HashSet::new();

        // c1 claims unit 0 and completes it
        let lease1 = c1.claim(&stale_done).await.unwrap().unwrap();
        let key1 = lease1.unit.key();
        c1.complete(lease1).await.unwrap();

        // c2 now claims using its stale_done (which does NOT contain key1)
        // c2 must skip key1 because the done marker exists in storage!
        let lease2 = c2.claim(&stale_done).await.unwrap().unwrap();
        assert_ne!(
            lease2.unit.key(),
            key1,
            "c2 must not claim key1 even though its local completed set is stale"
        );
    }

    #[tokio::test]
    async fn released_lease_is_reclaimable() {
        let s = store();
        let c = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let done = HashSet::new();
        let lease = c.claim(&done).await.unwrap().unwrap();
        let key = lease.unit.key();
        c.release(lease);
        // The guard's Drop deletes the lock asynchronously; give it a moment.
        tokio::time::sleep(Duration::from_millis(100)).await;

        let c2 = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let l2 = c2.claim(&done).await.unwrap().unwrap();
        assert_eq!(l2.unit.key(), key, "released unit should be re-claimable");
    }

    #[tokio::test]
    async fn expired_lease_is_stolen() {
        // Simulate a dead node: write an already-expired lease for the first
        // unit directly, then verify a live coordinator steals it. (Driving a
        // real lease to expiry would need a spinning 0-TTL heartbeat, which
        // races its own CAS renewals.)
        let s = store();
        let c = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let unit0 = units()[0].clone();
        let expired = crate::core::lock::LockPayload {
            owner: "dead-node".to_string(),
            expires_at: 0,
            generation: 1,
        };
        s.put(
            &c.lease_path(&unit0),
            serde_json::to_vec(&expired).unwrap().into(),
        )
        .await
        .unwrap();

        let done = HashSet::new();
        let lease = c.claim(&done).await.unwrap().unwrap();
        assert_eq!(
            lease.unit.key(),
            unit0.key(),
            "expired lease should be stolen"
        );
    }

    #[tokio::test]
    async fn stolen_lease_is_fenced_out() {
        let s = store();
        let unit = units()[0].clone();
        let c1 =
            ObjectStoreCoordinator::new(s.clone(), vec![unit.clone()], Duration::from_secs(60))
                .with_clock_skew(0);
        let done = HashSet::new();
        let l1 = c1.claim(&done).await.unwrap().unwrap();
        assert_eq!(l1.generation, 1);

        // Simulate lease theft by another worker in shared storage
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let stolen = crate::core::lock::LockPayload {
            owner: "other-worker".to_string(),
            expires_at: now + 60,
            generation: 2,
        };
        s.put(
            &c1.lease_path(&unit),
            serde_json::to_vec(&stolen).unwrap().into(),
        )
        .await
        .unwrap();

        // c1's stale lease must be rejected by verify_lease!
        let verify_res = c1.verify_lease(&l1).await;
        assert!(verify_res.is_err(), "stale lease holder must be fenced out");
        assert!(
            verify_res
                .unwrap_err()
                .to_string()
                .contains("Lease fencing violation")
        );
    }

    #[tokio::test]
    async fn lease_expiry_race_fences_manifest_publication() {
        let s = store();
        let unit = units()[0].clone();
        let c1 =
            ObjectStoreCoordinator::new(s.clone(), vec![unit.clone()], Duration::from_secs(60))
                .with_clock_skew(0);
        let done = HashSet::new();
        let l1 = c1.claim(&done).await.unwrap().unwrap();
        assert_eq!(l1.generation, 1);

        // Worker A verifies initially (succeeds)
        assert!(c1.verify_lease(&l1).await.is_ok());

        // Worker B claims the lease (stolen with higher generation)
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let stolen = crate::core::lock::LockPayload {
            owner: "worker-b".to_string(),
            expires_at: now + 60,
            generation: 2,
        };
        s.put(
            &c1.lease_path(&unit),
            serde_json::to_vec(&stolen).unwrap().into(),
        )
        .await
        .unwrap();

        // Worker A attempts manifest publication using its fencing verifier
        let manifest_manager =
            crate::core::manifest::ManifestManager::new(s.clone(), "test_table", "memory://");
        let fence = l1.fencing_verifier();
        let commit_meta = crate::core::manifest::CommitMetadata {
            publication_fence: Some(fence),
            ..Default::default()
        };

        let commit_res = manifest_manager.commit(&[], &[], commit_meta).await;
        assert!(
            commit_res.is_err(),
            "Worker A must be fenced out of publication"
        );
        assert!(
            commit_res
                .unwrap_err()
                .to_string()
                .contains("Lease fencing violation")
        );

        // Worker A cannot mark the unit as complete
        let complete_res = c1.complete(l1).await;
        assert!(
            complete_res.is_err(),
            "Worker A cannot complete stolen lease"
        );
    }

    #[tokio::test]
    async fn drained_queue_returns_none() {
        let s = store();
        let c = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
        let mut done = HashSet::new();
        // Complete every unit.
        while let Some(lease) = c.claim(&done).await.unwrap() {
            done.insert(lease.unit.key());
            c.complete(lease).await.unwrap();
        }
        assert_eq!(done.len(), 3);
        assert!(c.claim(&done).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn try_claim_distinguishes_busy_from_all_completed() {
        let s = store();
        let two_units = vec![
            WorkUnit::new("u.parquet", 0, 10),
            WorkUnit::new("u.parquet", 10, 20),
        ];
        let c1 = ObjectStoreCoordinator::new(s.clone(), two_units.clone(), Duration::from_secs(60));
        let c2 = ObjectStoreCoordinator::new(s.clone(), two_units, Duration::from_secs(60));
        let done = HashSet::new();

        let l1 = match c1.try_claim(&done).await.unwrap() {
            ClaimOutcome::Claimed(l) => l,
            other => panic!("expected first claim, got {other:?}"),
        };
        let l2 = match c1.try_claim(&done).await.unwrap() {
            ClaimOutcome::Claimed(l) => l,
            other => panic!("expected second claim, got {other:?}"),
        };

        assert!(
            matches!(c2.try_claim(&done).await.unwrap(), ClaimOutcome::Busy),
            "c2 must see Busy while incomplete units remain leased by c1"
        );

        c1.complete(l1).await.unwrap();
        assert!(
            matches!(c2.try_claim(&done).await.unwrap(), ClaimOutcome::Busy),
            "c2 must still see Busy while 1 incomplete unit remains leased"
        );

        c1.complete(l2).await.unwrap();
        assert!(
            matches!(
                c2.try_claim(&done).await.unwrap(),
                ClaimOutcome::AllCompleted
            ),
            "c2 must see AllCompleted once every unit has a done marker"
        );
    }

    /// A store without atomic conditional update is refused, not downgraded
    /// silently, and the refusal names the opt-out.
    #[tokio::test]
    async fn non_cas_store_is_refused_unless_opted_in() {
        #[derive(Debug)]
        struct NoConditionalUpdate {
            inner: Arc<dyn ObjectStore>,
        }

        impl std::fmt::Display for NoConditionalUpdate {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "NoConditionalUpdate")
            }
        }

        #[async_trait]
        impl ObjectStore for NoConditionalUpdate {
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
                location: &Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                // The one primitive the local filesystem lacks, and the one the
                // lease release depends on.
                if matches!(opts.mode, object_store::PutMode::Update(_)) {
                    return Err(object_store::Error::NotImplemented {
                        operation: "conditional update".into(),
                        implementer: "NoConditionalUpdate".into(),
                    });
                }
                self.inner.put_opts(location, payload, opts).await
            }
            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }
            async fn get_opts(
                &self,
                location: &Path,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                self.inner.get_opts(location, options).await
            }
            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }
            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }
        }

        let weak: Arc<dyn ObjectStore> = Arc::new(NoConditionalUpdate { inner: store() });
        let refused = ObjectStoreCoordinator::new(weak.clone(), units(), Duration::from_secs(60));
        let err = refused
            .claim(&HashSet::new())
            .await
            .expect_err("a backend without conditional update must be refused");
        assert!(
            err.to_string().contains("conditional update"),
            "the refusal must name the missing primitive, got: {err}"
        );

        let opted_in = ObjectStoreCoordinator::new(weak, units(), Duration::from_secs(60))
            .allowing_non_atomic_release();
        let lease = opted_in
            .claim(&HashSet::new())
            .await
            .expect("the opt-in accepts the narrower guarantee")
            .expect("a lease is available");
        assert_eq!(lease.unit.key(), units()[0].key());
    }

    /// Two coordinators must not both steal the same expired lease.
    #[tokio::test]
    async fn simultaneous_expiry_and_acquisition_yields_one_owner() {
        let s = store();
        let one = vec![units()[0].clone()];
        let c1 = ObjectStoreCoordinator::new(s.clone(), one.clone(), Duration::from_secs(60));
        let c2 = ObjectStoreCoordinator::new(s.clone(), one, Duration::from_secs(60));

        let expired = crate::core::lock::LockPayload {
            owner: "dead-node".to_string(),
            expires_at: 0,
            generation: 1,
        };
        s.put(
            &c1.lease_path(&units()[0]),
            serde_json::to_vec(&expired).unwrap().into(),
        )
        .await
        .unwrap();

        let done = HashSet::new();
        let (a, b) = tokio::join!(c1.claim(&done), c2.claim(&done));
        let winners = [a.unwrap(), b.unwrap()]
            .into_iter()
            .flatten()
            .filter(|lease| lease.unit.key() == units()[0].key())
            .count();
        assert_eq!(
            winners, 1,
            "an expired lease must be stolen exactly once, not once per contender"
        );
    }

    /// Concurrent startup must not make a capable backend look incapable.
    ///
    /// The probe used one fixed key, so two processes racing through it could
    /// see `AlreadyExists`, share a version, and have one conditional update
    /// lose as a conflict — reported as "no conditional update support" on a
    /// backend that has it. A unique key per probe makes that impossible.
    #[tokio::test]
    async fn concurrent_capability_probes_all_succeed() {
        let s = store();
        let mut handles = Vec::new();
        for _ in 0..32 {
            let c = ObjectStoreCoordinator::new(s.clone(), units(), Duration::from_secs(60));
            handles.push(tokio::spawn(async move { c.claim(&HashSet::new()).await }));
        }
        for handle in handles {
            let outcome = handle.await.expect("coordinator task panicked");
            assert!(
                outcome.is_ok(),
                "a backend with conditional update must never be refused by a race: {:?}",
                outcome.err()
            );
        }
    }
}
