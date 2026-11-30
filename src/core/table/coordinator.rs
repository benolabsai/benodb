// Copyright (c) 2026 Richard Albright and BenoStreamDB Contributors.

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
use object_store::path::Path;
use object_store::ObjectStore;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use crate::core::lock::{FileBasedLock, LockGuard};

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
pub struct ObjectStoreCoordinator {
    store: Arc<dyn ObjectStore>,
    units: Vec<WorkUnit>,
    lease_prefix: Path,
    done_prefix: Path,
    ttl: Duration,
    clock_skew_ms: u64,
}

impl ObjectStoreCoordinator {
    /// Create a coordinator over `units`, leasing with `ttl`.
    pub fn new(store: Arc<dyn ObjectStore>, units: Vec<WorkUnit>, ttl: Duration) -> Self {
        Self {
            store,
            units,
            lease_prefix: Path::from("_ingest_leases"),
            done_prefix: Path::from("_ingest_done"),
            ttl,
            clock_skew_ms: 5_000,
        }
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
}

#[async_trait]
impl WorkCoordinator for ObjectStoreCoordinator {
    fn total_units(&self) -> usize {
        self.units.len()
    }

    async fn try_claim(&self, completed: &HashSet<String>) -> Result<ClaimOutcome> {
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
            if let Some(guard) = lock.try_acquire().await? {
                // Double-check the completion marker under the acquired lease
                if self.is_completed(unit).await? {
                    drop(guard);
                    continue;
                }
                return Ok(ClaimOutcome::Claimed(Lease::new(unit.clone(), guard)));
            } else {
                saw_busy = true;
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
                    if let Ok(res) = self.store.get(&meta.location).await {
                        if let Ok(bytes) = res.bytes().await {
                            if let Ok(key) = String::from_utf8(bytes.to_vec()) {
                                done.insert(key);
                            }
                        }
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
        assert!(verify_res
            .unwrap_err()
            .to_string()
            .contains("Lease fencing violation"));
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
        assert!(commit_res
            .unwrap_err()
            .to_string()
            .contains("Lease fencing violation"));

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
}
