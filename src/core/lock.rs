//! Distributed file-based locking primitive with lease generation fencing.
//!
//! # Fencing and Publication Semantics
//! In cloud object stores (S3, GCS, Azure), atomic multi-key transactions across distinct
//! resource paths do not exist. BenoDB therefore implements **publication-time lease verification**:
//! immediately before publishing a new manifest snapshot (e.g. `v{N+1}.json`), the manifest
//! publication boundary invokes `fencing_verifier()` to verify that the active worker still holds
//! valid lease ownership, unexpired TTL, and the matching monotonic generation.
//!
//! This ensures that if a lease expires or is stolen during prolonged processing, the stale worker
//! aborts before publishing. It does not provide cross-resource two-phase commit across separate keys;
//! rather, it establishes a publication-boundary verification gate.
//!
//! # Backend Concurrency Guarantees
//! - **Cloud Object Stores (S3, GCS, Azure):** Provide strict compare-and-swap (CAS) via
//!   `PutMode::Create` and `PutMode::Update(UpdateVersion)`. Acquisition and theft are
//!   conditional puts. Release transitions the active lease to a short-lived releasing marker
//!   with `UpdateVersion`, then deletes the object; while the marker is unexpired no acquirer
//!   can steal the path, so the delete cannot race a new holder. Released lock files are
//!   removed instead of accumulating as tombstones (legacy `expires_at: 0` tombstones are
//!   claimed on the next acquisition and removed on release).
//! - **Local Filesystem & Non-CAS Stores:** Fall back to optimistic marker overwriting
//!   with re-read verification. The heartbeat renewal fallback performs an unconditional put when
//!   conditional updates are unsupported by the underlying storage driver. Consequently, non-CAS
//!   backends carry a documented race window and do not provide atomic CAS guarantees; they are
//!   intended solely for local development and single-node integration testing.

use anyhow::Result;
use object_store::ObjectStoreExt as _;
use object_store::{ObjectStore, PutMode, PutOptions, UpdateVersion, path::Path};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::oneshot;
use uuid::Uuid;

/// Owner written while a released lock file is being deleted. Acquirers treat
/// it as a live lease until it expires, so none of them can steal the path in
/// the window between the conditional transition and the delete. If the
/// releasing process crashes before deleting, the marker expires after the
/// lease TTL and normal steal/recovery resumes.
const RELEASING_OWNER: &str = "__benodb_releasing__";
/// Minimum lifetime of the releasing marker even when the lease TTL is tiny.
const RELEASING_MIN_GRACE_SECS: u64 = 2;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct LockPayload {
    pub owner: String,
    pub expires_at: u64,
    #[serde(default)]
    pub generation: u64,
}

pub struct FileBasedLock {
    store: Arc<dyn ObjectStore>,
    path: Path,
    owner: String,
    ttl_seconds: u64,
    clock_skew_ms: u64,
}

pub struct LockGuard {
    store: Arc<dyn ObjectStore>,
    path: Path,
    owner: String,
    generation: u64,
    ttl_seconds: u64,
    abort_tx: Option<oneshot::Sender<()>>,
    released: Arc<AtomicBool>,
    lost_lease: Arc<AtomicBool>,
    lost_detail: Arc<Mutex<Option<String>>>,
}

fn describe_payload(payload: &LockPayload) -> String {
    format!(
        "owner '{}' expires_at {} ms generation {}",
        payload.owner,
        payload.expires_at.saturating_mul(1000),
        payload.generation
    )
}

fn lost_lease_error(
    path: &Path,
    owner: &str,
    generation: u64,
    detail: Option<String>,
) -> anyhow::Error {
    match detail {
        Some(detail) => anyhow::anyhow!(
            "Lease lost: heartbeat renewal failed or ownership changed for lock '{}' \
             (our owner '{}', generation {}; {})",
            path,
            owner,
            generation,
            detail
        ),
        None => anyhow::anyhow!(
            "Lease lost: heartbeat renewal failed or ownership changed for lock '{}' \
             (our owner '{}', generation {}; no renewal observation recorded)",
            path,
            owner,
            generation
        ),
    }
}

fn validate_payload(
    path: &Path,
    owner: &str,
    generation: u64,
    payload: &LockPayload,
    now_ms: u64,
) -> Result<()> {
    let expires_ms = payload.expires_at.saturating_mul(1000);
    if payload.owner != owner {
        anyhow::bail!(
            "Lease fencing violation: lock '{}' is now owned by '{}' (expires_at {} ms, \
             generation {}), expected owner '{}' at generation {}",
            path,
            payload.owner,
            expires_ms,
            payload.generation,
            owner,
            generation
        );
    }
    if payload.generation != generation {
        anyhow::bail!(
            "Lease fencing violation: lock '{}' generation mismatch (current {} with owner \
             '{}' expiring at {} ms, expected generation {} for owner '{}')",
            path,
            payload.generation,
            payload.owner,
            expires_ms,
            generation,
            owner
        );
    }
    if now_ms > expires_ms {
        anyhow::bail!(
            "Lease expired: lock '{}' held by '{}' (generation {}) expired at {} ms, \
             current time is {} ms; our owner '{}' generation {}",
            path,
            payload.owner,
            payload.generation,
            expires_ms,
            now_ms,
            owner,
            generation
        );
    }
    Ok(())
}

impl LockGuard {
    pub fn owner(&self) -> &str {
        &self.owner
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn is_valid(&self) -> bool {
        !self.released.load(Ordering::SeqCst) && !self.lost_lease.load(Ordering::SeqCst)
    }

    fn loss_detail(&self) -> Option<String> {
        self.lost_detail.lock().clone()
    }

    pub async fn verify_valid(&self) -> Result<()> {
        if self.lost_lease.load(Ordering::SeqCst) {
            return Err(lost_lease_error(
                &self.path,
                &self.owner,
                self.generation,
                self.loss_detail(),
            ));
        }
        if self.released.load(Ordering::SeqCst) {
            anyhow::bail!("Lock '{}' has already been released", self.path);
        }
        let res = self.store.get(&self.path).await?;
        let bytes = res.bytes().await?;
        let payload: LockPayload = serde_json::from_slice(&bytes)?;
        let now_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
        validate_payload(&self.path, &self.owner, self.generation, &payload, now_ms)
    }

    /// Produce an atomic publication fencing validator bound to this lock guard.
    /// This closure can be supplied to `CommitMetadata::publication_fence` so that
    /// the atomic manifest publish point validates lease ownership and generation
    /// immediately before writing `v{N+1}.json`.
    pub fn fencing_verifier(
        &self,
    ) -> Arc<dyn Fn() -> futures::future::BoxFuture<'static, Result<()>> + Send + Sync> {
        let store = self.store.clone();
        let path = self.path.clone();
        let owner = self.owner.clone();
        let generation = self.generation;
        let released = self.released.clone();
        let lost_lease = self.lost_lease.clone();
        let lost_detail = self.lost_detail.clone();
        Arc::new(move || {
            let store = store.clone();
            let path = path.clone();
            let owner = owner.clone();
            let released = released.clone();
            let lost_lease = lost_lease.clone();
            let lost_detail = lost_detail.clone();
            Box::pin(async move {
                if lost_lease.load(Ordering::SeqCst) {
                    let detail = lost_detail.lock().clone();
                    return Err(lost_lease_error(&path, &owner, generation, detail));
                }
                if released.load(Ordering::SeqCst) {
                    anyhow::bail!("Lock '{}' has already been released", path);
                }
                let res = store.get(&path).await?;
                let bytes = res.bytes().await?;
                let payload: LockPayload = serde_json::from_slice(&bytes)?;
                let now_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
                validate_payload(&path, &owner, generation, &payload, now_ms)
            })
        })
    }

    /// Release the lock synchronously, waiting for the delete to complete.
    ///
    /// `Drop` spawns the release on the runtime, so a caller that immediately
    /// re-acquires the same lock (for example, rebuilding two columns in a row)
    /// should call this before returning from a short critical section.
    pub async fn release(mut self) {
        if let Some(tx) = self.abort_tx.take() {
            let _ = tx.send(());
        }
        self.released.store(true, Ordering::SeqCst);
        Self::release_internal(
            self.store.clone(),
            self.path.clone(),
            self.owner.clone(),
            self.generation,
            self.ttl_seconds,
        )
        .await;
    }

    async fn release_internal(
        store: Arc<dyn ObjectStore>,
        path: Path,
        owner: String,
        generation: u64,
        ttl_seconds: u64,
    ) {
        let Ok(res) = store.get(&path).await else {
            return; // Already deleted
        };
        let meta = res.meta.clone();
        let Ok(raw) = res.bytes().await else {
            return;
        };
        let Ok(payload) = serde_json::from_slice::<LockPayload>(&raw) else {
            return;
        };
        if payload.owner != owner || (payload.generation != 0 && payload.generation != generation) {
            tracing::warn!(
                "Lock release skipped: lock is now owned by '{}' (expires_at {} ms, gen {}), not '{}' (gen {}).",
                payload.owner,
                payload.expires_at.saturating_mul(1000),
                payload.generation,
                owner,
                generation
            );
            return;
        }

        // Transition the active lease to a short-lived releasing marker via a
        // conditional update. Because the marker is unexpired, no concurrent
        // acquirer can steal the path until we delete it; this closes the
        // read-then-delete race that previously forced tombstones to be left
        // behind forever. If this process crashes before the delete, the marker
        // expires after the lease TTL and the normal steal path recovers it.
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let grace_secs = ttl_seconds.max(RELEASING_MIN_GRACE_SECS);
        let releasing_payload = LockPayload {
            owner: RELEASING_OWNER.to_string(),
            expires_at: now.saturating_add(grace_secs),
            generation,
        };
        let Ok(marker_bytes) = serde_json::to_vec(&releasing_payload) else {
            return;
        };
        let update_opts = PutOptions {
            mode: PutMode::Update(UpdateVersion {
                e_tag: meta.e_tag,
                version: meta.version,
            }),
            ..Default::default()
        };

        match store
            .put_opts(&path, marker_bytes.clone().into(), update_opts)
            .await
        {
            Ok(_) => {
                if let Err(e) = store.delete(&path).await {
                    tracing::warn!(
                        "Failed to delete released lock '{}': {} (marker expires in {}s)",
                        path,
                        e,
                        grace_secs
                    );
                }
            }
            Err(object_store::Error::NotImplemented { .. })
            | Err(object_store::Error::NotSupported { .. }) => {
                // Fallback for stores lacking conditional update (e.g. local FS).
                // Re-verify ownership, write the short-lived marker, then delete.
                if let Ok(check_res) = store.get(&path).await
                    && let Ok(check_bytes) = check_res.bytes().await
                    && let Ok(check_payload) = serde_json::from_slice::<LockPayload>(&check_bytes)
                    && check_payload.owner == owner
                    && check_payload.generation == generation
                    && store.put(&path, marker_bytes.into()).await.is_ok()
                {
                    let _ = store.delete(&path).await;
                }
            }
            Err(e) => {
                tracing::warn!(
                    "Conditional lock release aborted (lock stolen by another process): {}",
                    e
                );
            }
        }
    }
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        if self.released.load(Ordering::SeqCst) {
            return;
        }
        if let Some(tx) = self.abort_tx.take() {
            let _ = tx.send(());
        }
        let store = self.store.clone();
        let path = self.path.clone();
        let owner = self.owner.clone();
        let generation = self.generation;
        let ttl_seconds = self.ttl_seconds;

        tokio::spawn(async move {
            Self::release_internal(store, path, owner, generation, ttl_seconds).await;
        });
    }
}

impl FileBasedLock {
    pub fn new(store: Arc<dyn ObjectStore>, path: Path, ttl_seconds: u64) -> Self {
        Self {
            store,
            path,
            owner: Uuid::new_v4().to_string(),
            ttl_seconds,
            clock_skew_ms: 5000, // 5 seconds default NTP drift allowance
        }
    }

    pub fn with_clock_skew(mut self, ms: u64) -> Self {
        self.clock_skew_ms = ms;
        self
    }

    pub async fn try_acquire(&self) -> Result<Option<LockGuard>> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        let initial_generation = 1;
        let payload = LockPayload {
            owner: self.owner.clone(),
            expires_at: now + self.ttl_seconds,
            generation: initial_generation,
        };
        let bytes = serde_json::to_vec(&payload)?;

        let opts = PutOptions {
            mode: PutMode::Create,
            ..Default::default()
        };

        match self
            .store
            .put_opts(&self.path, bytes.clone().into(), opts.clone())
            .await
        {
            Ok(_) => Ok(Some(self.spawn_heartbeat(initial_generation))),
            Err(object_store::Error::AlreadyExists { .. }) => {
                // Check if expired
                match self.store.get(&self.path).await {
                    Ok(get_res) => {
                        let meta = get_res.meta.clone();
                        let current_bytes = get_res.bytes().await?;
                        let (is_expired, next_generation) = if let Ok(current_payload) =
                            serde_json::from_slice::<LockPayload>(&current_bytes)
                        {
                            let current_time_ms =
                                SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
                            let expires_ms =
                                (current_payload.expires_at * 1000) + self.clock_skew_ms;
                            (
                                current_time_ms > expires_ms,
                                current_payload.generation.saturating_add(1),
                            )
                        } else {
                            tracing::warn!(
                                "Unparseable lock payload at {}. Treating as active (fail-closed) to preserve mutual exclusion.",
                                self.path
                            );
                            (false, 1)
                        };

                        if is_expired {
                            let steal_payload = LockPayload {
                                owner: self.owner.clone(),
                                expires_at: now + self.ttl_seconds,
                                generation: next_generation,
                            };
                            let steal_bytes = serde_json::to_vec(&steal_payload)?;

                            // It's expired. Try to steal it using UpdateVersion if supported (S3/GCS)
                            let update_opts = PutOptions {
                                mode: PutMode::Update(UpdateVersion {
                                    e_tag: meta.e_tag,
                                    version: meta.version,
                                }),
                                ..Default::default()
                            };

                            match self
                                .store
                                .put_opts(&self.path, steal_bytes.clone().into(), update_opts)
                                .await
                            {
                                Ok(_) => return Ok(Some(self.spawn_heartbeat(next_generation))),
                                Err(object_store::Error::NotImplemented { .. })
                                | Err(object_store::Error::NotSupported { .. }) => {
                                    tracing::warn!(
                                        "Lock steal using non-atomic fallback (TOCTOU risk). Consider using S3/GCS/Azure for production locking."
                                    );
                                    let _ = self.store.delete(&self.path).await;
                                    let jitter = rand::random::<u64>() % 50;
                                    tokio::time::sleep(std::time::Duration::from_millis(jitter))
                                        .await;

                                    match self
                                        .store
                                        .put_opts(&self.path, steal_bytes.into(), opts)
                                        .await
                                    {
                                        Ok(_) => {
                                            return Ok(Some(self.spawn_heartbeat(next_generation)));
                                        }
                                        Err(_) => return Ok(None),
                                    }
                                }
                                Err(_) => return Ok(None),
                            }
                        }
                    }
                    Err(_) => {} // File deleted between our PutMode::Create and get
                }
                Ok(None)
            }
            Err(e) => Err(e.into()),
        }
    }

    fn spawn_heartbeat(&self, generation: u64) -> LockGuard {
        let (tx, mut rx) = oneshot::channel();
        let store = self.store.clone();
        let path = self.path.clone();
        let owner = self.owner.clone();
        let ttl_seconds = self.ttl_seconds;
        let released = Arc::new(AtomicBool::new(false));
        let lost_lease = Arc::new(AtomicBool::new(false));
        let lost_lease_worker = lost_lease.clone();
        let lost_detail = Arc::new(Mutex::new(None));
        let lost_detail_worker = lost_detail.clone();

        // Heartbeat wakes up at TTL/2 to renew (minimum 50ms interval to prevent busy loops)
        let interval_ms = if ttl_seconds == 0 {
            50
        } else {
            ((ttl_seconds * 1000) / 2).max(50)
        };

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut rx => {
                        // Drop guard signaled cancellation
                        break;
                    }
                    _ = tokio::time::sleep(std::time::Duration::from_millis(interval_ms)) => {
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs();
                        let payload = LockPayload {
                            owner: owner.clone(),
                            expires_at: now + ttl_seconds,
                            generation,
                        };
                        if let Ok(bytes) = serde_json::to_vec(&payload) {
                            // Fetch meta to do an atomic PutMode::Update if supported
                            match store.get(&path).await {
                                Ok(get_res) => {
                                    let meta = get_res.meta.clone();
                                    let current_bytes = match get_res.bytes().await {
                                        Ok(b) => b,
                                        Err(e) => {
                                            tracing::error!(
                                                "Lock heartbeat failed to read lock payload at {}: {}. Failing closed and marking lease lost.",
                                                path,
                                                e
                                            );
                                            *lost_detail_worker.lock() = Some(format!(
                                                "heartbeat could not read the lock payload: {}",
                                                e
                                            ));
                                            lost_lease_worker.store(true, Ordering::SeqCst);
                                            break;
                                        }
                                    };
                                    let current_payload: LockPayload =
                                        match serde_json::from_slice(&current_bytes) {
                                            Ok(p) => p,
                                            Err(e) => {
                                                tracing::error!(
                                                    "Lock heartbeat encountered malformed payload at {}: {}. Failing closed and marking lease lost.",
                                                    path,
                                                    e
                                                );
                                                *lost_detail_worker.lock() = Some(format!(
                                                    "heartbeat encountered a malformed lock payload: {}",
                                                    e
                                                ));
                                                lost_lease_worker.store(true, Ordering::SeqCst);
                                                break;
                                            }
                                        };
                                    if current_payload.owner != owner
                                        || current_payload.generation != generation
                                    {
                                        tracing::error!(
                                            "Lock heartbeat detected ownership/generation change! Current owner: '{}' (gen {}), our owner: '{}' (gen {}). Aborting heartbeat renewal.",
                                            current_payload.owner,
                                            current_payload.generation,
                                            owner,
                                            generation
                                        );
                                        *lost_detail_worker.lock() = Some(format!(
                                            "heartbeat observed current holder {}",
                                            describe_payload(&current_payload)
                                        ));
                                        lost_lease_worker.store(true, Ordering::SeqCst);
                                        break;
                                    }
                                    let update_opts = PutOptions {
                                        mode: PutMode::Update(UpdateVersion {
                                            e_tag: meta.e_tag,
                                            version: meta.version,
                                        }),
                                        ..Default::default()
                                    };
                                    match store.put_opts(&path, bytes.clone().into(), update_opts).await {
                                        Ok(_) => {}
                                        Err(object_store::Error::NotImplemented { .. })
                                        | Err(object_store::Error::NotSupported { .. }) => {
                                            if let Err(e) = store.put(&path, bytes.into()).await {
                                                tracing::warn!("Failed to renew lock heartbeat: {}", e);
                                                *lost_detail_worker.lock() = Some(format!(
                                                    "heartbeat renewal failed: {}",
                                                    e
                                                ));
                                                lost_lease_worker.store(true, Ordering::SeqCst);
                                                break;
                                            }
                                        }
                                        Err(e) => {
                                            tracing::warn!("Failed to renew lock heartbeat: {}", e);
                                            *lost_detail_worker.lock() = Some(format!(
                                                "heartbeat conditional renewal failed: {}",
                                                e
                                            ));
                                            lost_lease_worker.store(true, Ordering::SeqCst);
                                            break;
                                        }
                                    }
                                }
                                Err(e) => {
                                    tracing::warn!("Failed to get lock during heartbeat renewal: {}", e);
                                    *lost_detail_worker.lock() = Some(format!(
                                        "heartbeat could not read the lock: {}",
                                        e
                                    ));
                                    lost_lease_worker.store(true, Ordering::SeqCst);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        });

        LockGuard {
            store: self.store.clone(),
            path: self.path.clone(),
            owner: self.owner.clone(),
            generation,
            ttl_seconds,
            abort_tx: Some(tx),
            released,
            lost_lease,
            lost_detail,
        }
    }

    pub async fn acquire(&self) -> Result<LockGuard> {
        let max_retries = 100;
        for attempt in 0..max_retries {
            if let Some(guard) = self.try_acquire().await? {
                return Ok(guard);
            }
            let base_delay = 50 * (2u64.pow(attempt.min(6) as u32));
            let jitter = rand::random::<u64>() % base_delay;
            tokio::time::sleep(std::time::Duration::from_millis(base_delay + jitter)).await;
        }
        Err(anyhow::anyhow!(
            "Failed to acquire distributed lock after {} attempts",
            max_retries
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use std::sync::Arc;

    #[tokio::test]
    async fn test_lock_acquire_and_release() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("test.lock");

        {
            let lock = FileBasedLock::new(store.clone(), path.clone(), 30);
            let _guard = lock
                .try_acquire()
                .await
                .unwrap()
                .expect("Should acquire lock");

            assert!(
                FileBasedLock::new(store.clone(), path.clone(), 30)
                    .try_acquire()
                    .await
                    .unwrap()
                    .is_none(),
                "Second acquire should fail"
            );
        } // guard drops here

        // Give the spawned drop task a tiny bit of time to execute
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        assert!(
            FileBasedLock::new(store.clone(), path.clone(), 30)
                .try_acquire()
                .await
                .unwrap()
                .is_some(),
            "Should acquire after release"
        );
    }

    #[tokio::test]
    async fn test_lock_expiration_steal() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("test_expire.lock");

        // Lock with 0 TTL (expires immediately)
        let lock1 = FileBasedLock::new(store.clone(), path.clone(), 0).with_clock_skew(0);
        let _guard = lock1.try_acquire().await.unwrap().expect("Should acquire");

        // Even though we have a guard, the heartbeat sleeps for TTL/2 (0ms), so it tries to renew
        // but the expiration is immediate. We sleep past the TTL + clock_skew.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        let lock2 = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        assert!(
            lock2.try_acquire().await.unwrap().is_some(),
            "Should steal expired lock"
        );
    }

    #[tokio::test]
    async fn test_stale_release_does_not_delete_stolen_lock() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("stolen.lock");

        // 1. Process A acquires lock with 0 TTL (expires immediately)
        let lock_a = FileBasedLock::new(store.clone(), path.clone(), 0).with_clock_skew(0);
        let guard_a = lock_a.try_acquire().await.unwrap().expect("A acquires");

        // 2. Process B steals the expired lock
        let lock_b = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        let _guard_b = lock_b.try_acquire().await.unwrap().expect("B steals");

        // 3. Process A calls release on its stale guard
        guard_a.release().await;

        // 4. Assert that B's lock still exists and cannot be acquired by C
        let lock_c = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        assert!(
            lock_c.try_acquire().await.unwrap().is_none(),
            "C should not acquire because B still holds the lock"
        );

        // Verify the payload in storage still has B as owner
        let res = store.get(&path).await.unwrap();
        let bytes = res.bytes().await.unwrap();
        let payload: LockPayload = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload.owner, lock_b.owner);
    }

    #[tokio::test]
    async fn test_release_removes_lock_file_and_is_reacquirable() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("tombstone.lock");

        // 1. Process A acquires lock
        let lock_a = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        let guard_a = lock_a.try_acquire().await.unwrap().expect("A acquires");
        assert_eq!(guard_a.generation(), 1);

        // 2. Process A releases the lock; the marker transition plus delete
        // leaves no tombstone behind.
        guard_a.release().await;
        assert!(
            store.get(&path).await.is_err(),
            "released lock file should be deleted"
        );

        // 3. Process B acquires a fresh lock
        let lock_b = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        let guard_b = lock_b
            .try_acquire()
            .await
            .unwrap()
            .expect("B should acquire after release");
        assert_eq!(guard_b.owner(), &lock_b.owner);
        assert!(guard_b.verify_valid().await.is_ok());

        // 4. Process C cannot acquire while B holds it
        let lock_c = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        assert!(lock_c.try_acquire().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_stale_tombstone_is_claimed_and_cleaned_up() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("legacy_tombstone.lock");

        // Legacy released tombstone left by an older release.
        let legacy = LockPayload {
            owner: String::new(),
            expires_at: 0,
            generation: 7,
        };
        store
            .put(&path, serde_json::to_vec(&legacy).unwrap().into())
            .await
            .unwrap();

        let lock = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        let guard = lock
            .try_acquire()
            .await
            .unwrap()
            .expect("should claim expired tombstone");
        assert_eq!(guard.generation(), 8);
        guard.release().await;
        assert!(
            store.get(&path).await.is_err(),
            "released tombstone must be removed"
        );
    }

    #[tokio::test]
    async fn test_lock_guard_generation_fencing() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("fencing.lock");

        // 1. Worker A acquires with immediate expiry
        let lock_a = FileBasedLock::new(store.clone(), path.clone(), 0).with_clock_skew(0);
        let guard_a = lock_a.try_acquire().await.unwrap().expect("A acquires");
        assert_eq!(guard_a.generation(), 1);

        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // 2. Worker B steals the expired lock
        let lock_b = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        let guard_b = lock_b.try_acquire().await.unwrap().expect("B steals");
        assert_eq!(guard_b.generation(), 2);

        // 3. Worker A checks validity and gets fenced out
        let verify_res = guard_a.verify_valid().await;
        assert!(verify_res.is_err(), "Worker A must be fenced out");
        assert!(
            verify_res
                .unwrap_err()
                .to_string()
                .contains("Lease fencing violation")
        );

        // 4. Worker B is valid
        assert!(guard_b.verify_valid().await.is_ok());
    }

    #[tokio::test]
    async fn test_release_and_reacquire_cycles_clean_up_lock_file() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("fallback_cycles.lock");

        for _ in 0..3 {
            let lock = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
            let guard = lock.try_acquire().await.unwrap().expect("acquires");
            assert!(guard.verify_valid().await.is_ok());
            guard.release().await;
            assert!(
                store.get(&path).await.is_err(),
                "each release must leave no lock file behind"
            );
        }
    }

    #[tokio::test]
    async fn test_lease_lost_error_reports_current_holder_and_our_generation() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("diagnostics.lock");

        let lock = FileBasedLock::new(store.clone(), path.clone(), 30).with_clock_skew(0);
        let guard = lock.try_acquire().await.unwrap().expect("acquires");

        let thief = LockPayload {
            owner: "other-worker".to_string(),
            expires_at: 4_000_000_000,
            generation: 9,
        };
        store
            .put(&path, serde_json::to_vec(&thief).unwrap().into())
            .await
            .unwrap();

        let err = guard.verify_valid().await.unwrap_err().to_string();
        assert!(err.contains("Lease fencing violation"), "{err}");
        assert!(err.contains("other-worker"), "{err}");
        assert!(err.contains("4000000000000 ms"), "{err}");
        assert!(err.contains("generation 9"), "{err}");
        assert!(err.contains("generation 1"), "{err}");
    }

    #[tokio::test]
    async fn test_heartbeat_renewal_failure_marks_guard_invalid() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("heartbeat_fail.lock");

        // 1. Worker A acquires lock with 0 TTL (heartbeat will poll at 50ms)
        let lock_a = FileBasedLock::new(store.clone(), path.clone(), 0).with_clock_skew(0);
        let guard_a = lock_a.try_acquire().await.unwrap().expect("A acquires");
        assert!(guard_a.is_valid());

        // 2. Tamper with the lock payload by replacing owner with an external thief
        let thief_payload = LockPayload {
            owner: "thief".to_string(),
            expires_at: 9999999999,
            generation: 99,
        };
        let thief_bytes = serde_json::to_vec(&thief_payload).unwrap();
        store.put(&path, thief_bytes.into()).await.unwrap();

        // 3. Wait 120ms for heartbeat to detect ownership change and set lost_lease = true
        tokio::time::sleep(std::time::Duration::from_millis(120)).await;

        // 4. Assert that guard_a is now marked invalid and verify_valid fails
        assert!(
            !guard_a.is_valid(),
            "Guard must be invalid after heartbeat detects lease loss"
        );
        let verify_res = guard_a.verify_valid().await;
        let err = verify_res.unwrap_err().to_string();
        assert!(err.contains("Lease lost"), "{err}");
        assert!(err.contains("owner 'thief'"), "{err}");
        assert!(err.contains("expires_at 9999999999000 ms"), "{err}");
        assert!(err.contains("generation 99"), "{err}");
        assert!(err.contains("generation 1"), "{err}");

        // 5. Manifest fencing verifier also immediately rejects
        let verifier = guard_a.fencing_verifier();
        let verifier_res = verifier().await;
        assert!(verifier_res.is_err());
        let verr = verifier_res.unwrap_err().to_string();
        assert!(verr.contains("Lease lost"), "{verr}");
        assert!(verr.contains("owner 'thief'"), "{verr}");
    }

    #[tokio::test]
    async fn test_heartbeat_fails_closed_on_malformed_payload() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("heartbeat_malformed.lock");

        // 1. Worker A acquires lock with 0 TTL (heartbeat polls at 50ms interval)
        let lock_a = FileBasedLock::new(store.clone(), path.clone(), 0).with_clock_skew(0);
        let guard_a = lock_a.try_acquire().await.unwrap().expect("A acquires");
        assert!(guard_a.is_valid());

        // 2. Corrupt lock payload with invalid JSON bytes
        store
            .put(&path, (&b"not-valid-json-payload"[..]).into())
            .await
            .unwrap();

        // 3. Wait 120ms for heartbeat to attempt renewal, detect malformed JSON, and fail closed
        tokio::time::sleep(std::time::Duration::from_millis(120)).await;

        // 4. Guard must be marked invalid; verify_valid and fencing_verifier must fail
        assert!(
            !guard_a.is_valid(),
            "Guard must be invalid after heartbeat encounters malformed lock payload"
        );
        let verify_res = guard_a.verify_valid().await;
        assert!(verify_res.is_err());
        assert!(verify_res.unwrap_err().to_string().contains("Lease lost"));

        let verifier = guard_a.fencing_verifier();
        assert!(verifier().await.is_err());
    }
}
