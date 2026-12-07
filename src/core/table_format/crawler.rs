// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Incremental-on-staleness polling primitives for external table logs
//! (Delta `_delta_log` today, Hudi timeline instants next).
//!
//! This crate exposes the *manual* poll call only: one small `HEAD` for
//! `_delta_log/{last_seen+1:020}.json`, never a bucket listing, plus the
//! import-and-index step that runs when the poll hits. Automatic polling
//! (the loop, scheduling, and refresh wiring) lives in the benodb-enterprise
//! repo; [`backoff_interval`] is provided here so the enterprise scheduler
//! and this crate agree on the exact backoff-with-jitter contract.

use anyhow::Result;
use object_store::{ObjectStore, ObjectStoreExt as _};
use rand::Rng;
use std::sync::Arc;
use std::time::Duration;

use crate::core::table_format::DeltaFormat;

/// Tuning for an upstream-log poll schedule. The enterprise poller owns the
/// loop; this crate only defines the interval arithmetic.
#[derive(Debug, Clone)]
pub struct CrawlerConfig {
    /// Base interval between polls after a miss-free cycle.
    pub poll_interval: Duration,
    /// Upper bound on the backoff interval.
    pub max_interval: Duration,
    /// Fraction of the interval added as random jitter (0.0 - 1.0). Jitter
    /// keeps a fleet of pollers from synchronizing on the same upstream.
    pub jitter_fraction: f64,
}

impl Default for CrawlerConfig {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_secs(5),
            max_interval: Duration::from_secs(300),
            jitter_fraction: 0.2,
        }
    }
}

/// Adaptive backoff with jitter: doubles per consecutive miss, capped at
/// `max`, with `jitter_fraction` of the interval added as randomness.
pub fn backoff_interval(config: &CrawlerConfig, misses: u32, rng: &mut impl Rng) -> Duration {
    let doubling = 2u64.saturating_pow(misses.min(16));
    let base = config
        .poll_interval
        .saturating_mul(doubling as u32)
        .min(config.max_interval);
    let jitter = if config.jitter_fraction > 0.0 {
        let fraction = config.jitter_fraction.clamp(0.0, 1.0);
        base.mul_f64(rng.r#gen::<f64>() * fraction)
    } else {
        Duration::ZERO
    };
    base.saturating_add(jitter)
}

/// Outcome of one poll of the upstream log.
#[derive(Debug, PartialEq)]
pub enum PollOutcome {
    /// No commit at `last_seen + 1`; the caller backs off.
    Quiet,
    /// New commits were found and imported up to this version.
    Imported(u64),
}

/// One poll: a single `HEAD` for the next expected commit, then — on a
/// hit — direct GETs of the new commit files replayed on top of
/// `base_entries`. Never lists the bucket: the steady-state cost is one
/// small request per poll, and a hit costs one small GET per new commit.
///
/// `base_entries` is the overlay's current file set; previously imported
/// files the new commits do not mention are preserved.
pub async fn poll_upstream(
    format: &DeltaFormat,
    store: &Arc<dyn ObjectStore>,
    last_seen: u64,
    base_entries: Vec<crate::core::manifest::ManifestEntry>,
) -> Result<Option<(u64, Vec<crate::core::manifest::ManifestEntry>)>> {
    let next = last_seen + 1;
    let path = object_store::path::Path::from(format!("_delta_log/{:020}.json", next));
    match store.head(&path).await {
        Ok(_) => {}
        Err(object_store::Error::NotFound { .. }) => return Ok(None),
        Err(e) => return Err(e.into()),
    }

    let (version, entries) = format
        .replay_commits_after(store, last_seen, base_entries)
        .await?;
    Ok(Some((version, entries)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> CrawlerConfig {
        CrawlerConfig {
            poll_interval: Duration::from_secs(1),
            max_interval: Duration::from_secs(60),
            jitter_fraction: 0.0,
        }
    }

    /// Backoff doubles per consecutive miss and is capped at `max_interval`.
    #[test]
    fn backoff_doubles_and_caps() {
        let cfg = config();
        let mut rng = rand::thread_rng();
        assert_eq!(backoff_interval(&cfg, 0, &mut rng), Duration::from_secs(1));
        assert_eq!(backoff_interval(&cfg, 1, &mut rng), Duration::from_secs(2));
        assert_eq!(backoff_interval(&cfg, 2, &mut rng), Duration::from_secs(4));
        // Beyond the cap the interval stays at `max_interval`.
        assert_eq!(
            backoff_interval(&cfg, 30, &mut rng),
            Duration::from_secs(60)
        );
    }

    /// Jitter adds a random fraction of the base interval, never negative
    /// and never below the unjittered interval.
    #[test]
    fn backoff_jitter_stays_within_bounds() {
        let cfg = CrawlerConfig {
            poll_interval: Duration::from_secs(10),
            max_interval: Duration::from_secs(1000),
            jitter_fraction: 0.5,
        };
        let mut rng = rand::thread_rng();
        for _ in 0..100 {
            let interval = backoff_interval(&cfg, 0, &mut rng);
            assert!(
                interval >= Duration::from_secs(10) && interval < Duration::from_secs(15),
                "jittered interval {interval:?} out of [10s, 15s)"
            );
        }
    }

    /// A miss resets nothing and a hit resets the miss counter: the sequence
    /// miss, miss, hit, miss produces 1s, 2s, 1s, 2s.
    #[test]
    fn backoff_resets_on_hit() {
        let cfg = config();
        let mut rng = rand::thread_rng();
        let mut misses = 0u32;
        assert_eq!(
            backoff_interval(&cfg, misses, &mut rng),
            Duration::from_secs(1)
        );
        misses += 1;
        assert_eq!(
            backoff_interval(&cfg, misses, &mut rng),
            Duration::from_secs(2)
        );
        // Hit: the caller resets `misses` to 0.
        misses = 0;
        assert_eq!(
            backoff_interval(&cfg, misses, &mut rng),
            Duration::from_secs(1)
        );
        misses += 1;
        assert_eq!(
            backoff_interval(&cfg, misses, &mut rng),
            Duration::from_secs(2)
        );
    }
}
