// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Cross-table atomic commit groups (#156).
//!
//! BenoDB's optimistic concurrency control is per table: each table's manifest
//! commit advances that table's head independently. A pipeline that writes a
//! coordinated write-set across several tables (dimension + facts + edges)
//! therefore used to leave readers able to observe a partially committed set.
//!
//! A **commit group** seals the write-set with one coordination point:
//!
//! 1. every member's staged manifest entries are committed on its own table
//!    (single-table OCC, PK validation, dedupe, publish — unchanged);
//! 2. after all members committed, a group record
//!    `{group_root}/_commit_groups/<group_id>.json` pins each member's manifest
//!    version, and the pointer `{group_root}/_commit_groups/LATEST.json` is
//!    replaced with a single atomic PUT.
//!
//! **Read contract.** A reader that needs an all-or-nothing view resolves the
//! latest group record ([`load_latest_commit_group`]) and pins every member to
//! the recorded `version` (`Table::at_version`, or SQL `FROM t AS OF <v>` /
//! `AT SNAPSHOT <v>`). Because the pointer is only replaced after every member
//! committed, such a reader never observes a partial write-set: it reads the
//! previous group's versions until the new group is sealed. Ordinary readers
//! that just read each table's head keep the usual per-table snapshot
//! isolation.
//!
//! If a member commit fails the group is not sealed (`LATEST.json` is left
//! untouched), so group readers stay on the previous group; members that did
//! commit stay at their new versions and a retry with the same entries is
//! idempotent (the staged commit path skips already-registered paths).

use anyhow::{Context, Result};
use object_store::ObjectStoreExt as _;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::Table;

const LATEST_KEY: &str = "_commit_groups/LATEST.json";

/// One member of a [`CommitGroupRecord`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CommitGroupMember {
    /// Table root URI (as the member handle reports it).
    pub table_uri: String,
    /// Manifest version (snapshot) the group pinned this member to.
    pub version: u64,
    /// Rows committed by this group call for this member.
    pub row_count: i64,
    /// Manifest entries committed for this member.
    pub entry_count: usize,
}

/// A finalized multi-table commit group: every member's manifest version at
/// the moment the group was sealed (#156).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CommitGroupRecord {
    pub group_id: String,
    /// Wall-clock creation time (milliseconds since the Unix epoch).
    pub created_ms: i64,
    pub members: Vec<CommitGroupMember>,
}

fn group_key(group_id: &str) -> object_store::path::Path {
    object_store::path::Path::from(format!("_commit_groups/{group_id}.json"))
}

/// Commit the staged manifest entries of several tables as one commit group
/// (#156) and seal it.
///
/// `members` pairs each member table with the manifest entries to add (the
/// output of `stage_data_files_async` or `register_parquet_files_async`). Each
/// member commits on its own table (single-table OCC, PK validation, dedupe,
/// publish); after all members committed the group record pins every member's
/// manifest version and `group_root/_commit_groups/LATEST.json` is replaced
/// atomically. See the module documentation for the read contract.
///
/// Returns the sealed [`CommitGroupRecord`].
pub async fn commit_group(
    group_root: &str,
    members: &[(Arc<Table>, Vec<crate::core::manifest::ManifestEntry>)],
) -> Result<CommitGroupRecord> {
    if members.is_empty() {
        anyhow::bail!("commit_group: at least one member table is required");
    }
    if group_root.trim().is_empty() {
        anyhow::bail!("commit_group: group_root must not be empty");
    }
    let mut seen = std::collections::HashSet::new();
    for (table, _) in members {
        if !seen.insert(table.uri.clone()) {
            anyhow::bail!("commit_group: table '{}' appears more than once", table.uri);
        }
    }

    // Phase 1: each member commits its staged entries on its own table.
    let mut records: Vec<CommitGroupMember> = Vec::with_capacity(members.len());
    for (table, entries) in members {
        let row_count: i64 = entries.iter().map(|e| e.record_count).sum();
        let entry_count = entries.len();
        table.commit_staged_entries_async(entries.clone()).await?;
        let version = table.snapshot_version().await?;
        records.push(CommitGroupMember {
            table_uri: table.uri.clone(),
            version,
            row_count,
            entry_count,
        });
    }

    // Phase 2: seal the group — record first, then the atomic LATEST pointer.
    let now_ms = chrono::Utc::now().timestamp_millis();
    let group_id = uuid::Uuid::new_v4().to_string();
    let record = CommitGroupRecord {
        group_id: group_id.clone(),
        created_ms: now_ms,
        members: records,
    };
    let store = crate::core::storage::create_object_store(group_root)?;
    store
        .put(&group_key(&group_id), serde_json::to_vec(&record)?.into())
        .await
        .with_context(|| format!("commit_group: writing the group record under '{group_root}'"))?;
    let pointer = serde_json::json!({"group_id": group_id, "created_ms": now_ms});
    let pointer_bytes: bytes::Bytes = serde_json::to_vec(&pointer)?.into();
    let latest_path = object_store::path::Path::from(LATEST_KEY);
    // Use conditional PUT so two concurrent commit_group calls cannot silently
    // clobber each other's LATEST.json pointer; fall back to unconditional PUT
    // only on stores that do not support conditional writes (e.g. local FS).
    let mode = match store.head(&latest_path).await {
        Ok(meta) => object_store::PutMode::Update(object_store::UpdateVersion {
            e_tag: meta.e_tag,
            version: meta.version,
        }),
        Err(object_store::Error::NotFound { .. }) => object_store::PutMode::Create,
        Err(e) => {
            return Err(e).with_context(|| {
                format!("commit_group: checking LATEST pointer under '{group_root}'")
            });
        }
    };
    let opts = object_store::PutOptions {
        mode,
        ..Default::default()
    };
    match store
        .put_opts(&latest_path, pointer_bytes.clone().into(), opts)
        .await
    {
        Ok(_) => {}
        Err(object_store::Error::NotImplemented { .. })
        | Err(object_store::Error::NotSupported { .. }) => {
            store
                .put(&latest_path, pointer_bytes.into())
                .await
                .with_context(|| {
                    format!("commit_group: updating LATEST pointer under '{group_root}'")
                })?;
        }
        Err(object_store::Error::AlreadyExists { .. })
        | Err(object_store::Error::Precondition { .. }) => {
            anyhow::bail!(
                "commit_group: concurrent update to LATEST pointer under '{group_root}'; retry"
            );
        }
        Err(e) => {
            return Err(e).with_context(|| {
                format!("commit_group: updating LATEST pointer under '{group_root}'")
            });
        }
    }
    tracing::info!(
        group_id = %group_id,
        members = record.members.len(),
        "commit_group: sealed"
    );
    Ok(record)
}

/// Load the latest finalized commit group from `group_root` (#156).
pub async fn load_latest_commit_group(group_root: &str) -> Result<CommitGroupRecord> {
    let store = crate::core::storage::create_object_store(group_root)?;
    let bytes = store
        .get(&object_store::path::Path::from(LATEST_KEY))
        .await
        .with_context(|| format!("commit_group: no LATEST pointer under '{group_root}'"))?
        .bytes()
        .await?;
    let pointer: serde_json::Value = serde_json::from_slice(&bytes)?;
    let group_id = pointer
        .get("group_id")
        .and_then(|g| g.as_str())
        .context("commit_group: LATEST pointer has no group_id")?;
    load_commit_group(group_root, group_id).await
}

/// Load one commit group record by id (#156).
pub async fn load_commit_group(group_root: &str, group_id: &str) -> Result<CommitGroupRecord> {
    let store = crate::core::storage::create_object_store(group_root)?;
    let bytes = store
        .get(&group_key(group_id))
        .await
        .with_context(|| {
            format!("commit_group: group '{group_id}' not found under '{group_root}'")
        })?
        .bytes()
        .await?;
    Ok(serde_json::from_slice(&bytes)?)
}
