// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! SQL snapshot time-travel: `AS OF <version>` / `AT SNAPSHOT <version>` — issue #153.
//!
//! `SELECT ... FROM t AS OF 12345` and `SELECT ... FROM t AT SNAPSHOT 12345`
//! read the table pinned at manifest version 12345 without moving the table
//! head. The table reference is rewritten to a synthetic name backed by a
//! pinned [`Table`](crate::core::table::Table) handle registered on the
//! session; batch and streaming queries share this path (`sql_to_df`).

use anyhow::{Context, Result};
use regex::Regex;
use std::sync::{Arc, OnceLock};

use super::session::BenoDbSession;
use super::BenoDbTableProvider;

/// `<ident>[.<ident>] AS OF <digits>` or `... AT SNAPSHOT <digits>`.
fn time_travel_re() -> Result<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)\s+(?:AS\s+OF|AT\s+SNAPSHOT)\s+(\d+)\b",
        )
        .ok()
    })
    .as_ref()
    .ok_or_else(|| anyhow::anyhow!("time-travel regex failed to compile"))
}

/// Rewrite every `t AS OF <v>` / `t AT SNAPSHOT <v>` table reference in `sql`
/// to a synthetic pinned-table name and register that provider on `session`.
///
/// `sql` must already be comment-stripped. Returns the rewritten SQL (or the
/// input unchanged when it has no time-travel clause).
pub async fn rewrite_sql(session: &BenoDbSession, sql: &str) -> Result<String> {
    let re = time_travel_re()?;
    if !re.is_match(sql) {
        return Ok(sql.to_string());
    }
    let mut out = String::with_capacity(sql.len() + 32);
    let mut last = 0usize;
    for caps in re.captures_iter(sql) {
        let (Some(whole), Some(table_name), Some(version_raw)) =
            (caps.get(0), caps.get(1), caps.get(2))
        else {
            continue;
        };
        let table_name = table_name.as_str();
        let version: u64 = version_raw
            .as_str()
            .parse()
            .context("AS OF: invalid snapshot version")?;
        out.push_str(&sql[last..whole.start()]);
        out.push_str(&pinned_table_name(session, table_name, version).await?);
        last = whole.end();
    }
    out.push_str(&sql[last..]);
    Ok(out)
}

/// Name of the pinned synthetic table for `table_name` at `version`,
/// registering the provider the first time it is used.
async fn pinned_table_name(
    session: &BenoDbSession,
    table_name: &str,
    version: u64,
) -> Result<String> {
    let normalized: String = table_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let synthetic = format!("__benodb_asof_{normalized}_{version}");
    let ctx = session.get_ctx();
    if ctx
        .table_provider(datafusion::common::TableReference::bare(synthetic.clone()))
        .await
        .is_ok()
    {
        return Ok(synthetic);
    }
    let table = session
        .resolve_table(table_name)
        .await
        .with_context(|| format!("AS OF: cannot resolve table '{table_name}'"))?;
    let pinned = table
        .at_version_owned(version)
        .await
        .with_context(|| format!("AS OF: cannot pin table '{table_name}' at snapshot {version}"))?;
    ctx.register_table(
        synthetic.clone(),
        Arc::new(BenoDbTableProvider::new(Arc::new(pinned))),
    )?;
    Ok(synthetic)
}
