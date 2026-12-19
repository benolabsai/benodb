// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `set_primary_key` propagates its error instead of swallowing it (#173).

use anyhow::Result;
use benodb::core::table::Table;
use tempfile::tempdir;

#[test]
fn set_primary_key_on_schemaless_path_returns_error() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().display());
    // Sync `Table::new` owns a runtime (the path the Python wrapper uses), and
    // it has no schema yet.
    let table = Table::new(uri)?;
    let err = table
        .set_primary_key(vec!["id".to_string()])
        .expect_err("setting a PK before a schema exists must error");
    assert!(
        err.to_string().contains("No schema found"),
        "unexpected error: {err}"
    );
    Ok(())
}
