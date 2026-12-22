// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! SQL snapshot time-travel (#153): `FROM t AS OF <version>` and
//! `FROM t AT SNAPSHOT <version>` read a pinned manifest version without
//! moving the table head.

use std::sync::Arc;

use anyhow::Result;
use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use benodb::core::sql::session::BenoDbSession;
use benodb::core::table::Table;
use tempfile::tempdir;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Utf8, false),
    ]))
}

fn batch(rows: &[(i64, &str)]) -> Result<RecordBatch> {
    let ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    let vals: Vec<&str> = rows.iter().map(|(_, v)| *v).collect();
    Ok(RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(vals)),
        ],
    )?)
}

fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    let mut out = Vec::new();
    for b in batches {
        let col = b
            .column_by_name("id")
            .expect("id column")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64 id");
        out.extend(col.values().iter().copied());
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_as_of_and_at_snapshot_read_old_versions() -> Result<()> {
    let dir = tempdir()?;
    let uri = format!("file://{}", dir.path().to_str().unwrap());
    let table = Table::create_async(uri, schema()).await?;

    table
        .write_async(vec![batch(&[(1, "a"), (2, "b")])?])
        .await?;
    table.commit_async().await?;
    let v1 = table.snapshot_version().await?;

    table.write_async(vec![batch(&[(3, "c")])?]).await?;
    table.commit_async().await?;
    let v2 = table.snapshot_version().await?;
    assert!(v2 > v1);

    let session = BenoDbSession::new(None);
    session.register_table("t", Arc::new(table.clone()))?;

    let (head, _) = session.sql("SELECT id FROM t ORDER BY id").await?;
    assert_eq!(ids(&head), vec![1, 2, 3], "head reads every committed row");

    let (asof, _) = session
        .sql(&format!("SELECT id FROM t AS OF {v1} ORDER BY id"))
        .await?;
    assert_eq!(ids(&asof), vec![1, 2], "AS OF reads the earlier snapshot");

    let (at, _) = session
        .sql(&format!("SELECT id FROM t AT SNAPSHOT {v1} ORDER BY id"))
        .await?;
    assert_eq!(ids(&at), vec![1, 2], "AT SNAPSHOT is equivalent");

    // Alias after the clause and a self-join mixing pinned + head table.
    let (joined, _) = session
        .sql(&format!(
            "SELECT a.id FROM t AS OF {v1} AS a JOIN t ON a.id = t.id ORDER BY a.id"
        ))
        .await?;
    assert_eq!(ids(&joined), vec![1, 2]);

    // The pinned reads did not move the head.
    let (head2, _) = session.sql("SELECT id FROM t ORDER BY id").await?;
    assert_eq!(ids(&head2), vec![1, 2, 3]);

    // AS OF the current version matches the head.
    let (latest, _) = session
        .sql(&format!("SELECT id FROM t AS OF {v2} ORDER BY id"))
        .await?;
    assert_eq!(ids(&latest), vec![1, 2, 3]);

    // `get_schema` handles the clause too (planning only, no execution).
    let gs = session
        .get_schema(&format!("SELECT id FROM t AS OF {v1}"))
        .await?;
    assert_eq!(gs.fields().len(), 1);

    // Unknown table / unknown snapshot version fail loudly.
    assert!(session.sql("SELECT * FROM nope AS OF 1").await.is_err());
    assert!(
        session
            .sql(&format!("SELECT * FROM t AS OF {}", v2 + 1000))
            .await
            .is_err()
    );

    Ok(())
}
