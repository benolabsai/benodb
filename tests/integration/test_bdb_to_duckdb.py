"""BenoDB -> DuckDB interoperability.

Validates that a table written by BenoDB, including FixedSizeList (vector)
columns, is readable by DuckDB through the standard Iceberg metadata and the
Parquet data files.

Requires: duckdb (the `iceberg` extension is loaded at test time; on a fresh
machine DuckDB downloads it once).

Run with:
    python -m pytest tests/integration/test_bdb_to_duckdb.py -v
"""

import os

import numpy as np
import pyarrow as pa
import pytest

import benodb as bdb

duckdb = pytest.importorskip("duckdb")


def _latest_metadata(table_path: str) -> str:
    mdir = os.path.join(table_path, "metadata")
    files = sorted(f for f in os.listdir(mdir) if f.endswith(".metadata.json"))
    assert files, f"no metadata JSON written under {mdir}"
    return os.path.join(mdir, files[-1])


def _connect():
    con = duckdb.connect()
    try:
        con.execute("LOAD iceberg")
    except duckdb.Error:
        con.execute("INSTALL iceberg")
        con.execute("LOAD iceberg")
    return con


def _write_table(tmp_path: str):
    table_path = os.path.join(tmp_path, "t")
    vectors = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    data = pa.table(
        {
            "id": pa.array([1, 2, 3, 4, 5], pa.int64()),
            "name": pa.array(["alpha", "beta", "gamma", "delta", "epsilon"]),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(vectors.reshape(-1)), 4
            ),
        }
    )
    t = bdb.Table(table_path)
    t.write_arrow(data)
    t.commit()
    t.wait_for_background_tasks()
    return table_path, vectors


def test_bdb_table_with_vectors_is_readable_by_duckdb(tmp_path):
    """DuckDB iceberg_scan reads BenoDB rows including the vector column."""
    table_path, vectors = _write_table(str(tmp_path))
    meta = _latest_metadata(table_path)

    con = _connect()
    rows = con.execute(
        f"SELECT id, name, vector FROM iceberg_scan('{meta}') ORDER BY id"
    ).fetchall()

    assert [r[0] for r in rows] == [1, 2, 3, 4, 5]
    assert [r[1] for r in rows] == ["alpha", "beta", "gamma", "delta", "epsilon"]
    assert rows[0][2] == pytest.approx(vectors[0].tolist())
    assert rows[4][2] == pytest.approx(vectors[4].tolist())


def test_bdb_metadata_has_no_non_iceberg_vector_type(tmp_path):
    """Vector columns serialize as canonical Iceberg list<float>, not a custom string."""
    table_path, _ = _write_table(str(tmp_path))
    with open(_latest_metadata(table_path), encoding="utf-8") as f:
        metadata = f.read()
    assert "fixedsizelist" not in metadata
    assert "benodb-fixed-size" in metadata


def test_bdb_data_files_are_readable_as_plain_parquet_by_duckdb(tmp_path):
    """The Parquet payload is standard and readable without the Iceberg layer."""
    table_path, vectors = _write_table(str(tmp_path))
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT id, vector FROM read_parquet('{table_path}/seg_*.parquet') ORDER BY id"
    ).fetchall()
    assert len(rows) == 5
    assert rows[0][1] == pytest.approx(vectors[0].tolist())
