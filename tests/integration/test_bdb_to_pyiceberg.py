"""
WS4: BenoDB -> PyIceberg interoperability.

Validates that a table written by BenoDB can be read by an *independent*
Iceberg implementation (PyIceberg), not just by BenoDB itself. This is the
reverse direction of `test_pyiceberg_compat.py` (which reads a PyIceberg table
with BenoDB).

Requires: pyiceberg + pyarrow (installed in the project `.venv`).

Run with:
    .venv/bin/python -m pytest tests/integration/test_bdb_to_pyiceberg.py -v
"""

import glob
import os
import tempfile

import pyarrow as pa
import pytest

import benodb as bdb

pyiceberg = pytest.importorskip("pyiceberg")
from pyiceberg.table import StaticTable  # noqa: E402


def _latest_metadata(table_path: str) -> str:
    mdir = os.path.join(table_path, "metadata")
    files = sorted(
        f for f in os.listdir(mdir) if f.endswith(".metadata.json")
    )
    assert files, f"no metadata JSON written under {mdir}"
    return os.path.join(mdir, files[-1])


def test_bdb_table_is_readable_by_pyiceberg():
    """BenoDB -> PyIceberg: schema + data must round-trip."""
    tmp = tempfile.mkdtemp(prefix="bdb_pyiceberg_")
    table_path = os.path.join(tmp, "t")
    uri = f"file://{table_path}"

    data = pa.table(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["alpha", "beta", "gamma", "delta", "epsilon"],
            "value": [1.5, 2.5, 3.5, 4.5, 5.5],
        }
    )
    bdb.Table.from_arrow(uri, data)

    metadata_path = _latest_metadata(table_path)

    # PyIceberg loads the table purely from the on-disk metadata/manifests.
    ice = StaticTable.from_metadata(metadata_path)
    arrow = ice.scan().to_arrow()

    assert arrow.num_rows == 5, f"expected 5 rows, got {arrow.num_rows}"
    assert arrow.schema.names == ["id", "name", "value"], arrow.schema
    assert arrow.column("id").to_pylist() == [1, 2, 3, 4, 5]
    assert arrow.column("name").to_pylist() == [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
    ]
    assert arrow.column("value").to_pylist() == [1.5, 2.5, 3.5, 4.5, 5.5]


def test_bdb_multi_commit_manifest_list_is_readable():
    """Multiple commits -> the manifest list must remain readable by PyIceberg."""
    tmp = tempfile.mkdtemp(prefix="bdb_pyiceberg_multi_")
    table_path = os.path.join(tmp, "t")
    uri = f"file://{table_path}"

    # Two separate commits (each adds a segment + a manifest list).
    bdb.Table.from_arrow(uri, pa.table({"id": [1, 2, 3]}))
    t = bdb.Table(uri)
    t.write(pa.table({"id": [4, 5, 6]}))
    t.commit()

    metadata_path = _latest_metadata(table_path)
    ice = StaticTable.from_metadata(metadata_path)
    arrow = ice.scan().to_arrow()
    ids = sorted(arrow.column("id").to_pylist())
    assert ids == [1, 2, 3, 4, 5, 6], f"ids mismatch: {ids}"


def test_bdb_vector_column_is_readable_by_pyiceberg():
    """Vector columns must be canonical Iceberg list<float> to parse/scan."""
    tmp = tempfile.mkdtemp(prefix="bdb_pyiceberg_vec_")
    table_path = os.path.join(tmp, "t")
    uri = f"file://{table_path}"
    data = pa.table(
        {
            "id": [1, 2],
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], type=pa.float32()),
                4,
            ),
        }
    )
    bdb.Table.from_arrow(uri, data)

    ice = StaticTable.from_metadata(_latest_metadata(table_path))
    assert str(ice.schema().find_field("vector").field_type) == "list<float>"
    arrow = ice.scan().to_arrow()
    assert arrow.num_rows == 2
    assert arrow.column("vector").to_pylist() == [
        [0.0, 1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0, 7.0],
    ]


if __name__ == "__main__":
    test_bdb_table_is_readable_by_pyiceberg()
    test_bdb_multi_commit_manifest_list_is_readable()
    test_bdb_vector_column_is_readable_by_pyiceberg()
    print("=== BenoDB -> PyIceberg interop OK ===")
