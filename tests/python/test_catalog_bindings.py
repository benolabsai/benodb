# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""Python catalog binding tests that need no external service.

`memory` and `jdbc` (SQLite in-memory) are self-contained. Networked catalogs are
covered against a real server in `test_catalog_real_services.py` rather than an
embedded HTTP mock: a mock can drift from the catalog's actual protocol and then
happily pass while the client is wrong (or fail while it is right).
"""

import pyarrow as pa
import pytest

import benodb as bdb


def _schema() -> bdb.Schema:
    return bdb.Schema.from_arrow(
        pa.schema(
            [
                pa.field("id", pa.int32(), nullable=False),
                pa.field("label", pa.string(), nullable=False),
            ]
        )
    )


def test_memory_catalog_python_roundtrip(tmp_path):
    warehouse = f"file://{tmp_path}/wh"
    cat = bdb.create_catalog(
        "memory", {"uri": f"memory://py_test_{tmp_path.name}", "warehouse": warehouse}
    )
    assert isinstance(cat, bdb.PyMemoryCatalog)

    cat.create_namespace("analytics")
    assert cat.namespace_exists("analytics") is True
    assert cat.list_tables("analytics") == []

    cat.create_table("analytics", "events", _schema())
    assert cat.table_exists("analytics", "events") is True
    assert cat.list_tables("analytics") == ["events"]

    tbl = cat.load_table("analytics", "events")
    tbl.write(pa.table({"id": [1, 2, 3], "label": ["a", "b", "c"]}))
    tbl.commit()

    tbl2 = cat.load_table("analytics", "events")
    res = tbl2.sql("SELECT COUNT(*) AS cnt FROM t")
    assert res["cnt"].to_pylist() == [3]

    with pytest.raises(RuntimeError):
        cat.drop_namespace("analytics")

    cat.drop_table("analytics", "events")
    assert cat.table_exists("analytics", "events") is False
    cat.drop_namespace("analytics")
    assert cat.namespace_exists("analytics") is False


def test_catalog_load_table_returns_python_wrapper(tmp_path):
    pl = pytest.importorskip("polars")
    warehouse = f"file://{tmp_path}/wh"
    cat = bdb.create_catalog(
        "memory", {"uri": f"memory://py_wrap_{tmp_path.name}", "warehouse": warehouse}
    )
    cat.create_namespace("analytics")
    cat.create_table("analytics", "events", _schema())

    tbl = cat.load_table("analytics", "events")
    assert isinstance(tbl, bdb.Table)
    for attr in ("to_polars", "upsert", "primary_key", "vector_search", "graph_rag_search"):
        assert hasattr(tbl, attr)

    tbl.write(pa.table({"id": [1, 2, 3], "label": ["a", "b", "c"]}))
    tbl.commit()

    frame = cat.load_table("analytics", "events").to_polars(
        filter="id >= 2", columns=["id", "label"]
    )
    assert isinstance(frame, pl.DataFrame)
    assert frame.to_dict(as_series=False) == {"id": [2, 3], "label": ["b", "c"]}


def test_open_table_and_catalog_load_table_share_wrapper_surface(tmp_path):
    direct_uri = f"file://{tmp_path}/direct"
    bdb.Table.create(direct_uri, _schema())

    cat = bdb.create_catalog(
        "memory", {"uri": f"memory://py_surface_{tmp_path.name}", "warehouse": f"file://{tmp_path}/wh"}
    )
    cat.create_namespace("ns")
    cat.create_table("ns", "events", _schema())

    opened = bdb.open_table(direct_uri)
    loaded = cat.load_table("ns", "events")
    for handle in (opened, loaded):
        assert isinstance(handle, bdb.Table)
        for attr in ("to_polars", "upsert", "primary_key", "vector_search"):
            assert hasattr(handle, attr)


def test_jdbc_sqlite_catalog_python_roundtrip(tmp_path):
    warehouse = f"file://{tmp_path}/wh"
    cat = bdb.create_catalog(
        "jdbc",
        {
            "uri": "sqlite::memory:",
            "warehouse": warehouse,
            "catalog_name": "py_jdbc",
        },
    )

    cat.create_namespace("prod")
    assert cat.namespace_exists("prod") is True

    cat.create_table("prod", "metrics", _schema())
    assert cat.table_exists("prod", "metrics") is True
    assert cat.list_tables("prod") == ["metrics"]

    tbl = cat.load_table("prod", "metrics")
    tbl.write(pa.table({"id": [10, 20], "label": ["x", "y"]}))
    tbl.commit()

    tbl2 = cat.load_table("prod", "metrics")
    res = tbl2.sql("SELECT SUM(id) AS total FROM t")
    assert res["total"].to_pylist() == [30]

    cat.drop_table("prod", "metrics")
    assert cat.table_exists("prod", "metrics") is False
    cat.drop_namespace("prod")
    assert cat.namespace_exists("prod") is False
