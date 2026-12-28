"""Tests for zero-copy merge_arrow, merge_polars, and upsert dispatch (v0.21.0)."""
import pyarrow as pa
import pytest

import benodb as bdb


def _rows_by_id(table):
    out = table.to_arrow().to_pydict()
    return dict(zip(out["id"], out["val"]))


def test_merge_arrow_and_upsert_pa_table(tmp_path):
    uri = str(tmp_path / "tbl_arrow")
    initial = pa.table({"id": pa.array([1, 2], type=pa.int64()), "val": ["a", "b"]})
    tbl = bdb.Table.from_arrow(uri, initial)
    tbl.commit()

    delta = pa.table({"id": pa.array([2, 3], type=pa.int64()), "val": ["b2", "c"]})
    tbl.merge_arrow(delta, "id", bdb.PyMergeMode.MergeOnRead)
    tbl.commit()
    assert _rows_by_id(tbl) == {1: "a", 2: "b2", 3: "c"}

    delta2 = pa.table({"id": pa.array([1, 4], type=pa.int64()), "val": ["a2", "d"]})
    tbl.upsert(delta2, "id", mode="merge_on_read")
    tbl.commit()
    assert _rows_by_id(tbl) == {1: "a2", 2: "b2", 3: "c", 4: "d"}


def test_merge_polars_and_upsert_pl_df(tmp_path):
    pl = pytest.importorskip("polars")
    uri = str(tmp_path / "tbl_polars")
    initial = pl.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    tbl = bdb.Table.from_polars(uri, initial)
    tbl.commit()

    delta = pl.DataFrame({"id": [2, 3], "val": ["b_pl", "c_pl"]})
    tbl.merge_polars(delta, "id", bdb.PyMergeMode.MergeOnRead)
    tbl.commit()
    assert _rows_by_id(tbl) == {1: "a", 2: "b_pl", 3: "c_pl"}

    delta2 = pl.DataFrame({"id": [3, 4], "val": ["c2", "d2"]})
    tbl.upsert(delta2, "id", mode="merge_on_read")
    tbl.commit()
    assert _rows_by_id(tbl) == {1: "a", 2: "b_pl", 3: "c2", 4: "d2"}
