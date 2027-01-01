"""Regression tests for SIGKILL crash recovery and pre-commit SQL queries.

Covers every major Arrow column family, including variable-length ``List<T>``
vectors and ``Struct<...>`` columns whose Iceberg ``iceberg.id`` child-field
metadata must survive Arrow IPC WAL replay and align with Parquet data files
before ``commit()`` is called.
"""

import os
import shutil
import subprocess
import sys
import tempfile

import benodb as bdb
import pytest


CASES = [
    (
        "scalar",
        'lambda a, b: pa.table({"id": list(range(a, b)), "s": [f"v{i}" for i in range(a, b)]})',
        False,
    ),
    (
        "bool_f64_ts",
        'lambda a, b: pa.table({"id": list(range(a, b)), "b": [i % 2 == 0 for i in range(a, b)], "f": [float(i) * 0.5 for i in range(a, b)], "ts": pa.array([1700000000000000 + i for i in range(a, b)], type=pa.timestamp("us"))})',
        False,
    ),
    (
        "fsl_vec_no_idx",
        'lambda a, b: pa.table({"id": list(range(a, b)), "embedding": pa.array([[float(i), 1.0, 2.0, 3.0] for i in range(a, b)], type=pa.list_(pa.float32(), 4))})',
        False,
    ),
    (
        "fsl_vec_hnsw",
        'lambda a, b: pa.table({"id": list(range(a, b)), "embedding": pa.array([[float(i), 1.0, 2.0, 3.0] for i in range(a, b)], type=pa.list_(pa.float32(), 4))})',
        True,
    ),
    (
        "var_list_f32_vec",
        'lambda a, b: pa.table({"id": list(range(a, b)), "embedding": pa.array([[float(i), 1.0, 2.0, 3.0] for i in range(a, b)], type=pa.list_(pa.float32()))})',
        False,
    ),
    (
        "var_list_i64",
        'lambda a, b: pa.table({"id": list(range(a, b)), "v": pa.array([[i, i + 1] for i in range(a, b)], type=pa.list_(pa.int64()))})',
        False,
    ),
    (
        "var_list_utf8",
        'lambda a, b: pa.table({"id": list(range(a, b)), "v": pa.array([[f"a{i}", f"b{i}"] for i in range(a, b)], type=pa.list_(pa.utf8()))})',
        False,
    ),
    (
        "struct",
        'lambda a, b: pa.table({"id": list(range(a, b)), "v": pa.array([{"x": i, "y": f"s{i}"} for i in range(a, b)], type=pa.struct([("x", pa.int64()), ("y", pa.utf8())]))})',
        False,
    ),
    (
        "map",
        'lambda a, b: pa.table({"id": list(range(a, b)), "v": pa.array([[("k", i)] for i in range(a, b)], type=pa.map_(pa.utf8(), pa.int64()))})',
        False,
    ),
]


@pytest.mark.parametrize("name,expr,add_hnsw", CASES, ids=[c[0] for c in CASES])
def test_sigkill_reopen_queries_before_commit(name, expr, add_hnsw):
    tmp = tempfile.mkdtemp(prefix=f"bdb_crash_{name}_")
    try:
        writer_code = f"""
import os, signal, pyarrow as pa, benodb as bdb
t = bdb.Table("file://{tmp}/tbl")
t.write(({expr})(0, 20))
t.commit()
if {add_hnsw}:
    t.add_index("embedding", "hnsw")
    t.commit()
t.write(({expr})(20, 30))
print("WRITTEN_UNCOMMITTED", flush=True)
os.kill(os.getpid(), signal.SIGKILL)
"""
        proc = subprocess.run(
            [sys.executable, "-c", writer_code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert "WRITTEN_UNCOMMITTED" in proc.stdout, (
            f"writer failed before kill: rc={proc.returncode} stderr={proc.stderr}"
        )
        assert proc.returncode != 0

        # Reopen and query BEFORE calling commit().
        t = bdb.Table(f"file://{tmp}/tbl")
        assert t.read().num_rows == 30
        assert t.sql("SELECT COUNT(*) AS c FROM t").column(0)[0].as_py() == 30
        assert t.sql("SELECT * FROM t LIMIT 5").num_rows == 5
        assert (
            t.sql("SELECT COUNT(*) AS c FROM t WHERE id >= 20").column(0)[0].as_py()
            == 10
        )

        # Committing after recovery must not duplicate or drop rows.
        t.commit()
        assert t.read().num_rows == 30
        assert t.sql("SELECT COUNT(*) AS c FROM t").column(0)[0].as_py() == 30
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
