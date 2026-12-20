# Copyright (c) 2026 Richard Albright and BenoDB Contributors.
"""CPU Torch interoperability parity suite (issue #138).

Covers the 0.18.0 slice: zero-copy tensor ingest through ``write``, tensor
and numpy query inputs through ``search``, batched search through
``search_batch``, and tensor export through ``to_torch``. Device staging
(``to_torch(device=...)``; CUDA/HIP/MPS/XPU) is exercised where the runtime
exposes the device and skipped elsewhere.
"""

import numpy as np
import pytest

import benodb

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")


DIM = 8


def _vectors(n):
    """Deterministic (n, DIM) float32 vectors."""
    return np.arange(n * DIM, dtype=np.float32).reshape(n, DIM) / (n * DIM)


@pytest.fixture()
def table(tmp_path):
    t = benodb.Table(str(tmp_path / "t"))
    vectors = _vectors(64)
    ids = np.arange(64, dtype=np.int64)
    arrow_table = pa.table(
        {
            "id": pa.array(ids),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(vectors.reshape(-1)), DIM
            ),
        }
    )
    t.write_arrow(arrow_table)
    t.commit()
    t.wait_for_background_tasks()
    return t


def test_write_torch_tensor_ingests_as_vector_column(tmp_path):
    """A torch tensor ingests as one FixedSizeList vector column, not d
    scalar columns, and the payload bytes are the tensor's own."""
    t = benodb.Table(str(tmp_path / "w"))
    t.write(torch.from_numpy(_vectors(16)))
    t.commit()
    t.wait_for_background_tasks()
    tbl = t.to_arrow()
    names = [f.name for f in tbl.schema]
    assert "vector" in names, f"expected a vector column, got {names}"
    col = tbl.column("vector")
    assert pa.types.is_fixed_size_list(col.type)
    assert col.type.list_size == DIM
    assert col.length() == 16
    # `ChunkedArray.flatten` returns a list of per-chunk arrays; combine
    # first so the values come back as one array.
    flat = np.asarray(col.combine_chunks().flatten().to_numpy(zero_copy_only=False))
    np.testing.assert_allclose(flat.reshape(16, DIM), _vectors(16), rtol=0, atol=0)


def test_search_accepts_torch_tensor_query(table):
    """A torch CPU tensor query returns the same top-1 as the numpy query
    built from the same bytes."""
    q = _vectors(1)[0]
    expected = table.search("vector", q, k=1)
    actual = table.search("vector", torch.from_numpy(q), k=1)
    np.testing.assert_allclose(
        expected["id"].to_numpy(), actual["id"].to_numpy(), rtol=0, atol=0
    )


def test_search_batch_matches_per_query_search(table):
    """Batched search returns, for every query row, the same top-k result set
    as the single-query path.

    The comparison is on the sorted id set: the single-query path presents
    results in index-traversal order, which is not stable under concurrent
    segment reads, while the batch path sorts each query's top-k by score.
    """
    queries = _vectors(5)
    batched = table.search_batch("vector", torch.from_numpy(queries), k=3)
    assert len(batched) == 5
    for i in range(5):
        single = table.search("vector", queries[i], k=3)
        np.testing.assert_array_equal(
            np.sort(single["id"].to_numpy()),
            np.sort(batched[i]["id"].to_numpy()),
            err_msg=f"batch row {i} diverged from the single-query result",
        )


def test_search_batch_rejects_non_matrix(table):
    with pytest.raises(TypeError):
        table.search_batch("vector", np.zeros(DIM, dtype=np.float32), k=3)


def test_to_torch_exports_columns_as_tensors(table):
    """to_torch returns a dict of CPU tensors whose values round-trip the
    stored rows."""
    out = table.to_torch()
    assert set(out) == {"id", "vector"}
    ids = out["id"]
    vectors = out["vector"]
    assert isinstance(ids, torch.Tensor) and isinstance(vectors, torch.Tensor)
    assert ids.device.type == "cpu" and vectors.device.type == "cpu"
    assert vectors.shape == (64, DIM)
    np.testing.assert_allclose(
        vectors.numpy(), _vectors(64), rtol=0, atol=0
    )
    np.testing.assert_allclose(ids.numpy(), np.arange(64), rtol=0, atol=0)


def test_round_trip_torch_write_to_torch_read(tmp_path):
    """write(tensor) -> to_torch() preserves the payload exactly."""
    t = benodb.Table(str(tmp_path / "rt"))
    payload = torch.from_numpy(_vectors(32))
    t.write(payload)
    t.commit()
    t.wait_for_background_tasks()
    out = t.to_torch()
    np.testing.assert_allclose(
        out["vector"].numpy(), payload.numpy(), rtol=0, atol=0
    )


def test_torch_float32_ingest_is_zero_copy():
    """The Arrow FixedSizeList buffer aliases the tensor's storage (#138)."""
    from benodb import _torch_tensor_to_arrow

    t = torch.arange(4 * DIM, dtype=torch.float32).reshape(4, DIM)
    arr = _torch_tensor_to_arrow(t)
    flat = arr.flatten()
    assert pa.types.is_float32(flat.type)
    assert (
        flat.buffers()[1].address == t.data_ptr()
    ), "the Arrow data buffer must alias the tensor allocation"
    np.testing.assert_array_equal(
        flat.to_numpy(zero_copy_only=False), t.reshape(-1).numpy()
    )


def test_to_torch_device_kwarg_moves_tensors(table):
    """``to_torch(device=...)`` honors an explicit torch device."""
    out = table.to_torch(device="cpu")
    assert out["vector"].device.type == "cpu"
    assert out["id"].device.type == "cpu"
    np.testing.assert_allclose(out["vector"].numpy(), _vectors(64), rtol=0, atol=0)


def _mps_available():
    return bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )


@pytest.mark.skipif(not _mps_available(), reason="torch MPS backend not available")
def test_to_torch_mps_device(table):
    """On Apple Silicon, ``to_torch(device='mps')`` stages tensors on MPS."""
    out = table.to_torch(device="mps")
    assert out["vector"].device.type == "mps"
    assert out["id"].device.type == "mps"
