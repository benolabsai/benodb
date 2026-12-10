# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""DLPack export and snapshot-pinned DataLoader parity for issue #138."""

import tempfile

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")

import benodb as bdb
from benodb.torch import IcebergIterableDataset

DIM = 4


def schema():
    return pa.schema(
        [
            ("id", pa.int64()),
            ("embedding", pa.list_(pa.float32(), DIM)),
            ("flag", pa.uint8()),
            ("score", pa.float64()),
        ]
    )


def batch(start: int, rows: int) -> pa.Table:
    ids = list(range(start, start + rows))
    return pa.table(
        {
            "id": pa.array(ids, pa.int64()),
            "embedding": pa.array(
                [[float(i), float(i) + 0.5, 0.0, -1.0] for i in ids],
                pa.list_(pa.float32(), DIM),
            ),
            "flag": pa.array([i % 256 for i in ids], pa.uint8()),
            "score": pa.array([i * 0.5 for i in ids], pa.float64()),
        }
    )


@pytest.fixture
def dlpack_table():
    with tempfile.TemporaryDirectory() as directory:
        uri = "file://" + directory
        table = bdb.Table.create(uri, schema())
        table.write(batch(0, 8))
        table.commit()
        yield table


def test_to_torch_shapes_and_copy_semantics(dlpack_table):
    tensors = dlpack_table.to_torch()
    assert set(tensors) == {"id", "embedding", "flag", "score"}
    assert tensors["id"].dtype == torch.int64
    assert tensors["id"].tolist() == list(range(8))
    assert tensors["embedding"].shape == (8, DIM)
    assert tensors["embedding"].dtype == torch.float32
    assert tensors["flag"].dtype == torch.uint8
    # float64 is outside the DLPack set, so it comes from the numpy fallback.
    assert tensors["score"].dtype == torch.float64

    copied = dlpack_table.to_torch(copy=True)
    assert copied["embedding"].data_ptr() != tensors["embedding"].data_ptr()
    copied["embedding"][0, 0] = 123.0
    reread = dlpack_table.to_torch(columns=["embedding"])["embedding"]
    assert reread[0, 0].item() == 0.0


def test_at_version_pins_reads(dlpack_table):
    version = dlpack_table.snapshot_version()
    dlpack_table.write(batch(8, 4))
    dlpack_table.commit()
    assert dlpack_table.snapshot_version() > version

    dlpack_table.at_version(version)
    assert dlpack_table.pinned_version == version
    ids = dlpack_table.to_arrow(columns=["id"]).column("id").to_pylist()
    assert ids == list(range(8))

    dlpack_table.unpin()
    assert dlpack_table.pinned_version is None
    ids = dlpack_table.to_arrow(columns=["id"]).column("id").to_pylist()
    assert ids == list(range(12))


def test_iceberg_iterable_dataset_pins_one_snapshot(dlpack_table):
    version = dlpack_table.snapshot_version()
    dlpack_table.write(batch(8, 4))
    dlpack_table.commit()

    dataset = IcebergIterableDataset(
        dlpack_table, snapshot_version=version, columns=["id", "embedding"]
    )
    ids = []
    for item in dataset:
        ids.extend(item["id"].tolist())
        assert item["embedding"].shape[1] == DIM
    assert ids == list(range(8))


def test_iceberg_iterable_dataset_two_workers_cover_every_row(dlpack_table):
    # Spawn, not fork: the engine owns a Tokio runtime, and inheriting it
    # through fork into a DataLoader worker is not a supported start method.
    loader = torch.utils.data.DataLoader(
        IcebergIterableDataset(dlpack_table.uri, columns=["id"]),
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
    )
    ids = []
    for item in loader:
        ids.extend(item["id"].tolist())
    assert sorted(ids) == list(range(8))


def test_dlpack_capsule_lifecycle(dlpack_table):
    import gc

    # Unconsumed capsules must release their descriptor when collected.
    capsules = dlpack_table._inner.to_dlpack_tensors(columns=["embedding", "id"])
    assert set(capsules) == {"embedding", "id"}
    del capsules
    gc.collect()

    # A consumed capsule transfers ownership to torch; the capsule destructor
    # must not free it a second time.
    capsules = dlpack_table._inner.to_dlpack_tensors(columns=["embedding"])
    embedding = torch.utils.dlpack.from_dlpack(capsules["embedding"])
    del capsules
    gc.collect()
    assert embedding.shape == (8, DIM)
    assert embedding[7, 0].item() == 7.0
    del embedding
    gc.collect()
