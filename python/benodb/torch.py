# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""PyTorch interoperability helpers (issue #138).

The dataset pins one manifest version and gives every DataLoader worker its
own table handle at that version, so a multi-worker epoch sees a single
Iceberg snapshot even while another writer commits.
"""

from typing import Any, Dict, Iterable, List, Optional

import pyarrow as pa
from torch.utils.data import IterableDataset, get_worker_info


class IcebergIterableDataset(IterableDataset):
    """Stream a BenoDB table as PyTorch tensors at one pinned snapshot.

    Args:
        table: A :class:`benodb.Table` or a table URI string.
        snapshot_version: Manifest version to pin. When omitted, the current
            version is captured when the dataset is constructed, so workers
            that start later still read the same snapshot.
        columns: Optional column selection.
        filter: Optional SQL filter string.

    Each worker opens its own handle to the URI and pins ``snapshot_version``.
    Batches are sharded by batch index, so every row is yielded exactly once
    across the workers. The shard unit is the scan batch, not an Iceberg row
    group; a future revision can split at the row-group boundary.
    """

    def __init__(
        self,
        table: Any,
        snapshot_version: Optional[int] = None,
        columns: Optional[List[str]] = None,
        filter: Optional[str] = None,
    ) -> None:
        import benodb as bdb

        if isinstance(table, str):
            self._uri = table
            if snapshot_version is None:
                snapshot_version = bdb.Table(table).snapshot_version()
        else:
            self._uri = table._inner.uri
            if snapshot_version is None:
                snapshot_version = table.snapshot_version()
        self._snapshot_version = (
            int(snapshot_version) if snapshot_version is not None else None
        )
        self._columns = list(columns) if columns is not None else None
        self._filter = filter

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        import benodb as bdb

        info = get_worker_info()
        worker_id = 0 if info is None else info.id
        num_workers = 1 if info is None else info.num_workers

        table = bdb.Table(self._uri)
        if self._snapshot_version is not None:
            table.at_version(self._snapshot_version)

        reader = table.to_arrow_stream(
            filter=self._filter, columns=self._columns
        )
        for index, batch in enumerate(reader):
            if index % num_workers != worker_id:
                continue
            yield self._batch_to_tensors(batch)

    @staticmethod
    def _batch_to_tensors(batch: pa.RecordBatch) -> Dict[str, Any]:
        import numpy as np
        import torch

        def writable(array):
            array = np.ascontiguousarray(array)
            if array.flags["WRITEABLE"]:
                return array
            return array.copy()

        out: Dict[str, Any] = {}
        for field in batch.schema:
            column = batch.column(field.name)
            if pa.types.is_fixed_size_list(field.type):
                dim = field.type.list_size
                values = column.flatten().to_numpy(zero_copy_only=False)
                out[field.name] = torch.from_numpy(
                    writable(values.reshape(-1, dim))
                )
            else:
                out[field.name] = torch.from_numpy(
                    writable(column.to_numpy(zero_copy_only=False))
                )
        return out
