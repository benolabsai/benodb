# Copyright (c) 2026 Richard Albright and BenoDB Contributors.
"""Regression tests for schema coercion nullability (#168 follow-up).

Coercing an incoming batch onto the table's current schema must not narrow a
nullable column back to non-nullable: the Rust write path performs the
required -> nullable schema evolution, and an Arrow batch whose schema claims
non-nullable while the array has nulls is rejected before it gets there.
"""

import pyarrow as pa

from benodb import _coerce_arrow_to_schema


def test_coerce_preserves_incoming_nullability_and_nulls():
    target = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("value", pa.int32(), nullable=False),
    ])
    incoming = pa.table(
        {"id": pa.array([1, 2], type=pa.int64()), "value": pa.array([10, None], type=pa.int32())},
        schema=pa.schema([
            pa.field("id", pa.int64()),
            pa.field("value", pa.int32(), nullable=True),
        ]),
    )

    out = _coerce_arrow_to_schema(incoming, target, keep_integer_types=True)

    assert out.schema.field("value").nullable
    assert out.schema.field("id").nullable
    assert out.column("value").null_count == 1


def test_coerce_keeps_required_when_input_is_required_and_non_null():
    target = pa.schema([
        pa.field("id", pa.int64(), nullable=False),
        pa.field("value", pa.int32(), nullable=False),
    ])
    incoming = pa.table(
        {"id": pa.array([1, 2], type=pa.int64()), "value": pa.array([10, 20], type=pa.int32())},
        schema=target,
    )

    out = _coerce_arrow_to_schema(incoming, target, keep_integer_types=True)

    assert not out.schema.field("value").nullable
    assert out.column("value").null_count == 0
