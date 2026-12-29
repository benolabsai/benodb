"""Tests for Table.set_embedding_provenance() (#186)."""

import pyarrow as pa
import pytest

import benodb as bdb


def test_set_embedding_provenance_derives_dim_for_known_model(tmp_path):
    table = bdb.Table(str(tmp_path / "known_model"))
    written = table.set_embedding_provenance("BAAI/bge-small-en-v1.5", provider="local")
    assert written == {
        "benodb.embedding.model": "BAAI/bge-small-en-v1.5",
        "benodb.embedding.provider": "local",
    }

    props = table.properties() if callable(table.properties) else table.properties
    assert props["benodb.embedding.model"] == "BAAI/bge-small-en-v1.5"
    assert props["benodb.embedding.dim"] == "384"
    assert props["benodb.embedding.provider"] == "local"


def test_set_embedding_provenance_explicit_fields_and_empty_prefix(tmp_path):
    table = bdb.Table(str(tmp_path / "explicit"))
    written = table.set_embedding_provenance(
        model="custom/mrl-embed",
        dim=512,
        provider="http",
        endpoint="https://example.invalid/embeddings",
        query_prefix="",
    )
    assert written == {
        "benodb.embedding.model": "custom/mrl-embed",
        "benodb.embedding.dim": "512",
        "benodb.embedding.provider": "http",
        "benodb.embedding.endpoint": "https://example.invalid/embeddings",
        "benodb.embedding.query_prefix": "",
    }
    props = table.properties() if callable(table.properties) else table.properties
    assert props["benodb.embedding.dim"] == "512"
    assert props["benodb.embedding.query_prefix"] == ""


def test_set_embedding_provenance_validation_errors(tmp_path):
    table = bdb.Table(str(tmp_path / "validation"))
    with pytest.raises(ValueError, match="model"):
        table.set_embedding_provenance("   ")
    with pytest.raises(ValueError, match="dim"):
        table.set_embedding_provenance("BAAI/bge-small-en-v1.5", dim=0)
    with pytest.raises(ValueError, match="dim"):
        table.set_embedding_provenance("BAAI/bge-small-en-v1.5", dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="provider"):
        table.set_embedding_provenance("BAAI/bge-small-en-v1.5", provider=" ")
    with pytest.raises(ValueError, match="endpoint"):
        table.set_embedding_provenance("BAAI/bge-small-en-v1.5", endpoint="")


def test_set_embedding_provenance_adopts_on_legacy_table_then_locks(tmp_path):
    table = bdb.Table(str(tmp_path / "legacy"))
    batch = pa.table({"id": pa.array([1, 2], type=pa.int64()), "text": ["a", "b"]})
    table.write(batch)
    table.commit()

    # First-time adoption on a table with existing rows is permitted.
    table.set_embedding_provenance("BAAI/bge-small-en-v1.5")
    props = table.properties() if callable(table.properties) else table.properties
    assert props["benodb.embedding.model"] == "BAAI/bge-small-en-v1.5"
    assert props["benodb.embedding.dim"] == "384"

    # Once declared on a populated table, conflicting changes are rejected.
    with pytest.raises(Exception, match="embedding"):
        table.set_embedding_provenance("BAAI/bge-large-en-v1.5")


def test_define_embedding_does_not_persist_provenance(tmp_path):
    table = bdb.Table(str(tmp_path / "define_only"))
    table.define_embedding("text", model="fake-local-name")
    props = table.properties() if callable(table.properties) else table.properties
    assert "benodb.embedding.model" not in props
