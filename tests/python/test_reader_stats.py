"""Query work counters exposed by ``bdb.reader_stats()``.

See "Query work counters" in ``docs/BENCHMARKING.md``. A graph traversal has to
report the work it did (nodes expanded, distance evaluations spent), not just
the wall-clock it took.
"""

import numpy as np
import pandas as pd

import benodb as bdb


def _hnsw_table(path, n=2000, dim=32):
    table = bdb.Table(str(path))
    table.add_index(
        "embedding",
        {"type": "hnsw", "complexity": 16, "quality": 64, "metric": "l2"},
    )
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(
        {
            "id": np.arange(n, dtype=np.int64),
            "embedding": [
                rng.standard_normal(dim).astype(np.float32).tolist() for _ in range(n)
            ],
        }
    )
    table.write(rows)
    table.commit()
    table.wait_for_background_tasks()
    return table, rng.standard_normal(dim).astype(np.float32)


def test_hnsw_search_reports_graph_work(tmp_path):
    table, query = _hnsw_table(tmp_path / "work_counters")

    bdb.reset_reader_stats()
    hits = table.search("embedding", query, k=10)
    stats = bdb.reader_stats()

    assert len(hits) == 10
    assert stats["graph_nodes_visited"] > 0
    assert stats["graph_distance_evals"] >= stats["graph_nodes_visited"]
    # The cluster-index counters are a different path; they stay zero here.
    assert stats["codes_decoded"] == 0

    bdb.reset_reader_stats()
    assert bdb.reader_stats()["graph_nodes_visited"] == 0


def test_cluster_index_search_reports_codes_and_candidates(tmp_path):
    table, query = _hnsw_table(tmp_path / "cluster_counters")
    table.rebuild_cluster_index(
        "embedding", k=None, m=16, ef_construction=64, algorithm="tq8"
    )

    bdb.reset_reader_stats()
    hits = table.search("embedding", query, k=10)
    stats = bdb.reader_stats()

    assert len(hits) == 10
    assert stats["codes_decoded"] > 0
    assert stats["candidates_produced"] > 0
    # The codes-only path does not walk a graph.
    assert stats["graph_nodes_visited"] == 0
