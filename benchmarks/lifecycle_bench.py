#!/usr/bin/env python3
"""Iceberg Lifecycle, Concurrency, and Deletion Stress Benchmark for BenoDB.

Measures:
  1. Base ingestion across segments + initial ClusterIndex compaction.
  2. Concurrent reader throughput/latency and zero-error stability WHILE
     incremental delta appends and live ClusterIndex compaction publish
     atomic snapshot transitions (including pinned pre-compaction reader).
  3. Merge-on-Read deletion vector pruning across 1%, 10%, and 30% delete ratios
     with concurrent readers active and strict zero-leak verification.
  4. Second-cycle delta append + re-compaction over deleted rows to confirm
     deleted rows never resurrect across compaction generations.
  5. Recovery from simulated crash-orphaned Puffin sidecars vs. in-flight
     uncommitted artifacts via vacuum(retention_versions=1).

Usage:
  python benchmarks/lifecycle_bench.py --rows 100000 --dim 128 --queries 200 --concurrent-readers 4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List

import numpy as np
import pyarrow as pa

import benodb


def _exact_topk(
    base: np.ndarray,
    ids: np.ndarray,
    queries: np.ndarray,
    k: int,
    live_mask: np.ndarray | None = None,
    chunk_size: int = 100_000,
) -> List[set[int]]:
    if live_mask is not None:
        base = base[live_mask]
        ids = ids[live_mask]

    n_q = len(queries)
    q_norm = np.sum(queries * queries, axis=1, keepdims=True)
    best_dists = np.full((n_q, k), np.inf, dtype=np.float32)
    best_ids = np.full((n_q, k), -1, dtype=np.int64)

    for start in range(0, len(base), chunk_size):
        end = min(start + chunk_size, len(base))
        b_chunk = base[start:end]
        id_chunk = ids[start:end]
        b_norm = np.sum(b_chunk * b_chunk, axis=1)
        dists = q_norm + b_norm[None, :] - 2.0 * (queries @ b_chunk.T)

        local_k = min(k, end - start)
        cand_idx = np.argpartition(dists, local_k - 1, axis=1)[:, :local_k]
        cand_dists = np.take_along_axis(dists, cand_idx, axis=1)
        cand_ids = id_chunk[cand_idx]

        merged_dists = np.concatenate([best_dists, cand_dists], axis=1)
        merged_ids = np.concatenate([best_ids, cand_ids], axis=1)
        keep_idx = np.argpartition(merged_dists, k - 1, axis=1)[:, :k]
        best_dists = np.take_along_axis(merged_dists, keep_idx, axis=1)
        best_ids = np.take_along_axis(merged_ids, keep_idx, axis=1)

    return [set(int(x) for x in row if x >= 0) for row in best_ids]


def _eval_queries(
    table: Any,
    queries: np.ndarray,
    gt: List[set[int]],
    k: int,
    deleted_ids: set[int] | None = None,
    refine_factor: int | None = None,
    probes: int = 16,
    ef_search: int = 64,
) -> Dict[str, Any]:
    latencies_ms: List[float] = []
    recalls: List[float] = []
    leaked = 0

    for i in range(len(queries)):
        vf: Dict[str, Any] = {
            "column": "embedding",
            "query": queries[i].tolist(),
            "k": k,
            "ef_search": ef_search,
            "probes": probes,
        }
        if refine_factor is not None and refine_factor > 1:
            vf["refine_factor"] = refine_factor
        t0 = time.perf_counter()
        res = table.to_arrow(vector_filter=vf, columns=["id"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        got = res.column("id").to_pylist() if "id" in res.column_names else []
        if deleted_ids:
            leaked += sum(1 for x in got if int(x) in deleted_ids)
        recalls.append(len(set(int(x) for x in got) & gt[i]) / float(k))

    return {
        "queries": len(queries),
        "recall_at_k": round(float(np.mean(recalls)), 4),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
        "leaked_deleted_rows": leaked,
    }


def _compact_with_retry(table: Any, column: str = "embedding", attempts: int = 3) -> Dict[str, Any]:
    for attempt in range(attempts):
        table.wait_for_background_tasks()
        try:
            return table.compact_indexes(column)
        except RuntimeError as exc:
            if "advanced from version" in str(exc) and attempt + 1 < attempts:
                time.sleep(0.5)
                continue
            raise
    raise RuntimeError("compact_indexes exhausted retries")


def _write_chunk(
    table: Any,
    schema: pa.Schema,
    vecs: np.ndarray,
    ids: np.ndarray,
    batch_size: int = 5000,
) -> None:
    dim = vecs.shape[1]
    for start in range(0, len(vecs), batch_size):
        end = min(start + batch_size, len(vecs))
        v = np.ascontiguousarray(vecs[start:end], dtype=np.float32)
        batch = pa.RecordBatch.from_arrays(
            [
                pa.array(ids[start:end], type=pa.int64()),
                pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), dim),
            ],
            schema=schema,
        )
        table.write(pa.Table.from_batches([batch]))
        table.commit()


class ConcurrentReaderStress:
    """Continuously issues queries from worker threads during mutations/compaction."""

    def __init__(
        self,
        tables: List[Any],
        queries: np.ndarray,
        k: int,
        n_readers: int,
        refine_factor: int | None,
        probes: int = 16,
        ef_search: int = 64,
    ) -> None:
        self.tables = tables
        self.queries = queries
        self.k = k
        self.n_readers = n_readers
        self.refine_factor = refine_factor
        self.probes = probes
        self.ef_search = ef_search
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._phase = "init"
        self._phase_start = time.perf_counter()
        self._stats: Dict[str, Dict[str, Any]] = {}
        self._completed: Dict[str, Dict[str, Any]] = {}
        self._threads: List[threading.Thread] = []

    def start(self, initial_phase: str) -> None:
        if self.n_readers <= 0:
            return
        self.set_phase(initial_phase)
        for tid in range(self.n_readers):
            tbl = self.tables[tid % len(self.tables)]
            th = threading.Thread(target=self._worker, args=(tid, tbl), daemon=True)
            th.start()
            self._threads.append(th)

    def set_phase(self, phase: str) -> Dict[str, Any] | None:
        now = time.perf_counter()
        prev_summary = None
        with self._lock:
            if self._phase in self._stats and self._phase not in self._completed:
                prev_summary = self._summarize_locked(self._phase, now)
                self._completed[self._phase] = prev_summary
            self._phase = phase
            self._phase_start = now
            self._stats[phase] = {
                "latencies_ms": [],
                "errors": [],
                "empty_results": 0,
                "start": now,
            }
        return prev_summary

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=10.0)
        now = time.perf_counter()
        with self._lock:
            if self._phase in self._stats and self._phase not in self._completed:
                self._completed[self._phase] = self._summarize_locked(self._phase, now)
            return dict(self._completed)

    def _summarize_locked(self, phase: str, end_time: float) -> Dict[str, Any]:
        st = self._stats[phase]
        lats = st["latencies_ms"]
        dur = max(end_time - st["start"], 1e-3)
        st["start"] = end_time  # freeze wall time once summarized
        return {
            "queries": len(lats),
            "qps": round(len(lats) / dur, 1),
            "p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
            "p99_ms": round(float(np.percentile(lats, 99)), 2) if lats else 0.0,
            "errors": len(st["errors"]),
            "error_samples": st["errors"][:3],
            "empty_results": st["empty_results"],
            "duration_s": round(dur, 3),
        }

    def _worker(self, tid: int, tbl: Any) -> None:
        idx = tid
        nq = len(self.queries)
        while not self._stop.is_set():
            vf: Dict[str, Any] = {
                "column": "embedding",
                "query": self.queries[idx % nq].tolist(),
                "k": self.k,
                "ef_search": self.ef_search,
                "probes": self.probes,
            }
            if self.refine_factor is not None and self.refine_factor > 1:
                vf["refine_factor"] = self.refine_factor
            t0 = time.perf_counter()
            err_msg = None
            n_got = 0
            try:
                res = tbl.to_arrow(vector_filter=vf, columns=["id"])
                n_got = res.num_rows
            except Exception as exc:  # noqa: BLE001
                err_msg = repr(exc)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                st = self._stats[self._phase]
                if err_msg is not None:
                    st["errors"].append(err_msg)
                else:
                    st["latencies_ms"].append(dt_ms)
                    if n_got == 0:
                        st["empty_results"] += 1
            idx += self.n_readers


def run_suite(
    rows: int,
    dim: int,
    n_queries: int,
    k: int,
    refine_factor: int,
    concurrent_readers: int,
    probes: int,
    ef_search: int,
    scratch_dir: str | None,
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    base = rng.normal(size=(rows, dim)).astype(np.float32)
    queries = rng.normal(size=(n_queries, dim)).astype(np.float32)
    ids = np.arange(rows, dtype=np.int64)

    # Split: 75% initial compacted base, 15% cycle-1 delta, 10% cycle-2 delta
    split1 = int(rows * 0.75)
    split2 = int(rows * 0.90)
    schema = pa.schema([("id", pa.int64()), ("embedding", pa.list_(pa.float32(), dim))])

    tmpdir = tempfile.mkdtemp(prefix="benodb_lifecycle_", dir=scratch_dir or None)
    try:
        uri = f"file://{tmpdir}"
        table = benodb.Table.create(uri, schema)
        table.add_index(
            "embedding",
            {"type": "hnsw_tq8", "complexity": 16, "quality": 100, "metric": "l2"},
        )

        # 1. Base load (20-40 segments) + initial ClusterIndex compaction
        seg_batch = max(250, min(40_000, max(1, split1 // 20)))
        t0 = time.perf_counter()
        _write_chunk(table, schema, base[:split1], ids[:split1], batch_size=seg_batch)
        table.wait_for_background_tasks()
        base_build_s = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        c_stats = table.compact_indexes("embedding")
        compact_s = round(time.perf_counter() - t0, 3)

        gt_base = _exact_topk(base[:split1], ids[:split1], queries, k)
        base_metrics = _eval_queries(
            table, queries, gt_base, k, refine_factor=refine_factor, probes=probes, ef_search=ef_search
        )

        # Open a separate snapshot handle pinned prior to compaction + concurrent shared readers
        pinned_pre_compact = benodb.Table(uri)
        reader_handles = [table] + [benodb.Table(uri) for _ in range(max(0, concurrent_readers - 1))]
        stress = ConcurrentReaderStress(
            reader_handles, queries, k, concurrent_readers, refine_factor, probes=probes, ef_search=ef_search
        )
        stress.start("delta_append")

        # 2. Incremental append while concurrent readers query
        delta_batch = max(200, min(25_000, max(1, (split2 - split1) // 6)))
        t0 = time.perf_counter()
        _write_chunk(table, schema, base[split1:split2], ids[split1:split2], batch_size=delta_batch)
        table.wait_for_background_tasks()
        append_s = round(time.perf_counter() - t0, 3)

        stress.set_phase("post_delta_uncompacted_eval")
        gt_s2 = _exact_topk(base[:split2], ids[:split2], queries, k)
        delta_uncompacted = _eval_queries(
            table, queries, gt_s2, k, refine_factor=refine_factor, probes=probes, ef_search=ef_search
        )

        # Live compaction while readers run continuously
        stress.set_phase("live_compaction")
        t0 = time.perf_counter()
        recompact_stats = table.compact_indexes("embedding")
        recompact_s = round(time.perf_counter() - t0, 3)

        stress.set_phase("post_compact_eval")
        delta_compacted = _eval_queries(
            table, queries, gt_s2, k, refine_factor=refine_factor, probes=probes, ef_search=ef_search
        )
        pinned_ok = (
            pinned_pre_compact.to_arrow(
                vector_filter={"column": "embedding", "query": queries[0].tolist(), "k": k, "probes": probes},
                columns=["id"],
            ).num_rows
            == k
        )

        # 3. Deletion vector pruning sweep (1%, 10%, 30%) under active concurrent readers
        delete_results: List[Dict[str, Any]] = []
        for frac in (0.01, 0.10, 0.30):
            cutoff = int(split2 * frac)
            stress.set_phase(f"delete_{int(frac * 100)}pct")
            t0 = time.perf_counter()
            table.delete(f"id < {cutoff}")
            del_s = round(time.perf_counter() - t0, 3)

            live_mask = ids[:split2] >= cutoff
            deleted_set = set(range(cutoff))
            gt_live = _exact_topk(base[:split2], ids[:split2], queries, k, live_mask=live_mask)
            m = _eval_queries(
                table,
                queries,
                gt_live,
                k,
                deleted_ids=deleted_set,
                refine_factor=refine_factor,
                probes=probes,
                ef_search=ef_search,
            )
            m["delete_fraction"] = frac
            m["delete_time_s"] = del_s
            delete_results.append(m)

        # 4. Second-cycle delta append (remaining 10%) + re-compaction over 30% deleted corpus
        stress.set_phase("cycle2_append_and_recompact")
        cutoff_30 = int(split2 * 0.30)
        t0 = time.perf_counter()
        _write_chunk(
            table,
            schema,
            base[split2:],
            ids[split2:],
            batch_size=max(200, min(25_000, max(1, (rows - split2) // 4))),
        )
        table.wait_for_background_tasks()
        cycle2_append_s = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        cycle2_compact_stats = _compact_with_retry(table, "embedding")
        cycle2_compact_s = round(time.perf_counter() - t0, 3)

        concurrent_summary = stress.stop()

        live_mask_cycle2 = ids >= cutoff_30
        deleted_cycle2 = set(range(cutoff_30))
        gt_cycle2 = _exact_topk(base, ids, queries, k, live_mask=live_mask_cycle2)
        cycle2_metrics = _eval_queries(
            table,
            queries,
            gt_cycle2,
            k,
            deleted_ids=deleted_cycle2,
            refine_factor=refine_factor,
            probes=probes,
            ef_search=ef_search,
        )

        # 5. Crash-orphan (.puffin aged > grace) vs. fresh in-flight (.puffin 0s) + vacuum(1)
        aged_orphan_path = os.path.join(tmpdir, "cluster_aged_orphan_test.puffin")
        fresh_inflight_path = os.path.join(tmpdir, "cluster_fresh_inflight_test.puffin")
        with open(aged_orphan_path, "wb") as f:
            f.write(b"AGED_ORPHAN_PUFFIN")
        stale_ts = time.time() - 86400
        os.utime(aged_orphan_path, (stale_ts, stale_ts))
        with open(fresh_inflight_path, "wb") as f:
            f.write(b"FRESH_INFLIGHT_PUFFIN")

        t0 = time.perf_counter()
        vacuum_removed = table.vacuum(1)
        vacuum_s = round(time.perf_counter() - t0, 3)
        # Captured here, immediately after the vacuum. Evaluating this at the end
        # of the suite (minutes later) asked whether a file that was fresh during
        # vacuum still exists long after its grace period expired, which would
        # pass even if vacuum had deleted it.
        fresh_inflight_preserved = os.path.exists(fresh_inflight_path)

        reopened = benodb.Table(uri)
        post_vacuum = _eval_queries(
            reopened,
            queries,
            gt_cycle2,
            k,
            deleted_ids=deleted_cycle2,
            refine_factor=refine_factor,
            probes=probes,
            ef_search=ef_search,
        )

        puffin_count = len(glob.glob(os.path.join(tmpdir, "**", "*.puffin"), recursive=True))

        def _max_manifest_version() -> int:
            vers = []
            for mp in glob.glob(os.path.join(tmpdir, "_manifest", "v*.json")):
                base_name = os.path.basename(mp)
                if base_name.startswith("v") and base_name.endswith(".json"):
                    try:
                        vers.append(int(base_name[1:-5]))
                    except ValueError:
                        pass
            return max(vers) if vers else 0

        def _cluster_puffins() -> set[str]:
            return set(glob.glob(os.path.join(tmpdir, "indexes", "cluster_*.puffin")))

        # 6. Real SIGKILL interrupted publication between Puffin shard write and catalog commit
        ver_before_kill = _max_manifest_version()
        shards_before_kill = _cluster_puffins()
        worker_cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--compact-worker",
            uri,
            "--compact-column",
            "embedding",
        ]
        proc = subprocess.Popen(worker_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        killed_mid_publication = False
        kill_observed_shards: List[str] = []
        t_wait0 = time.perf_counter()
        while time.perf_counter() - t_wait0 < 180.0:
            new_shards = sorted(_cluster_puffins() - shards_before_kill)
            non_empty = [p for p in new_shards if os.path.exists(p) and os.path.getsize(p) > 0]
            if non_empty and not os.path.exists(
                os.path.join(tmpdir, "_manifest", f"v{ver_before_kill + 1}.json")
            ):
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait()
                killed_mid_publication = True
                kill_observed_shards = non_empty
                break
            if proc.poll() is not None:
                break
            time.sleep(0.005)
        if proc.poll() is None:
            proc.kill()
            proc.wait()

        ver_after_kill = _max_manifest_version()
        reopened_after_kill = benodb.Table(uri)
        post_sigkill_metrics = _eval_queries(
            reopened_after_kill,
            queries,
            gt_cycle2,
            k,
            deleted_ids=deleted_cycle2,
            refine_factor=refine_factor,
            probes=probes,
            ef_search=ef_search,
        )
        for sp in kill_observed_shards:
            if os.path.exists(sp):
                os.utime(sp, (stale_ts, stale_ts))
        sigkill_vacuum_removed = reopened_after_kill.vacuum(1)
        sigkill_shards_purged = all(not os.path.exists(sp) for sp in kill_observed_shards)

        # 7. Catalog commit failure after Puffin shard write + recovery + vacuum + clean recompact
        ver_before_fail = _max_manifest_version()
        shards_before_fail = _cluster_puffins()
        blocker_path = os.path.join(tmpdir, "_manifest", f"v{ver_before_fail + 1}.json")
        stop_blocker = threading.Event()
        blocker_planted = threading.Event()

        def _plant_manifest_blocker() -> None:
            while not stop_blocker.is_set():
                new_shards = _cluster_puffins() - shards_before_fail
                if any(os.path.exists(p) and os.path.getsize(p) > 0 for p in new_shards):
                    os.makedirs(os.path.join(blocker_path, "commit_blocker"), exist_ok=True)
                    blocker_planted.set()
                    return
                time.sleep(0.005)

        blocker_th = threading.Thread(target=_plant_manifest_blocker, daemon=True)
        blocker_th.start()
        commit_error_msg = ""
        try:
            reopened_after_kill.compact_indexes("embedding")
        except Exception as exc:
            commit_error_msg = str(exc)
        finally:
            stop_blocker.set()
            blocker_th.join(timeout=2.0)

        failed_commit_shards = sorted(_cluster_puffins() - shards_before_fail)
        if os.path.isdir(blocker_path):
            shutil.rmtree(blocker_path)

        ver_after_fail = _max_manifest_version()
        reopened_after_fail = benodb.Table(uri)
        post_commit_fail_metrics = _eval_queries(
            reopened_after_fail,
            queries,
            gt_cycle2,
            k,
            deleted_ids=deleted_cycle2,
            refine_factor=refine_factor,
            probes=probes,
            ef_search=ef_search,
        )
        for sp in failed_commit_shards:
            if os.path.exists(sp):
                os.utime(sp, (stale_ts, stale_ts))
        fail_vacuum_removed = reopened_after_fail.vacuum(1)
        fail_shards_purged = all(not os.path.exists(sp) for sp in failed_commit_shards)
        recovery_recompact_stats = reopened_after_fail.compact_indexes("embedding")
        post_recovery_metrics = _eval_queries(
            reopened_after_fail,
            queries,
            gt_cycle2,
            k,
            deleted_ids=deleted_cycle2,
            refine_factor=refine_factor,
            probes=probes,
            ef_search=ef_search,
        )

        return {
            "config": {
                "rows": rows,
                "dim": dim,
                "queries": n_queries,
                "k": k,
                "refine_factor": refine_factor,
                "concurrent_readers": concurrent_readers,
                "probes": probes,
                "ef_search": ef_search,
            },
            "base": {
                "rows": split1,
                "ingest_s": base_build_s,
                "compact_s": compact_s,
                "compact_stats": c_stats,
                "metrics": base_metrics,
            },
            "incremental_append": {
                "delta_rows": split2 - split1,
                "append_s": append_s,
                "uncompacted_delta": delta_uncompacted,
                "recompact_s": recompact_s,
                "recompact_stats": recompact_stats,
                "compacted": delta_compacted,
                "pinned_pre_compact_reader_ok": pinned_ok,
            },
            "deletes": delete_results,
            "cycle2_post_delete_recompact": {
                "delta_rows": rows - split2,
                "append_s": cycle2_append_s,
                "recompact_s": cycle2_compact_s,
                "recompact_stats": cycle2_compact_stats,
                "metrics": cycle2_metrics,
            },
            "concurrent_readers_by_phase": concurrent_summary,
            "orphan_recovery": {
                "aged_orphan_purged": not os.path.exists(aged_orphan_path),
                "fresh_inflight_preserved": fresh_inflight_preserved,
                "vacuum_removed_count": vacuum_removed,
                "vacuum_s": vacuum_s,
                "remaining_puffin_files": puffin_count,
                "post_vacuum_metrics": post_vacuum,
            },
            "interrupted_publication_sigkill": {
                "killed_mid_publication": killed_mid_publication,
                "manifest_version_before": ver_before_kill,
                "manifest_version_after": ver_after_kill,
                "uncommitted_shards_observed": len(kill_observed_shards),
                "vacuum_removed_count": sigkill_vacuum_removed,
                "uncommitted_shards_purged": sigkill_shards_purged,
                "post_sigkill_metrics": post_sigkill_metrics,
            },
            "catalog_commit_failure": {
                "blocker_planted": blocker_planted.is_set(),
                "commit_rejected": bool(commit_error_msg),
                "error_excerpt": commit_error_msg[:180],
                "manifest_version_before": ver_before_fail,
                "manifest_version_after": ver_after_fail,
                "orphaned_shards_observed": len(failed_commit_shards),
                "vacuum_removed_count": fail_vacuum_removed,
                "orphaned_shards_purged": fail_shards_purged,
                "post_failure_metrics": post_commit_fail_metrics,
                "recovery_recompact_shards": recovery_recompact_stats.get("output_shards"),
                "post_recovery_metrics": post_recovery_metrics,
            },
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BenoDB Iceberg lifecycle, concurrency, and deletion stress benchmark"
    )
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--refine-factor", type=int, default=4)
    parser.add_argument("--concurrent-readers", type=int, default=4)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--ef-search", type=int, default=64)
    parser.add_argument("--scratch-dir", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--compact-worker", type=str, default="", help="Internal worker URI")
    parser.add_argument("--compact-column", type=str, default="embedding")
    args = parser.parse_args()

    if args.compact_worker:
        tbl = benodb.Table(args.compact_worker)
        tbl.compact_indexes(args.compact_column)
        return

    results = run_suite(
        args.rows,
        args.dim,
        args.queries,
        args.k,
        args.refine_factor,
        args.concurrent_readers,
        args.probes,
        args.ef_search,
        args.scratch_dir or None,
    )
    payload = json.dumps(results, indent=2)
    print(payload)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(payload + "\n")


if __name__ == "__main__":
    main()
