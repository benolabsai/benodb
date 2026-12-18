"""Stage symlinked benchmark tables onto the local disk for the duration of a run.

Tables moved to the archive disk are represented by a symlink at their usual
path, e.g.::

    benchmarks/scratch_100m/db -> /home/ralbright/data/benodb/benchmarks/scratch_100m/db

Benchmarks read them from the fast local disk. Call :func:`stage_data_dir`
before a run; the archive directory is copied to the local path (replacing the
symlink), verified, and the archive copy removed. On interpreter exit (normal,
exception, SIGTERM/SIGHUP, and Ctrl-C via ``atexit``) the table is copied back
to the archive path and the symlink is re-created, so the NVMe stays free
between runs.

This is the Python counterpart of ``benchmarks/data_stage.sh``; both use the
same hidden state file (``.<name>.bdb_archive_target`` next to the table) and
the ``BDB_STAGED_BY_PARENT`` environment variable so nested harnesses do not
restore a table that an outer script owns.
"""

from __future__ import annotations

import atexit
import os
import shutil
import signal
import subprocess
import sys

_STAGED: list[str] = []
_ATEXIT_INSTALLED = False
_SIGNALS_INSTALLED = False


def _norm_path(path: str) -> str:
    path = os.path.abspath(os.path.expanduser(str(path)))
    return path.rstrip("/") or "/"


def archive_state_file(path: str) -> str:
    path = _norm_path(path)
    parent, base = os.path.split(path)
    return os.path.join(parent, f".{base}.bdb_archive_target")


def _tree_stats(root: str) -> tuple[int, int]:
    """Return (file count, total bytes) for the regular files under ``root``."""
    count = 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
                count += 1
            except OSError:
                pass
    return count, total


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _in_parent_staged(path: str) -> bool:
    entries = os.environ.get("BDB_STAGED_BY_PARENT", "")
    return path in [entry for entry in entries.split(":") if entry]


def _mark_parent_staged(path: str) -> None:
    if _in_parent_staged(path):
        return
    entries = os.environ.get("BDB_STAGED_BY_PARENT", "")
    os.environ["BDB_STAGED_BY_PARENT"] = f"{entries}:{path}" if entries else path


def _install_atexit() -> None:
    global _ATEXIT_INSTALLED
    if not _ATEXIT_INSTALLED:
        atexit.register(restore_staged_data)
        _ATEXIT_INSTALLED = True


def _handle_signal(signum, _frame) -> None:
    restore_staged_data()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _install_signal_handlers() -> None:
    global _SIGNALS_INSTALLED
    if _SIGNALS_INSTALLED:
        return
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            if signal.getsignal(sig) in (signal.SIG_DFL, None):
                signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass
    _SIGNALS_INSTALLED = True


def _register(path: str) -> None:
    if path not in _STAGED:
        _STAGED.append(path)
    _mark_parent_staged(path)
    _install_atexit()
    _install_signal_handlers()


def stage_data_dir(path: str, verbose: bool = True) -> str | None:
    """Stage a symlinked table back to local disk for this run.

    Returns the archive path when the table is staged (or was already staged
    by this process), or ``None`` when there is nothing to do (already local,
    not created yet, or staged by a parent process).
    """
    path = _norm_path(path)
    state = archive_state_file(path)

    if _in_parent_staged(path):
        return None

    if os.path.islink(path):
        target = os.path.realpath(path)
        if not os.path.isdir(target):
            raise RuntimeError(f"{path} -> {target} is not a directory")
        parent = os.path.dirname(path)
        base = os.path.basename(path)
        need = _tree_stats(target)[1]
        free = shutil.disk_usage(parent).free
        if free < need:
            raise RuntimeError(
                f"not enough local space for {path}: need {need} bytes, have {free}"
            )
        tmp = os.path.join(parent, f".{base}.staging.{os.getpid()}")
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        if verbose:
            print(f"[data_stage] staging {path} from {target} ...", flush=True)
        try:
            _run(["cp", "-a", "--", target, tmp])
            src_stats = _tree_stats(target)
            dst_stats = _tree_stats(tmp)
            if src_stats != dst_stats:
                raise RuntimeError(
                    f"verification failed for {path}: {src_stats} vs {dst_stats}"
                )
            os.unlink(path)
            os.rename(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                shutil.rmtree(tmp, ignore_errors=True)
            raise
        with open(state, "w", encoding="utf-8") as fh:
            fh.write(target + "\n")
        _register(path)
        shutil.rmtree(target, ignore_errors=True)
        if verbose:
            print(f"[data_stage] staged {path} (archive: {target})", flush=True)
        return target

    if os.path.isdir(path) and os.path.isfile(state):
        if path not in _STAGED:
            _register(path)
            if verbose:
                with open(state, "r", encoding="utf-8") as fh:
                    target = fh.read().strip()
                print(
                    f"[data_stage] {path} already staged (archive: {target}); "
                    "will restore on exit",
                    flush=True,
                )
        with open(state, "r", encoding="utf-8") as fh:
            return fh.read().strip()

    return None


def restore_data_dir(path: str, verbose: bool = True) -> bool:
    """Move a staged table back to its archive path and restore the symlink."""
    path = _norm_path(path)
    state = archive_state_file(path)
    if not os.path.isfile(state):
        return False
    with open(state, "r", encoding="utf-8") as fh:
        target = fh.read().strip()
    if os.path.islink(path):
        os.remove(state)
        return True
    if not os.path.isdir(path):
        print(
            f"[data_stage] WARNING: {path} is gone; dropping archive state for {target}",
            file=sys.stderr,
            flush=True,
        )
        os.remove(state)
        return True
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = os.path.join(
        os.path.dirname(target),
        f".{os.path.basename(target)}.restoring.{os.getpid()}",
    )
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    if verbose:
        print(f"[data_stage] restoring {path} -> {target} ...", flush=True)
    try:
        _run(["cp", "-a", "--", path, tmp])
        if _tree_stats(path) != _tree_stats(tmp):
            raise RuntimeError(f"restore verification failed for {path}")
        shutil.rmtree(path)
        if os.path.isdir(target):
            shutil.rmtree(target)
        os.rename(tmp, target)
        os.symlink(target, path)
    except Exception:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    os.remove(state)
    if verbose:
        print(f"[data_stage] restored {path} -> {target}", flush=True)
    return True


def restore_staged_data(verbose: bool = True) -> None:
    """Restore every table staged by this process."""
    global _STAGED
    paths = list(_STAGED)
    _STAGED = []
    for path in paths:
        try:
            restore_data_dir(path, verbose=verbose)
        except Exception as exc:  # keep restoring the rest
            print(
                f"[data_stage] ERROR restoring {path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
