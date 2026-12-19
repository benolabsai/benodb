# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""JNI bridge parity — the native contract behind the JVM connectors.

Two invariants, both machine-checked against the sources:

1. **Declarations and exports agree.** Every `native` method declared in the
   Trino Java bridge or the Spark Scala bridge must have a matching
   `Java_com_benodb_<package>_<Class>_<method>` export in `src/core/ffi.rs`
   (a missing symbol is an `UnsatisfiedLinkError` at runtime), and every Rust
   JNI export must be declared by a connector (no dead exports).

2. **The two connectors expose the same JNI operation set**, apart from the
   documented connector-specific paths:
   * Trino-only: its split/file-session readers and hybrid-search splits
     (`hybridSearch`, `openFileSession`, `readFileSessionBatch`,
     `closeFileSession`, `openQueryMulti`);
   * Spark-only: its DSv2 write path and per-file PartitionReader/
     scan-builder splits (`writeMode`, `stageDataFiles`, `stageBatch`,
     `commitStaged`, `commitStagedEntries`, `discardStaged`, `listDataFiles`,
     `openSession`, `readBatch`, `closeSession`).

Every other engine capability reaches both connectors through `openQuery`
(SQL: UDFs, DDL, `ALTER TABLE ... EXECUTE <action>`, `AS OF` time travel), so
the SQL surface is covered by `test_function_parity.py` and
`test_surface_parity.py`; this file covers the native bridge itself.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
FFI = ROOT / "src" / "core" / "ffi.rs"
TRINO_JAVA = ROOT / "trino-benodb" / "src" / "main" / "java" / "com" / "benodb" / "trino"
SPARK_SCALA = ROOT / "spark-benodb" / "src" / "main" / "scala"

JAVA_NATIVE_RE = re.compile(
    r"public\s+static\s+native\s+[\w\[\]<>., ]+?\s+(\w+)\s*\("
)
SCALA_NATIVE_RE = re.compile(r"@native\s+def\s+(\w+)")
SCALA_DECL_RE = re.compile(
    r"^\s*(?:final\s+|sealed\s+|abstract\s+)?(?:class|object|trait)\s+(\w+)"
)
SCALA_PACKAGE_RE = re.compile(r"^\s*package\s+([\w.]+)")
EXPORT_RE = re.compile(r"fn\s+Java_com_benodb_([A-Za-z0-9_]+)\s*\(")

# Connector-specific native paths (see the module docstring).
TRINO_ONLY = {
    "hybridSearch",
    "openFileSession",
    "readFileSessionBatch",
    "closeFileSession",
    "openQueryMulti",
}
SPARK_ONLY = {
    "writeMode",
    "stageDataFiles",
    "stageBatch",
    "commitStaged",
    "commitStagedEntries",
    "discardStaged",
    "listDataFiles",
    "openSession",
    "readBatch",
    "closeSession",
}


def rust_exports():
    """The JNI symbol suffixes exported from `src/core/ffi.rs`."""
    return set(EXPORT_RE.findall(FFI.read_text()))


def trino_natives():
    """`{symbol_suffix: method}` for every native declared in the Trino Java."""
    out = {}
    for path in sorted(TRINO_JAVA.rglob("*.java")):
        cls = path.stem
        for m in JAVA_NATIVE_RE.finditer(path.read_text()):
            method = m.group(1)
            out[f"trino_{cls}_{method}"] = method
    return out


def spark_natives():
    """`{symbol_suffix: method}` for every `@native def` in the Spark Scala."""
    out = {}
    for path in sorted(SPARK_SCALA.rglob("*.scala")):
        pkg = None
        enclosing = None
        for line in path.read_text().splitlines():
            m = SCALA_PACKAGE_RE.match(line)
            if m:
                pkg = m.group(1)
                continue
            m = SCALA_DECL_RE.match(line)
            if m:
                enclosing = m.group(1)
                continue
            m = SCALA_NATIVE_RE.search(line)
            if m and pkg and enclosing:
                method = m.group(1)
                pkg_rest = pkg.removeprefix("com.benodb.")
                suffix = f"{pkg_rest.replace('.', '_')}_{enclosing}_{method}"
                out[suffix] = method
    return out


# ---------------------------------------------------------------------------
# 1. Declarations <-> Rust exports
# ---------------------------------------------------------------------------


def test_every_declared_native_has_a_rust_export():
    exports = rust_exports()
    declared = {**trino_natives(), **spark_natives()}
    missing = sorted(s for s in declared if s not in exports)
    assert not missing, (
        "native methods declared by the JVM connectors have no "
        f"`Java_com_benodb_*` export in src/core/ffi.rs: {missing}"
    )


def test_every_rust_jni_export_is_declared_by_a_connector():
    exports = rust_exports()
    declared = set(trino_natives()) | set(spark_natives())
    dead = sorted(s for s in exports if s not in declared)
    assert not dead, (
        "JNI exports in src/core/ffi.rs are not declared by any connector "
        f"native (dead or renamed symbol): {dead}"
    )


# ---------------------------------------------------------------------------
# 2. Trino <-> Spark bridge operation parity
# ---------------------------------------------------------------------------


def test_connector_native_operation_sets_match():
    """Both JVM connectors expose the same JNI operation set, modulo the
    documented connector-specific paths."""
    trino_ops = set(trino_natives().values())
    spark_ops = set(spark_natives().values())
    assert trino_ops - spark_ops == TRINO_ONLY, (
        f"Trino-only JNI ops drifted: {sorted(trino_ops - spark_ops)} "
        f"(expected {sorted(TRINO_ONLY)})"
    )
    assert spark_ops - trino_ops == SPARK_ONLY, (
        f"Spark-only JNI ops drifted: {sorted(spark_ops - trino_ops)} "
        f"(expected {sorted(SPARK_ONLY)})"
    )


def test_gpu_pool_and_batch_delete_are_on_both_connectors():
    """Spot-check the two ops that recently had one-sided bindings."""
    trino_ops = set(trino_natives().values())
    spark_ops = set(spark_natives().values())
    for op in ("setGpuContext", "setGpuDevicePool", "deleteRows", "deleteRowsBatch"):
        assert op in trino_ops, f"Trino bridge is missing '{op}'"
        assert op in spark_ops, f"Spark bridge is missing '{op}'"

