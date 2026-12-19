# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""Gateway parity — the MCP server and the REST search gateway.

Surfaces covered here (the SQL/Python/JNI contract lives in
`test_surface_parity.py`, `test_function_parity.py` and `test_jni_parity.py`):

* **MCP** (`contrib/benodb-mcp`): the tools advertised by `tools/list` are
  exactly the tools handled by `tools/call`; the MCP guide documents exactly
  that set; writes go through the catalog-policy guard.
* **REST search gateway** (`contrib/benodb-search`): every OpenSearch/ES route
  and every Qdrant route implemented in the daemon is documented in its
  compatibility matrix, and the core search capabilities (BM25, kNN vector,
  hybrid RRF, graph-scoped search, cluster rebuild / warmup) are wired in.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
MCP_SERVER = ROOT / "contrib" / "benodb-mcp" / "src" / "server.rs"
MCP_DOC = ROOT / "docs" / "integrations" / "MCP.md"
SEARCH_MAIN = ROOT / "contrib" / "benodb-search" / "src" / "main.rs"
SEARCH_HANDLERS = ROOT / "contrib" / "benodb-search" / "src" / "handlers"
QDRANT_ROUTER = SEARCH_HANDLERS / "qdrant.rs"
ES_DOC = ROOT / "docs" / "OPENSEARCH_COMPATIBILITY.md"
QDRANT_DOC = ROOT / "docs" / "QDRANT_COMPATIBILITY.md"

# The engine-facing MCP tool surface (the agent-facing contract).
EXPECTED_MCP_TOOLS = {
    "execute_sql",
    "create_scratch_table",
    "export_table",
    "list_graph_tables",
    "subscribe_events",
    "list_embedding_models",
    "hybrid_search",
    "graph_rag_search",
    "store_memory",
    "recall_memory",
    "ingest_records",
    "ingest_file",
}


# ---------------------------------------------------------------------------
# MCP tool contract
# ---------------------------------------------------------------------------


def mcp_declared_tools():
    """Tool names advertised by `tools/list`."""
    src = MCP_SERVER.read_text()
    start = src.index('"tools/list" =>')
    end = src.index('"tools/call" =>', start)
    return set(re.findall(r'"name":\s*"([a-z_0-9]+)"', src[start:end]))


def mcp_handled_tools():
    """Tool names handled by `tools/call`."""
    src = MCP_SERVER.read_text()
    start = src.index('"tools/call" =>')
    end = src.index('Unknown tool:', start)
    body = src[start:end]
    return set(re.findall(r'^\s{20}"([a-z_0-9]+)"\s*=>', body, re.M))


def mcp_documented_tools():
    """Tool names in the `## Exposed MCP Tools` table of the MCP guide."""
    doc = MCP_DOC.read_text()
    section = doc.split("## Exposed MCP Tools", 1)[1].split("### Resources", 1)[0]
    return set(re.findall(r"^\|\s*`([a-z_0-9]+)`", section, re.M))


def test_mcp_declared_and_handled_tools_agree():
    declared = mcp_declared_tools()
    handled = mcp_handled_tools()
    assert declared == EXPECTED_MCP_TOOLS, (
        f"MCP tools/list drifted: {sorted(declared ^ EXPECTED_MCP_TOOLS)}"
    )
    assert declared == handled, (
        "MCP tools/list and tools/call disagree: "
        f"declared-only={sorted(declared - handled)} handled-only={sorted(handled - declared)}"
    )


def test_mcp_tools_are_documented():
    declared = mcp_declared_tools()
    documented = mcp_documented_tools()
    assert documented == declared, (
        "MCP guide tool table is out of date: "
        f"undocumented={sorted(declared - documented)} stale={sorted(documented - declared)}"
    )


def test_mcp_writes_are_policy_guarded():
    """The MCP server is an untrusted connector: writes must go through the
    catalog-policy guard, like the search gateway."""
    src = MCP_SERVER.read_text()
    assert "guard_schema_writes" in src
    assert "self.permissions()" in src


# ---------------------------------------------------------------------------
# Search gateway: routes <-> compatibility docs
# ---------------------------------------------------------------------------


def _norm_path(p):
    p = re.sub(r"\{[^}]+\}", "X", p)
    p = re.sub(r":[A-Za-z_]+", "X", p)
    p = p.split("?", 1)[0]
    return p.rstrip("/") or "/"


def _routes(src, anchor):
    start = src.index(anchor)
    return re.findall(r"\.route\(\s*\"([^\"]+)\"", src[start : start + 20_000])


def _doc_paths(doc):
    """Normalized path templates documented in a compatibility matrix.

    Backticked tokens starting with `/` are paths; `METHOD /path` prefixes are
    stripped; `*` suffixes stay as wildcards (`/_nodes*`).
    """
    paths = set()
    for m in re.finditer(r"`([^`]+)`", doc):
        for tok in m.group(1).split():
            if tok.startswith("/"):
                norm = _norm_path(tok)
                if norm.endswith("*"):
                    paths.add(norm)
                else:
                    paths.add(norm)
    return paths


def _documented(route, doc_paths):
    r = _norm_path(route)
    if r in doc_paths:
        return True
    for p in doc_paths:
        if p.endswith("*") and r.startswith(p[:-1]):
            return True
    return False


def test_search_gateway_es_routes_are_documented():
    src = SEARCH_MAIN.read_text()
    doc = _doc_paths(ES_DOC.read_text())
    routes = _routes(src, "Router::new()")
    missing = [r for r in routes if not _documented(r, doc)]
    assert not missing, (
        "OpenSearch gateway routes missing from docs/OPENSEARCH_COMPATIBILITY.md: "
        f"{sorted(missing)}"
    )




# ---------------------------------------------------------------------------
# Search gateway: core search capabilities are wired in
# ---------------------------------------------------------------------------


def test_search_gateway_exposes_core_search_capabilities():
    search = (SEARCH_HANDLERS / "search.rs").read_text()
    # ES query DSL: BM25 lexical, kNN vector, hybrid RRF.
    assert '"match_phrase"' in search
    assert '"knn"' in search
    assert "rrf" in search.lower()
    # Graph-scoped search delegates to the core graph operator.
    graph = (SEARCH_HANDLERS / "graph_search.rs").read_text()
    assert "graph_neighborhood" in graph
    # Index maintenance: cluster rebuild + warmup map to core table ops.
    indices = (SEARCH_HANDLERS / "indices.rs").read_text()
    assert "rebuild_cluster" in indices
    assert "warmup" in indices
    # Qdrant API: dense/sparse search + RRF fusion query.
    qdrant = QDRANT_ROUTER.read_text()
    assert "points/search" in qdrant
    assert "points/query" in qdrant
    assert "rrf" in qdrant.lower()


def test_search_gateway_enforces_catalog_policy():
    """The gateway is an untrusted connector: it computes SchemaPermissions
    from the catalog policy at startup (ADR / EMBEDDED_SECURITY)."""
    state = (ROOT / "contrib" / "benodb-search" / "src" / "state.rs").read_text()
    assert "SchemaPermissions" in state

def test_search_gateway_qdrant_routes_are_documented():
    src = QDRANT_ROUTER.read_text()
    doc = _doc_paths(QDRANT_DOC.read_text())
    routes = _routes(src, "pub fn router(")
    missing = [r for r in routes if not _documented(r, doc)]
    assert not missing, (
        "Qdrant gateway routes missing from docs/QDRANT_COMPATIBILITY.md: "
        f"{sorted(missing)}"
    )
