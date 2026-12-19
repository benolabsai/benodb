# Copyright (c) 2026 Richard Albright and BenoDB Contributors.

"""Flight SQL parity — the Arrow Flight SQL gateway (`server/flight_sql`).

Flight SQL is the network SQL surface. It must:

* inherit the engine SQL contract (UDFs, DDL, `ALTER TABLE ... EXECUTE`
  actions, `AS OF` time travel, graph table functions) by delegating every
  statement to the engine session — never a private reimplementation;
* implement the standard Flight SQL RPC surface drivers expect (catalogs,
  schemas, tables, table types, sql_info, primary/exported/imported keys,
  cross-reference, XDBC type info, prepared statements, transactions,
  statement update / prepared update / statement ingest);
* guard every mutation with `require_write_access` (`BDB_FLIGHT_READ_ONLY` +
  RBAC `Write` action);
* expose the BenoDB extensions the other surfaces have: the `benodb.Subscribe`
  change-feed ticket and the `rebuild_cluster_index` / `warmup` maintenance
  actions;
* document all of the above in `docs/integrations/FLIGHT_SQL.md`.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SERVER = ROOT / "server" / "flight_sql" / "src" / "server.rs"
DOC = ROOT / "docs" / "integrations" / "FLIGHT_SQL.md"

REQUIRED_RPCS = {
    # queries & prepared statements
    "get_flight_info_statement",
    "do_get_statement",
    "get_flight_info_prepared_statement",
    "do_get_prepared_statement",
    "do_action_create_prepared_statement",
    "do_action_close_prepared_statement",
    # metadata
    "get_flight_info_catalogs",
    "do_get_catalogs",
    "get_flight_info_schemas",
    "do_get_schemas",
    "get_flight_info_tables",
    "do_get_tables",
    "get_flight_info_table_types",
    "do_get_table_types",
    "get_flight_info_sql_info",
    "do_get_sql_info",
    "get_flight_info_primary_keys",
    "do_get_primary_keys",
    "get_flight_info_exported_keys",
    "do_get_exported_keys",
    "get_flight_info_imported_keys",
    "do_get_imported_keys",
    "get_flight_info_cross_reference",
    "do_get_cross_reference",
    "get_flight_info_xdbc_type_info",
    "do_get_xdbc_type_info",
    # writes & ingest
    "do_put_statement_update",
    "do_put_prepared_statement_update",
    "do_put_statement_ingest",
    # transactions
    "do_action_begin_transaction",
    "do_action_end_transaction",
    # BenoDB extensions
    "do_action_fallback",
    "do_get_fallback",
    "do_exchange_fallback",
    "get_flight_info_fallback",
}

# Custom action names the fallback dispatcher handles (lower-cased).
EXPECTED_ACTIONS = {
    "rebuild_cluster_index",
    "rebuildclusterindex",
    "warmup",
}


def server_src():
    return SERVER.read_text()


def test_flight_implements_the_flight_sql_rpc_surface():
    src = server_src()
    defined = set(re.findall(r"async fn ([a-z_0-9]+)\s*\(", src))
    missing = sorted(REQUIRED_RPCS - defined)
    assert not missing, f"Flight SQL service is missing RPC methods: {missing}"


def test_flight_delegates_to_the_engine_session():
    """Flight must execute through the engine session (SQL contract) — the
    same `BenoDbSession` the Python/dbt/MCP surfaces use."""
    src = server_src()
    assert "BenoDbSession" in src
    # every statement goes through the engine session's DataFusion planner
    assert ".sql_to_df(" in src


def test_flight_custom_actions_match_expectations():
    src = server_src()
    start = src.index("async fn do_action_fallback")
    end = src.index("async fn do_action_begin_transaction", start)
    body = src[start:end]
    handled = set(re.findall(r'lower\s*==\s*"([a-z_]+)"', body))
    assert handled == EXPECTED_ACTIONS, (
        f"Flight custom actions drifted: {sorted(handled ^ EXPECTED_ACTIONS)}"
    )
    # ADBC autocommit uses `.contains("autocommit")` rather than equality.
    assert 'contains("autocommit")' in body


def test_flight_subscribe_ticket_is_wired():
    src = server_src()
    assert 'const SUBSCRIBE_TYPE_URL: &str = "type.googleapis.com/benodb.Subscribe";' in src
    assert "SubscribeRequest" in src
    # Continuous streaming (#117): follow mode + DoExchange share the subscription stream.
    assert "follow" in src
    assert "subscribe_flight_stream" in src
    assert "do_exchange_fallback" in src


def test_flight_mutations_are_guarded():
    src = server_src()
    assert src.count("require_write_access(&request)?") >= 10, (
        "write paths must be guarded by require_write_access"
    )
    assert "BDB_FLIGHT_READ_ONLY" in src
    assert "Action::Write" in src


def test_flight_docs_document_the_surface():
    doc = DOC.read_text().lower()
    for topic in [
        "benodb.subscribe",
        "rebuild_cluster_index",
        "warmup",
        "prepared statements",
        "transactions",
        "primary keys",
        "statement ingest",
        "bdb_flight_read_only",
        "setautocommit",
    ]:
        assert topic in doc, f"docs/integrations/FLIGHT_SQL.md does not document '{topic}'"
