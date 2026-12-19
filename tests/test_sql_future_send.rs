// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! The engine SQL entry points must return `Send` futures: the network
//! connectors (MCP SSE handler, Flight SQL) await them inside tasks that must
//! be `Send`.

use benodb::core::sql::session::BenoDbSession;
use benodb::Table;

fn assert_send<T: Send>(_: T) {}

#[test]
fn session_sql_futures_are_send() {
    let session = BenoDbSession::new(None);
    assert_send(session.sql("select 1"));
    assert_send(session.sql_to_df("select 1"));
}

#[allow(dead_code)]
fn repair_future_is_send(table: &Table) {
    assert_send(table.repair_async());
}
