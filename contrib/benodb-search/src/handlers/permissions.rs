// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! `GET /_benodb/permissions` — the gateway's effective catalog-policy
//! permissions (#114).

use std::sync::Arc;

use axum::extract::State;
use axum::Json;

use crate::state::AppState;

/// `GET /_benodb/permissions` returns the effective permissions this gateway
/// enforces (derived from `.benodb-policy.json` at startup), so operators and
/// clients can tell why an index is read-only or unreachable instead of
/// seeing a 403 with no way to inspect the policy.
pub async fn get_permissions(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "permissions": state.permissions.effective_permissions_json(),
        "read_only": state.is_read_only(),
    }))
}
