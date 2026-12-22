#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! BenoDB MCP Core Library
//!
//! Provides the reusable Model Context Protocol (MCP) server engine for BenoDB,
//! supporting extensible tool registries, custom table schemas, and pluggable
//! file extractors for domain verticals (Finance, Healthcare, Legal, etc.).

pub mod cli;
pub mod embedding;
pub mod ingest_formats;
pub mod protocol;
pub mod server;

pub use benodb::core::catalog::{
    CATALOG_POLICY_FILE, CatalogPolicy, IMMUTABLE_SYSTEM_SCHEMAS, get_catalog_policy,
    lock_catalog_read_only, resolve_permissions_for_untrusted_connector, set_catalog_policy,
    set_catalog_schema_access,
};
pub use protocol::{JsonRpcRequest, JsonRpcResponse};
pub use server::{
    CustomSchemaResolver, McpExtension, McpServer, McpServerConfig, SCRATCH_SCHEMA,
    SchemaPermissions, resolve_default_warehouse, validate_local_path,
};
