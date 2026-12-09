#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use anyhow::Result;
use benodb_mcp::{resolve_default_warehouse, McpServer, McpServerConfig};
use tracing::{info, Level};
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();

    // Initialize structured logging to STDERR (stdout is reserved for MCP JSON-RPC
    // messages). A one shot subcommand logs at info; the server logs at debug.
    let level = if benodb_mcp::cli::is_subcommand(&args) {
        Level::INFO
    } else {
        Level::DEBUG
    };
    let subscriber = FmtSubscriber::builder()
        .with_writer(std::io::stderr)
        .with_max_level(level)
        .finish();
    let _ = tracing::subscriber::set_global_default(subscriber);

    info!("BenoDB MCP Server initializing...");

    // `ingest-repo`, `ingest-json`, `ingest-session`, `seed-model`, `log-tool`
    // and `help` are subcommands of this binary; anything else is the server.
    if let Some(result) = benodb_mcp::cli::run_if_subcommand(&args).await {
        return result;
    }

    if args.iter().any(|a| a == "--help" || a == "-h") {
        eprintln!(
            "BenoDB Model Context Protocol (MCP) Server\n\n\
            USAGE:\n    \
                benodb-mcp [OPTIONS]            run the MCP server\n    \
                benodb-mcp <SUBCOMMAND>         run an ingestion or hook helper\n    \
                benodb-mcp help                 list the subcommands\n\n\
            OPTIONS:\n    \
                --transport <stdio|sse>         MCP transport (default: stdio)\n    \
                --bind <ADDR:PORT>              Listen address for --transport sse (default: 127.0.0.1:8080)\n    \
                --warehouse <PATH>              Persistent local warehouse path for Iceberg tables\n    \
                --readwrite-schemas <SCHEMAS>   Comma-separated list of writable schemas (default: scratch)\n    \
                --readonly-schemas <SCHEMAS>    Comma-separated list of read-only schemas\n    \
                --default-write-schema <SCHEMA> Default schema for unqualified table creations\n    \
                --ephemeral                     Use ephemeral temporary directory for this session\n    \
                --config <JSON_STRING>          Full JSON configuration string\n    \
                --config-file <PATH>            Path to JSON configuration file\n    \
                --embedding-model <HF_ID>       Local Hugging Face model (default: BAAI/bge-small-en-v1.5)\n    \
                --embedding-provider <P>        local | http | none (default: local unless a URL is set)\n    \
                --embedding-cache-dir <PATH>    Private model cache (default: <data-dir>/models)\n    \
                --embedding-url <URL>           Ollama / OpenAI-compatible / TEI endpoint\n    \
                --embedding-api-key <KEY>       Bearer token for the embedding endpoint\n    \
                --embedding-batch-size <N>      Candle inference batch size (default: 16)\n    \
                --embedding-max-length <N>      Tokenizer truncation length (default: 512)\n    \
                --embedding-dim <N>             Optional vector-dimension override (MRL)\n    \
                --no-embeddings                 Disable embedding generation entirely\n    \
                -h, --help                      Print this help message\n\n\
            ENVIRONMENT VARIABLES:\n    \
                BDB_WAREHOUSE                  Local warehouse path\n    \
                BDB_READWRITE_SCHEMAS          Comma-separated list of writable schemas\n    \
                BDB_READONLY_SCHEMAS           Comma-separated list of read-only schemas\n    \
                BDB_DEFAULT_WRITE_SCHEMA       Default schema for writes\n    \
                BDB_EPHEMERAL                  Set to 1 or true for ephemeral mode\n    \
                BDB_MCP_CONFIG                 JSON string with full server configuration\n    \
                BDB_EMBEDDING_PROVIDER         local | http | none\n    \
                BDB_EMBEDDING_MODEL            Hugging Face model id (default: BAAI/bge-small-en-v1.5)\n    \
                BDB_EMBEDDING_CACHE_DIR        Private model cache directory\n    \
                BDB_EMBEDDING_URL              HTTP embedding endpoint\n    \
                BDB_EMBEDDING_API_KEY          Bearer token for the HTTP endpoint\n    \
                BDB_EMBEDDING_BATCH_SIZE       Candle batch size\n    \
                BDB_EMBEDDING_MAX_LENGTH       Tokenizer truncation length\n    \
                BDB_EMBEDDING_QUERY_PREFIX     Override the query instruction prefix\n    \
                BDB_EMBEDDING_DOCUMENT_PREFIX  Override the document instruction prefix\n"
        );
        return Ok(());
    }

    // Transport flags are consumed here (not by the config resolver): they are
    // server-level, not warehouse/embedding settings.
    let transport = arg_or_env(&args, "--transport", "BDB_MCP_TRANSPORT", "stdio");
    let bind = arg_or_env(&args, "--bind", "BDB_MCP_BIND", "127.0.0.1:8080");
    let config_args: Vec<String> = strip_transport_args(&args);

    let mut config = McpServerConfig::resolve_from_args_and_env(&config_args)?;

    if config.warehouse.is_none() && !config.ephemeral.unwrap_or(false) {
        let warehouse_path = resolve_default_warehouse();
        config.warehouse = Some(warehouse_path.clone());
        info!("Defaulted warehouse path to: {}", warehouse_path);
    }

    let mcp_server = McpServer::with_config(config);
    if transport.eq_ignore_ascii_case("sse") || transport.eq_ignore_ascii_case("http") {
        let server = std::sync::Arc::new(mcp_server);
        server.run_sse(&bind).await?;
    } else if transport.eq_ignore_ascii_case("stdio") {
        mcp_server.run().await?;
    } else {
        anyhow::bail!("unknown --transport '{transport}'; expected stdio or sse");
    }

    info!("Server loop exited");

    Ok(())
}

/// Value of `--flag` if present, else the environment variable, else the default.
fn arg_or_env(args: &[String], flag: &str, env: &str, default: &str) -> String {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            if let Some(value) = iter.next() {
                return value.clone();
            }
        }
    }
    std::env::var(env).unwrap_or_else(|_| default.to_string())
}

/// Drop `--transport`/`--bind` and their values so the config resolver never
/// sees server-level flags it does not know about.
fn strip_transport_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--transport" || arg == "--bind" {
            let _ = iter.next();
            continue;
        }
        out.push(arg.clone());
    }
    out
}
