// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Subcommands of the `benodb-mcp` binary.
//!
//! The binary is one artifact: the MCP server runs when no subcommand is given,
//! and the ingestion and hook helpers are subcommands of the same binary, so a
//! deployment has one thing to install, one embedding implementation, and one
//! model cache.
//!
//! Every write goes through the engine's `Table` API with a typed
//! `FixedSizeList<Float32>` embedding column. The MCP `ingest_records` tool can
//! only carry embeddings as JSON text, so a CLI that went through it would
//! reproduce that limitation and pay a parse per row on every later query.
//!
//! The embedding model is pluggable. The subcommands read the same
//! `EmbeddingConfig` the server reads, so `local` (in-process Candle), `http`
//! (Ollama, Text Embeddings Inference, or any OpenAI compatible endpoint), and
//! `none` are all first class, and `--embedding-provider`, `--embedding-url`,
//! `--embedding-api-key`, and the `BDB_EMBEDDING_*` variables all feed it.

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int64Builder, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::embedding::{EmbeddingConfig, EmbeddingProvider, LocalEmbedder};
use crate::server::{resolve_default_warehouse, validate_local_path, McpServerConfig};

/// Default extensions ingested from a repository.
const DEFAULT_EXTENSIONS: &[&str] = &[
    "md", "markdown", "rst", "txt", "py", "rs", "ts", "tsx", "js", "jsx", "go", "java", "kt", "c",
    "h", "cpp", "hpp", "rb", "php", "scala", "swift", "sql", "toml", "yaml", "yml", "json", "sh",
    "zsh", "proto", "tf",
];

/// Directories never walked.
const DEFAULT_EXCLUDES: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "target",
    "dist",
    "build",
    "out",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".next",
    ".cache",
    "vendor",
];

const EMBEDDING_FIELD: &str = "embedding";

/// The one document schema used by every ingestion subcommand. Columns a source
/// does not populate stay null.
fn documents_schema(dim: usize) -> Arc<Schema> {
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("path", DataType::Utf8, true),
        Field::new("sha", DataType::Utf8, true),
        Field::new("title", DataType::Utf8, true),
        Field::new("state", DataType::Utf8, true),
        Field::new("author", DataType::Utf8, true),
        Field::new("created", DataType::Utf8, true),
        Field::new("updated", DataType::Utf8, true),
        Field::new("start_line", DataType::Int64, true),
        Field::new("end_line", DataType::Int64, true),
        Field::new("content", DataType::Utf8, false),
        Field::new(
            EMBEDDING_FIELD,
            DataType::FixedSizeList(item, dim as i32),
            false,
        ),
    ]))
}

/// One chunk before embedding.
#[derive(Debug, Clone, Default)]
struct Doc {
    id: String,
    kind: String,
    path: Option<String>,
    sha: Option<String>,
    title: Option<String>,
    state: Option<String>,
    author: Option<String>,
    created: Option<String>,
    updated: Option<String>,
    start_line: Option<i64>,
    end_line: Option<i64>,
    content: String,
}

/// Parsed `--flag value` pairs and boolean flags.
struct Cmd {
    name: String,
    positional: Vec<String>,
    flags: HashMap<String, Vec<String>>,
}

impl Cmd {
    /// Boolean flags take no value, so the next token is never consumed for them.
    const BOOLEAN_FLAGS: &'static [&'static str] = &[
        "--dry-run",
        "--all",
        "--hook",
        "--no-embeddings",
        "--force",
        "--print-path",
        "--quiet",
        "--help",
        "-h",
    ];

    fn parse(argv: &[String]) -> Self {
        let mut name = String::new();
        let mut positional = Vec::new();
        let mut flags: HashMap<String, Vec<String>> = HashMap::new();
        let mut iter = argv.iter().skip(1).peekable();
        while let Some(arg) = iter.next() {
            if arg.starts_with("--") || arg == "-h" {
                if Self::BOOLEAN_FLAGS.contains(&arg.as_str()) {
                    flags.entry(arg.clone()).or_default().push(String::new());
                    continue;
                }
                let key = arg.clone();
                let value = iter.next().cloned().unwrap_or_default();
                flags.entry(key).or_default().push(value);
                continue;
            }
            if name.is_empty() {
                name = arg.clone();
            } else {
                positional.push(arg.clone());
            }
        }
        Self {
            name,
            positional,
            flags,
        }
    }

    fn value(&self, key: &str) -> Option<&str> {
        self.flags
            .get(key)
            .and_then(|values| values.first())
            .map(String::as_str)
    }

    fn string(&self, key: &str, default: &str) -> String {
        self.value(key).unwrap_or(default).to_string()
    }

    fn usize_flag(&self, key: &str, default: usize) -> usize {
        self.value(key)
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(default)
    }

    fn csv(&self, key: &str, default: &[&str]) -> Vec<String> {
        match self.value(key) {
            Some(raw) => raw
                .split(',')
                .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect(),
            None => default.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn has(&self, key: &str) -> bool {
        self.flags.contains_key(key)
    }
}

/// Entry point used by `main`. Returns `None` when the arguments describe the
/// server rather than a subcommand.
///
/// Async on purpose: `main` is a `#[tokio::main]` function, and building a
/// second runtime inside it panics with "Cannot start a runtime from within a
/// runtime".
/// Whether `argv` names a subcommand, which `main` uses to pick a quieter log
/// level: the server logs at debug, a one shot ingest should not.
pub fn is_subcommand(argv: &[String]) -> bool {
    matches!(
        argv.get(1).map(String::as_str),
        Some("ingest-repo" | "ingest-json" | "ingest-session" | "seed-model" | "log-tool" | "help")
    )
}

pub async fn run_if_subcommand(argv: &[String]) -> Option<Result<()>> {
    let cmd = Cmd::parse(argv);
    match cmd.name.as_str() {
        "ingest-repo" => Some(ingest_repo(&cmd).await),
        "ingest-json" => Some(ingest_json(&cmd).await),
        "ingest-session" => Some(ingest_session(&cmd).await),
        "seed-model" => Some(seed_model(&cmd).await),
        "log-tool" => Some(run_log_tool(&cmd)),
        "help" => {
            print_help();
            Some(Ok(()))
        }
        _ => None,
    }
}

fn print_help() {
    eprintln!(
        "benodb-mcp subcommands\n\n\
        USAGE:\n    \
            benodb-mcp <SUBCOMMAND> [OPTIONS]\n\n    \
            benodb-mcp                              run the MCP server (default)\n\n\
        SUBCOMMANDS:\n    \
            ingest-repo <DIR>        chunk and embed a repository or docs tree\n    \
            ingest-json <FILE>       chunk and embed a GitHub issue or pull request export\n    \
            ingest-session <FILE>    chunk and embed a Claude Code transcript\n    \
            seed-model <HF_ID>       write a model into the Hugging Face cache layout\n    \
            log-tool                 append one MCP tool call from stdin to usage.jsonl\n\n\
        COMMON OPTIONS:\n    \
            --warehouse <DIR>        warehouse root (default: $BDB_WAREHOUSE or ~/.benodb/mcp_warehouse)\n    \
            --table <SCHEMA.TABLE>   destination table (default: code.docs)\n    \
            --model <HF_ID>          embedding model (default: BAAI/bge-small-en-v1.5)\n    \
            --cache-dir <DIR>        local model cache directory\n    \
            --embedding-provider <P> local | http | none (default: local, or http when a URL is set)\n    \
            --embedding-url <URL>    Ollama, TEI, or OpenAI compatible endpoint\n    \
            --embedding-api-key <K>  bearer token for the endpoint\n    \
            --embedding-batch-size <N> inputs per HTTP request (default: 16)\n    \
            --embedding-dim <N>      expected vector width; learned from the first batch otherwise\n    \
            --max-chars <N>          chunk size in characters (default: 1200)\n    \
            --batch <N>              rows per write (default: 128)\n    \
            --dry-run                report what would be written, write nothing\n"
    );
}

// ---------------------------------------------------------------------------
// Shared plumbing
// ---------------------------------------------------------------------------

fn warehouse_root(cmd: &Cmd) -> String {
    cmd.value("--warehouse")
        .map(|s| s.to_string())
        .or_else(|| std::env::var("BDB_WAREHOUSE").ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(resolve_default_warehouse)
}

fn table_uri(root: &str, table: &str) -> Result<String> {
    validate_local_path(root, "warehouse")?;
    let mut parts = table.split('.');
    let (schema, name) = match (parts.next(), parts.next(), parts.next()) {
        (Some(schema), Some(name), None) => (schema, name),
        // A bare name lands in the default schema.
        (Some(name), None, None) => ("code", name),
        _ => bail!("table '{table}' must be SCHEMA.TABLE using letters, digits, and underscores"),
    };
    if !is_identifier(schema) || !is_identifier(name) {
        bail!("table '{table}' must be SCHEMA.TABLE using letters, digits, and underscores");
    }
    let dir = Path::new(root).join(schema).join(name);
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir.to_string_lossy().to_string())
}

fn is_identifier(value: &str) -> bool {
    !value.is_empty() && value.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Builds the same `EmbeddingConfig` the server reads, then applies the
/// subcommand flags on top.
fn embedding_config(cmd: &Cmd) -> EmbeddingConfig {
    let mut config = McpServerConfig::resolve_from_args_and_env(&[])
        .ok()
        .and_then(|parsed| parsed.embedding)
        .unwrap_or_default();
    if let Some(model) = cmd.value("--model") {
        config.model = model.to_string();
    }
    if let Some(cache) = cmd.value("--cache-dir") {
        config.cache_dir = PathBuf::from(cache);
    }
    if let Some(provider) = cmd.value("--embedding-provider") {
        config.provider = match provider.to_ascii_lowercase().as_str() {
            "local" => Some(EmbeddingProvider::Local),
            "http" => Some(EmbeddingProvider::Http),
            "none" => Some(EmbeddingProvider::None),
            other => {
                eprintln!("ignoring unknown --embedding-provider '{other}'");
                None
            }
        };
    }
    if let Some(url) = cmd.value("--embedding-url") {
        config.url = Some(url.to_string());
    }
    if let Some(key) = cmd.value("--embedding-api-key") {
        config.api_key = Some(key.to_string());
    }
    if let Some(dim) = cmd
        .value("--embedding-dim")
        .and_then(|v| v.parse::<usize>().ok())
    {
        config.dim = Some(dim);
    }
    if let Some(len) = cmd
        .value("--embedding-max-length")
        .and_then(|v| v.parse::<usize>().ok())
    {
        config.max_length = len;
    }
    if let Some(size) = cmd
        .value("--embedding-batch-size")
        .and_then(|v| v.parse::<usize>().ok())
    {
        config.batch_size = size.max(1);
    }
    if cmd.has("--no-embeddings") {
        config.provider = Some(EmbeddingProvider::None);
    }
    config
}

/// Provider-agnostic embedder used by every ingestion subcommand.
///
/// The local arm holds one loaded Candle model behind a mutex, so a run pays the
/// load cost once. The HTTP arm applies the same document prefix the local
/// model applies, because an endpoint does not know a model's instruction
/// prefix. The vector width comes from the first batch for either arm, so an
/// OpenAI compatible endpoint needs no `--embedding-dim`.
struct Embedder {
    config: EmbeddingConfig,
    provider: EmbeddingProvider,
    local: Option<Arc<std::sync::Mutex<LocalEmbedder>>>,
    client: reqwest::Client,
    dim: Option<usize>,
}

impl Embedder {
    async fn new(mut config: EmbeddingConfig) -> Result<Self> {
        let provider = config.resolved_provider();
        if provider == EmbeddingProvider::None {
            bail!("embeddings are disabled; pass a model or an --embedding-url");
        }
        let mut dim = config.dim;
        let local = if provider == EmbeddingProvider::Local {
            let for_load = config.clone();
            let model = tokio::task::spawn_blocking(move || LocalEmbedder::load(&for_load))
                .await
                .context("embedding model load task panicked")??;
            dim = dim.or(Some(model.dim));
            config.dim = dim;
            Some(Arc::new(std::sync::Mutex::new(model)))
        } else {
            if config.url.as_deref().unwrap_or("").trim().is_empty() {
                bail!("--embedding-provider http needs --embedding-url or BDB_EMBEDDING_URL");
            }
            None
        };
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .context("building the HTTP embedding client")?;
        Ok(Self {
            config,
            provider,
            local,
            client,
            dim,
        })
    }

    /// Embeddings arrive from three providers, and only the local path knows
    /// its width up front, so the first vector of the first batch is the
    /// authority. Later batches must agree with it.
    async fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let vectors = match self.provider {
            EmbeddingProvider::Local => {
                let inner = self
                    .local
                    .clone()
                    .ok_or_else(|| anyhow!("the local embedder was not loaded"))?;
                let prefix = self.config.effective_document_prefix();
                let prefixed: Vec<String> =
                    texts.iter().map(|text| format!("{prefix}{text}")).collect();
                tokio::task::spawn_blocking(move || {
                    let mut guard = inner
                        .lock()
                        .map_err(|_| anyhow!("embedding model lock was poisoned"))?;
                    guard.embed_documents(&prefixed)
                })
                .await
                .context("embedding task panicked")??
            }
            EmbeddingProvider::Http => self.embed_http(texts).await?,
            EmbeddingProvider::None => Vec::new(),
        };
        if let Some(first) = vectors.first() {
            let width = first.len();
            match self.dim {
                Some(known) if known != width => {
                    bail!("the embedding provider returned {width} dims, the table expects {known}")
                }
                _ => self.dim = Some(width),
            }
            if vectors.iter().any(|vector| vector.len() != width) {
                bail!("the embedding provider returned inconsistent dimensions");
            }
        }
        Ok(vectors)
    }

    /// One small request, so a table can be created with the right vector width
    /// before the first batch is written.
    async fn resolve_dim(&mut self) -> Result<usize> {
        if let Some(dim) = self.dim {
            return Ok(dim);
        }
        let vectors = self.embed(vec!["dimension probe".to_string()]).await?;
        vectors
            .first()
            .map(|vector| vector.len())
            .ok_or_else(|| anyhow!("the embedding provider returned no vector"))
    }

    async fn embed_http(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let url = self.config.url.clone().unwrap_or_default();
        let prefix = self.config.effective_document_prefix();
        let inputs: Vec<String> = texts.iter().map(|text| format!("{prefix}{text}")).collect();

        // Ollama's original endpoint takes one input and answers one vector.
        if url.contains("/api/embeddings") && !url.contains("/api/embed") {
            let mut out = Vec::with_capacity(inputs.len());
            for input in inputs {
                let body = serde_json::json!({
                    "model": self.config.model,
                    "prompt": input,
                });
                let response = self.post_json(&url, body).await?;
                let vector = response
                    .get("embedding")
                    .cloned()
                    .ok_or_else(|| anyhow!("no embedding in the response from {url}"))?;
                out.push(parse_vector(&vector)?);
            }
            return Ok(out);
        }

        // Providers cap inputs per request (OpenAI allows thousands, DashScope's
        // Qwen embedding models allow ten), so split the write batch by the
        // embedding batch size instead of sending it whole.
        let per_request = self.config.batch_size.max(1);
        let mut out = Vec::with_capacity(inputs.len());
        for group in inputs.chunks(per_request) {
            let body = serde_json::json!({
                "model": self.config.model,
                "input": group,
            });
            let response = self.post_json(&url, body).await?;
            let mut vectors = Vec::with_capacity(group.len());
            if let Some(data) = response.get("data").and_then(|value| value.as_array()) {
                for item in data {
                    let vector = item.get("embedding").unwrap_or(item);
                    vectors.push(parse_vector(vector)?);
                }
            } else if let Some(list) = response
                .get("embeddings")
                .and_then(|value| value.as_array())
            {
                for item in list {
                    vectors.push(parse_vector(item)?);
                }
            } else if response.get("embedding").is_some() {
                vectors.push(parse_vector(&response)?);
            } else {
                bail!("unrecognized embedding response from {url}");
            }
            if vectors.len() != group.len() {
                bail!(
                    "{url} returned {} vectors for {} inputs; lower --embedding-batch-size",
                    vectors.len(),
                    group.len()
                );
            }
            out.extend(vectors);
        }
        Ok(out)
    }

    async fn post_json(&self, url: &str, body: serde_json::Value) -> Result<serde_json::Value> {
        let mut request = self.client.post(url).json(&body);
        if let Some(key) = self.config.api_key.as_deref() {
            request = request.bearer_auth(key);
        }
        let response = request
            .send()
            .await
            .with_context(|| format!("posting to {url}"))?;
        let status = response.status();
        if !status.is_success() {
            // Providers put the reason in the body ("batch size is invalid",
            // "model does not exist"); the status alone is not actionable.
            let detail = response
                .text()
                .await
                .unwrap_or_default()
                .trim()
                .chars()
                .take(300)
                .collect::<String>();
            bail!("the embedding endpoint {url} returned HTTP {status}: {detail}");
        }
        response
            .json()
            .await
            .with_context(|| format!("parsing the response from {url}"))
    }
}

fn parse_vector(value: &serde_json::Value) -> Result<Vec<f32>> {
    let array = value
        .as_array()
        .ok_or_else(|| anyhow!("an embedding is not a JSON array"))?;
    array
        .iter()
        .map(|element| {
            element
                .as_f64()
                .map(|number| number as f32)
                .ok_or_else(|| anyhow!("an embedding element is not a number"))
        })
        .collect()
}

async fn open_or_create(uri: &str, dim: Option<usize>) -> Result<benodb::Table> {
    let metadata = Path::new(uri).join("metadata");
    if metadata.is_dir() {
        benodb::core::table::TableBuilder::new(uri.to_string())
            .with_index_all(false)
            .build_async()
            .await
            .map_err(|e| anyhow!("opening {uri}: {e}"))
    } else {
        let dim = dim.ok_or_else(|| {
            anyhow!("cannot create {uri} before the embedding dimension is known")
        })?;
        benodb::Table::create_async(uri.to_string(), documents_schema(dim)).await
    }
}

/// `path -> sha` for every source file already in the table.
async fn ingested_sources(table: &benodb::Table) -> Result<HashMap<String, String>> {
    let batches = table
        .read_async(None, None, Some(&["path", "sha"]))
        .await
        .unwrap_or_default();
    let mut out = HashMap::new();
    for batch in batches {
        let path = batch.column_by_name("path");
        let sha = batch.column_by_name("sha");
        if let (Some(path), Some(sha)) = (path, sha) {
            let paths = arrow::array::as_string_array(path);
            let shas = arrow::array::as_string_array(sha);
            for row in 0..batch.num_rows() {
                if paths.is_valid(row) && shas.is_valid(row) {
                    out.insert(paths.value(row).to_string(), shas.value(row).to_string());
                }
            }
        }
    }
    Ok(out)
}

async fn delete_by_paths(table: &benodb::Table, paths: &[String]) -> Result<()> {
    for path in paths {
        let escaped = path.replace('\'', "''");
        table
            .delete_async(&format!("path = '{escaped}'"))
            .await
            .with_context(|| format!("deleting stale rows for {path}"))?;
    }
    Ok(())
}

fn batch_of(docs: &[Doc], vectors: &[Vec<f32>]) -> Result<RecordBatch> {
    let dim = vectors
        .first()
        .map(|vector| vector.len())
        .ok_or_else(|| anyhow!("no embeddings to write"))?;
    if docs.len() != vectors.len() {
        bail!(
            "{} documents but {} embeddings; the provider returned a different count",
            docs.len(),
            vectors.len()
        );
    }

    let mut ids = StringBuilder::new();
    let mut kinds = StringBuilder::new();
    let mut paths = StringBuilder::new();
    let mut shas = StringBuilder::new();
    let mut titles = StringBuilder::new();
    let mut states = StringBuilder::new();
    let mut authors = StringBuilder::new();
    let mut created = StringBuilder::new();
    let mut updated = StringBuilder::new();
    let mut starts = Int64Builder::new();
    let mut ends = Int64Builder::new();
    let mut contents = StringBuilder::new();
    let mut flat: Vec<f32> = Vec::with_capacity(docs.len() * dim);

    for (doc, vector) in docs.iter().zip(vectors.iter()) {
        if vector.len() != dim {
            bail!(
                "the embedding provider returned {} dims in one batch and {dim} in another",
                vector.len()
            );
        }
        ids.append_value(&doc.id);
        kinds.append_value(&doc.kind);
        push_opt(&mut paths, &doc.path);
        push_opt(&mut shas, &doc.sha);
        push_opt(&mut titles, &doc.title);
        push_opt(&mut states, &doc.state);
        push_opt(&mut authors, &doc.author);
        push_opt(&mut created, &doc.created);
        push_opt(&mut updated, &doc.updated);
        push_opt_i64(&mut starts, doc.start_line);
        push_opt_i64(&mut ends, doc.end_line);
        contents.append_value(&doc.content);
        flat.extend_from_slice(vector);
    }

    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let embedding =
        FixedSizeListArray::new(item, dim as i32, Arc::new(Float32Array::from(flat)), None);

    let columns: Vec<ArrayRef> = vec![
        Arc::new(ids.finish()),
        Arc::new(kinds.finish()),
        Arc::new(paths.finish()),
        Arc::new(shas.finish()),
        Arc::new(titles.finish()),
        Arc::new(states.finish()),
        Arc::new(authors.finish()),
        Arc::new(created.finish()),
        Arc::new(updated.finish()),
        Arc::new(starts.finish()),
        Arc::new(ends.finish()),
        Arc::new(contents.finish()),
        Arc::new(embedding),
    ];
    RecordBatch::try_new(documents_schema(dim), columns).context("building the record batch")
}

fn push_opt(builder: &mut StringBuilder, value: &Option<String>) {
    match value {
        Some(v) => builder.append_value(v),
        None => builder.append_null(),
    }
}

fn push_opt_i64(builder: &mut Int64Builder, value: Option<i64>) {
    match value {
        Some(v) => builder.append_value(v),
        None => builder.append_null(),
    }
}

/// Writes `docs` in batches, embedding each batch and committing once at the end.
async fn write_docs(
    table: &benodb::Table,
    embedder: &mut Embedder,
    docs: &[Doc],
    batch_size: usize,
    dry_run: bool,
) -> Result<usize> {
    if dry_run || docs.is_empty() {
        return Ok(docs.len());
    }
    let mut written = 0usize;
    for chunk in docs.chunks(batch_size) {
        let texts: Vec<String> = chunk.iter().map(|d| d.content.clone()).collect();
        let vectors = embedder.embed(texts).await?;
        let batch = batch_of(chunk, &vectors)?;
        table.write_async(vec![batch]).await?;
        written += chunk.len();
    }
    table.commit_async().await?;
    Ok(written)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Splits text at blank lines, headings, and statement boundaries, preferring
/// boundaries near `max_chars`. Returns 1-based inclusive line ranges.
fn chunk_text(text: &str, max_chars: usize) -> Vec<(i64, i64, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut current: Vec<&str> = Vec::new();
    let mut size = 0usize;

    for (index, line) in lines.iter().enumerate() {
        current.push(line);
        size += line.chars().count() + 1;
        let boundary = line.trim().is_empty()
            || line.starts_with('#')
            || line.trim_end().ends_with(';')
            || line.trim_end().ends_with('{');
        if (size >= max_chars && boundary) || size >= max_chars * 2 {
            out.push((start as i64 + 1, index as i64 + 1, current.join("\n")));
            current.clear();
            size = 0;
            start = index + 1;
        }
    }
    if !current.is_empty() {
        out.push((
            start as i64 + 1,
            lines.len().max(1) as i64,
            current.join("\n"),
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// ingest-repo
// ---------------------------------------------------------------------------

async fn ingest_repo(cmd: &Cmd) -> Result<()> {
    if cmd.has("--help") || cmd.has("-h") {
        print_help();
        return Ok(());
    }
    let root_arg = cmd
        .positional
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("ingest-repo needs a directory argument"))?;
    let root = Path::new(&root_arg)
        .canonicalize()
        .with_context(|| format!("reading {root_arg}"))?;
    if !root.is_dir() {
        bail!("{} is not a directory", root.display());
    }

    let warehouse = warehouse_root(cmd);
    let table_name = cmd.string("--table", "code.docs");
    let uri = table_uri(&warehouse, &table_name)?;
    let max_chars = cmd.usize_flag("--max-chars", 1200);
    let batch_size = cmd.usize_flag("--batch", 128);
    let max_file_bytes = cmd.usize_flag("--max-file-bytes", 2 * 1024 * 1024);
    let extensions: HashSet<String> = cmd
        .csv("--include", DEFAULT_EXTENSIONS)
        .into_iter()
        .collect();
    let excludes: HashSet<String> = cmd.csv("--exclude", DEFAULT_EXCLUDES).into_iter().collect();
    let dry_run = cmd.has("--dry-run");
    let force = cmd.has("--force");

    let mut files: Vec<PathBuf> = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_dir() {
                if !excludes.contains(&name) {
                    stack.push(path);
                }
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            let ext = path
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if extensions.contains(&ext) {
                files.push(path);
            }
        }
    }
    files.sort();

    let existing = if Path::new(&uri).join("metadata").is_dir() {
        ingested_sources(&open_or_create(&uri, None).await?).await?
    } else {
        HashMap::new()
    };

    let mut docs: Vec<Doc> = Vec::new();
    let mut changed_paths: Vec<String> = Vec::new();
    let mut unchanged = 0usize;
    let mut skipped = 0usize;

    for path in &files {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(_) => {
                skipped += 1;
                continue;
            }
        };
        if bytes.len() > max_file_bytes || bytes.contains(&0) {
            skipped += 1;
            continue;
        }
        let Ok(text) = String::from_utf8(bytes.clone()) else {
            skipped += 1;
            continue;
        };
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .to_string_lossy()
            .to_string();
        let sha = sha256_hex(&bytes);
        if !force && existing.get(&rel) == Some(&sha) {
            unchanged += 1;
            continue;
        }
        changed_paths.push(rel.clone());
        for (start_line, end_line, content) in chunk_text(&text, max_chars) {
            docs.push(Doc {
                id: format!("{rel}:{start_line}"),
                kind: "repo".to_string(),
                path: Some(rel.clone()),
                sha: Some(sha.clone()),
                start_line: Some(start_line),
                end_line: Some(end_line),
                content: format!("{rel} L{start_line}-{end_line}\n{content}"),
                ..Doc::default()
            });
        }
    }

    // A dry run needs no model at all: it reports the chunk count and the
    // table it would write to.
    let written = if dry_run {
        docs.len()
    } else {
        let mut embedder = Embedder::new(embedding_config(cmd)).await?;
        let dim = embedder.resolve_dim().await?;
        let table = open_or_create(&uri, Some(dim)).await?;
        delete_by_paths(&table, &changed_paths).await?;
        write_docs(&table, &mut embedder, &docs, batch_size, dry_run).await?
    };

    println!(
        "{} files scanned, {} unchanged, {} skipped, {} chunks {} into {}",
        files.len(),
        unchanged,
        skipped,
        written,
        if dry_run {
            "would be written"
        } else {
            "written"
        },
        table_name
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// ingest-json
// ---------------------------------------------------------------------------

/// Reads a JSON array, a single object, or JSON Lines and returns the objects.
fn read_json_objects(path: &Path) -> Result<Vec<serde_json::Value>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    if text.trim_start().starts_with('[') {
        let parsed: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing {} as JSON", path.display()))?;
        return Ok(parsed.as_array().cloned().unwrap_or_default());
    }
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(line) {
            out.push(value);
        }
    }
    Ok(out)
}

fn string_field(value: &serde_json::Value, names: &[&str]) -> Option<String> {
    for name in names {
        if let Some(found) = value.get(*name) {
            if let Some(text) = found.as_str() {
                if !text.is_empty() {
                    return Some(text.to_string());
                }
            }
            if let Some(number) = found.as_i64() {
                return Some(number.to_string());
            }
            if !found.is_null() && !found.is_object() {
                return Some(found.to_string());
            }
        }
    }
    None
}

async fn ingest_json(cmd: &Cmd) -> Result<()> {
    if cmd.has("--help") || cmd.has("-h") {
        print_help();
        return Ok(());
    }
    let file_arg = cmd
        .positional
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("ingest-json needs a file argument"))?;
    let path = Path::new(&file_arg);
    let objects = read_json_objects(path)?;
    if objects.is_empty() {
        println!("no records in {file_arg}");
        return Ok(());
    }

    let warehouse = warehouse_root(cmd);
    let table_name = cmd.string("--table", "code.docs");
    let uri = table_uri(&warehouse, &table_name)?;
    let max_chars = cmd.usize_flag("--max-chars", 1200);
    let batch_size = cmd.usize_flag("--batch", 128);
    let kind = cmd.string("--kind", "issue");
    let dry_run = cmd.has("--dry-run");
    let source = path
        .canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_string();
    let bytes = std::fs::read(path).with_context(|| format!("reading {file_arg}"))?;
    let sha = sha256_hex(&bytes);

    let mut docs: Vec<Doc> = Vec::new();
    for object in &objects {
        let number = string_field(object, &["number", "id", "key"]).unwrap_or_default();
        let title = string_field(object, &["title", "summary", "name"]).unwrap_or_default();
        let body =
            string_field(object, &["body", "content", "description", "text"]).unwrap_or_default();
        let author = string_field(object, &["author", "user", "login"]);
        let state = string_field(object, &["state", "status"]);
        let created = string_field(object, &["createdAt", "created_at", "created"]);
        let updated = string_field(object, &["updatedAt", "updated_at", "updated"]);
        let header = format!("#{number} {title}");
        for (position, (start_line, end_line, content)) in
            chunk_text(&body, max_chars).into_iter().enumerate()
        {
            docs.push(Doc {
                id: format!("{source}#{number}:{position}"),
                kind: kind.clone(),
                path: Some(source.clone()),
                sha: Some(sha.clone()),
                title: Some(header.clone()),
                state: state.clone(),
                author: author.clone(),
                created: created.clone(),
                updated: updated.clone(),
                start_line: Some(start_line),
                end_line: Some(end_line),
                content: format!("{header}\n{content}"),
            });
        }
    }

    let written = if dry_run {
        docs.len()
    } else {
        let mut embedder = Embedder::new(embedding_config(cmd)).await?;
        let dim = embedder.resolve_dim().await?;
        let table = open_or_create(&uri, Some(dim)).await?;
        delete_by_paths(&table, std::slice::from_ref(&source)).await?;
        write_docs(&table, &mut embedder, &docs, batch_size, dry_run).await?
    };
    println!(
        "{} records, {} chunks {} into {}",
        objects.len(),
        written,
        if dry_run {
            "would be written"
        } else {
            "written"
        },
        table_name
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// ingest-session
// ---------------------------------------------------------------------------

fn text_blocks(message: &serde_json::Value) -> String {
    match message.get("content") {
        Some(serde_json::Value::String(text)) => text.clone(),
        Some(serde_json::Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|block| {
                let kind = block.get("type").and_then(|t| t.as_str())?;
                if kind == "text" {
                    block
                        .get("text")
                        .and_then(|t| t.as_str())
                        .map(|t| t.to_string())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

async fn ingest_session(cmd: &Cmd) -> Result<()> {
    if cmd.has("--help") || cmd.has("-h") {
        print_help();
        return Ok(());
    }
    let file_arg = cmd
        .positional
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("ingest-session needs a transcript path"))?;
    let path = Path::new(&file_arg);
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {file_arg}"))?;
    let bytes = std::fs::read(path).with_context(|| format!("reading {file_arg}"))?;
    let sha = sha256_hex(&bytes);

    let mut session_id = String::new();
    let mut project = String::new();
    let mut started = String::new();
    let mut turns: Vec<(String, String)> = Vec::new();
    let mut pending: Option<(String, String)> = None;

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let role = value
            .get("message")
            .and_then(|m| m.get("role"))
            .and_then(|r| r.as_str())
            .or_else(|| value.get("type").and_then(|t| t.as_str()))
            .unwrap_or("");
        if session_id.is_empty() {
            session_id = string_field(&value, &["sessionId", "session_id"]).unwrap_or_default();
        }
        if project.is_empty() {
            if let Some(cwd) = string_field(&value, &["cwd"]) {
                project = Path::new(&cwd)
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or(cwd);
            }
        }
        if started.is_empty() {
            started = string_field(&value, &["timestamp", "ts"]).unwrap_or_default();
        }
        let Some(message) = value.get("message") else {
            continue;
        };
        if role == "user" {
            let prompt = text_blocks(message);
            if !prompt.trim().is_empty() && !prompt.starts_with('<') {
                if let Some(answer) = pending.take() {
                    turns.push(answer);
                }
                pending = Some((prompt, String::new()));
            }
        } else if role == "assistant" {
            let reply = text_blocks(message);
            if let Some((_, answer)) = pending.as_mut() {
                if !reply.trim().is_empty() {
                    answer.push_str(&reply);
                    answer.push('\n');
                }
            }
        }
    }
    if let Some(turn) = pending {
        turns.push(turn);
    }

    if session_id.is_empty() {
        session_id = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "session".to_string());
    }

    let warehouse = warehouse_root(cmd);
    let table_name = cmd.string("--table", "sessions.turns");
    let uri = table_uri(&warehouse, &table_name)?;
    let max_chars = cmd.usize_flag("--max-chars", 1200);
    let batch_size = cmd.usize_flag("--batch", 64);
    let dry_run = cmd.has("--dry-run");
    let source = path
        .canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_string();

    let mut docs: Vec<Doc> = Vec::new();
    for (index, (prompt, answer)) in turns.iter().enumerate() {
        let body = format!("Q: {prompt}\nA: {answer}");
        for (position, (start_line, end_line, content)) in
            chunk_text(&body, max_chars).into_iter().enumerate()
        {
            docs.push(Doc {
                id: format!("{session_id}:{index}:{position}"),
                kind: "session".to_string(),
                path: Some(source.clone()),
                sha: Some(sha.clone()),
                title: Some(project.clone()),
                created: Some(started.clone()),
                start_line: Some(start_line),
                end_line: Some(end_line),
                content: format!("{project} {session_id} turn {index}\n{content}"),
                ..Doc::default()
            });
        }
    }

    let written = if dry_run {
        docs.len()
    } else {
        let mut embedder = Embedder::new(embedding_config(cmd)).await?;
        let dim = embedder.resolve_dim().await?;
        let table = open_or_create(&uri, Some(dim)).await?;
        delete_by_paths(&table, std::slice::from_ref(&source)).await?;
        write_docs(&table, &mut embedder, &docs, batch_size, dry_run).await?
    };
    println!(
        "session {session_id}: {} turns, {} chunks {} into {}",
        turns.len(),
        written,
        if dry_run {
            "would be written"
        } else {
            "written"
        },
        table_name
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// seed-model
// ---------------------------------------------------------------------------

const MODEL_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
];

async fn seed_model(cmd: &Cmd) -> Result<()> {
    if cmd.has("--help") || cmd.has("-h") {
        print_help();
        return Ok(());
    }
    let model = cmd
        .positional
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("seed-model needs a Hugging Face model id"))?;
    let cache_dir = cmd
        .value("--cache-dir")
        .map(PathBuf::from)
        .unwrap_or_else(crate::embedding::resolve_default_model_cache);
    let revision = cmd.string("--revision", "main");

    let client = reqwest::Client::builder()
        // A safetensors file can be hundreds of megabytes.
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .context("building the HTTP client")?;
    let token = std::env::var("HF_TOKEN").ok();

    let mut request = client.get(format!("https://huggingface.co/api/models/{model}"));
    if let Some(token) = token.as_deref() {
        request = request.bearer_auth(token);
    }
    let info: serde_json::Value = request
        .send()
        .await
        .with_context(|| format!("resolving {model}"))?
        .error_for_status()
        .with_context(|| format!("resolving {model}"))?
        .json()
        .await
        .context("parsing the model metadata")?;
    let sha = info
        .get("sha")
        .and_then(|s| s.as_str())
        .ok_or_else(|| anyhow!("the model metadata for {model} has no revision sha"))?
        .to_string();

    let folder = format!("models--{}", model.replace('/', "--"));
    let root = cache_dir.join(&folder);
    let snapshot = root.join("snapshots").join(&sha);
    std::fs::create_dir_all(&snapshot)
        .with_context(|| format!("creating {}", snapshot.display()))?;

    // The repository's file list is authoritative: a model may ship
    // `pytorch_model.bin` instead of `model.safetensors`, or an ONNX export.
    // Fall back to the known names when the metadata omits the list.
    let listed: Vec<String> = info
        .get("siblings")
        .and_then(|siblings| siblings.as_array())
        .map(|siblings| {
            siblings
                .iter()
                .filter_map(|entry| entry.get("rfilename").and_then(|name| name.as_str()))
                // Nested paths (`onnx/model.onnx`) belong to other runtimes;
                // Candle reads the top level files only.
                .filter(|name| {
                    !name.contains('/')
                        && !name.starts_with('.')
                        && !name.eq_ignore_ascii_case("README.md")
                        // Candle loads safetensors; other runtimes' weights are
                        // tens of megabytes of dead weight in the cache.
                        && !(name.ends_with(".h5")
                            || name.ends_with(".msgpack")
                            || name.ends_with(".onnx")
                            || name.ends_with(".bin"))
                })
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let files: Vec<String> = if listed.is_empty() {
        MODEL_FILES.iter().map(|name| name.to_string()).collect()
    } else {
        listed
    };

    for file in &files {
        let target = snapshot.join(file);
        if target.is_file() {
            continue;
        }
        let url = format!("https://huggingface.co/{model}/resolve/{revision}/{file}");
        let mut request = client.get(&url);
        if let Some(token) = token.as_deref() {
            request = request.bearer_auth(token);
        }
        let response = request
            .send()
            .await
            .with_context(|| format!("downloading {url}"))?;
        if !response.status().is_success() {
            eprintln!("skipping {file}: HTTP {}", response.status());
            continue;
        }
        let bytes = response
            .bytes()
            .await
            .with_context(|| format!("reading {url}"))?;
        std::fs::write(&target, &bytes).with_context(|| format!("writing {}", target.display()))?;
        println!("{file} ({} bytes)", bytes.len());
    }

    std::fs::create_dir_all(root.join("refs")).ok();
    std::fs::write(root.join("refs").join("main"), &sha)
        .with_context(|| format!("writing refs/main for {model}"))?;

    if !cmd.has("--quiet") {
        println!("{}", cache_dir.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// log-tool
// ---------------------------------------------------------------------------

fn run_log_tool(cmd: &Cmd) -> Result<()> {
    if cmd.has("--help") || cmd.has("-h") {
        print_help();
        return Ok(());
    }
    let mut raw = String::new();
    std::io::stdin()
        .read_to_string(&mut raw)
        .context("reading the hook payload from stdin")?;
    let payload: serde_json::Value = serde_json::from_str(raw.trim()).unwrap_or_default();

    let tool = string_field(&payload, &["tool_name", "toolName", "tool"]).unwrap_or_default();
    let session = string_field(&payload, &["session_id", "sessionId"]).unwrap_or_default();
    let input = payload
        .get("tool_input")
        .or_else(|| payload.get("toolInput"))
        .cloned()
        .unwrap_or_default();
    let query = string_field(&input, &["query", "sql", "table_name", "pattern", "path"])
        .unwrap_or_default();
    let failed = payload
        .get("tool_response")
        .and_then(|response| response.get("isError"))
        .and_then(|flag| flag.as_bool())
        .unwrap_or(false);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);

    let record = serde_json::json!({
        "ts": ts,
        "tool": tool,
        "session": session,
        "query": query,
        "ok": !failed,
    });

    let target = cmd
        .value("--usage-file")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            PathBuf::from(home).join(".benodb").join("usage.jsonl")
        });
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&target)
        .with_context(|| format!("opening {}", target.display()))?;
    writeln!(file, "{record}").with_context(|| format!("appending to {}", target.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(args: &[&str]) -> Vec<String> {
        std::iter::once("benodb-mcp")
            .chain(args.iter().copied())
            .map(str::to_string)
            .collect()
    }

    #[test]
    fn parses_boolean_and_value_flags() {
        let cmd = Cmd::parse(&argv(&[
            "ingest-repo",
            "src",
            "--table",
            "code.docs",
            "--dry-run",
            "--batch",
            "32",
        ]));
        assert_eq!(cmd.name, "ingest-repo");
        assert_eq!(cmd.positional, vec!["src".to_string()]);
        assert_eq!(cmd.string("--table", ""), "code.docs");
        assert!(cmd.has("--dry-run"));
        assert_eq!(cmd.usize_flag("--batch", 1), 32);
        assert_eq!(cmd.usize_flag("--max-chars", 1200), 1200);
    }

    #[test]
    fn chunk_ranges_are_one_based_and_cover_every_line() {
        let text = "# Heading\n\nalpha\nbeta\n\ngamma\n\ndelta\n";
        let chunks = chunk_text(text, 10);
        assert!(!chunks.is_empty());
        assert_eq!(chunks.first().map(|chunk| chunk.0), Some(1));
        let covered: i64 = chunks.iter().map(|chunk| chunk.1 - chunk.0 + 1).sum();
        assert_eq!(covered, text.lines().count() as i64);
        for (start, end, body) in &chunks {
            assert!(*end >= *start);
            assert!(!body.is_empty());
        }
    }

    #[test]
    fn empty_text_produces_no_chunks() {
        assert!(chunk_text("", 100).is_empty());
    }

    #[test]
    fn sha256_matches_the_known_digest() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn schema_has_one_vector_column_of_the_requested_width() -> Result<()> {
        let schema = documents_schema(8);
        assert_eq!(schema.fields().len(), 13);
        let field = schema
            .field_with_name(EMBEDDING_FIELD)
            .map_err(|e| anyhow!("missing embedding column: {e}"))?;
        match field.data_type() {
            DataType::FixedSizeList(_, width) => assert_eq!(*width, 8),
            other => bail!("embedding column is {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn batch_carries_the_documents_and_their_vectors() -> Result<()> {
        let docs = vec![
            Doc {
                id: "a:1".to_string(),
                kind: "repo".to_string(),
                path: Some("a.md".to_string()),
                sha: Some("dead".to_string()),
                start_line: Some(1),
                end_line: Some(2),
                content: "a.md L1-2\nalpha".to_string(),
                ..Doc::default()
            },
            Doc {
                id: "b:1".to_string(),
                kind: "issue".to_string(),
                content: "beta".to_string(),
                ..Doc::default()
            },
        ];
        let vectors = vec![vec![0.5f32; 4], vec![1.0f32; 4]];
        let batch = batch_of(&docs, &vectors)?;
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.num_columns(), 13);
        let ids = arrow::array::as_string_array(
            batch
                .column_by_name("id")
                .ok_or_else(|| anyhow!("no id column"))?,
        );
        assert_eq!(ids.value(0), "a:1");
        assert_eq!(ids.value(1), "b:1");
        let paths = arrow::array::as_string_array(
            batch
                .column_by_name("path")
                .ok_or_else(|| anyhow!("no path column"))?,
        );
        assert!(paths.is_valid(0));
        assert!(!paths.is_valid(1));
        Ok(())
    }

    #[test]
    fn batch_rejects_mismatched_vector_widths() {
        let docs = vec![Doc {
            id: "a".to_string(),
            kind: "repo".to_string(),
            content: "alpha".to_string(),
            ..Doc::default()
        }];
        let vectors = vec![vec![0.0f32; 3], vec![0.0f32; 4]];
        assert!(batch_of(&docs, &vectors).is_err());
    }

    #[test]
    fn table_uri_rejects_unsafe_identifiers() -> Result<()> {
        let root = std::env::temp_dir().to_string_lossy().to_string();
        assert!(table_uri(&root, "code.docs; DROP TABLE x").is_err());
        assert!(table_uri(&root, "code.docs.extra").is_err());
        // A bare name lands in the default schema.
        let uri = table_uri(&root, "docs")?;
        assert!(uri.ends_with(&format!("code{}docs", std::path::MAIN_SEPARATOR)));
        Ok(())
    }

    #[test]
    fn embedding_flags_reach_the_config() {
        let cmd = Cmd::parse(&argv(&[
            "ingest-repo",
            "src",
            "--embedding-provider",
            "http",
            "--embedding-url",
            "https://api.openai.com/v1/embeddings",
            "--embedding-api-key",
            "sk-test",
            "--model",
            "text-embedding-3-small",
            "--embedding-batch-size",
            "10",
        ]));
        let config = embedding_config(&cmd);
        assert_eq!(config.resolved_provider(), EmbeddingProvider::Http);
        assert_eq!(
            config.url.as_deref(),
            Some("https://api.openai.com/v1/embeddings")
        );
        assert_eq!(config.api_key.as_deref(), Some("sk-test"));
        assert_eq!(config.model, "text-embedding-3-small");
        // The HTTP arm splits its inputs by this value, so a provider that
        // accepts ten inputs per request works without changing the writer.
        assert_eq!(config.batch_size, 10);
    }

    #[test]
    fn string_field_handles_numbers_and_missing_keys() {
        let value = serde_json::json!({"number": 42, "title": "hello", "author": {"login": "x"}});
        assert_eq!(string_field(&value, &["number"]).as_deref(), Some("42"));
        assert_eq!(string_field(&value, &["title"]).as_deref(), Some("hello"));
        assert_eq!(string_field(&value, &["missing"]), None);
    }
}
