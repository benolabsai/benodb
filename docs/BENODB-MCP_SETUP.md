# Local code and docs search over GitHub repositories

`benodb-mcp` builds a local hybrid search index over your repositories, their documentation, and exported issues and pull requests, and serves it to any Model Context Protocol (MCP) client. Retrieval combines BM25 (Best Matching 25, a keyword scoring function) with vector similarity and merges the two rankings with reciprocal rank fusion (RRF). Everything runs on the machine; the only network access is the embedding model download, and even that can be seeded by hand.

One binary does both jobs. With no subcommand it is the MCP server, exactly as before. With a subcommand it chunks, embeds, and writes:

```zsh
uv venv ~/.venvs/benodb
uv pip install --python ~/.venvs/benodb/bin/python benodb-mcp
~/.venvs/benodb/bin/benodb-mcp help
```

| Subcommand | What it does |
|---|---|
| `ingest-repo DIR` | Walks a repository or docs tree, chunks each file, embeds the chunks, and writes them to a table |
| `ingest-json FILE` | Reads a `gh` export (JSON array or JSON Lines) of issues or pull requests |
| `ingest-session FILE` | Reads a Claude Code transcript and writes one row per turn |
| `seed-model HF_ID` | Writes a model into the Hugging Face cache layout without the built in downloader |
| `log-tool` | Reads one MCP tool call from standard input and appends it to `usage.jsonl` |

## What you get

- **Files.** Markdown, source, SQL, configuration, and generated schema dumps from one or more cloned repositories.
- **Issues and pull requests.** `gh` JSON, chunked and embedded like code, so an agent searches ticket text the same way it searches a file.
- **Agent sessions (optional).** Claude Code transcripts, captured when a session ends.
- **Scratch tables.** Throwaway tables for ad hoc SQL over CSV, Parquet, or JSON exports.

## Prerequisites

- Python 3.11 or newer, `git`, and `gh` (run `gh auth login` once) for issues and pull requests.
- `uv` for a fast virtual environment; `python -m venv` works too.
- Disk: about 1 GB for the environment and an embedding model, plus the index. A 100k row table of 384 dimension vectors and text is on the order of 200 MB.

## Choose an embedding model

`BAAI/bge-small-en-v1.5` (384 dimensions, roughly 130 MB) is a good default for code and prose on CPU. Every subcommand accepts the same provider flags, so the model is never hardcoded:

```zsh
--model <HF_ID>                 local Candle model, or the model id sent to an HTTP endpoint
--embedding-provider local|http|none
--embedding-url <URL>           Ollama, Text Embeddings Inference, or OpenAI compatible endpoint
--embedding-api-key <KEY>       bearer token for that endpoint
--embedding-dim <N>             expected width; learned from the first batch otherwise
--cache-dir <DIR>               local model cache
```

`BDB_EMBEDDING_*` environment variables work too, because the subcommands read the same configuration the server does. An HTTP endpoint lets a GPU host run the model while the CLI runs anywhere:

```zsh
benodb-mcp ingest-repo ~/src/widgets \
  --embedding-provider http \
  --embedding-url http://localhost:11434/api/embed \
  --model bge-m3
```

### OpenAI, Qwen, and other compatible endpoints

Any endpoint that accepts `POST {url}` with `{"model": ..., "input": [...]}` and answers `{"data": [{"embedding": [...]}]}` works. OpenAI's `/v1/embeddings` is that shape, and so is Qwen through DashScope's compatible mode:

```zsh
# OpenAI
benodb-mcp ingest-repo ~/src/widgets --table code.docs \
  --embedding-provider http \
  --embedding-url https://api.openai.com/v1/embeddings \
  --embedding-api-key "$OPENAI_API_KEY" \
  --model text-embedding-3-small

# Qwen through DashScope's OpenAI compatible mode
benodb-mcp ingest-repo ~/src/widgets --table code.docs \
  --embedding-provider http \
  --embedding-url https://dashscope-intl.aliyuncs.com/compatible-mode/v1/embeddings \
  --embedding-api-key "$DASHSCOPE_API_KEY" \
  --model text-embedding-v3 \
  --embedding-batch-size 10
```

The vector width is whatever the first response returns, so the same command against `text-embedding-3-small` (1536), `text-embedding-3-large` (3072), or `text-embedding-v3` (1024) creates a table with that width. `--embedding-batch-size` is the number of inputs sent in one request, and providers cap it: OpenAI accepts thousands, DashScope's Qwen embedding models accept ten. Set it to the provider's cap and the writer keeps going; the CLI splits the write batch for you and fails with the provider's own message if a request is rejected.

The server must use the same endpoint, model, and prefixes as the CLI, because stored and query vectors must come from the same place. Set `--embedding-url`, `--embedding-api-key`, and `--embedding-model` in the editor registration too. Leave `BDB_EMBEDDING_QUERY_PREFIX` and `BDB_EMBEDDING_DOCUMENT_PREFIX` empty unless the provider documents an instruction prefix; local BGE and E5 models get theirs automatically, remote models do not.

Local weights must be `safetensors`; Candle cannot read `pytorch_model.bin`. The error names the missing file rather than silently writing rows with no vector, and `--no-embeddings` refuses to ingest at all.

### Seed the model when the download cannot run

On a network with no egress, or one that re-signs Transport Layer Security (TLS) with a private certificate authority (CA), the built in downloader can fail, and its failure surfaces as a tool result with `embedding: false` rather than an error. That downloader uses bundled trust roots, so installing the private CA in the system store does not change it. `seed-model` uses the platform trust store instead:

```zsh
benodb-mcp seed-model BAAI/bge-small-en-v1.5 --cache-dir ~/.cache/benodb-mcp/models
```

It resolves the current revision through the Hugging Face API and writes `models--BAAI--bge-small-en-v1.5/{refs/main, snapshots/<sha>/...}` with every top level file the repository lists, skipping other runtimes' weights (`*.h5`, `*.msgpack`, `*.onnx`, `*.bin`). `HF_TOKEN` is honored for gated models. Point the server at the result with `--embedding-cache-dir ~/.cache/benodb-mcp/models`.

## Warehouse and write policy

The warehouse is an Iceberg style directory tree under `--warehouse` (default `$BDB_WAREHOUSE`, then `~/.benodb/mcp_warehouse`). Client writes are locked down by a policy file; without one, every client is restricted to `scratch` and `--readwrite-schemas` is ignored.

```zsh
mkdir -p ~/.benodb/warehouse
cat > ~/.benodb/warehouse/.benodb-policy.json <<'EOF'
{
  "catalog_id": "local-kb",
  "policy_version": "1.0",
  "readwrite_schemas": ["scratch", "code"],
  "readonly_schemas": [],
  "immutable_schemas": ["default", "public", "information_schema"],
  "default_write_schema": "scratch"
}
EOF
```

Add `sessions` to `readwrite_schemas` if you capture transcripts. The subcommands write through the engine directly and are not subject to the policy, which governs MCP clients; keep both pointing at the same warehouse.

### Policy tooling and observability

`bdb` manages the same `.benodb-policy.json` (local path or `s3://` warehouse):

```zsh
bdb policy show --warehouse ~/.benodb/warehouse          # policy JSON (or the untrusted-connector floor)
bdb policy set  --warehouse ~/.benodb/warehouse     --readwrite scratch,code --readonly edgar --no-access secrets     --default-write-schema scratch
bdb policy lint --warehouse ~/.benodb/warehouse          # exit 1 when there are findings
```

`bdb policy lint` lists the schema prefixes present in storage (`{warehouse}/{schema}/…`),
flags any that the policy does not mention (`uncovered`), and reports contradictions
(a schema both read-write and read-only/immutable/no-access, a `"*"` write wildcard,
or a missing policy).

Every policy denial increments `bdb_policy_denials_total{schema,action}` (`action` is
`read` or `write`) in the engine's Prometheus registry — served by the MCP server, the
search gateway's `/metrics`, and Flight SQL — so over-restriction is visible in
dashboards instead of looking like missing data. The search gateway also exposes its
effective permissions as JSON at `GET /_benodb/permissions`
(`{permissions: {read_only_posture, readwrite_schemas, readonly_schemas, no_access_schemas, default_write_schema, read_schemas_all}, read_only}`).

## Register the server with your editor

Every entry below runs the same stdio command. Once one client is connected, the index is available to all of them; they share the warehouse and each holds its own reader.

```json
{
  "command": "/home/you/.venvs/benodb/bin/benodb-mcp",
  "args": [
    "--warehouse", "/home/you/.benodb/warehouse",
    "--embedding-cache-dir", "/home/you/.cache/benodb-mcp/models",
    "--embedding-model", "BAAI/bge-small-en-v1.5"
  ]
}
```

Use an absolute path for `command`. Editors do not run the server through a login shell, so `~` is not expanded and `benodb-mcp` resolves only if it is on the editor's `PATH`, which on macOS it usually is not.

| Client | Configuration file | Top level key |
|---|---|---|
| VS Code with GitHub Copilot Chat | user `mcp.json`, opened with the command palette entry `MCP: Open User Configuration`; workspace file is `.vscode/mcp.json` | `servers` |
| Claude Code extension | `~/.claude.json`, or `claude mcp add --scope user benodb -- <command> <args>` | `mcpServers` |
| Cursor | `~/.cursor/mcp.json` for every workspace, `.cursor/mcp.json` for one | `mcpServers` |
| Windsurf | `~/.codeium/windsurf/mcp_config.json` | `mcpServers` |
| Cline and the VS Code forks of it, including Roo Code, Kilo Code, and Zoo Code | the extension's own MCP Servers panel, which writes `globalStorage/<extension id>/settings/mcp_settings.json` | `mcpServers` |
| Continue | `~/.continue/config.yaml` (`mcpServers:` list) or the older `config.json` | `mcpServers` |
| Zed | `~/.config/zed/settings.json` | `context_servers` |

On macOS the VS Code `globalStorage` directory is under `~/Library/Application Support/Code/User/globalStorage/`; on Linux it is under `~/.config/Code/User/globalStorage/`. The `<extension id>` is the folder name inside it, for example `saoudrizwan.claude-dev` for Cline. A fork keeps its own folder and its own file shape, so open its MCP Servers panel once, let it write the file, then paste the command and arguments into the entry it created.

Editors move these paths between releases and several rewrite the file from their own UI, so prefer the editor's add server panel when it has one. The list is not closed: any client that speaks MCP over stdio works, because the server takes the same command and three arguments everywhere.

Verify before indexing:

```zsh
~/.venvs/benodb/bin/benodb-mcp --warehouse ~/.benodb/warehouse \
  --embedding-cache-dir ~/.cache/benodb-mcp/models \
  --embedding-model BAAI/bge-small-en-v1.5
```

The server prints a startup line and waits on standard input. Interrupt it, check the editor's MCP panel for a connected server, and ask the model to call `list_embedding_models`. A result naming the model and its dimension count proves the editor, the server, and the model cache agree.

## Index a repository

Clone somewhere stable. The table records absolute or repository relative paths, so moving the clone later means re-ingesting it.

```zsh
mkdir -p ~/src
gh repo clone acme/widgets ~/src/widgets
benodb-mcp ingest-repo ~/src/widgets \
  --table code.docs \
  --warehouse ~/.benodb/warehouse \
  --model BAAI/bge-small-en-v1.5
```

Defaults you can override: `--include md,py,rs,ts,...` (extensions), `--exclude .git,node_modules,target,dist,build,vendor,...` (directory names), `--max-chars 1200`, `--batch 128`, `--max-file-bytes 2097152`. Binary files and files above the size cap are skipped and counted.

Chunks break at blank lines, headings, and statement boundaries, and each chunk's text starts with `path Lstart-end`, so path words and line ranges are searchable. The write is incremental: each row carries the SHA-256 of its source file, and a file whose hash is unchanged is counted and skipped. `--force` re-embeds everything, and `--dry-run` prints the chunk count without loading the model or writing anything.

```zsh
# after a pull
benodb-mcp ingest-repo ~/src/widgets --table code.docs --model BAAI/bge-small-en-v1.5
# 412 files scanned, 398 unchanged, 0 skipped, 61 chunks written into code.docs
```

Embeddings are written as a typed `FixedSizeList<Float32>` column. That matters for query speed: on 18,600 rows, vector search over a typed array takes 13 ms against 185 ms for the same vectors stored as JSON text.

One long document must not fill every result slot, so search returns the best chunk per file rather than every chunk from the best file.

## Index issues and pull requests

`gh` emits JSON, and `ingest-json` reads either a JSON array or JSON Lines:

```zsh
gh issue list --repo acme/widgets --state all --limit 5000 \
  --json number,title,body,state,author,createdAt,updatedAt > /tmp/issues.json
benodb-mcp ingest-json /tmp/issues.json --table code.issues --kind issue \
  --model BAAI/bge-small-en-v1.5

gh pr list --repo acme/widgets --state all --limit 5000 \
  --json number,title,body,state,author,createdAt,updatedAt > /tmp/pulls.json
benodb-mcp ingest-json /tmp/pulls.json --table code.pulls --kind pull \
  --model BAAI/bge-small-en-v1.5
```

Each record becomes `#number title` plus the body, chunked the same way. Re-running replaces that file's rows, keyed by its content hash.

## Optional: Claude Code session capture

Register a `SessionEnd` hook so a finished transcript is ingested. Run it detached and return at once, or the session exit blocks on the ingest:

```json
"hooks": {
  "SessionEnd": [
    { "hooks": [ { "type": "command",
      "command": "/home/you/.venvs/benodb/bin/benodb-mcp ingest-session \"$TRANSCRIPT_PATH\" >> /home/you/.benodb/sessions.log 2>&1 || true",
      "timeout": 10 } ] }
  ]
}
```

Or run it by hand over any transcript:

```zsh
benodb-mcp ingest-session ~/.claude/projects/-home-you-src-widgets/<session>.jsonl
```

One turn is a user prompt plus the assistant text that follows it. Tool input and output are dropped, because they dominate transcript size and rarely answer a later question. A changed transcript replaces its own rows.

## Optional: usage metrics

A `PostToolUse` hook on the server's tool names records every call as one JSON object per line:

```json
"PostToolUse": [
  { "matcher": "mcp__benodb__.*",
    "hooks": [ { "type": "command",
      "command": "/home/you/.venvs/benodb/bin/benodb-mcp log-tool >> /home/you/.benodb/usage.log 2>&1 || true",
      "timeout": 10 } ] }
]
```

Each record carries the timestamp, tool name, session id, the query or table the tool touched, and whether the tool reported an error. The useful signals are the share of recent sessions that ran at least one read, and searches where the same session opened a result within 15 minutes. Treat the second as a lower bound, because an agent often acts on the snippet directly. Clients without tool call hooks, including the VS Code Copilot MCP surface, are invisible to this measurement.

## Search

Two retrieval legs, fused in SQL. Embed the query once and keep it in a subquery, which keeps a 384 float vector out of the tool call arguments:

```sql
WITH q AS (
  SELECT CAST(string_to_array(btrim(:query_embedding, '[]'), ', ') AS FLOAT[]) AS v
),
vec AS (
  SELECT id, content,
         row_number() OVER (ORDER BY vector_cosine_distance(t.embedding, q.v)) AS rank
  FROM code.docs t, q
  ORDER BY vector_cosine_distance(t.embedding, q.v)
  LIMIT 24
),
kw AS (
  SELECT id, content,
         row_number() OVER (ORDER BY bm25_score(content, :terms) DESC) AS rank
  FROM code.docs
  ORDER BY bm25_score(content, :terms) DESC
  LIMIT 24
)
SELECT coalesce(vec.id, kw.id) AS id, coalesce(vec.content, kw.content) AS content,
       1.0 / (60 + coalesce(vec.rank, 1000)) + 1.0 / (60 + coalesce(kw.rank, 1000)) AS rrf
FROM vec FULL OUTER JOIN kw ON vec.id = kw.id
ORDER BY rrf DESC, id
LIMIT 10;
```

Tie break equal fusion scores by `id`, and keep `id` in the SQL `ORDER BY`, so results do not change when the physical row order changes. Ask the server for the model's instruction prefixes with `list_embedding_models`: some models want `query: ` in front of the query and a different prefix for documents, and the CLI applies the document prefix while embedding.

## Tables

All three ingestion subcommands write one schema, and columns a source does not populate stay null.

| Column | Type | Repo | Issue or pull | Session |
|---|---|---|---|---|
| `id` | `Utf8` | `path:start_line` | `<source>#number:chunk` | `session:turn:chunk` |
| `kind` | `Utf8` | `repo` | `issue` or `pull` | `session` |
| `path` | `Utf8` | repository relative path | source file | transcript path |
| `sha` | `Utf8` | source file hash | source file hash | transcript hash |
| `title` | `Utf8` | null | `#number title` | project |
| `state`, `author` | `Utf8` | null | from the export | null |
| `created`, `updated` | `Utf8` | null | from the export | session start |
| `start_line`, `end_line` | `Int64` | chunk range | chunk range | chunk range |
| `content` | `Utf8` | path header plus chunk | title plus chunk | turn header plus chunk |
| `embedding` | `FixedSizeList<Float32>` | model output | model output | model output |

## Indexes

None are required at small sizes. Measured on 18,600 embedded rows with `BAAI/bge-small-en-v1.5` on CPU:

| Query | Time per table |
|---|---|
| Vector top-24 over JSON text embeddings | 93 ms to 185 ms |
| Vector top-24 over `FLOAT[]` embeddings | 13 ms |
| `bm25_score` top-24 | 22 ms to 27 ms |
| Point lookup by `id` | 15 ms to 33 ms |

A full search across every scope takes about half a second, most of it process start and model load.

`CREATE INDEX ... USING hnsw|bm25|bitmap` and `ADD PRIMARY KEY` are accepted, but in the 0.17.x line they only record the definition in the schema metadata. No Puffin sidecar is written and `EXPLAIN` still shows a full table scan, and `bm25_score()` is a per row function that never consults a BM25 index. Revisit when a table passes roughly 100k rows, or when a release builds sidecars and the planner uses them. Check with `EXPLAIN` and `find ~/.benodb/warehouse -name '*.puffin'`.

## Maintenance

- **Refresh.** Re-run `ingest-repo` after pulling. Only changed files are re-embedded. To rebuild everything, `--force` or drop the table and ingest again.
- **Change model.** A different model must not be mixed into an existing table: its vectors have a different width or a different meaning. Ingest into a new table, or drop the old one, then point every registration at the new model.
- **Backups.** Table metadata stores absolute `file://` paths, so a copied warehouse cannot be opened side by side. Restore by moving it back into place rather than copying it next to the original.
- **Scratch leaks.** In the 0.17.x line, `DROP TABLE` leaves the table directory on disk, and the MCP `ingest_records` tool leaves a `scratch/temp_import_*` directory per call. The subcommands do not use that path, so they leave neither behind; delete such directories by hand when they accumulate.
- **Restart long running servers** after a table swap, so each client reopens the tables.
- **Upgrade.** `uv pip install --python ~/.venvs/benodb/bin/python -U benodb-mcp`, then run one ingest and one search, and re-read the limitations below before a large rebuild.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `embedding: false`, search misses new rows | The model did not load, usually a failed download. Seed the cache with `seed-model`; MCP tool results report success either way, so check the server's standard error. |
| `failed to download .../model.safetensors: 404` | The repository publishes `pytorch_model.bin` only. Candle needs safetensors; pick a repository that publishes them. |
| `MCP write denied: schema 'x' is not in allowed writable schemas` | `.benodb-policy.json` is missing or omits the schema. |
| `table '...' not found` on search | The table has no rows yet. Ingest first. |
| `Ambiguous reference to unqualified field` | A join against the query table without aliases. Qualify with `t.`. |
| `SQL query contains disallowed multiple statements (';')` | `execute_sql` rejects any `;`, including one inside a string literal. Filter by a column instead of embedding text in SQL. |
| `Table already exists at .../scratch/<name>` | A dropped table's directory is still on disk. Delete the directory, then create the table again. |
| `Manifest conflict ... Retrying` in the server log | Two writers committed at once. The engine retries with optimistic concurrency; it is harmless. |
| `Cannot start a runtime from within a runtime` | You are on a build before 0.18.1 whose subcommands built their own runtime inside `main`. Upgrade. |
| Hook did not capture a session | The command failed. Send its output to a log and run `ingest-session` by hand once. |

## Known limitations

Observed on the 0.17.x line. Re-check each against the version you install.

1. The MCP server's model download uses bundled trust roots, so a proxy that re-signs TLS with a private CA fails and there is no offline switch. `seed-model` is the workaround, and it honors the platform store.
2. Embedding failures are silent in the server: tools return success with `embedding: false`, and the reason appears only on standard error. The subcommands fail loudly instead.
3. The `hybrid_search` tool returns an empty result, with or without `query_vector`. Fuse the two legs in SQL as shown above.
4. `store_memory` and `recall_memory` do not persist across restarts.
5. The MCP `ingest_records` tool stores embeddings as JSON text and cannot fill a typed column. The subcommands write typed vectors directly.
6. `CREATE INDEX ... USING bm25 (...)` in that argument order does not parse; `CREATE INDEX name ON t USING bm25 (col)` and `ALTER TABLE ... ADD INDEX (col)` are accepted.
7. `--readwrite-schemas` is ignored unless `.benodb-policy.json` exists.
8. `DROP TABLE` removes the table from the session but leaves its directory, which blocks recreating a table of the same name.
9. `CREATE INDEX` and `ADD PRIMARY KEY` record metadata without building sidecars, so plans stay full scans. HNSW is even accepted on a text column.
10. Table metadata stores absolute `file://` paths, so a moved or copied warehouse cannot be opened where it sits.

## SSE / HTTP Transport Security & Policy Scope

When running `benodb-mcp --transport sse`, the server binds to `127.0.0.1:8080` by default and refuses non-loopback binds without credentials (`BDB_API_KEY`, `BDB_JWT_SECRET`, or `BDB_JWT_PUBLIC_KEY`). Always set `BDB_AUTH_REQUIRED=1` and terminate TLS at a reverse proxy before exposing the SSE endpoint on a shared network. Prefer JWTs over the shared `BDB_API_KEY` (which maps to `subject: "api-key"`, `roles: ["admin"]`).

MCP schema permissions (`guard_schema_writes()`) provide **connector-level schema authorization** by parsing recognized DDL/DML SQL statements inside the MCP gateway — they are not a universal database-wide or row/column-level authorization layer across embedded SQL sessions. Per the current `guard_schema_writes()` contract, reads remain unrestricted across schemas inside the MCP SQL handler unless restricted outside the connector.
