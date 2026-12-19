# Model Context Protocol (MCP) Server (`benodb-mcp`)

`benodb-mcp` is an AI agent tool server implementing the open Model Context Protocol (MCP) over JSON-RPC stdio.

---

## Overview

The MCP server allows LLMs and autonomous AI agents (such as Claude Desktop, Cursor, and Antigravity) to interact directly with BenoDB lakehouse tables without bespoke API integrations:
* **Discover Tables**: Introspect available datasets, node tables, and edge tables.
* **Inspect Schemas**: Read Arrow and Iceberg table schemas as MCP resources.
* **Execute SQL**: Run analytical queries, pgvector distance operations, and graph traversals.
* **Stream Events**: Subscribe to live table change feeds.

---

---

## Installation & Running

### Recommended: Run via `uvx` (No Installation Required)

You can launch `benodb-mcp` instantly with [`uvx`](https://github.com/astral-sh/uv), which automatically downloads the prebuilt native binary from PyPI:

```bash
uvx benodb-mcp
```

### Alternative: Install via Pip

```bash
pip install benodb-mcp
benodb-mcp
```

### From Source via Cargo

```bash
cargo build --release -p benodb-mcp
```
The compiled binary will be placed at `target/release/benodb-mcp`.

---

## Configuration with AI Clients

Add the server to your MCP client configuration (e.g., `claude_desktop_config.json`, Cursor, or Antigravity):

### With `uvx` (Recommended)

```json
{
  "mcpServers": {
    "benodb": {
      "command": "uvx",
      "args": ["benodb-mcp"],
      "env": {
        "BDB_WAREHOUSE": "/path/to/warehouse",
        "BDB_GPU_DEVICE": "auto"
      }
    }
  }
}
```

### With Prebuilt Binary / Source Build

```json
{
  "mcpServers": {
    "benodb": {
      "command": "/path/to/target/release/benodb-mcp",
      "env": {
        "BDB_WAREHOUSE": "/path/to/warehouse",
        "BDB_GPU_DEVICE": "auto"
      }
    }
  }
}
```

### Remote transport: HTTP + SSE

`stdio` is the default and is what a local IDE/agent spawn uses. For a
cloud-hosted agent that cannot spawn a subprocess, run the HTTP + SSE transport
(MCP spec 2024-11-05):

```bash
benodb-mcp --transport sse --bind 0.0.0.0:8080
# or: BDB_MCP_TRANSPORT=sse BDB_MCP_BIND=0.0.0.0:8080 benodb-mcp
```

| Endpoint | Method | Purpose |
|:---|:---|:---|
| `/sse` | `GET` | Opens the event stream. The first event is `endpoint` and carries `/message?sessionId=...`. |
| `/message?sessionId=...` | `POST` | Accepts one JSON-RPC message. Replies `202 Accepted`; the JSON-RPC response is delivered on that session's `/sse` stream. Unknown sessions return `404`. |

Both transports share the same request handler, so tools, resources, and
notifications behave identically. Sessions are dropped when their stream closes
(the session map is pruned on each new connection).

> The SSE transport has no authentication. Bind it to loopback, or put it behind
> an authenticating proxy, before exposing it beyond the host.

### Environment Variables

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_WAREHOUSE` | Base directory or URI for tables | `./data` |
| `BDB_GPU_DEVICE` | Compute target or pool (`auto`, `cpu`, `cuda[:N]`, `mps`, `cuda:0,cuda:1`) | `auto` |
| `BDB_CONFIG` | Catalog configuration file path | Unset |
| `BDB_MCP_TRANSPORT` | `stdio` or `sse` (flag `--transport` wins) | `stdio` |
| `BDB_MCP_BIND` | Listen address for `sse` (flag `--bind` wins) | `127.0.0.1:8080` |

---

## Exposed MCP Tools

The agent can invoke the following tools:

| Tool | Purpose | Parameters |
|:---|:---|:---|
| `execute_sql` | Execute a SQL query (SELECT, vector distance operators, graph table functions, DDL) | `{"query": "SELECT ..."}` |
| `create_scratch_table` | Create an ephemeral table in the local `scratch` schema (optional `table_type`: `node` / `edge`) | `{"table_name": "...", "schema_ddl": "...", "table_type": "edge"}` |
| `export_table` | Export any table (scratch or catalog) to local disk as Parquet | `{"table_name": "...", "export_path": "/path/out.parquet"}` |
| `list_graph_tables` | List discovered node/edge graph tables and their endpoint columns | `{}` |
| `subscribe_events` | Drain change-feed events for a table | `{"table": "edges", "filter": "...", "max_events": 100, "timeout_ms": 1000}` |
| `list_embedding_models` | Report the active embedding provider/model/dimension and list curated local models | `{}` |
| `hybrid_search` | BM25 + dense vector search fused with Reciprocal Rank Fusion (embeds `query_text` when no vector is given) | `{"table": "...", "query_text": "...", "vector_col": "embedding", "text_col": "content", "top_k": 10, "rrf_k": 60}` |
| `graph_rag_search` | Regional graph retrieval (Graph RAG / DRIFT) around seed nodes via `graph_neighbors` / `graph_shortest_path` / `graph_subgraph` | `{"table": "edges", "seeds": ["101"], "hops": 2, "mode": "neighbors", "top_k": 50}` |
| `store_memory` | Store an agent memory in `scratch.agent_memories` (auto-embedded when a provider is configured) | `{"key": "...", "content": "...", "tags": ["..."], "embedding": [...]}` |
| `recall_memory` | Recall agent memories by vector similarity or lexical search | `{"query": "...", "tag": "...", "top_k": 5, "embedding": [...]}` |
| `ingest_records` | Ingest structured JSON records into a scratch table (auto-creates; optional `embed_col`) | `{"table_name": "...", "records": [{...}], "embed_col": "text"}` |
| `ingest_file` | Ingest a local file (docx, pptx, xlsx/xls/ods, xml, zst/zstd, zip, pdf, images, code, markdown, text, json) into a scratch table | `{"file_path": "/abs/path", "table_name": "...", "chunk_size": 500, "embed_chunks": false}` |

The MCP server also rejects every write to a schema the catalog policy does not
allow (`guard_schema_writes`) — the same policy enforcement as the search
gateway.

### Scratch namespace and TTL

An authenticated session (JWT `sub` or API-key id) gets its **own** writable
scratch namespace, `scratch_<subject>` (lowercased, non-alphanumerics collapsed
to `_`, subject part bounded to 40 characters), and loses the shared `scratch`
write grant — two agents never share scratch tables. Unqualified scratch
writes (`create_scratch_table`, `ingest_records`, `ingest_file`,
`store_memory`) land in that namespace; a write to another session's namespace
is denied by the same policy check as any other schema.

Tables in a session scratch namespace expire after `BDB_MCP_SCRATCH_TTL_SECS`
(default `86400` = 24 h; `0` disables expiry): a sweep on each `tools/call`
drops tables whose first-seen time is older than the TTL. Tables in a
policy-granted shared schema are never collected.

### Resources

Tables are exposed as read-only resources:
* URI format: `benodb://tables/{schema}/{table}`
* Content: JSON schema representation including field types, partitions, and index coverage.

---

## Example Agent Workflow

An AI agent uses the MCP server to solve retrieval tasks in a structured sequence:
1. **Discover**: Calls `list_graph_tables` to identify available tables.
2. **Schema**: Reads `benodb://tables/default/documents` to understand available columns and vector dimensions.
3. **Retrieve**: Calls `execute_sql` with pgvector similarity operators (`<->`, `<=>`) or graph table functions (`graph_neighbors`).
4. **Synthesize**: Answers the user request using the grounded result set.
