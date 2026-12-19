# Arrow Flight SQL Gateway (`benodb-flight`)

`benodb-flight` provides a high-performance Apache Arrow Flight and Flight SQL network interface over BenoDB.

---

## Architecture & Deployment Model

BenoDB is **serverless-first**: applications with native language support (Python, Rust, JVM via Spark/Trino) embed the engine directly in-process without needing a database server.

For network clients, polyglot applications (Go, C++, Node.js), and BI tools that communicate via JDBC/ODBC/ADBC, the optional Flight SQL server exposes the engine over standard gRPC.

> **Architecture Note:** Arrow Flight SQL currently provides **single-process server access**. Distributed coordinator scheduling or multi-node clustered execution is not implied by Flight SQL support.

```
Client Application (JDBC / ODBC / ADBC / Go / C++ / BI tools)
                    │
                    ▼
         Arrow Flight SQL (gRPC / HTTP/2)
                    │
                    ▼
         BenoDbFlightSqlService
                    │
                    ▼
            BenoDbSession
                    │
                    ▼
       DataFusion Query Engine + BenoDB Core
```

---

## ⚠️ Security & Authentication

* **Stateless Authentication**: The server supports stateless authentication via static API keys (`BDB_API_KEY`) and JWT tokens (HS256 shared secret or RS256 IdP public keys). Tokens are transmitted via the gRPC `authorization: Bearer <token>` metadata header.
* **No Native TLS**: The server binary does **not** terminate TLS natively. When exposed across network boundaries, deploy behind a reverse proxy (e.g., Envoy, NGINX, AWS ALB) that handles TLS termination and certificates.
* **Binding**: Defaults to `127.0.0.1:50051`. For hardened environments, set `BDB_AUTH_REQUIRED=true` to fail closed if unauthenticated requests arrive.

---

## Configuration

Configure the server via environment variables:

| Variable | Description | Default |
|:---|:---|:---|
| `BDB_FLIGHT_BIND` | Bind address for gRPC listener | `127.0.0.1` |
| `BDB_FLIGHT_PORT` | Port for Flight SQL listener | `50051` |
| `BDB_FLIGHT_MAX_ROWS` | Row cap applied to Arrow Flight result sets | `100000` |
| `BDB_FLIGHT_READ_ONLY` | Refuse DDL, DML, and ingest. Set to `1`/`true` | Unset (writes enabled) |
| `BDB_WAREHOUSE` | Default storage warehouse for created tables | `./data` |
| `BDB_CONFIG` | Path to catalog configuration TOML | Unset |
| `BDB_API_KEY` | Shared secret API key for client auth | Unset |
| `BDB_JWT_SECRET` | Secret for HMAC-SHA256 JWT tokens | Unset |
| `BDB_AUTH_REQUIRED` | Fail closed on unauthenticated requests | `false` |
| `BDB_METRICS_BIND` | HTTP metrics listener address | `127.0.0.1` |
| `BDB_METRICS_PORT` | HTTP Prometheus metrics port | `9090` |
| `BDB_GPU_DEVICE` | GPU device or comma-separated pool (`cuda:0,cuda:1`); pool assigns devices per worker thread | unset (`auto`) |

---

## Running the Server

Build and start the server:

```bash
cargo run --release -p benodb-flight
```

Or run via Docker:

```bash
docker run -p 50051:50051 -p 9090:9090 \
  -e BDB_API_KEY="your-secret-key" \
  -e BDB_WAREHOUSE="s3://my-bucket/warehouse" \
  benodb-flight:latest
```

---

## Client Usage Examples

### 1. Python via ADBC (Arrow Database Connectivity)

```python
import pyarrow.flight as flight
from adbc_driver_flightsql import dbapi

# Connect with Bearer authentication
conn = dbapi.connect(
    uri="grpc://127.0.0.1:50051",
    db_kwargs={
        "adbc.flight.sql.rpc.call_header.authorization": "Bearer your-secret-key"
    }
)

with conn.cursor() as cur:
    cur.execute("SELECT id, title FROM documents ORDER BY id LIMIT 10")
    results = cur.fetchallarrow()
    print(results)
```

### 2. DuckDB

```sql
INSTALL flight;
LOAD flight;

-- Query BenoDB via Flight SQL
SELECT * FROM flight_sql_query('grpc://127.0.0.1:50051', 'SELECT * FROM documents');
```

### 3. BI & SQL Tools (DBeaver, Tableau, Superset)

Use the standard Apache Arrow Flight SQL JDBC driver. Configure the connection URL as:
```
jdbc:arrow-flight-sql://127.0.0.1:50051?useEncryption=false
```

---

## Maintenance & Cluster Indexing

Any Flight SQL client can execute table-level index compaction and cache warming via standard SQL DDL statement updates or custom Flight Actions:

```sql
-- Rebuild global Voronoi cluster index into rolling <= 512 MiB Puffin shards
ALTER TABLE documents EXECUTE rebuild_cluster_index(
    column => 'embedding',
    k => 1024,
    m => 16,
    ef_construction => 200,
    target_shard_mb => 512
);

-- Pre-warm Voronoi centroid router and active shards into RAM
ALTER TABLE documents EXECUTE warmup(
    n_probes => 500,
    max_memory_gb => 8.0
);
```

Clients calling `client.do_action("rebuild_cluster_index", body)` or `client.do_action("warmup", body)` can pass JSON payloads to achieve the same maintenance operations over Flight RPC.

---

## Flight SQL Surface

The server implements the Arrow Flight SQL protocol on top of the engine
session, so every statement executed over Flight gets the full BenoDB SQL
surface — UDFs, DDL, `ALTER TABLE … EXECUTE <action>`, `AS OF` snapshot time
travel and the graph table functions — with no per-RPC reimplementation.

| Area | RPCs / actions |
|------|----------------|
| Queries | `GetFlightInfo(CommandStatementQuery)` / `DoGetStatement`; prepared statements (`ActionCreatePreparedStatement`, `GetFlightInfoPreparedStatement`, `DoPutPreparedStatementQuery`, `DoPutPreparedStatementUpdate`, `ActionClosePreparedStatement`) |
| Metadata | catalogs, schemas, tables, table types, `SqlInfo`, XDBC type info, primary keys (`GetFlightInfoPrimaryKeys` / `DoGetPrimaryKeys`), exported keys, imported keys, cross-reference |
| Transactions | `ActionBeginTransaction` / `ActionEndTransaction`; the ADBC `SetAutocommit` action stages statements per session and commits them when autocommit is re-enabled |
| Writes & ingest | `DoPut(CommandStatementUpdate)`, prepared-statement update, and statement ingest (`DoPut(CommandStatementIngest)`, Arrow stream → `INSERT INTO <table>`). Every mutation is guarded by `require_write_access` — `BDB_FLIGHT_READ_ONLY` plus the RBAC `Write` action |
| Maintenance actions | `do_action("rebuild_cluster_index", json)` and `do_action("warmup", json)` (equivalent to the `ALTER TABLE … EXECUTE` forms above) |
| Change feed | Ticket `type.googleapis.com/benodb.Subscribe` with JSON `{"table": "...", "filter": "...", "max_events": 100, "timeout_ms": 1000, "follow": false}` streams `event_type`/`rows` messages from the table's committed change feed. `follow: true` keeps the stream open (continuous; `max_events: 0` = unbounded) until the client disconnects; the default is a one-shot drain bounded by `max_events` / `timeout_ms`. Also available as `DoExchange`: the first request message's `data_header` is a prost-encoded Flight SQL `Any` (`type_url` + the same JSON body). Backpressure is the response stream itself and a disconnect drops the subscription. |

