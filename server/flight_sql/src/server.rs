use arrow_flight::sql::ProstMessageExt;
use arrow_flight::sql::metadata::SqlInfoDataBuilder;
use arrow_flight::sql::server::FlightSqlService;
use arrow_flight::sql::{
    ActionBeginTransactionRequest, ActionBeginTransactionResult,
    ActionClosePreparedStatementRequest, ActionCreatePreparedStatementRequest,
    ActionCreatePreparedStatementResult, ActionEndTransactionRequest, Any, Command,
    CommandGetCatalogs, CommandGetCrossReference, CommandGetDbSchemas, CommandGetExportedKeys,
    CommandGetImportedKeys, CommandGetPrimaryKeys, CommandGetSqlInfo, CommandGetTableTypes,
    CommandGetTables, CommandGetXdbcTypeInfo, CommandPreparedStatementQuery,
    CommandPreparedStatementUpdate, CommandStatementIngest, CommandStatementQuery,
    CommandStatementUpdate, SqlInfo, TicketStatementQuery,
};
use arrow_flight::{
    Action, FlightData, FlightDescriptor, FlightEndpoint, FlightInfo, HandshakeRequest,
    HandshakeResponse, IpcMessage, SchemaAsIpc, Ticket,
};
use futures::TryStreamExt;
use futures::stream::BoxStream;
use prost::Message;
use tonic::{Request, Response, Status, Streaming};

#[derive(Clone)]
pub struct BenoDbFlightSqlService {
    pub session: benodb::core::sql::session::BenoDbSession,
    /// Per-session transaction state. Flight SQL carries no connection handle
    /// on the wire, so sessions are keyed by an explicit
    /// `x-benodb-session-id` header, else the peer address, else `default`.
    /// A single global state let one client's COMMIT publish another client's
    /// staged statements.
    sessions:
        std::sync::Arc<tokio::sync::Mutex<std::collections::HashMap<String, TransactionState>>>,
    prepared: std::sync::Arc<tokio::sync::Mutex<std::collections::HashMap<Vec<u8>, String>>>,
}

/// Generate a unique prepared-statement handle.
fn new_statement_handle() -> Vec<u8> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    format!("stmt-{}", COUNTER.fetch_add(1, Ordering::Relaxed)).into_bytes()
}

/// Generate a unique transaction id (one per `BeginTransaction`).
fn new_transaction_id() -> Vec<u8> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    format!("benodb-tx-{}", COUNTER.fetch_add(1, Ordering::Relaxed)).into_bytes()
}

/// Transaction state for the Flight SQL session.
///
/// BenoDB commits are Iceberg snapshots: a transaction stages statements
/// and publishes them as a single snapshot on COMMIT (or discards them on
/// ROLLBACK). Autocommit (the default) executes each statement immediately.
struct TransactionState {
    autocommit: bool,
    staged: Vec<String>,
}

/// Upper bound on resident session entries.
///
/// Entries are removed on COMMIT/ROLLBACK, but a client that disconnects
/// mid-transaction never sends either, and the map had no other eviction path:
/// every ephemeral port that opened a transaction left an entry behind.
const MAX_SESSIONS: usize = 1024;

/// Borrow (or create) a session entry, keeping the map bounded.
///
/// Reclaims an idle entry before refusing, so a long-running server with many
/// short transactions does not hit the ceiling; a server with that many *open*
/// transactions reports the condition rather than growing without limit.
fn session_mut(
    sessions: &mut std::collections::HashMap<String, TransactionState>,
    key: String,
) -> Result<&mut TransactionState, Status> {
    if !sessions.contains_key(&key) && sessions.len() >= MAX_SESSIONS {
        let idle = sessions
            .iter()
            .find(|(_, tx)| tx.staged.is_empty() && tx.autocommit)
            .map(|(k, _)| k.clone());
        match idle {
            Some(idle_key) => {
                sessions.remove(&idle_key);
            }
            None => {
                return Err(Status::resource_exhausted(format!(
                    "{MAX_SESSIONS} Flight SQL sessions are open; commit or roll back a transaction"
                )));
            }
        }
    }
    Ok(sessions.entry(key).or_default())
}

/// Whether the Flight SQL server must refuse writes.
///
/// `BDB_FLIGHT_READ_ONLY` is a boolean switch: `1` or `true` enables it.
/// Bare presence is deliberately not enough, so `BDB_FLIGHT_READ_ONLY=0`
/// still allows DDL/DML and ingest.
fn flight_read_only() -> bool {
    std::env::var("BDB_FLIGHT_READ_ONLY")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Enforce write authorization for Flight SQL mutations (DDL, DML, ingest,
/// transactions, and maintenance actions).
///
/// Always rejects writes when `BDB_FLIGHT_READ_ONLY` is set. When the auth
/// interceptor attached [`benodb::core::auth::AuthClaims`], the caller's role
/// bindings are evaluated against the unified RBAC model
/// ([`benodb::core::auth::Action::Write`]), the same vocabulary `bdb-search`
/// enforces on ports 9200/6333.
fn require_write_access<T>(request: &Request<T>) -> Result<(), Status> {
    if flight_read_only() {
        return Err(Status::permission_denied("Server is in read-only mode"));
    }
    if let Some(claims) = request.extensions().get::<benodb::core::auth::AuthClaims>()
        && !claims.can(benodb::core::auth::Action::Write)
    {
        return Err(Status::permission_denied(
            "write role required for writes (admin, writer, or editor)",
        ));
    }
    Ok(())
}

/// Reject SQL injection payloads when building internal `ALTER TABLE` /
/// `INSERT INTO` strings from Flight metadata or JSON action bodies.
fn validate_sql_identifier(ident: &str, kind: &str) -> Result<(), Status> {
    if ident.is_empty() {
        return Err(Status::invalid_argument(format!("{kind} cannot be empty")));
    }
    for part in ident.split('.') {
        let mut chars = part.chars();
        let Some(first) = chars.next() else {
            return Err(Status::invalid_argument(format!(
                "invalid {kind} identifier '{ident}'"
            )));
        };
        if !(first.is_ascii_alphabetic() || first == '_')
            || !chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(Status::invalid_argument(format!(
                "invalid {kind} identifier '{ident}'"
            )));
        }
    }
    Ok(())
}

/// Marker used to translate the streaming row cap into `RESOURCE_EXHAUSTED`.
const ROW_LIMIT_MARKER: &str = "Query exceeded row limit of";

/// Encode a DataFusion result stream as Arrow Flight data.
///
/// The plan already carries a `LIMIT max_rows + 1`; the guard below rejects the
/// extra row so a runaway query is reported as `RESOURCE_EXHAUSTED` instead of
/// being buffered. Because this is a lazy stream, dropping it (client
/// cancellation) drops the physical plan's stream and stops execution.
fn stream_batches_as_flight_data(
    schema: std::sync::Arc<arrow::datatypes::Schema>,
    batch_stream: datafusion::physical_plan::SendableRecordBatchStream,
    max_rows: usize,
) -> BoxStream<'static, Result<FlightData, Status>> {
    use futures::StreamExt;

    let mut emitted = 0usize;
    let guarded = batch_stream.map(move |item| {
        let batch =
            item.map_err(|e| arrow_flight::error::FlightError::ExternalError(Box::new(e)))?;
        emitted += batch.num_rows();
        if emitted > max_rows {
            return Err(arrow_flight::error::FlightError::ExternalError(Box::new(
                std::io::Error::other(format!("{} {}", ROW_LIMIT_MARKER, max_rows)),
            )));
        }
        Ok(batch)
    });

    Box::pin(
        arrow_flight::encode::FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(guarded)
            .map_err(|e| {
                let message = e.to_string();
                if message.contains(ROW_LIMIT_MARKER) {
                    Status::resource_exhausted(message)
                } else {
                    Status::internal(message)
                }
            }),
    )
}

impl Default for TransactionState {
    fn default() -> Self {
        Self {
            autocommit: true,
            staged: Vec::new(),
        }
    }
}

/// Arrow schema for the Flight SQL `GetPrimaryKeys` result.
fn primary_keys_schema() -> std::sync::Arc<arrow::datatypes::Schema> {
    use arrow::datatypes::{DataType, Field, Schema};
    std::sync::Arc::new(Schema::new(vec![
        Field::new("catalog_name", DataType::Utf8, true),
        Field::new("db_schema_name", DataType::Utf8, true),
        Field::new("table_name", DataType::Utf8, false),
        Field::new("column_name", DataType::Utf8, false),
        Field::new("key_name", DataType::Utf8, true),
        Field::new("key_sequence", DataType::Int32, false),
    ]))
}

/// Parse the `SetAutocommit` action body. The ADBC driver sends a protobuf
/// message with a single `bool autocommit` field (tag 1, varint); fall back to
/// treating a non-empty body's first byte as the flag.
fn parse_autocommit_body(body: &[u8]) -> bool {
    if body.is_empty() {
        return true;
    }
    if body.len() >= 2 && body[0] == 0x08 {
        return body[1] != 0;
    }
    body[0] != 0
}

/// Identity used to scope transaction state to one client.
///
/// An explicit `x-benodb-session-id` header wins (drivers and tests can pin
/// it); otherwise the peer address separates connections; requests with no
/// peer (in-process calls) share the `default` session.
fn session_key<T>(request: &Request<T>) -> String {
    let subject = request
        .extensions()
        .get::<benodb::core::auth::AuthClaims>()
        .map(|c| c.subject.clone());
    let peer = request.remote_addr().map(|a| a.to_string());
    if let Some(id) = request.metadata().get("x-benodb-session-id")
        && let Ok(value) = id.to_str()
        && !value.is_empty()
    {
        // Scope the pin to the caller. A bare `hdr:{value}` let any two
        // clients that sent the same header share one
        // `TransactionState`, so one could stage SQL into the other's
        // transaction and commit it. Authenticated callers are separated
        // by subject; unauthenticated ones by peer address.
        return match subject {
            Some(subject) => format!("hdr:{subject}:{value}"),
            None => format!("hdr:{}:{value}", peer.as_deref().unwrap_or("-")),
        };
    }
    match peer {
        Some(addr) => format!("peer:{addr}"),
        None => "default".to_string(),
    }
}

impl BenoDbFlightSqlService {
    pub fn new(session: benodb::core::sql::session::BenoDbSession) -> Self {
        Self {
            session,
            sessions: std::sync::Arc::new(
                tokio::sync::Mutex::new(std::collections::HashMap::new()),
            ),
            prepared: std::sync::Arc::new(
                tokio::sync::Mutex::new(std::collections::HashMap::new()),
            ),
        }
    }

    /// Build the `benodb.Subscribe` event stream for a ticket / exchange (#117).
    async fn subscribe_stream(
        &self,
        req: SubscribeRequest,
    ) -> Result<BoxStream<'static, Result<FlightData, Status>>, Status> {
        if req.table.trim().is_empty() {
            return Err(Status::invalid_argument("subscribe: 'table' is required"));
        }
        let table = self.session.resolve_table(&req.table).await.map_err(|e| {
            Status::invalid_argument(format!("subscribe: table '{}': {e}", req.table))
        })?;
        let sub = if req.filter.trim().is_empty() {
            table.subscribe()
        } else {
            table.subscribe_filtered(req.filter.clone())
        };
        let max_events = effective_max_events(&req);
        let timeout_ms = effective_timeout_ms(&req);
        Ok(subscribe_flight_stream(
            sub, max_events, req.follow, timeout_ms,
        ))
    }

    /// Look up the SQL for a prepared-statement handle.
    async fn prepared_sql(&self, handle: &[u8]) -> Result<String, Status> {
        self.prepared
            .lock()
            .await
            .get(handle)
            .cloned()
            .ok_or_else(|| Status::invalid_argument("unknown prepared statement handle"))
    }

    /// Execute a statement immediately and return its result batches.
    async fn execute_statement(
        &self,
        sql: &str,
    ) -> Result<Vec<arrow::record_batch::RecordBatch>, Status> {
        if flight_read_only()
            && (self.session.is_ddl(sql).await.unwrap_or(true)
                || self.session.is_dml(sql).await.unwrap_or(true))
        {
            return Err(Status::permission_denied("Server is in read-only mode"));
        }
        let mut df = self
            .session
            .sql_to_df(sql)
            .await
            .map_err(|e| Status::internal(format!("Error executing statement: {}", e)))?;

        let max_rows = std::env::var("BDB_FLIGHT_MAX_ROWS")
            .unwrap_or_else(|_| "100000".to_string())
            .parse::<usize>()
            .unwrap_or(100000);

        df = df
            .limit(0, Some(max_rows + 1))
            .map_err(|e| Status::internal(format!("Error setting limit: {}", e)))?;

        let batches = df
            .collect()
            .await
            .map_err(|e| Status::internal(format!("Error collecting execution result: {}", e)))?;

        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        if total_rows > max_rows {
            return Err(Status::resource_exhausted(format!(
                "Query exceeded row limit of {}",
                max_rows
            )));
        }

        Ok(batches)
    }
}

/// Custom Flight ticket type for a live subscription. A client sends a
/// `Command::Unknown(Any)` with this `type_url` and a JSON body; the server
/// streams the drained events back. This is the true-streaming counterpart of
/// the `subscribe_events` SQL table function.
const SUBSCRIBE_TYPE_URL: &str = "type.googleapis.com/benodb.Subscribe";

/// JSON body of a subscription ticket (`benodb.Subscribe`).
#[derive(serde::Deserialize)]
struct SubscribeRequest {
    table: String,
    #[serde(default)]
    filter: String,
    /// Cap on emitted events. Omitted: 100 for a one-shot drain, unbounded in
    /// `follow` mode. `0` means unbounded in `follow` mode.
    #[serde(default)]
    max_events: Option<u64>,
    /// Wait budget (ms) of a one-shot drain; default 1000.
    #[serde(default)]
    timeout_ms: Option<u64>,
    /// Keep the stream open and emit committed changes as they happen (#117)
    /// until `max_events` is reached (0 = unbounded) or the client disconnects.
    #[serde(default)]
    follow: bool,
}

fn default_max_events() -> u64 {
    100
}
fn default_timeout_ms() -> u64 {
    1000
}

/// Effective one-shot event cap.
fn effective_max_events(req: &SubscribeRequest) -> u64 {
    match (req.follow, req.max_events) {
        // follow + 0 => unbounded
        (true, Some(0)) => 0,
        (true, None) => 0,
        (_, Some(n)) => n,
        (false, None) => default_max_events(),
    }
}

fn effective_timeout_ms(req: &SubscribeRequest) -> u64 {
    req.timeout_ms.unwrap_or_else(default_timeout_ms).max(1)
}

/// Arrow schema of the `subscribe_events` result (one row per event).
fn subscribe_events_schema() -> std::sync::Arc<arrow::datatypes::Schema> {
    use arrow::datatypes::{DataType, Field, Schema};
    std::sync::Arc::new(Schema::new(vec![
        Field::new("event_type", DataType::Utf8, false),
        Field::new("rows", DataType::Int64, false),
    ]))
}

/// Committed-change subscription stream (`benodb.Subscribe`, #117).
///
/// Emits the `subscribe_events` schema once, then one `FlightData` message per
/// change event (`event_type` = `batch` | `commit`, `rows`). Events come from
/// the table's committed change feed (`Table::subscribe[_filtered]`), so only
/// committed snapshots are ever streamed.
///
/// * `follow = true`: the stream stays open, emitting events as commits land,
///   until `max_events` (0 = unbounded) or the client drops the stream.
/// * `follow = false`: a one-shot drain that ends after `max_events` events or
///   `timeout_ms` without another event.
///
/// Backpressure is the stream itself: `recv()` is not awaited until the gRPC
/// response stream is polled again. A client disconnect drops the stream, which
/// drops the `Subscription` (unsubscribing) — there is no server-side buffer.
fn subscribe_flight_stream(
    sub: benodb::core::table::Subscription,
    max_events: u64,
    follow: bool,
    timeout_ms: u64,
) -> BoxStream<'static, Result<FlightData, Status>> {
    use futures::StreamExt as _;
    use std::time::{Duration, Instant};

    let schema = subscribe_events_schema();
    let options = datafusion::arrow::ipc::writer::IpcWriteOptions::default();
    let schema_fd: FlightData = SchemaAsIpc::new(schema.as_ref(), &options).into();

    let deadline: Option<Instant> = if follow {
        None
    } else {
        Some(Instant::now() + Duration::from_millis(timeout_ms))
    };
    let limit: Option<u64> = if max_events == 0 {
        None
    } else {
        Some(max_events)
    };

    let events = futures::stream::unfold(
        (sub, schema, limit, deadline, false),
        move |(mut sub, schema, limit, deadline, failed)| async move {
            if failed {
                return None;
            }
            loop {
                if limit == Some(0) {
                    return None;
                }
                let recv_fut = sub.recv();
                let ev = match deadline {
                    Some(dl) => {
                        let now = Instant::now();
                        if now >= dl {
                            return None;
                        }
                        match tokio::time::timeout(dl - now, recv_fut).await {
                            Ok(r) => r,
                            Err(_) => return None,
                        }
                    }
                    None => recv_fut.await,
                };
                match ev {
                    Ok(event) => {
                        let (event_type, rows) = match event {
                            benodb::core::table::TableEvent::Batch(b) => {
                                ("batch", b.num_rows() as i64)
                            }
                            benodb::core::table::TableEvent::Commit { rows } => {
                                ("commit", rows as i64)
                            }
                        };
                        let batch = match arrow::record_batch::RecordBatch::try_new(
                            schema.clone(),
                            vec![
                                std::sync::Arc::new(arrow::array::StringArray::from(vec![
                                    event_type,
                                ])),
                                std::sync::Arc::new(arrow::array::Int64Array::from(vec![rows])),
                            ],
                        ) {
                            Ok(b) => b,
                            Err(e) => {
                                return Some((
                                    Err(Status::internal(format!(
                                        "subscription batch build failed: {e}"
                                    ))),
                                    (sub, schema, limit, deadline, true),
                                ));
                            }
                        };
                        let fds = match arrow_flight::utils::batches_to_flight_data(
                            schema.as_ref(),
                            vec![batch],
                        ) {
                            Ok(f) => f,
                            Err(e) => {
                                return Some((
                                    Err(Status::internal(format!(
                                        "subscription encode failed: {e}"
                                    ))),
                                    (sub, schema, limit, deadline, true),
                                ));
                            }
                        };
                        // Skip the schema message: the schema was emitted once up front.
                        let Some(fd) = fds.into_iter().nth(1) else {
                            continue;
                        };
                        let next_limit = limit.map(|n| n.saturating_sub(1));
                        return Some((Ok(fd), (sub, schema, next_limit, deadline, false)));
                    }
                    Err(e) => {
                        return Some((
                            Err(Status::internal(format!("subscription closed: {e}"))),
                            (sub, schema, limit, deadline, true),
                        ));
                    }
                }
            }
        },
    );

    Box::pin(futures::stream::once(async move { Ok(schema_fd) }).chain(events))
}

#[tonic::async_trait]
impl FlightSqlService for BenoDbFlightSqlService {
    type FlightService = BenoDbFlightSqlService;

    async fn do_handshake(
        &self,
        _request: Request<Streaming<HandshakeRequest>>,
    ) -> Result<Response<BoxStream<'static, Result<HandshakeResponse, Status>>>, Status> {
        // BenoDB does not require authentication; return a connection id
        // so clients can correlate requests.
        let response = HandshakeResponse {
            protocol_version: 0,
            payload: new_statement_handle().into(),
        };
        let stream = futures::stream::iter(vec![Ok(response)]);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_get_fallback(
        &self,
        _request: Request<Ticket>,
        message: Any,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        if message.type_url != SUBSCRIBE_TYPE_URL {
            return Err(Status::unimplemented(format!(
                "do_get_fallback not implemented for: {:?}",
                message.type_url
            )));
        }
        let req: SubscribeRequest = serde_json::from_slice(message.value.as_ref())
            .map_err(|e| Status::invalid_argument(format!("invalid subscribe ticket: {e}")))?;
        let stream = self.subscribe_stream(req).await?;
        Ok(Response::new(stream))
    }

    /// `DoExchange` subscription (#117): the first client message is a
    /// `FlightData` whose `data_header` is a prost-encoded Flight SQL `Any`
    /// (`type_url = type.googleapis.com/benodb.Subscribe`, JSON body as for the
    /// `DoGet` ticket). The response is the same event stream as `DoGet`.
    async fn do_exchange_fallback(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let mut inbound = request.into_inner();
        let first = inbound
            .message()
            .await
            .map_err(|e| Status::internal(format!("do_exchange: read request failed: {e}")))?
            .ok_or_else(|| Status::invalid_argument("do_exchange: empty request stream"))?;
        let any = Any::decode(first.data_header.as_ref()).map_err(|e| {
            Status::invalid_argument(format!(
                "do_exchange: data_header is not a packaged Any command: {e}"
            ))
        })?;
        if any.type_url != SUBSCRIBE_TYPE_URL {
            return Err(Status::invalid_argument(format!(
                "do_exchange: unsupported command type {}",
                any.type_url
            )));
        }
        let req: SubscribeRequest = serde_json::from_slice(any.value.as_ref())
            .map_err(|e| Status::invalid_argument(format!("invalid subscribe body: {e}")))?;
        let stream = self.subscribe_stream(req).await?;
        Ok(Response::new(stream))
    }

    async fn get_flight_info_fallback(
        &self,
        cmd: Command,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        if let Command::Unknown(any) = &cmd
            && any.type_url == SUBSCRIBE_TYPE_URL
        {
            let options = datafusion::arrow::ipc::writer::IpcWriteOptions::default();
            let schema = subscribe_events_schema();
            let schema_as_ipc = SchemaAsIpc::new(schema.as_ref(), &options);
            let schema_bytes = IpcMessage::try_from(schema_as_ipc)
                .map_err(|e| Status::internal(e.to_string()))?
                .0;
            let ticket = Ticket::new(any.encode_to_vec());
            let endpoint = FlightEndpoint {
                ticket: Some(ticket),
                location: vec![],
                ..Default::default()
            };
            return Ok(Response::new(FlightInfo {
                schema: schema_bytes,
                endpoint: vec![endpoint],
                flight_descriptor: Some(request.into_inner()),
                total_bytes: -1,
                total_records: -1,
                ordered: false,
                app_metadata: vec![].into(),
            }));
        }
        Err(Status::unimplemented(format!(
            "get_flight_info: invalid request: {}",
            cmd.type_url()
        )))
    }

    async fn get_flight_info_statement(
        &self,
        query: CommandStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let sql = query.query.clone();

        // When autocommit is off, stage the statement and return an empty
        // result set; it runs as part of the transaction on COMMIT.
        let key = session_key(&request);
        let can_stage = {
            let sessions = self.sessions.lock().await;
            !sessions.get(&key).map(|tx| tx.autocommit).unwrap_or(true)
        };
        if can_stage {
            if self.session.is_ddl(&sql).await.unwrap_or(true)
                || self.session.is_dml(&sql).await.unwrap_or(true)
            {
                require_write_access(&request)?;
            }
            let staged = {
                let mut sessions = self.sessions.lock().await;
                let tx = session_mut(&mut sessions, key)?;
                if !tx.autocommit {
                    tx.staged.push(sql.clone());
                    true
                } else {
                    false
                }
            };
            if staged {
                let options = datafusion::arrow::ipc::writer::IpcWriteOptions::default();
                let empty = datafusion::arrow::datatypes::Schema::empty();
                let schema_as_ipc = SchemaAsIpc::new(&empty, &options);
                let schema_bytes = IpcMessage::try_from(schema_as_ipc)
                    .map_err(|e| Status::internal(e.to_string()))?
                    .0;
                let flight_info = FlightInfo {
                    schema: schema_bytes,
                    endpoint: vec![],
                    flight_descriptor: Some(request.into_inner()),
                    total_bytes: -1,
                    total_records: -1,
                    ordered: false,
                    app_metadata: vec![].into(),
                };
                return Ok(Response::new(flight_info));
            }
        }

        // DDL statements have no result set. Execute them here and return a
        // FlightInfo with no endpoints: ADBC's ExecuteQuery cancels the
        // follow-up DoGet when the schema is empty, so the statement would
        // otherwise never run.
        if self.session.is_ddl(&sql).await.unwrap_or(true)
            || self.session.is_dml(&sql).await.unwrap_or(true)
        {
            require_write_access(&request)?;
            self.execute_statement(&sql).await?;
            let options = datafusion::arrow::ipc::writer::IpcWriteOptions::default();
            let empty = datafusion::arrow::datatypes::Schema::empty();
            let schema_as_ipc = SchemaAsIpc::new(&empty, &options);
            let schema_bytes = IpcMessage::try_from(schema_as_ipc)
                .map_err(|e| Status::internal(e.to_string()))?
                .0;
            let flight_info = FlightInfo {
                schema: schema_bytes,
                endpoint: vec![],
                flight_descriptor: Some(request.into_inner()),
                total_bytes: -1,
                total_records: -1,
                ordered: false,
                app_metadata: vec![].into(),
            };
            return Ok(Response::new(flight_info));
        }

        let schema = self
            .session
            .get_schema(&sql)
            .await
            .map_err(|e| Status::internal(format!("Error planning query: {}", e)))?;

        let options = datafusion::arrow::ipc::writer::IpcWriteOptions::default();
        let schema_as_ipc = SchemaAsIpc::new(schema.as_ref(), &options);
        let schema_bytes = IpcMessage::try_from(schema_as_ipc)
            .map_err(|e| Status::internal(e.to_string()))?
            .0;

        let ticket_query = TicketStatementQuery {
            statement_handle: sql.into_bytes().into(),
        };
        let ticket = Ticket::new(ticket_query.as_any().encode_to_vec());

        let endpoint = FlightEndpoint {
            ticket: Some(ticket),
            location: vec![],
            ..Default::default()
        };

        let flight_info = FlightInfo {
            schema: schema_bytes,
            endpoint: vec![endpoint],
            flight_descriptor: Some(request.into_inner()),
            total_bytes: -1,
            total_records: -1,
            ordered: false,
            app_metadata: vec![].into(),
        };

        Ok(Response::new(flight_info))
    }

    async fn get_flight_info_prepared_statement(
        &self,
        cmd: CommandPreparedStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let sql = self.prepared_sql(&cmd.prepared_statement_handle).await?;

        // DDL statements have no result set. Execute them here and return a
        // FlightInfo with no endpoints: ADBC's ExecuteQuery cancels the
        // follow-up DoGet when the schema is empty, so the statement would
        // otherwise never run.
        if self.session.is_ddl(&sql).await.unwrap_or(true)
            || self.session.is_dml(&sql).await.unwrap_or(true)
        {
            require_write_access(&request)?;
            self.execute_statement(&sql).await?;
            let options = datafusion::arrow::ipc::writer::IpcWriteOptions::default();
            let empty = datafusion::arrow::datatypes::Schema::empty();
            let schema_as_ipc = SchemaAsIpc::new(&empty, &options);
            let schema_bytes = IpcMessage::try_from(schema_as_ipc)
                .map_err(|e| Status::internal(e.to_string()))?
                .0;
            let flight_info = FlightInfo {
                schema: schema_bytes,
                endpoint: vec![],
                flight_descriptor: Some(request.into_inner()),
                total_bytes: -1,
                total_records: -1,
                ordered: false,
                app_metadata: vec![].into(),
            };
            return Ok(Response::new(flight_info));
        }

        let schema = self
            .session
            .get_schema(&sql)
            .await
            .map_err(|e| Status::internal(format!("Error planning query: {}", e)))?;

        let options = datafusion::arrow::ipc::writer::IpcWriteOptions::default();
        let schema_as_ipc = SchemaAsIpc::new(schema.as_ref(), &options);
        let schema_bytes = IpcMessage::try_from(schema_as_ipc)
            .map_err(|e| Status::internal(e.to_string()))?
            .0;

        let ticket_query = TicketStatementQuery {
            statement_handle: sql.into_bytes().into(),
        };
        let ticket = Ticket::new(ticket_query.as_any().encode_to_vec());
        let endpoint = FlightEndpoint {
            ticket: Some(ticket),
            location: vec![],
            ..Default::default()
        };
        let flight_info = FlightInfo {
            schema: schema_bytes,
            endpoint: vec![endpoint],
            flight_descriptor: Some(request.into_inner()),
            total_bytes: -1,
            total_records: -1,
            ordered: false,
            app_metadata: vec![].into(),
        };
        Ok(Response::new(flight_info))
    }

    async fn get_flight_info_catalogs(
        &self,
        query: CommandGetCatalogs,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let flight_descriptor = request.into_inner();
        let ticket = Ticket::new(query.as_any().encode_to_vec());
        let endpoint = FlightEndpoint::new().with_ticket(ticket);
        let flight_info = FlightInfo::new()
            .try_with_schema(&query.into_builder().schema())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_endpoint(endpoint)
            .with_descriptor(flight_descriptor);
        Ok(Response::new(flight_info))
    }

    async fn get_flight_info_schemas(
        &self,
        query: CommandGetDbSchemas,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let flight_descriptor = request.into_inner();
        let ticket = Ticket::new(query.as_any().encode_to_vec());
        let endpoint = FlightEndpoint::new().with_ticket(ticket);
        let flight_info = FlightInfo::new()
            .try_with_schema(&query.into_builder().schema())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_endpoint(endpoint)
            .with_descriptor(flight_descriptor);
        Ok(Response::new(flight_info))
    }

    async fn get_flight_info_tables(
        &self,
        query: CommandGetTables,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let flight_descriptor = request.into_inner();
        let ticket = Ticket::new(query.as_any().encode_to_vec());
        let endpoint = FlightEndpoint::new().with_ticket(ticket);
        let flight_info = FlightInfo::new()
            .try_with_schema(&query.into_builder().schema())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_endpoint(endpoint)
            .with_descriptor(flight_descriptor);
        Ok(Response::new(flight_info))
    }

    async fn get_flight_info_table_types(
        &self,
        query: CommandGetTableTypes,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let flight_descriptor = request.into_inner();
        let ticket = Ticket::new(query.as_any().encode_to_vec());
        let endpoint = FlightEndpoint::new().with_ticket(ticket);
        let flight_info = FlightInfo::new()
            .try_with_schema(&query.into_builder().schema())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_endpoint(endpoint)
            .with_descriptor(flight_descriptor);
        Ok(Response::new(flight_info))
    }

    async fn get_flight_info_sql_info(
        &self,
        query: CommandGetSqlInfo,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let flight_descriptor = request.into_inner();
        let ticket = Ticket::new(query.as_any().encode_to_vec());
        let endpoint = FlightEndpoint::new().with_ticket(ticket);

        let mut builder = SqlInfoDataBuilder::new();
        builder.append(SqlInfo::FlightSqlServerName, "BenoDB Flight SQL Server");
        builder.append(SqlInfo::FlightSqlServerVersion, "1");
        builder.append(SqlInfo::FlightSqlServerArrowVersion, "1.3");
        let sql_info_data = builder
            .build()
            .map_err(|e| Status::internal(e.to_string()))?;

        let flight_info = FlightInfo::new()
            .try_with_schema(query.into_builder(&sql_info_data).schema().as_ref())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_endpoint(endpoint)
            .with_descriptor(flight_descriptor);
        Ok(Response::new(flight_info))
    }

    async fn get_flight_info_primary_keys(
        &self,
        query: CommandGetPrimaryKeys,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let flight_descriptor = request.into_inner();
        let ticket = Ticket::new(query.as_any().encode_to_vec());
        let endpoint = FlightEndpoint::new().with_ticket(ticket);
        let flight_info = FlightInfo::new()
            .try_with_schema(&primary_keys_schema())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_endpoint(endpoint)
            .with_descriptor(flight_descriptor);
        Ok(Response::new(flight_info))
    }

    async fn get_flight_info_exported_keys(
        &self,
        _query: CommandGetExportedKeys,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        Err(Status::unimplemented("Not implemented"))
    }

    async fn get_flight_info_imported_keys(
        &self,
        _query: CommandGetImportedKeys,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        Err(Status::unimplemented("Not implemented"))
    }

    async fn get_flight_info_cross_reference(
        &self,
        _query: CommandGetCrossReference,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        Err(Status::unimplemented("Not implemented"))
    }

    async fn do_get_statement(
        &self,
        ticket: TicketStatementQuery,
        request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let sql = String::from_utf8(ticket.statement_handle.to_vec())
            .map_err(|e| Status::invalid_argument(e.to_string()))?;

        if self.session.is_ddl(&sql).await.unwrap_or(true)
            || self.session.is_dml(&sql).await.unwrap_or(true)
        {
            require_write_access(&request)?;
        }

        let mut df = self
            .session
            .sql_to_df(&sql)
            .await
            .map_err(|e| Status::internal(format!("Error planning query: {}", e)))?;

        let schema = df.schema().inner().clone();

        let max_rows = std::env::var("BDB_FLIGHT_MAX_ROWS")
            .unwrap_or_else(|_| "100000".to_string())
            .parse::<usize>()
            .unwrap_or(100000);

        // `saturating_add`: a pathological BDB_FLIGHT_MAX_ROWS value must not
        // overflow the plan limit.
        df = df
            .limit(0, Some(max_rows.saturating_add(1)))
            .map_err(|e| Status::internal(format!("Error setting limit: {}", e)))?;

        // Stream instead of `collect()`: a large result no longer has to fit in
        // memory before the first page is sent. Dropping the returned stream
        // (client cancellation) drops the DataFusion physical stream, which
        // stops execution.
        let batch_stream = df
            .execute_stream()
            .await
            .map_err(|e| Status::internal(format!("Error executing query: {}", e)))?;

        Ok(Response::new(stream_batches_as_flight_data(
            schema,
            batch_stream,
            max_rows,
        )))
    }

    async fn do_get_prepared_statement(
        &self,
        query: CommandPreparedStatementQuery,
        request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let sql = self.prepared_sql(&query.prepared_statement_handle).await?;
        if self.session.is_ddl(&sql).await.unwrap_or(true)
            || self.session.is_dml(&sql).await.unwrap_or(true)
        {
            require_write_access(&request)?;
        }
        let mut df = self
            .session
            .sql_to_df(&sql)
            .await
            .map_err(|e| Status::internal(format!("Error planning query: {}", e)))?;
        let schema = df.schema().inner().clone();

        let max_rows = std::env::var("BDB_FLIGHT_MAX_ROWS")
            .unwrap_or_else(|_| "100000".to_string())
            .parse::<usize>()
            .unwrap_or(100000);

        df = df
            .limit(0, Some(max_rows.saturating_add(1)))
            .map_err(|e| Status::internal(format!("Error setting limit: {}", e)))?;

        // Same streaming path as `do_get_statement`.
        let batch_stream = df
            .execute_stream()
            .await
            .map_err(|e| Status::internal(format!("Error executing query: {}", e)))?;

        Ok(Response::new(stream_batches_as_flight_data(
            schema,
            batch_stream,
            max_rows,
        )))
    }

    async fn do_get_catalogs(
        &self,
        query: CommandGetCatalogs,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let mut builder = query.into_builder();
        for catalog_name in self.session.get_ctx().catalog_names() {
            builder.append(catalog_name);
        }
        let schema = builder.schema();
        let batch = builder.build();
        let stream = arrow_flight::encode::FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures::stream::once(async { batch }))
            .map_err(|e| Status::internal(e.to_string()));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_get_schemas(
        &self,
        query: CommandGetDbSchemas,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let mut builder = query.into_builder();
        for catalog_name in self.session.get_ctx().catalog_names() {
            if let Some(catalog) = self.session.get_ctx().catalog(&catalog_name) {
                for schema_name in catalog.schema_names() {
                    builder.append(catalog_name.clone(), schema_name);
                }
            }
        }
        let schema = builder.schema();
        let batch = builder.build();
        let stream = arrow_flight::encode::FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures::stream::once(async { batch }))
            .map_err(|e| Status::internal(e.to_string()));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_get_tables(
        &self,
        query: CommandGetTables,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let mut builder = query.into_builder();
        let dummy_schema = datafusion::arrow::datatypes::Schema::empty();

        for catalog_name in self.session.get_ctx().catalog_names() {
            if let Some(catalog) = self.session.get_ctx().catalog(&catalog_name) {
                for schema_name in catalog.schema_names() {
                    if let Some(schema) = catalog.schema(&schema_name) {
                        for table_name in schema.table_names() {
                            let arrow_schema = match schema.table(&table_name).await {
                                Ok(Some(table)) => table.schema(),
                                _ => std::sync::Arc::new(dummy_schema.clone()),
                            };
                            builder
                                .append(
                                    catalog_name.clone(),
                                    schema_name.clone(),
                                    table_name,
                                    "TABLE",
                                    arrow_schema.as_ref(),
                                )
                                .map_err(|e| Status::internal(e.to_string()))?;
                        }
                    }
                }
            }
        }

        let schema = builder.schema();
        let batch = builder.build();
        let stream = arrow_flight::encode::FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures::stream::once(async { batch }))
            .map_err(|e| Status::internal(e.to_string()));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_get_table_types(
        &self,
        query: CommandGetTableTypes,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let mut builder = query.into_builder();
        builder.append("TABLE");
        builder.append("VIEW");

        let schema = builder.schema();
        let batch = builder.build();
        let stream = arrow_flight::encode::FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures::stream::once(async { batch }))
            .map_err(|e| Status::internal(e.to_string()));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_get_sql_info(
        &self,
        query: CommandGetSqlInfo,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let mut data_builder = SqlInfoDataBuilder::new();
        data_builder.append(SqlInfo::FlightSqlServerName, "BenoDB Flight SQL Server");
        data_builder.append(SqlInfo::FlightSqlServerVersion, "1");
        data_builder.append(SqlInfo::FlightSqlServerArrowVersion, "1.3");
        let sql_info_data = data_builder
            .build()
            .map_err(|e| Status::internal(e.to_string()))?;

        let builder = query.into_builder(&sql_info_data);
        let schema = builder.schema();
        let batch = builder.build();
        let stream = arrow_flight::encode::FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures::stream::once(async { batch }))
            .map_err(|e| Status::internal(e.to_string()));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_get_primary_keys(
        &self,
        query: CommandGetPrimaryKeys,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let catalog = query.catalog.clone().unwrap_or_default();
        let db_schema = query.db_schema.clone().unwrap_or_default();
        let table = query.table.clone();
        let keys = self
            .session
            .get_primary_keys(&catalog, &db_schema, &table)
            .await;

        let schema = primary_keys_schema();
        let mut catalog_arr = Vec::new();
        let mut schema_arr = Vec::new();
        let mut table_arr = Vec::new();
        let mut column_arr = Vec::new();
        let mut key_name_arr = Vec::new();
        let mut key_seq_arr = Vec::new();
        for (i, col) in keys.iter().enumerate() {
            catalog_arr.push(Some(catalog.clone()));
            schema_arr.push(Some(db_schema.clone()));
            table_arr.push(Some(table.clone()));
            column_arr.push(Some(col.clone()));
            key_name_arr.push(Some("PRIMARY".to_string()));
            key_seq_arr.push(Some((i + 1) as i32));
        }
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![
                std::sync::Arc::new(arrow::array::StringArray::from_iter(
                    catalog_arr.iter().map(|s| s.as_deref()),
                )),
                std::sync::Arc::new(arrow::array::StringArray::from_iter(
                    schema_arr.iter().map(|s| s.as_deref()),
                )),
                std::sync::Arc::new(arrow::array::StringArray::from_iter(
                    table_arr.iter().map(|s| s.as_deref()),
                )),
                std::sync::Arc::new(arrow::array::StringArray::from_iter(
                    column_arr.iter().map(|s| s.as_deref()),
                )),
                std::sync::Arc::new(arrow::array::StringArray::from_iter(
                    key_name_arr.iter().map(|s| s.as_deref()),
                )),
                std::sync::Arc::new(arrow::array::Int32Array::from(key_seq_arr)),
            ],
        )
        .map_err(|e| Status::internal(e.to_string()))?;

        let stream = arrow_flight::encode::FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures::stream::once(async { Ok(batch) }))
            .map_err(|e| Status::internal(e.to_string()));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_get_exported_keys(
        &self,
        _query: CommandGetExportedKeys,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        Err(Status::unimplemented("Not implemented"))
    }

    async fn do_get_imported_keys(
        &self,
        _query: CommandGetImportedKeys,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        Err(Status::unimplemented("Not implemented"))
    }

    async fn do_get_cross_reference(
        &self,
        _query: CommandGetCrossReference,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        Err(Status::unimplemented("Not implemented"))
    }

    async fn do_put_statement_update(
        &self,
        query: CommandStatementUpdate,
        request: Request<arrow_flight::sql::server::PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        require_write_access(&request)?;
        let sql = query.query;
        let key = session_key(&request);
        {
            let mut sessions = self.sessions.lock().await;
            let tx = session_mut(&mut sessions, key)?;
            if !tx.autocommit {
                tx.staged.push(sql);
                return Ok(0);
            }
        }
        let batches = self.execute_statement(&sql).await?;
        Ok(batches.iter().map(|b| b.num_rows() as i64).sum())
    }

    async fn do_put_prepared_statement_query(
        &self,
        query: CommandPreparedStatementQuery,
        _request: Request<arrow_flight::sql::server::PeekableFlightDataStream>,
    ) -> Result<arrow_flight::sql::DoPutPreparedStatementResult, Status> {
        // Validate the handle; the result set is fetched via DoGet.
        self.prepared_sql(&query.prepared_statement_handle).await?;
        Ok(arrow_flight::sql::DoPutPreparedStatementResult {
            prepared_statement_handle: Some(query.prepared_statement_handle),
        })
    }

    async fn do_put_prepared_statement_update(
        &self,
        query: CommandPreparedStatementUpdate,
        request: Request<arrow_flight::sql::server::PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        require_write_access(&request)?;
        let sql = self.prepared_sql(&query.prepared_statement_handle).await?;
        let batches = self.execute_statement(&sql).await?;
        Ok(batches.iter().map(|b| b.num_rows() as i64).sum())
    }

    async fn do_action_create_prepared_statement(
        &self,
        query: ActionCreatePreparedStatementRequest,
        _request: Request<Action>,
    ) -> Result<ActionCreatePreparedStatementResult, Status> {
        let handle = new_statement_handle();
        self.prepared
            .lock()
            .await
            .insert(handle.clone(), query.query.clone());

        // Best-effort dataset schema so clients can bind result columns.
        let dataset_schema = match self.session.get_schema(&query.query).await {
            Ok(schema) => {
                let options = datafusion::arrow::ipc::writer::IpcWriteOptions::default();
                let schema_as_ipc = SchemaAsIpc::new(schema.as_ref(), &options);
                IpcMessage::try_from(schema_as_ipc)
                    .map(|m| m.0.to_vec())
                    .unwrap_or_default()
            }
            Err(_) => Vec::new(),
        };

        Ok(ActionCreatePreparedStatementResult {
            prepared_statement_handle: handle.into(),
            dataset_schema: dataset_schema.into(),
            parameter_schema: Vec::new().into(),
        })
    }

    async fn do_action_close_prepared_statement(
        &self,
        query: ActionClosePreparedStatementRequest,
        _request: Request<Action>,
    ) -> Result<(), Status> {
        self.prepared
            .lock()
            .await
            .remove(query.prepared_statement_handle.as_ref());
        Ok(())
    }

    async fn do_action_fallback(
        &self,
        request: Request<Action>,
    ) -> Result<
        Response<<Self as arrow_flight::flight_service_server::FlightService>::DoActionStream>,
        Status,
    > {
        let action_type = request.get_ref().r#type.clone();
        // The ADBC Flight SQL driver disables autocommit by sending a
        // `SetAutocommit` action. BenoDB supports staged commits, so
        // honour it: enabling autocommit commits any staged statements.
        if action_type.to_ascii_lowercase().contains("autocommit") {
            let enabled = parse_autocommit_body(&request.get_ref().body);
            let key = session_key(&request);
            let will_commit = {
                let sessions = self.sessions.lock().await;
                sessions
                    .get(&key)
                    .map(|tx| enabled && !tx.autocommit && !tx.staged.is_empty())
                    .unwrap_or(false)
            };
            if will_commit {
                require_write_access(&request)?;
            }
            let staged = {
                let mut sessions = self.sessions.lock().await;
                let tx = session_mut(&mut sessions, key)?;
                if enabled && !tx.autocommit {
                    let staged = std::mem::take(&mut tx.staged);
                    tx.autocommit = true;
                    Some(staged)
                } else {
                    tx.autocommit = enabled;
                    None
                }
            };
            if let Some(staged) = staged {
                for sql in staged {
                    self.execute_statement(&sql).await?;
                }
            }
            return Ok(Response::new(Box::pin(futures::stream::empty())));
        }
        let lower = action_type.to_ascii_lowercase();
        if lower == "rebuild_cluster_index" || lower == "rebuildclusterindex" {
            require_write_access(&request)?;
            let body_str = String::from_utf8_lossy(&request.get_ref().body);
            let json: serde_json::Value =
                serde_json::from_str(&body_str).unwrap_or_else(|_| serde_json::json!({}));
            let table = json.get("table").and_then(|v| v.as_str()).unwrap_or("");
            if table.is_empty() {
                return Err(Status::invalid_argument(
                    "rebuild_cluster_index action requires 'table' in body",
                ));
            }
            validate_sql_identifier(table, "table")?;
            let col = json
                .get("column")
                .and_then(|v| v.as_str())
                .unwrap_or("embedding");
            validate_sql_identifier(col, "column")?;
            let k = json.get("k").and_then(|v| v.as_i64()).unwrap_or(1024);
            let m = json.get("m").and_then(|v| v.as_i64()).unwrap_or(16);
            let ef_c = json
                .get("ef_construction")
                .and_then(|v| v.as_i64())
                .unwrap_or(200);
            let shard_mb = json
                .get("target_shard_mb")
                .and_then(|v| v.as_i64())
                .unwrap_or(512);
            let sql = format!(
                "ALTER TABLE {} EXECUTE rebuild_cluster_index(column => '{}', k => {}, m => {}, ef_c => {}, target_shard_mb => {})",
                table, col, k, m, ef_c, shard_mb
            );
            self.execute_statement(&sql).await?;
            let res = arrow_flight::Result {
                body: prost::bytes::Bytes::from_static(b"{\"acknowledged\":true}"),
            };
            return Ok(Response::new(Box::pin(futures::stream::once(async move {
                Ok(res)
            }))));
        }
        if lower == "warmup" {
            require_write_access(&request)?;
            let body_str = String::from_utf8_lossy(&request.get_ref().body);
            let json: serde_json::Value =
                serde_json::from_str(&body_str).unwrap_or_else(|_| serde_json::json!({}));
            let table = json.get("table").and_then(|v| v.as_str()).unwrap_or("");
            if table.is_empty() {
                return Err(Status::invalid_argument(
                    "warmup action requires 'table' in body",
                ));
            }
            validate_sql_identifier(table, "table")?;
            let n_probes = json.get("n_probes").and_then(|v| v.as_i64()).unwrap_or(100);
            let max_mem = json
                .get("max_memory_gb")
                .and_then(|v| v.as_f64())
                .unwrap_or(8.0);
            if !max_mem.is_finite() || max_mem < 0.0 {
                return Err(Status::invalid_argument("invalid max_memory_gb"));
            }
            let sql = format!(
                "ALTER TABLE {} EXECUTE warmup(n_probes => {}, max_memory_gb => {})",
                table, n_probes, max_mem
            );
            self.execute_statement(&sql).await?;
            let res = arrow_flight::Result {
                body: prost::bytes::Bytes::from_static(b"{\"acknowledged\":true}"),
            };
            return Ok(Response::new(Box::pin(futures::stream::once(async move {
                Ok(res)
            }))));
        }
        Err(Status::invalid_argument(format!(
            "do_action: unsupported action type: {}",
            action_type
        )))
    }

    async fn do_action_begin_transaction(
        &self,
        _query: ActionBeginTransactionRequest,
        request: Request<Action>,
    ) -> Result<ActionBeginTransactionResult, Status> {
        require_write_access(&request)?;
        let key = session_key(&request);
        let mut sessions = self.sessions.lock().await;
        let tx = session_mut(&mut sessions, key)?;
        tx.autocommit = false;
        tx.staged.clear();
        Ok(ActionBeginTransactionResult {
            transaction_id: prost::bytes::Bytes::from(new_transaction_id()),
        })
    }

    async fn do_action_end_transaction(
        &self,
        query: ActionEndTransactionRequest,
        request: Request<Action>,
    ) -> Result<(), Status> {
        let commit = query.action == arrow_flight::sql::EndTransaction::Commit as i32;
        if commit {
            require_write_access(&request)?;
        }
        let key = session_key(&request);
        let staged = {
            let mut sessions = self.sessions.lock().await;
            // Remove the entry rather than resetting it. A reset left one entry
            // behind for every client that ever opened a transaction; removal is
            // the only eviction path this map has on the happy path.
            sessions
                .remove(&key)
                .map(|tx| tx.staged)
                .unwrap_or_default()
        };
        if commit {
            let total = staged.len();
            for (idx, sql) in staged.into_iter().enumerate() {
                if let Err(e) = self.execute_statement(&sql).await {
                    // BenoDB has no cross-statement rollback for Flight SQL, so a
                    // failure here cannot undo the statements that already ran.
                    // Saying so is the difference between a client retrying the
                    // batch (and double-applying it) and knowing what landed.
                    return Err(Status::internal(format!(
                        "commit failed at statement {}/{}: {} statement(s) had already been applied and remain committed, and the remaining {} were discarded. Cross-statement rollback is not available: {e}",
                        idx + 1,
                        total,
                        idx,
                        total - idx - 1,
                    )));
                }
            }
        }
        Ok(())
    }

    async fn get_flight_info_xdbc_type_info(
        &self,
        query: CommandGetXdbcTypeInfo,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let flight_descriptor = request.into_inner();
        let ticket = Ticket::new(query.as_any().encode_to_vec());
        let endpoint = FlightEndpoint::new().with_ticket(ticket);
        let infos = xdbc_type_info_data()?;
        let schema = query.into_builder(&infos).schema();
        let flight_info = FlightInfo::new()
            .try_with_schema(schema.as_ref())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_endpoint(endpoint)
            .with_descriptor(flight_descriptor);
        Ok(Response::new(flight_info))
    }

    async fn do_get_xdbc_type_info(
        &self,
        query: CommandGetXdbcTypeInfo,
        _request: Request<Ticket>,
    ) -> Result<Response<BoxStream<'static, Result<FlightData, Status>>>, Status> {
        let infos = xdbc_type_info_data()?;
        let builder = query.into_builder(&infos);
        let schema = builder.schema();
        let batch = builder
            .build()
            .map_err(|e| Status::internal(e.to_string()))?;
        let stream = arrow_flight::encode::FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures::stream::once(async { Ok(batch) }))
            .map_err(|e| Status::internal(e.to_string()));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_put_statement_ingest(
        &self,
        ticket: CommandStatementIngest,
        request: Request<arrow_flight::sql::server::PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        require_write_access(&request)?;
        validate_sql_identifier(&ticket.table, "table")?;
        // Decode the incoming Arrow stream and append it to the target table.
        let mut stream = request.into_inner();
        let mut schema: Option<arrow::datatypes::SchemaRef> = None;
        let mut batches: Vec<arrow::record_batch::RecordBatch> = Vec::new();
        while let Some(data) = stream
            .try_next()
            .await
            .map_err(|e| Status::internal(e.to_string()))?
        {
            if schema.is_none() {
                let message = arrow::ipc::root_as_message(&data.data_header[..])
                    .map_err(|e| Status::internal(format!("invalid flight data header: {e}")))?;
                let fb = message
                    .header_as_schema()
                    .ok_or_else(|| Status::internal("flight data header is not a schema"))?;
                schema = Some(std::sync::Arc::new(arrow::ipc::convert::fb_to_schema(fb)));
            }
            let batch = arrow_flight::utils::flight_data_to_arrow_batch(
                &data,
                schema
                    .clone()
                    .ok_or_else(|| Status::internal("schema not set"))?,
                &std::collections::HashMap::new(),
            )
            .map_err(|e| Status::internal(e.to_string()))?;
            batches.push(batch);
        }

        let rows: i64 = batches.iter().map(|b| b.num_rows() as i64).sum();
        if batches.is_empty() {
            return Ok(0);
        }

        // Stage the batches and insert them into the target table.
        let staging = format!("__ingest_{}", ticket.table);
        let ctx = self.session.get_ctx();
        let mem = datafusion::datasource::MemTable::try_new(
            schema.ok_or_else(|| Status::internal("schema not set"))?,
            vec![batches],
        )
        .map_err(|e| Status::internal(e.to_string()))?;
        ctx.register_table(&staging, std::sync::Arc::new(mem))
            .map_err(|e| Status::internal(e.to_string()))?;
        let sql = format!("INSERT INTO {} SELECT * FROM {}", ticket.table, staging);
        let result = self.execute_statement(&sql).await;
        let _ = ctx.deregister_table(&staging);
        result?;
        Ok(rows)
    }

    async fn register_sql_info(&self, _id: i32, _result: &arrow_flight::sql::SqlInfo) {}
}

/// Build the XDBC type-info table advertised by the server.
fn xdbc_type_info_data() -> Result<arrow_flight::sql::metadata::XdbcTypeInfoData, Status> {
    use arrow_flight::sql::metadata::{XdbcTypeInfo, XdbcTypeInfoDataBuilder};
    use arrow_flight::sql::{Nullable, Searchable, XdbcDataType};
    let mut builder = XdbcTypeInfoDataBuilder::new();
    for (name, dt) in [
        ("BOOLEAN", XdbcDataType::XdbcBit),
        ("INTEGER", XdbcDataType::XdbcInteger),
        ("BIGINT", XdbcDataType::XdbcBigint),
        ("REAL", XdbcDataType::XdbcFloat),
        ("DOUBLE", XdbcDataType::XdbcDouble),
        ("VARCHAR", XdbcDataType::XdbcVarchar),
        ("TIMESTAMP", XdbcDataType::XdbcTimestamp),
    ] {
        builder.append(XdbcTypeInfo {
            type_name: name.to_string(),
            data_type: dt,
            nullable: Nullable::NullabilityNullable,
            searchable: Searchable::Char,
            ..Default::default()
        });
    }
    builder.build().map_err(|e| Status::internal(e.to_string()))
}

#[cfg(test)]
mod stream_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::StreamExt;
    use std::sync::Arc;

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new("n", DataType::Int32, false)]))
    }

    fn batch(schema: &Arc<Schema>, rows: usize) -> RecordBatch {
        let values: Vec<i32> = (0..rows as i32).collect();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(values))])
            .expect("sample batch")
    }

    fn stream_of(
        schema: Arc<Schema>,
        batches: Vec<RecordBatch>,
    ) -> datafusion::physical_plan::SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches.into_iter().map(Ok)),
        ))
    }

    #[tokio::test]
    async fn rows_within_the_cap_stream_cleanly() {
        let schema = schema();
        let batches = vec![batch(&schema, 3)];
        let mut stream =
            stream_batches_as_flight_data(schema.clone(), stream_of(schema, batches), 10);

        let mut messages = 0;
        while let Some(item) = stream.next().await {
            item.expect("no error while under the row cap");
            messages += 1;
        }
        assert!(
            messages >= 2,
            "expect the schema message plus at least one data message, got {messages}"
        );
    }

    #[tokio::test]
    async fn exceeding_the_cap_maps_to_resource_exhausted() {
        let schema = schema();
        let batches = vec![batch(&schema, 5)];
        // Cap below the batch size: the guard must fail the stream mid-flight
        // instead of buffering the whole result and rejecting it up front.
        let mut stream =
            stream_batches_as_flight_data(schema.clone(), stream_of(schema, batches), 2);

        let mut failure = None;
        while let Some(item) = stream.next().await {
            if let Err(status) = item {
                failure = Some(status);
                break;
            }
        }

        let status = failure.expect("stream must fail once the cap is exceeded");
        assert_eq!(status.code(), tonic::Code::ResourceExhausted);
        assert!(
            status.message().contains("row limit"),
            "unexpected message: {}",
            status.message()
        );
    }

    #[tokio::test]
    async fn flight_rbac_blocks_non_admin_mutations_and_allows_reads() {
        let session = benodb::core::sql::session::BenoDbSession::new(None);
        let service = BenoDbFlightSqlService::new(session);

        let reader_claims = benodb::core::auth::AuthClaims {
            subject: "viewer-user".to_string(),
            roles: vec!["viewer".to_string()],
        };
        let admin_claims = benodb::core::auth::AuthClaims {
            subject: "admin-user".to_string(),
            roles: vec!["admin".to_string()],
        };

        // Read query allowed for viewer role
        let read_cmd = CommandStatementQuery {
            query: "SELECT 1 AS ok".to_string(),
            transaction_id: None,
        };
        let mut read_req = Request::new(FlightDescriptor::new_cmd(vec![]));
        read_req.extensions_mut().insert(reader_claims.clone());
        assert!(
            service
                .get_flight_info_statement(read_cmd, read_req)
                .await
                .is_ok()
        );

        // DDL via GetFlightInfo denied for viewer role
        let ddl_cmd = CommandStatementQuery {
            query: "CREATE TABLE t (id INT)".to_string(),
            transaction_id: None,
        };
        let mut ddl_req = Request::new(FlightDescriptor::new_cmd(vec![]));
        ddl_req.extensions_mut().insert(reader_claims.clone());
        let err = service
            .get_flight_info_statement(ddl_cmd, ddl_req)
            .await
            .expect_err("viewer must be denied DDL");
        assert_eq!(err.code(), tonic::Code::PermissionDenied);

        // Crafted DDL in DoGet ticket denied for viewer role
        let mut doget_ddl_req = Request::new(Ticket::new(vec![]));
        doget_ddl_req.extensions_mut().insert(reader_claims.clone());
        let err = service
            .do_get_statement(
                TicketStatementQuery {
                    statement_handle: b"CREATE TABLE t2 (id INT)".to_vec().into(),
                },
                doget_ddl_req,
            )
            .await
            .err()
            .expect("viewer must be denied DDL via DoGet");
        assert_eq!(err.code(), tonic::Code::PermissionDenied);

        // DoAction warmup denied for viewer role
        let mut action_req = Request::new(Action {
            r#type: "warmup".to_string(),
            body: br#"{"table":"t"}"#.to_vec().into(),
        });
        action_req.extensions_mut().insert(reader_claims);
        let err = service
            .do_action_fallback(action_req)
            .await
            .err()
            .expect("viewer must be denied warmup action");
        assert_eq!(err.code(), tonic::Code::PermissionDenied);

        // SQL injection identifier rejected even for admin
        let mut bad_action_req = Request::new(Action {
            r#type: "warmup".to_string(),
            body: br#"{"table":"t; DROP TABLE t"}"#.to_vec().into(),
        });
        bad_action_req.extensions_mut().insert(admin_claims);
        let err = service
            .do_action_fallback(bad_action_req)
            .await
            .err()
            .expect("invalid identifier must be rejected");
        assert_eq!(err.code(), tonic::Code::InvalidArgument);
    }

    /// Two clients must never share staged statements or transaction mode.
    /// The server previously held one global `TransactionState`, so a COMMIT
    /// from one connection published another connection's staged SQL.
    #[tokio::test]
    async fn transaction_state_is_isolated_per_session() {
        use tonic::metadata::MetadataValue;

        let service =
            BenoDbFlightSqlService::new(benodb::core::sql::session::BenoDbSession::new(None));

        let session_request = |id: &'static str| {
            let mut req = Request::new(Action {
                r#type: "begin_transaction".to_string(),
                body: Vec::new().into(),
            });
            req.metadata_mut()
                .insert("x-benodb-session-id", MetadataValue::from_static(id));
            req
        };

        // `session_key` scopes a pinned header to the caller: `hdr:{subject}:{id}`
        // when the interceptor attached claims, `hdr:{peer}:{id}` otherwise, and
        // these in-process requests have no peer. Ask for the key the server will
        // use instead of hard-coding a shape that the scoping changes.
        let key_a = session_key(&session_request("client-a"));
        let key_b = session_key(&session_request("client-b"));
        assert_ne!(key_a, key_b, "each client must map to its own session");
        assert!(key_a.contains("client-a"), "unexpected session key {key_a}");

        service
            .do_action_begin_transaction(
                ActionBeginTransactionRequest {},
                session_request("client-a"),
            )
            .await
            .expect("begin transaction for client A");

        {
            let sessions = service.sessions.lock().await;
            let a = sessions.get(&key_a).expect("client A state");
            assert!(!a.autocommit, "client A must be in a transaction");
            assert_eq!(sessions.len(), 1, "only client A opened a transaction");
            assert!(
                !sessions
                    .get(&key_b)
                    .map(|tx| !tx.autocommit)
                    .unwrap_or(false),
                "client B must not inherit client A's transaction"
            );
        }

        // Ending A's transaction drops only A's entry.
        let mut end_req = Request::new(Action {
            r#type: "end_transaction".to_string(),
            body: Vec::new().into(),
        });
        end_req.metadata_mut().insert(
            "x-benodb-session-id",
            MetadataValue::from_static("client-a"),
        );
        service
            .do_action_end_transaction(
                ActionEndTransactionRequest {
                    action: arrow_flight::sql::EndTransaction::Rollback as i32,
                    transaction_id: prost::bytes::Bytes::new(),
                },
                end_req,
            )
            .await
            .expect("rollback client A");

        let sessions = service.sessions.lock().await;
        assert!(
            sessions.get(&key_a).is_none(),
            "ending a transaction must drop the entry, not reset it"
        );
        assert!(
            sessions.get(&key_b).is_none(),
            "client B never entered a transaction"
        );
    }

    /// Documents S2: two clients using the shared API key resolve to the same
    /// subject (`"api-key"`). Distinct `x-benodb-session-id` headers isolate
    /// their transactions; reusing the same header maps both callers to the
    /// same `hdr:api-key:{id}` session key.
    #[tokio::test]
    async fn shared_api_key_session_id_scoping_and_collision_contract() {
        use benodb::core::auth::AuthClaims;
        use tonic::metadata::MetadataValue;

        let api_key_request = |id: &'static str| {
            let mut req = Request::new(Action {
                r#type: "begin_transaction".to_string(),
                body: Vec::new().into(),
            });
            req.extensions_mut().insert(AuthClaims {
                subject: "api-key".to_string(),
                roles: vec!["admin".to_string()],
            });
            req.metadata_mut()
                .insert("x-benodb-session-id", MetadataValue::from_static(id));
            req
        };

        let key_distinct_a = session_key(&api_key_request("conn-1"));
        let key_distinct_b = session_key(&api_key_request("conn-2"));
        assert_eq!(key_distinct_a, "hdr:api-key:conn-1");
        assert_eq!(key_distinct_b, "hdr:api-key:conn-2");
        assert_ne!(
            key_distinct_a, key_distinct_b,
            "unique x-benodb-session-id per connection isolates shared API-key callers"
        );

        let key_colliding_a = session_key(&api_key_request("shared-id"));
        let key_colliding_b = session_key(&api_key_request("shared-id"));
        assert_eq!(
            key_colliding_a, key_colliding_b,
            "documented S2 constraint: colliding header under shared subject shares session key"
        );

        // Distinct JWT subjects remain isolated even with identical header values.
        let jwt_request = |sub: &str| {
            let mut req = Request::new(Action {
                r#type: "begin_transaction".to_string(),
                body: Vec::new().into(),
            });
            req.extensions_mut().insert(AuthClaims {
                subject: sub.to_string(),
                roles: vec!["admin".to_string()],
            });
            req.metadata_mut().insert(
                "x-benodb-session-id",
                MetadataValue::from_static("shared-id"),
            );
            req
        };
        assert_ne!(
            session_key(&jwt_request("alice")),
            session_key(&jwt_request("bob")),
            "distinct JWT subjects must never collide even with identical session IDs"
        );
    }
}
