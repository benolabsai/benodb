// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! #117: Flight SQL streaming subscriptions — `benodb.Subscribe` over `DoGet`
//! (ticket) and `DoExchange` (command), one-shot and `follow` modes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use arrow::record_batch::RecordBatch;
use arrow_flight::sql::Any as FlightAny;
use arrow_flight::sql::server::FlightSqlService;
use arrow_flight::utils::flight_data_to_batches;
use arrow_flight::{FlightClient, FlightData, Ticket};
use benodb::Table;
use benodb::core::sql::session::BenoDbSession;
use benodb_flight::BenoDbFlightSqlService;
use futures::{StreamExt, TryStreamExt};
use prost::Message;
use serde_json::json;
use tempfile::tempdir;
use tonic::Request;

const SUBSCRIBE_TYPE_URL: &str = "type.googleapis.com/benodb.Subscribe";

fn schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int64,
        false,
    )]))
}

fn batch(id: i64) -> RecordBatch {
    RecordBatch::try_new(schema(), vec![Arc::new(Int64Array::from(vec![id]))]).unwrap()
}

fn subscribe_any(body: serde_json::Value) -> FlightAny {
    FlightAny {
        type_url: SUBSCRIBE_TYPE_URL.to_string(),
        value: serde_json::to_vec(&body).unwrap().into(),
    }
}

/// `(event_type, rows)` of the single row in an event batch.
fn event_row(batch: &RecordBatch) -> (String, i64) {
    let ty = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("event_type Utf8")
        .value(0)
        .to_string();
    let rows = batch
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("rows Int64")
        .value(0);
    (ty, rows)
}

async fn setup() -> (tempfile::TempDir, Arc<Table>, BenoDbFlightSqlService) {
    let dir = tempdir().unwrap();
    let uri = format!("file://{}", dir.path().display());
    let table = Arc::new(Table::create_async(uri, schema()).await.unwrap());
    let session = BenoDbSession::new(None);
    session.register_table("events", table.clone()).unwrap();
    let service = BenoDbFlightSqlService::new(session);
    (dir, table, service)
}

#[tokio::test]
async fn do_get_ticket_streams_committed_changes_in_follow_mode() {
    let (_dir, table, service) = setup().await;
    let any = subscribe_any(json!({"table": "events", "follow": true, "max_events": 2}));
    let response = service
        .do_get_fallback(Request::new(Ticket::new(vec![])), any)
        .await
        .expect("subscribe ticket accepted");
    let mut stream = response.into_inner();

    // First message: the subscribe_events schema.
    let schema_msg = stream.next().await.expect("schema message").expect("ok");

    // Commit one row: publish_committed emits one Batch event, then a Commit event.
    table.write_async(vec![batch(1)]).await.unwrap();
    table.commit_async().await.unwrap();

    let mut messages = vec![schema_msg];
    while let Some(item) = stream.next().await {
        messages.push(item.expect("event message"));
    }
    assert_eq!(
        messages.len(),
        3,
        "schema + 2 events (batch, commit), capped by max_events=2"
    );

    let batches = flight_data_to_batches(&messages).expect("decode event batches");
    assert_eq!(batches.len(), 2);
    assert_eq!(event_row(&batches[0]), ("batch".to_string(), 1));
    assert_eq!(event_row(&batches[1]), ("commit".to_string(), 1));
}

#[tokio::test]
async fn do_get_one_shot_drain_ends_after_the_wait_budget() {
    let (_dir, _table, service) = setup().await;
    let any = subscribe_any(json!({"table": "events", "timeout_ms": 120}));
    let started = Instant::now();
    let response = service
        .do_get_fallback(Request::new(Ticket::new(vec![])), any)
        .await
        .expect("subscribe ticket accepted");
    let mut stream = response.into_inner();

    let schema_msg = stream.next().await.expect("schema message").expect("ok");
    assert!(!schema_msg.data_header.is_empty());
    assert!(
        stream.next().await.is_none(),
        "a one-shot drain with no events must end after the timeout"
    );
    assert!(
        started.elapsed() >= Duration::from_millis(100),
        "the drain waited for the timeout budget: {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn unknown_table_is_an_invalid_argument() {
    let (_dir, _table, service) = setup().await;
    let any = subscribe_any(json!({"table": "__no_such_table__", "follow": true}));
    let err = match service
        .do_get_fallback(Request::new(Ticket::new(vec![])), any)
        .await
    {
        Ok(_) => panic!("unknown table must error"),
        Err(e) => e,
    };
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
    assert!(
        err.message().contains("__no_such_table__"),
        "{}",
        err.message()
    );
}

#[tokio::test]
async fn do_exchange_streams_committed_changes() {
    let (_dir, table, service) = setup().await;

    // Serve the service on an ephemeral port so the test exercises the real
    // gRPC DoExchange path.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = futures::stream::unfold(listener, |l| async move {
        let res = l.accept().await.map(|(s, _)| s);
        Some((res, l))
    });
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(arrow_flight::flight_service_server::FlightServiceServer::new(service))
            .serve_with_incoming(incoming)
            .await
    });

    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);

    let cmd = subscribe_any(json!({"table": "events", "follow": true, "max_events": 2}));
    let first = FlightData {
        data_header: cmd.encode_to_vec().into(),
        ..Default::default()
    };
    let response = client
        .do_exchange(futures::stream::iter(vec![Ok(first)]))
        .await
        .expect("do_exchange accepted the subscribe command");

    // The server subscribes before sending the response headers, so a commit
    // after this point is streamed.
    table.write_async(vec![batch(7)]).await.unwrap();
    table.commit_async().await.unwrap();

    let batches: Vec<RecordBatch> = response.try_collect().await.expect("stream completes");
    assert_eq!(batches.len(), 2, "batch + commit events");
    assert_eq!(event_row(&batches[0]), ("batch".to_string(), 1));
    assert_eq!(event_row(&batches[1]), ("commit".to_string(), 1));

    server.abort();
}
