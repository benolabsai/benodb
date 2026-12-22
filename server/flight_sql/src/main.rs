#![deny(clippy::unwrap_used, clippy::expect_used)]

use arrow_flight::flight_service_server::FlightServiceServer;
use std::net::SocketAddr;
use std::sync::Arc;
use tonic::transport::Server;

use benodb_flight::BenoDbFlightSqlService;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Starting BenoDB Arrow Flight SQL Server...");

    // Structured tracing (OTLP when JAEGER_ENABLED=true) and the metrics
    // recorder, so the engine's `metrics`-facade metrics are captured.
    let _telemetry_guard = benodb::telemetry::tracing::init_tracing("flight_sql")?;
    benodb::core::telemetry::install_metrics_recorder();

    // Pin a GPU device or install a round-robin device pool for this process
    // from BDB_GPU_DEVICE / BENOSTREAM_GPU_DEVICE (e.g. "cuda:1" or
    // "cuda:0,cuda:1"), so vector search runs on the intended device(s)
    // without per-query plumbing.
    if let Some(dev) = benodb::core::index::gpu::apply_gpu_context_from_env() {
        println!("GPU device/pool: {}", dev);
    }

    // HTTP observability surface: /metrics, /health, /readyz.
    spawn_observability_server();

    let mut session = benodb::core::sql::session::BenoDbSession::new(None);

    // Base location used to derive `CREATE TABLE` URIs when the catalog does
    // not assign one.
    if let Ok(warehouse) = std::env::var("BDB_WAREHOUSE") {
        session.set_warehouse(Some(warehouse));
    }

    // Optional external catalog (Nessie / REST / Glue / Hive / Unity / JDBC),
    // loaded from BDB_CONFIG, ./benodb.toml, or
    // ~/.benodb/config.toml. Bound under BDB_CATALOG_NAME (default: the
    // catalog type, e.g. "rest") so `CREATE TABLE <name>.<schema>.<table>`
    // mirrors into it.
    match benodb::core::catalog::CatalogConfig::load_default() {
        Ok(cfg) => {
            let catalog_type = cfg.catalog_type;
            match benodb::core::catalog::create_catalog_async(catalog_type, cfg.config).await {
                Ok(catalog) => {
                    let name = std::env::var("BDB_CATALOG_NAME")
                        .unwrap_or_else(|_| format!("{:?}", catalog_type).to_lowercase());
                    session.register_catalog(&name, Arc::from(catalog)).await;
                    println!("Registered external catalog as '{}'", name);
                }
                Err(e) => {
                    eprintln!("Failed to create external catalog: {}", e);
                    return Err(e.into());
                }
            }
        }
        Err(e) => {
            println!(
                "No external catalog configured ({}); using local storage only",
                e
            );
        }
    }

    // Create our Flight SQL service
    let flight_sql_service = BenoDbFlightSqlService::new(session);

    // In arrow-flight, FlightSqlService might be a trait.
    // We can try to use it directly with FlightServiceServer if it auto-implements FlightService
    let svc = FlightServiceServer::new(flight_sql_service);

    // Stateless auth (API key / JWT) via a tonic interceptor. No user database:
    // identity is delegated to a shared secret or an external IdP's signing key.
    let auth = Arc::new(benodb::core::auth::AuthConfig::from_env());
    if auth.enabled() {
        tracing::info!("Flight SQL authentication enabled (API key and/or JWT)");
    } else {
        tracing::warn!(
            "Flight SQL authentication disabled — bind to a private interface or front with a proxy"
        );
    }
    let interceptor =
        tonic::service::interceptor::InterceptorLayer::new(AuthInterceptor { auth: auth.clone() });

    // Default to loopback; expose externally only via an explicit bind.
    let bind = std::env::var("BDB_FLIGHT_BIND").unwrap_or_else(|_| "127.0.0.1".to_string());
    let is_loopback = |b: &str| b == "127.0.0.1" || b == "::1" || b == "localhost";
    if !is_loopback(&bind) && !auth.enabled() {
        tracing::error!(
            "Network-exposed bind address without authentication credentials! Set BDB_API_KEY or JWT config."
        );
        std::process::exit(1);
    }

    let port: u16 = std::env::var("BDB_FLIGHT_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50051);
    let addr: SocketAddr = format!("{bind}:{port}").parse()?;
    println!("Listening on grpc://{}", addr);

    Server::builder()
        .layer(interceptor)
        .add_service(svc)
        .serve_with_shutdown(addr, async {
            #[cfg(unix)]
            {
                match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                    Ok(mut sigterm) => {
                        tokio::select! {
                            _ = tokio::signal::ctrl_c() => {}
                            _ = sigterm.recv() => {}
                        }
                    }
                    _ => {
                        tokio::signal::ctrl_c().await.ok();
                    }
                }
            }
            #[cfg(not(unix))]
            {
                tokio::signal::ctrl_c().await.ok();
            }
        })
        .await?;

    Ok(())
}

/// Tonic interceptor enforcing [`benodb::core::auth::AuthConfig`].
#[derive(Clone)]
struct AuthInterceptor {
    auth: Arc<benodb::core::auth::AuthConfig>,
}

impl tonic::service::Interceptor for AuthInterceptor {
    fn call(&mut self, mut req: tonic::Request<()>) -> Result<tonic::Request<()>, tonic::Status> {
        if !self.auth.enabled() {
            if self.auth.required() {
                return Err(tonic::Status::unauthenticated("authentication required"));
            }
            return Ok(req);
        }
        let token = req
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| benodb::core::auth::extract_auth_token(v, &["Bearer"]))
            .map(|s| s.to_string());
        match token {
            Some(t) => match self.auth.verify(&t) {
                Ok(claims) => {
                    req.extensions_mut().insert(claims);
                    Ok(req)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Flight SQL authentication failed");
                    Err(tonic::Status::unauthenticated("invalid credentials"))
                }
            },
            None => Err(tonic::Status::unauthenticated("missing bearer token")),
        }
    }
}

/// Spawn the HTTP observability server on `BDB_METRICS_BIND:BDB_METRICS_PORT`
/// (default `127.0.0.1:9090`), serving `/metrics`, `/health`, and `/readyz`.
fn spawn_observability_server() {
    let addr = benodb::core::telemetry::metrics_addr();
    tokio::spawn(async move {
        use axum::{Router, routing::get};
        let app = Router::new()
            .route(
                "/metrics",
                get(|| async { benodb::core::telemetry::render_metrics() }),
            )
            .route("/health", get(|| async { "ok" }))
            .route("/readyz", get(|| async { "ok" }));
        match tokio::net::TcpListener::bind(&addr).await {
            Ok(listener) => {
                tracing::info!("Observability server listening on http://{addr}/metrics");
                if let Err(e) = axum::serve(listener, app).await {
                    tracing::warn!("Observability server stopped: {e}");
                }
            }
            Err(e) => tracing::warn!("Failed to bind observability listener {addr}: {e}"),
        }
    });
}
