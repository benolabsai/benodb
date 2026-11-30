#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub mod server;

pub use server::BenoDbFlightSqlService;
