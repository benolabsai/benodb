// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use anyhow::{Context, Result};
use object_store::{
    ObjectStore, aws::AmazonS3Builder, azure::MicrosoftAzureBuilder,
    gcp::GoogleCloudStorageBuilder, http::HttpBuilder, local::LocalFileSystem, memory::InMemory,
};
use std::collections::HashMap;
use std::net::ToSocketAddrs;
use std::sync::Arc;
use url::Url;

/// Process-wide registry of in-memory stores, keyed by URI.
///
/// `memory://<name>` resolves to a single shared `InMemory` store per name, so
/// multiple `Table` handles opened with the same URI share one store — the
/// shared-object-store model used by the WS3 concurrency harness. Without the
/// registry each call would create an isolated store and the handles would not
/// see each other's commits.
static MEMORY_STORES: once_cell::sync::Lazy<
    parking_lot::Mutex<HashMap<String, Arc<dyn ObjectStore>>>,
> = once_cell::sync::Lazy::new(|| parking_lot::Mutex::new(HashMap::new()));

type S3StoreCacheKey = (
    String,
    Option<String>,
    Option<String>,
    Option<tokio::runtime::Id>,
);
type S3StoreCache = parking_lot::Mutex<HashMap<S3StoreCacheKey, Arc<dyn ObjectStore>>>;

/// Process-wide cache of base S3 clients keyed by
/// `(bucket, endpoint, access_key_id, runtime_id)`.
///
/// Keying by the current Tokio runtime ID avoids sharing a `reqwest::Client`
/// connection pool across ephemeral runtimes (where dropping one runtime kills
/// hyper's dispatch task for another runtime still using the cached client).
/// Within a single runtime, wrapping with `PrefixStore` per path is cheap,
/// whereas rebuilding `AmazonS3Builder::from_env().build()` on every
/// `create_object_store()` call creates a new `reqwest::Client`, DNS resolver,
/// and TCP connection pool each time — exhausting file descriptors (`EMFILE`)
/// and hammering `/etc/hosts` under concurrent or high-frequency ingest.
static S3_STORES: once_cell::sync::Lazy<S3StoreCache> =
    once_cell::sync::Lazy::new(|| parking_lot::Mutex::new(HashMap::new()));

/// Whether the SSRF guard is active. Always enabled.
pub fn ssrf_guard_enabled() -> bool {
    true
}

/// Comma-separated list of **loopback** hosts the guard may allow.
///
/// This is a deliberate, test-only escape hatch: integration tests need to point
/// a client at a container listening on `127.0.0.1` (AWS Emulator, Unity
/// Catalog, Polaris, Nessie, …). Only loopback addresses can ever be allowed —
/// private, link-local, and public hosts stay rejected even if listed — so the
/// override cannot be used to reach an internal network from CI. Every accepted
/// host logs a warning naming this variable.
pub const SSRF_ALLOW_HOSTS_ENV: &str = "BDB_SSRF_ALLOW_HOSTS";

// ---------------------------------------------------------------------------
// Multipart upload part sizing
// ---------------------------------------------------------------------------
//
// Every major provider can be driven through a multipart/block API, but their
// limits differ, and one constant has to satisfy all of them:
//
// | provider                  | minimum part   | maximum part | max parts |
// |---------------------------|----------------|--------------|-----------|
// | AWS S3 (multipart)        | 5 MiB, last    | 5 GiB        | 10,000    |
// |                           | part exempt    |              |           |
// | GCS (XML multipart)       | 5 MiB, last    | 5 GiB        | 10,000    |
// |                           | part exempt    |              |           |
// | Azure (Put Block)         | none           | 4,000 MiB    | 50,000    |
//
// So the part size must sit in [5 MiB, 4,000 MiB] -- Azure's block ceiling is
// the binding upper bound -- and must be large enough that the object needs no
// more than 10,000 parts. Below 48.8 GiB that is just the 5 MiB floor; above it
// the size grows to keep the count legal.
//
// Streaming read loops must *accumulate to this size before emitting a part*:
// `tokio::fs::File::read` returns at most 2 MiB per call, so emitting per read
// produces non-final parts of 2 MiB and S3 and GCS reject them with
// `EntityTooSmall`.

/// Smallest legal part for a non-final part (AWS S3 and GCS XML).
pub const MIN_MULTIPART_PART_BYTES: u64 = 5 * 1024 * 1024;

/// Largest part any supported provider accepts (Azure Put Block is 4,000 MiB;
/// S3 and GCS allow 5 GiB, so Azure is the tighter constraint).
pub const MAX_MULTIPART_PART_BYTES: u64 = 4_000 * 1024 * 1024;

/// Maximum number of parts S3 and GCS accept in one object.
pub const MAX_MULTIPART_PARTS: u64 = 10_000;

/// Part size to use when uploading an object of `object_len` bytes.
pub fn multipart_part_bytes(object_len: u64) -> usize {
    let by_count = object_len.div_ceil(MAX_MULTIPART_PARTS);
    by_count.clamp(MIN_MULTIPART_PART_BYTES, MAX_MULTIPART_PART_BYTES) as usize
}

// ---------------------------------------------------------------------------
// Error classification at the storage boundary
// ---------------------------------------------------------------------------

/// Whether an object store error is a conflict / already exists condition —
/// the signal the OCC commit loops treat as "lost the race, rebase and retry".
///
/// `object_store::Error::AlreadyExists` and `Error::Precondition` are the
/// typed cases and are checked first. The string fallback exists because the
/// cloud backends wrap provider SDK errors into `Error::Generic`, which drops
/// the status code: an S3 `PreconditionFailed` on a conditional PUT surfaces
/// only as display text. The string match is confined to the `Generic` arm of
/// this one function; if object_store gains typed conflict variants for the
/// cloud backends, the fallback deletes.
pub(crate) fn is_already_exists(err: &object_store::Error) -> bool {
    match err {
        object_store::Error::AlreadyExists { .. } | object_store::Error::Precondition { .. } => {
            true
        }
        object_store::Error::Generic { source, .. } => {
            let text = source.to_string();
            text.contains("already exists")
                || text.contains("409")
                || text.contains("Conflict")
                || text.contains("PreconditionFailed")
        }
        _ => false,
    }
}

/// Whether an object store error chain bottoms out in EMFILE (errno 24, "too
/// many open files").
///
/// Classified by errno on the `io::Error` found in the source chain rather
/// than by display text, so the check survives wording changes. The display
/// text fallback covers wrappers that stringify the io error and drop the
/// type.
pub(crate) fn is_emfile(err: &object_store::Error) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = current {
        if let Some(io_err) = e.downcast_ref::<std::io::Error>()
            && io_err.raw_os_error() == Some(24)
        {
            return true;
        }
        current = e.source();
    }
    let text = err.to_string();
    text.contains("Too many open files") || text.contains("os error 24")
}

#[cfg(test)]
mod error_classification_tests {
    use super::*;

    #[test]
    fn typed_already_exists_is_a_conflict() {
        let err = object_store::Error::AlreadyExists {
            path: "t/v3.json".to_string(),
            source: Box::new(std::io::Error::other("boom")),
        };
        assert!(is_already_exists(&err));
    }

    #[test]
    fn typed_precondition_is_a_conflict() {
        let err = object_store::Error::Precondition {
            path: "t/v3.json".to_string(),
            source: Box::new(std::io::Error::other("etag mismatch")),
        };
        assert!(is_already_exists(&err));
    }

    #[test]
    fn generic_provider_text_falls_back_to_string_match() {
        let err = object_store::Error::Generic {
            store: "s3",
            source: Box::new(std::io::Error::other(
                "ServiceError: 412, PreconditionFailed",
            )),
        };
        assert!(is_already_exists(&err));
        let err = object_store::Error::Generic {
            store: "s3",
            source: Box::new(std::io::Error::other("ServiceError: 409, Conflict")),
        };
        assert!(is_already_exists(&err));
    }

    #[test]
    fn non_conflict_errors_are_decisively_not_conflicts() {
        let err = object_store::Error::NotFound {
            path: "t/missing.parquet".to_string(),
            source: Box::new(std::io::Error::other("no such object")),
        };
        assert!(!is_already_exists(&err));
        let err = object_store::Error::Generic {
            store: "s3",
            source: Box::new(std::io::Error::other("ServiceError: 500, InternalError")),
        };
        assert!(!is_already_exists(&err));
    }

    #[test]
    fn emfile_is_classified_by_errno_through_the_chain() {
        let err = object_store::Error::Generic {
            store: "LocalFileSystem",
            source: Box::new(std::io::Error::from_raw_os_error(24)),
        };
        assert!(is_emfile(&err));
    }

    #[test]
    fn emfile_falls_back_to_display_text_when_the_type_is_lost() {
        let err = object_store::Error::Generic {
            store: "LocalFileSystem",
            source: Box::new(std::io::Error::other("fd limit: Too many open files")),
        };
        assert!(is_emfile(&err));
    }

    #[test]
    fn other_io_errors_are_not_emfile() {
        let err = object_store::Error::Generic {
            store: "LocalFileSystem",
            source: Box::new(std::io::Error::from_raw_os_error(13)), // EACCES
        };
        assert!(!is_emfile(&err));
    }
}

static SSRF_ALLOW_WARNED: std::sync::Once = std::sync::Once::new();

/// Canonical form used for both the allow list and the host under test.
fn normalize_host(host: &str) -> String {
    host.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase()
}

/// Split, trim, and canonicalize a `BDB_SSRF_ALLOW_HOSTS` value.
fn parse_allowed_hosts(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(normalize_host)
        .filter(|host| !host.is_empty())
        .collect()
}

/// Whether `host` may bypass the guard, given the parsed allow list.
///
/// A host must be both *listed* and *loopback*; listing a private or public host
/// has no effect.
fn allow_host(host: &str, allow: &[String]) -> bool {
    if allow.is_empty() {
        return false;
    }
    let normalized = normalize_host(host);
    let loopback = match normalized.as_str() {
        "localhost" => true,
        other => other
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false),
    };
    loopback && allow.iter().any(|entry| entry == &normalized)
}

/// Whether `host` is loopback and explicitly allowed by the environment.
fn is_allowlisted_loopback(host: &str) -> bool {
    let Ok(raw) = std::env::var(SSRF_ALLOW_HOSTS_ENV) else {
        return false;
    };
    if !allow_host(host, &parse_allowed_hosts(&raw)) {
        return false;
    }
    SSRF_ALLOW_WARNED.call_once(|| {
        tracing::warn!(
            env = SSRF_ALLOW_HOSTS_ENV,
            hosts = %raw,
            "SSRF guard: loopback hosts explicitly allowed (test-only override)"
        );
    });
    true
}

/// Reject URIs whose host is a private, loopback, or link-local address.
///
/// Basic SSRF (Server-Side Request Forgery) guard applied at the trust
/// boundary where user-supplied URIs enter the engine (`register_external`,
/// catalog creation). DNS rebinding is not covered here.
pub fn validate_external_uri(uri: &str) -> Result<()> {
    let url = Url::parse(uri).context("Invalid URI")?;
    let host = match url.host() {
        Some(h) => h,
        None => return Ok(()), // no host → nothing to check (e.g. `memory://`)
    };
    // Test-only escape hatch; see `SSRF_ALLOW_HOSTS_ENV`.
    if let Some(host_str) = url.host_str()
        && is_allowlisted_loopback(host_str)
    {
        return Ok(());
    }
    match host {
        url::Host::Domain(d) => {
            if is_loopback_domain(d) {
                anyhow::bail!(
                    "SSRF guard: loopback host '{}' is not allowed in external URIs",
                    d
                );
            }
            // Non-special schemes (`az://`, `gs://`) parse IP literals as
            // opaque domains rather than `Host::Ipv4`/`Ipv6`, so re-check.
            if let Ok(ip) = d.parse::<std::net::IpAddr>()
                && is_internal_ip(ip)
            {
                anyhow::bail!("SSRF guard: internal address {ip} is not allowed in external URIs");
            }
            // Resolve the name only for the schemes that fetch over HTTP. A
            // bucket name in `s3://`, `gs://`, or `az://` is not a DNS name:
            // resolving it was a blocking resolver call on every
            // `create_object_store` (this function is synchronous and runs on
            // the caller's thread) and a source of false rejections when a
            // bucket happened to share a hostname. For `http` and `https` the
            // lookup stays, because a public-looking name can still point at
            // loopback, RFC 1918, CGNAT, ULA, or link-local space.
            //
            // Residual risk, stated rather than implied: this validates the
            // name at registration and does not pin the addresses it resolves
            // to, so a rebinding attack that answers differently between this
            // check and the connect is not caught here. Pinning belongs in the
            // HTTP connector, not in a URI validator.
            if matches!(url.scheme(), "http" | "https")
                && let Ok(addrs) = (d, 0u16).to_socket_addrs()
            {
                for addr in addrs {
                    if is_internal_ip(addr.ip()) {
                        anyhow::bail!(
                            "SSRF guard: host '{}' resolves to internal address {}",
                            d,
                            addr.ip()
                        );
                    }
                }
            }
        }
        url::Host::Ipv4(ip) => {
            if is_internal_ip(std::net::IpAddr::V4(ip)) {
                anyhow::bail!(
                    "SSRF guard: private/loopback/link-local IPv4 address {ip} is not allowed in external URIs"
                );
            }
        }
        url::Host::Ipv6(ip) => {
            if is_internal_ip(std::net::IpAddr::V6(ip)) {
                anyhow::bail!(
                    "SSRF guard: loopback/unspecified IPv6 address {ip} is not allowed in external URIs"
                );
            }
        }
    }
    Ok(())
}

/// True for loopback, private, link-local, CGNAT, ULA, or unspecified
/// addresses, including IPv4-mapped IPv6 forms.
fn is_internal_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_unspecified()
                || v4.is_link_local()
                // "This network" (0.0.0.0/8) and limited broadcast.
                || o[0] == 0
                || v4 == std::net::Ipv4Addr::BROADCAST
                // RFC 6598 carrier-grade NAT (100.64.0.0/10).
                || (o[0] == 100 && (64..=127).contains(&o[1]))
        }
        std::net::IpAddr::V6(v6) => {
            // IPv4-mapped (`::ffff:127.0.0.1`) and IPv4-compatible forms hide
            // an IPv4 target; evaluate the embedded address.
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_internal_ip(std::net::IpAddr::V4(v4));
            }
            let seg = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                // Unique local addresses (fc00::/7).
                || (seg[0] & 0xfe00) == 0xfc00
                // Link-local unicast (fe80::/10).
                || (seg[0] & 0xffc0) == 0xfe80
        }
    }
}

/// True when a domain name denotes the loopback interface (including the
/// fully-qualified `localhost.` form and `*.localhost` subdomains, which
/// RFC 6761 requires to resolve to loopback).
fn is_loopback_domain(domain: &str) -> bool {
    let d = domain.trim_end_matches('.').to_ascii_lowercase();
    d == "localhost" || d.ends_with(".localhost")
}

/// SSRF guard for custom object-store endpoints supplied via environment
/// variables. S3 (`AWS_ENDPOINT_URL`), Azure, and GCS all allow overriding the
/// service endpoint; those are network targets and must not point at internal
/// hosts when the guard is enabled.
fn validate_endpoint_env_vars() -> Result<()> {
    for key in [
        "AWS_ENDPOINT_URL",
        "AZURE_STORAGE_ENDPOINT",
        "AZURE_ENDPOINT",
        "GOOGLE_STORAGE_ENDPOINT",
        "GOOGLE_ENDPOINT",
        "GCS_ENDPOINT",
    ] {
        if let Ok(v) = std::env::var(key)
            && v.contains("://")
        {
            validate_external_uri(&v).with_context(|| format!("SSRF guard: {key}"))?;
            // Residency pin (gap 6): a custom endpoint outside the
            // allowlisted regions is a rejection while the pin is set.
            crate::core::residency::check_endpoint(&v)
                .with_context(|| format!("residency pin: {key}"))?;
        }
    }
    Ok(())
}

/// Factory to create an ObjectStore based on the URI scheme.
///
/// Supported schemes:
/// - s3:// -> AmazonS3
/// - az:// or abfs:// -> MicrosoftAzure
/// - gs:// or gcs:// -> GoogleCloudStorage
/// - http:// or https:// -> HttpStore
/// - file:// or /path/to/dir -> LocalFileSystem
pub fn create_object_store(uri: &str) -> Result<Arc<dyn ObjectStore>> {
    // SSRF guard: reject non-file URIs that point at internal hosts.
    // `memory://` and `file://` are always local; remote schemes must
    // pass the address check below.
    if ssrf_guard_enabled() {
        if uri.contains("://")
            && !uri.starts_with("file://")
            && !uri.starts_with("file:/")
            && !uri.starts_with("memory://")
        {
            validate_external_uri(uri)?;
        }
        // Custom S3/Azure/GCS endpoints come from env vars, not the URI.
        validate_endpoint_env_vars()?;
    }

    let output_store: Arc<dyn ObjectStore>;

    if uri.starts_with('/')
        || uri.starts_with("file://")
        || uri.starts_with("file:/")
        || !uri.contains("://")
    {
        let path = benodb_iceberg::strip_file_scheme(uri);
        if !std::path::Path::new(path).exists() {
            std::fs::create_dir_all(path).context("Failed to create local directory")?;
        }
        output_store = Arc::new(LocalFileSystem::new_with_prefix(path)?);
    } else {
        let url = Url::parse(uri).context("Invalid URI")?;
        match url.scheme() {
            "s3" | "s3a" => {
                let bucket = url.host_str().context("Missing bucket in S3 URI")?;
                let endpoint = std::env::var("AWS_ENDPOINT_URL").ok();
                let access_key = std::env::var("AWS_ACCESS_KEY_ID").ok();
                let runtime_id = tokio::runtime::Handle::try_current().ok().map(|h| h.id());
                let cache_key = (bucket.to_string(), endpoint.clone(), access_key, runtime_id);

                let s3: Arc<dyn ObjectStore> = {
                    let cached = S3_STORES.lock().get(&cache_key).cloned();
                    match cached {
                        Some(store) => store,
                        None => {
                            let client_opts = object_store::ClientOptions::new()
                                .with_pool_max_idle_per_host(32)
                                .with_pool_idle_timeout(std::time::Duration::from_secs(60));
                            let mut builder = AmazonS3Builder::from_env()
                                .with_bucket_name(bucket)
                                .with_client_options(client_opts);

                            // Support for custom endpoints (RustFS)
                            if let Some(ref ep) = endpoint {
                                builder = builder
                                    .with_endpoint(ep.clone())
                                    .with_allow_http(true)
                                    .with_virtual_hosted_style_request(false);
                            }

                            let built: Arc<dyn ObjectStore> =
                                Arc::new(builder.build().context("Failed to build S3 store")?);
                            S3_STORES.lock().insert(cache_key, Arc::clone(&built));
                            built
                        }
                    }
                };
                let path = url.path().trim_start_matches('/');
                if !path.is_empty() {
                    output_store =
                        Arc::new(object_store::prefix::PrefixStore::new(s3, path.to_string()));
                } else {
                    output_store = s3;
                }
            }
            "az" | "abfs" => {
                let container = url.host_str().context("Missing container in Azure URI")?;
                // Uses AZURE_STORAGE_ACCOUNT, AZURE_STORAGE_ACCESS_KEY from env
                let azure = MicrosoftAzureBuilder::from_env()
                    .with_container_name(container)
                    .build()
                    .context("Failed to build Azure store")?;
                let path = url.path().trim_start_matches('/');
                if !path.is_empty() {
                    output_store = Arc::new(object_store::prefix::PrefixStore::new(
                        azure,
                        path.to_string(),
                    ));
                } else {
                    output_store = Arc::new(azure);
                }
            }
            "gs" | "gcs" => {
                let bucket = url.host_str().context("Missing bucket in GCS URI")?;
                // Uses GOOGLE_SERVICE_ACCOUNT or generic token from env
                let gcs = GoogleCloudStorageBuilder::from_env()
                    .with_bucket_name(bucket)
                    .build()
                    .context("Failed to build GCS store")?;
                let path = url.path().trim_start_matches('/');
                if !path.is_empty() {
                    output_store = Arc::new(object_store::prefix::PrefixStore::new(
                        gcs,
                        path.to_string(),
                    ));
                } else {
                    output_store = Arc::new(gcs);
                }
            }
            "http" | "https" => {
                // The URI host is the network endpoint for an HTTP store, so
                // the residency pin has something concrete to check.
                crate::core::residency::check_endpoint(uri)?;
                let http = HttpBuilder::new()
                    .with_url(uri)
                    .build()
                    .context("Failed to build HTTP store")?;
                output_store = Arc::new(http);
            }
            "memory" => {
                // Shared in-memory store keyed by the full URI (see MEMORY_STORES).
                let mut map = MEMORY_STORES.lock();
                output_store = map
                    .entry(uri.to_string())
                    .or_insert_with(|| Arc::new(InMemory::new()))
                    .clone();
            }
            _ => anyhow::bail!("Unsupported scheme: {}", url.scheme()),
        }
    }

    Ok(output_store)
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::ObjectStoreExt as _;
    use tempfile::tempdir;

    #[test]
    fn ssrf_guard_rejects_internal_hosts() {
        // Loopback / private / link-local must be rejected.
        assert!(validate_external_uri("http://localhost:8181").is_err());
        assert!(validate_external_uri("http://127.0.0.1:9000").is_err());
        assert!(validate_external_uri("http://10.0.0.5/").is_err());
        assert!(validate_external_uri("http://192.168.1.1/").is_err());
        assert!(validate_external_uri("http://172.16.0.1/").is_err());
        assert!(validate_external_uri("http://169.254.169.254/").is_err());
        assert!(validate_external_uri("http://[::1]:8080/").is_err());
        // Public hosts and host-less schemes are allowed.
        assert!(validate_external_uri("https://catalog.example.com").is_ok());
        assert!(validate_external_uri("s3://my-bucket/prefix").is_ok());
        assert!(validate_external_uri("memory://shared").is_ok());
        // Azure/GCP: the URI host is a bucket/container name, not a network
        // endpoint, so ordinary names pass...
        assert!(validate_external_uri("az://my-container/prefix").is_ok());
        assert!(validate_external_uri("abfs://my-container/prefix").is_ok());
        assert!(validate_external_uri("gs://my-bucket/prefix").is_ok());
        assert!(validate_external_uri("gcs://my-bucket/prefix").is_ok());
        // ...but an IP-like host is still rejected regardless of scheme.
        assert!(validate_external_uri("az://127.0.0.1/prefix").is_err());
        assert!(validate_external_uri("gs://10.0.0.1/prefix").is_err());
    }

    #[test]
    fn ssrf_guard_rejects_extended_internal_ranges() {
        // IPv4-mapped IPv6 loopback/private.
        assert!(validate_external_uri("http://[::ffff:127.0.0.1]:9000/").is_err());
        assert!(validate_external_uri("http://[::ffff:10.1.2.3]/").is_err());
        // IPv6 unique-local (fc00::/7) and link-local (fe80::/10).
        assert!(validate_external_uri("http://[fc00::1]/").is_err());
        assert!(validate_external_uri("http://[fd12:3456::1]/").is_err());
        assert!(validate_external_uri("http://[fe80::1]/").is_err());
        // RFC 6598 carrier-grade NAT and 0.0.0.0/8.
        assert!(validate_external_uri("http://100.64.0.1/").is_err());
        assert!(validate_external_uri("http://100.127.255.254/").is_err());
        assert!(validate_external_uri("http://0.0.0.1/").is_err());
        // `localhost.` and `*.localhost` are loopback per RFC 6761.
        assert!(validate_external_uri("http://localhost.:8181/").is_err());
        assert!(validate_external_uri("http://svc.localhost/").is_err());
        // A public CGNAT-adjacent address stays allowed (100.128/9 is public).
        assert!(validate_external_uri("http://100.128.0.1/").is_ok());
    }

    #[test]
    fn test_local_filesystem_absolute_path() -> Result<()> {
        let temp_dir = tempdir()?;
        let path = temp_dir.path().to_str().unwrap();

        let _store = create_object_store(path)?;
        // Verify directory was created
        assert!(std::path::Path::new(path).exists());

        Ok(())
    }

    #[test]
    fn test_local_filesystem_file_uri() -> Result<()> {
        let temp_dir = tempdir()?;
        let path = temp_dir.path().to_str().unwrap();
        let uri = format!("file://{}", path);

        let _store = create_object_store(&uri)?;
        // Verify directory was created
        assert!(std::path::Path::new(path).exists());

        Ok(())
    }

    #[test]
    fn test_local_filesystem_creates_directory() -> Result<()> {
        let temp_dir = tempdir()?;
        let new_dir = temp_dir.path().join("new_subdir");
        let path = new_dir.to_str().unwrap();

        // Directory doesn't exist yet
        assert!(!new_dir.exists());

        // create_object_store should create it
        let _store = create_object_store(path)?;
        assert!(new_dir.exists());

        Ok(())
    }

    #[test]
    fn test_invalid_uri() {
        let result = create_object_store("not a valid uri://");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_allowed_hosts_normalizes_and_drops_empties() {
        assert_eq!(
            parse_allowed_hosts(" 127.0.0.1 , LOCALHOST,, ::1 "),
            vec![
                "127.0.0.1".to_string(),
                "localhost".to_string(),
                "::1".to_string()
            ]
        );
        assert!(parse_allowed_hosts("  ,  ").is_empty());
    }

    #[test]
    fn test_allow_host_requires_listed_and_loopback() {
        let allow = parse_allowed_hosts("127.0.0.1,localhost,10.0.0.5,example.com,[::1]");
        // Listed and loopback.
        assert!(allow_host("127.0.0.1", &allow));
        assert!(allow_host("LOCALHOST", &allow));
        assert!(allow_host("[::1]", &allow));
        // Loopback but not listed.
        assert!(!allow_host("127.0.0.2", &allow));
        // Listed but not loopback — the override must never reach these.
        assert!(!allow_host("10.0.0.5", &allow));
        assert!(!allow_host("example.com", &allow));
        assert!(!allow_host("8.8.8.8", &allow));
        // Empty list disables the override entirely.
        assert!(!allow_host("127.0.0.1", &[]));
    }

    #[test]
    fn test_ssrf_guard_rejects_loopback_by_default() {
        // No `BDB_SSRF_ALLOW_HOSTS` set in this test binary's environment.
        if std::env::var(SSRF_ALLOW_HOSTS_ENV).is_ok() {
            return;
        }
        assert!(validate_external_uri("http://127.0.0.1:9297").is_err());
        assert!(validate_external_uri("http://localhost:8080").is_err());
        assert!(validate_external_uri("http://10.1.2.3/x").is_err());
        assert!(validate_external_uri("https://example.com/x").is_ok());
    }

    #[test]
    fn test_unsupported_scheme() {
        let result = create_object_store("ftp://example.com/bucket");
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Unsupported scheme")
        );
    }

    #[test]
    fn test_s3_uri_parsing() {
        // This will fail without AWS credentials, but we can test URI parsing
        let result = create_object_store("s3://my-bucket/prefix");
        // Should fail due to missing credentials, not URI parsing
        // We just verify it doesn't panic and error message is reasonable
        if let Err(e) = result {
            let err_msg = e.to_string();
            // Should not be "Unsupported scheme" error
            assert!(
                !err_msg.contains("Unsupported scheme"),
                "S3 URI should be recognized as valid scheme, got: {}",
                err_msg
            );
        }
        // If it succeeds (credentials available), that's OK too
    }

    #[test]
    fn test_azure_uri_parsing() {
        // Test both az:// and abfs:// schemes
        let result1 = create_object_store("az://my-container/prefix");
        assert!(result1.is_err());

        let result2 = create_object_store("abfs://my-container/prefix");
        assert!(result2.is_err());

        // Both should fail due to missing credentials, not URI parsing
        assert!(
            !result1
                .unwrap_err()
                .to_string()
                .contains("Unsupported scheme")
        );
        assert!(
            !result2
                .unwrap_err()
                .to_string()
                .contains("Unsupported scheme")
        );
    }

    #[test]
    fn test_gcs_uri_parsing() {
        // Test both gs:// and gcs:// schemes
        let result1 = create_object_store("gs://my-bucket/prefix");
        let result2 = create_object_store("gcs://my-bucket/prefix");

        // Should fail due to missing credentials, not URI parsing
        // We just verify they don't panic and error messages are reasonable
        if let Err(e) = result1 {
            let err_msg = e.to_string();
            assert!(
                !err_msg.contains("Unsupported scheme"),
                "GS URI should be recognized as valid scheme, got: {}",
                err_msg
            );
        }
        if let Err(e) = result2 {
            let err_msg = e.to_string();
            assert!(
                !err_msg.contains("Unsupported scheme"),
                "GCS URI should be recognized as valid scheme, got: {}",
                err_msg
            );
        }
        // If they succeed (credentials available), that's OK too
    }

    #[test]
    fn test_http_uri_parsing() {
        // HTTP store should be created (though it may not be functional without a real server)
        let result = create_object_store("https://example.com/data");
        // This might succeed or fail depending on implementation
        // We just verify it doesn't error on unsupported scheme
        if let Err(e) = result {
            assert!(!e.to_string().contains("Unsupported scheme"));
        }
    }

    #[test]
    fn test_path_normalization() -> Result<()> {
        let temp_dir = tempdir()?;
        let path1 = temp_dir.path().to_str().unwrap();
        let path2 = format!("{}/", path1); // With trailing slash

        let _store1 = create_object_store(path1)?;
        let _store2 = create_object_store(&path2)?;

        // Both should succeed and create the directory
        assert!(std::path::Path::new(path1).exists());

        Ok(())
    }

    #[tokio::test]
    async fn test_object_store_quotes() -> Result<()> {
        use crate::core::manifest::types::{PartitionField, PartitionSpec};
        use std::collections::HashMap;

        let temp_dir = tempfile::tempdir()?;
        let path = temp_dir.path().to_str().unwrap();
        let store = create_object_store(path)?;

        let spec = PartitionSpec {
            spec_id: 0,
            fields: vec![PartitionField {
                source_ids: vec![1],
                source_id: Some(1),
                field_id: None,
                name: "category".to_string(),
                transform: "identity".to_string(),
            }],
        };

        // Test normal string
        let mut values1 = HashMap::new();
        values1.insert("category".to_string(), serde_json::json!("A"));
        let path1 = spec.partition_to_path(&values1);
        assert_eq!(path1, "category=A");

        // Test string with space and special characters
        let mut values2 = HashMap::new();
        values2.insert("category".to_string(), serde_json::json!("A B/C"));
        let path2 = spec.partition_to_path(&values2);
        assert_eq!(path2, "category=A%20B%2FC");

        // Create the directory on disk using the generated path
        let dir_on_disk = temp_dir.path().join(&path2);
        std::fs::create_dir_all(&dir_on_disk)?;
        let file_path = dir_on_disk.join("test.parquet");
        std::fs::File::create(&file_path)?;

        // Try to access it via object store
        let relative_path_str = format!("{}/test.parquet", path2);
        let pq_path = object_store::path::Path::parse(&relative_path_str).unwrap();

        let res = store.head(&pq_path).await;
        println!("store.head result for encoded path: {:?}", res);
        assert!(res.is_ok());

        Ok(())
    }

    #[test]
    fn test_s3_client_cache_reuses_same_bucket_entry() -> Result<()> {
        let b1 = format!("benodb-cache-test-a-{}", uuid::Uuid::new_v4().simple());
        let b2 = format!("benodb-cache-test-b-{}", uuid::Uuid::new_v4().simple());
        let endpoint = std::env::var("AWS_ENDPOINT_URL").ok();
        let access_key = std::env::var("AWS_ACCESS_KEY_ID").ok();
        let runtime_id = tokio::runtime::Handle::try_current().ok().map(|h| h.id());
        let k1 = (b1.clone(), endpoint.clone(), access_key.clone(), runtime_id);
        let k2 = (b2.clone(), endpoint, access_key, runtime_id);

        let _s1 = create_object_store(&format!("s3://{b1}/prefix/one"))?;
        let ptr1 = Arc::clone(S3_STORES.lock().get(&k1).expect("k1 cached"));

        // Same bucket, different prefix -> must reuse the exact same cached base client.
        let _s2 = create_object_store(&format!("s3://{b1}/prefix/two"))?;
        let ptr2 = Arc::clone(S3_STORES.lock().get(&k1).expect("k1 still cached"));
        assert!(Arc::ptr_eq(&ptr1, &ptr2));

        // Different bucket -> must create a separate cached base client.
        let _s3 = create_object_store(&format!("s3://{b2}/prefix/one"))?;
        let ptr3 = Arc::clone(S3_STORES.lock().get(&k2).expect("k2 cached"));
        assert!(!Arc::ptr_eq(&ptr1, &ptr3));

        Ok(())
    }

    #[test]
    fn test_s3_client_cache_isolates_distinct_tokio_runtimes() -> Result<()> {
        let bucket = format!("benodb-rt-test-{}", uuid::Uuid::new_v4().simple());
        let endpoint = std::env::var("AWS_ENDPOINT_URL").ok();
        let access_key = std::env::var("AWS_ACCESS_KEY_ID").ok();

        let rt1 = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let rt2 = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let id1 = rt1.handle().id();
        let id2 = rt2.handle().id();
        assert_ne!(id1, id2);

        let uri = format!("s3://{bucket}/prefix");
        let ptr1 = rt1.block_on(async {
            let _s = create_object_store(&uri)?;
            let k = (
                bucket.clone(),
                endpoint.clone(),
                access_key.clone(),
                Some(id1),
            );
            Ok::<_, anyhow::Error>(Arc::clone(S3_STORES.lock().get(&k).expect("rt1 cached")))
        })?;
        drop(rt1);

        let ptr2 = rt2.block_on(async {
            let _s = create_object_store(&uri)?;
            let k = (
                bucket.clone(),
                endpoint.clone(),
                access_key.clone(),
                Some(id2),
            );
            Ok::<_, anyhow::Error>(Arc::clone(S3_STORES.lock().get(&k).expect("rt2 cached")))
        })?;

        assert!(
            !Arc::ptr_eq(&ptr1, &ptr2),
            "distinct Tokio runtimes must not share a cached S3 client"
        );
        Ok(())
    }
}
