# Embedded Security: Host IAM and Secret Passing

BenoDB runs in your process, so it runs with your process's identity. There is
no service account to configure and no sidecar to lock down; the security
boundary is the host application itself. This document states how credentials
reach the engine, what the engine does to keep them out of observable output,
and which IAM scopes each deployment mode needs.

## How credentials reach the engine

The engine reads credentials from the host's environment and configuration at
the moment it builds a client. It never writes them to disk, never persists
them in a manifest, and never sends them anywhere except the endpoint they
authenticate:

| Credential | Source | Used for |
|:---|:---|:---|
| `token` | catalog config | REST catalog bearer auth |
| `credential` (`<client_id>:<client_secret>`) or `client_id` + `client_secret` | catalog config | OAuth2 client-credentials flow against `oauth2-server-uri` |
| AWS SigV4 | host IAM role or environment | S3 Tables / Glue Iceberg REST signing |
| Object-store keys (`S3_ACCESS_KEY_ID`, GCS, Azure) | host environment | Parquet and sidecar I/O |
| `BDB_API_KEY`, `BDB_JWT_SECRET` | host environment | authenticating callers of the optional server gateways |

Prefer the host's IAM role over static keys wherever the platform offers one:
an EC2 instance profile, an EKS pod identity, a GCP service account attached
to the workload. The engine's SigV4 path resolves credentials through the
standard AWS credential chain, so a role gives you rotation for free and
removes the secret from your configuration entirely.

## What the engine keeps out of observable output

Catalog secrets are held in `RestCatalogAuth` variants whose `Debug`
implementation redacts them (`<redacted>`), because every `tracing` field,
error context, and panic message formats through `Debug`. The cached bearer
token (`CachedToken`) redacts the same way. The regression test is
`debug_format_redacts_catalog_secrets` in `src/core/catalog/rest.rs`.

The engine does not log query string literals, filter predicates, or search
payloads at info level. Error messages from the SQL layer quote the failing
statement because that is what an operator needs to fix a query; if your
queries embed regulated data (PII or PHI), run the embedded library with
logging routed to your own sink and apply your own scrubbing there, or keep
literals out of statements by parameterizing through the Arrow/Python APIs.

## Host IAM scopes by deployment mode

**Embedded library, local tables (`file://`):** filesystem permissions only.
The process needs read/write on the table directory and read on the WAL
directory. No cloud IAM.

**Embedded library, object-store tables (`s3://`, `gs://`, `az://`):**

- Read path (queries, detached overlay mounts): `s3:GetObject`,
  `s3:ListBucket` on the table prefix.
- Write path (ingest, compaction, vacuum): add `s3:PutObject`,
  `s3:DeleteObject` on the same prefix.
- Detached overlays are read-only by construction: the overlay catalog
  rejects writes with a read-only error, so a mount used purely for reading
  can run under a `GetObject`-only role. Grant `PutObject` only to the
  identity that builds the overlay indexes.

**Optional server gateways (`benodb-flight`, `bdb-search`):** the gateway
process needs the object-store scopes above plus its listener port. Set
`BDB_API_KEY` or the JWT variables from `src/core/auth.rs` whenever the
listener is reachable from anything that is not the host process; an unset
auth config means the gateway accepts unauthenticated connections on the
interfaces it binds.

## Secret-passing rules for embedders

1. Pass secrets through environment or config at process start, not through
   SQL text or table properties. Table properties are written into manifests
   and are readable by anyone who can read the table.
2. Do not put credentials in URIs. A URI with an embedded password ends up in
   error messages, spans, and your own logs.
3. Scope the credentials to the table prefix. The engine never needs
   bucket-wide admin.
4. Rotate by re-creating the client (a new `Table` handle picks up the new
   environment); there is no hot-reload path, by design, so a rotated secret
   cannot be silently mixed across handles.
5. For detached overlays on S3, the `s3:GetObject`-only role is the intended
   production posture; the overlay's own index sidecars live under the
   overlay URI, which the writing identity owns.
