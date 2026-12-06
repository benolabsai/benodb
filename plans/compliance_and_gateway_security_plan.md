# BenoDB — Compliance, Gateway Security & Single-Tenant Plan

**Status:** Highest-Priority Plan (`priority: highest`)
**Edition split (decided against `benodb-enterprise/SECURITY_AND_COMPLIANCE.md`):** Gap 6 ([`#133`](https://github.com/benolabsai/benodb/issues/133)) and the community portion of Gap 7 ([`#134`](https://github.com/benolabsai/benodb/issues/134)) land in the open-source core: GDPR physical erasure-to-`vacuum()` is an embedded-library control in the enterprise doc's own taxonomy, and the unified JWT/API-key RBAC vocabulary with verified-principal propagation is the community gateways' shared contract. Gaps 8-10 ([`#135`](https://github.com/benolabsai/benodb/issues/135), [`#136`](https://github.com/benolabsai/benodb/issues/136), [`#137`](https://github.com/benolabsai/benodb/issues/137)) and the OIDC/SAML/mTLS middleware half of Gap 7 are the enterprise planned column (TLS 1.3/mTLS, CMEK, sidecar RLS, column masking, hash-chained audit, SBOM/cosign, BYOC/SOC 2/BAA) and belong in `benodb-enterprise`.
**Scope:** Regulated enterprise compliance (`SOC 2`, `HIPAA`, `GDPR`), server-gateway security (`benodb-flight` Port 50051, `bdb-search` Ports 9200/6333), and single-tenant / BYOC isolation (`benodb` + `benodb-enterprise`).  
**Companion Plans:**  
- [`embedded_production_readiness_plan.md`](embedded_production_readiness_plan.md) (Track A: Embedded Library Production Readiness, `#128`–`#132`)  
- [`production_readiness_plan.md`](production_readiness_plan.md) (WS1–WS5 storage/transaction correctness gates)

---

## Gaps & Tracked Issues (`priority: highest`)

### Gap 6: GDPR Physical Erasure-to-`vacuum()` Purge Workflow & Data Residency ([#133](https://github.com/benolabsai/benodb/issues/133))
- **Current State:** Iceberg V2 position deletes and V3 Puffin deletion vectors (`deletion-vector-v1`) logically mask deleted rows at read time.
- **Gap:** Deleted text terms, embeddings, and graph edges remain inside immutable `.hnsw`, `.inv`, and `.graph_v2.csr` sidecars, prior Iceberg snapshots, and `Moka`/disk caches until compaction, snapshot expiration, `vacuum()`, and cache invalidation run. EU data-residency pinning is also unverified end-to-end.
- **Target Deliverables:**
  - End-to-end `erase_and_purge` workflow (delete -> compact affected segments/sidecars -> expire snapshots -> `vacuum()` -> invalidate caches) with verification that purged bytes are absent from disk and caches.
  - Region-pinning configuration for storage, compute, KMS, and telemetry sinks.

### Gap 7: Unified AuthN, RBAC & Identity Propagation (Ports 9200 / 6333 / 50051) ([#134](https://github.com/benolabsai/benodb/issues/134))
- **Current State:** Basic API-key/JWT/RBAC primitives exist (`src/core/auth.rs`), but unified enterprise IdP integration across all gateways and worker hops is incomplete.
- **Gap:** Server deployments lack OIDC/SAML/JWT/mTLS enforcement across `benodb-search` (9200/6333) and `benodb-flight` (50051) with signed identity propagation to distributed workers.
- **Target Deliverables:**
  - OIDC/SAML/JWT/mTLS AuthN middleware across all three wire protocols and Coordinator-to-worker RPCs.
  - Unified RBAC policy model consumed by RLS and column masking.

### Gap 8: Encryption in Transit (`TLS 1.3 / mTLS`) & At Rest (`CMEK`) ([#135](https://github.com/benolabsai/benodb/issues/135))
- **Current State:** Object-store TLS depends on client HTTPS endpoints; sidecars and spill/WAL files rely on storage-level encryption.
- **Gap:** Native TLS 1.3 / client mTLS on Ports 9200, 6333, and 50051, internal Coordinator-to-worker mTLS, and envelope encryption (CMEK via AWS KMS, GCP KMS, HashiCorp Vault) for sidecars, WAL, and spill files are missing.
- **Target Deliverables:**
  - TLS 1.3 + optional mTLS configuration for all gateways and worker gRPC/Arrow Flight channels.
  - CMEK envelope encryption provider trait with KMS/Vault adapters.

### Gap 9: Sidecar-Level RLS, Dynamic Column Masking & Cryptographic Audit Logging ([#136](https://github.com/benolabsai/benodb/issues/136))
- **Current State:** Application stdout/OTel tracing exists without tamper-evident audit chains, sidecar tenant bitmaps, or role-based PII masking.
- **Gap:** Regulated multi-tenant and HIPAA/SOC 2 deployments require tenant bitmap intersection before Parquet reads, dynamic PII/PHI masking (`HIPAA Safe Harbor` / `GDPR Art. 25`), and hash-chained audit logs with SIEM export and retention/TTL policies.
- **Target Deliverables:**
  - Sidecar-level Roaring Bitmap RLS filter injection in the index scan path.
  - Role-based column masking in DataFusion SQL and Fluent `Query` projections.
  - Append-only hash-chained audit logger with PII/PHI scrubbing and Splunk/Datadog/CloudWatch export.

### Gap 10: SOC 2 Type I/II, HIPAA BAA, Signed SBOMs & Single-Tenant BYOC Isolation ([#137](https://github.com/benolabsai/benodb/issues/137))
- **Current State:** `benodb-enterprise` enforces compile-time Ed25519 license verification (`src/license.rs`) and read-only detached overlays (`DetachedOverlaySynchronizer`).
- **Gap:** Missing signed SBOMs / `cosign` container attestations and CVE SLA for private `benodb-enterprise` images, formal vendor SOC 2 Type I/II and BAA readiness, and PrivateLink/PSC zero-data-egress BYOC / dedicated single-tenant isolation specs.
- **Target Deliverables:**
  - Automated SBOM (`syft`/`cyclonedx`) + `cosign` image signing in `benodb-enterprise` release CI.
  - Documented BYOC PrivateLink/PSC control-plane boundary and SOC 2 / BAA readiness checklist.
