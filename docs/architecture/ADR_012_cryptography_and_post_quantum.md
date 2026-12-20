# ADR-012: Standard Primitives Only, No Signing Keys in the Core, and a Dated Hybrid-PQ Migration

> **Status: accepted (`v0.20.0`).**
> Implemented across [`src/core/auth.rs`](https://github.com/benolabsai/benodb/blob/main/src/core/auth.rs) (API-key / JWT verification), [`SECURITY.md`](https://github.com/benolabsai/benodb/blob/main/SECURITY.md) (deployment posture), and the object-store / checksum paths. Related: [`ADR-009`](https://github.com/benolabsai/benodb/blob/main/docs/architecture/ADR_009_CATALOG_PARITY_AND_CAS_HARDENING.md), [`ADR-011`](https://github.com/benolabsai/benodb/blob/main/docs/architecture/ADR_011_BENODB_ICEBERG_STANDALONE_FORMAT_CRATE.md).
> Change history: [`CHANGELOG.md`](https://github.com/benolabsai/benodb/blob/main/CHANGELOG.md).

---

## 1. Context

The open-source core touches cryptography at a small, well-defined set of
surfaces — and deliberately does **not** touch others:

- **Request authentication** (`src/core/auth.rs`): a shared `BDB_API_KEY`
  compared in constant time, or a JWT verified with **HS256** (HMAC-SHA256,
  `hmac` + `sha2`, `verify_slice` is constant-time) or **RS256**
  (`ring` `RSA_PKCS1_2048_8192_SHA256`). The `alg` header is allow-listed to
  exactly those two — `none` and unknown algorithms are rejected; `exp`, `nbf`,
  `iss`, `aud` are checked. Auth is **opt-in** unless `BDB_AUTH_REQUIRED=1`.
- **Transport**: the network servers (`benodb-flight`, `bdb-search`, the
  gateway) ship **without TLS** by design (`SECURITY.md`): they bind loopback
  and a TLS-terminating reverse proxy / identity-aware proxy fronts them.
  Outbound object-store traffic uses TLS via `rustls`; S3 requests are signed
  with SigV4 (HMAC-SHA256). An SSRF guard rejects private/loopback endpoints
  unless explicitly allowed.
- **Integrity, not authenticity**: index artifacts carry a SHA-256
  `index_checksum`; Iceberg metadata carries its own checksums. The core has
  **no private keys and no signing keys** — checksums detect corruption, they do
  not prove origin.
- **At rest and secrets**: object-store encryption (SSE/KMS) is a deployment
  concern; secrets (`BDB_API_KEY`, `BDB_JWT_SECRET`, `BDB_JWT_PUBLIC_KEY`) come
  from the environment only and are never written into table metadata.
- **Quantum horizon**: RSA and ECC (including the TLS ECDHE handshake at the
  proxy) are broken by Shor; **HS256 with a ≥256-bit secret, AES-256 and
  SHA-256 remain sound**. NIST's PQC standards are final (FIPS 203 ML-KEM,
  FIPS 204 ML-DSA, FIPS 205 SLH-DSA); FN-DSA and HQC are pending; NIST IR 8547
  deprecates quantum-vulnerable algorithms by ~2030 and disallows them by 2035.
- **Paid surfaces live outside the core**: licence tokens and release-artifact
  signatures (Ed25519 today, hybrid ML-DSA-65 planned) belong to the optional
  enterprise distribution and the release pipeline, never to this repository.

## 2. Decision

**D1 — Keep the JWT algorithm allow-list fixed and additive-only.** `HS256`
(HMAC-SHA256, constant-time `verify_slice`) and `RS256` are the only accepted
algorithms; any PQ/hybrid JWS algorithm (e.g. ML-DSA-65) or `crit` header is
added only as an explicit new allow-list entry after review. Prefer `HS256` for
internal gateways and treat `RS256` as the OIDC interop path.
*Rejected:* selecting a verification algorithm from an attacker-supplied `jwk` /
`jku` header, or adding ECDSA for symmetry — both widen the algorithm-confusion
and key-injection surface for no benefit.

**D2 — TLS stays outside the core; PQC transport arrives at the terminating proxy.** The servers stay plaintext listeners bound to loopback/private interfaces; deployments front them with TLS that will move to **hybrid X25519 + ML-KEM-768** as their proxy/runtime supports it.
*Rejected:* baking TLS listeners into the embedded engine or network servers
(duplicates the deployment's PKI, rotates keys in the wrong layer, and forces a
hybrid-PQ upgrade on every binary instead of the edge).

**D3 — No private keys and no licence checks in the core.** Index checksums are integrity hashes only; signing keys, licence tokens and artifact-signing keys belong to the separate enterprise/release layers, which verify Ed25519 offline and will add an algorithm-tagged hybrid Ed25519 + ML-DSA-65 envelope.
*Rejected:* shipping a licence gate or a signing helper in the open core — it
would make the open library a key-management system and blur the
open-core/paid boundary.

**D4 — Standard, vetted primitives only; AI is a review tool, not a crypto primitive.** No home-grown cipher, no neural key exchange, no AI-designed algorithm in the trust path. AI-assisted review and fuzzing of parsers and FFI boundaries is encouraged; the security argument always rests on standard primitives.
*Rejected:* "AI-hard" designs or cryptographic use of ML (e.g. neural key
exchange, already broken by Shamir–Klimov–Mityagin) — no security reduction.

**D5 — A dated migration path, not a big-bang PQ switch.** Track NIST IR 8547, the hybrid-TLS support of the termination proxy, and an ML-DSA JWS option; migrate the `RS256` verification path before 2030 (`HS256` remains valid throughout) and re-evaluate PQ-only around 2030. No on-disk or query-format change is involved.
*Rejected:* PQ-only today (client and proxy support are incomplete, and `HS256` /
AES-256 / SHA-256 need no change) and *ignore it until 2030* (long-lived signed
artifacts and shared keys outlive the horizon).

**D6 — Secrets stay out of metadata and logs.** Credentials come from the environment/secret manager; API keys and JWTs are never logged; `BDB_AUTH_REQUIRED=1` makes an unauthenticated deployment fail closed; `BDB_API_KEY` is compared with `subtle::ConstantTimeEq`.
*Rejected:* persisting credentials in table metadata or metric labels — a
snapshot is copied and shared far beyond the host that holds the secret.

## 3. Consequences

**Positive.** A tiny cryptographic surface in the core (no private keys, no TLS
stack, no custom cipher); the deployment's existing TLS/PKI and proxy control
the transport migration; `HS256`, AES-256 and SHA-256 need no quantum work; the
same rule applies to every connector and language binding because they all
route through `core::auth`.

**Negative and accepted.**
- The core **cannot protect itself** on an untrusted network — deployers must
  put a TLS proxy in front (`SECURITY.md` states this loudly).
- `RS256` remains a non-PQ public-key path until OIDC providers move (mitigated
  by preferring `HS256`).
- SHA-256 checksums prove integrity, not origin; authenticity is the
  deployment's / enterprise layer's job.

**Risk this decision accepts.** Hybrid TLS depends on the proxy vendor; if the
proxy slowly adopts ML-KEM, the transport deadline rests on an external
upgrade.

## 4. How the decision is enforced

| Gate | Enforces | Cadence |
|---|---|---|
| `src/core/auth.rs` unit tests | D1 — `alg` outside the allow-list (including `none`), tampered signature, expired `exp`, not-yet-valid `nbf`, wrong `iss`/`aud`, constant-time API-key comparison | every push |
| `BDB_AUTH_REQUIRED=1` config + tests | D6 — an unauthenticated deployment fails closed | every push |
| [`SECURITY.md`](https://github.com/benolabsai/benodb/blob/main/SECURITY.md) + docs link check | D2 — the deployment contract (loopback bind, TLS-terminating proxy, auth required); the default listeners covered by the auth/config tests | every push |
| `cargo deny check` ([`ci.yml`](https://github.com/benolabsai/benodb/blob/main/.github/workflows/ci.yml)) with the reviewed allow-list in [`docs/governance/DEPENDENCY_RISK.md`](https://github.com/benolabsai/benodb/blob/main/docs/governance/DEPENDENCY_RISK.md) | D4 — no unvetted crypto dependency enters the tree; no signing keys or licence checks exist in the tree | every push |

This ADR should be revisited if: NIST IR 8547 is finalised; hybrid TLS
(X25519+ML-KEM) is generally available in the proxy/rustls stack; a
standardized ML-DSA JWS algorithm appears; or the enterprise licence layer
moves to hybrid signatures.
