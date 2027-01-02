# BenoDB v0.21.0 — Beta Release Plan

> **Target positioning:** **BenoDB 0.21.0 Beta — Embedded, lakehouse-native retrieval engine**
> *(Replaces "Developer Preview" across README, `ROADMAP.md`, `PRODUCTION_READINESS_ASSESSMENT.md`, and `SEMVER.md` once all gates below pass.)*

**Current branch / commit:** `main` = `feat/v0.21.0` = `origin/feat/v0.21.0` at **`01181b6e`** (`origin/main` untouched).
**Audit verdict:** **No confirmed critical source-level correctness bugs** blocking beta. *(Scope caveat: targeted source inspection of critical paths — WAL mirror, recovery, manifest commit, auth, Search REST, MCP, and Flight SQL — not a complete formal audit of all 277 source files; external reviewer had no `cargo` toolchain, so compile/test evidence below comes from our local `01181b6e` runs.)*

---

## 1. Status Snapshot (Verified Today)

| Check / Asset | Status | Evidence |
|---|---|---|
| **B0** WAL replay schema conformance (`List`/`Struct`) | 🔧 **FIX APPLIED (testing)** | Reproduced Claude's `0.20.3` finding on `v0.21.0` (`var_list_f32`, `var_list_i64`, `var_list_utf8`, `struct` failed pre-commit SQL with `column types must match schema types`); fixed via recursive zero-copy `conform_array_to_type()` in `src/core/table/builder.rs` |
| **B1/D1** Durability docs (8 files + Sphinx mirrors) | ✅ **DONE** | Synced + `scripts/prepare_docs.sh` run; stale `BDB_WAL_DIR` / `durability-prerequisite` grep = `0` hits |
| **B2** Loopback/auth guards & server docs | ✅ **DONE (code verified, docs fixed)** | Verified `flight_sql`, `bdb-search`, AND `benodb-mcp` (`run_sse` + `sse_auth_middleware`) all enforce loopback + `BDB_AUTH_REQUIRED=1`; fixed stale `INSTALLATION.md` / `benodb-search/README.md` / `flight_sql/README.md` / `BENODB-MCP_SETUP.md` |
| Beta positioning, `BETA_KNOWN_ISSUES.md`, bug template | ✅ **DONE** | `README.md`, `ROADMAP.md` (fixed stale TQ4/`simsimd`), `RELEASING.md`, `SEMVER.md` aligned (`README.md` ↔ `SEMVER.md` contradiction resolved), `PRODUCTION_READINESS_ASSESSMENT.md`, `docs/BETA_KNOWN_ISSUES.md`, `.github/ISSUE_TEMPLATE/bug_report.md` |
| `pyproject.toml` classifier (`3 - Alpha` → `4 - Beta`) | ⏳ **Gated** | Intentionally left at `3 - Alpha` until all release gates pass (`benodb-search`, `benodb-mcp`, `flight_sql` already say `4 - Beta`) |
| `scripts/no_panic_check.sh` | 🔄 **Re-run after B0** | Previously passed (`0` sites) on `01181b6e`; re-run after B0 fix |
| `cargo clippy --workspace --all-targets -- -D warnings` | 🔄 **Re-run after B0** | Previously passed on `01181b6e`; re-run after B0 fix |
| `cargo test --lib` | 🔄 **Re-run after B0** | Previously `711 passed; 0 failed` on `01181b6e`; re-run after B0 fix |
| 20k CPU/GPU matrix + refined + host + concurrency | ✅ **PASS** | Committed at `752a0e6f` (`203` records, `0` failures / `0` warnings); leads `16/16` `f32`/`sq` QPS |
| 1M Docker suite (`1m_spann_44e3d883`) | ✅ **DONE (pending promote)** | `6/6` done (`glove-100 f32` `0.9866`, `sift-128 f32` `0.9992`, `gist-960 f32` `0.9892`) |
| BigANN 10M (`table2`, `table3`) & Cohere 10M (`table4`) | ✅ **DONE (pending promote)** | `table2` `8/8`, `table3` `8/8`, `table4` `13/13` (`TQ4` `1.75–2.40×` faster on 768-D) |
| BigANN 100M (`table7` + `table8`) | 🔄 **RUNNING** | `task-4296` (`table7 sq8` done; `db_tq8` next; `sq8 default rf=2` already hit `0.9950` @ `54.2 QPS`) |
| `table1` (7-point Parquet page-size sweep) | ⏳ **Pending** | Ready via `run_paper_tables.sh` using new `--parquet-page-bytes` flag |
| T1–T4 acceptance tests, soak, clean-machine & interop | ⏳ **Pending** | Not yet executed on B0-fixed commit |
| Release wheel (`manylinux_2_28_x86_64`) | ⏳ **Pending** | Rebuild local wheel after B0 fix; release CI must build `manylinux_2_28` |

---

## 2. Deeper Source Audit Summary (Confirmed Defenses & S1–S4)

### Confirmed Defenses in `v0.21.0` Source
- **WAL & recovery (`src/core/wal.rs`, builder/manifest):** writer namespaces and fencing epochs, lease acquisition/renewal, immutable remote WAL parts, transaction identity summaries, generation tracking/compaction, abandoned-writer recovery, pre- and post-upload ownership checks, writer-scoped recovery, transaction-aware pruning, manifest transaction-ID idempotency, and table epoch fencing against post-truncate resurrection. Startup fails closed if remote WAL recovery cannot complete.
- **Auth & bind guards:** shared `AuthClaims`/role model across Search REST and Flight SQL (`src/core/auth.rs`); REST catalog refuses non-loopback bind without credentials; dev gateway refuses non-loopback operation.

### Security & Isolation Findings (S1–S4 — Non-Blocking if Disclosed & Tested)

| ID | Classification | Verified Source Location | Beta Disposition & Action |
|---|---|---|---|
| **S1** | Config risk (not a bug) | `src/core/auth.rs:179-182` — API-key match always returns `subject: "api-key"`, `roles: ["admin"]` | Keep for beta; treat shared API key as an admin secret and recommend JWTs with distinct subjects/roles for multi-user deployments in docs. |
| **S2** | Moderate concurrency risk | `server/flight_sql/src/server.rs:236-252` — `session_key` formats `hdr:{subject}:{value}`; clients sharing the API key share subject `"api-key"` | Add a concurrent test with two clients using the same API key + colliding `x-benodb-session-id`, and document that session IDs must be unique per logical connection. |
| **S3** | Architectural limitation | `contrib/benodb-mcp/src/server.rs:711-716` — `guard_schema_writes()` enforces policy via `sqlparser` on recognized DDL/DML writes; reads remain unrestricted across schemas per comment | Disclose accurately as **connector-level schema authorization** (not universal DB-wide or row/column RLS). Verify whether MCP read policy matches docs (`README.md` / `BENODB-MCP_SETUP.md`). |
| **S4** | Operational limitation | `contrib/benodb-search/src/state.rs:48,159-170` — `.benodb-policy.json` is resolved once at gateway startup | Document that policy updates require gateway restart for guaranteed revocation; schedule live reload/invalidation post-beta. |

*(Audit note on overall posture: Beta attainable — core architecture, WAL/recovery design, and test infrastructure are strong; enterprise HA is not required for beta; primary work is documentation alignment, disclosed limits, and running the P0/P1 acceptance tests below.)*

---

## 3. Phase 1 — Close Beta Blockers (B1/D1, B2, B3)

### B1 / D1. Unify Remote WAL Durability Documentation (8 files + `source/guides/` mirrors)
`docs/RELEASING.md:34` and `docs/RECOVERY_RUNBOOK.md:7,45` accurately reflect the remote object-store WAL mirror (`{table_uri}/_wal/<segment>/part-<seq>.arrow`, local `BDB_WAL_DIR` is staging/recovery-efficiency only). All remaining stale claims must be synced in one commit and rebuilt with Sphinx:

- [ ] `README.md:72`
- [ ] `docs/DURABILITY_CONTRACT.md:63,94` *(+ `docs/source/guides/durability_contract.md` & `DURABILITY_CONTRACT.md`)*
- [ ] `docs/PRODUCTION_READINESS_ASSESSMENT.md:31,49` *(+ `docs/source/guides/PRODUCTION_READINESS_ASSESSMENT.md`)*
- [ ] `docs/SUPPORT_MATRIX.md:43` *(+ `docs/source/guides/support_matrix.md`)*
- [ ] `docs/INDEX.md:7`
- [ ] `docs/CONFIGURATION.md:157`
- [ ] `docs/CONCURRENCY.md:52,58`
- [ ] `docs/architecture/ADR_008_PENDING_COMMIT_STATE_MACHINE.md:113` *(+ `docs/source/guides/adr_008.md`)*
- [ ] Rebuild HTML docs and confirm `grep -rn "requires.*BDB_WAL_DIR\|persistent.*BDB_WAL_DIR" README.md docs/ | grep -v build/` returns **0** hits.

### B2. Verify & Tighten Network Security Boundary
Already verified in source:
- `server/flight_sql/src/main.rs:87-90` defaults to loopback and guards `!is_loopback(&bind) && !auth.enabled()`.
- `contrib/benodb-search/src/main.rs:314-315` guards `(!is_loopback(&bind) || !is_loopback(&qdrant_bind)) && !auth.enabled()`.
- `src/core/auth.rs:13` supports `BDB_AUTH_REQUIRED=1`.

Remaining actions:
- [ ] Audit `contrib/benodb-mcp/src/main.rs` HTTP/SSE mode to confirm it enforces the exact same loopback + auth-required startup guard (patch if missing).
- [ ] Audit server-mode installation docs (`docs/INSTALLATION.md`, `docs/BENODB-MCP_SETUP.md`, `contrib/benodb-search/` README, `server/flight_sql/` README) so **auth-required config is shown first**, JWTs are recommended over shared API keys (**S1**), unique `x-benodb-session-id` per connection is documented (**S2**), MCP is described as connector-level schema authorization (**S3**), and Search gateway policy restart-on-change is documented (**S4**).
- [ ] Execute **T3** (cross-surface permission enforcement) and the **S2** colliding-session test below.

### B3. Remote WAL Host-Loss & Interleaving Validation
Unit-level coverage already passes (`src/core/wal.rs`: `mirrored_wal_survives_losing_staging`, `mirrored_wal_does_not_acknowledge_when_the_upload_fails`, `mirrored_wal_survives_losing_staging_on_s3`). Close beta validation via **T1** and **T2** in Section 4 below and archive the run logs.

---

## 4. Beta Sign-Off Test Matrix (P0 / P1 Concrete Acceptance Criteria)

| ID | Priority | Test Scope | Concrete Pass / Fail Criteria |
|---|---|---|---|
| **T1** | **P0** | **Remote host-loss durability** (Table-level on local S3: MinIO/RustFS) | (1) Write multiple batches under `WalDurability::Sync` and record every ack. (2) `SIGKILL` process and delete the **entire** local WAL staging dir. (3) Reopen from a clean staging dir → **100%** of acked rows recovered **exactly once**, **0** unacked rows visible. (4) Inject failures around **upload**, **lease takeover**, **recovery**, **manifest commit**, and **pruning** → failed upload never returns a durable ack; interrupted commit/prune never duplicates or drops acked rows; blocked/corrupt remote WAL fails startup **closed** (never opens empty). |
| **T2** | **P0** | **Multi-writer commit & truncate linearizability** | Race 2 concurrent writers through interleaved `append`, `commit`, `truncate`, and crash/recovery cycles. **Pass:** every committed post-truncate write appears **exactly once**, **0** stale pre-truncate writes resurrect across recovery, and **0** acknowledged writes disappear. |
| **T3** | **P1** | **Permission enforcement across every network surface** (`Search REST`, `Flight SQL`, `Iceberg REST`, `MCP SSE`) | Exercise reads, writes, DDL, ingest, maintenance (`vacuum`/`expire`/`drop`), catalog ops, and session-setting changes against unauthorized roles (viewer/writer vs admin), policy-denied schemas (no policy vs explicit policy), malformed/expired credentials, and `BDB_AUTH_REQUIRED=1`. **Pass:** all unauthorized ops rejected with fail-closed HTTP/gRPC/MCP errors; no side-effect writes or metadata leaks occur. |
| **T4** | **P1** | **Flight SQL colliding session ID under shared API key (S2)** | Run 2 concurrent Flight SQL clients authenticating with the same API key (`subject = "api-key"`): (a) with distinct `x-benodb-session-id` → transactions stay isolated; (b) with identical `x-benodb-session-id` → confirm current behavior matches documented constraint (no crash, deterministic state) and record doc warning requiring unique IDs per logical connection. |

---

## 5. Phase 2 — Positioning, Known Issues & Template

- [ ] Update status label from **Developer Preview** → **Beta (`v0.21.0 Beta`)** in `README.md` (`:29,68`), `docs/PRODUCTION_READINESS_ASSESSMENT.md`, `docs/ROADMAP.md` *(also clean stale "TQ4 retiring" / "manual AVX2 only" lines)*, `docs/SEMVER.md`, and `docs/RELEASING.md` *(replace stale `v0.17.x` header)*.
- [ ] Publish `docs/BETA_KNOWN_ISSUES.md` (linked from `README.md` and release notes) covering:
  - Explicit exclusions: no distributed HA, single-process Flight SQL, no native TLS (use reverse proxy for non-loopback), app-managed cross-table atomicity, opt-in `Async` WAL loss window, best-effort single-maintainer security response, evolving API/sidecar format policy.
  - Disclosed security/isolation boundaries (**S1–S4**): shared API key = `admin`, Flight SQL session ID uniqueness under shared API key, MCP connector-level schema authorization (not universal DB/RLS), Search gateway startup-only policy resolution.
  - Open tracked issue [benodb#200](https://github.com/benolabsai/benodb/issues/200) (symlinked table roots + silent `rf>1` fallback) — *or fix `#200` in a targeted `v0.21.1` patch right after beta*.
  - Honest `v0.21.0` benchmark notes: high-D `hnsw` build times (`1.3–2.6×` slower due to diversity pruning), `tq4 rf=1` Cohere top-10 shift (`0.8521 → 0.8331`; `rf=4` flat at `0.9688–0.9882`), and pre-existing `TableVectorRouter` per-segment probe budget note.
- [ ] Verify `.github/ISSUE_TEMPLATE/bug_report.yml` collects BenoDB version, OS/arch/CPU, storage URI scheme, `BDB_*` env vars, index algorithm/`refine_factor`, and minimal reproducer.

---

## 6. Phase 3 — Finish Benchmarks & Promote Artifacts

- [ ] Wait for `task-4296` (BigANN 100M `table7` + `table8` matched `rf=1` and `default rf=2`).
- [ ] Run `table1` (7-point Parquet page-size sweep via `STAGES="table1" bash benchmarks/run_paper_tables.sh`).
- [ ] Promote `1m_spann_44e3d883` + `table2` + `table3` + `table4` + `table7` + `table8` into `benchmarks/competitors/results/` and `benchmarks/results/table_rerun/`.
- [ ] Re-run `benchmarks/generate_summary.py` (require `0` failures, `0` warnings) and `benchmarks/report_delta.py`.
- [ ] Update `CHANGELOG.md` and `/home/ralbright/projects/benolabs/business_plan/paper/paper_benodb.tex` so every table reflects `v0.21.0`.

---

## 7. Phase 4 — Final Beta Release Gate (8/8) & Tagging

Run on the **exact** release candidate commit (after Phases 1–3 land):

| # | Gate | Command / Verification |
|---|---|---|
| 1 | Durability docs aligned (B1/D1) | Grep = `0` stale `BDB_WAL_DIR` durability claims; Sphinx rebuilt |
| 2 | Remote WAL + linearizability (T1, T2) | MinIO/RustFS S3 host-loss + fault-injection + 2-writer truncate/recovery logs archived |
| 3 | Full Rust + Python CI suite | `ci.yml` green (including `no_panic_check.sh`, `clippy -D warnings`, `cargo test --lib`, Python pytest) |
| 4 | Differential, crash & soak gates | Randomized differential + crash-injection + `BDB_SOAK_SECONDS=20 cargo test --test soak -- --ignored` (plus `soak.yml` / release multi-writer soak) |
| 5 | Clean-machine wheel smoke test | Fresh venv install of CI-built `manylinux_2_28` wheel → open → write → reopen → query → `rebuild_cluster_index` |
| 6 | Auth & policy boundary (B2, T3, T4) | Cross-surface permission suite passes across Search REST, Flight SQL, Iceberg REST, MCP SSE + S2 session test + startup guards verified |
| 7 | Support matrix & upgrade notes | `SUPPORT_MATRIX.md`, `SEMVER.md`, `RELEASING.md` updated for `v0.21.0 Beta` (including S1–S4 disclosures) |
| 8 | Known issues & bug template | `docs/BETA_KNOWN_ISSUES.md` + reproducible bug-report template live |

**Tagging & post-tag:**
1. Fast-forward/merge `feat/v0.21.0` → `main` (and run `pre-push` checks on `main`).
2. Wait for `release.yml` CI to build `manylinux_2_28_x86_64` wheels + confirm `publish-mcp.yml` / PyPI artifact smoke test.
3. Coordinate with `#177`'s contributor (point `#177` PR target at `v0.22.0` / post-beta `main`).
4. Post-beta immediate follow-ups: **`v0.21.1`** ([benodb#200](https://github.com/benolabsai/benodb/issues/200) symlink canonicalization + fail-loud `rescore_cluster_candidates` fallback), Search gateway live policy reload (**S4**), and optional deeper audit beyond the targeted critical paths (**catalog policy bypass paths** and **concurrent index publication** across all remaining files).

---

## Decision Needed Before Executing Phase 1–2
1. **Fix [#200](https://github.com/benolabsai/benodb/issues/200) in `v0.21.1` (recommended)** so we don't invalidate the completed `20k`/`1M`/`10M`/`100M` runs, disclosing it in `BETA_KNOWN_ISSUES.md` for `v0.21.0 Beta` — or fix it before tagging?
2. Want me to start **B1/D1 + B2 doc/code audit + `BETA_KNOWN_ISSUES.md` (with S1–S4) + beta wording updates** right now on `feat/v0.21.0` while `task-4296` finishes, and then run/add **T1–T4**?
