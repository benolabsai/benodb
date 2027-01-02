# BenoDB Agent Steering & Release Guidelines

All AI agents, pairing assistants, and contributors operating in this repository must strictly adhere to the following release and verification engineering rules.

---

## 1. Mandatory Pre-Release Steering Gate

**NEVER tag, release, or push commits to GitHub without executing the local pre-release suite:**

```bash
./scripts/pre_release_check.sh
```

This script mirrors all required gates from `.github/workflows/ci.yml` and `.github/workflows/release.yml`:
1. `cargo fmt --check` (Rust code style & formatting)
2. `cargo clippy --all-targets` (Clippy zero-warning check under Rust 1.100.0)
3. `cargo check --all-targets` & `cargo check --bins` (Compilation of library, tests, and binaries)
4. `cargo doc --no-deps --features java` (Documentation link integrity)
5. `version-check` (Single-source version assertion across all connectors, POMs, and pyproject files)
6. Python regression tests (`tests/python/test_vector_string_conformance.py`)

If any check fails, **stop immediately and fix the underlying issue locally**. Never push code expecting CI to catch it.

### 1.1 Skipping CI on Minor Documentation Updates

For minor documentation-only updates that do not touch source code, tests, build/packaging files, or workflows, and do not need a full `Documentation Site` rebuild or link-check pass (for example, typos, prose clarifications, or small tuning notes), include `[skip ci]` in the commit message:

- **Use `[skip ci]`** on direct docs-only commits to `main` (or working branches before merging) when no source files or site navigation/links changed.
- **Do not use `[skip ci]`** when:
  - Any code, test, script, `Cargo.toml`, `pyproject.toml`, connector POM, or `.github/workflows/` file changed.
  - Adding/renaming docs pages, changing Sphinx/site configuration, altering release/API contracts, or editing links that require the link checker and a `Documentation Site` rebuild.
  - Opening or updating a PR with required status checks (skipped checks remain pending and block merge).

---

## 2. Git Pre-Push Hook

The repository provides a tracked git pre-push hook in `scripts/git-hooks/pre-push`.
Install it in any local checkout:

```bash
./scripts/install_hooks.sh
```

The hook automatically intercepts `git push` (for both branches and tags) and blocks the push if `./scripts/pre_release_check.sh` fails. **Never bypass this hook using `--no-verify`.**

---

## 3. Rust Formatting & Lints

- Always run `cargo fmt` after editing any Rust file in `src/`, `server/`, or `contrib/`.
- Ensure Rust code compiles cleanly with Clippy on toolchain `1.100.0` (`rustup run 1.100.0 cargo clippy --all-targets`).

---

## 4. Single Source of Truth for Versions

The single authoritative version is defined in:
```toml
# Cargo.toml
[workspace.package]
version = "X.Y.Z"
```

When bumping versions for any release:
1. Update `[workspace.package].version` in `Cargo.toml`.
2. Update inter-crate dependency pins in:
   - `server/flight_sql/Cargo.toml` (`benodb = { version = "X.Y.Z", ... }`)
   - `contrib/benodb-search/Cargo.toml` (`benodb = { version = "X.Y.Z", ... }`)
3. Update connector metadata:
   - `spark-benodb/pom.xml` (`<revision>X.Y.Z</revision>`)
   - `trino-benodb/pom.xml` (`<revision>X.Y.Z</revision>`)
   - `dbt-benodb/pyproject.toml` (`benodb>=X.Y.Z`)
   - `dbt-benodb/dbt/include/benodb/dbt_project.yml` (`version: X.Y.Z`)
4. Verify dynamic versioning in all Python packages (`pyproject.toml`, `server/flight_sql/pyproject.toml`, `contrib/benodb-search/pyproject.toml`, `contrib/benodb-mcp/pyproject.toml`).
5. Run `./scripts/pre_release_check.sh` to assert full synchronization.

---

## 5. In-Process SQL & Registration

- `Table.sql(query)` binds the table directly to the default alias `'t'` (`SELECT ... FROM t`).
- To query tables by named identifiers (`SELECT ... FROM events`), register the table in an in-process `Session`:
  ```python
  session = bdb.Session()
  session.register("events", table)
  df = session.sql("SELECT * FROM events ...")
  ```

---

## 6. Authorial Voice for Documentation, Papers, and Release Collateral

Every word of prose committed to this repository follows the authorial voice of Richard Albright: the README, `docs/`, `CHANGELOG.md`, blog posts, benchmark reports, academic papers, and release notes. The authoritative guide is `../benolabs/.agents/skills/authorial-voice/SKILL.md` and the always-on steering rule is `../benolabs/.agents/rules/authorial_voice.md`. When those files and this summary disagree, read the guide, then ask.

### 6.1 Core Pillars

1. **Dual audience clarity.** Assume two readers at once: an engineer who will run the code, and a technical decision maker who signs the infrastructure bill. Open each major section with a plain statement of what happens and why it matters in operational terms (cost, memory ceilings, cluster count, vendor freedom), then follow immediately with the schema, the query, the benchmark controls, or the math.
2. **Empirical, never promotional.** Every claim carries a number, a mechanism, or a physical constraint. If a sentence could survive with the numbers deleted, it is an advertisement and does not belong.
3. **Systems grounded mechanics.** Name the actual components: Apache Iceberg, Apache Parquet, Puffin sidecars, Apache DataFusion, Arrow `RowSelection`, AVX2 kernels, cgroup limits. "The storage layer" is a failure to look.
4. **Honest about trade offs, negative results, and boundaries.** State what the system does not do, where performance inverts, and which scale is out of scope. A reader trusts a paper that concedes a loss more than one that reports only wins.
5. **Technical marketing woven throughout.** Never confine persuasion to the top of a document. Put it in section transitions, architecture comparisons, and benchmark callouts, and make it argue through architectural contrast rather than adjectives.

### 6.2 Punctuation and Mechanical Rules

- **No em dashes.** Do not join words with `---` in LaTeX or an em dash in prose. Split the sentence, use a colon, use parentheses, or use a contrastive connective. The construction reads as machine written.
- **No coined or stacked compound modifiers.** Ban 3+ word coined modifier piles (`snapshot-atomic-sidecar-lifecycle`, `retrieve-and-rerank`) by restructuring the clause cleanly. Keep standard two-word pre-nominal English compounds hyphenated (`single-process`, `two-stage`, `in-process`, `out-of-core`, `high-dimensional`, `read-only`, `multi-hop`) alongside numeric and named compounds (`32-KB`, `128-D`, `512-MiB`, `Walsh-Hadamard`, `Johnson-Lindenstrauss`, `deletion-vector-v1`, `--strict-hardware`), since stripping every standard compound hyphen creates ungrammatical noun stacks flagged by AI detectors.
- **No tilde approximations.** Do not write `~GB`, `~1.3 MB`, or `$\sim 40$`. Print the figure the harness produced, state the bound, or describe the order of magnitude in words. The LaTeX tie in `512~MiB` is spacing and stays.
- **Define every acronym at first use.** Expand it in the abstract and again in the body before the abbreviation appears: Fast Walsh-Hadamard Transform (FWHT), maximum inner product search (MIPS), 8 bit scalar quantization (SQ8), Hierarchical Navigable Small World (HNSW), Product Quantization (PQ). A reader who meets `FWHT` cold stops reading.
- **One name per concept.** Do not alternate between `TQ8` and `BQ8` for the same quantizer, or between `OOM` and `out of memory` inside one section.
- **Active voice, finding first.** `We ingest the corpus and partition chunks by section boundaries`, not `The corpus is ingested and chunks are partitioned`. State the result, then the mechanism or measurement that supports it.
- **Avoid statistical AI detection patterns (burstiness, repetition, and template openers).** Never compress whole paragraphs into uniform 35–65 word sentences with trailing participial clauses or nested parentheticals: pair short (<12 word) declarative claims with 15–25 word mechanism sentences. Never copy quantitative result strings verbatim across sections (reframe raw byte drops, ratios, and latencies cleanly per section). Avoid formulaic contrast openers (`"Because the current..."`, `"Unlike standalone..."`) and repetitive `Bold Noun: Verb Metric` bullet templates; open directly with the system mechanism or concrete bottleneck.

### 6.3 Forbidden Vocabulary and Replacements

| Avoid | Use |
|---|---|
| "seamless", "effortless", "magical" | Zero copy Arrow record batching; `pip install benodb` with no external service |
| "blazing fast", "revolutionary", "game changing" | Sub millisecond retrieval; AVX2 SIMD distance kernels at 1,700 QPS on eight cores |
| "massive I/O reduction" | 32 KB Parquet pages with Arrow `RowSelection` cutting rerank I/O from 512 MB to 1.3 MB |
| "next generation database" | Vector and graph engine over Apache Iceberg Puffin sidecars |
| "best in class vector search" | HNSW with BenoQuant TQ8 isotropic scalar quantization |
| "massive cost savings" | Eliminates the three system tax and the multi hop network round trips |

### 6.4 Scope Discipline for Release Text

State what a release does and does not contain before describing what it improves. Name the boundary explicitly, for example that the engine is single node with no distributed consensus, no cross-table multi statement transactions, and no automated failover, and that 100M vectors is the empirical single node boundary at a 4.8 times working set to RAM ratio. A preview note that hides its own scope is worse than no note.

## 7. Upstream Engagement Policy (Public Posting)

Rules for any public posting outside BenoLabs-owned repositories (GitHub issues, comments, pull requests, mailing lists, forums):

1. **Explicit approval per post.** Agents must never post to a repository, issue, or mailing list outside BenoLabs-owned properties without the user's explicit approval of that specific post. Draft the text, present it, and wait. A general instruction to "read the issues" or "track upstream" is not posting approval.
2. **The human owns the words.** Agent-drafted text must be reviewed and edited by the user before it is posted. Never post raw agent output upstream. The account owner takes full responsibility for everything posted under their name; unreviewed AI-generated text reads as slop to maintainers and damages the project's standing.
3. **Authorial voice required.** All upstream comments are written in the authorial voice defined in this repository's steering documents (empirical, systems-first, finding first, exact numbers and conditions, no marketing framing, no invented labels, no rhetorical scaffolding). An upstream comment that could not appear verbatim in a BenoDB paper or article is not ready to post.
4. **First-hand and short.** Upstream comments state measured behavior from our own implementation and stay short. No speculation about maintainer intent, no hedging stacks, no filler.
5. **Right venue.** Design and policy discussion belongs on the project's dev mailing list (archived and searchable). GitHub comments are for concrete, reproducible facts. Check whether a project has a published AI or contribution policy before engaging; if none is published, assume the conservative norm above.
6. **Passive visibility is the default.** Track upstream work through issues in our own repositories. Any `org/repo#N` reference or plain URL to an upstream issue in an issue body creates a passive "mentioned this issue" event on the upstream timeline automatically; editing the source text later does not remove the event, only deleting the source issue does. Do not farm mentions with repeated posts; one tracking issue per upstream item.
7. **Mistake protocol.** If an unapproved post goes out, delete it immediately, verify deletion (re-fetch returns 404), and report. Do not replace it with an apology post unless the user asks; clean removal is the remediation.
