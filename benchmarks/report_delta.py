#!/usr/bin/env python3
"""Delta between two `benchmarks/results/BENCHMARK_REPORT.md` generations.

Parses the markdown tables of a baseline report and a new report, matches rows
by `(section, row label)` and columns by header name, and reports the measured
change per metric. This is what a release announcement should quote instead of
a human reading two 900-line reports side by side.

Usage (baseline straight out of git, so no copy of the old report is needed):

    python3 benchmarks/report_delta.py \
        --baseline git:v0.19.1:benchmarks/results/BENCHMARK_REPORT.md \
        --new benchmarks/results/BENCHMARK_REPORT.md \
        --out benchmarks/results/BENCHMARK_DELTA_v0.19.1_to_v0.21.0.md \
        --json benchmarks/results/BENCHMARK_DELTA_v0.19.1_to_v0.21.0.json

Conventions:
- `--baseline` accepts a path or `git:<rev>:<path>` (read through `git show`).
- Direction is inferred from the column name: `Recall*`/`QPS`/`throughput`
  improve upward; `ms`, `Build`, `(s)`, `MB`, `GB` improve downward. Unknown
  columns are reported as a change without a verdict.
- Rows are keyed by the label cells before the first purely numeric cell, so
  `| **benodb** | **tq8** | 0.99 | 490.0 | ...` keys on `benodb | tq8`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

SEPARATOR_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
NUM_RE = re.compile(r"^-?[\d,]+(?:\.\d+)?$")
HEADING_RE = re.compile(r"^(#{2,4})\s+(.*)$")

LOWER_IS_BETTER = ("ms", "build", "(s)", "mb", "gb", "bytes", "latency", "size", "time")
HIGHER_IS_BETTER = ("recall", "qps", "throughput", "r@", "hits", "queries/s")
# Column-name tokens that mark the start of the measured values (as opposed to
# row labels and config columns such as `ef_search`, `n_probe`, `rf`).
METRIC_TOKENS = LOWER_IS_BETTER + HIGHER_IS_BETTER + ("p50", "p99", "gib", "mib")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_report(spec: str) -> str:
    """Read a report from a path or from `git:<rev>:<path>`."""
    if spec.startswith("git:"):
        parts = spec.split(":", 2)
        if len(parts) != 3:
            raise SystemExit(f"bad git spec {spec!r}; expected git:<rev>:<path>")
        _, rev, path = parts
        out = subprocess.run(
            ["git", "show", f"{rev}:{path}"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode != 0:
            raise SystemExit(f"git show {rev}:{path} failed: {out.stderr.strip()}")
        return out.stdout
    with open(spec, encoding="utf-8") as fh:
        return fh.read()


def norm(cell: str) -> str:
    """Strip markdown emphasis/quotes so cell keys are stable across renders."""
    return cell.replace("**", "").replace("`", "").strip()


def parse_number(cell: str) -> float | None:
    text = norm(cell).replace(",", "").replace("%", "").strip()
    if NUM_RE.match(text):
        try:
            return float(text)
        except ValueError:
            return None
    return None


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_report(text: str) -> list[dict]:
    """Return [{section, headers, rows}], one entry per markdown table."""
    tables: list[dict] = []
    headings: list[tuple[int, str]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            headings = [(lvl, title) for lvl, title in headings if lvl < level]
            headings.append((level, m.group(2).strip()))
            i += 1
            continue
        if line.lstrip().startswith("|") and i + 1 < len(lines) and SEPARATOR_RE.match(lines[i + 1]):
            headers = [norm(c) for c in split_row(line)]
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append([norm(c) for c in split_row(lines[j])])
                j += 1
            tables.append(
                {
                    "section": " > ".join(title for _, title in headings),
                    "headers": headers,
                    "rows": rows,
                }
            )
            i = j
            continue
        i += 1
    return tables


def row_key(row: list[str], headers: list[str]) -> str:
    """Everything before the first metric column: label cells plus config columns.

    `| BenoQuant TQ4 | 64 | 8 | 4 | 0.856 | ... |` keys on
    `BenoQuant TQ4 | 64 | 8 | 4`, which is what makes rows with the same
    quantizer and different `ef_search`/`n_probe`/`rf` distinct.
    """
    stop = len(row)
    for idx, header in enumerate(headers[: len(row)]):
        hl = header.lower()
        if any(tok in hl for tok in METRIC_TOKENS):
            stop = idx
            break
    cells = row[:stop] or row[:1]
    return " | ".join(cells)


def direction(column: str) -> int:
    """+1 higher-is-better, -1 lower-is-better, 0 unknown."""
    col = column.lower()
    if any(tok in col for tok in LOWER_IS_BETTER):
        return -1
    if any(tok in col for tok in HIGHER_IS_BETTER):
        return 1
    return 0


def report_meta(text: str) -> dict:
    meta = {}
    for key in ("Generated At", "Engine version", "Updated At", "Platform"):
        m = re.search(rf"\*\*{re.escape(key)}\*\*:\s*(.+)", text)
        if m:
            meta[key] = m.group(1).strip()
    return meta


def compare(old_text: str, new_text: str) -> tuple[list[dict], list[str]]:
    old_tables = parse_report(old_text)
    new_tables = parse_report(new_text)

    deltas: list[dict] = []
    # Pair tables strictly: same section + identical header tuple, in order.
    # Matching by "best header overlap" alone cross-matched sibling tables in
    # the same section, which produced phantom deltas on a self-comparison.
    pool: dict[tuple, list[dict]] = {}
    for t in new_tables:
        pool.setdefault((t["section"], tuple(t["headers"])), []).append(t)

    unmatched: list[str] = []
    for old in old_tables:
        key = (old["section"], tuple(old["headers"]))
        bucket = pool.get(key) or []
        if not bucket:
            unmatched.append(old["section"])
            continue
        best = bucket.pop(0)
        shared = [h for h in old["headers"] if h in best["headers"]]
        if len(shared) < 2:
            continue
        new_rows: dict[str, list[list[str]]] = {}
        for r in best["rows"]:
            new_rows.setdefault(row_key(r, best["headers"]), []).append(r)
        old_cols = {h: idx for idx, h in enumerate(old["headers"])}
        new_cols = {h: idx for idx, h in enumerate(best["headers"])}
        for row in old["rows"]:
            key = row_key(row, old["headers"])
            bucket = new_rows.get(key)
            if not bucket:
                continue
            new_row = bucket.pop(0)
            for h in shared:
                oi, ni = old_cols[h], new_cols[h]
                if oi >= len(row) or ni >= len(new_row):
                    continue
                before = parse_number(row[oi])
                after = parse_number(new_row[ni])
                if before is None or after is None:
                    continue
                diff = after - before
                pct = (diff / before * 100.0) if before else None
                d = direction(h)
                verdict = "flat"
                if pct is not None:
                    if abs(pct) < 1.0:
                        verdict = "flat"
                    elif d == 0:
                        verdict = "changed"
                    elif (d > 0 and diff > 0) or (d < 0 and diff < 0):
                        verdict = "improved"
                    else:
                        verdict = "regressed"
                deltas.append(
                    {
                        "section": old["section"],
                        "row": key,
                        "metric": h,
                        "old": before,
                        "new": after,
                        "diff": diff,
                        "pct": pct,
                        "direction": "higher" if d > 0 else "lower" if d < 0 else "unknown",
                        "verdict": verdict,
                    }
                )
    return deltas, unmatched


def fmt(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def render(
    deltas: list[dict],
    unmatched: list[str],
    old_meta: dict,
    new_meta: dict,
    baseline: str,
    threshold: float,
) -> str:
    lines: list[str] = []
    lines.append("# Benchmark delta")
    lines.append("")
    lines.append(f"- Baseline: {baseline}")
    lines.append(
        f"- Baseline engine: {old_meta.get('Engine version', '?')} "
        f"(generated {old_meta.get('Generated At', '?')})"
    )
    lines.append(
        f"- New engine: {new_meta.get('Engine version', '?')} "
        f"(generated {new_meta.get('Generated At', '?')})"
    )
    lines.append(f"- Matched metric cells: {len(deltas)}")
    if unmatched:
        uniq = sorted(set(unmatched))
        lines.append(
            f"- Baseline tables with no matching table in the new report: {len(unmatched)} "
            f"({'; '.join(uniq[:6])}{' …' if len(uniq) > 6 else ''})"
        )
    lines.append("")

    def table(title: str, rows: list[dict]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        if not rows:
            lines.append("_none_")
            lines.append("")
            return
        lines.append("| Section | Row | Metric | Baseline | New | Change | % |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for r in rows:
            pct = "n/a" if r["pct"] is None else f"{r['pct']:+.1f}%"
            lines.append(
                f"| {r['section']} | {r['row']} | {r['metric']} | "
                f"{fmt(r['old'])} | {fmt(r['new'])} | {r['diff']:+,.4f} | {pct} |"
            )
        lines.append("")

    benodb = [d for d in deltas if "benodb" in d["row"].lower()]
    improved = [
        d
        for d in deltas
        if d["verdict"] == "improved" and d["pct"] is not None and d["pct"] >= threshold
    ]
    benodb_improved = [
        d
        for d in benodb
        if d["verdict"] == "improved" and d["pct"] is not None and d["pct"] >= threshold
    ]
    regressed = [
        d
        for d in benodb
        if d["verdict"] == "regressed" and d["pct"] is not None and d["pct"] <= -threshold
    ]
    changed = [d for d in deltas if d["verdict"] == "changed" and (d["pct"] or 0) != 0]

    benodb_improved.sort(key=lambda d: -(d["pct"] or 0))
    improved.sort(key=lambda d: -(d["pct"] or 0))
    regressed.sort(key=lambda d: (d["pct"] or 0))

    table(f"BenoDB improvements (>= {threshold:.0f}%)", benodb_improved[:40])
    table(f"All improvements (>= {threshold:.0f}%)", improved[:40])
    table(f"BenoDB regressions (>= {threshold:.0f}%)", regressed[:40])
    table("Changed without a direction (no verdict)", changed[:40])

    lines.append("## Every matched metric")
    lines.append("")
    lines.append("| Section | Row | Metric | Baseline | New | Change | % | Verdict |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for r in deltas:
        pct = "n/a" if r["pct"] is None else f"{r['pct']:+.1f}%"
        lines.append(
            f"| {r['section']} | {r['row']} | {r['metric']} | "
            f"{fmt(r['old'])} | {fmt(r['new'])} | {r['diff']:+,.4f} | {pct} | {r['verdict']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--baseline", required=True, help="path or git:<rev>:<path>")
    ap.add_argument(
        "--new",
        default=os.path.join(REPO_ROOT, "benchmarks/results/BENCHMARK_REPORT.md"),
    )
    ap.add_argument("--out", help="write the markdown delta here")
    ap.add_argument("--json", help="write the machine-readable delta here")
    ap.add_argument("--threshold", type=float, default=5.0, help="min %% change for a callout")
    args = ap.parse_args()

    old_text = load_report(args.baseline)
    new_text = load_report(args.new)
    deltas, unmatched = compare(old_text, new_text)
    md = render(
        deltas, unmatched, report_meta(old_text), report_meta(new_text), args.baseline, args.threshold
    )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"wrote {args.out} ({len(deltas)} matched metrics)")
    else:
        try:
            sys.stdout.write(md)
        except BrokenPipeError:
            pass
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "baseline": args.baseline,
                    "baseline_meta": report_meta(old_text),
                    "new": args.new,
                    "new_meta": report_meta(new_text),
                    "deltas": deltas,
                },
                fh,
                indent=1,
            )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
