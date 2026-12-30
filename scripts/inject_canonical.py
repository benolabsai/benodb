#!/usr/bin/env python3
"""Add a canonical URL to every built page.

The same HTML is served from https://www.benolabsai.com/docs/ (Beno Labs primary
domain) and mirrored on GitHub Pages. Setting the canonical link to
https://www.benolabsai.com/docs/ consolidates search equity on the single
canonical host.

The build materialises every guide twice — under the lower-case docname the
toctree references and under the original mixed-case filename the .md
cross-links resolve to — and both get built. The mixed-case copy is a
duplicate, so its canonical points at the lower-case page.
benolabs/website/urls.py applies the same rule (301) at serve time.
"""

import pathlib
import re
import sys

BASE = "https://www.benolabsai.com/docs/"
SKIP_PREFIXES = ("rust/", "_modules/")
# Content duplicates reachable under a second name: canonicalise onto the
# toctree docname.
ALIASES = {
    "guides/production_readiness_assessment.html": "guides/production_readiness.html",
}


def canonical_rel(rel: str) -> str:
    """Canonical docs-relative path (relative to BASE) for a built page."""
    rel = ALIASES.get(rel.lower(), rel.lower())
    if rel == "index.html":
        return ""
    return rel


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: inject_canonical.py <build-html-dir>")
        return 2
    out = pathlib.Path(sys.argv[1])
    if not out.is_dir():
        print(f"not a directory: {out}")
        return 2

    count = 0
    for page in out.rglob("*.html"):
        rel = page.relative_to(out).as_posix()
        if rel.startswith(SKIP_PREFIXES):
            continue
        href = BASE + canonical_rel(rel)
        tag = f'<link rel="canonical" href="{href}">'
        text = page.read_text(errors="ignore")
        if 'rel="canonical"' in text:
            updated = re.sub(
                r'<link\s+rel="canonical"[^>]*>',
                lambda m: tag,
                text,
                count=1,
                flags=re.I,
            )
        else:
            updated = re.sub(
                r"(<head[^>]*>)",
                lambda m: m.group(1) + "\n" + tag,
                text,
                count=1,
            )
        if updated != text:
            page.write_text(updated)
            count += 1
    print(f"canonical URL injected into {count} page(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
