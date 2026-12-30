---
name: Bug Report
about: Create a report to help us improve BenoDB (v0.21.0 Beta)
title: "[BUG] "
labels: ["bug", "triage"]
assignees: ''

---

### BenoDB Environment
- **BenoDB Version:** (e.g. `0.21.0` — check via `pip show benodb` or CLI)
- **Operating System:** (e.g. Ubuntu 24.04, macOS Sonoma 14.5 Apple Silicon, Windows WSL2)
- **Architecture & CPU features:** (e.g. `x86_64` AVX2/AVX-512, `aarch64` / Apple M-series)
- **Python / Tool Version:** (e.g. Python 3.11.8, Rust 1.100.1)
- **Installation Method:** (e.g. `pip install benodb`, Docker quickstart, source build)
- **Storage URI Scheme:** (e.g. `file://`, `s3://`, `gs://`, `az://`, symlinked path?)
- **Index Algorithm / `refine_factor`:** (e.g. `hnsw`, `hnsw_tq8`, `hnsw_tq4`, `hnsw_sq8`, `bm25`, `refine_factor=1|2|4`)
- **Relevant `BDB_*` Environment Variables:** (redact secrets!)

### Bug Category
- [ ] Installation / Wheel packaging failure
- [ ] Query correctness (unexpected query result)
- [ ] Crash / Panic / Segmentation fault
- [ ] Data integrity / Persistence issue
- [ ] Missing index fallback / Puffin recovery failure
- [ ] Performance anomaly

### Description of the Issue
A clear and concise description of what the bug is.

### Minimal Reproducible Example
Please provide a self-contained, minimal script or SQL snippet that reproduces the issue without requiring external credentials or proprietary data:

```python
import benodb as bdb

# Minimal reproduction script here
```

### Expected Behavior
A clear description of what you expected to happen.

### Actual Behavior / Output & Stack Trace
```text
Paste terminal output, error message, or panic trace here
```

### Additional Context
Any additional context (e.g., storage backend used: local filesystem, S3, MinIO; memory constraints).
