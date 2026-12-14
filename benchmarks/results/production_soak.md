# Pre-release soak report

| Field | Value |
|---|---|
| Started | 2026-12-13T23:16:10Z |
| Finished | 2026-12-13T23:18:37Z |
| Soak duration | 60s |
| Result | PASSED |

## Soak stats

```
[soak-stats] test=mixed_workload_soak writes=372 duration_s=60 rows=22000 peak_rss_mb=679
[soak-stats] test=maintenance_churn_soak rounds=53 duration_s=60 rows=1000 peak_rss_mb=678
[soak-stats] test=multi_writer_soak writers=8 ops=2227 duration_s=60 rows=44412 peak_rss_mb=989
```
