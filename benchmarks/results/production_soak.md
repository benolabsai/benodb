# Pre-release soak report

| Field | Value |
|---|---|
| Started | 2026-12-28T16:35:46Z |
| Finished | 2026-12-28T16:40:12Z |
| Soak duration | 60s |
| Result | PASSED |

## Soak stats

```
[soak-stats] test=maintenance_churn_soak rounds=53 duration_s=60 rows=1000 peak_rss_mb=685
[soak-stats] test=mixed_workload_soak writes=366 duration_s=60 rows=16000 peak_rss_mb=678
[soak-stats] test=multi_writer_soak writers=8 ops=2223 duration_s=60 rows=96264 peak_rss_mb=1020
```
