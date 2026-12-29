# Benchmark rollup (2026-12-29T10:21:01-05:00)

Hardware profile: cpus=8 mem=16g — see hardware_profile.txt

| Engine | Device | Dataset | Recall@k | QPS | p50 (ms) | p99 (ms) | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|---|
| benodb_tq4 | cpu | fashion-mnist-784-euclidean | 0.9968 | 1216.3 | 0.812 | 1.062 | 2.028 | 77.27 |
| benodb_tq4 | cpu | gist-960-euclidean | 0.976 | 1097.9 | 0.902 | 1.155 | 2.373 | 93.18 |
| benodb_tq4 | cpu | glove-100-angular | 0.9908 | 1895.0 | 0.524 | 0.633 | 1.284 | 15.57 |
| benodb_tq4 | cpu | glove-200-angular | 0.9586 | 1740.7 | 0.57 | 0.73 | 4.971 | 24.57 |
| benodb_tq4 | cpu | lastfm-64-dot | 0.9286 | 2183.2 | 0.455 | 0.561 | 2.317 | 12.43 |
| benodb_tq4 | cpu | mnist-784-euclidean | 0.9896 | 1169.4 | 0.842 | 1.176 | 2.162 | 77.24 |
| benodb_tq4 | cpu | nytimes-256-angular | 0.9958 | 1395.8 | 0.713 | 0.842 | 1.495 | 29.62 |
| benodb_tq4 | cpu | sift-128-euclidean | 0.9974 | 1829.5 | 0.541 | 0.629 | 0.836 | 18.05 |
