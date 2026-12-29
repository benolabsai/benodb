# Benchmark rollup (2026-12-29T09:43:23-05:00)

Hardware profile: cpus=8 mem=16g — see hardware_profile.txt

| Engine | Device | Dataset | Recall@k | QPS | p50 (ms) | p99 (ms) | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|---|
| benodb_sq | cpu | lastfm-64-dot | 0.9922 | 2206.0 | 0.44 | 0.629 | 5.202 | 12.97 |
| benodb_tq4 | cpu | fashion-mnist-784-euclidean | 0.9968 | 1151.6 | 0.86 | 1.104 | 2.28 | 77.27 |
| benodb_tq4 | cpu | gist-960-euclidean | 0.976 | 1059.3 | 0.933 | 1.185 | 2.826 | 93.18 |
| benodb_tq4 | cpu | glove-100-angular | 0.9908 | 1812.4 | 0.536 | 0.693 | 1.165 | 15.57 |
| benodb_tq4 | cpu | glove-200-angular | 0.9586 | 1680.1 | 0.577 | 0.806 | 5.553 | 24.57 |
| benodb_tq4 | cpu | lastfm-64-dot | 0.9286 | 2172.1 | 0.455 | 0.571 | 2.319 | 12.43 |
| benodb_tq4 | cpu | mnist-784-euclidean | 0.9896 | 1113.8 | 0.867 | 1.874 | 2.232 | 77.24 |
| benodb_tq4 | cpu | nytimes-256-angular | 0.9958 | 1313.9 | 0.752 | 0.895 | 1.58 | 29.62 |
| benodb_tq4 | cpu | sift-128-euclidean | 0.9974 | 1838.1 | 0.535 | 0.659 | 0.839 | 18.05 |
