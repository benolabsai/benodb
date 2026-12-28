# Benchmark rollup (2026-12-28T11:55:22-05:00)

Hardware profile: cpus=8 mem=16g — see hardware_profile.txt

| Engine | Device | Dataset | Recall@k | QPS | p50 (ms) | p99 (ms) | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|---|
| benodb_tq4 | cpu | fashion-mnist-784-euclidean | 0.9968 | 1233.1 | 0.803 | 0.986 | 2.779 | 140.12 |
| benodb_tq4 | cpu | gist-960-euclidean | 0.976 | 1164.4 | 0.851 | 1.104 | 4.736 | 170.09 |
| benodb_tq4 | cpu | glove-100-angular | 0.9908 | 1876.6 | 0.531 | 0.614 | 1.385 | 23.59 |
| benodb_tq4 | cpu | glove-200-angular | 0.9586 | 1744.2 | 0.568 | 0.715 | 5.187 | 40.6 |
| benodb_tq4 | cpu | lastfm-64-dot | 0.9286 | 2268.4 | 0.437 | 0.518 | 2.433 | 17.64 |
| benodb_tq4 | cpu | mnist-784-euclidean | 0.9896 | 1082.9 | 0.917 | 1.119 | 2.933 | 140.09 |
| benodb_tq4 | cpu | nytimes-256-angular | 0.9958 | 1394.1 | 0.715 | 0.823 | 1.586 | 50.15 |
| benodb_tq4 | cpu | sift-128-euclidean | 0.9974 | 1820.1 | 0.546 | 0.638 | 1.021 | 28.32 |
| lancedb_sq | cpu | gist-960-euclidean | 0.9988 | 530.3 | 1.863 | 2.349 | 1.676 | 99.15 |
