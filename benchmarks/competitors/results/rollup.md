# Benchmark rollup (2026-12-28T22:21:31-05:00)

Hardware profile: cpus=8 mem=16g — see hardware_profile.txt

| Engine | Device | Dataset | Recall@k | QPS | p50 (ms) | p99 (ms) | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|---|
| benodb | cpu | fashion-mnist-784-euclidean | 0.9976 | 1357.7 | 0.725 | 0.991 | 2.919 | 194.96 |
| benodb | cpu | gist-960-euclidean | 0.9776 | 1035.8 | 0.969 | 1.182 | 3.272 | 237.25 |
| benodb | cpu | glove-100-angular | 0.9916 | 1758.5 | 0.564 | 0.671 | 1.585 | 30.51 |
| benodb | cpu | glove-200-angular | 0.9592 | 1606.4 | 0.621 | 0.795 | 5.545 | 54.56 |
| benodb | cpu | lastfm-64-dot | 0.9918 | 2131.5 | 0.464 | 0.573 | 4.339 | 22.08 |
| benodb | cpu | mnist-784-euclidean | 0.9892 | 1241.6 | 0.806 | 1.031 | 2.791 | 194.93 |
| benodb | cpu | nytimes-256-angular | 0.9962 | 1186.8 | 0.839 | 0.983 | 1.872 | 68.03 |
| benodb | cpu | sift-128-euclidean | 0.997 | 2025.6 | 0.49 | 0.56 | 1.037 | 37.24 |
| benodb_sq | cpu | fashion-mnist-784-euclidean | 0.9974 | 1863.8 | 0.532 | 0.608 | 4.638 | 147.93 |
| benodb_sq | cpu | gist-960-euclidean | 0.968 | 1790.9 | 0.555 | 0.661 | 6.048 | 179.67 |
| benodb_sq | cpu | glove-100-angular | 0.9796 | 2193.8 | 0.454 | 0.538 | 1.696 | 24.51 |
| benodb_sq | cpu | glove-200-angular | 0.9528 | 2180.8 | 0.454 | 0.551 | 11.102 | 42.56 |
| benodb_sq | cpu | lastfm-64-dot | 0.9832 | 2484.1 | 0.399 | 0.471 | 4.992 | 18.18 |
| benodb_sq | cpu | mnist-784-euclidean | 0.9894 | 1659.5 | 0.594 | 0.704 | 4.688 | 147.9 |
| benodb_sq | cpu | nytimes-256-angular | 0.9892 | 1701.0 | 0.586 | 0.667 | 2.844 | 52.68 |
| benodb_sq | cpu | sift-128-euclidean | 0.9906 | 2260.5 | 0.439 | 0.497 | 1.293 | 29.56 |
| benodb_tq4 | cpu | fashion-mnist-784-euclidean | 0.8902 | 1326.2 | 0.749 | 0.914 | 2.832 | 140.12 |
| benodb_tq4 | cpu | gist-960-euclidean | 0.8322 | 1247.9 | 0.797 | 0.976 | 4.207 | 170.09 |
| benodb_tq4 | cpu | glove-100-angular | 0.8702 | 1969.7 | 0.503 | 0.607 | 1.319 | 23.59 |
| benodb_tq4 | cpu | glove-200-angular | 0.8642 | 1835.1 | 0.541 | 0.675 | 5.443 | 40.6 |
| benodb_tq4 | cpu | lastfm-64-dot | 0.716 | 2348.3 | 0.424 | 0.534 | 2.306 | 17.64 |
| benodb_tq4 | cpu | mnist-784-euclidean | 0.9002 | 1182.0 | 0.837 | 1.018 | 3.04 | 140.09 |
| benodb_tq4 | cpu | nytimes-256-angular | 0.9114 | 1341.5 | 0.735 | 0.899 | 1.958 | 50.15 |
| benodb_tq4 | cpu | sift-128-euclidean | 0.855 | 1938.6 | 0.514 | 0.573 | 1.044 | 28.32 |
| benodb_tq8 | cpu | fashion-mnist-784-euclidean | 0.9852 | 1915.9 | 0.511 | 0.618 | 2.439 | 147.92 |
| benodb_tq8 | cpu | gist-960-euclidean | 0.9352 | 1729.0 | 0.573 | 0.674 | 3.171 | 179.65 |
| benodb_tq8 | cpu | glove-100-angular | 0.9774 | 2176.2 | 0.457 | 0.529 | 1.296 | 24.59 |
| benodb_tq8 | cpu | glove-200-angular | 0.9516 | 2209.0 | 0.448 | 0.551 | 3.77 | 42.56 |
| benodb_tq8 | cpu | lastfm-64-dot | 0.9208 | 2338.1 | 0.417 | 0.513 | 3.539 | 18.32 |
| benodb_tq8 | cpu | mnist-784-euclidean | 0.9766 | 1806.2 | 0.55 | 0.617 | 2.606 | 147.89 |
| benodb_tq8 | cpu | nytimes-256-angular | 0.9866 | 1702.9 | 0.578 | 0.666 | 1.341 | 52.67 |
| benodb_tq8 | cpu | sift-128-euclidean | 0.9814 | 2049.5 | 0.458 | 0.84 | 0.932 | 29.56 |
