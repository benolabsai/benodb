# Benchmark rollup (2026-12-13T19:07:43-05:00)

Hardware profile: cpus=8 mem=16g — see hardware_profile.txt

| Engine | Device | Dataset | Recall@k | QPS | p50 (ms) | p99 (ms) | Build (s) | Index (MB) |
|---|---|---|---|---|---|---|---|---|
| benodb | cpu | gist-960-euclidean | 0.9776 | 791.3 | 1.225 | 2.121 | 4.673 | 237.25 |
| benodb | cuda | gist-960-euclidean | 0.9776 | 777.0 | 1.276 | 1.651 | 3.977 | 237.25 |
| benodb_sq | cpu | gist-960-euclidean | 0.968 | 1613.1 | 0.598 | 0.996 | 7.674 | 179.67 |
| benodb_tq4 | cpu | gist-960-euclidean | 0.8322 | 1171.3 | 0.846 | 1.075 | 5.833 | 170.09 |
| benodb_tq8 | cpu | gist-960-euclidean | 0.9352 | 1920.9 | 0.516 | 0.646 | 4.983 | 179.65 |
| benodb_tq8 | cuda | gist-960-euclidean | 0.9352 | 1936.0 | 0.504 | 0.653 | 3.469 | 179.65 |
| faiss | cpu | gist-960-euclidean | 0.9916 | 3283.8 | 0.293 | 0.64 | 1.142 | 79.68 |
| faiss_sq | cpu | gist-960-euclidean | 0.9812 | 3993.5 | 0.259 | 0.324 | 0.878 | 22.09 |
| hnswlib | cpu | gist-960-euclidean | 0.9912 | 2780.9 | 0.36 | 0.542 | 2.794 | 79.77 |
| lancedb | cpu | gist-960-euclidean | 0.998 | 571.2 | 1.747 | 2.268 | 2.588 | 156.75 |
| lancedb_sq | cpu | gist-960-euclidean | 0.965 | 735.3 | 1.341 | 1.687 | 1.2 | 99.15 |
| milvus | cpu | gist-960-euclidean | 0.9944 | 558.8 | 1.786 | 2.244 | 11.367 | 76.8 |
| milvus_hnsw_sq | cpu | gist-960-euclidean | 0.9838 | 570.8 | 1.735 | 2.248 | 10.991 | 76.8 |
| opensearch | cpu | gist-960-euclidean | 0.9936 | 222.0 | 4.494 | 6.243 | 18.521 | 352.86 |
| pgvector | cpu | gist-960-euclidean | 0.9988 | 387.3 | 2.594 | 3.529 | 22.762 | 247.28 |
| qdrant | cpu | gist-960-euclidean | 0.9988 | 595.8 | 1.686 | 2.051 | 4.357 | 76.8 |
| qdrant_sq | cpu | gist-960-euclidean | 0.9534 | 761.2 | 1.299 | 1.596 | 4.574 | 19.2 |
| weaviate | cpu | gist-960-euclidean | 0.9912 | 677.3 | 1.457 | 2.13 | 6.075 | 76.8 |
| weaviate_sq | cpu | gist-960-euclidean | 0.9912 | 697.4 | 1.431 | 2.001 | 6.075 | 19.2 |
