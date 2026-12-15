# Competitor: duckdb_vss / vector_ann

| Metric | Value |
|---|---|
| engine | duckdb_vss |
| index_type | hnsw |
| index_precision | f32 |
| dataset | fashion-mnist-784-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 784 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 2.906 |
| index_mb | 65.22 |
| recall_at_k | 0.997 |
| pure_index_qps | 433.8 |
| refine_factor | 1 |
| pure_p50_ms | 2.288 |
| pure_p99_ms | 3.07 |
| full_row_qps | 338.7 |
| full_p50_ms | 2.966 |
| full_p99_ms | 3.797 |
| qps | 338.7 |
| p50_ms | 2.966 |
| p99_ms | 3.797 |
| index_family | hnsw |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-44-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
