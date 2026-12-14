# Competitor: hnswlib / vector_ann

| Metric | Value |
|---|---|
| engine | hnswlib |
| index_type | hnsw |
| index_precision | f32 |
| dataset | lastfm-64-dot |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 65 |
| index | m=16, ef_construction=200, ef_search=200, metric=inner_product, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 0.273 |
| index_mb | 8.17 |
| recall_at_k | 0.9908 |
| pure_index_qps | 21059.1 |
| refine_factor | 1 |
| pure_p50_ms | 0.048 |
| pure_p99_ms | 0.065 |
| full_row_qps | 12894.6 |
| full_p50_ms | 0.078 |
| full_p99_ms | 0.103 |
| qps | 12894.6 |
| p50_ms | 0.078 |
| p99_ms | 0.103 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-44-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
