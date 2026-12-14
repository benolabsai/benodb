# Competitor: milvus_hnsw_sq / vector_ann

| Metric | Value |
|---|---|
| engine | milvus_hnsw_sq |
| index_type | hnsw_sq |
| index_precision | sq |
| dataset | lastfm-64-dot |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 65 |
| index | m=16, ef_construction=200, ef_search=200, metric=inner_product, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 8.755 |
| index_mb | 5.2 |
| recall_at_k | 0.9856 |
| pure_index_qps | 706.9 |
| refine_factor | 1 |
| pure_p50_ms | 1.391 |
| pure_p99_ms | 1.76 |
| full_row_qps | 574.7 |
| full_p50_ms | 1.713 |
| full_p99_ms | 2.302 |
| qps | 574.7 |
| p50_ms | 1.713 |
| p99_ms | 2.302 |
| index_family | HNSW |
| index_quantization | SQ8 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-44-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
