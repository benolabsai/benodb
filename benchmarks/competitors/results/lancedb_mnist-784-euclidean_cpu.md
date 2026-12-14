# Competitor: lancedb / vector_ann

| Metric | Value |
|---|---|
| engine | lancedb |
| index_type | hnsw_flat |
| index_precision | f32 |
| dataset | mnist-784-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 784 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 1.482 |
| index_mb | 128.83 |
| recall_at_k | 0.9998 |
| pure_index_qps | 701.5 |
| refine_factor | 1 |
| pure_p50_ms | 1.414 |
| pure_p99_ms | 1.897 |
| full_row_qps | 603.5 |
| full_p50_ms | 1.634 |
| full_p99_ms | 2.137 |
| qps | 603.5 |
| p50_ms | 1.634 |
| p99_ms | 2.137 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-44-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
