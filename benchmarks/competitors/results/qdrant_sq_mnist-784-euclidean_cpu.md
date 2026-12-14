# Competitor: qdrant_sq / vector_ann

| Metric | Value |
|---|---|
| engine | qdrant_sq |
| index_type | hnsw_sq |
| index_precision | sq |
| dataset | mnist-784-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 784 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 2.871 |
| index_mb | 15.68 |
| recall_at_k | 0.9936 |
| pure_index_qps | 923.0 |
| refine_factor | 1 |
| pure_p50_ms | 1.064 |
| pure_p99_ms | 1.449 |
| full_row_qps | 682.8 |
| full_p50_ms | 1.45 |
| full_p99_ms | 1.764 |
| qps | 682.8 |
| p50_ms | 1.45 |
| p99_ms | 1.764 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-44-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
