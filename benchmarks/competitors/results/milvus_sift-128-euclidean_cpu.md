# Competitor: milvus / vector_ann

| Metric | Value |
|---|---|
| engine | milvus |
| index_type | hnsw |
| index_precision | f32 |
| dataset | sift-128-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 128 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 8.115 |
| index_mb | 10.24 |
| recall_at_k | 1.0 |
| pure_index_qps | 676.8 |
| refine_factor | 1 |
| pure_p50_ms | 1.45 |
| pure_p99_ms | 1.839 |
| full_row_qps | 539.9 |
| full_p50_ms | 1.834 |
| full_p99_ms | 2.299 |
| qps | 539.9 |
| p50_ms | 1.834 |
| p99_ms | 2.299 |
| index_family | HNSW |
| index_quantization | f32 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-44-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
