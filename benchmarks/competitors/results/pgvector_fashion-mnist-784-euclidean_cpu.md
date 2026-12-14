# Competitor: pgvector / vector_ann

| Metric | Value |
|---|---|
| engine | pgvector |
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
| build_s | 10.577 |
| index_mb | 166.35 |
| recall_at_k | 1.0 |
| pure_index_qps | 1002.0 |
| refine_factor | 1 |
| pure_p50_ms | 0.961 |
| pure_p99_ms | 1.503 |
| full_row_qps | 911.3 |
| full_p50_ms | 1.077 |
| full_p99_ms | 1.627 |
| qps | 911.3 |
| p50_ms | 1.077 |
| p99_ms | 1.627 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-44-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
