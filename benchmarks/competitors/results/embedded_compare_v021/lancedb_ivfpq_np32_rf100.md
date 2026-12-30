# Competitor: lancedb_ivfpq / vector_ann

| Metric | Value |
|---|---|
| engine | lancedb_ivfpq |
| index_type | ivf_pq |
| index_precision | pq |
| dataset | sift-128-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 1000000 |
| dim | 128 |
| index | m=16, ef_construction=200, ef_search=320, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 3.427 |
| index_mb | 525.06 |
| recall_at_k | 0.9866 |
| pure_index_qps | 143.8 |
| refine_factor | 100 |
| pure_p50_ms | 6.992 |
| pure_p99_ms | 7.902 |
| full_row_qps | 143.0 |
| full_p50_ms | 7.039 |
| full_p99_ms | 7.708 |
| qps | 143.0 |
| p50_ms | 7.039 |
| p99_ms | 7.708 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=32, ram_gb=121.4, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.43, python=3.14.4, containerized=False, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
