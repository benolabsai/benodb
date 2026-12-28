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
| build_s | 3.302 |
| index_mb | 525.07 |
| recall_at_k | 0.6266 |
| pure_index_qps | 471.2 |
| refine_factor | 4 |
| pure_p50_ms | 2.111 |
| pure_p99_ms | 2.482 |
| full_row_qps | 463.8 |
| full_p50_ms | 2.134 |
| full_p99_ms | 3.242 |
| qps | 463.8 |
| p50_ms | 2.134 |
| p99_ms | 3.242 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=32, ram_gb=121.4, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.43, python=3.14.4, containerized=False, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
