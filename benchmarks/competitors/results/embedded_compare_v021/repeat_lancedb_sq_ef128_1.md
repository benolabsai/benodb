# Competitor: lancedb_sq / vector_ann

| Metric | Value |
|---|---|
| engine | lancedb_sq |
| index_type | hnsw_sq |
| index_precision | sq |
| dataset | sift-128-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 1000000 |
| dim | 128 |
| index | m=16, ef_construction=200, ef_search=128, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 19.304 |
| index_mb | 827.24 |
| recall_at_k | 0.9708 |
| pure_index_qps | 913.6 |
| refine_factor | 1 |
| pure_p50_ms | 1.08 |
| pure_p99_ms | 1.428 |
| full_row_qps | 837.7 |
| full_p50_ms | 1.181 |
| full_p99_ms | 1.586 |
| qps | 837.7 |
| p50_ms | 1.181 |
| p99_ms | 1.586 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=32, ram_gb=121.4, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.43, python=3.14.4, containerized=False, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
