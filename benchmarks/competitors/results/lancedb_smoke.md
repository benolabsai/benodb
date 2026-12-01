# Competitor: lancedb / vector_ann

| Metric | Value |
|---|---|
| engine | lancedb |
| index_type | hnsw_flat |
| index_precision | f32 |
| dataset | bigann10m |
| workload | vector_ann |
| device | cpu |
| n | 2000 |
| dim | 128 |
| index | m=16, ef_construction=100, ef_search=64, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 20 |
| k | 10 |
| build_s | 0.133 |
| index_mb | 2.37 |
| recall_at_k | 1.0 |
| pure_index_qps | 408.6 |
| refine_factor | 1 |
| pure_p50_ms | 2.432 |
| pure_p99_ms | 2.835 |
| full_row_qps | 402.4 |
| full_p50_ms | 2.479 |
| full_p99_ms | 2.777 |
| qps | 402.4 |
| p50_ms | 2.479 |
| p99_ms | 2.777 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-43-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
