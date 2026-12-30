# Competitor: qdrant_sq / vector_ann

| Metric | Value |
|---|---|
| engine | qdrant_sq |
| index_type | hnsw_sq |
| index_precision | sq |
| dataset | nytimes-256-angular |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 256 |
| index | m=16, ef_construction=200, ef_search=200, metric=cosine, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 1.516 |
| index_mb | 5.12 |
| recall_at_k | 0.9988 |
| pure_index_qps | 881.3 |
| refine_factor | 1 |
| pure_p50_ms | 1.117 |
| pure_p99_ms | 1.482 |
| full_row_qps | 626.9 |
| full_p50_ms | 1.604 |
| full_p99_ms | 1.921 |
| qps | 626.9 |
| p50_ms | 1.604 |
| p99_ms | 1.921 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
