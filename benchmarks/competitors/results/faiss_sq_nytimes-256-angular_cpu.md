# Competitor: faiss_sq / vector_ann

| Metric | Value |
|---|---|
| engine | faiss_sq |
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
| build_s | 0.681 |
| index_mb | 8.01 |
| recall_at_k | 0.925 |
| pure_index_qps | 6286.1 |
| refine_factor | 1 |
| pure_p50_ms | 0.159 |
| pure_p99_ms | 0.186 |
| full_row_qps | 6150.3 |
| full_p50_ms | 0.164 |
| full_p99_ms | 0.196 |
| qps | 6150.3 |
| p50_ms | 0.164 |
| p99_ms | 0.196 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
