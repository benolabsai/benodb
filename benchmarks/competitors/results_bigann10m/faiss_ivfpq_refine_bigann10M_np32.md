# Competitor: faiss_ivfpq / vector_ann

| Metric | Value |
|---|---|
| engine | faiss_ivfpq |
| index_type | ivfpq |
| index_precision | pq |
| dataset | bigann-10M |
| workload | vector_ann |
| device | cpu |
| n | 10000000 |
| dim | 128 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=32, pq_m=16, pq_nbits=8, refine=True, mmap_invlists=False |
| queries | 10000 |
| k | 10 |
| build_s | 100.188 |
| index_mb | 240.66 |
| recall_at_k | 0.8555 |
| pure_index_qps | 380.2 |
| refine_factor | 1 |
| pure_p50_ms | 2.512 |
| pure_p99_ms | 4.314 |
| full_row_qps | 379.5 |
| full_p50_ms | 2.516 |
| full_p99_ms | 4.335 |
| qps | 379.5 |
| p50_ms | 2.516 |
| p99_ms | 4.335 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-43-generic-x86_64-with-glibc2.41, python=3.12.15, containerized=True, gpus=[] |
