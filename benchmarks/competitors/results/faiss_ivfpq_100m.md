# Competitor: faiss_ivfpq / vector_ann

| Metric | Value |
|---|---|
| engine | faiss_ivfpq |
| index_type | ivfpq |
| index_precision | pq |
| dataset | bigann100m |
| workload | vector_ann |
| device | cpu |
| n | 100000000 |
| dim | 128 |
| index | m=16, ef_construction=200, ef_search=160, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=True, mmap_invlists=False |
| queries | 100 |
| k | 10 |
| build_s | 567.748 |
| index_mb | 2400.52 |
| recall_at_k | 0.759 |
| pure_index_qps | 92.7 |
| refine_factor | 1 |
| pure_p50_ms | 10.034 |
| pure_p99_ms | 20.503 |
| full_row_qps | 92.7 |
| full_p50_ms | 9.988 |
| full_p99_ms | 20.459 |
| qps | 92.7 |
| p50_ms | 9.988 |
| p99_ms | 20.459 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-43-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
