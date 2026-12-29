# Competitor: infino / vector_ann

| Metric | Value |
|---|---|
| engine | infino |
| index_type | hnsw |
| index_precision | ivf |
| dataset | sift-128-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 128 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 3.758 |
| index_mb | 19.2 |
| recall_at_k | 0.9842 |
| pure_index_qps | 1202.3 |
| refine_factor | 1 |
| pure_p50_ms | 0.781 |
| pure_p99_ms | 1.154 |
| full_row_qps | 1182.4 |
| full_p50_ms | 0.805 |
| full_p99_ms | 1.206 |
| qps | 1182.4 |
| p50_ms | 0.805 |
| p99_ms | 1.206 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
