# Competitor: infino / vector_ann

| Metric | Value |
|---|---|
| engine | infino |
| index_type | hnsw |
| index_precision | ivf |
| dataset | glove-100-angular |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 100 |
| index | m=16, ef_construction=200, ef_search=200, metric=cosine, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 3.699 |
| index_mb | 15.81 |
| recall_at_k | 0.9832 |
| pure_index_qps | 313.5 |
| refine_factor | 1 |
| pure_p50_ms | 2.564 |
| pure_p99_ms | 22.913 |
| full_row_qps | 310.0 |
| full_p50_ms | 2.564 |
| full_p99_ms | 24.078 |
| qps | 310.0 |
| p50_ms | 2.564 |
| p99_ms | 24.078 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
