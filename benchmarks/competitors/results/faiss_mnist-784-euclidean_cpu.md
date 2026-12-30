# Competitor: faiss / vector_ann

| Metric | Value |
|---|---|
| engine | faiss |
| index_type | flat |
| index_precision | f32 |
| dataset | mnist-784-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 784 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 0.833 |
| index_mb | 65.6 |
| recall_at_k | 0.9998 |
| pure_index_qps | 5419.4 |
| refine_factor | 1 |
| pure_p50_ms | 0.176 |
| pure_p99_ms | 0.31 |
| full_row_qps | 5275.4 |
| full_p50_ms | 0.175 |
| full_p99_ms | 0.323 |
| qps | 5275.4 |
| p50_ms | 0.175 |
| p99_ms | 0.323 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
