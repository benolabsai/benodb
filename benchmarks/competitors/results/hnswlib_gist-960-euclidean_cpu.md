# Competitor: hnswlib / vector_ann

| Metric | Value |
|---|---|
| engine | hnswlib |
| index_type | hnsw |
| index_precision | f32 |
| dataset | gist-960-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 960 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 2.738 |
| index_mb | 79.77 |
| recall_at_k | 0.9914 |
| pure_index_qps | 2833.0 |
| refine_factor | 1 |
| pure_p50_ms | 0.349 |
| pure_p99_ms | 0.546 |
| full_row_qps | 1513.2 |
| full_p50_ms | 0.659 |
| full_p99_ms | 0.883 |
| qps | 1513.2 |
| p50_ms | 0.659 |
| p99_ms | 0.883 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
