# Competitor: qdrant_sq / vector_ann

| Metric | Value |
|---|---|
| engine | qdrant_sq |
| index_type | hnsw_sq |
| index_precision | sq |
| dataset | gist-960-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 960 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 5.084 |
| index_mb | 19.2 |
| recall_at_k | 0.9548 |
| pure_index_qps | 783.2 |
| refine_factor | 1 |
| pure_p50_ms | 1.26 |
| pure_p99_ms | 1.652 |
| full_row_qps | 466.1 |
| full_p50_ms | 2.122 |
| full_p99_ms | 2.586 |
| qps | 466.1 |
| p50_ms | 2.122 |
| p99_ms | 2.586 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
