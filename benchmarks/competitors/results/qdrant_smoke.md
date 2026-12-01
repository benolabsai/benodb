# Competitor: qdrant / vector_ann

| Metric | Value |
|---|---|
| engine | qdrant |
| index_type | flat |
| index_precision | f32 |
| dataset | bigann10m |
| workload | vector_ann |
| device | cpu |
| n | 5000 |
| dim | 128 |
| index | m=16, ef_construction=200, ef_search=64, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 20 |
| k | 10 |
| build_s | 0.753 |
| index_mb | 2.56 |
| recall_at_k | 1.0 |
| pure_index_qps | 485.2 |
| refine_factor | 1 |
| pure_p50_ms | 1.933 |
| pure_p99_ms | 2.816 |
| full_row_qps | 456.5 |
| full_p50_ms | 2.113 |
| full_p99_ms | 2.788 |
| qps | 456.5 |
| p50_ms | 2.113 |
| p99_ms | 2.788 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=4.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-43-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
