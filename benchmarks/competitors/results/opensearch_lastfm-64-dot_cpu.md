# Competitor: opensearch / vector_ann

| Metric | Value |
|---|---|
| engine | opensearch |
| index_type | hnsw |
| index_precision | f32 |
| dataset | lastfm-64-dot |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 65 |
| index | m=16, ef_construction=200, ef_search=200, metric=inner_product, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 3.898 |
| index_mb | 32.26 |
| recall_at_k | 0.9722 |
| pure_index_qps | 748.8 |
| refine_factor | 1 |
| pure_p50_ms | 1.284 |
| pure_p99_ms | 2.057 |
| full_row_qps | 639.7 |
| full_p50_ms | 1.504 |
| full_p99_ms | 2.286 |
| qps | 639.7 |
| p50_ms | 1.504 |
| p99_ms | 2.286 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
