# Competitor: lancedb / vector_ann

| Metric | Value |
|---|---|
| engine | lancedb |
| index_type | hnsw_flat |
| index_precision | f32 |
| dataset | glove-200-angular |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 200 |
| index | m=16, ef_construction=200, ef_search=200, metric=cosine, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 0.786 |
| index_mb | 35.25 |
| recall_at_k | 0.9438 |
| pure_index_qps | 873.9 |
| refine_factor | 1 |
| pure_p50_ms | 1.139 |
| pure_p99_ms | 1.373 |
| full_row_qps | 801.3 |
| full_p50_ms | 1.241 |
| full_p99_ms | 1.496 |
| qps | 801.3 |
| p50_ms | 1.241 |
| p99_ms | 1.496 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
