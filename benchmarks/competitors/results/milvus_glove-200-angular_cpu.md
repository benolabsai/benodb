# Competitor: milvus / vector_ann

| Metric | Value |
|---|---|
| engine | milvus |
| index_type | hnsw |
| index_precision | f32 |
| dataset | glove-200-angular |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 200 |
| index | m=16, ef_construction=200, ef_search=200, metric=cosine, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 10.266 |
| index_mb | 16.0 |
| recall_at_k | 0.9584 |
| pure_index_qps | 622.2 |
| refine_factor | 1 |
| pure_p50_ms | 1.583 |
| pure_p99_ms | 1.888 |
| full_row_qps | 503.2 |
| full_p50_ms | 1.965 |
| full_p99_ms | 2.402 |
| qps | 503.2 |
| p50_ms | 1.965 |
| p99_ms | 2.402 |
| index_family | HNSW |
| index_quantization | f32 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
