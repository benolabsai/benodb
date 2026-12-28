# Competitor: weaviate_sq / vector_ann

| Metric | Value |
|---|---|
| engine | weaviate_sq |
| index_type | hnsw_sq |
| index_precision | sq |
| dataset | nytimes-256-angular |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 256 |
| index | m=16, ef_construction=200, ef_search=200, metric=cosine, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 4.782 |
| index_mb | 5.12 |
| recall_at_k | 0.9256 |
| pure_index_qps | 786.7 |
| refine_factor | 1 |
| pure_p50_ms | 1.263 |
| pure_p99_ms | 1.595 |
| full_row_qps | 702.5 |
| full_p50_ms | 1.416 |
| full_p99_ms | 1.815 |
| qps | 702.5 |
| p50_ms | 1.416 |
| p99_ms | 1.815 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
