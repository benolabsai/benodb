# Competitor: weaviate / vector_ann

| Metric | Value |
|---|---|
| engine | weaviate |
| index_type | flat |
| index_precision | f32 |
| dataset | lastfm-64-dot |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 65 |
| index | m=16, ef_construction=200, ef_search=200, metric=inner_product, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 4.026 |
| index_mb | 5.2 |
| recall_at_k | 0.9912 |
| pure_index_qps | 1212.3 |
| refine_factor | 1 |
| pure_p50_ms | 0.811 |
| pure_p99_ms | 0.978 |
| full_row_qps | 1148.2 |
| full_p50_ms | 0.865 |
| full_p99_ms | 1.063 |
| qps | 1148.2 |
| p50_ms | 0.865 |
| p99_ms | 1.063 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
