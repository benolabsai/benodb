# Competitor: weaviate / vector_ann

| Metric | Value |
|---|---|
| engine | weaviate |
| index_type | flat |
| index_precision | f32 |
| dataset | fashion-mnist-784-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 20000 |
| dim | 784 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 3.98 |
| index_mb | 62.72 |
| recall_at_k | 1.0 |
| pure_index_qps | 967.1 |
| refine_factor | 1 |
| pure_p50_ms | 1.026 |
| pure_p99_ms | 1.348 |
| full_row_qps | 689.0 |
| full_p50_ms | 1.431 |
| full_p99_ms | 1.994 |
| qps | 689.0 |
| p50_ms | 1.431 |
| p99_ms | 1.994 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
