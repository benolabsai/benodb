# Competitor: lancedb / vector_ann

| Metric | Value |
|---|---|
| engine | lancedb |
| index_type | hnsw_flat |
| index_precision | f32 |
| dataset | bigann10m |
| workload | vector_ann |
| device | cpu |
| n | 10000000 |
| dim | 128 |
| index | m=16, ef_construction=200, ef_search=128, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 100 |
| k | 10 |
| build_s | 984.841 |
| index_mb | 12140.31 |
| recall_at_k | 0.982 |
| pure_index_qps | 1.1 |
| refine_factor | 1 |
| pure_p50_ms | 1173.624 |
| pure_p99_ms | 1867.798 |
| full_row_qps | 1.1 |
| full_p50_ms | 1143.618 |
| full_p99_ms | 1718.243 |
| qps | 1.1 |
| p50_ms | 1143.618 |
| p99_ms | 1718.243 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=8.0, ram_gb=16.0, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-43-generic-x86_64-with-glibc2.41, python=3.12.16, containerized=True, gpus=[] |
