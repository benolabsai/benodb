# Competitor: infino / vector_ann

| Metric | Value |
|---|---|
| engine | infino |
| index_type | hnsw |
| index_precision | ivf |
| dataset | gist-960-euclidean |
| workload | vector_ann |
| device | cpu |
| n | 1000000 |
| dim | 960 |
| index | m=16, ef_construction=200, ef_search=200, metric=l2, nlist=1024, nprobe=0, pq_m=16, pq_nbits=8, refine=False, mmap_invlists=False |
| queries | 500 |
| k | 10 |
| build_s | 65.581 |
| index_mb | 6497.2 |
| recall_at_k | 0.9902 |
| pure_index_qps | 13.7 |
| refine_factor | 1 |
| pure_p50_ms | 70.502 |
| pure_p99_ms | 130.796 |
| full_row_qps | 13.6 |
| full_p50_ms | 70.661 |
| full_p99_ms | 130.714 |
| qps | 13.6 |
| p50_ms | 70.661 |
| p99_ms | 130.714 |
| env | cpu_model=AMD Ryzen 9 5900XT 16-Core Processor, cores=32, ram_gb=121.4, host_cores=32, host_ram_gb=121.4, os=Linux-7.0.0-48-generic-x86_64-with-glibc2.43, python=3.14.4, containerized=False, gpus=['NVIDIA GeForce RTX 5070 Ti, 16303 MiB', 'NVIDIA GeForce RTX 5070 Ti, 16303 MiB'] |
