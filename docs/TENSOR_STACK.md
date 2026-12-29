# Tensor Stack: PyTorch, safetensors, and Candle

> Verified against: benodb 0.20 · `tch` 0.27 · `candle-core` 0.11 · torch/LibTorch 2.15.0 · 2026-12-20.

BenoDB stores vectors as Apache Arrow `FixedSizeList<Float32>` (or `Float64`)
columns inside Iceberg tables. It does **not** bundle a tensor runtime: models,
training loops, and checkpoints stay in your process. Four pieces make up the
boundary, and they are easy to confuse because PyTorch, Candle, and safetensors
all talk about "tensors":

| Piece | What it is | What it is *not* |
| :--- | :--- | :--- |
| **safetensors** | a **checkpoint file format** — JSON header + raw tensor bytes; no pickle, mmap-friendly, language-neutral | not a runtime: it cannot compute |
| **PyTorch** | the **runtime**: `torch` in Python; `tch` + LibTorch in Rust (C++ ABI) | not a file format |
| **Candle** | a **pure-Rust runtime** (`candle-core`, `candle-nn`, `candle-transformers`) | not a Python package; no C++ |
| **Arrow / DLPack** | BenoDB's own **data plane**: Arrow is the table format; DLPack is a CPU zero-copy tensor capsule | not a model runtime |

The short version: **safetensors is the checkpoint format; PyTorch and Candle
are the runtimes that consume it; Arrow is the data plane; DLPack is the
zero-copy tensor bridge for CPU PyTorch in Python.** Pick one runtime you
already have in-process, write and read embeddings through the adapter for that
runtime, and use safetensors when two runtimes need to share weights.

Two boundaries worth stating up front:

- **Zero-copy ingestion is not zero-copy persistence.** A contiguous CPU
  `float32` `torch.Tensor` can enter Arrow without an intermediate copy, but
  the Parquet encode on `commit()` materialises the column in the table — the
  storage representation is always written. See the lifecycle and lifetime
  contract under [DLPack](#2-dlpack--zero-copy-cpu-tensor-bridge-python-pytorch).
- **The adapters are data-interchange boundaries, not a GPU-resident vector
  store.** Candle and `tch` accept CUDA/ROCm/MPS tensors, but stage them to the
  CPU before they become Arrow batches; the engine does not hold tensors
  resident on a device.

## How the pieces fit together

```mermaid
flowchart LR
    SF[("model.safetensors<br/>(checkpoint file)")]
    PT["PyTorch - Python<br/>torch + benodb[torch]"]
    TCH["PyTorch - Rust<br/>tch + LibTorch 2.15"]
    CND["Candle - Rust<br/>candle-core (optional feature)"]
    ARROW[("Apache Arrow<br/>FixedSizeList f32/f64")]
    BDB[("BenoDB Iceberg table<br/>+ HNSW / BM25 / bitmap")]

    SF <-->|safetensors.torch| PT
    SF <-->|Tensor::read/write_safetensors| TCH
    SF <-->|candle_core::safetensors| CND

    PT <-->|DLPack: CPU, zero copy| ARROW
    TCH <-->|copy + device staging| ARROW
    CND <-->|copy + device staging| ARROW
    ARROW <--> BDB
```

The **checkpoint file is the hub between runtimes**; **Arrow is the hub between
a runtime and BenoDB**. There is no direct in-memory bridge between PyTorch and
Candle: they exchange weights through safetensors on disk, or embeddings through
a BenoDB table.

safetensors makes **tensor weights** portable across runtimes, not whole models:
it stores tensor names, dtypes, shapes, and raw bytes — not the architecture,
configuration, tokenizer, or code. Tensor names and shapes must line up with
the consuming architecture, and numerical results can still differ between
runtimes (kernel and precision differences).

## The boundaries in detail

### 1. Arrow — the native data plane

- A vector column is `FixedSizeList<Float32>` (element type `float32`, length =
  the embedding dimension). `FixedSizeList<Float64>` columns are also accepted —
  the Candle adapter can export them, and a `float64` torch tensor written via
  `write(torch.Tensor)` produces one — but the Rust Candle / `tch` ingest
  adapters always write `Float32`, and a column with a declared vector index is
  coerced to `Float32` on write.
- Every write goes through the engine's own Arrow ingest path — schema
  validation, dimension checks, WAL durability — regardless of which runtime
  produced the tensors.
- `table.set_embedding_provenance(model, dim=None, provider=None, endpoint=None, query_prefix=None)`
  (delegating to `set_properties()` for `benodb.embedding.*`; `dim` is derived
  automatically for known models when omitted) records embedding provenance in
  the Iceberg table metadata so other engines (Spark, Trino, PyIceberg) see
  which model and dimension produced the vectors. Once a table holds data,
  changing or removing a declared model is rejected. `table.define_embedding(column, model=...)`
  is separate: it configures an in-memory Python helper for auto-vectorization
  during subsequent `write()` calls and does not persist table properties.

### 2. DLPack — zero-copy CPU tensor bridge (Python PyTorch)

`core::dlpack` exports Arrow buffers as DLPack capsules and imports torch
tensors for ingest and query. This path is **CPU only** and covers `float32`,
`float16`, `int64` and `uint8`.

| Direction | API | Copies? |
| :--- | :--- | :--- |
| table → torch | `table.to_torch(filter=..., columns=..., copy=False)` | **zero copy**: the tensor aliases the scan's read-only Arrow buffer |
| torch → table | `table.write(torch.Tensor)` | **zero copy** for a contiguous CPU float32 tensor (`pa.foreign_buffer` over `data_ptr()`); the Parquet encode on commit still transforms it |
| torch → query | `table.search(col, torch.Tensor)` / `table.search_batch(col, torch.Tensor)` | **zero copy** for a contiguous CPU tensor (read through its `.numpy()` view) |
| writable tensors | `to_torch(copy=True)` | copies — Arrow buffers are read-only, torch needs writable storage |
| onto a device | `to_torch(device="mps" \| "cuda" \| "xpu" \| "cpu")` | copies — the capsules are CPU, `.to(device)` moves them; `"rocm"` aliases `"cuda"` |
| GPU/MPS/non-contiguous torch input | `write`, `search`, `search_batch` | copies: `.detach().cpu().contiguous()` first |

A tensor on CUDA, ROCm, XPU or Metal is **rejected at the DLPack import** rather
than copied implicitly — stage it with `.cpu()` first (the Python helpers above
already do this).

**Lifetime and ownership contract (zero-copy write).** The Arrow vector column
is built over `pa.foreign_buffer(t.data_ptr(), rows * dim * 4, base=t)`: the
buffer's `base` keeps the torch tensor alive for as long as the Arrow array (or
anything derived from it) is referenced, and Arrow buffers are immutable.

`write(...)` appends a serialised copy to the WAL immediately (so a crash
before commit can still recover the rows), **but the in-memory pending batch
still aliases the tensor**, and that buffered batch is what the Parquet encode
reads when the buffer is flushed — on `commit()`, or earlier on spillover past
`BDB_CACHE_GB` / autocommit. The obligations that follow:

1. **Do not mutate the tensor until `commit()` completes.** A write to the
   tensor (or another thread reusing its storage) between `write(...)` and the
   flush changes what gets encoded into the committed Parquet segment, and the
   WAL replay would disagree with it.
2. **Freeing the tensor is safe; reusing its memory is not.** Arrow's `base=t`
   reference keeps the tensor alive, but the next batch reusing the same
   storage buffer is the same violation as mutating it.

`.cpu()` on a GPU tensor is a host transfer and allocation — it is not avoided
by the zero-copy ingest path, so batch size should be chosen against embedding
dimension, GPU memory, and Parquet row-group size.

The zero-copy *read* direction (`to_torch()`) is the mirror image: the returned
tensor aliases read-only Arrow memory, stays valid only while the table scan
holds that buffer alive (the tensor keeps its reference), and must not be
mutated — pass `copy=True` when you need writable storage. The capsule is a
v0.x `DLManagedTensor` and carries no read-only flag, so torch does not enforce
this; an in-place write is undetected.

### 3. Candle adapter (`--features candle`)

Pure Rust, no C++ ABI. Three methods on `Table`
(`src/core/table/candle.rs`):

| API | Direction | Copies |
| :--- | :--- | :--- |
| `write_candle_tensor_async(ids, col, vectors)` | Candle → table | copies once into an Arrow `Float32Array`; a non-CPU tensor is staged to the CPU and a non-f32 tensor cast |
| `vector_search_candle_async(col, query, k, filter, max_concurrent)` | query → engine | query copied to a contiguous `&[f32]` |
| `to_candle_tensors_async(filter, columns)` | table → Candle | copies Arrow values into Candle storage |

Device features (all opt-in, none in the default build):

| Feature | Adds | Platform |
| :--- | :--- | :--- |
| `candle` | `candle-core` (CPU) | everywhere |
| `candle-cuda` | `candle-core/cuda`; requires a CUDA toolkit at build time | Linux (verified on RTX 5070 Ti / CUDA 12.9) |
| `candle-metal` | `candle-core/metal` (`objc2-metal`, `candle-metal-kernels`) | **macOS only** — `Device::new_metal(0)` |

Device placement is the caller's job: a CUDA or Metal `Tensor` is accepted and
staged to the CPU before the Arrow batch is built; the adapter does not keep
tensors resident on the device.

### 4. `tch` / LibTorch adapter (`--features torch`)

Links LibTorch 2.15 through the C++ ABI (`tch` 0.27 / `torch-sys` 0.27, pinned).
Four methods on `Table` (`src/core/table/torch.rs`):

| API | Direction |
| :--- | :--- |
| `write_tensor_async(ids, col, vectors)` | tensor → table (stages to CPU) |
| `vector_search_tensor_async(col, query, k, filter, max_concurrent)` | tensor query (stages to CPU) |
| `to_tensors_async(filter, columns, device)` | table → tensors **on `device`** |
| `tensor_stream_async(version, filter, columns, batch_size)` | snapshot-pinned, coalesced `RecordBatch` stream for training loops |

Accepted devices:

- `Device::Cpu` — always.
- `Device::Cuda(n)` — an **NVIDIA CUDA** device on a CUDA LibTorch build, or the
  **AMD ROCm (HIP)** device on a ROCm LibTorch build (PyTorch keeps the `cuda`
  device name on ROCm builds). There is no separate Cargo feature: the linked
  LibTorch distribution decides (`torch-sys` detects `libtorch_hip.so` and links
  `torch_hip` / `c10_hip`).
- `Device::Mps` — Apple Silicon, with an arm64 macOS LibTorch.

Ingest and search copy the tensor to the CPU first; `to_tensors_async` stages
each exported column onto the requested device.

### 5. safetensors — the checkpoint format

`safetensors` is a file format: an 8-byte header length, a JSON header (tensor
names, dtypes, shapes, optional `__metadata__`), then raw little-endian tensor
bytes. No pickle, no code execution, mmap-able, and the same file is read by
Python and Rust.

Which API loads and saves it, per runtime:

| Runtime | Read | Write | Notes |
| :--- | :--- | :--- | :--- |
| Python · torch (`safetensors.torch`) | `load_file(path, device=...)`, `safe_open(path, framework="pt", device=...)` | `save_file(dict[str, Tensor], path)`; `save_model(model, path)` for tied weights | tensors must be contiguous and not share storage; `device=` moves on load; `safe_open(...).get_slice(name)[a:b]` reads part of a tensor without materialising it |
| Python · numpy (`safetensors.numpy`) | `load_file(path)`, `safe_open(path, framework="numpy")` | `save_file(dict[str, ndarray], path)` | no torch required |
| Python · bytes | `safetensors.load(blob)` | `safetensors.save(dict) -> bytes` | `save_file` accepts a path only (no `BytesIO`) |
| Candle (`candle_core::safetensors`) | `load(path, &device)`, `load_buffer(&[u8], &device)`, `unsafe { MmapedSafetensors::new(path) }` + `.load(name, &dev)` | `save(&HashMap<String, Tensor>, path)`, `Tensor::save_safetensors(name, path)` | `candle-core` 0.11 already depends on `safetensors` 0.8; `VarBuilder::from_mmaped_safetensors` lives in `candle-nn` |
| tch / LibTorch (`tch::Tensor`) | `Tensor::read_safetensors(path) -> Vec<(String, Tensor)>`, `VarStore::read_safetensors(path)`, `VarStore::load(path)` | `Tensor::write_safetensors(&named, path)`, `VarStore::save(path)` | `VarStore::load` / `save` pick the format from the extension (`.safetensors` vs `.bin`/`.pt` vs C++ module); tch 0.27 bundles `safetensors` 0.3.3 internally; `write_safetensors` rejects sparse and non-contiguous tensors |

Candle can also load legacy PyTorch pickle checkpoints (`pytorch_model.bin`,
`.pt`) through `VarBuilder::from_pth` or `candle_core::pickle`, but safetensors
is the better choice: mmap-able, no pickle parsing, and what Hugging Face
repositories publish as `model.safetensors`.

## Which runtime should I use?

| You are… | Use | Install |
| :--- | :--- | :--- |
| Python, training or inference with PyTorch | `benodb[torch]` (DLPack, zero-copy CPU) — not CI-tested, see Status | `pip install "benodb[torch]"` |
| Python, only reading/writing checkpoints | `safetensors` (numpy backend) | `pip install safetensors` |
| Rust, cannot ship a C++ runtime | Candle (`--features candle`) | `cargo build --features candle` |
| Rust, already linking LibTorch | `tch` (`--features torch`) | `cargo build --features torch` + LibTorch 2.15 |
| Two runtimes sharing weights | safetensors as the checkpoint file | see above |
| Two runtimes sharing embeddings | a BenoDB table (Arrow is the hub) or safetensors | see above |


## Installing every dependency combination

Prerequisites common to the source builds: Rust **1.100** (`rust-version =
"1.100"` in `Cargo.toml` and the pin in `rust-toolchain.toml`; a downstream
crate depending on `benodb = "0.20"` therefore needs Rust 1.100 or newer) and
`protoc` (the engine's build script needs it). Python wheels need **Python ≥
3.11** and nothing else. The PyTorch interop additionally follows the torch
wheel: the examples below pin `torch==2.15.0`, whose Linux/macOS wheels require
Python 3.11+ (PyTorch 2.15 publishes no 3.10 wheels). `benodb[torch]` declares
`torch>=2.0,<3`; only one torch version is exercised locally (CPU) — no CI job
installs torch — so other versions in the range are untested.

### A. Python — the wheel plus PyTorch (DLPack interop)

```bash
pip install benodb                   # engine (CPU, wgpu/Vulkan, Metal, native ROCm)
pip install "benodb[torch]"          # + torch + safetensors for the Python torch interop
pip install safetensors              # checkpoint format only (no torch required)
```

`benodb[torch]` installs `torch>=2.0,<3` and `safetensors>=0.4`. Choose the
torch wheel that matches your hardware:

| Hardware | Command | Then use |
| :--- | :--- | :--- |
| Linux, CPU only | `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` then `pip install "benodb[torch]"` | `to_torch(device="cpu")` |
| Linux, NVIDIA CUDA | `pip install torch==2.15.0` (PyPI's Linux wheel is the CUDA build, several GB with `nvidia-*`) | `to_torch(device="cuda")` |
| Linux, AMD ROCm 10.0 | `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/rocm10.0` | `to_torch(device="cuda")` or `device="rocm"` |
| macOS, Apple Silicon | `pip install torch==2.15.0` (the arm64 wheel bundles MPS) | `to_torch(device="mps")` |

Check the install:

```bash
python -c "import torch, benodb, safetensors; print(torch.__version__, torch.cuda.is_available(), getattr(torch.backends, 'mps').is_available())"
```

The Python interop needs no LibTorch link — it is DLPack at runtime. The CUDA
or MPS copy only happens when you ask for a device (`to_torch(device=...)`) or
pass a non-CPU tensor to `write` / `search`; the zero-copy path is CPU.

### B. Rust — Candle (`--features candle`)

```toml
[dependencies]
benodb = { version = "0.20", features = ["candle"] }
candle-core = "0.11"
# for models and VarBuilder:
# candle-nn = "0.11"
# candle-transformers = "0.11"
```

- **CPU**: nothing else to install.
- **NVIDIA CUDA**: `features = ["candle", "candle-cuda"]`. Needs a CUDA toolkit
  with `nvcc` compatible with `cudarc 0.19.10` and the installed driver
  (12.9 verified; `NVCC_CCBIN` picks the host compiler — see
  [Tensor Interoperability](TENSOR_INTEROP.md#cuda-staging-candle-cuda)).
- **Apple Metal**: `features = ["candle", "candle-metal"]` — macOS only.
- **safetensors**: `candle-core` already depends on `safetensors 0.8`; use
  `candle_core::safetensors` (no extra dependency). Add `safetensors = "0.8"`
  directly only if you use the format without Candle.

### C. Rust — tch / LibTorch (`--features torch`)

```toml
[dependencies]
benodb = { version = "0.20", features = ["torch"] }
tch = "0.27"
```

`tch` 0.27 links **LibTorch 2.15.0**. Provide it with `LIBTORCH` (or
`LIBTORCH_USE_PYTORCH=1`); the version check is enforced by `torch-sys` —
**do not** set `LIBTORCH_BYPASS_VERSION_CHECK`, because the generated C++ wrapper
is version-specific and an ABI mismatch fails at link or run time.

Per-platform LibTorch 2.15.0 sources — Linux x86_64 CPU, macOS arm64 (MPS), AMD
ROCm 10.0, NVIDIA CUDA 13.2 / 13.4 — the `libtorch-2.15.0` release assets, the
sha256 checksums to verify them against, the loader path variables, and the
`--features torch-download` caveat (it does not work for aarch64 macOS) live in
[Tensor Interoperability](TENSOR_INTEROP.md#where-the-libtorch-build-comes-from).
`safetensors` comes built in with tch (`Tensor::read_safetensors` /
`write_safetensors`, `VarStore::load` / `save`).

### D. Rust — safetensors without a tensor runtime

```toml
[dependencies]
safetensors = "0.8"
```

```rust
let file = std::fs::read("model.safetensors")?;
let st = safetensors::SafeTensors::deserialize(&file)?;
for (name, view) in st.tensors() {
    println!("{name}: {:?} {:?}", view.dtype(), view.shape());
}
```


## One embedding pipeline across runtimes

The common pattern: a Python training/eval loop and a Rust inference or serving
process share both the **checkpoint** (safetensors) and the **embeddings**
(a BenoDB table).

### Python (PyTorch) — stream, embed, write, checkpoint

```python
import torch
import benodb as bdb
from safetensors.torch import save_model

# 1. Pin one Iceberg snapshot on this handle (a multi-worker pass reads the same
#    data while another writer commits) and stream text batches.
src = bdb.Table("file:///data/edgar/chunks")
src.at_version(src.snapshot_version())
batches = src.to_arrow_stream(columns=["id", "content"])

# 2. Compute embeddings and write each batch. `write(torch.Tensor)` writes a
#    single FixedSizeList column named `vector` (no row ids); a contiguous CPU
#    float32 tensor is zero copy into the Arrow buffer. The tensor must stay
#    unmodified until commit() — the buffered Arrow batch aliases it (see the
#    lifetime contract above). Batch the GPU forward pass so `.cpu()` stays a
#    reasonable host transfer.
out = bdb.Table("file:///data/edgar/chunk_embeddings")
for batch in batches:
    with torch.inference_mode():
        emb = my_model(batch["content"].to_pylist(), device="cuda").float()
    out.write(emb.detach().cpu().contiguous())   # .cpu() is the host copy
out.commit()

# 3. Export back to a device for analysis (copies; DLPack capsules are CPU).
tensors = out.to_torch(columns=["vector"], device="mps")

# 4. Save the weights in safetensors — readable by Candle and tch.
#    save_model handles tied weights (save_file rejects shared storage).
save_model(my_model, "encoder.safetensors",
           metadata={"model": "my-encoder", "dim": "2560"})
```

For **numeric** training tables, `benodb.torch.IcebergIterableDataset` wraps this
snapshot-pinned stream as a PyTorch `IterableDataset` (one table handle per
DataLoader worker, batches sharded by scan batch index; use the `spawn` start
method). It converts every selected column to a torch tensor, so it accepts
numeric and bool columns only — a string column raises `TypeError`; stream text
with `to_arrow_stream` as above.

`write(torch.Tensor)` carries no row ids — the batch it builds has a single
`vector` column, so embeddings written that way cannot be joined back to their
source rows by id. To keep an `id` alongside the vectors, write an Arrow table
with both columns (this copies the vectors from numpy into Arrow; the
tensor-only path stays zero copy). The Rust Candle / `tch` adapters accept an
optional id tensor directly and write it as an `id` `Int64` column:

```python
import pyarrow as pa

ids = batch["id"].to_numpy()                     # int64 ids for this batch
vec = pa.FixedSizeListArray.from_arrays(
    pa.array(emb.numpy().reshape(-1), type=pa.float32()), emb.shape[1])
out.write(pa.table({"id": pa.array(ids, type=pa.int64()), "vector": vec}))
out.commit()
```

### Rust (Candle) — load the same checkpoint, embed, search

```rust
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use benodb::Table;

// Mmap the checkpoint and build the model on whatever device is available.
let device = Device::new_metal(0).unwrap_or(Device::Cpu); // or Device::new_cuda(0)
let file = "encoder.safetensors";
let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[file], DType::F32, &device)? };
let model = build_encoder(vb)?;                          // your model code

let table = Table::new_async("file:///data/edgar/chunk_embeddings".into()).await?;
let vectors = model.encode(&texts, &device)?;            // (N, d) Candle Tensor
// Optional ids: rank-1 tensor (any integer dtype, converted to Int64), written
// to the `id` column so embeddings join back to their source rows. Passing
// `None` writes the vector column only.
let ids = Tensor::from_vec(row_ids, (rows,), &Device::Cpu)?;
table
    .write_candle_tensor_async(Some(&ids), "vector", &vectors)
    .await?;
table.commit_async().await?;

let query = model.encode(&["phantom stock deferred compensation"], &device)?;
let hits = table
    .vector_search_candle_async("vector", &query, 10, None, 4)
    .await?;
```

### Rust (tch / LibTorch) — safetensors weights, MPS or CUDA/ROCm export

```rust
use std::collections::HashMap;
use tch::{nn, Device, Tensor};
use benodb::Table;

// tch reads safetensors natively (no pickle, same file as Python/Candle).
let ckpt: HashMap<String, Tensor> =
    Tensor::read_safetensors("encoder.safetensors")?.into_iter().collect();

// ... or let a VarStore pick the format from the extension.
let mut vs = nn::VarStore::new(Device::Cpu);
let model = build_encoder(vs.root());   // your model code
vs.load("encoder.safetensors")?;
vs.save("encoder-roundtrip.safetensors")?;

let table = Table::new_async("file:///data/edgar/chunk_embeddings".into()).await?;
let exported = table
    .to_tensors_async(None, Some(&["vector"]), Device::Mps)   // or Device::Cuda(0)
    .await?;
```

At the serialization boundary, moving weights between the two Rust runtimes
needs no conversion code: save from one with `Tensor::save_safetensors` /
`tch::Tensor::write_safetensors` and load with the other. The model-loading
boundary still needs matching tensor names, shapes, and compatible architecture
code (safetensors stores weights, not the model). Moving embeddings between
runtimes needs no code either — both adapters read and write the same Arrow
column.

## What copies, what does not

| Path | Copies | Why |
| :--- | :--- | :--- |
| Arrow → Python torch (CPU, f32/f16/i64/u8) | none | DLPack capsule aliases the read-only Arrow buffer |
| Python torch (contiguous CPU f32) → Arrow | none at ingest | `pa.foreign_buffer` over the tensor storage; Parquet encode still runs on commit |
| Python torch on GPU/MPS → Arrow | one | `.cpu()` before DLPack |
| Arrow → Python torch on a device | one | DLPack capsules are CPU |
| Arrow ↔ Candle (any device) | one, plus device transfer | adapter owns staging |
| Arrow ↔ tch (any device) | one, plus device transfer | adapter owns staging |
| safetensors → runtime | mmap or copy | Candle `MmapedSafetensors` maps the file lazily; the Python `safetensors.torch` / `safetensors.numpy` loaders and tch's `read_safetensors` copy into tensor storage |

### Measured on one host

AMD Ryzen 9 5900XT (32 threads), 121 GB RAM, local NVMe; benodb 0.20 source
build (Python, CPU tensors, torch 2.14.1); 100 000 × 1024 float32 = 410 MB;
`BDB_CACHE_GB` default, fresh table per run, two runs each:

| Path | Time |
| :--- | :--- |
| `write(torch.Tensor)` (zero copy at ingest) | 190–230 ms, then `commit()` 850 ms (1.7 s on the cold first run) |
| numpy → Arrow `FixedSizeList`, `write(pa.Table)` (one copy) | 145–150 ms, then `commit()` 865–890 ms (1.1 s cold) |
| `to_torch(columns=["vector"], copy=False)` (scan + DLPack) | 660–760 ms |
| `to_torch(columns=["vector"], copy=True)` | 630–820 ms (within noise) |

What it says: at this size the boundary copy is small next to the Parquet
encode on `commit()`, which dominates the write, and `to_torch` is dominated by
the scan — the zero-copy path mostly buys latency per small batch and one fewer
copy of the embedding matrix in memory. One host's numbers (±100 ms), not a
general benchmark; a full sweep is tracked in issue #187.

## Status: what is covered by CI

| Surface | Coverage |
| :--- | :--- |
| Rust `tch` adapter, CPU | `torch` CI job (Linux, LibTorch 2.15.0 CPU release asset): `table::torch` tests incl. write/export/search and snapshot-pinned streaming; the accelerator probe skips |
| Rust `tch` adapter, macOS | `torch-macos` CI job (macos-15, arm64 LibTorch 2.15.0 release asset): same tests. The GitHub runner is a paravirtualised device without Metal 2.0, so `Device::Mps` is unavailable there and the accelerator test skips; on Apple Silicon hardware the MPS path executes |
| Candle, CPU | `cargo clippy --features candle --lib`; the `table::candle` unit tests |
| Candle, Metal | `metal` CI job (macos-15): `cargo check --features candle,candle-metal` and `table::candle::metal_tests` — runs on the runner's Metal device |
| Python torch interop | Local suite (`test_torch_interop.py`, `test_torch_dlpack.py`, `test_gpu_device.py`) on CPU; no CI job installs `torch` today and the DLPack path has no device coverage |
| AMD ROCm | Documented (ROCm 10.0 LibTorch / wheel); **not** CI-tested on AMD hardware |
| CUDA | `candle-cuda` verified on RTX 5070 Ti / CUDA 12.9 (TENSOR_INTEROP.md); no CUDA CI job |

## Common pitfalls

- **DLPack is CPU only.** `to_torch(device="mps")` copies, and an MPS/CUDA
  tensor passed to `write` / `search` is staged to CPU first. There is no
  device-resident tensor across the engine boundary.
- **`to_torch()` is read-only by convention, not enforced.** The default tensors
  alias read-only Arrow memory. The DLPack capsule is a v0.x
  `DLManagedTensor`, which has no read-only flag, so torch cannot detect an
  in-place write: mutating the tensor corrupts shared Arrow memory, or faults
  when the buffer is mmap-backed. Use `copy=True` before mutating.
- **There is no zero-copy Arrow → tensor path in Rust.** `tch`'s
  `Tensor::f_from_blob` has no deleter hook and Candle owns a `Vec<T>`, so both
  Rust adapters copy once. `core::dlpack::export_buffer` produces a DLPack
  capsule over the Arrow buffer, but consuming it needs your own FFI.
- **LibTorch must be exactly 2.15.0** for `tch` 0.27. Do not bypass the version
  check.
- **`candle-metal` is macOS only** (the `objc2` crates refuse other targets);
  `candle-cuda` needs the CUDA toolkit at build time, and the driver's PTX
  ceiling can be tighter than the toolkit (see TENSOR_INTEROP.md).
- **Prefer safetensors for Candle.** Candle can read `pytorch_model.bin` via
  `VarBuilder::from_pth`, but safetensors loads by mmap and needs no pickle
  parsing. Converting an existing checkpoint is a one-off in a trusted
  environment (`weights_only=True` refuses arbitrary pickled objects); if
  `save_file` rejects shared storage (tied weights), save the instantiated
  model with `safetensors.torch.save_model`:

  ```python
  import torch
  from safetensors.torch import save_file

  sd = torch.load("pytorch_model.bin", map_location="cpu", weights_only=True)
  save_file({k: v.contiguous() for k, v in sd.items()}, "model.safetensors",
            metadata={"format": "pt"})
  ```
- **Nulls are rejected** by the torch and Candle adapters: a tensor has no null
  bitmap, and filling nulls with zero would change the data.
- **DataLoader workers**: use the `spawn` start method for
  `IcebergIterableDataset`; the engine owns a Tokio runtime and `fork` is not
  supported.
- **safetensors Python writes**: `save_file` takes a path (not a `BytesIO`);
  use `safetensors.save(...)` for bytes. Torch tensors must be contiguous and
  not share storage; sparse tensors are rejected, and tied weights (shared
  storage) need `save_model(model, path)` instead of `save_file(state_dict)`.

## See also

- [Tensor Interoperability](TENSOR_INTEROP.md) — the detailed API contract,
  release assets, device matrix, and the decision guide for the Rust `tch`
  adapter.
- [Installation](INSTALLATION.md) — engine install, extras, and GPU backends.
- [Python Vector API](PYTHON_VECTOR_API.md) — vector column types, index
  declarations, and search APIs.
- [BenoDB MCP setup](BENODB-MCP_SETUP.md) — local Candle embeddings for the MCP
  server (safetensors weights required).

