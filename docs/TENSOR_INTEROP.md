# Tensor Interoperability

> **New to the stack?** Read [Tensor Stack: PyTorch, safetensors, and
> Candle](TENSOR_STACK.md) first: it explains how the four pieces (Arrow,
> DLPack, PyTorch/Candle, safetensors) relate, which one to choose, and how to
> install every dependency combination. This page is the API and contract
> reference for BenoDB's tensor boundaries.

Verified against: benodb 0.20 · `tch` 0.27 · `candle-core` 0.11 · torch/LibTorch 2.15.0 · 2026-12-20.

BenoDB has three tensor boundaries: a zero copy **DLPack** bridge in the core
crate, an optional **Candle** adapter (`--features candle`, pure Rust), and an
optional **PyTorch (`tch`)** adapter (`--features torch`) that links LibTorch.
Neither the default build nor the published Python wheels link a C++ tensor
runtime; Python reaches PyTorch through DLPack.

## Which install path do I need?

| Goal | Install / build | Links LibTorch? |
|---|---|---|
| Python: `Table.write(torch.Tensor)`, `search(torch.Tensor)`, `Table.to_torch()`, `benodb.torch.IcebergIterableDataset` | `pip install "benodb[torch]"` (the extra installs the `torch` package) | no — DLPack at runtime |
| Rust: `Table::write_tensor_async`, `vector_search_tensor_async`, `to_tensors_async`, `tensor_stream_async` | `cargo build --features torch` + LibTorch 2.15.0 (the `libtorch-2.15.0` release asset, or `--features torch-download`) | yes — C++ ABI, opt-in |
| Rust: Candle adapter | `cargo build --features candle` (`candle-cuda` / `candle-metal` to accept a GPU tensor) | no — pure Rust |
| Rust: zero-copy Arrow ↔ tensor views/export | default build (`core::dlpack`) | no |

## When to use the Rust `tch` adapter — and when not to

**Reach for `--features torch` (`write_tensor_async`, `vector_search_tensor_async`,
`to_tensors_async`, `tensor_stream_async`) when:**

- **You are writing Rust** — a model server, training/eval loop, CLI or custom
  loader — and you already have `tch` / LibTorch in the process. The adapter
  saves hand-building Arrow `FixedSizeListArray`s and a Python / Arrow-C-stream
  hop: write a `tch::Tensor` straight into a vector column, run a batched tensor
  query through `vector_search_batch_async`, read columns back as `tch::Tensor`s
  (optionally staged on a torch device), or stream a snapshot-pinned coalesced
  `RecordBatch` sequence for a training loop.
- **The training loop is Rust-native** and the data engine should live in the
  same process (no IPC, no Flight/Python boundary), including
  `tensor_stream_async(Some(version), …)` so an epoch reads one Iceberg snapshot
  while writers commit.
- **You can carry LibTorch**: a 2.15.0 distribution is available (the
  `libtorch-2.15.0` release asset, or `--features torch-download` on a build
  host with network). The CI `torch` job is the reference setup.

**Do not use it — and what to use instead — when:**

- **The consumer is Python** (notebooks, PyTorch training, DataLoader):
  `pip install "benodb[torch]"` gives `to_torch()` / `write(torch.Tensor)` /
  `search(torch.Tensor)` / `IcebergIterableDataset` over DLPack, zero copy, no
  LibTorch link (a pip extra cannot enable a Cargo feature anyway).
- **You cannot ship a C++ runtime** — published wheels, slim server images,
  air-gapped production: `torch` is opt-in exactly so the default build,
  `--features java` and the wheels stay free of the ~490 MB LibTorch ABI.
- **You do not already use LibTorch.** Pulling a C++ runtime pinned to
  LibTorch 2.15 in just for tensor I/O is not worth it against the plain Arrow
  API, `core::dlpack`, or the pure-Rust Candle adapter (`--features candle`) for
  Rust tensor work.
- **You need zero-copy Arrow → tensor in Rust.** `tch::Tensor::f_from_blob` has
  no deleter hook, so the adapter copies once into torch-owned storage.
  `core::dlpack::export_buffer` produces a DLPack capsule over the Arrow buffer
  (the zero-copy primitive), but consuming it needs your own FFI: neither `tch`
  nor Candle can adopt it.
- **You need device-resident or streamed GPU tensors.** `to_tensors_async`
  copies to the CPU first and stages with `f_to_device` per call — no
  persistent VRAM residency, no CUDA-stream batching, and ingest stages every
  tensor to CPU.
- **The environment's LibTorch is not 2.15.** `torch-sys` refuses other versions
  (its generated C++ wrapper is version-specific); do not bypass the check with
  `LIBTORCH_BYPASS_VERSION_CHECK` — an ABI mismatch fails at link or run time.

## DLPack boundary (zero copy, CPU float32, float16, int64, uint8)

`benodb::core::dlpack` defines the DLPack C structs and converts them to and
from an Arrow `Buffer`:

- `export_buffer(&Arc<Buffer>, shape, dtype)` returns a
  `Box<DLManagedTensor>` whose `data` pointer is the Arrow allocation. A clone
  of the buffer's `Arc` lives in the manager context, so the tensor stays valid
  after the caller drops its own handle. The deleter releases that `Arc`
  exactly once. `export_f32_buffer` is the narrow float32 wrapper.
- `import_tensor(raw)` validates device, dtype, shape, strides, offset, and
  alignment before it creates a read only view. Dropping the guard calls the
  producer's deleter exactly once. Typed accessors are `f32_view`, `i64_view`,
  `u8_view`, and `f16_bits_view`, the last returning raw 16 bit words.

Exported Arrow memory is read only — by convention, not enforcement: the capsule
is a v0.x `DLManagedTensor`, which has no read-only flag, so a consumer such as
torch cannot detect an in-place write. A consumer that needs mutable memory
must copy, because Arrow buffers are shared immutably and may be backed by a
memory map. The import side enforces the same rule: every typed view is an
immutable slice.

As of `benodb` 0.20, the DLPack boundary supports the CPU device and the four
element types above. CUDA, ROCm, XPU, and Metal staging are out of scope, and a
tensor on one of those devices is rejected at import rather than copied
implicitly.

## Python PyTorch (`Table.to_torch`)

BenoDB wheels require Python ≥ 3.11. The `torch` extra installs `torch` and
`safetensors` (`torch>=2.0,<3`, `safetensors>=0.4`; only one torch version is
exercised locally — see the Status table in [Tensor Stack](TENSOR_STACK.md)):

```bash
pip install "benodb[torch]"   # the extra is only for this Python interop; the
                              # Rust `tch` adapter below is a source build
```

The per-hardware torch wheel commands (CPU, CUDA, ROCm 10.0, macOS/MPS) live in
[Tensor Stack § A](TENSOR_STACK.md#a-python--the-wheel-plus-pytorch-dlpack-interop).

`Table.to_torch` requests DLPack capsules for the supported columns and wraps
each with `torch.utils.dlpack.from_dlpack`. The default is zero copy: the
tensors alias the scan's Arrow buffers, which are read only, so do not mutate
them. Pass `copy=True` for writable tensors that own their storage. Columns
outside the DLPack set, such as `float64` or `int32`, fall back to pyarrow's
numpy view and may copy.

`Table.write(torch.Tensor)` is the reverse direction: for a contiguous CPU
float32 tensor the Arrow vector column is built over `pa.foreign_buffer`, so
the payload is not copied at ingest (the Parquet encode that follows still
transforms it); other dtypes and non-CPU tensors copy (`.cpu()`,
`.contiguous()`). The tensor must stay unmodified until `commit()` completes —
the buffered Arrow batch still aliases it; see the lifetime contract in
[Tensor Stack](TENSOR_STACK.md#2-dlpack--zero-copy-cpu-tensor-bridge-python-pytorch).

`benodb.torch.IcebergIterableDataset` pins one manifest version and gives every
DataLoader worker its own table handle at that version, so a multi worker epoch
reads a single Iceberg snapshot even while another writer commits. Batches are
sharded by scan batch index, and each row is yielded once across the workers.
Use the `spawn` start method for DataLoader workers; the engine owns a Tokio
runtime, and inheriting it through `fork` is not a supported start method.
Every selected column is converted to a torch tensor, so the dataset accepts
numeric and bool columns only — a string column raises `TypeError`; for text,
stream `to_arrow_stream` on a pinned handle instead.

## Candle adapter (optional Cargo feature)

Candle is pure Rust. The adapter is gated so a default `cargo build` carries no
tensor machinery:

```toml
[dependencies]
benodb = { version = "0.20", features = ["candle"] }
```

It adds three methods to `Table`:

```rust
use candle_core::{Device, Tensor};

// Ingest a (rows, dim) float32 tensor. The optional id tensor is rank 1 and is
// written to the `id` column as Int64.
let vectors = Tensor::from_vec(flat_values, (rows, dim), &Device::Cpu)?;
let ids = Tensor::from_vec(row_ids, (rows,), &Device::Cpu)?;
table
    .write_candle_tensor_async(Some(&ids), "embedding", &vectors)
    .await?;
table.commit_async().await?;

// Search with a rank 1 (dim,) or rank 2 (batch, dim) query tensor. A rank 1
// query returns one result list; a rank 2 query returns one per row.
let query = Tensor::from_vec(query_values, (dim,), &Device::Cpu)?;
let hits = table
    .vector_search_candle_async("embedding", &query, 10, None, 4)
    .await?;

// Export columns. Vector columns become (rows, dim) tensors; primitive
// columns become rank 1 tensors.
let columns = table
    .to_candle_tensors_async(None, Some(&["id", "embedding"]))
    .await?;
```

### What copies

The Candle adapter copies at the Arrow boundary. Candle owns its storage as a
`Vec<T>` behind its own allocator, while Arrow buffers are reference counted and
read only, so aliasing one as the other would violate both ownership models.

- `write_candle_tensor_async` stages a non-CPU tensor to the CPU and converts
  a non-float32 tensor, then copies into an Arrow `Float32Array`.
- `to_candle_tensors_async` copies Arrow values into Candle storage.
- `vector_search_candle_async` copies the query into a contiguous `&[f32]` for
  the batch search entry point.

A caller that needs the tensor to outlive the table should keep its own copy or
move it to a device. As of `benodb` 0.20, the only zero-copy path is the DLPack
boundary above (the Python bindings drive it); the Rust adapters always copy.

### CUDA staging (`candle-cuda`)

`candle-cuda = ["candle", "candle-core/cuda"]` enables Candle's CUDA backend, so
a `Tensor` can live on `Device::Cuda`. The adapter accepts that tensor and
stages it to CPU before it builds the Arrow batch. Ingest, schema validation,
WAL durability, and search orchestration are unchanged.

The build needs a CUDA toolkit that both Candle's `cudarc` and the installed
driver can consume. Candle 0.11.1 pins `cudarc 0.19.10`, which accepts toolkit
versions up to CUDA 13.4. The driver is the tighter limit. Example from one
tested host: on driver 595.112.07, `nvidia-smi` reports CUDA 13.2, and
`cuModuleLoadData` accepts 12.9 PTX (`.version 8.8`) but rejects 13.4
(`.version 9.4`) and 13.5 (`.version 9.5`) with
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. That host builds Candle with the 12.9
toolkit even though Cargo would accept 13.4. A driver upgrade is the only way
to raise the ceiling.

`nvcc` also enforces a host compiler range. CUDA 12.9 accepts gcc up to 14, so
a host whose default gcc is newer should pass a supported compiler through
`NVCC_CCBIN`.

As of `benodb` 0.20, verified on two RTX 5070 Ti devices with CUDA 12.9: a CUDA
tensor and a CUDA id tensor write, export, and search through the CPU staging
path.

### Metal staging (`candle-metal`)

`candle-metal = ["candle", "candle-core/metal"]` enables Candle's Metal
backend on Apple Silicon (macOS only — `candle-core/metal` pulls
`objc2-metal` / `candle-metal-kernels`, which do not build elsewhere). A
`Tensor` can then live on `Device::new_metal(0)`. The adapter accepts that
tensor and stages it to the CPU before it builds the Arrow batch, exactly like
the CUDA path; ingest, schema validation, WAL durability, and search
orchestration are unchanged.

```bash
cargo test --features candle,candle-metal --lib table::candle::metal_tests
```

The `metal` CI job (macos-15) builds the feature and runs that test; it skips
when the host exposes no Metal device. The default `candle` feature stays CPU
only.

### What is not supported

- The adapter rejects columns with nulls. A Candle tensor has no null bitmap,
  and filling nulls with zero would change the data silently.
- Vector columns must be `FixedSizeList<Float32>` or
  `FixedSizeList<Float64>`. Other element types are rejected with the column
  name and the type.
- The `id` tensor is written as `Int64` under the name `id`. A table whose key
  column has a different name or type should write through the ordinary Arrow
  path.
- Device placement is the caller's job. The base feature stages every tensor
  to CPU. `candle-cuda` / `candle-metal` let a CUDA or Metal tensor exist, but
  ingest still copies it to the host; the adapter does not keep it device
  resident.

## LibTorch (`tch-rs`)

The `torch` feature links `tch` 0.27 against **LibTorch 2.15**.
It is optional: the default build, `--features java` and the published wheels
never link LibTorch.

```bash
# Build against a local LibTorch 2.15 distribution
LIBTORCH=/path/to/libtorch cargo check --features torch
# or let the build fetch the matching CPU distribution
cargo check --features torch-download
```

The adapter (`src/core/table/torch.rs`) mirrors the Candle one and routes every
constructor through the fallible `tch::Tensor::f_*` API:

- `write_tensor_async(ids, vec_col, vectors)` — rank-2 `(B, d)` vector tensor,
  optional rank-1 `id` tensor;
- `vector_search_tensor_async(col, query, k, filter, max_concurrent)` — rank-1
  `(d,)` or rank-2 `(B, d)` query through `vector_search_batch_async`;
- `to_tensors_async(filter, columns, device)` — columns as tensors on the
  requested device (vector columns rank 2 `(rows, d)`, primitive columns rank 1).
  Values are copied once into torch-owned storage: `tch::Tensor::f_from_blob`
  has no deleter hook, so a zero-copy CPU tensor could not be tied to the Arrow
  batch's lifetime (the zero-copy tensor boundary is the DLPack path above);
- `tensor_stream_async(version, filter, columns, batch_size)` — snapshot-pinned
  (`at_version_owned`) coalesced `RecordBatch` stream for Rust training loops.

### Accelerator devices (`Device::Mps`, `Device::Cuda` / AMD ROCm)

The adapter accepts any `tch::Device` the linked LibTorch exposes:

- **Apple Silicon (MPS)** — `Device::Mps`. Use the arm64 macOS LibTorch 2.15.0
  archive (below); `to_tensors_async(…, Device::Mps)` returns tensors on MPS
  and writes/searches accept MPS tensors (staged to CPU first). The
  `torch-macos` CI job (macos-15) runs `table::torch` against it, including
  `torch_accelerator_tensors_stage_through_cpu`. GitHub's `macos-15` runner is
  a paravirtualised device without Metal 2.0, so torch's MPS probe fails and
  the accelerator test skips there (the `metal` job's Candle Metal test does
  run on its Metal device); on Apple Silicon hardware the MPS path executes.
- **AMD ROCm (HIP)** — there is no Cargo feature: link a **ROCm LibTorch**
  distribution instead of the CPU archive. `torch-sys` detects
  `libtorch_hip.so` in the LibTorch `lib` directory and links `torch_hip` and
  `c10_hip`; `Device::Cuda(n)` is the HIP device (PyTorch keeps the `cuda`
  device name on ROCm builds). Keep the ROCm runtime libraries on the loader
  path and see the archive below.
- **NVIDIA CUDA** uses the same code path with a CUDA LibTorch distribution
  (standalone `cu132` / `cu134` archives, or a CUDA `torch==2.15.0` wheel with
  `LIBTORCH_USE_PYTORCH=1` — see "Where the LibTorch build comes from"); the
  `torch` CI job links the CPU archive, so the accelerator test skips there.

### Where the LibTorch build comes from

Nothing is published to a package index. `torch-sys` pins **LibTorch 2.15.0**
and the CPU build is the official prebuilt archive (129 MB compressed, ~490 MB
extracted):

```text
https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.15.0%2Bcpu.zip
sha256 f26d7550019005bac238fec4ae316b220b006cfcca29b40d7313c50f26875f60
```

- **Release asset (source of truth for CI and offline builds):** the archive and
  its checksum are published on this repository as release **`libtorch-2.15.0`**:
  `libtorch-shared-with-deps-2.15.0+cpu.zip` +
  `libtorch-shared-with-deps-2.15.0+cpu.zip.sha256`, plus the Apple Silicon
  archive `libtorch-macos-arm64-2.15.0.zip` +
  `libtorch-macos-arm64-2.15.0.zip.sha256`.

  ```bash
  gh release download libtorch-2.15.0 --repo benolabsai/benodb \
      --pattern 'libtorch-shared-with-deps-2.15.0+cpu.zip*'
  sha256sum -c libtorch-shared-with-deps-2.15.0+cpu.zip.sha256
  # the release asset is a mirror: its .sha256 proves the download matched the
  # mirror, the upstream hash proves the archive is PyTorch's (tamper-evidence)
  echo "f26d7550019005bac238fec4ae316b220b006cfcca29b40d7313c50f26875f60  libtorch-shared-with-deps-2.15.0+cpu.zip" | sha256sum -c
  unzip -q libtorch-shared-with-deps-2.15.0+cpu.zip
  export LIBTORCH="$PWD/libtorch" LD_LIBRARY_PATH="$PWD/libtorch/lib"
  cargo test --features torch --lib table::torch
  ```

  The CI `torch` job downloads the same asset, verifies the checksum, caches
  it under `$RUNNER_TEMP/libtorch` (keyed on version/os/arch) and runs
  `cargo test --features torch --lib table::torch` plus the no-panic clippy
  lints for the feature.

  macOS / Apple Silicon (MPS):

  ```bash
  gh release download libtorch-2.15.0 --repo benolabsai/benodb \
      --pattern 'libtorch-macos-arm64-2.15.0.zip*'
  shasum -a 256 -c libtorch-macos-arm64-2.15.0.zip.sha256
  echo "9fb883c4defb251733a068c6776bc9937e5a20543ed9d5d9c88a395c287a6b70  libtorch-macos-arm64-2.15.0.zip" | shasum -a 256 -c
  unzip -q libtorch-macos-arm64-2.15.0.zip
  export LIBTORCH="$PWD/libtorch" DYLD_LIBRARY_PATH="$PWD/libtorch/lib"
  cargo test --features torch --lib table::torch
  ```

  Upstream archive (114 MB, sha256
  `9fb883c4defb251733a068c6776bc9937e5a20543ed9d5d9c88a395c287a6b70`):
  `https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.15.0.zip`.
  The CI `torch-macos` job (macos-15) downloads the release asset, verifies the
  checksum and runs the same test module.
- **AMD ROCm**: no prebuilt `libtorch-shared-with-deps-2.15.0+rocm*` is
  published on the older ROCm archive directories; the 2.15.0 build is under
  `rocm10.0` (1.97 GB, not mirrored as a release asset):
  `https://download.pytorch.org/libtorch/rocm10.0/libtorch-shared-with-deps-2.15.0%2Brocm10.0.zip`.
  A PyTorch ROCm 10.0 wheel (`torch==2.15.0` from
  `https://download.pytorch.org/whl/rocm10.0`) also works with
  `LIBTORCH_USE_PYTORCH=1`. `Device::Cuda(0)` is the HIP device on either.
- `cargo check --features torch-download` is the alternative that lets
  `torch-sys` fetch/extract the upstream archive directly into
  `target/<profile>/build/torch-sys-*/out/libtorch`. It does not work for
  aarch64 macOS: `torch-sys` 0.27 looks for
  `torch-2.15.0-cp311-none-macosx_11_0_arm64.whl`, a filename PyPI does not
  publish (the wheels are `cp3xx-cp3xx-macosx_14_0_arm64`).
- **NVIDIA CUDA**: standalone LibTorch 2.15.0 archives are published for CUDA
  13.2 and 13.4 (checked 2026-12-20; ~1.83 GiB and ~1.89 GiB):
  `https://download.pytorch.org/libtorch/cu132/libtorch-shared-with-deps-2.15.0%2Bcu132.zip`
  and
  `https://download.pytorch.org/libtorch/cu134/libtorch-shared-with-deps-2.15.0%2Bcu134.zip`
  (there is no `cu130` / `cu128` 2.15.0 archive). A CUDA `torch==2.15.0` wheel
  with `LIBTORCH_USE_PYTORCH=1` also works. Neither CUDA source is CI-tested —
  the `torch` CI job links the CPU archive.
- For the CPU/CI setup above, do not use the CUDA Python wheel (1.1 GB extracted,
  CUDA libraries included) — use the CPU archive or a standalone CUDA archive
  above. Do not try to publish LibTorch to PyPI.
