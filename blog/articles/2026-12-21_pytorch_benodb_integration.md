# Integrating PyTorch Models with BenoDB v0.20.0: Zero-Copy DLPack, Snapshot-Pinned DataLoaders, and Rust Serving

*By Rick Albright · BenoDB v0.20.0 Technical Guide · [Tensor Stack](https://github.com/benolabsai/benodb/blob/main/docs/TENSOR_STACK.md) · [Tensor Interoperability](https://github.com/benolabsai/benodb/blob/main/docs/TENSOR_INTEROP.md) · [GitHub](https://github.com/benolabsai/benodb)*

---

**TL;DR:** BenoDB v0.20.0 exposes four boundaries for PyTorch workflows while keeping its default build and published Python wheels free of any C++ tensor runtime. In Python, `pip install "benodb[torch]"` enables zero-copy CPU DLPack interchange (`Table.write`, `Table.search`, `Table.search_batch`, `Table.to_torch`) and snapshot-pinned multi-worker loading via `benodb.torch.IcebergIterableDataset`. In Rust, optional Cargo features add pure-Rust Candle (`--features candle`) and LibTorch 2.15.0 (`--features torch`) adapters. The `safetensors` format carries model weights between runtimes, and standard Apache Arrow `FixedSizeList<Float32>` columns in Apache Iceberg tables carry the embeddings.

---

## 1. The Operational Problem in ML and Retrieval Pipelines

Machine learning teams that pair PyTorch with retrieval or feature pipelines usually end up moving vectors across multiple storage layers. Raw text and labels live in a data lake as Parquet or Iceberg tables. Computed embeddings get copied into a standalone vector database. Training jobs export a third snapshot to local disk so `DataLoader` workers read a consistent epoch.

Each extra copy carries operational cost. Storage doubles or triples across systems, every embedding backfill turns into a dual-write synchronization job, and background ingestion can cause epoch drift when worker processes scan different states of the same table. On top of storage overhead, tying vectors to a proprietary store locks data out of SQL engines such as DuckDB, Trino, and Apache Spark.

BenoDB keeps the source text, labels, metadata, and embedding vectors inside a single Apache Iceberg table backed by standard Parquet files. Starting in Python requires `pip install "benodb[torch]"` with zero external database daemons, no JVM, and no C++ tensor runtime linked into the wheel. This article covers every PyTorch integration boundary shipped in BenoDB v0.20.0, using the standard **AG News** dataset (`SetFit/ag_news`) and `sentence-transformers/all-MiniLM-L6-v2` embeddings, with exact copy semantics, measured outputs, and current limitations.

---

## 2. Dataset Choice: Why AG News

General PyTorch tutorials commonly start with `FashionMNIST`, `MNIST`, or `CIFAR-10` from `torchvision.datasets`. Those datasets fit convolutional vision examples, yet they leave text columns, SQL metadata filters, and embedding provenance untested.

For text classification and embedding pipelines, **AG News** is the established PyTorch standard. It holds 120,000 training and 7,600 test news articles across four balanced categories (`World`, `Sports`, `Business`, `Sci/Tech`) and served as the canonical `torchtext.datasets.AG_NEWS` tutorial corpus. Because `torchtext` has been deprecated and archived, this walkthrough loads the same corpus through Hugging Face `datasets` (`SetFit/ag_news`), which adds string labels (`label_text`) alongside integer class IDs (`0` to `3`).

Earlier BenoDB guides ([Graph RAG How-To](https://www.benolabsai.com/blog/rag-graph-howto/) and [Bring Your Own Iceberg](https://www.benolabsai.com/blog/bring-your-own-iceberg-zero-etl-lakehouse-search-over-existing-tables/)) use BEIR/SciFact to evaluate retrieval quality (nDCG and Recall@k). AG News serves a different purpose here: it is familiar to PyTorch practitioners, downloads quickly, and exercises zero-copy vector ingest, SQL-filtered search, batched query execution, snapshot-pinned `DataLoader` training, and checkpoint export in one script.

---

## 3. Architecture: Arrow, safetensors, PyTorch, and Candle

Discussions of tensor interoperability often conflate checkpoint formats, compute runtimes, and memory interchange layers. In BenoDB v0.20.0, those roles are separated strictly:

![BenoDB Tensor Interoperability Architecture](2026-12-21_pytorch_benodb_integration_architecture.svg)

<details>
<summary>Mermaid source</summary>

```mermaid
flowchart LR
    SF[("model.safetensors<br/>(checkpoint file)")]
    PT["PyTorch - Python<br/>torch + benodb[torch]"]
    TCH["PyTorch - Rust<br/>tch + LibTorch 2.15.0"]
    CND["Candle - Rust<br/>candle-core (opt-in)"]
    ARROW[("Apache Arrow<br/>FixedSizeList f32 / f64")]
    BDB[("BenoDB Iceberg Table<br/>Parquet + Puffin overlays")]

    SF <-->|safetensors.torch| PT
    SF <-->|Tensor::read/write_safetensors| TCH
    SF <-->|candle_core::safetensors| CND

    PT <-->|DLPack: CPU zero-copy| ARROW
    TCH <-->|copy + device staging| ARROW
    CND <-->|copy + device staging| ARROW
    ARROW <--> BDB
```

</details>

- **Apache Arrow is the data plane.** Vector columns are stored as `FixedSizeList<Float32>` (Candle also exports `FixedSizeList<Float64>`). Every runtime passes through the same Arrow ingest path, schema validation, dimension checks, and WAL commit sequence.
- **`safetensors` is the checkpoint format.** It stores an 8-byte header length, a JSON header of tensor names, dtypes, and shapes, and raw little-endian bytes with no pickle execution. Model architecture code, configuration, and tokenizers remain the responsibility of the consuming runtime.
- **PyTorch and Candle are the runtimes.** No direct in-memory bridge connects them. They exchange weights through `safetensors` files on disk, or embeddings through a BenoDB Iceberg table.
- **DLPack is the CPU zero-copy bridge.** The core crate defines `benodb::core::dlpack` covering `float32`, `float16`, `int64`, and `uint8` buffers on CPU.

### Selecting an integration boundary

| Workload | Recommended path | Install or build | Links LibTorch? | Arrow boundary behavior |
| :--- | :--- | :--- | :--- | :--- |
| Python training, evaluation, or embedding generation | `benodb[torch]` (`write`, `search`, `search_batch`, `to_torch`, `IcebergIterableDataset`) | `pip install "benodb[torch]"` | No (DLPack at runtime) | Zero-copy on contiguous CPU `float32` ingest and DLPack export; copies on device transfer or `copy=True` |
| Sharing model weights across Python and Rust | `safetensors` | Included with `benodb[torch]` (`safetensors>=0.4`), or `pip install safetensors` | No | Lazy mmap in Candle; copied into tensor storage in Python and `tch` |
| Rust service without a C++ runtime | Candle adapter (`write_candle_tensor_async`, `vector_search_candle_async`, `to_candle_tensors_async`) | `benodb = { version = "0.20", features = ["candle"] }` | No (pure Rust) | Copies once into owned storage, plus device transfer |
| Rust service already linking LibTorch | `tch` adapter (`write_tensor_async`, `vector_search_tensor_async`, `to_tensors_async`, `tensor_stream_async`) | `benodb = { version = "0.20", features = ["torch"] }` plus LibTorch 2.15.0 | Yes (~490 MB C++ ABI, opt-in) | Copies once into owned storage, plus device transfer |
| Low-level Rust zero-copy Arrow views | `benodb::core::dlpack` (`export_buffer`, `import_tensor`) | Default build | No | Zero-copy read-only borrowed slices on CPU |

---

## 4. Installation Matrix

BenoDB v0.20.0 wheels require **Python 3.11 or newer** because PyTorch 2.15 publishes no Python 3.10 wheels. The core wheel and companion connector packages share the `requires-python = ">=3.11"` floor and `abi3-py311` stable ABI.

### Python (`benodb[torch]`)

The `torch` extra installs `torch>=2.0,<3` and `safetensors>=0.4`. On Linux, PyPI distributes the CUDA build of `torch` (several GB). For CPU-only or AMD ROCm environments, install the matching `torch` wheel before installing `benodb[torch]`:

| Hardware | Command | Export device option |
| :--- | :--- | :--- |
| Linux, CPU only | `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && pip install "benodb[torch]"` | `to_torch(device="cpu")` |
| Linux, NVIDIA CUDA | `pip install "benodb[torch]"` | `to_torch(device="cuda")` |
| Linux, AMD ROCm 10.0 | `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/rocm10.0 && pip install "benodb[torch]"` | `to_torch(device="cuda")` or `device="rocm"` |
| macOS, Apple Silicon | `pip install "benodb[torch]"` | `to_torch(device="mps")` |

To run the complete walkthrough below, also install `datasets` and `sentence-transformers`:

```bash
pip install "benodb[torch]" datasets sentence-transformers
```

### Rust (Candle and `tch`)

- **Candle:** add `features = ["candle"]` for CPU, `["candle", "candle-cuda"]` for NVIDIA CUDA (requires a CUDA toolkit matching `cudarc 0.19.10` and the installed driver's PTX ceiling; verified on RTX 5070 Ti with CUDA 12.9), or `["candle", "candle-metal"]` on macOS Apple Silicon.
- **`tch` / LibTorch 2.15.0:** download the pinned archive and checksum from the [`libtorch-2.15.0` GitHub release](https://github.com/benolabsai/benodb/releases/tag/libtorch-2.15.0). Do not set `LIBTORCH_BYPASS_VERSION_CHECK`, because `torch-sys` 0.27 generates a version-specific C++ wrapper that fails to link or run on an ABI mismatch.

```bash
gh release download libtorch-2.15.0 --repo benolabsai/benodb \
    --pattern 'libtorch-shared-with-deps-2.15.0+cpu.zip*'
sha256sum -c libtorch-shared-with-deps-2.15.0+cpu.zip.sha256
unzip -q libtorch-shared-with-deps-2.15.0+cpu.zip
export LIBTORCH="$PWD/libtorch" LD_LIBRARY_PATH="$PWD/libtorch/lib"
cargo test --features torch --lib table::torch
```

On macOS arm64, fetch `libtorch-macos-arm64-2.15.0.zip*` and set `DYLD_LIBRARY_PATH`. On AMD ROCm, link `libtorch-shared-with-deps-2.15.0+rocm10.0.zip` or point `LIBTORCH_USE_PYTORCH=1` at a ROCm 10.0 `torch==2.15.0` wheel. `torch-sys` detects `libtorch_hip.so`, links `torch_hip` and `c10_hip`, and exposes the HIP device as `Device::Cuda(n)`.

---

## 5. Setup: Encoding AG News with PyTorch

The script uses `tempfile.TemporaryDirectory()` and `pathlib.Path(...).resolve().as_uri()` so it runs cleanly on Linux and macOS without hard-coded directory paths. We take the first 2,500 articles of the `SetFit/ag_news` test split: 2,000 rows populate the initial data snapshot (`snapshot=4` after table creation and two `set_property` metadata commits), and 500 rows are appended later in `snapshot=5` to verify snapshot isolation during training.

```python
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import torch
import torch.nn as nn
from datasets import load_dataset
from safetensors.torch import load_file, save_file
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader

import benodb as bdb
from benodb import _torch_tensor_to_arrow
from benodb.torch import IcebergIterableDataset

device = (
    "cuda"
    if torch.cuda.is_available()
    else (
        "mps"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else "cpu"
    )
)

ds = load_dataset("SetFit/ag_news", split="test")
n_init, n_append = 2000, 500
texts_all = list(ds["text"][: n_init + n_append])
labels_all = list(ds["label"][: n_init + n_append])
label_texts_all = list(ds["label_text"][: n_init + n_append])
class_names = ["World", "Sports", "Business", "Sci/Tech"]

encoder_name = "sentence-transformers/all-MiniLM-L6-v2"
t0 = time.perf_counter()
encoder = SentenceTransformer(encoder_name, device=device)
emb_cpu = (
    encoder.encode(
        texts_all,
        batch_size=128,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    .detach()
    .to("cpu", dtype=torch.float32)
    .contiguous()
)
dim = int(emb_cpu.shape[1])
print(f"Encoded {tuple(emb_cpu.shape)} float32 on {device} in {time.perf_counter() - t0:.2f}s")
```

Observed output on the test workstation (BenoDB `0.20.0`, PyTorch `2.14.1+cu130`, PyArrow `26.0.0`, NVIDIA CUDA GPU):

```text
benodb=0.20.0 torch=2.14.1+cu130 pyarrow=26.0.0 device=cuda
AG News loaded: total_split=7600, demo_init=2000, demo_append=500
Encoded torch.Size([2500, 384]) float32 on cuda in 1.11s (cpu contiguous=True)
```

---

## 6. Pattern 1: Zero-Copy CPU Tensor Ingest

Passing a contiguous CPU `float32` `torch.Tensor` to `table.write(tensor)` constructs the Arrow `FixedSizeList<Float32>` array over `pa.foreign_buffer(t.data_ptr(), rows * dim * 4, base=t)`. Earlier releases round-tripped tensors through a pandas DataFrame, which copied the payload twice and created `d` separate scalar columns. In v0.20.0, the tensor payload becomes a single `vector` column whose Arrow buffer points directly at the tensor allocation.

```python
with tempfile.TemporaryDirectory(prefix="benodb_torch_demo_") as tmp:
    work = Path(tmp).resolve()
    raw_table = bdb.Table((work / "ag_news_raw_vectors").as_uri())

    probe = emb_cpu[:16]
    arrow_arr = _torch_tensor_to_arrow(probe)
    print("arrow_ptr == tensor.data_ptr():", arrow_arr.flatten().buffers()[1].address == probe.data_ptr())

    raw_table.write(emb_cpu[:n_init])
    raw_table.commit()
    raw_table.wait_for_background_tasks()
    print(raw_table.columns, raw_table.to_arrow().num_rows)
```

```text
[Pattern 1] Zero-copy foreign_buffer check: arrow_ptr == tensor.data_ptr() -> True
[Pattern 1] raw_table schema columns=['vector'], rows=2000
```

Two lifetime rules apply to this boundary:

1. **Zero-copy ingest applies only up to the Arrow buffer.** Calling `commit()` still encodes the Parquet data file on disk and writes its own immutable storage representation.
2. **Do not mutate the tensor during `write()`.** Holding `base=t` keeps the underlying Python allocation alive until Arrow releases the array, yet Arrow assumes the bytes remain immutable. Non-CPU or non-contiguous tensors are copied through `.detach().cpu().contiguous()` before Arrow wraps them.

---

## 7. Pattern 2: Full-Schema Tables and Persistent Embedding Provenance

Most production tables carry structured metadata, source text, and embedding vectors together. Keeping canonical `text` inside the Iceberg table avoids rewriting text rows when upgrading embedding models later: a new model can populate a parallel vector column or detached overlay while leaving the source rows intact.

In BenoDB v0.20.0, persistent embedding provenance is recorded in Iceberg table properties (`benodb.embedding.model`, `benodb.embedding.dim`, and optional `provider`, `endpoint`, and `query_prefix` keys) through `table.set_property(...)`. Downstream readers in Spark, Trino, and PyIceberg can inspect those properties directly from table metadata.

```python
schema = pa.schema(
    [
        ("id", pa.int64()),
        ("label", pa.int64()),
        ("label_text", pa.string()),
        ("text", pa.string()),
        ("embedding", pa.list_(pa.float32(), dim)),
    ]
)
rich_table = bdb.Table.create((work / "ag_news_articles").as_uri(), schema)
rich_table.set_property("benodb.embedding.model", encoder_name)
rich_table.set_property("benodb.embedding.dim", str(dim))

init_batch = pa.table(
    {
        "id": pa.array(range(n_init), pa.int64()),
        "label": pa.array(labels_all[:n_init], pa.int64()),
        "label_text": pa.array(label_texts_all[:n_init], pa.string()),
        "text": pa.array(texts_all[:n_init], pa.string()),
        "embedding": _torch_tensor_to_arrow(emb_cpu[:n_init]),
    }
)
rich_table.write_arrow(init_batch)
rich_table.commit()
rich_table.wait_for_background_tasks()
snap_v1 = rich_table.snapshot_version()
print(snap_v1, rich_table.stats())
```

```text
[Pattern 2] rich_table committed snapshot=4, rows=2000, properties={'benodb.embedding.model': 'sentence-transformers/all-MiniLM-L6-v2', 'benodb.embedding.dim': '384', ...}
```

Note the distinction between the two Python APIs in v0.20.0. `table.define_embedding(col, model=...)` registers an in-memory Python config for auto-vectorization during subsequent `write()` calls. Persisting `benodb.embedding.model` and `benodb.embedding.dim` into Iceberg metadata requires `table.set_property(...)`, as shown above (see [issue #186](https://github.com/benolabsai/benodb/issues/186) for a proposed ergonomic Python helper).

---

## 8. Pattern 3: Single and Batched Tensor Search with SQL Filters

`table.search()` accepts a single 1-D PyTorch tensor, and `table.search_batch()` accepts a 2-D `(B, d)` query matrix. For a contiguous CPU `float32` tensor, `_coerce_query_matrix` passes a zero-copy `.numpy()` view into the Rust engine and executes concurrent top-k scoring.

```python
query_texts = [
    "central bank interest rate inflation earnings",
    "championship playoff final goal coach",
    "semiconductor chip software cybersecurity AI",
]
q_emb = (
    encoder.encode(
        query_texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    .detach()
    .cpu()
    .to(torch.float32)
    .contiguous()
)

single_hits = rich_table.search(
    "embedding",
    q_emb[0],
    k=3,
    filter="label_text = 'Business'",
    columns=["id", "label_text", "text"],
)

batch_hits = rich_table.search_batch("embedding", q_emb, k=3, max_concurrent=4)
```

```text
[Pattern 3] Single filtered search top-3 (Business):
  id=1450 [Business] Bank sits tight on rates as house price inflation eases off By Malcolm Moore, Economi...
  id=651 [Business] Dollar General earnings up 19 percent CHICAGO (CBS.MW) - Discount retailer Dollar Gen...
  id=1861 [Business] US August Inflation Mild, Job Claims Rise  WASHINGTON (Reuters) - U.S. consumer price...
[Pattern 3] Batched search (3 x 384) returned 3 DataFrames in 23.0 ms
  q[0] top-3 ids=[1450, 651, 1861] classes=['Business', 'Business', 'Business']
  q[1] top-3 ids=[1553, 134, 1812] classes=['Sports', 'Sports', 'Sports']
  q[2] top-3 ids=[1833, 1955, 6] classes=['Sci/Tech', 'Sci/Tech', 'Sci/Tech']
```

All three batched queries return top-3 results strictly inside their corresponding AG News categories (`Business`, `Sports`, `Sci/Tech`) in 23.0 ms total across the 2,000-row table.

---

## 9. Pattern 4: Zero-Copy DLPack Export (`Table.to_torch`)

`table.to_torch()` exports columns as a dict of PyTorch tensors by requesting DLPack capsules from `self._inner.to_dlpack_tensors(...)` and wrapping each capsule with `torch.utils.dlpack.from_dlpack`. For supported CPU types (`float32`, `float16`, `int64`, `uint8`), the default (`copy=False`) aliases the scan's read-only Arrow buffers with zero data copy.

```python
exported_zc = rich_table.to_torch(columns=["id", "label", "embedding"], copy=False)
exported_cp = rich_table.to_torch(columns=["embedding"], copy=True)

print("copy has distinct ptr:", exported_zc["embedding"].data_ptr() != exported_cp["embedding"].data_ptr())
print("round-trip max err:", (exported_zc["embedding"] - emb_cpu[:n_init]).abs().max().item())

if device != "cpu":
    exported_dev = rich_table.to_torch(columns=["embedding"], device=device)
    print("staged on:", exported_dev["embedding"].device, tuple(exported_dev["embedding"].shape))
```

```text
[Pattern 4] to_torch(copy=False): shape=(2000, 384) dtype=torch.float32 device=cpu copy_has_new_ptr=True
[Pattern 4] to_torch(device='cuda'): device=cuda:0 shape=(2000, 384)
[Pattern 4] Round-trip max |exported - original| = 0.0e+00
```

Because Arrow buffers are shared immutably and may be memory-mapped, callers must treat `copy=False` tensors as read-only and request `copy=True` before in-place modification. Passing `device="cuda"`, `device="mps"`, `device="rocm"` (aliased to `"cuda"`), or `device="xpu"` performs a copy after the CPU DLPack capsule is wrapped. Columns outside the DLPack type set (such as `float64` or `int32`) fall back to PyArrow's numpy view.

---

## 10. Pattern 5: Snapshot-Pinned Multi-Worker `DataLoader` Training

Concurrent writes create a common reproducibility bug in lakehouse training loops: when ETL jobs commit new rows mid-epoch, parallel `DataLoader` workers can read inconsistent views of the dataset, yielding duplicate or missing rows.

`benodb.torch.IcebergIterableDataset` prevents that drift by capturing a single Iceberg manifest version when constructed. Each `DataLoader` worker opens its own handle to the URI, pins that snapshot version, and shards scan batches by batch index (`index % num_workers == worker_id`). Every row in the pinned snapshot is yielded once per epoch across workers.

To verify this behavior, we instantiate `IcebergIterableDataset` pinned to `snapshot=4` (2,000 rows), immediately commit 500 additional rows as `snapshot=5` (2,500 rows total), and train a 4-class linear probe (`nn.Linear(384, 4)`) across 5 epochs with two spawned worker processes:

```python
dataset = IcebergIterableDataset(
    rich_table.uri,
    snapshot_version=snap_v1,
    columns=["id", "label", "embedding"],
)

append_batch = pa.table(
    {
        "id": pa.array(range(n_init, n_init + n_append), pa.int64()),
        "label": pa.array(labels_all[n_init : n_init + n_append], pa.int64()),
        "label_text": pa.array(label_texts_all[n_init : n_init + n_append], pa.string()),
        "text": pa.array(texts_all[n_init : n_init + n_append], pa.string()),
        "embedding": _torch_tensor_to_arrow(emb_cpu[n_init : n_init + n_append]),
    }
)
rich_table.write_arrow(append_batch)
rich_table.commit()

# Always use spawn: BenoDB owns a Tokio runtime, so fork is unsupported.
loader = DataLoader(
    dataset,
    batch_size=None,
    num_workers=2,
    multiprocessing_context="spawn",
)

torch.manual_seed(42)
head = nn.Linear(dim, 4).to(device)
opt = torch.optim.AdamW(head.parameters(), lr=5e-2, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(1, 6):
    seen_ids, total_loss, total_n = [], 0.0, 0
    head.train()
    for batch in loader:
        x = batch["embedding"].to(device)
        y = batch["label"].to(device)
        seen_ids.extend(batch["id"].tolist())
        opt.zero_grad()
        loss = loss_fn(head(x), y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * y.size(0)
        total_n += y.size(0)
    print(f"epoch {epoch}: seen={len(seen_ids)} unique={len(set(seen_ids))} loss={total_loss/total_n:.4f}")

rich_table.unpin()
eval_t = rich_table.to_torch(filter=f"id >= {n_init}", columns=["label", "embedding"], device=device)
head.eval()
with torch.no_grad():
    acc = (head(eval_t["embedding"]).argmax(dim=-1) == eval_t["label"]).float().mean().item()
print(f"held-out accuracy on snapshot 5 delta (500 rows): {acc*100:.1f}%")
```

```text
[Pattern 5] Concurrent writer committed snapshot=5, head_rows=2500 (dataset pinned to 4)
  epoch 1: seen_rows=2000 (unique=2000) loss=1.3030
  epoch 2: seen_rows=2000 (unique=2000) loss=0.9940
  epoch 3: seen_rows=2000 (unique=2000) loss=0.7757
  epoch 4: seen_rows=2000 (unique=2000) loss=0.6296
  epoch 5: seen_rows=2000 (unique=2000) loss=0.5351
[Pattern 5] Held-out eval on appended 500 rows (id >= 2000): accuracy=84.0%
```

Every epoch scanned exactly 2,000 unique rows from `snapshot=4` while the table head stood at 2,500 rows in `snapshot=5`. After unpinning, evaluating the trained head directly against the 500 newly appended rows with a SQL filter (`id >= 2000`) measured 84.0% accuracy.

---

## 11. Pattern 6: Cross-Runtime Checkpoint and Serving with `safetensors`, Candle, and `tch`

Teams frequently train models in Python and deploy inference or search services in Rust. Saving model weights with `safetensors` produces a single pickle-free file readable by both Python and Rust, while the BenoDB Iceberg table carries the embeddings across runtimes without conversion code.

```python
ckpt_path = work / "ag_news_head.safetensors"
state = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
save_file(
    state,
    str(ckpt_path),
    metadata={"encoder": encoder_name, "dim": str(dim), "classes": ",".join(class_names)},
)
reloaded = load_file(str(ckpt_path), device="cpu")
print(ckpt_path.stat().st_size, sorted(reloaded.keys()), tuple(reloaded["weight"].shape))
```

```text
[Pattern 6] Saved ag_news_head.safetensors (6416 bytes), keys=['bias', 'weight'], weight_shape=(4, 384)
```

On the Rust side, two opt-in Cargo adapters consume that checkpoint and read or write the same Iceberg table.

### Candle (`--features candle`)

Candle is pure Rust and carries no C++ ABI dependency. `candle-core` 0.11 already depends on `safetensors` 0.8, and `VarBuilder::from_mmaped_safetensors` maps checkpoint tensors lazily:

```rust
use benodb::Table;
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

let device = Device::new_metal(0).unwrap_or(Device::Cpu); // or Device::new_cuda(0)
let vb = unsafe {
    VarBuilder::from_mmaped_safetensors(&["ag_news_head.safetensors"], DType::F32, &device)?
};
// Construct your model from `vb` and produce a (rows, dim) Candle Tensor `vectors`.

let table = Table::new_async("file:///path/to/ag_news_articles".into()).await?;
table.write_candle_tensor_async(None, "embedding", &vectors).await?;
table.commit_async().await?;

let hits = table
    .vector_search_candle_async("embedding", &query, 10, None, 4)
    .await?;
```

### `tch` / LibTorch 2.15.0 (`--features torch`)

When a Rust binary already links LibTorch 2.15.0, the `tch` adapter provides four async methods, including snapshot-pinned coalesced batch streaming via `tensor_stream_async`:

```rust
use benodb::Table;
use tch::{Device, Tensor};

let _weights = Tensor::read_safetensors("ag_news_head.safetensors")?;
let table = Table::new_async("file:///path/to/ag_news_articles".into()).await?;

let _tensors = table
    .to_tensors_async(None, Some(&["id", "embedding"]), Device::Mps) // or Device::Cuda(0)
    .await?;

let _stream = table
    .tensor_stream_async(Some(2), None, Some(&["id", "embedding"]), 256)
    .await?;
```

Both Rust adapters copy values once at the Arrow boundary. For `tch`, `Tensor::f_from_blob` exposes no deleter hook to tie a borrowed CPU tensor to an Arrow buffer's lifetime, so the adapter copies into torch-owned storage. For low-level Rust callers that require zero-copy read-only views, use `benodb::core::dlpack::export_buffer` and `import_tensor` from the default build.

---

## 12. Copy Semantics, Limitations, and CI Coverage

| Path | Copies | Mechanism |
| :--- | :--- | :--- |
| Arrow to Python `torch` (CPU, `f32`, `f16`, `i64`, `u8`) | None | DLPack capsule aliases read-only Arrow buffer |
| Python `torch` (contiguous CPU `f32`) to Arrow | None at ingest | `pa.foreign_buffer` over tensor storage; Parquet encoding runs on `commit()` |
| Python `torch` on GPU/MPS to Arrow | One | `.cpu()` host transfer prior to DLPack |
| Arrow to Python `torch` on `cuda`, `mps`, `rocm`, or `xpu` | One | DLPack capsules are CPU-only; `.to(device)` copies |
| Arrow and Candle (any device) | One plus device transfer | Adapter owns staging |
| Arrow and `tch` (any device) | One plus device transfer | `f_from_blob` has no deleter hook |
| `safetensors` to runtime | mmap or copy | Candle `MmapedSafetensors` maps lazily; Python and `tch` loaders copy |

The current implementation has several limitations worth stating plainly:

- **Data-interchange boundary only:** BenoDB does not hold tensors resident on a GPU, TPU, or Metal device. Accelerator tensors passed to Python, Candle, or `tch` are staged through CPU memory at the Arrow boundary.
- **No null support in Rust tensor adapters:** Candle and `tch` reject columns containing nulls because tensors lack a null bitmap and filling nulls with zero would silently alter table values.
- **`spawn` start method required:** `DataLoader` workers using `IcebergIterableDataset` must pass `multiprocessing_context="spawn"` because the engine owns a Tokio runtime; `fork` is unsupported.
- **LibTorch version pin:** `tch` 0.27 requires LibTorch 2.15.0 exactly.
- **Snapshot sharding unit:** `IcebergIterableDataset` currently shards by scan batch index; row-group-aligned sharding is left to future work.
- **CI test coverage in v0.20.0:**
  - Rust `tch` CPU (`torch` job) and macOS arm64 (`torch-macos` job) run in CI against the `libtorch-2.15.0` release assets. GitHub's paravirtualized `macos-15` runner lacks Metal 2.0, so the torch MPS probe skips there, while the `metal` CI job runs Candle's Metal test on a Metal device.
  - `candle-cuda` is verified on RTX 5070 Ti with CUDA 12.9, with no hosted CUDA CI job yet.
  - AMD ROCm (`rocm10.0`) is wired through `torch-sys` HIP detection and documented, yet it is not CI-tested on AMD hardware.
  - The Python PyTorch suite (`test_torch_interop.py`, `test_torch_dlpack.py`) runs locally on CPU; no hosted CI job installs Python `torch` today.

---

## See Also

- [Tensor Stack: PyTorch, safetensors, and Candle](https://github.com/benolabsai/benodb/blob/main/docs/TENSOR_STACK.md)
- [Tensor Interoperability Reference](https://github.com/benolabsai/benodb/blob/main/docs/TENSOR_INTEROP.md)
- [LibTorch 2.15.0 Release Assets](https://github.com/benolabsai/benodb/releases/tag/libtorch-2.15.0)
- [Python Vector API](https://github.com/benolabsai/benodb/blob/main/docs/PYTHON_VECTOR_API.md)
- [Installation Guide](https://github.com/benolabsai/benodb/blob/main/docs/INSTALLATION.md)
