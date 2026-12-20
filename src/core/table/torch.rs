// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Native PyTorch (`tch`) tensor adapter (issue #138).
//!
//! Behind `--features torch` (`tch` 0.27 against LibTorch 2.15): the default
//! build, `--features java` and the published wheels never link LibTorch. Point
//! the build at a LibTorch distribution with `LIBTORCH=/path/to/libtorch` (or
//! use `--features torch-download` to fetch the matching CPU distribution).
//!
//! Mirrors the Candle adapter ([`candle`](crate::core::table::candle)) and goes
//! through the fallible `tch::Tensor::f_*` API only (`TchError` maps to
//! `anyhow::Error`, per `NO_PANIC_POLICY.md`):
//!
//! * [`Table::write_tensor_async`] — rank-2 `(B, d)` tensor into a vector
//!   column, with an optional rank-1 `id` tensor;
//! * [`Table::vector_search_tensor_async`] — rank-1 `(d,)` or rank-2 `(B, d)`
//!   query through `vector_search_batch_async`;
//! * [`Table::to_tensors_async`] — columns as `tch::Tensor`s (vector columns
//!   rank 2 `(rows, d)`, primitive columns rank 1) on the requested device;
//! * [`Table::tensor_stream_async`] — snapshot-pinned coalesced `RecordBatch`
//!   stream for Rust training loops.
//!
//! `tch::Tensor::f_from_blob` has no deleter hook, so a zero-copy CPU tensor
//! cannot be tied to the Arrow batch allocation's lifetime; export copies once
//! into torch-owned storage (same trade-off as the Candle adapter). The
//! zero-copy tensor boundary is DLPack: `crate::core::dlpack` and
//! `Table::to_dlpack_tensors`.
//!
//! Tensors may live on any device the linked LibTorch distribution exposes:
//! `Device::Cuda(n)` (the HIP device when LibTorch is a ROCm build) and
//! `Device::Mps` on Apple Silicon. Ingest and search stage the tensor to the
//! CPU first; [`Table::to_tensors_async`] stages the exported copy onto the
//! requested device.

use anyhow::{bail, Context, Result};
use arrow::array::{Array, FixedSizeListArray, Float32Array, Float64Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use futures::stream::BoxStream;
use std::collections::HashMap;
use std::sync::Arc;
use tch::{Device, Kind, Tensor};

use crate::core::planner::FilterExpr;
use crate::core::search::rrf::ScoredResult;
use crate::core::table::read::coalesce_record_batch_stream;
use crate::core::table::Table;

/// Column name used when `write_tensor_async` receives an id tensor.
pub const TORCH_ID_COLUMN: &str = "id";

fn torch_err(e: tch::TchError, what: &str) -> anyhow::Error {
    anyhow::anyhow!("{what}: {e}")
}

/// Stage a tensor on the CPU as contiguous float32 (copies when the input is
/// on another device or another dtype).
fn to_cpu_f32(tensor: &Tensor, what: &str) -> Result<Tensor> {
    let t = tensor
        .f_to_device(Device::Cpu)
        .map_err(|e| torch_err(e, what))?;
    let t = t.f_to_kind(Kind::Float).map_err(|e| torch_err(e, what))?;
    t.f_contiguous().map_err(|e| torch_err(e, what))
}

/// Copy a tensor's float32 values into a Vec (staging to CPU/float32 first).
fn tensor_to_f32_vec(tensor: &Tensor, what: &str) -> Result<(Vec<f32>, Vec<i64>)> {
    let t = to_cpu_f32(tensor, what)?;
    let shape = t.size();
    let numel = t.numel();
    let mut out = vec![0f32; numel];
    t.f_copy_data(&mut out, numel)
        .map_err(|e| torch_err(e, what))?;
    Ok((out, shape))
}

/// Copy a rank-1 tensor's int64 values (staging to CPU/int64 first).
fn tensor_to_i64_vec(tensor: &Tensor, what: &str) -> Result<(Vec<i64>, Vec<i64>)> {
    let t = tensor
        .f_to_device(Device::Cpu)
        .map_err(|e| torch_err(e, what))?;
    let t = t.f_to_kind(Kind::Int64).map_err(|e| torch_err(e, what))?;
    let t = t.f_contiguous().map_err(|e| torch_err(e, what))?;
    let shape = t.size();
    let numel = t.numel();
    let mut out = vec![0i64; numel];
    t.f_copy_data(&mut out, numel)
        .map_err(|e| torch_err(e, what))?;
    Ok((out, shape))
}

impl Table {
    /// Append a `(B, d)` tensor as one vector column.
    ///
    /// `ids` is optional; when present it must be a rank-1 tensor of length `B`
    /// and is written to the [`TORCH_ID_COLUMN`] column as `Int64`. Non-CPU
    /// tensors are staged to the CPU and non-float32 tensors are converted
    /// (both copy). Ingest goes through the engine's Arrow write path, so
    /// schema validation, dimension checks, WAL durability and resource gates
    /// are the same as any other write.
    pub async fn write_tensor_async(
        &self,
        ids: Option<&Tensor>,
        vec_col: &str,
        vectors: &Tensor,
    ) -> Result<()> {
        let (flat, dims) = tensor_to_f32_vec(vectors, "vector tensor")?;
        let (batch, dim) = match dims.as_slice() {
            [b, d] => (*b, *d),
            _ => bail!("vector tensor must be rank 2 (B, d), got shape {dims:?}"),
        };
        if batch <= 0 || dim <= 0 {
            bail!("vector tensor must have a nonzero batch and dimension, got {dims:?}");
        }
        let (batch, dim) = (batch as usize, dim as usize);
        if flat.len() != batch * dim {
            bail!(
                "vector tensor shape {dims:?} describes {} values but yielded {}",
                batch * dim,
                flat.len()
            );
        }

        let values = Float32Array::from(flat);
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let list = FixedSizeListArray::try_new(item, dim as i32, Arc::new(values), None)
            .with_context(|| format!("vector column {vec_col} could not be built"))?;

        let mut fields = Vec::with_capacity(2);
        let mut arrays: Vec<Arc<dyn Array>> = Vec::with_capacity(2);
        if let Some(ids) = ids {
            let (id_values, id_shape) = tensor_to_i64_vec(ids, "id tensor")?;
            if id_shape != [batch as i64] {
                bail!("id tensor must be rank 1 with length {batch}, got shape {id_shape:?}");
            }
            fields.push(Field::new(TORCH_ID_COLUMN, DataType::Int64, false));
            arrays.push(Arc::new(Int64Array::from(id_values)));
        }
        fields.push(Field::new(vec_col, list.data_type().clone(), false));
        arrays.push(Arc::new(list));

        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema, arrays)
            .with_context(|| format!("record batch for column {vec_col} could not be built"))?;
        self.write_async(vec![batch]).await
    }

    /// Vector search from a PyTorch query tensor.
    ///
    /// A rank-1 `(d,)` query returns one result list; a rank-2 `(B, d)` query
    /// returns one list per row, in query order. Semantics match
    /// [`Table::vector_search_batch_async`].
    pub async fn vector_search_tensor_async(
        &self,
        column: &str,
        query: &Tensor,
        k: usize,
        filter: Option<FilterExpr>,
        max_concurrent: usize,
    ) -> Result<Vec<Vec<ScoredResult>>> {
        if k == 0 {
            bail!("k must be at least 1");
        }
        let (flat, dims) = tensor_to_f32_vec(query, "query tensor")?;
        let (batch, dim) = match dims.as_slice() {
            [d] => (1i64, *d),
            [b, d] => (*b, *d),
            _ => bail!("query tensor must be rank 1 (d,) or rank 2 (B, d), got shape {dims:?}"),
        };
        if batch <= 0 || dim <= 0 {
            bail!("query tensor must have a nonzero batch and dimension, got {dims:?}");
        }
        let (batch, dim) = (batch as usize, dim as usize);
        if flat.len() != batch * dim {
            bail!(
                "query tensor shape {dims:?} describes {} values but yielded {}",
                batch * dim,
                flat.len()
            );
        }
        self.vector_search_batch_async(column, &flat, batch, k, filter, max_concurrent)
            .await
    }

    /// Export the table's columns as PyTorch tensors (issue #138).
    ///
    /// Vector columns become rank-2 `(rows, d)` float32/float64 tensors and
    /// primitive columns become rank-1 tensors (`f32`, `f64`, `i64`, `i32`,
    /// `u8`). Nulls are rejected rather than zero-filled (a torch tensor has no
    /// null bitmap). Values are copied once into torch-owned storage and staged
    /// on `device` (`f_to_device`); pass `Device::Cpu` to avoid staging.
    pub async fn to_tensors_async(
        &self,
        filter: Option<&str>,
        columns: Option<&[&str]>,
        device: Device,
    ) -> Result<HashMap<String, Tensor>> {
        let batches = self.read_async(filter, None, columns).await?;
        let Some(first) = batches.first() else {
            return Ok(HashMap::new());
        };
        let schema = first.schema();
        let merged = arrow::compute::concat_batches(&schema, &batches)
            .context("record batches could not be concatenated for torch export")?;
        let mut out = HashMap::with_capacity(merged.num_columns());
        for (index, field) in schema.fields().iter().enumerate() {
            let col = merged.column(index);
            let tensor = column_to_tensor(col, field)?;
            let tensor = tensor.f_to_device(device).map_err(|e| {
                torch_err(
                    e,
                    &format!("column {} could not be staged on {device:?}", field.name()),
                )
            })?;
            out.insert(field.name().clone(), tensor);
        }
        Ok(out)
    }

    /// Snapshot-pinned stream of coalesced `RecordBatch`es for Rust training
    /// loops (#138).
    ///
    /// `version = Some(v)` reads the manifest version pinned by
    /// [`Table::at_version_owned`]; `None` reads the table head. `batch_size`
    /// coalesces the scanner's small batches (0 or 1 leaves them untouched).
    pub async fn tensor_stream_async(
        &self,
        version: Option<u64>,
        filter: Option<&str>,
        columns: Option<&[&str]>,
        batch_size: usize,
    ) -> Result<BoxStream<'static, Result<RecordBatch>>> {
        let pinned: Table = match version {
            Some(v) => self.at_version_owned(v).await?,
            None => self.clone(),
        };
        let stream = pinned.read_stream_async(filter, None, columns).await?;
        Ok(coalesce_record_batch_stream(stream, batch_size))
    }
}

/// Build a `tch::Tensor` from one Arrow column (copies once; nulls rejected).
fn column_to_tensor(array: &Arc<dyn Array>, field: &Field) -> Result<Tensor> {
    let name = field.name();
    if array.null_count() != 0 {
        bail!(
            "column {name} contains nulls; a torch tensor has no null bitmap, so export would have to invent values"
        );
    }
    let rows = array.len() as i64;
    match field.data_type() {
        DataType::Float32 => {
            let values = downcast::<Float32Array>(array, name)?;
            set_shape(
                Tensor::f_from_slice(values.values()).map_err(|e| torch_err(e, name))?,
                &[rows],
            )
        }
        DataType::Float64 => {
            let values = downcast::<Float64Array>(array, name)?;
            set_shape(
                Tensor::f_from_slice(values.values()).map_err(|e| torch_err(e, name))?,
                &[rows],
            )
        }
        DataType::Int64 => {
            let values = downcast::<Int64Array>(array, name)?;
            set_shape(
                Tensor::f_from_slice(values.values()).map_err(|e| torch_err(e, name))?,
                &[rows],
            )
        }
        DataType::Int32 => {
            let values = downcast::<arrow::array::Int32Array>(array, name)?;
            set_shape(
                Tensor::f_from_slice(values.values()).map_err(|e| torch_err(e, name))?,
                &[rows],
            )
        }
        DataType::UInt8 => {
            let values = downcast::<arrow::array::UInt8Array>(array, name)?;
            set_shape(
                Tensor::f_from_slice(values.values()).map_err(|e| torch_err(e, name))?,
                &[rows],
            )
        }
        DataType::FixedSizeList(item, size) => {
            let list = array
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .with_context(|| {
                    format!("vector column {name} did not downcast to FixedSizeListArray")
                })?;
            if list.value_length() != *size {
                bail!(
                    "vector column {name} changed dimension: {} vs {size}",
                    list.value_length()
                );
            }
            if *size <= 0 {
                bail!("vector column {name} has a non-positive dimension {size}");
            }
            match item.data_type() {
                DataType::Float32 => {
                    let mut flat: Vec<f32> = Vec::with_capacity(list.len() * *size as usize);
                    for row in 0..list.len() {
                        let row_values = list.value(row);
                        let values = row_values
                            .as_any()
                            .downcast_ref::<Float32Array>()
                            .with_context(|| {
                                format!("vector column {name} row {row} is not float32")
                            })?;
                        flat.extend_from_slice(values.values());
                    }
                    set_shape(
                        Tensor::f_from_slice(&flat).map_err(|e| torch_err(e, name))?,
                        &[rows, *size as i64],
                    )
                }
                DataType::Float64 => {
                    let mut flat: Vec<f64> = Vec::with_capacity(list.len() * *size as usize);
                    for row in 0..list.len() {
                        let row_values = list.value(row);
                        let values = row_values
                            .as_any()
                            .downcast_ref::<Float64Array>()
                            .with_context(|| {
                                format!("vector column {name} row {row} is not float64")
                            })?;
                        flat.extend_from_slice(values.values());
                    }
                    set_shape(
                        Tensor::f_from_slice(&flat).map_err(|e| torch_err(e, name))?,
                        &[rows, *size as i64],
                    )
                }
                other => bail!(
                    "vector column {name} element type {other}; the torch adapter supports float32 and float64 vectors"
                ),
            }
        }
        other => bail!(
            "column {name} has type {other}; the torch adapter supports float32/float64, int32/int64, uint8, and float vector columns"
        ),
    }
}

fn downcast<'a, T: Array + 'static>(array: &'a Arc<dyn Array>, name: &str) -> Result<&'a T> {
    array
        .as_any()
        .downcast_ref::<T>()
        .with_context(|| format!("column {name} has an unexpected Arrow array type"))
}

/// Reshape a freshly built 1-D tensor into `shape` (fallible; length must match).
fn set_shape(tensor: Tensor, shape: &[i64]) -> Result<Tensor> {
    tensor
        .f_reshape(shape)
        .map_err(|e| torch_err(e, "tensor reshape"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field as ArrowField;
    use futures::StreamExt;
    use tempfile::tempdir;

    fn schema(dim: usize) -> Arc<Schema> {
        let item = Arc::new(ArrowField::new("item", DataType::Float32, false));
        Arc::new(Schema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new(
                "embedding",
                DataType::FixedSizeList(item, dim as i32),
                false,
            ),
        ]))
    }

    fn f32_tensor(values: &[f32], shape: &[i64]) -> Tensor {
        Tensor::f_from_slice(values)
            .expect("tensor")
            .f_reshape(shape)
            .expect("reshape")
    }

    #[tokio::test]
    async fn torch_write_export_and_search_round_trip() {
        let dir = tempdir().unwrap();
        let uri = format!("file://{}", dir.path().to_str().unwrap());
        let table = Table::create_async(uri, schema(3)).await.expect("table");

        let ids = Tensor::f_from_slice(&[7i64, 8, 9, 10]).expect("ids");
        let values: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        let vectors = f32_tensor(&values, &[4, 3]);
        table
            .write_tensor_async(Some(&ids), "embedding", &vectors)
            .await
            .expect("write");
        table.commit_async().await.expect("commit");

        let exported = table
            .to_tensors_async(None, Some(&["id", "embedding"]), Device::Cpu)
            .await
            .expect("export");
        let embedding = exported.get("embedding").expect("embedding column");
        assert_eq!(embedding.size(), vec![4, 3]);
        let (flat, _) = tensor_to_f32_vec(embedding, "embedding").unwrap();
        assert_eq!(flat, values);

        let id = exported.get("id").expect("id column");
        assert_eq!(id.size(), vec![4]);
        assert_eq!(id.f_kind().unwrap(), Kind::Int64);
        let mut id_values = vec![0i64; 4];
        id.f_copy_data(&mut id_values, 4).unwrap();
        assert_eq!(id_values, vec![7, 8, 9, 10]);

        // Rank-2 and rank-1 searches agree.
        let query = f32_tensor(&values[..3], &[1, 3]);
        let one = table
            .vector_search_tensor_async("embedding", &query, 2, None, 1)
            .await
            .expect("rank 2 search");
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].len(), 2);

        let rank_1 = f32_tensor(&values[..3], &[3]);
        let two = table
            .vector_search_tensor_async("embedding", &rank_1, 2, None, 1)
            .await
            .expect("rank 1 search");
        assert_eq!(two.len(), 1);

        assert_eq!(two[0][0].row_id, one[0][0].row_id);
    }

    /// Accelerator tensors are accepted and staged through the CPU. Probes
    /// `Device::Cuda(0)` (NVIDIA CUDA or AMD ROCm, whichever the linked
    /// LibTorch exposes) and `Device::Mps` (Apple Silicon); a CPU-only
    /// LibTorch, as in the Linux CI job, skips both.
    #[tokio::test]
    async fn torch_accelerator_tensors_stage_through_cpu() {
        let mut devices: Vec<(&str, Device)> = Vec::new();
        if Tensor::f_zeros(&[1i64][..], (Kind::Float, Device::Cuda(0))).is_ok() {
            devices.push(("cuda/rocm", Device::Cuda(0)));
        }
        if Tensor::f_zeros(&[1i64][..], (Kind::Float, Device::Mps)).is_ok() {
            devices.push(("mps", Device::Mps));
        }
        if devices.is_empty() {
            return;
        }
        let dim = 4usize;
        let rows = 8usize;
        let values: Vec<f32> = (0..rows * dim).map(|i| i as f32 * 0.25).collect();
        for (label, device) in devices {
            let dir = tempdir().unwrap();
            let uri = format!("file://{}", dir.path().to_str().unwrap());
            let table = Table::create_async(uri, schema(dim)).await.expect("table");

            let vectors = f32_tensor(&values, &[rows as i64, dim as i64])
                .f_to_device(device)
                .expect("vectors to device");
            let ids_vec: Vec<i64> = (0..rows as i64).collect();
            let ids = Tensor::f_from_slice(&ids_vec)
                .expect("ids")
                .f_to_device(device)
                .expect("ids to device");
            table
                .write_tensor_async(Some(&ids), "embedding", &vectors)
                .await
                .expect("accelerator write stages to cpu");
            table.commit_async().await.expect("commit");

            // Export onto the same device: the tensors come back there.
            let exported = table
                .to_tensors_async(None, Some(&["id", "embedding"]), device)
                .await
                .expect("export");
            let embedding = exported.get("embedding").expect("embedding");
            assert_eq!(embedding.device(), device);
            assert_eq!(embedding.size(), vec![rows as i64, dim as i64]);
            let (flat, _) = tensor_to_f32_vec(embedding, "embedding").unwrap();
            assert_eq!(flat, values);

            let query = f32_tensor(&values[..dim], &[dim as i64])
                .f_to_device(device)
                .expect("query to device");
            let hits = table
                .vector_search_tensor_async("embedding", &query, 2, None, 1)
                .await
                .expect("accelerator query stages to cpu");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].len(), 2);
            eprintln!("{label}: write, export, and search staged through CPU");
        }
    }

    #[tokio::test]
    async fn tensor_stream_is_snapshot_pinned_and_coalesced() {
        let dir = tempdir().unwrap();
        let uri = format!("file://{}", dir.path().to_str().unwrap());
        let table = Table::create_async(uri, schema(2)).await.expect("table");

        let ids_v1 = Tensor::f_from_slice(&[1i64, 2]).expect("ids");
        let vectors = f32_tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        table
            .write_tensor_async(Some(&ids_v1), "embedding", &vectors)
            .await
            .expect("write v1");
        table.commit_async().await.expect("commit v1");
        let v1 = table.snapshot_version().await.expect("snapshot version");

        let ids_v2 = Tensor::f_from_slice(&[3i64, 4]).expect("ids");
        table
            .write_tensor_async(Some(&ids_v2), "embedding", &vectors)
            .await
            .expect("write v2");
        table.commit_async().await.expect("commit v2");

        // Stream pinned at the first snapshot: only the v1 rows, coalesced.
        let mut stream = table
            .tensor_stream_async(Some(v1), None, Some(&["id"]), 64)
            .await
            .expect("stream");
        let mut ids = Vec::new();
        let mut batches = 0usize;
        while let Some(item) = stream.next().await {
            let batch = item.expect("batch");
            batches += 1;
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id Int64");
            ids.extend(col.values().iter().copied());
        }
        assert_eq!(batches, 1, "rows coalesce into one batch at batch_size 64");
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2], "the stream is pinned at snapshot v1");

        // The head stream sees all four rows.
        let mut head = table
            .tensor_stream_async(None, None, Some(&["id"]), 64)
            .await
            .expect("head stream");
        let mut all = Vec::new();
        while let Some(item) = head.next().await {
            let batch = item.expect("batch");
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id Int64");
            all.extend(col.values().iter().copied());
        }
        all.sort_unstable();
        assert_eq!(all, vec![1, 2, 3, 4]);
    }
}
