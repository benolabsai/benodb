// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Candle tensor adapter (issue #138).
//!
//! Candle is a pure Rust tensor library, so this adapter adds no C++ ABI to
//! the default build. The feature gate keeps `candle-core` out of every build
//! that does not ask for it, and the default PyPI wheels never link it.
//!
//! The conversions here copy at the Arrow boundary. Candle owns its storage as
//! a `Vec<T>` behind its own allocator, and Arrow buffers are reference counted
//! and read only, so aliasing one as the other would violate both ownership
//! models. The zero copy boundary in the core crate is the CPU float32 DLPack
//! path in [`crate::core::dlpack`]. The Python binding does not consume it yet:
//! `to_torch` exports through numpy and copies, and a later binding revision
//! can switch that path to a DLPack capsule. A Rust caller that needs the
//! tensor to outlive the table should keep its own copy or move it to a Candle
//! device, not hold a view.

use anyhow::{bail, Context, Result};
use arrow::array::{
    Array, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array, UInt32Array,
    UInt8Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use candle_core::{DType, Device, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

use crate::core::planner::FilterExpr;
use crate::core::search::rrf::ScoredResult;
use crate::core::table::Table;

/// Column name used when `write_candle_tensor_async` receives an id tensor.
pub const CANDLE_ID_COLUMN: &str = "id";

fn to_cpu_f32(tensor: &Tensor, what: &str) -> Result<Tensor> {
    let tensor = if tensor.device().is_cpu() {
        tensor.clone()
    } else {
        tensor
            .to_device(&Device::Cpu)
            .with_context(|| format!("{what} could not be staged on the CPU"))?
    };
    if tensor.dtype() == DType::F32 {
        Ok(tensor)
    } else {
        tensor
            .to_dtype(DType::F32)
            .with_context(|| format!("{what} could not be converted to float32"))
    }
}

impl Table {
    /// Append a `(B, d)` Candle tensor as one vector column.
    ///
    /// `ids` is optional; when present it must be a rank 1 tensor of length
    /// `B` and is written to the [`CANDLE_ID_COLUMN`] column as `Int64`.
    /// Non-CPU tensors are staged to the CPU and non-float32 tensors are
    /// converted, both of which copy. Cranking every byte through the engine's
    /// own Arrow ingest path is deliberate: schema validation, dimension
    /// checks, WAL durability, and the resource gates all live there.
    pub async fn write_candle_tensor_async(
        &self,
        ids: Option<&Tensor>,
        vec_col: &str,
        vectors: &Tensor,
    ) -> Result<()> {
        let vectors = to_cpu_f32(vectors, "vector tensor")?;
        let dims = vectors.dims();
        if dims.len() != 2 {
            bail!("vector tensor must be rank 2 (B, d), got shape {dims:?}");
        }
        let (batch, dim) = (dims[0], dims[1]);
        if batch == 0 || dim == 0 {
            bail!("vector tensor must have a nonzero batch and dimension, got {dims:?}");
        }
        let flat = vectors
            .flatten_all()
            .context("vector tensor could not be flattened")?
            .to_vec1::<f32>()
            .context("vector tensor could not be copied to a float32 slice")?;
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
            let ids = if ids.device().is_cpu() {
                ids.clone()
            } else {
                ids.to_device(&Device::Cpu)
                    .context("id tensor could not be staged on the CPU")?
            };
            let ids = if ids.dtype() == DType::I64 {
                ids
            } else {
                ids.to_dtype(DType::I64)
                    .context("id tensor could not be converted to int64")?
            };
            let id_dims = ids.dims();
            if id_dims != [batch] {
                bail!("id tensor must be rank 1 with length {batch}, got shape {id_dims:?}");
            }
            let values = ids
                .to_vec1::<i64>()
                .context("id tensor could not be copied to an int64 slice")?;
            fields.push(Field::new(CANDLE_ID_COLUMN, DataType::Int64, false));
            arrays.push(Arc::new(Int64Array::from(values)));
        }

        fields.push(Field::new(vec_col, list.data_type().clone(), false));
        arrays.push(Arc::new(list));

        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema, arrays)
            .with_context(|| format!("record batch for column {vec_col} could not be built"))?;
        self.write_async(vec![batch]).await
    }

    /// Vector search from a Candle query tensor.
    ///
    /// A rank 1 `(d,)` query returns one result list; a rank 2 `(B, d)` query
    /// returns one list per row, in query order. The search semantics are the
    /// same as [`Table::vector_search_batch_async`], including the shared
    /// manifest and cluster index resolution for the batch.
    pub async fn vector_search_candle_async(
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
        let query = to_cpu_f32(query, "query tensor")?;
        let dims = query.dims();
        let (batch, dim) = match dims {
            [d] => (1usize, *d),
            [b, d] => (*b, *d),
            _ => bail!("query tensor must be rank 1 (d,) or rank 2 (B, d), got {dims:?}"),
        };
        if dim == 0 {
            bail!("query tensor dimension must be nonzero");
        }
        let flat = query
            .flatten_all()
            .context("query tensor could not be flattened")?
            .to_vec1::<f32>()
            .context("query tensor could not be copied to a float32 slice")?;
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

    /// Export the table's columns as CPU Candle tensors.
    ///
    /// Vector columns become rank 2 `(rows, d)` tensors; primitive columns
    /// become rank 1 tensors. Nulls are rejected rather than silently zero
    /// filled, because a Candle tensor has no null bitmap. The read uses the
    /// caller's `filter` and `columns` selection through the normal scan path.
    pub async fn to_candle_tensors_async(
        &self,
        filter: Option<&str>,
        columns: Option<&[&str]>,
    ) -> Result<HashMap<String, Tensor>> {
        let batches = self.read_async(filter, None, columns).await?;
        let Some(first) = batches.first() else {
            return Ok(HashMap::new());
        };
        let schema = first.schema();
        let mut accumulators: Vec<Accumulator> = schema
            .fields()
            .iter()
            .map(|field| Accumulator::new(field.name(), field.data_type()))
            .collect::<Result<_>>()?;

        for batch in &batches {
            if batch.num_columns() != accumulators.len() {
                bail!(
                    "batches disagree on column count: {} vs {}",
                    batch.num_columns(),
                    accumulators.len()
                );
            }
            for (index, accumulator) in accumulators.iter_mut().enumerate() {
                accumulator.append(batch.column(index))?;
            }
        }

        let mut out = HashMap::with_capacity(accumulators.len());
        for accumulator in accumulators {
            out.insert(accumulator.name().to_string(), accumulator.into_tensor()?);
        }
        Ok(out)
    }
}

/// One column being accumulated across record batches.
enum Accumulator {
    F32 {
        name: String,
        values: Vec<f32>,
        vector_dim: Option<usize>,
    },
    F64 {
        name: String,
        values: Vec<f64>,
    },
    I64 {
        name: String,
        values: Vec<i64>,
    },
    I32 {
        name: String,
        values: Vec<i32>,
    },
    U32 {
        name: String,
        values: Vec<u32>,
    },
    U8 {
        name: String,
        values: Vec<u8>,
    },
}

impl Accumulator {
    fn new(name: &str, data_type: &DataType) -> Result<Self> {
        let name = name.to_string();
        Ok(match data_type {
            DataType::Float32 => Self::F32 {
                name,
                values: Vec::new(),
                vector_dim: None,
            },
            DataType::Float64 => Self::F64 {
                name,
                values: Vec::new(),
            },
            DataType::Int64 => Self::I64 {
                name,
                values: Vec::new(),
            },
            DataType::Int32 => Self::I32 {
                name,
                values: Vec::new(),
            },
            DataType::UInt32 => Self::U32 {
                name,
                values: Vec::new(),
            },
            DataType::UInt8 => Self::U8 {
                name,
                values: Vec::new(),
            },
            DataType::FixedSizeList(field, size) => {
                if !matches!(field.data_type(), DataType::Float32 | DataType::Float64) {
                    bail!(
                        "column {name} is FixedSizeList<{}>; the Candle adapter supports float32 and float64 vectors",
                        field.data_type()
                    );
                }
                Self::F32 {
                    name,
                    values: Vec::new(),
                    vector_dim: Some(*size as usize),
                }
            }
            other => bail!(
                "column {name} has type {other}; the Candle adapter supports float16/32/64, int32/64, uint8/32, and float vector columns"
            ),
        })
    }

    fn append(&mut self, array: &Arc<dyn Array>) -> Result<()> {
        if array.null_count() != 0 {
            bail!(
                "column {} contains nulls; a Candle tensor has no null bitmap, so export would have to invent values",
                self.name()
            );
        }
        match self {
            Self::F32 {
                values, vector_dim, ..
            } => match vector_dim {
                Some(dim) => {
                    let list = array
                        .as_any()
                        .downcast_ref::<FixedSizeListArray>()
                        .context("vector column did not downcast to FixedSizeListArray")?;
                    if list.value_length() as usize != *dim {
                        bail!(
                            "vector column changed dimension between batches: {} vs {}",
                            list.value_length(),
                            dim
                        );
                    }
                    for row in 0..list.len() {
                        let values_array = list.value(row);
                        match values_array.data_type() {
                            DataType::Float32 => {
                                let row_values = values_array
                                    .as_any()
                                    .downcast_ref::<Float32Array>()
                                    .context("float32 vector row did not downcast")?;
                                values.extend(row_values.values().iter().copied());
                            }
                            DataType::Float64 => {
                                let row_values = values_array
                                    .as_any()
                                    .downcast_ref::<Float64Array>()
                                    .context("float64 vector row did not downcast")?;
                                values.extend(row_values.values().iter().map(|&v| v as f32));
                            }
                            other => {
                                bail!("vector column {} has element type {other}", self.name())
                            }
                        }
                    }
                }
                None => {
                    let primitive = array
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .context("float32 column did not downcast")?;
                    values.extend(primitive.values().iter().copied());
                }
            },
            Self::F64 { values, .. } => {
                let primitive = array
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .context("float64 column did not downcast")?;
                values.extend(primitive.values().iter().copied());
            }
            Self::I64 { values, .. } => {
                let primitive = array
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .context("int64 column did not downcast")?;
                values.extend(primitive.values().iter().copied());
            }
            Self::I32 { values, .. } => {
                let primitive = array
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .context("int32 column did not downcast")?;
                values.extend(primitive.values().iter().copied());
            }
            Self::U32 { values, .. } => {
                let primitive = array
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .context("uint32 column did not downcast")?;
                values.extend(primitive.values().iter().copied());
            }
            Self::U8 { values, .. } => {
                let primitive = array
                    .as_any()
                    .downcast_ref::<UInt8Array>()
                    .context("uint8 column did not downcast")?;
                values.extend(primitive.values().iter().copied());
            }
        }
        Ok(())
    }

    fn name(&self) -> &str {
        match self {
            Self::F32 { name, .. }
            | Self::F64 { name, .. }
            | Self::I64 { name, .. }
            | Self::I32 { name, .. }
            | Self::U32 { name, .. }
            | Self::U8 { name, .. } => name,
        }
    }

    fn into_tensor(self) -> Result<Tensor> {
        let cpu = Device::Cpu;
        match self {
            Self::F32 {
                name,
                values,
                vector_dim,
            } => {
                if let Some(dim) = vector_dim {
                    if values.len() % dim != 0 {
                        bail!(
                            "column {name} holds {} values, not a multiple of dimension {dim}",
                            values.len()
                        );
                    }
                    let rows = values.len() / dim;
                    Tensor::from_vec(values, (rows, dim), &cpu)
                        .with_context(|| format!("column {name} could not be exported"))
                } else {
                    let len = values.len();
                    Tensor::from_vec(values, (len,), &cpu)
                        .with_context(|| format!("column {name} could not be exported"))
                }
            }
            Self::F64 { name, values } => {
                let len = values.len();
                Tensor::from_vec(values, (len,), &cpu)
                    .with_context(|| format!("column {name} could not be exported"))
            }
            Self::I64 { name, values } => {
                let len = values.len();
                Tensor::from_vec(values, (len,), &cpu)
                    .with_context(|| format!("column {name} could not be exported"))
            }
            Self::I32 { name, values } => {
                let len = values.len();
                Tensor::from_vec(values, (len,), &cpu)
                    .with_context(|| format!("column {name} could not be exported"))
            }
            Self::U32 { name, values } => {
                let len = values.len();
                Tensor::from_vec(values, (len,), &cpu)
                    .with_context(|| format!("column {name} could not be exported"))
            }
            Self::U8 { name, values } => {
                let len = values.len();
                Tensor::from_vec(values, (len,), &cpu)
                    .with_context(|| format!("column {name} could not be exported"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use tempfile::tempdir;

    fn cpu_tensor(values: Vec<f32>, shape: (usize, usize)) -> Tensor {
        Tensor::from_vec(values, shape, &Device::Cpu).expect("tensor")
    }

    fn schema(dim: usize) -> Arc<Schema> {
        let item = Arc::new(Field::new("item", DataType::Float32, false));
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "embedding",
                DataType::FixedSizeList(item, dim as i32),
                false,
            ),
        ]))
    }

    #[tokio::test]
    async fn candle_write_and_export_round_trip() {
        let dir = tempdir().unwrap();
        let uri = format!("file://{}", dir.path().to_str().unwrap());
        let table = Table::create_async(uri, schema(3)).await.expect("table");

        let ids = Tensor::from_vec(vec![7i64, 8, 9, 10], (4,), &Device::Cpu).unwrap();
        let values: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        let vectors = cpu_tensor(values.clone(), (4, 3));
        table
            .write_candle_tensor_async(Some(&ids), "embedding", &vectors)
            .await
            .expect("write");
        table.commit_async().await.expect("commit");

        let exported = table
            .to_candle_tensors_async(None, Some(&["id", "embedding"]))
            .await
            .expect("export");
        let embedding = exported.get("embedding").expect("embedding column");
        assert_eq!(embedding.dims(), &[4, 3]);
        let flat = embedding.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(flat, values);

        let id = exported.get("id").expect("id column");
        assert_eq!(id.dims(), &[4]);
        assert_eq!(
            id.flatten_all().unwrap().to_vec1::<i64>().unwrap(),
            vec![7, 8, 9, 10]
        );
    }

    #[tokio::test]
    async fn candle_search_accepts_rank_1_and_rank_2_queries() {
        let dir = tempdir().unwrap();
        let uri = format!("file://{}", dir.path().to_str().unwrap());
        let dim = 8usize;
        let table = Table::create_async(uri, schema(dim)).await.expect("table");
        let rows = 32usize;
        let values: Vec<f32> = (0..rows * dim)
            .map(|i| (i % dim) as f32 + (i / dim) as f32 * 0.01)
            .collect();
        let vectors = cpu_tensor(values, (rows, dim));
        let ids =
            Tensor::from_vec((0..rows as i64).collect::<Vec<_>>(), (rows,), &Device::Cpu).unwrap();
        table
            .write_candle_tensor_async(Some(&ids), "embedding", &vectors)
            .await
            .expect("write");
        table.commit_async().await.expect("commit");

        let query = cpu_tensor((0..dim).map(|i| i as f32).collect(), (1, dim));
        let one = table
            .vector_search_candle_async("embedding", &query, 5, None, 1)
            .await
            .expect("rank 2 search");
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].len(), 5);

        let query = cpu_tensor((0..dim).map(|i| i as f32).collect(), (1, dim));
        let flat = query.flatten_all().unwrap();
        let rank_1 =
            Tensor::from_vec(flat.to_vec1::<f32>().unwrap(), (dim,), &Device::Cpu).unwrap();
        let two = table
            .vector_search_candle_async("embedding", &rank_1, 5, None, 1)
            .await
            .expect("rank 1 search");
        assert_eq!(two.len(), 1);
        assert_eq!(two[0].len(), 5);
        assert_eq!(one[0][0].row_id, two[0][0].row_id);
    }
}
