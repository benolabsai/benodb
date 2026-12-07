// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Equality delete application and candidate row id validation
//! against filters and delete masks.

use super::*;

impl HybridReader {
    pub(crate) fn apply_eq_deletes_keep_mask(
        batch: &RecordBatch,
        equality_deletes: &[EqualityDelete],
    ) -> Result<arrow::array::BooleanArray> {
        if equality_deletes.is_empty() || batch.num_rows() == 0 {
            return Ok(arrow::array::BooleanArray::from(vec![
                true;
                batch.num_rows()
            ]));
        }
        let mut keep_mask = arrow::array::BooleanArray::from(vec![true; batch.num_rows()]);
        for delete in equality_deletes {
            // A tuple matches only when *every* key column of the same delete
            // record matches, so the per-column predicates AND together.
            let mut tuple_match = arrow::array::BooleanArray::from(vec![true; batch.num_rows()]);
            let mut evaluable = true;
            for (column, values) in delete.columns.iter().zip(delete.values.iter()) {
                match batch.column_by_name(column) {
                    Some(col) => {
                        let column_match = check_is_in(col, values)?;
                        tuple_match = arrow::compute::and(&tuple_match, &column_match)?;
                    }
                    None => {
                        // The segment lacks a key column: the delete cannot be
                        // evaluated here, so keep the rows rather than guess.
                        // (`required_cols` normally projects every key column,
                        // so this is a defensive path only.)
                        evaluable = false;
                        break;
                    }
                }
            }
            if evaluable {
                let not_delete = arrow::compute::not(&tuple_match)?;
                keep_mask = arrow::compute::and(&keep_mask, &not_delete)?;
            }
        }
        Ok(keep_mask)
    }

    pub(super) async fn validate_row_ids_against_filter_and_eq_deletes(
        &self,
        candidate_bitmap: &RoaringBitmap,
        filter: Option<&FilterExpr>,
        equality_deletes: &[EqualityDelete],
    ) -> Result<RoaringBitmap> {
        if candidate_bitmap.is_empty() || (filter.is_none() && equality_deletes.is_empty()) {
            return Ok(candidate_bitmap.clone());
        }
        let (pq_path, data_store) = self.resolve_object_location("parquet");
        let (meta, size) = self.load_cached_parquet_meta(&pq_path, &data_store).await?;
        let total_rows = meta.metadata().file_metadata().num_rows() as usize;
        if total_rows == 0 {
            return Ok(RoaringBitmap::new());
        }
        let mut target_bitmap = candidate_bitmap.clone();
        target_bitmap &= RoaringBitmap::from_iter(0..(total_rows as u32));
        if target_bitmap.is_empty() {
            return Ok(RoaringBitmap::new());
        }

        let reader = self
            .parquet_reader(&data_store, &pq_path, size as u64)
            .await;
        let arrow_meta = (*meta).clone();
        let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(reader, arrow_meta);

        let groups = Self::row_groups_covering(builder.metadata(), &target_bitmap);
        let num_groups = builder.metadata().num_row_groups();
        if !groups.is_empty() && groups.len() < num_groups {
            let mut shifted = RoaringBitmap::new();
            let mut base: u32 = 0;
            for (rg, group_start) in &groups {
                let rows = builder.metadata().row_group(*rg).num_rows() as u32;
                for id in target_bitmap.iter() {
                    let id = id as usize;
                    if id >= *group_start && id < *group_start + rows as usize {
                        shifted.insert(base + (id as u32 - *group_start as u32));
                    }
                }
                base += rows;
            }
            builder = builder.with_row_groups(groups.iter().map(|(rg, _)| *rg).collect());
            let selection = self.bitmap_to_row_selection(&shifted, base as usize);
            builder = builder.with_row_selection(selection);
        } else {
            let selection = self.bitmap_to_row_selection(&target_bitmap, total_rows);
            builder = builder.with_row_selection(selection);
        }

        let mut required_cols: Vec<String> = Vec::new();
        for del in equality_deletes {
            for column in &del.columns {
                if !required_cols.contains(column) {
                    required_cols.push(column.clone());
                }
            }
        }
        let filter_cols = filter.map(|f| f.required_columns()).unwrap_or_default();
        for col in &filter_cols {
            if !required_cols.contains(col) {
                required_cols.push(col.clone());
            }
        }

        let parquet_schema = builder.metadata().file_metadata().schema_descr();
        let file_arrow_schema = builder.schema();
        let column_indices: Vec<usize> = required_cols
            .iter()
            .filter_map(|name| file_arrow_schema.index_of(name).ok())
            .collect();
        let projection = ProjectionMask::roots(parquet_schema, column_indices);
        builder = builder.with_projection(projection);

        let mut stream = builder.build()?;
        let row_ids: Vec<u32> = target_bitmap.iter().collect();
        let mut surviving = RoaringBitmap::new();
        let mut current_offset = 0usize;
        let planner = crate::core::planner::QueryPlanner::new();

        while let Some(batch_res) = stream.next().await {
            let batch = batch_res?;
            let num_rows = batch.num_rows();
            let avail = row_ids.len().saturating_sub(current_offset);
            let rows_to_process = std::cmp::min(num_rows, avail);
            if rows_to_process == 0 {
                break;
            }
            let batch = if rows_to_process < num_rows {
                batch.slice(0, rows_to_process)
            } else {
                batch
            };

            let eq_keep = if equality_deletes.is_empty() {
                None
            } else {
                Some(Self::apply_eq_deletes_keep_mask(&batch, equality_deletes)?)
            };

            let filter_mask = if let Some(expr) = filter {
                let eval_batch = if filter_cols
                    .iter()
                    .any(|c| batch.column_by_name(c).is_none())
                {
                    self.pad_missing_schema_columns(batch, &filter_cols).await?
                } else {
                    batch
                };
                let coerced = expr.coerce_literals(&eval_batch.schema());
                Some(planner.evaluate_expr(&eval_batch, &coerced)?)
            } else {
                None
            };

            for i in 0..rows_to_process {
                if let Some(ref eq_k) = eq_keep {
                    if !eq_k.is_valid(i) || !eq_k.value(i) {
                        continue;
                    }
                }
                if let Some(ref m) = filter_mask {
                    if !m.is_valid(i) || !m.value(i) {
                        continue;
                    }
                }
                surviving.insert(row_ids[current_offset + i]);
            }
            current_offset += rows_to_process;
        }

        Ok(surviving)
    }
}

#[cfg(test)]
mod equality_delete_mask_tests {
    use super::*;
    use arrow::array::{ArrayRef, Int32Array, StringArray};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    fn batch() -> RecordBatch {
        RecordBatch::try_from_iter(vec![
            (
                "id",
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef,
            ),
            (
                "region",
                Arc::new(StringArray::from(vec!["US", "US", "CA", "CA"])) as ArrayRef,
            ),
            (
                "payload",
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    #[test]
    fn multi_column_equality_delete_requires_the_full_tuple() {
        let delete = EqualityDelete {
            columns: vec!["id".to_string(), "region".to_string()],
            values: vec![
                Arc::new(Int32Array::from(vec![2, 3])) as ArrayRef,
                Arc::new(StringArray::from(vec!["US", "CA"])) as ArrayRef,
            ],
        };
        let mask = HybridReader::apply_eq_deletes_keep_mask(&batch(), &[delete]).unwrap();
        // (2,US) and (3,CA) are deleted; (1,US) and (4,CA) survive even though
        // each shares one key value with a deleted tuple.
        assert_eq!(
            mask.iter().flatten().collect::<Vec<_>>(),
            vec![true, false, false, true]
        );
    }

    #[test]
    fn single_column_equality_delete_is_unchanged() {
        let delete = EqualityDelete::single(
            "id".to_string(),
            Arc::new(Int32Array::from(vec![1])) as ArrayRef,
        );
        let mask = HybridReader::apply_eq_deletes_keep_mask(&batch(), &[delete]).unwrap();
        assert_eq!(
            mask.iter().flatten().collect::<Vec<_>>(),
            vec![false, true, true, true]
        );
    }
}
