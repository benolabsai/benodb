// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use arrow::array::Array;

#[derive(Debug, Clone, PartialEq)]
pub enum IcebergTransform {
    Identity,
    Bucket(u32),
    Truncate(u32),
    Year,
    Month,
    Day,
    Hour,
    Void,
}

impl IcebergTransform {
    pub fn parse(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "identity" => Self::Identity,
            "year" => Self::Year,
            "month" => Self::Month,
            "day" => Self::Day,
            "hour" => Self::Hour,
            "void" => Self::Void,
            // Accept both the Iceberg spec syntax `bucket(N)` and the legacy
            // bracket form `bucket[N]`.
            _ if lower.starts_with("bucket[") || lower.starts_with("bucket(") => {
                let n = lower
                    .trim_start_matches("bucket[")
                    .trim_start_matches("bucket(")
                    .trim_end_matches(']')
                    .trim_end_matches(')')
                    .parse()
                    .unwrap_or(0);
                Self::Bucket(n)
            }
            _ if lower.starts_with("truncate[") || lower.starts_with("truncate(") => {
                let n = lower
                    .trim_start_matches("truncate[")
                    .trim_start_matches("truncate(")
                    .trim_end_matches(']')
                    .trim_end_matches(')')
                    .parse()
                    .unwrap_or(0);
                Self::Truncate(n)
            }
            _ => Self::Void,
        }
    }

    pub fn apply(&self, array: &dyn Array, row_i: usize) -> serde_json::Value {
        self.apply_multi(&[array], row_i)
    }

    pub fn apply_multi(&self, arrays: &[&dyn Array], row_i: usize) -> serde_json::Value {
        if arrays.is_empty() {
            return serde_json::Value::Null;
        }
        if arrays.iter().any(|a| a.is_null(row_i)) {
            return serde_json::Value::Null;
        }

        use chrono::Datelike;

        match self {
            Self::Identity => {
                let array = arrays[0];
                match array.data_type() {
                    arrow::datatypes::DataType::Int32 => {
                        let a = if let Some(arr) =
                            array.as_any().downcast_ref::<arrow::array::Int32Array>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(a.value(row_i))
                    }
                    arrow::datatypes::DataType::Int64 => {
                        let a = if let Some(arr) =
                            array.as_any().downcast_ref::<arrow::array::Int64Array>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(a.value(row_i))
                    }
                    arrow::datatypes::DataType::Utf8 => {
                        let a = if let Some(arr) =
                            array.as_any().downcast_ref::<arrow::array::StringArray>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(a.value(row_i))
                    }
                    // `large_string` is PyArrow's default string type.
                    arrow::datatypes::DataType::LargeUtf8 => {
                        let a = if let Some(arr) = array
                            .as_any()
                            .downcast_ref::<arrow::array::LargeStringArray>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(a.value(row_i))
                    }
                    arrow::datatypes::DataType::Utf8View => {
                        let a = if let Some(arr) = array
                            .as_any()
                            .downcast_ref::<arrow::array::StringViewArray>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(a.value(row_i))
                    }
                    arrow::datatypes::DataType::Date32 => {
                        let a = if let Some(arr) =
                            array.as_any().downcast_ref::<arrow::array::Date32Array>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(a.value(row_i))
                    }
                    arrow::datatypes::DataType::Timestamp(_, _) => {
                        let a = if let Some(arr) = array
                            .as_any()
                            .downcast_ref::<arrow::array::TimestampMicrosecondArray>(
                        ) {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(a.value(row_i))
                    }
                    _ => serde_json::Value::Null,
                }
            }
            Self::Bucket(n) => {
                if *n == 0 {
                    return serde_json::Value::Null;
                }
                let mut hash_val: u32 = 0;
                for array in arrays {
                    let field_hash = match array.data_type() {
                        arrow::datatypes::DataType::Int32 => {
                            let a = if let Some(arr) =
                                array.as_any().downcast_ref::<arrow::array::Int32Array>()
                            {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            let val = a.value(row_i);
                            let bytes = (val as i64).to_le_bytes();
                            murmur3_32_x86(&bytes, hash_val)
                        }
                        arrow::datatypes::DataType::Int64 => {
                            let a = if let Some(arr) =
                                array.as_any().downcast_ref::<arrow::array::Int64Array>()
                            {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            let val = a.value(row_i);
                            let bytes = val.to_le_bytes();
                            murmur3_32_x86(&bytes, hash_val)
                        }
                        arrow::datatypes::DataType::Utf8 => {
                            let a = if let Some(arr) =
                                array.as_any().downcast_ref::<arrow::array::StringArray>()
                            {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            let s = a.value(row_i);
                            murmur3_32_x86(s.as_bytes(), hash_val)
                        }
                        arrow::datatypes::DataType::LargeUtf8 => {
                            let a = if let Some(arr) = array
                                .as_any()
                                .downcast_ref::<arrow::array::LargeStringArray>()
                            {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            let s = a.value(row_i);
                            murmur3_32_x86(s.as_bytes(), hash_val)
                        }
                        arrow::datatypes::DataType::Utf8View => {
                            let a = if let Some(arr) = array
                                .as_any()
                                .downcast_ref::<arrow::array::StringViewArray>()
                            {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            let s = a.value(row_i);
                            murmur3_32_x86(s.as_bytes(), hash_val)
                        }
                        arrow::datatypes::DataType::Binary => {
                            let a = if let Some(arr) =
                                array.as_any().downcast_ref::<arrow::array::BinaryArray>()
                            {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            murmur3_32_x86(a.value(row_i), hash_val)
                        }
                        arrow::datatypes::DataType::FixedSizeBinary(_) => {
                            let a = if let Some(arr) = array
                                .as_any()
                                .downcast_ref::<arrow::array::FixedSizeBinaryArray>(
                            ) {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            murmur3_32_x86(a.value(row_i), hash_val)
                        }
                        arrow::datatypes::DataType::Date32 => {
                            let a = if let Some(arr) =
                                array.as_any().downcast_ref::<arrow::array::Date32Array>()
                            {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            let val = a.value(row_i);
                            let bytes = (val as i64).to_le_bytes();
                            murmur3_32_x86(&bytes, hash_val)
                        }
                        arrow::datatypes::DataType::Timestamp(
                            arrow::datatypes::TimeUnit::Microsecond,
                            _,
                        ) => {
                            let a = if let Some(arr) = array
                                .as_any()
                                .downcast_ref::<arrow::array::TimestampMicrosecondArray>(
                            ) {
                                arr
                            } else {
                                return serde_json::Value::Null;
                            };
                            murmur3_32_x86(&a.value(row_i).to_le_bytes(), hash_val)
                        }
                        _ => return serde_json::Value::Null,
                    };
                    hash_val = field_hash;
                }
                // Iceberg Bucketing: (hash & Integer.MAX_VALUE) % N
                serde_json::json!((hash_val & 0x7FFFFFFF) % *n)
            }
            Self::Truncate(w) => {
                if *w == 0 {
                    return serde_json::Value::Null;
                }
                let truncate_utf8 = |s: &str| -> String {
                    match s.char_indices().nth(*w as usize) {
                        Some((byte_idx, _)) => s[..byte_idx].to_string(),
                        None => s.to_string(),
                    }
                };
                let array = arrays[0];
                match array.data_type() {
                    arrow::datatypes::DataType::Utf8 => {
                        let a = if let Some(arr) =
                            array.as_any().downcast_ref::<arrow::array::StringArray>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(truncate_utf8(a.value(row_i)))
                    }
                    arrow::datatypes::DataType::LargeUtf8 => {
                        let a = if let Some(arr) = array
                            .as_any()
                            .downcast_ref::<arrow::array::LargeStringArray>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(truncate_utf8(a.value(row_i)))
                    }
                    arrow::datatypes::DataType::Utf8View => {
                        let a = if let Some(arr) = array
                            .as_any()
                            .downcast_ref::<arrow::array::StringViewArray>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        serde_json::json!(truncate_utf8(a.value(row_i)))
                    }
                    arrow::datatypes::DataType::Binary => {
                        let a = if let Some(arr) =
                            array.as_any().downcast_ref::<arrow::array::BinaryArray>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        let b = a.value(row_i);
                        let limit = (*w as usize).min(b.len());
                        serde_json::json!(&b[..limit])
                    }
                    arrow::datatypes::DataType::FixedSizeBinary(_) => {
                        let a = if let Some(arr) = array
                            .as_any()
                            .downcast_ref::<arrow::array::FixedSizeBinaryArray>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        let b = a.value(row_i);
                        let limit = (*w as usize).min(b.len());
                        serde_json::json!(&b[..limit])
                    }
                    arrow::datatypes::DataType::Int32 => {
                        let a = if let Some(arr) =
                            array.as_any().downcast_ref::<arrow::array::Int32Array>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        let v = a.value(row_i);
                        let width = *w as i32;
                        serde_json::json!(v - v.rem_euclid(width))
                    }
                    arrow::datatypes::DataType::Int64 => {
                        let a = if let Some(arr) =
                            array.as_any().downcast_ref::<arrow::array::Int64Array>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        let v = a.value(row_i);
                        let width = *w as i64;
                        serde_json::json!(v - v.rem_euclid(width))
                    }
                    arrow::datatypes::DataType::Decimal128(_, _) => {
                        let a = if let Some(arr) = array
                            .as_any()
                            .downcast_ref::<arrow::array::Decimal128Array>()
                        {
                            arr
                        } else {
                            return serde_json::Value::Null;
                        };
                        let v = a.value(row_i);
                        let width = *w as i128;
                        serde_json::json!((v - v.rem_euclid(width)).to_string())
                    }
                    _ => serde_json::Value::Null,
                }
            }
            Self::Year => {
                let array = arrays[0];
                // Years from 1970
                if let arrow::datatypes::DataType::Date32 = array.data_type() {
                    let a = if let Some(arr) =
                        array.as_any().downcast_ref::<arrow::array::Date32Array>()
                    {
                        arr
                    } else {
                        return serde_json::Value::Null;
                    };
                    let days = a.value(row_i);
                    // 1970-01-01 is epoch.
                    let opt_date = chrono::NaiveDate::from_num_days_from_ce_opt(days + 719163);
                    if let Some(d) = opt_date {
                        serde_json::json!(d.year() - 1970)
                    } else {
                        serde_json::Value::Null
                    }
                } else if let arrow::datatypes::DataType::Timestamp(
                    arrow::datatypes::TimeUnit::Microsecond,
                    _,
                ) = array.data_type()
                {
                    let a = if let Some(arr) = array
                        .as_any()
                        .downcast_ref::<arrow::array::TimestampMicrosecondArray>()
                    {
                        arr
                    } else {
                        return serde_json::Value::Null;
                    };
                    let micros = a.value(row_i);
                    let seconds = micros.div_euclid(1_000_000);
                    let opt_dt = chrono::DateTime::from_timestamp(seconds, 0);
                    if let Some(dt) = opt_dt {
                        serde_json::json!(dt.year() - 1970)
                    } else {
                        serde_json::Value::Null
                    }
                } else {
                    serde_json::Value::Null
                }
            }
            Self::Month => {
                let array = arrays[0];
                // Months from 1970-01-01
                if let arrow::datatypes::DataType::Date32 = array.data_type() {
                    let a = if let Some(arr) =
                        array.as_any().downcast_ref::<arrow::array::Date32Array>()
                    {
                        arr
                    } else {
                        return serde_json::Value::Null;
                    };
                    let days = a.value(row_i);
                    let opt_date = chrono::NaiveDate::from_num_days_from_ce_opt(days + 719163);
                    if let Some(d) = opt_date {
                        serde_json::json!((d.year() - 1970) * 12 + (d.month() as i32) - 1)
                    } else {
                        serde_json::Value::Null
                    }
                } else if let arrow::datatypes::DataType::Timestamp(
                    arrow::datatypes::TimeUnit::Microsecond,
                    _,
                ) = array.data_type()
                {
                    let a = if let Some(arr) = array
                        .as_any()
                        .downcast_ref::<arrow::array::TimestampMicrosecondArray>()
                    {
                        arr
                    } else {
                        return serde_json::Value::Null;
                    };
                    let micros = a.value(row_i);
                    let seconds = micros.div_euclid(1_000_000);
                    let opt_dt = chrono::DateTime::from_timestamp(seconds, 0);
                    if let Some(dt) = opt_dt {
                        serde_json::json!((dt.year() - 1970) * 12 + (dt.month() as i32) - 1)
                    } else {
                        serde_json::Value::Null
                    }
                } else {
                    serde_json::Value::Null
                }
            }
            Self::Day => {
                let array = arrays[0];
                // Days from 1970-01-01
                if let arrow::datatypes::DataType::Date32 = array.data_type() {
                    let a = if let Some(arr) =
                        array.as_any().downcast_ref::<arrow::array::Date32Array>()
                    {
                        arr
                    } else {
                        return serde_json::Value::Null;
                    };
                    serde_json::json!(a.value(row_i))
                } else if let arrow::datatypes::DataType::Timestamp(
                    arrow::datatypes::TimeUnit::Microsecond,
                    _,
                ) = array.data_type()
                {
                    let a = if let Some(arr) = array
                        .as_any()
                        .downcast_ref::<arrow::array::TimestampMicrosecondArray>()
                    {
                        arr
                    } else {
                        return serde_json::Value::Null;
                    };
                    let micros = a.value(row_i);
                    // Spec: input timestamp (micros) -> floor days from epoch
                    serde_json::json!(micros.div_euclid(1_000_000 * 60 * 60 * 24))
                } else {
                    serde_json::Value::Null
                }
            }
            Self::Hour => {
                let array = arrays[0];
                // Hours from 1970-01-01 00:00:00
                if let arrow::datatypes::DataType::Timestamp(
                    arrow::datatypes::TimeUnit::Microsecond,
                    _,
                ) = array.data_type()
                {
                    let a = if let Some(arr) = array
                        .as_any()
                        .downcast_ref::<arrow::array::TimestampMicrosecondArray>()
                    {
                        arr
                    } else {
                        return serde_json::Value::Null;
                    };
                    let micros = a.value(row_i);
                    serde_json::json!(micros.div_euclid(1_000_000 * 60 * 60))
                } else {
                    serde_json::Value::Null
                }
            }
            Self::Void => serde_json::Value::Null,
        }
    }
}

/// Wrapper around murmur3 crate to ensure x86 32-bit implementation
/// Aligned with official `iceberg-rust` implementation.
pub fn murmur3_32_x86(data: &[u8], seed: u32) -> u32 {
    murmur3::murmur3_32(&mut std::io::Cursor::new(data), seed).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int32Array, Int64Array, StringArray, TimestampMicrosecondArray};
    use std::sync::Arc;

    #[test]
    fn truncate_utf8_uses_code_points_not_bytes() {
        let arr = StringArray::from(vec!["aé🌍b"]);
        let t = IcebergTransform::parse("truncate[3]");
        assert_eq!(t.apply(&arr, 0), serde_json::json!("aé🌍"));
    }

    #[test]
    fn truncate_integers_uses_floor_modulo() {
        let i32_arr = Int32Array::from(vec![-1, -10, -11, 0, 9, 10, 15]);
        let i64_arr = Int64Array::from(vec![-1i64, -11, 15]);
        let t = IcebergTransform::parse("truncate[10]");
        assert_eq!(t.apply(&i32_arr, 0), serde_json::json!(-10));
        assert_eq!(t.apply(&i32_arr, 1), serde_json::json!(-10));
        assert_eq!(t.apply(&i32_arr, 2), serde_json::json!(-20));
        assert_eq!(t.apply(&i32_arr, 3), serde_json::json!(0));
        assert_eq!(t.apply(&i32_arr, 4), serde_json::json!(0));
        assert_eq!(t.apply(&i32_arr, 5), serde_json::json!(10));
        assert_eq!(t.apply(&i32_arr, 6), serde_json::json!(10));
        assert_eq!(t.apply(&i64_arr, 0), serde_json::json!(-10));
        assert_eq!(t.apply(&i64_arr, 1), serde_json::json!(-20));
        assert_eq!(t.apply(&i64_arr, 2), serde_json::json!(10));
    }

    #[test]
    fn pre_1970_temporal_transforms_floor_toward_neg_infinity() {
        // 1969-12-31T23:59:59.999999Z -> -1 microsecond
        let arr = TimestampMicrosecondArray::from(vec![-1i64]);
        assert_eq!(IcebergTransform::Year.apply(&arr, 0), serde_json::json!(-1));
        assert_eq!(
            IcebergTransform::Month.apply(&arr, 0),
            serde_json::json!(-1)
        );
        assert_eq!(IcebergTransform::Day.apply(&arr, 0), serde_json::json!(-1));
        assert_eq!(IcebergTransform::Hour.apply(&arr, 0), serde_json::json!(-1));
    }

    #[test]
    fn zero_width_and_bucket_count_do_not_panic_and_unknown_type_returns_null() {
        let i_arr = Int32Array::from(vec![42]);
        assert_eq!(
            IcebergTransform::Bucket(0).apply(&i_arr, 0),
            serde_json::Value::Null
        );
        assert_eq!(
            IcebergTransform::Truncate(0).apply(&i_arr, 0),
            serde_json::Value::Null
        );
        let bool_arr = arrow::array::BooleanArray::from(vec![true]);
        let arr: Arc<dyn Array> = Arc::new(bool_arr);
        assert_eq!(
            IcebergTransform::Bucket(8).apply(arr.as_ref(), 0),
            serde_json::Value::Null
        );
    }

    #[test]
    fn truncate_binary_fixed_decimal_and_bucket_binary_fixed_timestamp() {
        let bin = arrow::array::BinaryArray::from_vec(vec![b"abcdef".as_slice()]);
        assert_eq!(
            IcebergTransform::Truncate(3).apply(&bin, 0),
            serde_json::json!([97, 98, 99])
        );
        let fixed = arrow::array::FixedSizeBinaryArray::try_from_iter(
            vec![vec![1u8, 2, 3, 4, 5]].into_iter(),
        )
        .expect("fixed");
        assert_eq!(
            IcebergTransform::Truncate(2).apply(&fixed, 0),
            serde_json::json!([1, 2])
        );
        let dec = arrow::array::Decimal128Array::from(vec![-1i128, 25i128])
            .with_precision_and_scale(10, 2)
            .expect("decimal");
        assert_eq!(
            IcebergTransform::Truncate(10).apply(&dec, 0),
            serde_json::json!("-10")
        );
        assert_eq!(
            IcebergTransform::Truncate(10).apply(&dec, 1),
            serde_json::json!("20")
        );

        let b_bin = IcebergTransform::Bucket(16).apply(&bin, 0);
        let b_fix = IcebergTransform::Bucket(16).apply(&fixed, 0);
        let ts = TimestampMicrosecondArray::from(vec![1_700_000_000_000_000i64]);
        let b_ts = IcebergTransform::Bucket(16).apply(&ts, 0);
        assert!(b_bin.as_u64().is_some_and(|v| v < 16));
        assert!(b_fix.as_u64().is_some_and(|v| v < 16));
        assert!(b_ts.as_u64().is_some_and(|v| v < 16));
    }
}
