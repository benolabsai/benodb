// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use anyhow::{Context, Result};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use std::sync::Arc;

/// Convert Iceberg JSON schema to Arrow Schema
pub fn iceberg_json_to_arrow_schema(
    schema_json: &serde_json::Value,
) -> Result<arrow::datatypes::SchemaRef> {
    let fields_json = schema_json
        .get("fields")
        .and_then(|f| f.as_array())
        .ok_or_else(|| anyhow::anyhow!("Invalid Iceberg schema: missing fields"))?;

    let mut fields = Vec::new();

    for field in fields_json {
        let name = field
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("unknown");
        let type_json = field
            .get("type")
            .ok_or_else(|| anyhow::anyhow!("Field missing type"))?;
        let required = field
            .get("required")
            .and_then(|r| r.as_bool())
            .unwrap_or(false);
        let id = field.get("id").and_then(|i| i.as_i64()).unwrap_or(0);

        let dt = convert_iceberg_type_to_arrow(type_json)?;
        let mut arrow_field = Field::new(name, dt, !required);

        // Store Iceberg ID in metadata
        if id > 0 {
            arrow_field.set_metadata(std::collections::HashMap::from([(
                "iceberg.id".to_string(),
                id.to_string(),
            )]));
        }

        fields.push(arrow_field);
    }

    Ok(Arc::new(Schema::new(fields)))
}

fn convert_iceberg_type_to_arrow(type_json: &serde_json::Value) -> Result<DataType> {
    if let Some(type_str) = type_json.as_str() {
        if type_str.starts_with("decimal(") && type_str.ends_with(')') {
            let inner = &type_str[8..type_str.len() - 1];
            let parts: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
            if parts.len() == 2 {
                let p: u8 = parts[0].parse().context("Invalid decimal precision")?;
                let s: i8 = parts[1].parse().context("Invalid decimal scale")?;
                return Ok(DataType::Decimal128(p, s));
            }
        }
        if type_str.starts_with("fixed[") && type_str.ends_with(']') {
            let inner = &type_str[6..type_str.len() - 1];
            let len: i32 = inner.trim().parse().context("Invalid fixed length")?;
            return Ok(DataType::FixedSizeBinary(len));
        }
        let lower = type_str.to_ascii_lowercase();
        if (lower.starts_with("fixedsizelist(") || lower.starts_with("fixed_list("))
            && lower.ends_with(')')
        {
            let open = lower.find('(').unwrap_or(0);
            let inner = &lower[open + 1..lower.len() - 1];
            let dim = inner
                .split(|c: char| !c.is_ascii_digit())
                .find(|p| !p.is_empty())
                .and_then(|p| p.parse::<i32>().ok())
                .context("Invalid fixedsizelist dimension")?;
            let elem_dt = if inner.contains("float16") {
                DataType::Float16
            } else if inner.contains("float64") || inner.contains("double") {
                DataType::Float64
            } else if inner.contains("uint8") {
                DataType::UInt8
            } else if inner.contains("int8") {
                DataType::Int8
            } else if inner.contains("int32") {
                DataType::Int32
            } else if inner.contains("int64") || inner.contains("long") {
                DataType::Int64
            } else {
                DataType::Float32
            };
            return Ok(DataType::FixedSizeList(
                Arc::new(Field::new("item", elem_dt, true)),
                dim,
            ));
        }

        match type_str {
            "boolean" => Ok(DataType::Boolean),
            "int" => Ok(DataType::Int32),
            "long" => Ok(DataType::Int64),
            "float" => Ok(DataType::Float32),
            "double" => Ok(DataType::Float64),
            "string" => Ok(DataType::Utf8),
            "binary" | "fixed" => Ok(DataType::Binary),
            "date" => Ok(DataType::Date32),
            "time" => Ok(DataType::Time64(TimeUnit::Microsecond)),
            "timestamp" => Ok(DataType::Timestamp(TimeUnit::Microsecond, None)),
            "timestamptz" => Ok(DataType::Timestamp(
                TimeUnit::Microsecond,
                Some("UTC".into()),
            )),
            "timestamp_ns" => Ok(DataType::Timestamp(TimeUnit::Nanosecond, None)),
            "timestamptz_ns" => Ok(DataType::Timestamp(
                TimeUnit::Nanosecond,
                Some("UTC".into()),
            )),
            "time_ns" => Ok(DataType::Time64(TimeUnit::Nanosecond)),
            "uuid" => Ok(DataType::FixedSizeBinary(16)),
            _ => Err(anyhow::anyhow!("Unsupported primitive type: {}", type_str)),
        }
    } else if let Some(obj) = type_json.as_object() {
        // Complex types: list, map, struct
        let type_name = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match type_name {
            "struct" => {
                let fields = obj
                    .get("fields")
                    .and_then(|f| f.as_array())
                    .map(|v| v.as_slice())
                    .unwrap_or(&[]);
                let mut arrow_fields = Vec::new();
                for f in fields {
                    let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("unknown");
                    let field_type = f.get("type").context("Missing type")?;
                    let required = f.get("required").and_then(|r| r.as_bool()).unwrap_or(false);
                    arrow_fields.push(arrow::datatypes::Field::new(
                        name,
                        convert_iceberg_type_to_arrow(field_type)?,
                        !required,
                    ));
                }
                Ok(DataType::Struct(arrow_fields.into()))
            }
            "list" => {
                let element_type = obj
                    .get("element")
                    .or_else(|| obj.get("element-type"))
                    .context("Missing element")?;
                let required = obj
                    .get("element-required")
                    .and_then(|r| r.as_bool())
                    .unwrap_or(false);
                let dt = convert_iceberg_type_to_arrow(element_type)?;
                if let Some(dim) = obj
                    .get(crate::manifest_types::FIXED_SIZE_LIST_ATTR)
                    .and_then(|v| v.as_i64())
                    .filter(|d| *d > 0)
                {
                    // BenoDB vector column: canonical Iceberg `list<T>` plus the
                    // fixed dimension attribute, restored as Arrow FixedSizeList.
                    return Ok(DataType::FixedSizeList(
                        std::sync::Arc::new(arrow::datatypes::Field::new("item", dt, !required)),
                        dim as i32,
                    ));
                }
                Ok(DataType::List(std::sync::Arc::new(
                    arrow::datatypes::Field::new("item", dt, !required),
                )))
            }
            "decimal" => {
                let precision = obj.get("precision").and_then(|p| p.as_u64()).unwrap_or(38) as u8;
                let scale = obj.get("scale").and_then(|s| s.as_u64()).unwrap_or(10) as i8;
                Ok(DataType::Decimal128(precision, scale))
            }
            "map" => {
                let key_type = obj
                    .get("key")
                    .or_else(|| obj.get("key-type"))
                    .context("Missing key-type")?;
                let value_type = obj
                    .get("value")
                    .or_else(|| obj.get("value-type"))
                    .context("Missing value-type")?;
                let value_required = obj
                    .get("value-required")
                    .and_then(|r| r.as_bool())
                    .unwrap_or(true);

                let kt = convert_iceberg_type_to_arrow(key_type)?;
                let vt = convert_iceberg_type_to_arrow(value_type)?;

                Ok(DataType::Map(
                    std::sync::Arc::new(Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                Field::new("key", kt, false), // Keys are usually non-nullable in Iceberg
                                Field::new("value", vt, !value_required),
                            ]
                            .into(),
                        ),
                        false,
                    )),
                    false, // Not sorted by default
                ))
            }
            _ => Err(anyhow::anyhow!("Unsupported complex type: {:?}", type_json)),
        }
    } else {
        Err(anyhow::anyhow!("Invalid types definition: {:?}", type_json))
    }
}

/// Convert Iceberg partition spec to BenoDB PartitionSpec
pub fn iceberg_partition_spec_to_benodb(
    spec_json: &serde_json::Value,
) -> Result<crate::manifest_types::PartitionSpec> {
    use crate::manifest_types::{PartitionField, PartitionSpec};

    let spec_id = spec_json
        .get("spec-id")
        .and_then(|id| id.as_i64())
        .unwrap_or(0) as i32;
    let fields_json = spec_json
        .get("fields")
        .and_then(|f| f.as_array())
        .ok_or_else(|| anyhow::anyhow!("Invalid Iceberg partition spec: missing fields"))?;

    let mut fields = Vec::new();
    for field in fields_json {
        let name = field
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("unknown")
            .to_string();
        let source_id = field
            .get("source-id")
            .and_then(|id| id.as_i64())
            .unwrap_or(0) as i32;
        let transform = field
            .get("transform")
            .and_then(|t| t.as_str())
            .unwrap_or("identity")
            .to_string();
        let field_id = field
            .get("field-id")
            .and_then(|id| id.as_i64())
            .map(|id| id as i32);

        fields.push(PartitionField::new_single(
            source_id, field_id, name, transform,
        ));
    }

    Ok(PartitionSpec { spec_id, fields })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_size_list_attribute_restores_vector_type() {
        let schema_json = serde_json::json!({
            "type": "struct",
            "schema-id": 0,
            "fields": [
                {"id": 1, "name": "vector", "required": false, "type": {
                    "type": "list", "element-id": 101, "element": "float",
                    "element-required": false, "benodb-fixed-size": 4
                }}
            ]
        });
        let schema = iceberg_json_to_arrow_schema(&schema_json).expect("schema");
        match schema.field(0).data_type() {
            DataType::FixedSizeList(item, dim) => {
                assert_eq!(*dim, 4);
                assert_eq!(item.data_type(), &DataType::Float32);
            }
            other => panic!("expected FixedSizeList, got {other:?}"),
        }
    }

    #[test]
    fn plain_list_is_not_treated_as_vector() {
        let schema_json = serde_json::json!({
            "type": "struct",
            "schema-id": 0,
            "fields": [
                {"id": 1, "name": "tags", "required": false, "type": {
                    "type": "list", "element-id": 101, "element": "string",
                    "element-required": false
                }}
            ]
        });
        let schema = iceberg_json_to_arrow_schema(&schema_json).expect("schema");
        assert!(matches!(schema.field(0).data_type(), DataType::List(_)));
    }

    #[test]
    fn uuid_maps_to_fixed_size_binary_16() {
        let schema_json = serde_json::json!({
            "type": "struct",
            "schema-id": 0,
            "fields": [
                {"id": 1, "name": "req_id", "required": true, "type": "uuid"}
            ]
        });
        let schema = iceberg_json_to_arrow_schema(&schema_json).expect("schema");
        assert_eq!(schema.field(0).data_type(), &DataType::FixedSizeBinary(16));
    }
}
