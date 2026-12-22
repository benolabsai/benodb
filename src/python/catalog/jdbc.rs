// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

use pyo3::prelude::*;
use std::sync::Arc;

use super::super::helpers::{TOKIO_RUNTIME, extract_schema};
use super::super::table::PyTable;
use crate::core::catalog::Catalog;
use crate::core::catalog::jdbc::JdbcCatalogClient;

/// Python wrapper for JDBC Catalog
#[pyclass]
pub struct PyJdbcCatalog {
    client: Arc<JdbcCatalogClient>,
}

#[pymethods]
impl PyJdbcCatalog {
    #[new]
    #[pyo3(signature = (uri, warehouse=None, catalog_name=None))]
    pub(crate) fn new(
        uri: String,
        warehouse: Option<String>,
        catalog_name: Option<String>,
    ) -> PyResult<Self> {
        let catalog_name = catalog_name.unwrap_or_else(|| "default".to_string());
        // `{e:#}` renders the whole anyhow chain; `e.to_string()` would print only
        // the outer context and hide the driver cause (refused connection, bad
        // credentials, missing database) that identifies the fault.
        let client = TOKIO_RUNTIME
            .block_on(async { JdbcCatalogClient::new(uri, warehouse, catalog_name).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((format!("{e:#}"),)))?;

        Ok(PyJdbcCatalog {
            client: Arc::new(client),
        })
    }

    fn create_namespace(&self, namespace: String) -> PyResult<()> {
        TOKIO_RUNTIME
            .block_on(async { self.client.create_namespace(&namespace).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))
    }

    fn namespace_exists(&self, namespace: String) -> PyResult<bool> {
        TOKIO_RUNTIME
            .block_on(async { self.client.namespace_exists(&namespace).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))
    }

    fn drop_namespace(&self, namespace: String) -> PyResult<()> {
        TOKIO_RUNTIME
            .block_on(async { self.client.drop_namespace(&namespace).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))
    }

    /// Create a new table
    #[pyo3(signature = (namespace, table_name, schema, location=None))]
    fn create_table(
        &self,
        namespace: String,
        table_name: String,
        schema: Bound<'_, PyAny>,
        location: Option<String>,
    ) -> PyResult<()> {
        let arrow_schema = extract_schema(schema)?;
        TOKIO_RUNTIME
            .block_on(async {
                self.client
                    .create_table(&namespace, &table_name, arrow_schema, location.as_deref())
                    .await
            })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))
    }

    fn drop_table(&self, namespace: String, table_name: String) -> PyResult<()> {
        TOKIO_RUNTIME
            .block_on(async { self.client.drop_table(&namespace, &table_name).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))
    }

    /// Drop the table **and** delete its storage objects (#160).
    fn purge_table(&self, namespace: String, table_name: String) -> PyResult<()> {
        TOKIO_RUNTIME
            .block_on(async { self.client.purge_table(&namespace, &table_name).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))
    }

    fn list_tables(&self, namespace: String) -> PyResult<Vec<String>> {
        TOKIO_RUNTIME
            .block_on(async { self.client.list_tables(&namespace).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))
    }

    /// Load a table and return the Python `Table` wrapper.
    fn load_table(
        &self,
        py: Python<'_>,
        namespace: String,
        table_name: String,
    ) -> PyResult<Py<PyAny>> {
        let metadata = TOKIO_RUNTIME
            .block_on(async { self.client.load_table(&namespace, &table_name).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))?;

        let table = PyTable::load_from_catalog(
            &metadata.location,
            self.client.clone(),
            &namespace,
            &table_name,
            None,
            None,
        )
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))?;
        super::wrap_python_table(py, table)
    }

    fn table_exists(&self, namespace: String, table_name: String) -> PyResult<bool> {
        TOKIO_RUNTIME
            .block_on(async { self.client.table_exists(&namespace, &table_name).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err((e.to_string(),)))
    }
}
