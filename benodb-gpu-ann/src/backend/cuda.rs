// Copyright (c) 2026 Richard Albright and BenoDB Contributors.
// Licensed under MIT OR Apache-2.0.

#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
use super::GpuBackend;
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
use crate::metric::Metric;
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
use anyhow::Result;
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
use cudarc::nvrtc::Ptx;
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
use std::collections::HashMap;
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
use std::sync::Arc;

#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_L2: &str = include_str!("../kernels/cuda/l2_distance.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_COSINE: &str = include_str!("../kernels/cuda/cosine_distance.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_INNER_PRODUCT: &str = include_str!("../kernels/cuda/inner_product.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_L1: &str = include_str!("../kernels/cuda/l1_distance.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_HAMMING: &str = include_str!("../kernels/cuda/hamming_distance.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_JACCARD: &str = include_str!("../kernels/cuda/jaccard_distance.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_HAMMING_PACKED: &str = include_str!("../kernels/cuda/hamming_packed.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_JACCARD_PACKED: &str = include_str!("../kernels/cuda/jaccard_packed.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_KMEANS: &str = include_str!("../kernels/cuda/kmeans_assignment.cu");
#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
const CUDA_SRC_BATCH_DISTANCE: &str = include_str!("../kernels/cuda/batch_distance.cu");

#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
pub struct CudaBackend {
    /// Kept alive for the lifetime of the backend; the stream and every cached
    /// `CudaFunction` hold their own `Arc` to it.
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// Kernel name -> loaded function. Every kernel name across all PTX
    /// modules is unique, so the name alone is a sufficient key.
    functions: HashMap<String, CudaFunction>,
}

#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
impl CudaBackend {
    pub fn new(id: usize) -> Result<Self> {
        let ctx = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            CudaContext::new(id)
        })) {
            Ok(Ok(ctx)) => ctx,
            Ok(Err(e)) => anyhow::bail!("CUDA device initialization failed: {:?}", e),
            Err(_) => anyhow::bail!("CUDA driver shared library not available or failed to load"),
        };
        let stream = ctx.default_stream();

        macro_rules! compile_and_load {
            ($ctx:expr, $src:expr, $mod_name:expr, $funcs:expr, [$($kernel:expr),* $(,)?]) => {{
                let ptx_src = crate::backend::nvrtc::compile_ptx($src).map_err(|e| {
                    anyhow::anyhow!("nvrtc compile failed for {}: {:?}", $mod_name, e)
                })?;
                let module = $ctx.load_module(Ptx::from_src(ptx_src))?;
                $(
                    let func = module.load_function($kernel)?;
                    $funcs.insert($kernel.to_string(), func);
                )*
            }};
        }

        let mut functions = HashMap::new();
        compile_and_load!(
            ctx,
            CUDA_SRC_L2,
            "l2_distance",
            functions,
            ["l2_distance_kernel"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_COSINE,
            "cosine_distance",
            functions,
            ["cosine_distance_kernel"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_INNER_PRODUCT,
            "inner_product",
            functions,
            ["inner_product_kernel"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_L1,
            "l1_distance",
            functions,
            ["l1_distance_kernel"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_HAMMING,
            "hamming_distance",
            functions,
            ["hamming_distance_kernel"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_JACCARD,
            "jaccard_distance",
            functions,
            ["jaccard_distance_kernel"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_HAMMING_PACKED,
            "hamming_packed",
            functions,
            ["hamming_packed_kernel"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_JACCARD_PACKED,
            "jaccard_packed",
            functions,
            ["jaccard_packed_kernel"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_KMEANS,
            "kmeans",
            functions,
            ["kmeans_assignment"]
        );
        compile_and_load!(
            ctx,
            CUDA_SRC_BATCH_DISTANCE,
            "batch_distance",
            functions,
            [
                "batch_l2_distance_kernel",
                "batch_cosine_distance_kernel",
                "batch_inner_product_kernel",
                "batch_l1_distance_kernel",
            ]
        );

        Ok(Self {
            _ctx: ctx,
            stream,
            functions,
        })
    }

    fn func(&self, mod_name: &str, kernel_name: &str) -> Result<&CudaFunction> {
        self.functions
            .get(kernel_name)
            .ok_or_else(|| anyhow::anyhow!("CUDA kernel {mod_name}::{kernel_name} not found"))
    }
}

#[cfg(all(
    not(target_os = "macos"),
    not(all(target_os = "windows", target_arch = "aarch64")),
    feature = "cuda"
))]
impl GpuBackend for CudaBackend {
    fn name(&self) -> &str {
        "CUDA"
    }

    fn compute_distance(
        &self,
        query: &[f32],
        vectors: &[f32],
        dim: usize,
        metric: Metric,
    ) -> Result<Vec<f32>> {
        let (mod_name, kernel_name) = match metric {
            Metric::L2 => ("l2_distance", "l2_distance_kernel"),
            Metric::Cosine => ("cosine_distance", "cosine_distance_kernel"),
            Metric::InnerProduct => ("inner_product", "inner_product_kernel"),
            Metric::L1 => ("l1_distance", "l1_distance_kernel"),
            Metric::Hamming => ("hamming_distance", "hamming_distance_kernel"),
            Metric::Jaccard => ("jaccard_distance", "jaccard_distance_kernel"),
        };
        let n_vectors = vectors.len() / dim;
        let d_q = self.stream.clone_htod(query)?;
        let d_v = self.stream.clone_htod(vectors)?;
        let mut d_d = self.stream.alloc_zeros::<f32>(n_vectors)?;
        let func = self.func(mod_name, kernel_name)?;

        const BLOCK: u32 = 256;
        let slots = match metric {
            Metric::Cosine => 3,
            Metric::Jaccard => 2,
            _ => 1,
        };
        let config = LaunchConfig {
            grid_dim: (n_vectors as u32, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: BLOCK * std::mem::size_of::<f32>() as u32 * slots,
        };
        let dim_u32 = dim as u32;
        let n_vectors_u32 = n_vectors as u32;
        let mut launch = self.stream.launch_builder(func);
        launch.arg(&d_q);
        launch.arg(&d_v);
        launch.arg(&mut d_d);
        launch.arg(&dim_u32);
        launch.arg(&n_vectors_u32);
        unsafe {
            launch.launch(config)?;
        }
        Ok(self.stream.clone_dtoh(&d_d)?)
    }

    fn compute_kmeans_assignment(
        &self,
        vectors: &[f32],
        centroids: &[f32],
        dim: usize,
    ) -> Result<Vec<u32>> {
        let n_vectors = vectors.len() / dim;
        let n_clusters = centroids.len() / dim;
        let d_v = self.stream.clone_htod(vectors)?;
        let d_c = self.stream.clone_htod(centroids)?;
        let mut d_out = self.stream.alloc_zeros::<u32>(n_vectors)?;
        let func = self.func("kmeans", "kmeans_assignment")?;
        let config = LaunchConfig::for_num_elems(n_vectors as u32);
        let n_vectors_u32 = n_vectors as u32;
        let n_clusters_u32 = n_clusters as u32;
        let dim_u32 = dim as u32;
        let mut launch = self.stream.launch_builder(func);
        launch.arg(&d_v);
        launch.arg(&d_c);
        launch.arg(&mut d_out);
        launch.arg(&n_vectors_u32);
        launch.arg(&n_clusters_u32);
        launch.arg(&dim_u32);
        unsafe {
            launch.launch(config)?;
        }
        Ok(self.stream.clone_dtoh(&d_out)?)
    }

    fn compute_batch_distance(
        &self,
        queries: &[f32],
        vectors: &[f32],
        dim: usize,
        metric: Metric,
    ) -> Result<Vec<f32>> {
        let (mod_name, kernel_name) = match metric {
            Metric::L2 => ("batch_distance", "batch_l2_distance_kernel"),
            Metric::Cosine => ("batch_distance", "batch_cosine_distance_kernel"),
            Metric::InnerProduct => ("batch_distance", "batch_inner_product_kernel"),
            Metric::L1 => ("batch_distance", "batch_l1_distance_kernel"),
            _ => {
                let n_queries = queries.len().checked_div(dim).unwrap_or(0);
                let n_vectors = vectors.len().checked_div(dim).unwrap_or(0);
                let mut all_distances = Vec::with_capacity(n_queries * n_vectors);
                for q_idx in 0..n_queries {
                    let q = &queries[q_idx * dim..(q_idx + 1) * dim];
                    let dists = self.compute_distance(q, vectors, dim, metric)?;
                    all_distances.extend_from_slice(&dists);
                }
                return Ok(all_distances);
            }
        };

        let n_queries = queries.len().checked_div(dim).unwrap_or(0);
        let n_vectors = vectors.len().checked_div(dim).unwrap_or(0);
        if n_queries == 0 || n_vectors == 0 {
            return Ok(Vec::new());
        }

        let d_q = self.stream.clone_htod(queries)?;
        let d_v = self.stream.clone_htod(vectors)?;
        let mut d_d = self.stream.alloc_zeros::<f32>(n_queries * n_vectors)?;
        let func = self.func(mod_name, kernel_name)?;

        const TILE: u32 = 16;
        let grid_x = (n_vectors as u32).div_ceil(TILE);
        let grid_y = (n_queries as u32).div_ceil(TILE);
        let config = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (TILE, TILE, 1),
            shared_mem_bytes: 0,
        };
        let dim_i32 = dim as i32;
        let n_queries_i32 = n_queries as i32;
        let n_vectors_i32 = n_vectors as i32;
        let mut launch = self.stream.launch_builder(func);
        launch.arg(&d_q);
        launch.arg(&d_v);
        launch.arg(&mut d_d);
        launch.arg(&dim_i32);
        launch.arg(&n_queries_i32);
        launch.arg(&n_vectors_i32);
        unsafe {
            launch.launch(config)?;
        }
        Ok(self.stream.clone_dtoh(&d_d)?)
    }
}
