// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Zero copy Arrow ↔ DLPack interchange (issue #138, core substrate).
//!
//! DLPack is the buffer exchange protocol PyTorch's `torch.from_dlpack` and
//! `torch.to_dlpack` speak. The wire format is three plain C structs, so the
//! interchange needs no external dependency: this module defines
//! [`DLManagedTensor`] and its payload, and exports an Arrow [`Buffer`] as a
//! DLPack tensor whose deleter is anchored to the buffer's reference count.
//! The export is zero copy on CPU: the `data` pointer is the Arrow buffer's
//! own allocation, and the `Arc` inside the manager context keeps the
//! allocation alive for exactly as long as the consumer holds the tensor.
//!
//! Scope for this release is the CPU float32 path the Python Torch
//! interoperability slice uses. Float16, Int64, and UInt8 exports follow the
//! same shape; device (CUDA/ROCm) staging is deferred to the next release
//! together with the `tch-rs` and Candle adapters.

use arrow::buffer::Buffer;
use std::sync::Arc;

/// `DLDeviceType` values from the DLPack specification.
///
/// The discriminants are the spec's, so a tensor exported here is understood
/// by every DLPack consumer unchanged. Two mappings matter for the GPU
/// backends: torch's MPS tensors surface as `DlMetal` (MPS is a framework
/// over Metal, not a DLPack device of its own), and the wgpu backend in
/// `benodb-gpu-ann` maps its Vulkan backend to `DlVulkan` and its Metal
/// backend to `DlMetal`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DLDeviceType {
    /// CPU device (`kDLCPU`).
    DlCpu = 1,
    /// CUDA device (`kDLCUDA`).
    DlCuda = 2,
    /// CUDA pinned host memory (`kDLCUDAHost`).
    DlCudaHost = 3,
    /// OpenCL device (`kDLOpenCL`).
    DlOpenCL = 4,
    /// Vulkan device (`kDLVulkan`); the wgpu Vulkan backend lands here.
    DlVulkan = 7,
    /// Apple Metal device (`kDLMetal`); torch MPS tensors and the wgpu Metal
    /// backend land here.
    DlMetal = 8,
    /// ROCm (HIP) device (`kDLROCM`).
    DlRocm = 10,
    /// ROCm pinned host memory (`kDLROCMHost`).
    DlRocmHost = 11,
    /// CUDA unified managed memory (`kDLCUDAManaged`).
    DlCudaManaged = 13,
    /// Intel oneAPI device (`kDLOneAPI`); torch XPU tensors land here.
    DlOneApi = 16,
}

/// DLPack device descriptor (`DLDevice`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLDevice {
    /// One of the `DLDeviceType` values.
    pub device_type: i32,
    /// Device ordinal (0 for CPU).
    pub device_id: i32,
}

/// DLPack data type descriptor (`DLDataType`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    /// Type code: 0 int, 1 uint, 2 float, 3 bfloat, 4 complex, 5 bool.
    pub code: u8,
    /// Bit width.
    pub bits: u8,
    /// Vector lanes (1 for plain scalars).
    pub lanes: u16,
}

/// DLPack tensor descriptor (`DLTensor`).
#[repr(C)]
pub struct DLTensor {
    /// Points at the first element of the tensor data.
    pub data: *mut std::os::raw::c_void,
    /// Where the data lives.
    pub device: DLDevice,
    /// Number of dimensions.
    pub ndim: i32,
    /// Element type.
    pub dtype: DLDataType,
    /// Per-dimension sizes, length `ndim`.
    pub shape: *mut i64,
    /// Per-dimension strides in elements, length `ndim`; null means compact
    /// row-major.
    pub strides: *mut i64,
    /// Byte offset into `data`.
    pub byte_offset: u64,
}

/// DLPack managed tensor (`DLManagedTensor`): a [`DLTensor`] plus the
/// deleter the consumer must call exactly once when done.
#[repr(C)]
pub struct DLManagedTensor {
    /// The tensor proper.
    pub dl_tensor: DLTensor,
    /// Opaque context the deleter receives; this module stores an owned
    /// `Box<BufferOwner>` here.
    pub manager_ctx: *mut std::os::raw::c_void,
    /// Deleter. The consumer calls this exactly once; it must not be called
    /// while any view derived from the tensor is alive.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// What the deleter owns: the Arrow buffer's reference count and the heap
/// arrays the tensor descriptor points into.
///
/// `buffer` and `strides` are never read through the struct: the descriptor
/// points into them by raw pointer. They exist so the deleter's single drop
/// releases every allocation the export handed out.
struct BufferOwner {
    #[allow(dead_code)]
    buffer: Arc<Buffer>,
    shape: Vec<i64>,
    #[allow(dead_code)]
    strides: Vec<i64>,
}

/// The C-ABI deleter. Reconstructs the `Box<BufferOwner>` from `manager_ctx`
/// and drops it, releasing the Arrow buffer's `Arc`.
unsafe extern "C" fn dlpack_deleter(tensor: *mut DLManagedTensor) {
    if tensor.is_null() {
        return;
    }
    let ctx = (*tensor).manager_ctx;
    if !ctx.is_null() {
        drop(Box::from_raw(ctx as *mut BufferOwner));
    }
}

/// Export a contiguous Arrow `Float32` buffer as a DLPack tensor.
///
/// `shape` describes the logical view (for a vector column of dimension `d`
/// holding `n` rows, `[n, d]`). The buffer must contain exactly
/// `shape.product()` floats. The returned tensor is row-major compact
/// (`strides` is null per the DLPack convention) and its data pointer is the
/// Arrow buffer's own allocation: no bytes are copied.
///
/// The `Arc` is cloned into the manager context, so the export stays valid
/// even after the caller drops its own handle to the buffer.
pub fn export_f32_buffer(
    buffer: &Arc<Buffer>,
    shape: &[i64],
) -> Result<Box<DLManagedTensor>, anyhow::Error> {
    if buffer.is_empty() {
        anyhow::bail!("cannot export an empty buffer as a DLPack tensor");
    }
    let expected: i64 = shape.iter().product::<i64>();
    // `Buffer::len` counts bytes; the shape counts elements.
    let available = (buffer.len() / std::mem::size_of::<f32>()) as i64;
    if expected != available {
        anyhow::bail!(
            "shape {shape:?} describes {expected} floats but the buffer holds {available}"
        );
    }
    let owner = Box::new(BufferOwner {
        buffer: Arc::clone(buffer),
        shape: shape.to_vec(),
        strides: Vec::new(),
    });
    let owner_ptr = Box::into_raw(owner);
    // The buffer's data pointer is valid for `len` floats and stays valid for
    // as long as the consumer owns the exported tensor, because the manager
    // context holds an `Arc` to the same allocation. The cast itself is not
    // an unsafe operation; dereferencing it is, and that happens on the
    // consumer's side of the boundary.
    let data = buffer.as_ptr() as *mut std::os::raw::c_void;
    let tensor = Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data,
            device: DLDevice {
                device_type: DLDeviceType::DlCpu as i32,
                device_id: 0,
            },
            ndim: shape.len() as i32,
            dtype: DLDataType {
                code: 2, // float
                bits: 32,
                lanes: 1,
            },
            shape: unsafe { (*owner_ptr).shape.as_mut_ptr() },
            strides: std::ptr::null_mut(),
            byte_offset: 0,
        },
        manager_ctx: owner_ptr as *mut std::os::raw::c_void,
        deleter: Some(dlpack_deleter),
    });
    Ok(tensor)
}

/// Consume an exported tensor, invoking its deleter exactly once.
///
/// This is what a Rust-side consumer does when it is done with a tensor it
/// received over the DLPack boundary; Python consumers go through
/// `torch.from_dlpack`, which owns the same contract.
///
/// # Safety
/// The tensor must have been produced by this module (or another DLPack
/// producer whose deleter frees `manager_ctx`), and no view of it may be
/// alive.
pub unsafe fn consume_exported_tensor(tensor: Box<DLManagedTensor>) {
    let raw = Box::into_raw(tensor);
    if let Some(deleter) = (*raw).deleter {
        deleter(raw);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Float32Array;

    #[test]
    fn export_describes_the_buffer_without_copying() {
        let values: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let array = Float32Array::from(values);
        let buffer: Arc<Buffer> = Arc::new(array.values().clone().into_inner());

        let tensor = export_f32_buffer(&buffer, &[3, 4]).expect("shape matches");
        let t = &tensor.dl_tensor;
        assert_eq!(t.ndim, 2);
        assert_eq!(t.dtype.code, 2);
        assert_eq!(t.dtype.bits, 32);
        assert_eq!(t.device.device_type, DLDeviceType::DlCpu as i32);
        assert!(t.strides.is_null(), "compact row-major per the convention");
        // Zero copy: the exported data pointer is the Arrow buffer's own
        // allocation.
        assert_eq!(t.data as *const f32, buffer.as_ptr() as *const f32);
        // The shape array lives in the manager context.
        let shape = unsafe { std::slice::from_raw_parts(t.shape, 2) };
        assert_eq!(shape, &[3, 4]);

        // Dropping the caller's handle does not invalidate the export: the
        // manager context holds its own Arc.
        drop(buffer);
        let view = unsafe { std::slice::from_raw_parts(t.data as *const f32, 12) };
        assert_eq!(view[7], 7.0);

        unsafe { consume_exported_tensor(tensor) };
    }

    #[test]
    fn export_rejects_shape_mismatch_and_empty_buffers() {
        let array = Float32Array::from(vec![1.0f32, 2.0]);
        let buffer: Arc<Buffer> = Arc::new(array.values().clone().into_inner());
        assert!(export_f32_buffer(&buffer, &[3, 4]).is_err());
        let empty: Arc<Buffer> = Arc::new(
            Float32Array::from(Vec::<f32>::new())
                .values()
                .clone()
                .into_inner(),
        );
        assert!(export_f32_buffer(&empty, &[0]).is_err());
    }
}
