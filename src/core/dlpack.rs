// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Zero copy Arrow ↔ DLPack interchange (issue #138, core substrate).
//!
//! DLPack is the buffer exchange protocol PyTorch's `torch.from_dlpack` and
//! `torch.to_dlpack` speak. The wire format is three plain C structs, so the
//! interchange needs no external dependency: this module defines
//! [`DLManagedTensor`] and its payload, exports an Arrow [`Buffer`] as a
//! DLPack tensor whose deleter is anchored to the buffer's reference count,
//! and imports a foreign DLPack tensor back into a borrowed Rust view. Both
//! directions work in native Rust without LibTorch; the `tch-rs` and Candle
//! adapters are consumers of this boundary, not the boundary itself.
//!
//! The export is zero copy on CPU: the `data` pointer is the Arrow buffer's
//! own allocation, and the `Arc` inside the manager context keeps the
//! allocation alive for exactly as long as the consumer holds the tensor.
//! The import is zero copy as well: the view points into the producer's
//! allocation and the producer's deleter runs exactly once, when the
//! [`ImportedDlPackTensor`] guard is dropped.
//!
//! # Mutability contract
//!
//! Exported Arrow buffers are read only. Arrow buffers may be shared through
//! the `Arc` and may back immutable memory, so a consumer must not write
//! through the exported `data` pointer; a consumer that needs mutability
//! must copy. The import side enforces the same discipline: the view handed
//! to Rust is `&[f32]`, never `&mut [f32]`.
//!
//! # Safety contract
//!
//! Every field the descriptor points at is validated before any raw pointer
//! is handed out or dereferenced: device, dtype, shape, element count, and
//! byte alignment. Malformed tensors are rejected with an error before a
//! view is created. The Rust-to-C ABI itself remains unsafe surface: the
//! consumer side of the boundary (Python or another runtime) still performs
//! the unsafe dereference, and the ownership contract is the DLPack one, not
//! a Rust ownership guarantee.
//!
//! Scope for this release is the CPU path and four element types: float32,
//! float16, int64, and uint8. The Python binding consumes these capsules in
//! `Table.to_torch`, so supported columns reach torch without a copy. Device
//! (CUDA/ROCm) staging and the `tch-rs` adapter are out of scope.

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

/// Element types this module can move across the boundary without a copy.
///
/// The set matches the columns the Python and Rust tensor adapters need:
/// float32 vectors, int64 ids, uint8 codes, and float16 columns carried as raw
/// 16 bit words. Other DLPack types are rejected at import rather than
/// reinterpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DlPackDType {
    /// IEEE 754 binary32 (`code 2`, 32 bits).
    F32,
    /// IEEE 754 binary16 (`code 2`, 16 bits).
    F16,
    /// Signed 64 bit integer (`code 0`, 64 bits).
    I64,
    /// Unsigned 8 bit integer (`code 1`, 8 bits).
    U8,
}

impl DlPackDType {
    /// The DLPack type code: 0 int, 1 uint, 2 float.
    pub fn code(self) -> u8 {
        match self {
            Self::F32 | Self::F16 => 2,
            Self::I64 => 0,
            Self::U8 => 1,
        }
    }

    /// Bit width.
    pub fn bits(self) -> u8 {
        match self {
            Self::F32 => 32,
            Self::F16 => 16,
            Self::I64 => 64,
            Self::U8 => 8,
        }
    }

    /// Byte width of one element.
    pub fn size(self) -> usize {
        self.bits() as usize / 8
    }

    /// Natural alignment a data pointer must satisfy for safe typed access.
    pub fn align(self) -> usize {
        match self {
            Self::I64 => std::mem::align_of::<i64>(),
            Self::F32 => std::mem::align_of::<f32>(),
            Self::F16 => std::mem::align_of::<u16>(),
            Self::U8 => std::mem::align_of::<u8>(),
        }
    }

    /// Map a descriptor back to a supported type. Lanes other than one are
    /// rejected because every supported column is scalar.
    pub fn from_descriptor(code: u8, bits: u8, lanes: u16) -> Option<Self> {
        if lanes != 1 {
            return None;
        }
        match (code, bits) {
            (2, 32) => Some(Self::F32),
            (2, 16) => Some(Self::F16),
            (0, 64) => Some(Self::I64),
            (1, 8) => Some(Self::U8),
            _ => None,
        }
    }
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
/// and drops it, releasing the Arrow buffer's `Arc`, then frees the
/// descriptor allocation itself. Per the DLPack convention the producer
/// owns the whole `DLManagedTensor` allocation, so one deleter call must
/// release all of it.
unsafe extern "C" fn dlpack_deleter(tensor: *mut DLManagedTensor) {
    unsafe {
        if tensor.is_null() {
            return;
        }
        let ctx = (*tensor).manager_ctx;
        if !ctx.is_null() {
            drop(Box::from_raw(ctx as *mut BufferOwner));
        }
        drop(Box::from_raw(tensor));
    }
}

/// Validate a shape against a buffer of `dtype` and return the element count.
///
/// Rejects negative dimensions, shape products that overflow `i64`, and
/// shape/buffer mismatches, all before any raw pointer is created.
fn validate_shape(
    buffer: &Buffer,
    shape: &[i64],
    dtype: DlPackDType,
) -> Result<i64, anyhow::Error> {
    for (i, d) in shape.iter().enumerate() {
        if *d < 0 {
            anyhow::bail!("shape dimension {i} is negative ({d})");
        }
    }
    let expected = shape
        .iter()
        .try_fold(1i64, |acc, d| acc.checked_mul(*d))
        .ok_or_else(|| anyhow::anyhow!("shape {shape:?} overflows i64"))?;
    // `Buffer::len` counts bytes; the shape counts elements.
    let available = (buffer.len() / dtype.size()) as i64;
    if expected != available {
        anyhow::bail!(
            "shape {shape:?} describes {expected} elements but the buffer holds {available}"
        );
    }
    Ok(expected)
}

/// Export a contiguous Arrow buffer as a DLPack tensor.
///
/// `shape` describes the logical view (for a vector column of dimension `d`
/// holding `n` rows, `[n, d]`). The buffer must contain exactly
/// `shape.product()` elements of `dtype`, and its allocation must satisfy that
/// type's alignment. The returned tensor is row-major compact (`strides` is
/// null per the DLPack convention) and its data pointer is the Arrow buffer's
/// own allocation: no bytes are copied.
///
/// The exported memory is read only: the consumer must not write through
/// the `data` pointer. A consumer that needs mutability must copy.
///
/// The `Arc` is cloned into the manager context, so the export stays valid
/// even after the caller drops its own handle to the buffer.
pub fn export_buffer(
    buffer: &Arc<Buffer>,
    shape: &[i64],
    dtype: DlPackDType,
) -> Result<Box<DLManagedTensor>, anyhow::Error> {
    if buffer.is_empty() {
        anyhow::bail!("cannot export an empty buffer as a DLPack tensor");
    }
    validate_shape(buffer, shape, dtype)?;
    if !(buffer.as_ptr() as usize).is_multiple_of(dtype.align()) {
        anyhow::bail!("buffer allocation is not aligned for {dtype:?}");
    }
    let owner = Box::new(BufferOwner {
        buffer: Arc::clone(buffer),
        shape: shape.to_vec(),
        strides: Vec::new(),
    });
    let owner_ptr = Box::into_raw(owner);
    // The buffer's data pointer is valid for the whole shape and stays valid
    // for as long as the consumer owns the exported tensor, because the manager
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
                code: dtype.code(),
                bits: dtype.bits(),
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

/// Export a contiguous `Float32` buffer. Kept as the narrow entry point used
/// by the vector path since v0.18.
pub fn export_f32_buffer(
    buffer: &Arc<Buffer>,
    shape: &[i64],
) -> Result<Box<DLManagedTensor>, anyhow::Error> {
    export_buffer(buffer, shape, DlPackDType::F32)
}

/// A foreign DLPack tensor imported into native Rust.
///
/// The guard owns the `DLManagedTensor` until it is dropped; dropping
/// invokes the producer's deleter exactly once. The tensor is validated at
/// import time (device, dtype, shape, strides, alignment), so a successful
/// import guarantees the typed view matching [`ImportedDlPackTensor::dtype`]
/// is a compact row-major CPU view into the producer's allocation.
///
/// The view is read only. Writing through it would corrupt the producer's
/// allocation, which Rust cannot see the ownership of.
pub struct ImportedDlPackTensor {
    /// The raw descriptor, owned by the producer until the deleter runs.
    raw: *mut DLManagedTensor,
    /// Element count validated at import time.
    numel: usize,
    /// Element type validated at import time.
    dtype: DlPackDType,
}

// The guard holds a raw pointer, so it is neither `Send` nor `Sync`: a
// guard cannot escape the thread that imported it, which keeps every
// dereference between import and drop on one thread.

impl ImportedDlPackTensor {
    /// The validated shape of the imported tensor.
    pub fn shape(&self) -> &[i64] {
        let t = unsafe { &(*self.raw).dl_tensor };
        if t.ndim <= 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(t.shape, t.ndim as usize) }
    }

    /// The validated element type.
    pub fn dtype(&self) -> DlPackDType {
        self.dtype
    }

    /// The imported data as a compact float32 slice.
    ///
    /// Fails only when the tensor is a different validated element type; the
    /// pointer and length were checked before the guard was constructed.
    pub fn f32_view(&self) -> Result<&[f32], anyhow::Error> {
        if self.dtype != DlPackDType::F32 {
            anyhow::bail!("tensor is {:?}, not float32", self.dtype);
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let t = unsafe { &(*self.raw).dl_tensor };
        Ok(unsafe { std::slice::from_raw_parts(t.data as *const f32, self.numel) })
    }

    /// The imported data as a compact int64 slice.
    pub fn i64_view(&self) -> Result<&[i64], anyhow::Error> {
        if self.dtype != DlPackDType::I64 {
            anyhow::bail!("tensor is {:?}, not int64", self.dtype);
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let t = unsafe { &(*self.raw).dl_tensor };
        Ok(unsafe { std::slice::from_raw_parts(t.data as *const i64, self.numel) })
    }

    /// The imported data as a compact uint8 slice.
    pub fn u8_view(&self) -> Result<&[u8], anyhow::Error> {
        if self.dtype != DlPackDType::U8 {
            anyhow::bail!("tensor is {:?}, not uint8", self.dtype);
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let t = unsafe { &(*self.raw).dl_tensor };
        Ok(unsafe { std::slice::from_raw_parts(t.data as *const u8, self.numel) })
    }

    /// The imported float16 data as raw 16 bit words.
    ///
    /// The view is `&[u16]` so callers do not need a `half` dependency to move
    /// the bits; convert at the point that interprets them as binary16.
    pub fn f16_bits_view(&self) -> Result<&[u16], anyhow::Error> {
        if self.dtype != DlPackDType::F16 {
            anyhow::bail!("tensor is {:?}, not float16", self.dtype);
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let t = unsafe { &(*self.raw).dl_tensor };
        Ok(unsafe { std::slice::from_raw_parts(t.data as *const u16, self.numel) })
    }
}

impl Drop for ImportedDlPackTensor {
    fn drop(&mut self) {
        // The deleter must run exactly once. A producer that set no deleter
        // promised static memory; there is nothing to release and the
        // descriptor allocation is not ours to free.
        if let Some(deleter) = unsafe { (*self.raw).deleter } {
            unsafe { deleter(self.raw) };
        }
    }
}

/// Validate a foreign DLPack tensor for a zero copy CPU view and return its
/// element count and type.
///
/// Every check runs before any view is created, so a malformed tensor is
/// rejected with an error rather than handed to Rust as a dangling slice.
///
/// # Safety
/// `raw` must point at a valid `DLManagedTensor` produced by a DLPack
/// producer, and no other consumer may have taken ownership of it.
unsafe fn validate_import(
    raw: *const DLManagedTensor,
) -> Result<(usize, DlPackDType), anyhow::Error> {
    unsafe {
        if raw.is_null() {
            anyhow::bail!("cannot import a null DLPack tensor");
        }
        let t = &(*raw).dl_tensor;
        if t.device.device_type != DLDeviceType::DlCpu as i32 {
            anyhow::bail!(
                "DLPack import supports CPU tensors only, got device type {}",
                t.device.device_type
            );
        }
        let dtype = DlPackDType::from_descriptor(t.dtype.code, t.dtype.bits, t.dtype.lanes)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "DLPack import supports float32, float16, int64, and uint8 with one lane; got code {} bits {} lanes {}",
                t.dtype.code,
                t.dtype.bits,
                t.dtype.lanes
            )
        })?;
        if t.ndim < 0 {
            anyhow::bail!("DLPack tensor has negative ndim ({})", t.ndim);
        }
        let dims: &[i64] = if t.ndim == 0 {
            &[]
        } else {
            if t.shape.is_null() {
                anyhow::bail!("DLPack tensor has ndim {} but a null shape", t.ndim);
            }
            std::slice::from_raw_parts(t.shape, t.ndim as usize)
        };
        for (i, d) in dims.iter().enumerate() {
            if *d < 0 {
                anyhow::bail!("DLPack shape dimension {i} is negative ({d})");
            }
        }
        let numel: usize = dims
            .iter()
            .try_fold(1usize, |acc, d| acc.checked_mul(*d as usize))
            .ok_or_else(|| anyhow::anyhow!("DLPack shape {dims:?} overflows usize"))?;
        if numel == 0 {
            // An empty tensor may carry a null data pointer; the view is empty.
            return Ok((0, dtype));
        }
        if t.data.is_null() {
            anyhow::bail!("DLPack tensor holds {numel} elements but a null data pointer");
        }
        if t.byte_offset != 0 {
            anyhow::bail!(
                "DLPack import does not support a nonzero byte_offset ({})",
                t.byte_offset
            );
        }
        if !(t.data as usize).is_multiple_of(dtype.align()) {
            anyhow::bail!("DLPack tensor data pointer is not aligned for {dtype:?}");
        }
        if !t.strides.is_null() {
            // Accept only compact row-major strides; anything else requires a
            // copy, and the zero copy import does not copy.
            let strides: &[i64] = std::slice::from_raw_parts(t.strides, t.ndim as usize);
            for (i, s) in strides.iter().enumerate() {
                let expected: i64 = dims[i + 1..].iter().product();
                if *s != expected {
                    anyhow::bail!(
                        "DLPack tensor strides are not compact row-major (stride {i} is {s}, expected {expected}); a non-compact import would require a copy"
                    );
                }
            }
        }
        Ok((numel, dtype))
    }
}

/// Import a foreign DLPack tensor as a validated, read only view.
///
/// The returned guard runs the producer's deleter exactly once when dropped.
/// Import is zero copy: the view points into the producer's allocation. Use
/// [`ImportedDlPackTensor::dtype`] to select the matching typed view.
///
/// # Safety
/// `raw` must come from a DLPack producer, must not already be owned by
/// another consumer, and must stay valid until the guard's deleter runs.
/// The tensor must live on the calling thread; the guard is neither `Send`
/// nor `Sync`.
pub unsafe fn import_tensor(
    raw: *mut DLManagedTensor,
) -> Result<ImportedDlPackTensor, anyhow::Error> {
    unsafe {
        let (numel, dtype) = validate_import(raw)?;
        Ok(ImportedDlPackTensor { raw, numel, dtype })
    }
}

/// Import a foreign DLPack tensor and require it to be float32.
///
/// The returned guard runs the producer's deleter exactly once when dropped,
/// including on the type mismatch error path.
///
/// # Safety
/// The same obligations as [`import_tensor`].
pub unsafe fn import_f32_tensor(
    raw: *mut DLManagedTensor,
) -> Result<ImportedDlPackTensor, anyhow::Error> {
    unsafe {
        let guard = import_tensor(raw)?;
        if guard.dtype() != DlPackDType::F32 {
            anyhow::bail!("import_f32_tensor received {:?}", guard.dtype());
        }
        Ok(guard)
    }
}

/// Import a tensor this module exported, as a safe round trip.
///
/// [`export_f32_buffer`] produced the descriptor, so the safety obligations
/// of [`import_f32_tensor`] are already discharged and this wrapper is safe.
pub fn import_exported_tensor(
    tensor: Box<DLManagedTensor>,
) -> Result<ImportedDlPackTensor, anyhow::Error> {
    // Safety: the tensor was produced by this module and has not been
    // handed to any other consumer.
    unsafe { import_f32_tensor(Box::into_raw(tensor)) }
}

/// Consume an exported tensor, invoking its deleter exactly once.
///
/// This is what a Rust-side consumer does when it is done with a tensor it
/// received over the DLPack boundary and does not need a view; Python
/// consumers go through `torch.from_dlpack`, which owns the same contract.
/// The deleter releases the manager context and the descriptor allocation.
///
/// # Safety
/// The tensor must have been produced by this module (or another DLPack
/// producer whose deleter frees `manager_ctx` and the descriptor), and no
/// view of it may be alive.
pub unsafe fn consume_exported_tensor(tensor: Box<DLManagedTensor>) {
    unsafe {
        let raw = Box::into_raw(tensor);
        if let Some(deleter) = (*raw).deleter {
            deleter(raw);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Float32Array;
    use std::sync::atomic::{AtomicUsize, Ordering};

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

    #[test]
    fn export_rejects_negative_and_overflowing_shapes() {
        let array = Float32Array::from(vec![1.0f32, 2.0, 3.0, 4.0]);
        let buffer: Arc<Buffer> = Arc::new(array.values().clone().into_inner());
        assert!(export_f32_buffer(&buffer, &[-2, 2]).is_err());
        let huge = 1i64 << 62;
        assert!(export_f32_buffer(&buffer, &[huge, 4]).is_err());
    }

    /// A producer whose deleter counts invocations, for the exactly-once
    /// contract tests. `manager_ctx` is null; the deleter frees the
    /// descriptor allocation itself, mirroring the module's own deleter.
    /// Each test owns its counter: tests run in parallel and share nothing.
    macro_rules! counting_deleter {
        ($count:ident, $deleter:ident) => {
            static $count: AtomicUsize = AtomicUsize::new(0);
            unsafe extern "C" fn $deleter(tensor: *mut DLManagedTensor) {
                unsafe {
                    $count.fetch_add(1, Ordering::SeqCst);
                    if !tensor.is_null() {
                        drop(Box::from_raw(tensor));
                    }
                }
            }
        };
    }

    fn counting_tensor_with(
        deleter: unsafe extern "C" fn(*mut DLManagedTensor),
        data: *mut std::os::raw::c_void,
        ndim: i32,
        shape: *mut i64,
    ) -> Box<DLManagedTensor> {
        Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data,
                device: DLDevice {
                    device_type: DLDeviceType::DlCpu as i32,
                    device_id: 0,
                },
                ndim,
                dtype: DLDataType {
                    code: 2,
                    bits: 32,
                    lanes: 1,
                },
                shape,
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(deleter),
        })
    }

    /// A plain freeing deleter for the rejection tests, which never observe
    /// the count.
    unsafe extern "C" fn freeing_deleter(tensor: *mut DLManagedTensor) {
        unsafe {
            if !tensor.is_null() {
                drop(Box::from_raw(tensor));
            }
        }
    }

    fn counting_tensor(
        data: *mut std::os::raw::c_void,
        ndim: i32,
        shape: *mut i64,
    ) -> Box<DLManagedTensor> {
        counting_tensor_with(freeing_deleter, data, ndim, shape)
    }

    #[test]
    fn deleter_runs_exactly_once_on_consume() {
        counting_deleter!(CONSUME_COUNT, consume_counting_deleter);
        let mut shape = [2i64, 2];
        let mut values = [1.0f32, 2.0, 3.0, 4.0];
        let tensor = counting_tensor_with(
            consume_counting_deleter,
            values.as_mut_ptr() as *mut std::os::raw::c_void,
            2,
            shape.as_mut_ptr(),
        );
        unsafe { consume_exported_tensor(tensor) };
        assert_eq!(CONSUME_COUNT.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn deleter_runs_exactly_once_on_import_drop() {
        counting_deleter!(IMPORT_COUNT, import_counting_deleter);
        let mut shape = [2i64, 2];
        let mut values = [1.0f32, 2.0, 3.0, 4.0];
        let tensor = counting_tensor_with(
            import_counting_deleter,
            values.as_mut_ptr() as *mut std::os::raw::c_void,
            2,
            shape.as_mut_ptr(),
        );
        {
            let imported =
                unsafe { import_f32_tensor(Box::into_raw(tensor)) }.expect("well-formed tensor");
            assert_eq!(imported.f32_view().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
            assert_eq!(imported.shape(), &[2, 2]);
            // Guard dropped here: the deleter must have run exactly once.
        }
        assert_eq!(IMPORT_COUNT.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn import_round_trips_a_module_export() {
        let values: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let array = Float32Array::from(values.clone());
        let buffer: Arc<Buffer> = Arc::new(array.values().clone().into_inner());
        let exported = export_f32_buffer(&buffer, &[2, 4]).expect("shape matches");

        // The caller drops its own handle; the import must still see live
        // memory because the export's manager context holds the Arc.
        drop(buffer);
        let imported = import_exported_tensor(exported).expect("module export is well-formed");
        assert_eq!(imported.shape(), &[2, 4]);
        assert_eq!(imported.f32_view().unwrap(), values.as_slice());
        // Dropping the guard runs the deleter, which releases the buffer's
        // Arc and the descriptor.
        drop(imported);
    }

    #[test]
    fn import_rejects_malformed_tensors() {
        let mut values = [1.0f32, 2.0, 3.0, 4.0];
        let data = values.as_mut_ptr() as *mut std::os::raw::c_void;
        let mut shape = [2i64, 2];
        // Compact row-major strides for [2, 2] would be [2, 1]; [1, 1] is
        // not compact.
        let mut strides = [1i64, 1];

        // Wrong dtype (float64).
        let mut t = counting_tensor(data, 2, shape.as_mut_ptr());
        t.dl_tensor.dtype.bits = 64;
        assert!(unsafe { import_f32_tensor(Box::into_raw(t)) }.is_err());

        // Non-CPU device.
        let mut t = counting_tensor(data, 2, shape.as_mut_ptr());
        t.dl_tensor.device.device_type = DLDeviceType::DlCuda as i32;
        assert!(unsafe { import_f32_tensor(Box::into_raw(t)) }.is_err());

        // Non-compact strides: a zero copy import would be wrong, so it is
        // rejected rather than copied.
        let mut t = counting_tensor(data, 2, shape.as_mut_ptr());
        t.dl_tensor.strides = strides.as_mut_ptr();
        assert!(unsafe { import_f32_tensor(Box::into_raw(t)) }.is_err());

        // Nonzero byte offset.
        let mut t = counting_tensor(data, 2, shape.as_mut_ptr());
        t.dl_tensor.byte_offset = 4;
        assert!(unsafe { import_f32_tensor(Box::into_raw(t)) }.is_err());

        // Null data with a nonzero element count.
        let t = counting_tensor(std::ptr::null_mut(), 2, shape.as_mut_ptr());
        assert!(unsafe { import_f32_tensor(Box::into_raw(t)) }.is_err());

        // Negative shape dimension.
        let mut neg = [-2i64, 2];
        let t = counting_tensor(data, 2, neg.as_mut_ptr());
        assert!(unsafe { import_f32_tensor(Box::into_raw(t)) }.is_err());

        // Null tensor pointer.
        assert!(unsafe { import_f32_tensor(std::ptr::null_mut()) }.is_err());
    }

    #[test]
    fn import_accepts_an_empty_tensor() {
        counting_deleter!(EMPTY_COUNT, empty_counting_deleter);
        let mut shape = [0i64];
        // Producers may hand out a null data pointer for an empty tensor.
        let tensor = counting_tensor_with(
            empty_counting_deleter,
            std::ptr::null_mut(),
            1,
            shape.as_mut_ptr(),
        );
        let imported = unsafe { import_f32_tensor(Box::into_raw(tensor)) }
            .expect("an empty tensor with a null pointer is well-formed");
        assert!(imported.f32_view().unwrap().is_empty());
        assert_eq!(imported.shape(), &[0]);
        drop(imported);
        assert_eq!(EMPTY_COUNT.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn export_and_import_i64_u8_and_f16_buffers() {
        // int64 ids: 8 bytes per element, and a shape that does not match the
        // byte length must be rejected before the pointer is exposed.
        let ints: Vec<i64> = vec![1, -2, 3];
        let int_buffer: Arc<Buffer> = Arc::new(Buffer::from_slice_ref(&ints));
        assert!(export_buffer(&int_buffer, &[2, 2], DlPackDType::I64).is_err());
        let exported = export_buffer(&int_buffer, &[3], DlPackDType::I64).expect("shape matches");
        assert_eq!(exported.dl_tensor.dtype.code, 0);
        assert_eq!(exported.dl_tensor.dtype.bits, 64);
        let imported = unsafe { import_tensor(Box::into_raw(exported)) }.expect("well-formed");
        assert_eq!(imported.dtype(), DlPackDType::I64);
        assert_eq!(imported.i64_view().unwrap(), ints.as_slice());
        assert!(imported.f32_view().is_err());
        assert!(imported.u8_view().is_err());
        drop(imported);

        // uint8 codes.
        let bytes: Vec<u8> = vec![0, 17, 255];
        let byte_buffer: Arc<Buffer> = Arc::new(Buffer::from_slice_ref(&bytes));
        let exported = export_buffer(&byte_buffer, &[3], DlPackDType::U8).expect("shape matches");
        assert_eq!(exported.dl_tensor.dtype.code, 1);
        assert_eq!(exported.dl_tensor.dtype.bits, 8);
        let imported = unsafe { import_tensor(Box::into_raw(exported)) }.expect("well-formed");
        assert_eq!(imported.dtype(), DlPackDType::U8);
        assert_eq!(imported.u8_view().unwrap(), bytes.as_slice());
        drop(imported);

        // float16 words, carried without a half dependency.
        let words: Vec<u16> = vec![0x3C00, 0x4000];
        let half_buffer: Arc<Buffer> = Arc::new(Buffer::from_slice_ref(&words));
        let exported = export_buffer(&half_buffer, &[2], DlPackDType::F16).expect("shape matches");
        assert_eq!(exported.dl_tensor.dtype.code, 2);
        assert_eq!(exported.dl_tensor.dtype.bits, 16);
        let imported = unsafe { import_tensor(Box::into_raw(exported)) }.expect("well-formed");
        assert_eq!(imported.dtype(), DlPackDType::F16);
        assert_eq!(imported.f16_bits_view().unwrap(), words.as_slice());
        assert!(imported.f32_view().is_err());
        drop(imported);
    }

    #[test]
    fn dtype_descriptor_mapping_matches_the_spec() {
        for (dtype, code, bits) in [
            (DlPackDType::F32, 2, 32),
            (DlPackDType::F16, 2, 16),
            (DlPackDType::I64, 0, 64),
            (DlPackDType::U8, 1, 8),
        ] {
            assert_eq!(dtype.code(), code);
            assert_eq!(dtype.bits(), bits);
            assert_eq!(dtype.size(), bits as usize / 8);
            assert_eq!(DlPackDType::from_descriptor(code, bits, 1), Some(dtype));
        }
        assert_eq!(DlPackDType::from_descriptor(2, 64, 1), None);
        assert_eq!(DlPackDType::from_descriptor(2, 32, 2), None);
        assert_eq!(DlPackDType::from_descriptor(1, 16, 1), None);
    }

    #[test]
    fn import_accepts_an_empty_i64_tensor() {
        counting_deleter!(EMPTY_I64_COUNT, empty_i64_deleter);
        let mut shape = [0i64];
        let mut tensor = counting_tensor_with(
            empty_i64_deleter,
            std::ptr::null_mut(),
            1,
            shape.as_mut_ptr(),
        );
        tensor.dl_tensor.dtype.code = 0;
        tensor.dl_tensor.dtype.bits = 64;
        let imported = unsafe { import_tensor(Box::into_raw(tensor)) }
            .expect("an empty int64 tensor is well-formed");
        assert_eq!(imported.dtype(), DlPackDType::I64);
        assert!(imported.i64_view().unwrap().is_empty());
        assert!(imported.f32_view().is_err());
        drop(imported);
        assert_eq!(EMPTY_I64_COUNT.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn import_f32_tensor_rejects_other_types_and_runs_the_deleter() {
        counting_deleter!(TYPE_COUNT, type_counting_deleter);
        let mut ints = [1i64, 2, 3];
        let mut shape = [3i64];
        let mut tensor = counting_tensor_with(
            type_counting_deleter,
            ints.as_mut_ptr() as *mut std::os::raw::c_void,
            1,
            shape.as_mut_ptr(),
        );
        tensor.dl_tensor.dtype.code = 0;
        tensor.dl_tensor.dtype.bits = 64;
        assert!(unsafe { import_f32_tensor(Box::into_raw(tensor)) }.is_err());
        assert_eq!(TYPE_COUNT.load(Ordering::SeqCst), 1);
    }
}
