// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Version-agnostic `libnvrtc` discovery and JIT compilation.
//!
//! cudarc 0.13's nvrtc loader probes a fixed candidate list
//! (`libnvrtc.so`, `libnvrtc64*.so`, `libnvrtc.so.{12,11,10,1}`) that predates
//! CUDA 13, so pip's `nvidia-*-cu13` wheels (`libnvrtc.so.13`) are never found:
//! the probe panics and the GPU silently falls back to CPU. The demo worked
//! around it by symlinking the probed names and re-execing with
//! `LD_LIBRARY_PATH` (dlopen caches the search path at process start, so it
//! cannot be fixed from inside a running interpreter).
//!
//! This module resolves *whatever* `libnvrtc.so*` is actually installed — any
//! CUDA version, any layout — and compiles the embedded `.cu` sources itself,
//! handing the resulting PTX to cudarc's `load_ptx`. No re-exec, no env-var
//! prefix, no hardcoded version list.
//!
//! Search order (the highest version across all directories wins):
//! 1. `BDB_NVRTC_PATH` (explicit file or directory)
//! 2. the Python `site-packages` reported at module init (pip wheels)
//! 3. `CUDA_HOME` / `CUDA_PATH` / `CUDA_ROOT` (`lib64`, `lib`, `targets/.../lib`)
//! 4. `VIRTUAL_ENV` / `CONDA_PREFIX` / `~/.local` / `/usr` / `/usr/local` wheels
//! 5. `LD_LIBRARY_PATH` entries
//! 6. system multiarch (`/usr/lib/x86_64-linux-gnu`, `/usr/lib64`, `/usr/lib`)

use anyhow::{Context, Result, anyhow, bail};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Opaque nvrtc program handle.
type NvrtcProgram = *mut c_void;
/// nvrtc result code (0 = success).
type NvrtcResult = c_int;

type NvrtcCreateProgram = unsafe extern "C" fn(
    prog: *mut NvrtcProgram,
    src: *const c_char,
    name: *const c_char,
    num_headers: c_int,
    headers: *const *const c_char,
    include_names: *const *const c_char,
) -> NvrtcResult;
type NvrtcCompileProgram = unsafe extern "C" fn(
    prog: NvrtcProgram,
    num_opts: c_int,
    opts: *const *const c_char,
) -> NvrtcResult;
type NvrtcGetPtxSize = unsafe extern "C" fn(prog: NvrtcProgram, size: *mut usize) -> NvrtcResult;
type NvrtcGetPtx = unsafe extern "C" fn(prog: NvrtcProgram, ptx: *mut c_char) -> NvrtcResult;
type NvrtcGetLogSize = unsafe extern "C" fn(prog: NvrtcProgram, size: *mut usize) -> NvrtcResult;
type NvrtcGetLog = unsafe extern "C" fn(prog: NvrtcProgram, log: *mut c_char) -> NvrtcResult;
type NvrtcDestroyProgram = unsafe extern "C" fn(prog: *mut NvrtcProgram) -> NvrtcResult;

/// `site-packages` reported by the Python interpreter at module init.
static PYTHON_SITE_PACKAGES: OnceLock<PathBuf> = OnceLock::new();

/// Record the interpreter's `site-packages` so pip-installed `nvidia-*-cuXX`
/// wheels are discoverable. Called from the `#[pymodule]` init (where the GIL
/// is held); a no-op if already set.
pub fn set_python_site_packages(path: PathBuf) {
    let _ = PYTHON_SITE_PACKAGES.set(path);
}

/// Subdirectories of `dir` whose name starts with `prefix` (empty prefix = all).
fn subdirs_with_prefix(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter(|e| e.file_name().to_string_lossy().starts_with(prefix))
        .map(|e| e.path())
        .collect()
}

/// Best (highest-version) nvrtc library directly inside `dir`.
fn best_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut best: Option<(u32, PathBuf)> = None;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !is_nvrtc_lib(&name) {
            continue;
        }
        let rank = resolved_version_rank(&entry.path());
        if best.as_ref().map(|(r, _)| rank > *r).unwrap_or(true) {
            best = Some((rank, entry.path()));
        }
    }
    best.map(|(_, p)| p)
}

/// `nvidia/*/lib` directories under a `site-packages` root.
fn nvidia_lib_dirs(site_packages: &Path) -> Vec<PathBuf> {
    subdirs_with_prefix(&site_packages.join("nvidia"), "")
        .into_iter()
        .map(|pkg| pkg.join("lib"))
        .collect()
}

/// `site-packages` containing this shared object, found via `dladdr` on Unix
/// or `GetModuleHandleExW` on Windows.
///
/// Works without the GIL, so it covers the Python case even when the
/// `#[pymodule]` init never ran, and any layout where the extension sits under
/// a `site-packages` directory.
#[cfg(unix)]
fn self_site_packages() -> Option<PathBuf> {
    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }
    // SAFETY: `dladdr` is a POSIX libc function with the documented C signature.
    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }

    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    // SAFETY: `dladdr` only reads the address and fills `info`.
    let ok = unsafe { dladdr(self_site_packages as *const c_void, &mut info) };
    if ok == 0 || info.dli_fname.is_null() {
        return None;
    }
    let path = unsafe { CStr::from_ptr(info.dli_fname) }
        .to_string_lossy()
        .into_owned();
    let mut p = PathBuf::from(path);
    while p.pop() {
        if p.file_name().map(|n| n == "site-packages").unwrap_or(false) {
            return Some(p);
        }
    }
    None
}

#[cfg(windows)]
fn self_site_packages() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;

    // SAFETY: kernel32.dll exports these functions with the documented stdcall signatures.
    unsafe extern "system" {
        fn GetModuleHandleExW(
            dwFlags: u32,
            lpModuleName: *const u16,
            phModule: *mut *mut c_void,
        ) -> c_int;
        fn GetModuleFileNameW(hModule: *mut c_void, lpFilename: *mut u16, nSize: u32) -> u32;
    }

    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x00000004;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x00000002;

    let mut h_module: *mut c_void = std::ptr::null_mut();
    let ret = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            self_site_packages as *const u16,
            &mut h_module,
        )
    };
    if ret == 0 || h_module.is_null() {
        return None;
    }

    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetModuleFileNameW(h_module, buf.as_mut_ptr(), buf.len() as u32) };
    if len == 0 || len >= buf.len() as u32 {
        return None;
    }
    buf.truncate(len as usize);
    let os_str = std::ffi::OsString::from_wide(&buf);
    let mut p = PathBuf::from(os_str);
    while p.pop() {
        if p.file_name()
            .map(|n| n == "site-packages" || n == "Lib")
            .unwrap_or(false)
        {
            return Some(p);
        }
    }
    None
}

#[cfg(not(any(unix, windows)))]
fn self_site_packages() -> Option<PathBuf> {
    None
}

/// Python install prefixes that may hold `nvidia-*-cuXX` wheels.
fn python_prefixes() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Some(p) = std::env::var_os(var) {
            out.push(PathBuf::from(p));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        out.push(PathBuf::from(home).join(".local"));
    }
    out.push(PathBuf::from("/usr"));
    out.push(PathBuf::from("/usr/local"));
    out
}

/// Directories that may contain `libnvrtc.so*`, in priority order.
fn candidate_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();

    // 1. Explicit override (file or directory).
    if let Some(p) = std::env::var_os("BDB_NVRTC_PATH") {
        let p = PathBuf::from(p);
        if p.is_dir() {
            dirs.push(p);
        } else if let Some(parent) = p.parent() {
            dirs.push(parent.to_path_buf());
        }
    }

    // 2. The interpreter's site-packages (pip wheels): reported at module init,
    //    or located from this shared object's own path (GIL-free).
    if let Some(sp) = PYTHON_SITE_PACKAGES.get() {
        dirs.extend(nvidia_lib_dirs(sp));
    }
    if let Some(sp) = self_site_packages() {
        dirs.extend(nvidia_lib_dirs(&sp));
    }
    // 2b. PYTHONPATH entries (each is typically a site-packages dir).
    if let Some(pp) = std::env::var_os("PYTHONPATH") {
        for entry in std::env::split_paths(&pp) {
            dirs.extend(nvidia_lib_dirs(&entry));
        }
    }

    // 3. CUDA toolkit installs.
    for var in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"] {
        if let Some(root) = std::env::var_os(var) {
            let root = PathBuf::from(root);
            dirs.push(root.join("bin"));
            dirs.push(root.join("lib64"));
            dirs.push(root.join("lib"));
            dirs.push(root.join("targets/x86_64-linux/lib"));
        }
    }
    dirs.push(PathBuf::from("/usr/local/cuda/lib64"));
    dirs.push(PathBuf::from("/usr/local/cuda/lib"));
    dirs.push(PathBuf::from("/opt/cuda/lib64"));

    // 4. pip / conda wheels under conventional prefixes.
    for prefix in python_prefixes() {
        for py in subdirs_with_prefix(&prefix.join("lib"), "python3") {
            dirs.extend(nvidia_lib_dirs(&py.join("site-packages")));
        }
    }

    // 5. LD_LIBRARY_PATH / PATH.
    if let Some(ld) = std::env::var_os("LD_LIBRARY_PATH") {
        dirs.extend(std::env::split_paths(&ld));
    }
    #[cfg(windows)]
    if let Some(path_var) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path_var));
    }

    // 6. System multiarch / default.
    dirs.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
    dirs.push(PathBuf::from("/usr/lib64"));
    dirs.push(PathBuf::from("/usr/lib"));

    dirs
}

/// Is `name` an nvrtc shared library (not the `-builtins` companion)?
fn is_nvrtc_lib(name: &str) -> bool {
    let is_lib = name.starts_with("libnvrtc") || name.starts_with("nvrtc");
    let is_shared = name.contains(".so") || name.contains(".dll") || name.contains(".dylib");
    let not_builtins = !name.contains("builtins");
    is_lib && is_shared && not_builtins
}

/// Rank a library filename by CUDA version so the highest wins.
///
/// Handles both layouts: `libnvrtc.so.13` / `libnvrtc.so.12.2` and
/// `libnvrtc64_120_0.so` / `libnvrtc64_1200.so`. Unversioned names rank 0.
fn version_rank(name: &str) -> u32 {
    if let Some(idx) = name.find(".so.") {
        let mut parts = name[idx + 4..]
            .split('.')
            .filter_map(|p| p.parse::<u32>().ok());
        let major = parts.next().unwrap_or(0);
        let minor = parts.next().unwrap_or(0);
        return major * 10_000 + minor * 100;
    }
    if let Some(idx) = name.find("nvrtc64_") {
        let digits: String = name[idx + 8..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if digits.len() >= 2 {
            // `120` -> 12, `1200` -> 12, `13` -> 13
            return digits[..2].parse::<u32>().unwrap_or(0) * 10_000;
        }
        if let Ok(major) = digits.parse::<u32>() {
            return major * 10_000;
        }
    }
    0
}

/// Convert `cuDriverGetVersion`'s encoding to the same rank `version_rank`
/// produces. The driver reports `major * 1000 + minor * 10`, so CUDA 13.2 is
/// `13020`; the rank form is `major * 10_000 + minor * 100`.
/// Unix only caller (`driver_cuda_rank`); the unit tests below still exercise
/// the encoding on every target, so keep it compiled and lint-silenced there.
#[cfg_attr(not(unix), allow(dead_code))]
fn cuda_version_to_rank(version: i32) -> Option<u32> {
    if version <= 0 {
        return None;
    }
    let version = version as u32;
    let major = version / 1000;
    let minor = (version % 1000) / 10;
    Some(major * 10_000 + minor * 100)
}

/// The CUDA version the installed driver supports, as a version rank.
///
/// This is what keeps a CUDA 13.5 wheel from feeding PTX 9.5 to a 13.2 driver.
/// `cuDriverGetVersion` is safe to call before `cuInit`, and the library comes
/// from the driver, so no toolkit is required. Returns `None` when the driver
/// cannot be queried, in which case the highest nvrtc is used.
#[cfg(unix)]
fn driver_cuda_rank() -> Option<u32> {
    unsafe {
        let lib = libloading::Library::new("libcuda.so.1").ok()?;
        let get: libloading::Symbol<unsafe extern "C" fn(*mut c_int) -> c_int> =
            lib.get(b"cuDriverGetVersion\0").ok()?;
        let mut version: c_int = 0;
        if get(&mut version) != 0 {
            return None;
        }
        cuda_version_to_rank(version)
    }
}

#[cfg(not(unix))]
fn driver_cuda_rank() -> Option<u32> {
    None
}

/// An explicit `BDB_NVRTC_PATH` is an override, not another candidate.
///
/// Before this, pointing the variable at CUDA 12.9 still lost to a newer
/// system 13.5 because resolution took the highest rank across every directory.
fn override_nvrtc_path() -> Option<PathBuf> {
    let value = std::env::var_os("BDB_NVRTC_PATH")?;
    let path = PathBuf::from(value);
    if path.is_file() {
        Some(path)
    } else if path.is_dir() {
        best_in_dir(&path)
    } else {
        None
    }
}

/// Every nvrtc candidate across the search path, with its version rank.
fn nvrtc_candidates() -> Vec<(u32, PathBuf)> {
    let mut out = Vec::new();
    for dir in candidate_dirs() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if is_nvrtc_lib(&name) {
                out.push((resolved_version_rank(&entry.path()), entry.path()));
            }
        }
    }
    out
}

/// Pick the highest candidate that the driver can consume, falling back to the
/// highest overall when the driver version is unknown or no candidate fits.
fn select_candidate(candidates: &[(u32, PathBuf)], max_rank: Option<u32>) -> Option<PathBuf> {
    let mut compatible: Option<&(u32, PathBuf)> = None;
    let mut highest: Option<&(u32, PathBuf)> = None;
    for candidate in candidates {
        if highest.map(|c| candidate.0 > c.0).unwrap_or(true) {
            highest = Some(candidate);
        }
        if max_rank.map(|max| candidate.0 <= max).unwrap_or(true)
            && compatible.map(|c| candidate.0 > c.0).unwrap_or(true)
        {
            compatible = Some(candidate);
        }
    }
    compatible.or(highest).map(|(_, path)| path.clone())
}

/// Rank a path by the version of the file it actually points at.
///
/// Toolkit layouts present `libnvrtc.so.13` as a symlink to
/// `libnvrtc.so.13.5.79`. Ranking the symlink name alone reads as 13.0 and can
/// slip past a 13.2 driver check while compiling PTX 9.5.
fn resolved_version_rank(path: &Path) -> u32 {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let name = resolved
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    version_rank(&name)
}

/// Resolve the best available `libnvrtc` shared library, version-agnostically
/// and within the installed driver's CUDA version.
pub fn resolve_nvrtc() -> Option<PathBuf> {
    if let Some(path) = override_nvrtc_path() {
        return Some(path);
    }
    select_candidate(&nvrtc_candidates(), driver_cuda_rank())
}

/// Preload nvrtc's `libnvrtc-builtins*` companion with `RTLD_GLOBAL`.
///
/// nvrtc loads its builtins at compile time via its own `dlopen`, looking the
/// library up by soname. When nvrtc comes from a pip wheel the directory is not
/// on the loader search path, so that lookup fails ("failed to open
/// libnvrtc-builtins.alt.so.13.0"). Loading it ourselves with `RTLD_GLOBAL`
/// registers it under its soname, so nvrtc's lookup succeeds.
fn preload_builtins(nvrtc_path: &Path) {
    use std::collections::HashSet;
    use std::sync::Mutex;

    // Track which directories we have already preloaded. A single global
    // "done" flag is wrong: different callers can resolve nvrtc from different
    // directories (e.g. a bogus path in a test, then the real pip wheel), and
    // the first call would suppress the preload the second one needs.
    static PRELOADED: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    let Some(dir) = nvrtc_path.parent() else {
        return;
    };
    let preloaded = PRELOADED.get_or_init(|| Mutex::new(HashSet::new()));
    {
        let guard = preloaded.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains(dir) {
            return;
        }
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_builtins = name.starts_with("libnvrtc-builtins")
            || name.starts_with("nvrtc-builtins")
            || name.starts_with("nvrtc64_builtins");
        let is_shared = name.contains(".so") || name.contains(".dll") || name.contains(".dylib");
        if !is_builtins || !is_shared {
            continue;
        }
        // SAFETY: loading a shared library from a directory we just
        // resolved; RTLD_GLOBAL makes it visible to nvrtc's own dlopen.
        #[cfg(unix)]
        if let Ok(lib) = unsafe {
            libloading::os::unix::Library::open(
                Some(entry.path()),
                libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_GLOBAL,
            )
        } {
            // Keep it loaded for the process lifetime.
            std::mem::forget(lib);
        }
        #[cfg(not(unix))]
        if let Ok(lib) = unsafe { libloading::Library::new(entry.path()) } {
            std::mem::forget(lib);
        }
    }
    preloaded
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(dir.to_path_buf());
}

/// Read the nvrtc program log (best-effort; used for error messages).
unsafe fn read_log(
    prog: NvrtcProgram,
    get_log_size: NvrtcGetLogSize,
    get_log: NvrtcGetLog,
) -> String {
    // SAFETY: caller guarantees `prog` is a valid NVRTC program handle and
    // `get_log_size`/`get_log` are valid function pointers from the loaded libnvrtc.
    unsafe {
        let mut size: usize = 0;
        if get_log_size(prog, &mut size) != 0 || size == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; size];
        if get_log(prog, buf.as_mut_ptr() as *mut c_char) != 0 {
            return String::new();
        }
        CStr::from_ptr(buf.as_ptr() as *const c_char)
            .to_string_lossy()
            .into_owned()
    }
}

/// Compile CUDA C source to PTX using the resolved nvrtc.
///
/// The returned PTX string can be handed to cudarc via
/// `cudarc::nvrtc::Ptx::from_src(..)` + `CudaDevice::load_ptx`.
pub fn compile_ptx(src: &str) -> Result<String> {
    let path = resolve_nvrtc().ok_or_else(|| {
        anyhow!(
            "libnvrtc not found. Install a CUDA toolkit or the `nvidia-cuda-nvrtc-cuXX` \
             wheel, or set BDB_NVRTC_PATH to the library."
        )
    })?;
    compile_ptx_with_path(src, &path)
}

/// `dlopen` flags for nvrtc.
///
/// We deliberately keep the loader default (`RTLD_LAZY | RTLD_LOCAL`). Eager
/// binding (`RTLD_NOW`) was tried but regressed the pip-wheel layout: the
/// `nvidia-*-cu13` `libnvrtc.so.13` resolves some symbols against its
/// `libnvrtc-builtins.alt.so.13.0` companion, and forcing eager resolution at
/// load time broke nvrtc's own runtime lookup of that companion
/// (`failed to open libnvrtc-builtins.alt.so.13.0`). Note that `RTLD_NOW` would
/// not have helped the original failure anyway: the crash was in the loader's
/// initializer loop (`_dl_init`), which runs at `dlopen` regardless of the
/// binding mode. Process-level eager binding is available via `LD_BIND_NOW=1`
/// (set by the demo load) when a caller wants lazy-resolution faults surfaced
/// as load errors.
#[cfg(unix)]
const NVRTC_DLOPEN_FLAGS: std::ffi::c_int =
    libloading::os::unix::RTLD_LAZY | libloading::os::unix::RTLD_LOCAL;

/// Open the resolved nvrtc library with eager binding.
#[cfg(unix)]
fn open_nvrtc(path: &Path) -> Result<libloading::Library> {
    // nvrtc needs its builtins companion on the loader path; preload it.
    preload_builtins(path);
    // SAFETY: `path` points at a real shared library.
    unsafe { libloading::os::unix::Library::open(Some(path), NVRTC_DLOPEN_FLAGS) }
        .map(libloading::Library::from)
        .with_context(|| format!("dlopen {}", path.display()))
}

#[cfg(not(unix))]
fn open_nvrtc(path: &Path) -> Result<libloading::Library> {
    preload_builtins(path);
    unsafe { libloading::Library::new(path) }.with_context(|| format!("dlopen {}", path.display()))
}

/// Loader-safe probe: resolve nvrtc, `dlopen` it with `RTLD_NOW`, and confirm
/// the symbols we call are present — without compiling anything.
///
/// Call this before constructing a CUDA backend so a missing or conflicting
/// nvrtc fails as an `Err` (→ CPU fallback) instead of crashing the process in
/// the dynamic linker. Returns the resolved library path on success.
pub fn preflight() -> Result<PathBuf> {
    let path = resolve_nvrtc().ok_or_else(|| {
        anyhow!(
            "libnvrtc not found. Install a CUDA toolkit or the `nvidia-cuda-nvrtc-cuXX` \
             wheel, or set BDB_NVRTC_PATH to the library."
        )
    })?;
    if let Some(driver) = driver_cuda_rank() {
        let rank = resolved_version_rank(&path);
        if rank > driver {
            let driver_major = driver / 10_000;
            let driver_minor = (driver % 10_000) / 100;
            let nvrtc_major = rank / 10_000;
            let nvrtc_minor = (rank % 10_000) / 100;
            anyhow::bail!(
                "the selected libnvrtc ({nvrtc_major}.{nvrtc_minor}) emits PTX newer than \
                 the installed driver supports ({driver_major}.{driver_minor}); install a \
                 matching `nvidia-cuda-nvrtc-cuXX` wheel, upgrade the driver, or set \
                 BDB_NVRTC_PATH to a compatible library"
            );
        }
    }
    let lib = open_nvrtc(&path)?;
    // SAFETY: symbol signatures match the nvrtc C API; we only check presence.
    unsafe {
        lib.get::<NvrtcCreateProgram>(b"nvrtcCreateProgram\0")
            .context("nvrtcCreateProgram symbol")?;
        lib.get::<NvrtcCompileProgram>(b"nvrtcCompileProgram\0")
            .context("nvrtcCompileProgram symbol")?;
        lib.get::<NvrtcGetPtxSize>(b"nvrtcGetPTXSize\0")
            .context("nvrtcGetPTXSize symbol")?;
        lib.get::<NvrtcGetPtx>(b"nvrtcGetPTX\0")
            .context("nvrtcGetPTX symbol")?;
    }
    Ok(path)
}

/// Compile CUDA C source to PTX using a specific nvrtc library.
pub fn compile_ptx_with_path(src: &str, path: &Path) -> Result<String> {
    let lib = open_nvrtc(path)?;

    // SAFETY: the symbol signatures below match the nvrtc C API.
    unsafe {
        let create: NvrtcCreateProgram = *lib
            .get(b"nvrtcCreateProgram\0")
            .context("nvrtcCreateProgram symbol")?;
        let compile: NvrtcCompileProgram = *lib
            .get(b"nvrtcCompileProgram\0")
            .context("nvrtcCompileProgram symbol")?;
        let get_ptx_size: NvrtcGetPtxSize = *lib
            .get(b"nvrtcGetPTXSize\0")
            .context("nvrtcGetPTXSize symbol")?;
        let get_ptx: NvrtcGetPtx = *lib.get(b"nvrtcGetPTX\0").context("nvrtcGetPTX symbol")?;
        let get_log_size: NvrtcGetLogSize = *lib
            .get(b"nvrtcGetProgramLogSize\0")
            .context("nvrtcGetProgramLogSize symbol")?;
        let get_log: NvrtcGetLog = *lib
            .get(b"nvrtcGetProgramLog\0")
            .context("nvrtcGetProgramLog symbol")?;
        let destroy: NvrtcDestroyProgram = *lib
            .get(b"nvrtcDestroyProgram\0")
            .context("nvrtcDestroyProgram symbol")?;

        let src_c = CString::new(src).context("CUDA source contains a NUL byte")?;
        let name_c = CString::new("kernel.cu").context("kernel name contains a NUL byte")?;

        let mut prog: NvrtcProgram = std::ptr::null_mut();
        let rc = create(
            &mut prog,
            src_c.as_ptr(),
            name_c.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        if rc != 0 {
            bail!("nvrtcCreateProgram failed (code {rc})");
        }

        // No options: nvrtc picks its default architecture, matching cudarc's
        // `compile_ptx` behaviour.
        let rc = compile(prog, 0, std::ptr::null());
        if rc != 0 {
            let log = read_log(prog, get_log_size, get_log);
            destroy(&mut prog);
            bail!("nvrtcCompileProgram failed (code {rc}):\n{log}");
        }

        let mut size: usize = 0;
        let rc = get_ptx_size(prog, &mut size);
        if rc != 0 {
            destroy(&mut prog);
            bail!("nvrtcGetPTXSize failed (code {rc})");
        }
        let mut buf = vec![0u8; size];
        let rc = get_ptx(prog, buf.as_mut_ptr() as *mut c_char);
        destroy(&mut prog);
        if rc != 0 {
            bail!("nvrtcGetPTX failed (code {rc})");
        }

        // nvrtc writes a NUL-terminated string into `buf`.
        Ok(CStr::from_ptr(buf.as_ptr() as *const c_char)
            .to_string_lossy()
            .into_owned())
    }
}

/// Test/dev helper: locate an nvrtc library inside a repo-local `.venv*`.
#[cfg(test)]
pub(crate) fn dev_repo_venv_nvrtc() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with(".venv") {
            continue;
        }
        for py in subdirs_with_prefix(&entry.path().join("lib"), "python3") {
            for dir in nvidia_lib_dirs(&py.join("site-packages")) {
                if let Some(p) = best_in_dir(&dir) {
                    return Some(p);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_rank_orders_cuda_versions() {
        assert!(version_rank("libnvrtc.so.13") > version_rank("libnvrtc.so.12"));
        assert!(version_rank("libnvrtc.so.12") > version_rank("libnvrtc.so.11"));
        assert!(version_rank("libnvrtc.so.12") > version_rank("libnvrtc.so"));
        assert_eq!(version_rank("libnvrtc.so.13"), 130_000);
        assert_eq!(version_rank("libnvrtc64_120_0.so"), 120_000);
        assert_eq!(version_rank("libnvrtc64_1200.so"), 120_000);
        assert_eq!(version_rank("libnvrtc64_13.so"), 130_000);
    }

    #[test]
    fn is_nvrtc_lib_excludes_builtins() {
        assert!(is_nvrtc_lib("libnvrtc.so.13"));
        assert!(is_nvrtc_lib("libnvrtc64_120_0.so"));
        assert!(is_nvrtc_lib("nvrtc64_120_0.dll"));
        assert!(!is_nvrtc_lib("libnvrtc-builtins.so.13.0"));
        assert!(!is_nvrtc_lib("nvrtc64_builtins_120_0.dll"));
        assert!(!is_nvrtc_lib("libcudart.so.13"));
    }

    #[test]
    fn driver_version_encoding_matches_the_rank_scale() {
        assert_eq!(cuda_version_to_rank(13020), Some(130_200)); // CUDA 13.2
        assert_eq!(cuda_version_to_rank(12090), Some(120_900)); // CUDA 12.9
        assert_eq!(cuda_version_to_rank(0), None);
        assert_eq!(cuda_version_to_rank(-1), None);
    }

    #[test]
    fn selection_prefers_the_newest_runner_compatible_library() {
        let candidates = vec![
            (130_500, PathBuf::from("/a/libnvrtc.so.13.5.79")),
            (120_900, PathBuf::from("/b/libnvrtc.so.12.9.86")),
            (110_800, PathBuf::from("/c/libnvrtc.so.11.8")),
        ];
        // A 13.2 driver rejects the 13.5 PTX and takes 12.9.
        assert_eq!(
            select_candidate(&candidates, Some(130_200)),
            Some(PathBuf::from("/b/libnvrtc.so.12.9.86"))
        );
        // An unknown driver keeps the highest.
        assert_eq!(
            select_candidate(&candidates, None),
            Some(PathBuf::from("/a/libnvrtc.so.13.5.79"))
        );
        // When nothing is compatible, the highest is still returned so the
        // caller can report the mismatch with a concrete path.
        assert_eq!(
            select_candidate(&candidates, Some(100_000)),
            Some(PathBuf::from("/a/libnvrtc.so.13.5.79"))
        );
    }

    #[test]
    fn compiles_a_trivial_kernel() {
        // Prefer the environment, then the repo venv (local dev). Skip cleanly
        // when no nvrtc is available (e.g. CI without CUDA).
        let Some(path) = resolve_nvrtc().or_else(dev_repo_venv_nvrtc) else {
            return;
        };
        let ptx = compile_ptx_with_path("extern \"C\" __global__ void noop_kernel() { }", &path)
            .expect("nvrtc should compile a trivial kernel");
        assert!(ptx.contains(".version"), "expected PTX, got: {ptx:.80}");
    }

    /// The loader-safe probe must return `Ok` or a clean `Err` — never crash
    /// the dynamic linker. This is the regression guard for the `_dl_init`
    /// SIGSEGV seen when a conflicting nvrtc was on the loader path.
    #[test]
    fn preflight_never_crashes() {
        match preflight() {
            Ok(p) => eprintln!("nvrtc preflight ok: {}", p.display()),
            Err(e) => eprintln!("nvrtc preflight unavailable (expected on CPU-only hosts): {e}"),
        }
    }

    /// Opening a nonexistent library must be a clean `Err`, not a crash.
    #[test]
    fn open_bogus_nvrtc_is_err_not_crash() {
        let bogus = Path::new("/nonexistent/libnvrtc.so.999");
        assert!(open_nvrtc(bogus).is_err());
    }

    /// We keep the loader default (lazy) for the main library; eager binding is
    /// opt-in at the process level via `LD_BIND_NOW`. `RTLD_NOW` here regressed
    /// the pip-wheel builtins lookup (see `NVRTC_DLOPEN_FLAGS`).
    #[test]
    #[cfg(unix)]
    fn nvrtc_dlopen_flags_keep_loader_default() {
        assert_ne!(NVRTC_DLOPEN_FLAGS & libloading::os::unix::RTLD_LAZY, 0);
    }
}
