// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! Resource admission limits for long-lived processes.
//!
//! BenoDB is designed to run serverless: the same binary must be safe in
//! a 4 GB container and scale up to a large host. Every limit therefore has an
//! **active default derived from the memory actually available to the process**
//! — the container's cgroup limit when one is set, otherwise the host's physical
//! memory — rather than a fixed constant or an "off unless configured" switch.
//!
//! - **Memory:** [`effective_memory_bytes`] reports the cgroup-aware limit, and
//!   the ingest high-water mark and heap-trim budget are derived from it (see
//!   [`crate::core::memory`] and [`crate::core::table`]).
//! - **Disk:** [`free_disk_bytes_for_new_file`] reports the free space on the
//!   filesystem that will hold a new file, and [`min_free_disk_bytes`] resolves
//!   the default admission threshold ([`DEFAULT_MIN_FREE_DISK_GB`]). A flush is
//!   refused when a local table's
//!   filesystem is below it, so the failure is a clear error *before* any bytes
//!   are written rather than a partial segment mid-write.
//! - **CPU:** the writer never runs unbounded. Segment index builds go through
//!   `Table::index_build_gate` (`BDB_INDEX_BUILD_CONCURRENCY`, memory-scaled)
//!   and parallel segment reads through a semaphore sized by
//!   `auto_detect_parallel_readers`.
//!
//! See `RESOURCE_LIMITS.md` for the full list of knobs.

/// Conservative memory budget used when no limit can be detected.
///
/// Serverless-safe: an undetectable environment is treated as a small container
/// rather than an unbounded host, so the guards stay active.
pub const FALLBACK_MEMORY_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Fraction of the effective memory used for the ingest high-water mark and the
/// heap-trim budget.
///
/// Deliberately a single knob: an operator who wants to run a query-heavy
/// workload lowers this (or sets `BDB_MAX_INGEST_RAM_GB`) rather than accepting
/// a fixed split. Independent override: `BDB_INDEX_BUILD_CONCURRENCY`.
pub const MEMORY_BUDGET_FRACTION: f64 = 0.8;

/// Bytes in one gibibyte.
///
/// Every `*_GB` knob in this module and the ingest back-pressure is actually a
/// GiB: the environment overrides have always converted with `1024^3`. The
/// derived defaults used to divide by `10^9` instead, so `BDB_MAX_INGEST_RAM_GB`
/// and the memory-derived default disagreed by ~7.4%. They now share this
/// constant so a value means the same thing however it was set.
pub const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Default minimum free disk space for local (`file://`) tables, in GiB.
pub const DEFAULT_MIN_FREE_DISK_GB: f64 = 1.0;

/// Parse a cgroup memory-limit value.
///
/// Returns `None` for "no limit": cgroup v2 writes `max`, and cgroup v1 writes a
/// sentinel near `i64::MAX` (`0x7FFF_FFFF_FFFF_F000`). A literal `0` is also
/// treated as unlimited.
pub fn parse_cgroup_limit(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    let value: u64 = trimmed.parse().ok()?;
    if value == 0 || value >= (1u64 << 60) {
        return None;
    }
    Some(value)
}

/// Walk a cgroup v2 or v1 relative path from leaf up through every ancestor to
/// the root, returning the **tightest** (minimum) finite memory limit found.
fn strictest_ancestor_limit(mount_root: &str, rel_path: &str, filename: &str) -> Option<u64> {
    let root = std::path::Path::new(mount_root);
    let trimmed = rel_path.trim().trim_start_matches('/');
    let mut best: Option<u64> = None;

    let mut check = |dir: &std::path::Path| {
        if let Some(lim) = read_limit(&dir.join(filename)) {
            best = Some(best.map_or(lim, |cur| cur.min(lim)));
        }
    };

    if !trimmed.is_empty() {
        let mut cur = root.join(trimmed);
        loop {
            check(&cur);
            if cur == root {
                break;
            }
            if !cur.pop() || !cur.starts_with(root) {
                break;
            }
        }
    } else {
        check(root);
    }
    best
}

/// Read the container's memory limit from cgroup v2, then v1.
///
/// Resolves the process's own cgroup from `/proc/self/cgroup` and walks every
/// ancestor up to the cgroup root (so a parent slice limit in cgroup v2 is
/// honoured even when the leaf scope reads `max`), falling back to the root
/// paths used by cgroup-namespaced containers.
fn cgroup_memory_limit_bytes() -> Option<u64> {
    let mut best: Option<u64> = None;
    let record = |best: &mut Option<u64>, lim: Option<u64>| {
        if let Some(v) = lim {
            *best = Some(best.map_or(v, |cur| cur.min(v)));
        }
    };

    if let Ok(contents) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in contents.lines() {
            // cgroup v2: "0::/path"
            if let Some(rest) = line.strip_prefix("0::") {
                record(
                    &mut best,
                    strictest_ancestor_limit("/sys/fs/cgroup", rest, "memory.max"),
                );
            }
            // cgroup v1: "N:memory:/path" (the controller list may be comma-joined)
            let mut parts = line.splitn(3, ':');
            if let (Some(_hier), Some(controllers), Some(path)) =
                (parts.next(), parts.next(), parts.next())
                && controllers.split(',').any(|c| c == "memory")
            {
                record(
                    &mut best,
                    strictest_ancestor_limit(
                        "/sys/fs/cgroup/memory",
                        path,
                        "memory.limit_in_bytes",
                    ),
                );
            }
        }
    }
    if best.is_some() {
        return best;
    }
    // cgroup-namespaced containers report "/" above; try the root paths directly.
    for path in [
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ] {
        record(&mut best, read_limit(std::path::Path::new(path)));
    }
    best
}

fn read_limit(path: &std::path::Path) -> Option<u64> {
    parse_cgroup_limit(&std::fs::read_to_string(path).ok()?)
}

/// Process address-space ceiling (`RLIMIT_AS`), if one is set.
///
/// `ulimit -v` and some sandboxes set this; it is a hard ceiling on the process
/// and therefore a better budget basis than host RAM when present. macOS has no
/// cgroups, so this is the only per-process limit available there (and it is
/// usually unlimited, in which case host RAM is used).
#[cfg(unix)]
// `rlim_t` is already `u64` on Linux x86_64 (hence the lint) but is narrower on
// other Unix targets, so the cast is kept for portability.
#[allow(clippy::unnecessary_cast)]
fn rlimit_address_space_bytes() -> Option<u64> {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `getrlimit` writes only into `lim`.
    if unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut lim) } != 0 {
        return None;
    }
    let cur = lim.rlim_cur;
    // `RLIM_INFINITY` (and the near-`u64::MAX` sentinels some platforms use) and
    // a zero limit all mean "no usable ceiling".
    if cur == 0 || cur >= (1u64 << 60) {
        return None;
    }
    Some(cur as u64)
}

#[cfg(not(unix))]
fn rlimit_address_space_bytes() -> Option<u64> {
    None
}

/// Total physical memory visible to this process, in bytes.
///
/// Resolution order: the container's cgroup limit (so a 4 GB container on a
/// 32 GB host reports 4 GB), then a process `RLIMIT_AS` ceiling, then host RAM
/// (`/proc/meminfo` on Linux, `sysctl hw.memsize` on macOS).
pub fn total_memory_bytes() -> Option<u64> {
    cgroup_memory_limit_bytes()
        .or_else(rlimit_address_space_bytes)
        .or_else(host_memory_bytes)
}

/// Memory actually usable by this process, in bytes.
///
/// Prefers the host's *available* memory over its total. On a shared machine
/// (a desktop also running a browser, another build, etc.) `MemTotal` overstates
/// what this process can allocate, so guards sized from it never trip before the
/// OS OOM-killer does — the demo load was killed at ~74 GB RSS on a 121 GiB host
/// because the derived high-water mark was ~102 GB. A cgroup limit or
/// `RLIMIT_AS` ceiling is a hard cap and is used as-is; only the host-RAM
/// fallback switches to available memory.
pub fn usable_memory_bytes() -> Option<u64> {
    cgroup_memory_limit_bytes()
        .or_else(rlimit_address_space_bytes)
        .or_else(host_available_memory_bytes)
        .or_else(host_memory_bytes)
}

/// Effective memory budget in bytes: the usable limit, or
/// [`FALLBACK_MEMORY_BYTES`] when nothing can be detected.
pub fn effective_memory_bytes() -> u64 {
    usable_memory_bytes().unwrap_or(FALLBACK_MEMORY_BYTES)
}

/// Process-wide memory budget resolved once at startup.
///
/// Prevents a self-shrinking feedback loop where `MemAvailable` drops as this
/// process allocates RAM, causing caches or derived probe limits to contract
/// mid-run. Dynamic headroom checks should continue to call
/// [`effective_memory_bytes`] directly.
pub fn process_memory_budget_bytes() -> u64 {
    static CACHED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CACHED.get_or_init(effective_memory_bytes)
}

/// Ingest RAM high-water mark in GiB for a given memory budget.
///
/// Pure so the derivation can be asserted for a specific container size. The
/// result is in GiB (`BYTES_PER_GIB`), matching how `BDB_MAX_INGEST_RAM_GB` is
/// interpreted, so the derived and overridden values are directly comparable.
pub fn max_ingest_ram_gb_for(memory_bytes: u64) -> f64 {
    (memory_bytes as f64 * MEMORY_BUDGET_FRACTION) / BYTES_PER_GIB
}

/// Heap-trim budget in bytes for a given memory budget.
pub fn memory_budget_bytes_for(memory_bytes: u64) -> u64 {
    (memory_bytes as f64 * MEMORY_BUDGET_FRACTION) as u64
}

/// Default ingest RAM high-water mark in GB, derived from the effective memory.
pub fn default_max_ingest_ram_gb() -> f64 {
    max_ingest_ram_gb_for(effective_memory_bytes())
}

/// Default heap-trim budget in bytes, derived from the effective memory.
pub fn default_memory_budget_bytes() -> u64 {
    memory_budget_bytes_for(effective_memory_bytes())
}

/// Fraction of the effective memory used as the DataFusion query memory limit.
///
/// Derived as a fraction of effective memory (rather than `BDB_MAX_INGEST_RAM_GB`)
/// so query working sets scale with the host or container limit.
pub const DATAFUSION_MEMORY_FRACTION: f64 = 0.5;

/// Default DataFusion query memory limit in bytes.
///
/// Derived from the effective memory so SQL sorts/joins/aggregations spill to
/// disk instead of OOMing.
pub fn default_datafusion_memory_bytes() -> u64 {
    (effective_memory_bytes() as f64 * DATAFUSION_MEMORY_FRACTION) as u64
}

#[cfg(target_os = "linux")]
fn host_memory_bytes() -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Host memory currently available for new allocations, in bytes.
///
/// Linux exposes this directly as `MemAvailable` — the kernel's estimate of how
/// much can be allocated without swapping. macOS has no equivalent, so callers
/// fall back to [`host_memory_bytes`].
#[cfg(target_os = "linux")]
fn host_available_memory_bytes() -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(target_os = "windows")]
#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    fn GetDiskFreeSpaceExW(
        lp_directory_name: *const u16,
        lp_free_bytes_available_to_caller: *mut u64,
        lp_total_number_of_bytes: *mut u64,
        lp_total_number_of_free_bytes: *mut u64,
    ) -> i32;
}

#[cfg(target_os = "windows")]
fn windows_memory_status() -> Option<MemoryStatusEx> {
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is properly initialized with `dw_length` set to its size.
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
        Some(status)
    } else {
        None
    }
}

#[cfg(target_os = "windows")]
fn host_memory_bytes() -> Option<u64> {
    windows_memory_status()
        .map(|s| s.ull_total_phys)
        .filter(|&b| b > 0)
}

#[cfg(target_os = "windows")]
fn host_available_memory_bytes() -> Option<u64> {
    windows_memory_status()
        .map(|s| s.ull_avail_phys)
        .filter(|&b| b > 0)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn host_available_memory_bytes() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
fn host_memory_bytes() -> Option<u64> {
    unsafe {
        let mut memsize: u64 = 0;
        let mut size = std::mem::size_of_val(&memsize);
        let name = std::ffi::CString::new("hw.memsize").ok()?;
        if libc::sysctlbyname(
            name.as_ptr(),
            &mut memsize as *mut _ as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        ) == 0
        {
            Some(memsize)
        } else {
            None
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn host_memory_bytes() -> Option<u64> {
    None
}

/// Free bytes available to this process on the filesystem containing `path`.
///
/// Returns `None` when the platform or path cannot be queried; callers must
/// treat that as "unknown" and proceed rather than refuse work.
#[cfg(unix)]
// `statvfs`'s `f_bavail`/`f_frsize` are already `u64` on Linux x86_64 (hence the
// lint) but are narrower or wider on other Unix targets, so the casts are kept
// for portability.
#[allow(clippy::unnecessary_cast)]
pub fn free_disk_bytes(path: &std::path::Path) -> Option<u64> {
    use std::ffi::CString;
    let c_path = CString::new(path.to_str()?).ok()?;
    // SAFETY: `statvfs` writes only into `st`, and `c_path` is a valid,
    // NUL-terminated C string that outlives the call.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut st) };
    if rc != 0 {
        return None;
    }
    Some((st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
}

#[cfg(target_os = "windows")]
pub fn free_disk_bytes(path: &std::path::Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free_avail: u64 = 0;
    let mut total: u64 = 0;
    let mut total_free: u64 = 0;
    // SAFETY: `wide` is NUL-terminated UTF-16 and out parameters are valid stack pointers.
    let rc =
        unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_avail, &mut total, &mut total_free) };
    if rc != 0 { Some(free_avail) } else { None }
}

/// Non-Unix, non-Windows fallback: free space is not queried.
#[cfg(not(any(unix, target_os = "windows")))]
pub fn free_disk_bytes(_path: &std::path::Path) -> Option<u64> {
    None
}

/// Free bytes on the filesystem that will hold `path`, which may not exist yet.
///
/// Walks up to the nearest existing ancestor so a not-yet-created table
/// directory still resolves to its parent filesystem.
pub fn free_disk_bytes_for_new_file(path: &std::path::Path) -> Option<u64> {
    let mut probe = path;
    loop {
        if probe.exists() {
            return free_disk_bytes(probe);
        }
        match probe.parent() {
            Some(parent) => probe = parent,
            None => return None,
        }
    }
}

/// Minimum-free-disk admission threshold in bytes ([`DEFAULT_MIN_FREE_DISK_GB`]).
pub fn min_free_disk_bytes() -> u64 {
    (DEFAULT_MIN_FREE_DISK_GB * 1024.0 * 1024.0 * 1024.0) as u64
}

/// Enforce [`min_free_disk_bytes`] against a local path.
///
/// Returns `Ok(())` when the free space is unknown (fail-open), and
/// `Err(message)` when the filesystem is below the threshold.
pub fn check_min_free_disk(path: &std::path::Path) -> Result<(), String> {
    let min_bytes = min_free_disk_bytes();
    let Some(free) = free_disk_bytes_for_new_file(path) else {
        return Ok(());
    };
    if free < min_bytes {
        return Err(format!(
            "only {:.2} GiB free on {} — below the minimum free-disk threshold ({:.2} GiB)",
            free as f64 / BYTES_PER_GIB,
            path.display(),
            min_bytes as f64 / BYTES_PER_GIB
        ));
    }
    Ok(())
}

// --------------------------------------------------------------------------- //
// Hardware profile: generation-aware defaults for the retrieval plane.
//
// See plans/hardware_profile_auto_scaling.md. Detection order is deliberate:
//
//   1. Invariants that are free and deterministic: cgroup memory, CPU topology
//      (physical cores / sockets / NUMA), and the PCIe link generation of the
//      local NVMe.
//   2. Memory bandwidth is **measured**, not looked up: a CPU model-number table
//      only covers a slice of x86 desktops and says nothing about ARM servers
//      or Apple Silicon. `measure_stream_gbs()` reads a 32 MiB buffer five times
//      and keeps the fastest pass, and the result is cached on disk under a
//      topology key, so a process pays for the probe once per machine rather
//      than once per start (a busy host can move a single reading by ~2x, which
//      is why one reading is not taken as the default every time).
//   3. Otherwise falls back to `STREAM_BASELINE_GBS`.
// --------------------------------------------------------------------------- //

/// Streaming read bandwidth of the reference host (DDR4-3200 dual channel,
/// measured 20.1 GB/s with an 800 MB read-only sum).
pub const STREAM_BASELINE_GBS: f32 = 20.1;

/// Fraction of streaming bandwidth an IVF-HNSW fan-out query actually reaches
/// (measured 5.5 GB/s effective against 20.1 GB/s streaming at 1M x 128-D).
pub const RANDOM_ACCESS_EFFICIENCY: f32 = 5.5 / 20.1;

/// Fraction of `probes x rows_per_cluster x vector_bytes` that is actually
/// evaluated (measured ratio at 32 probes on 1M x 128-D).
pub const EVAL_FRACTION: f32 = 0.63;

/// Default per-query latency budget (ms) used to derive `n_probe`.
pub const DEFAULT_SEARCH_P50_BUDGET_MS: f32 = 5.0;

/// Named memory classes: (label, streaming GB/s). Multiples of the measured
/// DDR4 baseline from plans/hardware_profile_auto_scaling.md section 7, Table D.
pub const MEMORY_CLASSES: &[(&str, f32)] = &[
    ("ddr4-2ch", STREAM_BASELINE_GBS),
    ("ddr5-4800-2ch", STREAM_BASELINE_GBS * 1.5),
    ("ddr5-5600-2ch", STREAM_BASELINE_GBS * 1.75),
    ("ddr5-6400-2ch", STREAM_BASELINE_GBS * 2.0),
    ("ddr5-8ch", STREAM_BASELINE_GBS * 6.0),
];

/// Resolved hardware profile for this process (see the module comment above).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareProfile {
    /// `effective_memory_bytes()`: cgroup v2/v1 -> RLIMIT_AS -> host available.
    pub memory_bytes: u64,
    /// `available_parallelism()`: honours cgroup `cpu.max`.
    pub cpus: usize,
    /// Streaming memory bandwidth used for planning, in GB/s.
    pub memory_stream_gbs: f32,
    /// PCIe link generation of the local NVMe (3/4/5), or 0 when unknown or
    /// absent (object storage is network-bound, not generation-bound).
    pub storage_gen: u8,
}

impl HardwareProfile {
    /// Detect the profile from the host and the environment.
    pub fn detect() -> Self {
        HardwareProfile {
            memory_bytes: process_memory_budget_bytes(),
            cpus: std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1),
            memory_stream_gbs: memory_stream_gbs(),
            storage_gen: storage_generation(),
        }
    }

    /// Process-wide profile, resolved once.
    pub fn global() -> &'static HardwareProfile {
        static PROFILE: std::sync::OnceLock<HardwareProfile> = std::sync::OnceLock::new();
        PROFILE.get_or_init(HardwareProfile::detect)
    }

    /// Effective bandwidth for random-access graph traversal, GB/s.
    pub fn effective_bw_gbs(&self) -> f32 {
        self.memory_stream_gbs * RANDOM_ACCESS_EFFICIENCY
    }
}

/// Resolve a named memory class to its streaming GB/s.
///
/// Pure so the class table is testable without touching the environment.
pub fn stream_gbs_for_profile_name(name: &str) -> Option<f32> {
    let key = name.trim().to_ascii_lowercase();
    MEMORY_CLASSES
        .iter()
        .find(|(label, _)| *label == key)
        .map(|(_, gbs)| *gbs)
}

/// Topology facts that predict memory bandwidth without a CPU model table.
///
/// Portability matters here: the same rule has to hold on Intel and AMD
/// desktops, ARM servers (Graviton/Ampere), and Apple Silicon. A model-number
/// table handles none of the latter, so the profile carries *structure* (cores,
/// sockets, NUMA nodes) plus a *measured* bandwidth (see [`measure_stream_gbs`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTopology {
    /// Logical CPUs visible to this process (cgroup `cpu.max` aware).
    pub logical: usize,
    /// Physical cores (distinct `(package, core)` pairs), capped by `logical`.
    pub physical: usize,
    /// Physical packages (sockets); 1 on every single-socket client, including
    /// Apple Silicon.
    pub sockets: usize,
    /// NUMA nodes visible to the process; 1 when not reported.
    pub numa_nodes: usize,
}

/// Detect CPU topology, portably and without a model-name lookup.
///
/// * **Physical cores:** `num_cpus::get_physical()` - handles Linux, macOS and
///   Windows, including Apple Silicon (performance + efficiency cores) and ARM
///   servers.
/// * **Logical CPUs:** `available_parallelism()` - honours cgroup `cpu.max` and
///   Windows job objects, so it is the number of CPUs this process may run on.
/// * **Sockets / NUMA:** read from `/sys/devices/system/cpu` on Linux; other
///   platforms report 1, which is correct for every single-socket client and
///   conservative for a multi-socket server.
/// * Any failure falls back to `(logical, logical, 1, 1)`.
pub fn cpu_topology() -> CpuTopology {
    let logical = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .max(1);
    let physical = num_cpus::get_physical().clamp(1, logical);
    #[cfg(target_os = "linux")]
    let (sockets, numa_nodes) = (
        linux_sockets().unwrap_or(1),
        linux_numa_nodes().unwrap_or(1),
    );
    #[cfg(not(target_os = "linux"))]
    let (sockets, numa_nodes) = (1usize, 1usize);
    CpuTopology {
        logical,
        physical,
        sockets,
        numa_nodes,
    }
}

#[cfg(target_os = "linux")]
fn linux_sockets() -> Option<usize> {
    use std::collections::HashSet;
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut packages: HashSet<String> = HashSet::new();
    for entry in entries.flatten() {
        let topo = entry.path().join("topology").join("physical_package_id");
        if let Ok(pkg) = std::fs::read_to_string(topo) {
            packages.insert(pkg.trim().to_string());
        }
    }
    if packages.is_empty() {
        None
    } else {
        Some(packages.len())
    }
}

#[cfg(target_os = "linux")]
fn linux_numa_nodes() -> Option<usize> {
    let entries = std::fs::read_dir("/sys/devices/system/node").ok()?;
    let n = entries
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .strip_prefix("node")
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
        .count();
    if n == 0 { None } else { Some(n) }
}

/// Parse a sysfs `max_link_speed` / `current_link_speed` string ("8.0 GT/s PCIe")
/// into a PCIe generation number (1..=6). Pure so it can be unit tested.
pub fn parse_pcie_gen(raw: &str) -> Option<u8> {
    let token = raw.split_whitespace().next()?;
    let gt: f32 = token.parse().ok()?;
    match gt {
        g if g >= 60.0 => Some(6),
        g if g >= 30.0 => Some(5),
        g if g >= 15.0 => Some(4),
        g if g >= 7.5 => Some(3),
        g if g >= 4.5 => Some(2),
        g if g >= 2.0 => Some(1),
        _ => None,
    }
}

/// PCIe generation of the local NVMe drive, if one is present and readable.
///
/// Scans `/sys/bus/pci/devices/*/class` for the NVMe storage class (`0x010802`),
/// preferring `max_link_speed` (so ASPM power-saving does not misreport Gen1/2)
/// and taking the highest generation in deterministic path order. Returns `0`
/// when nothing is found, which includes every object-storage deployment.
pub fn storage_generation() -> u8 {
    #[cfg(target_os = "linux")]
    {
        return storage_generation_in(std::path::Path::new("/sys/bus/pci/devices"));
    }
    // macOS and Windows do not expose the PCIe link over a filesystem path; 0
    // means "unknown", which the storage rules treat conservatively.
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Testable core of [`storage_generation`] against an arbitrary sysfs root.
pub fn storage_generation_in(root: &std::path::Path) -> u8 {
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    let mut paths: Vec<std::path::PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    let mut best: u8 = 0;
    for path in paths {
        let Ok(class) = std::fs::read_to_string(path.join("class")) else {
            continue;
        };
        if class.trim() != "0x010802" {
            continue;
        }
        let speed = std::fs::read_to_string(path.join("max_link_speed"))
            .or_else(|_| std::fs::read_to_string(path.join("current_link_speed")));
        if let Ok(speed) = speed
            && let Some(generation) = parse_pcie_gen(&speed)
        {
            best = best.max(generation);
        }
    }
    best
}

/// Measure streaming memory bandwidth by reading a buffer larger than typical
/// L3/SLC caches using a 4-way independent accumulator reduction (avoiding a
/// single `f32` loop-carried latency chain).
///
/// Disabled during silent process startup so a contended host or VM cannot
/// poison the 30-day calibration cache.
pub fn measure_stream_gbs() -> Option<f32> {
    const TRIALS: usize = 5;
    let bytes: usize = if process_memory_budget_bytes() >= 1024 * 1024 * 1024 {
        128 * 1024 * 1024
    } else {
        32 * 1024 * 1024
    };
    let buf = vec![1.0f32; bytes / 4];
    let pass = |data: &[f32]| -> f32 {
        let mut acc = [0.0f32; 4];
        let chunks = data.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            acc[0] += c[0];
            acc[1] += c[1];
            acc[2] += c[2];
            acc[3] += c[3];
        }
        let mut total = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        for &v in rem {
            total += v;
        }
        total
    };
    // Warm the pages so a trial measures bandwidth, not first-touch faults.
    std::hint::black_box(pass(&buf));
    let mut best: Option<f32> = None;
    for _ in 0..TRIALS {
        let t0 = std::time::Instant::now();
        let sum = pass(&buf);
        let elapsed = t0.elapsed().as_secs_f32();
        std::hint::black_box(sum);
        if elapsed <= 0.0 {
            continue;
        }
        let gbs = (bytes as f32) / elapsed / 1e9;
        if (0.5..=2000.0).contains(&gbs) {
            best = Some(best.map_or(gbs, |b: f32| b.max(gbs)));
        }
    }
    best
}

/// Streaming bandwidth in GB/s for planning, resolved once per process.
///
/// Order: fresh matching calibration cache -> conservative fallback
/// [`STREAM_BASELINE_GBS`].
///
/// Probing is **opt-in** so startup never allocates 128 MiB or poisons a
/// 30-day cache when running on a contended host.
pub fn memory_stream_gbs() -> f32 {
    static CACHED: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *CACHED.get_or_init(resolve_memory_stream_gbs)
}

fn resolve_memory_stream_gbs() -> f32 {
    if let Some(v) = read_calibration_cache() {
        return v;
    }
    STREAM_BASELINE_GBS
}

/// Path of the calibration cache:
/// - Linux: `$XDG_CACHE_HOME/benodb/hwcal` -> `$HOME/.cache/benodb/hwcal` -> temp dir
/// - macOS: `$HOME/Library/Caches/benodb/hwcal` -> temp dir
/// - Windows: `%LOCALAPPDATA%\benodb\hwcal` -> temp dir
pub fn calibration_cache_path() -> std::path::PathBuf {
    let env_dir = |k: &str| {
        std::env::var(k)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from)
    };
    let base = if cfg!(target_os = "windows") {
        env_dir("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        env_dir("HOME").map(|h| h.join("Library").join("Caches"))
    } else {
        env_dir("XDG_CACHE_HOME").or_else(|| env_dir("HOME").map(|h| h.join(".cache")))
    }
    .unwrap_or_else(std::env::temp_dir);
    base.join("benodb").join("hwcal")
}

/// Identity a calibration is valid for: architecture, OS, CPU topology, and
/// **total** physical/cgroup memory. Deliberately excludes volatile
/// `MemAvailable` and ASPM-sensitive `storage_generation()` so the 30-day cache
/// actually hits across process restarts.
pub fn calibration_machine_key() -> String {
    let topo = cpu_topology();
    format!(
        "{}|{}|{}|{}|{}|{}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        topo.physical,
        topo.sockets,
        topo.numa_nodes,
        total_memory_bytes().unwrap_or(FALLBACK_MEMORY_BYTES)
    )
}

fn read_calibration_cache() -> Option<f32> {
    let key = calibration_machine_key();
    read_calibration_cache_at(&calibration_cache_path(), &key)
}

/// Testable core of the cache read: `path` + expected machine `key`.
pub fn read_calibration_cache_at(path: &std::path::Path, key: &str) -> Option<f32> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut fields = text.lines();
    let stored_key = fields.next()?.trim();
    let value: f32 = fields.next()?.trim().parse().ok()?;
    let stamp: u64 = fields.next().unwrap_or("0").trim().parse().unwrap_or(0);
    if stored_key != key {
        return None;
    }
    // 30-day TTL: a calibration belongs to a machine snapshot, not forever
    // (DIMM population, BIOS memory training, and OS updates can move it).
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if now.saturating_sub(stamp) > 30 * 24 * 3600 {
        return None;
    }
    if (0.5..=2000.0).contains(&value) {
        Some(value)
    } else {
        None
    }
}

/// Testable core of the cache write (atomic temp-file + rename so concurrent
/// processes never leave a truncated `hwcal` file).
pub fn write_calibration_cache_at(path: &std::path::Path, key: &str, gbs: f32) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // One field per line: key, GB/s, unix timestamp.
    let body = format!("{key}\n{gbs}\n{now}\n");
    let tmp = path.with_extension(format!(
        "tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    if std::fs::write(&tmp, body).is_ok() && std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Per-query latency budget used when deriving `n_probe` (ms).
pub fn search_p50_budget_ms() -> f32 {
    DEFAULT_SEARCH_P50_BUDGET_MS
}

/// `BDB_CACHE_GB` default: `clamp(M / 16 GiB, 1, 16)`.
///
/// Conservative because multiple independent `moka` caches in `cache.rs` size
/// themselves from this value; explicit `BDB_CACHE_GB` always overrides.
pub fn default_cache_gb_for(memory_bytes: u64) -> u64 {
    let gib = memory_bytes / (1024 * 1024 * 1024);
    (gib / 16).clamp(1, 16)
}

/// Default internal block cache budget: `clamp(M / 16 GiB, 1, 32)`.
pub fn default_block_cache_gb_for(memory_bytes: u64) -> u64 {
    let gib = memory_bytes / (1024 * 1024 * 1024);
    (gib / 16).clamp(1, 32)
}

/// `BDB_CACHE_GB` resolved: explicit env value, else the startup-budget-derived default.
pub fn cache_gb_from_env() -> u64 {
    std::env::var("BDB_CACHE_GB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|v| *v > 0)
        .unwrap_or_else(|| default_cache_gb_for(process_memory_budget_bytes()))
}

/// Derive `n_probe` from a latency budget and the resolved memory bandwidth.
///
/// `n_probe = clamp(round(target_ms * eff_bw / bytes_per_probe), 2, 32)` rounded
/// to a multiple of 8, with `bytes_per_probe = EVAL_FRACTION * (rows / n_lists)
/// * vector_bytes` and `eff_bw = RANDOM_ACCESS_EFFICIENCY * stream_gbs`.
///
/// Falls back to the square-root rule when the index shape is unknown
/// (`rows == 0` or `n_lists == 0`). The result is also halved while the probed
/// working set would exceed half of the cache budget.
pub fn derive_n_probe(
    n_lists: usize,
    rows: usize,
    vector_bytes: usize,
    stream_gbs: f32,
    target_ms: f32,
    cache_bytes: u64,
) -> usize {
    let sqrt_fallback = || -> usize {
        if n_lists == 0 {
            return 16;
        }
        let raw = (n_lists as f32).sqrt().ceil() as usize;
        (raw.div_ceil(8) * 8).clamp(2, 32)
    };
    if rows == 0 || n_lists == 0 || vector_bytes == 0 {
        return sqrt_fallback();
    }
    let rows_per_cluster = rows as f32 / n_lists as f32;
    let bytes_per_probe = EVAL_FRACTION * rows_per_cluster * vector_bytes as f32;
    if bytes_per_probe <= 0.0 {
        return sqrt_fallback();
    }
    let budget_bytes = target_ms * 1e-3 * stream_gbs * RANDOM_ACCESS_EFFICIENCY * 1e9;
    let raw = (budget_bytes / bytes_per_probe).round().clamp(0.0, 32.0) as usize;
    // Snap to the NEAREST multiple of 8: the measured optimum at 1M/DDR4 is 16
    // (raw 17.1), and rounding up would have picked 24 and overshot it.
    let snapped = ((raw + 4) / 8) * 8;
    let mut probes = snapped.clamp(2, 32).min(n_lists).max(1);
    // Working-set guard: halve while the probed bytes exceed half the cache.
    let half_cache = (cache_bytes / 2) as f32;
    while probes > 2 && (probes as f32) * bytes_per_probe > half_cache {
        probes = (probes / 2).max(2);
    }
    probes
}

/// Bytes per vector for a stored vector-index algorithm name.
pub fn vector_bytes_for_algorithm(algorithm: &str, dim: usize) -> usize {
    let a = algorithm.to_ascii_lowercase();
    if a.contains("turboquant4") || a.contains("tq4") {
        dim.div_ceil(2)
    } else if a.contains("turboquant8")
        || a.contains("tq8")
        || a.contains("sq8")
        || a.contains("pq")
    {
        dim
    } else {
        dim * 4
    }
}

/// Default `ef_search` when the caller does not pass one:
/// `clamp(4 * k, 32, 256).max(k)`, with a floor of 100 for filtered queries
/// (which need a wider beam to find enough live rows). Guarantees `ef >= k`
/// even for large `k` (e.g. `k = 100` -> `ef = 256`, not `128`).
pub fn default_ef_search(k: usize, filtered: bool) -> usize {
    let base = (4 * k).clamp(32, 256).max(k);
    if filtered { base.max(100) } else { base }
}

/// Probe count for a query, from the shape of the index it is about to search.
///
/// Thin wrapper over [`derive_n_probe`] that fills in the process profile, the
/// budget and the cache size, so call sites read as one line.
pub fn derived_probes_for_index(
    n_lists: usize,
    rows: usize,
    algorithm: &str,
    dim: usize,
    segments_in_query: usize,
) -> usize {
    let profile = HardwareProfile::global();
    let cache_bytes = cache_gb_from_env() * 1024 * 1024 * 1024;
    // A query fans out over every segment's index, so the per-query latency
    // budget is shared: with 10 segments each segment gets a tenth of the
    // budget. Without this the derivation reads one 100k-row segment, sees a
    // small bytes_per_probe and picks the 32-probe cap for every segment
    // (10 x 32 graphs per query), which is exactly the cost this rule exists to
    // remove.
    let budget_ms = search_p50_budget_ms() / segments_in_query.max(1) as f32;
    let derived = derive_n_probe(
        n_lists,
        rows,
        vector_bytes_for_algorithm(algorithm, dim),
        profile.memory_stream_gbs,
        budget_ms,
        cache_bytes,
    );
    cap_saturated_high_dim_probes(derived, n_lists, dim)
}

/// Minimum dimensionality at which a saturated probe budget is capped back at
/// the pre-0.21 heuristic (see [`cap_saturated_high_dim_probes`]).
pub const SATURATED_PROBES_MIN_DIM: usize = 512;

/// The pre-0.21 probe heuristic: `int(sqrt(n_lists)) * 5`, floor 16, capped at
/// `n_lists`.
pub fn heuristic_n_probe(n_lists: usize) -> usize {
    if n_lists == 0 {
        return 16;
    }
    (((n_lists as f64).sqrt() as usize) * 5)
        .max(16)
        .min(n_lists)
}

/// Cap a saturated probe budget back at the sqrt heuristic on wide vectors.
///
/// On small tables the latency budget is not binding, so `derive_n_probe`
/// saturates its 32-probe cap and then `min(n_lists)` — "probe every cluster".
/// At 20k rows (`n_lists = 28`) the quantized arms of the 784/960-D
/// ANN-Benchmarks sets got 28 probes against the heuristic's 25: +5.6% graph
/// visits (10,614 -> 11,212 per query) for **no** recall change (mnist-784
/// `tq4` 0.9002 and fashion-mnist-784 `tq4` 0.8902 in both 0.19.1 and 0.21.0,
/// recall is beam-limited there), which cost 5-7% QPS in the container A/B.
///
/// The gate is deliberately narrow: only `dim >= 512` and only when the derived
/// value saturated to `n_lists`. The 64-256-D sets (sift, nytimes, glove,
/// lastfm) keep their extra probes, where they do buy recall (+1.1 to +2.0 pt),
/// and the 16-probe f32 wins at 784/960-D are untouched because they never
/// saturate.
pub fn cap_saturated_high_dim_probes(probes: usize, n_lists: usize, dim: usize) -> usize {
    if dim >= SATURATED_PROBES_MIN_DIM && probes >= n_lists {
        probes.min(heuristic_n_probe(n_lists))
    } else {
        probes
    }
}

/// Default SPANN-style centroid distance-ratio factor for adaptive multi-probe.
///
/// Matches `RoutingPolicy::Adaptive::default()` in `vector_router.rs`. On
/// 40k-sample sweeps (n_lists=200..217, min=16, max=70), `1.35` keeps median
/// probes near 20 on SIFT-128 (2% hitting max) while expanding 20% of ambiguous
/// GloVe-100-angular queries to the ceiling.
pub const ADAPTIVE_PROBE_FACTOR: f32 = 1.35;

/// Reference dimensionality at which [`ADAPTIVE_PROBE_FACTOR`] applies
/// unscaled (calibrated on 1M `sift-128-euclidean`).
pub const ADAPTIVE_PROBE_REF_DIM: f32 = 128.0;

/// Scale the centroid distance-ratio threshold by concentration of measure.
///
/// Relative distance spread shrinks roughly as `1 / sqrt(dim)`: on 960-D
/// `gist-960-euclidean`, an unscaled `1.35` expanded 38.5% of queries to the
/// ceiling (cutting `f32` pure QPS from 153 to 39), whereas `1.128` keeps `p50`
/// near 16 and `p90` near 19. On 100-D `glove-100-angular`, it widens to
/// `1.396` to recover recall on the flatter angular tail.
///
/// Clamped to `[1.10, 1.50]`.
pub fn adaptive_probe_factor_for_dim(dim: usize) -> f32 {
    if dim == 0 {
        return ADAPTIVE_PROBE_FACTOR;
    }
    let scale = (ADAPTIVE_PROBE_REF_DIM / dim as f32).sqrt();
    (1.0 + (ADAPTIVE_PROBE_FACTOR - 1.0) * scale).clamp(1.10, 1.50)
}

/// Upper bound on adaptive probe expansion so very large tables
/// (`n_lists = 65_536`) do not fan out to thousands of clusters per query.
pub const ADAPTIVE_MAX_PROBES_CAP: usize = 128;

/// Minimum cluster count before enabling SPANN-style 2-way boundary vector
/// replication. Below this threshold (e.g. 20k-row tables with `n_lists <= 28`)
/// queries already cover nearly every cluster, so duplicating entries adds
/// build/storage cost without recall upside.
pub const SPANN_BOUNDARY_MIN_LISTS: usize = 64;

/// Concentration-scaled `d2 / d1` ratio for SPANN 2-way boundary replication.
///
/// Mirrors [`adaptive_probe_factor_for_dim`]: `1.0 + 0.05 * sqrt(128 / dim)`,
/// clamped to `[1.02, 1.06]`. Measured extra entries on 25k samples:
/// `glove-100` (`1.057`) ~24%, `sift-128` (`1.050`) ~38%, `gist-960` (`1.020`) ~25%.
pub fn spann_boundary_ratio_for_dim(dim: usize) -> f32 {
    if dim == 0 {
        return 1.05;
    }
    let scale = (ADAPTIVE_PROBE_REF_DIM / dim as f32).sqrt();
    (1.0 + 0.05 * scale).clamp(1.02, 1.06)
}

/// Floor applied to adaptive `min_probes` so wide `f32` indexes (e.g. 1M
/// `gist-960-euclidean`, where `vector_bytes=3840` drops `derive_n_probe` to 8)
/// do not starve below quantized arms (`16`). Does not alter `derive_n_probe`
/// itself or exceed `n_lists`.
pub fn adaptive_min_probes(derived: usize, n_lists: usize) -> usize {
    if n_lists == 0 {
        return derived.max(1);
    }
    derived.max(16).min(n_lists)
}

/// Precision-independent upper bound for adaptive probe expansion.
///
/// Scales with `sqrt(n_lists) * 5` (via [`heuristic_n_probe`]) capped at
/// [`ADAPTIVE_MAX_PROBES_CAP`], and never drops below `min_probes` (or exceeds
/// `n_lists`). Because it does not depend on `vector_bytes`, exact `f32`
/// indexes get the same recall ceiling as quantized `tq8`/`sq8`/`tq4` indexes.
pub fn adaptive_max_probes(n_lists: usize, min_probes: usize) -> usize {
    if n_lists == 0 {
        return min_probes.max(1);
    }
    heuristic_n_probe(n_lists)
        .min(ADAPTIVE_MAX_PROBES_CAP)
        .max(min_probes)
        .min(n_lists)
        .max(1)
}

/// Distance threshold corresponding to `d_min` and multiplicative `factor`.
///
/// Handles near-zero distances (fixed `1e-4` floor) and negative inner-product
/// distances (where a looser threshold is less negative: `d_min * (2 - factor)`).
#[inline]
pub fn adaptive_probe_threshold(d_min: f32, factor: f32) -> f32 {
    if !d_min.is_finite() {
        f32::NEG_INFINITY
    } else if d_min.abs() < 1e-6 {
        1e-4
    } else if d_min < 0.0 {
        d_min * (2.0 - factor)
    } else {
        d_min * factor
    }
}

/// Choose how many leading clusters from `sorted_dists` (ascending) to probe.
///
/// Starts at `min_probes` and expands while `d <= adaptive_probe_threshold(base_min, factor)`,
/// up to `max_probes`. Easy, well-clustered queries stop at `min_probes`;
/// boundary queries on overlapping/angular distributions expand automatically.
pub fn select_adaptive_probes_against(
    sorted_dists: &[f32],
    base_min: f32,
    min_probes: usize,
    max_probes: usize,
    factor: f32,
) -> usize {
    select_adaptive_probes_iter(
        sorted_dists.iter().copied(),
        sorted_dists.len(),
        base_min,
        min_probes,
        max_probes,
        factor,
    )
}

/// Zero-allocation variant of [`select_adaptive_probes_against`] over an
/// ascending iterator of centroid distances.
pub fn select_adaptive_probes_iter<I: Iterator<Item = f32>>(
    sorted_dists: I,
    len: usize,
    base_min: f32,
    min_probes: usize,
    max_probes: usize,
    factor: f32,
) -> usize {
    if len == 0 {
        return 0;
    }
    let lo = min_probes.max(1).min(len);
    let hi = max_probes.max(lo).min(len);
    if lo >= hi || !base_min.is_finite() || factor <= 1.0 {
        return lo;
    }
    let threshold = adaptive_probe_threshold(base_min, factor);
    let mut count = lo;
    for d in sorted_dists.skip(lo).take(hi - lo) {
        if d.is_finite() && d <= threshold {
            count += 1;
        } else {
            break;
        }
    }
    count
}

/// Convenience wrapper over [`select_adaptive_probes_against`] using
/// `sorted_dists[0]` as `base_min`.
pub fn select_adaptive_probes(
    sorted_dists: &[f32],
    min_probes: usize,
    max_probes: usize,
    factor: f32,
) -> usize {
    let Some(&d_min) = sorted_dists.first() else {
        return 0;
    };
    select_adaptive_probes_against(sorted_dists, d_min, min_probes, max_probes, factor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cgroup_limit_handles_unlimited_forms() {
        assert_eq!(parse_cgroup_limit("max"), None);
        assert_eq!(parse_cgroup_limit("  max\n"), None);
        assert_eq!(parse_cgroup_limit(""), None);
        assert_eq!(parse_cgroup_limit("0"), None);
        // cgroup v1's "unlimited" sentinel.
        assert_eq!(parse_cgroup_limit("9223372036854771712"), None);
    }

    #[test]
    fn parse_cgroup_limit_reads_real_limits() {
        assert_eq!(
            parse_cgroup_limit("4294967296"),
            Some(4 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            parse_cgroup_limit("  2147483648\n"),
            Some(2 * 1024 * 1024 * 1024)
        );
        assert_eq!(parse_cgroup_limit("not-a-number"), None);
    }

    #[test]
    fn effective_memory_is_always_positive() {
        // Detection may fail in a sandbox; the fallback must still be active.
        assert!(effective_memory_bytes() >= FALLBACK_MEMORY_BYTES);
    }

    #[cfg(unix)]
    #[test]
    fn rlimit_ceiling_is_plausible_when_present() {
        // Usually unlimited (None); when set it must be a sane, finite value.
        if let Some(bytes) = rlimit_address_space_bytes() {
            assert!(bytes > 0 && bytes < (1u64 << 60));
        }
    }

    #[test]
    fn total_memory_is_detected_on_this_platform() {
        // Linux/macOS must resolve a real value; other platforms may not.
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        assert!(total_memory_bytes().is_some());
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn usable_memory_is_positive_and_no_more_than_total() {
        // Guards are sized from usable memory, so it must be a real, positive
        // value that never exceeds the machine's total.
        let usable = usable_memory_bytes().expect("usable memory should be detectable");
        assert!(usable > 0, "usable memory must be positive, got {usable}");
        if let Some(total) = total_memory_bytes() {
            assert!(
                usable <= total,
                "usable ({usable}) must not exceed total ({total})"
            );
        }
    }

    #[test]
    fn derived_defaults_scale_with_effective_memory() {
        // The derivation is pure; assert it against a fixed budget so the test
        // is not sensitive to `MemAvailable` fluctuating between calls.
        let bytes = 16 * 1024 * 1024 * 1024;
        let expected_gb = (bytes as f64 * MEMORY_BUDGET_FRACTION) / BYTES_PER_GIB;
        assert!((max_ingest_ram_gb_for(bytes) - expected_gb).abs() < 1e-6);
        assert_eq!(
            memory_budget_bytes_for(bytes),
            (bytes as f64 * MEMORY_BUDGET_FRACTION) as u64
        );
        // The live defaults must still be positive and mutually consistent.
        assert!(default_max_ingest_ram_gb() > 0.0);
        assert!(default_memory_budget_bytes() > 0);
    }

    #[test]
    fn four_gib_container_derives_safe_defaults() {
        // A 4 GiB container must get a 3.2 GiB high-water mark (80% of 4 GiB),
        // not the host's, and the GiB value must round-trip through bytes.
        let four_gib = 4 * 1024 * 1024 * 1024;
        let gb = max_ingest_ram_gb_for(four_gib);
        assert!((gb - 3.2).abs() < 1e-6, "expected 3.2 GiB, got {gb}");
        assert_eq!(
            memory_budget_bytes_for(four_gib),
            (gb * BYTES_PER_GIB) as u64
        );
        // And it must be strictly below the container's own limit.
        assert!(gb * BYTES_PER_GIB < four_gib as f64);
    }

    #[test]
    fn datafusion_limit_is_independently_configurable() {
        // The DataFusion limit is its own fraction, not the ingest fraction, so
        // an operator can tune one without the other.
        assert_ne!(DATAFUSION_MEMORY_FRACTION, MEMORY_BUDGET_FRACTION);
        let bytes = 16 * 1024 * 1024 * 1024;
        let expected = (bytes as f64 * DATAFUSION_MEMORY_FRACTION) as u64;
        assert!(expected > 0);
        assert!(expected < bytes);
    }

    #[test]
    fn larger_hosts_derive_larger_defaults() {
        let small = max_ingest_ram_gb_for(4 * 1024 * 1024 * 1024);
        let large = max_ingest_ram_gb_for(128 * 1024 * 1024 * 1024);
        assert!(large > small * 30.0, "defaults must scale with the host");
    }

    #[test]
    fn min_free_disk_default_is_active() {
        assert_eq!(
            min_free_disk_bytes(),
            (DEFAULT_MIN_FREE_DISK_GB * 1024.0 * 1024.0 * 1024.0) as u64
        );
    }

    #[cfg(unix)]
    #[test]
    fn free_disk_bytes_is_reported_for_root() {
        let bytes = free_disk_bytes(std::path::Path::new("/"));
        assert!(bytes.is_some(), "root filesystem should be queryable");
        assert!(bytes.unwrap_or(0) > 0, "free space should be positive");
    }

    #[cfg(unix)]
    #[test]
    fn free_disk_bytes_walks_up_from_missing_path() {
        let missing = &std::env::temp_dir().join("bdb-does-not-exist-xyz/nested/segment.parquet");
        assert!(
            free_disk_bytes_for_new_file(missing).is_some(),
            "should resolve via the nearest existing ancestor"
        );
    }

    #[test]
    fn check_is_fail_open_when_free_space_is_unknown() {
        // A path whose filesystem cannot be queried must not refuse work.
        // `/proc/self/fd` is not a real filesystem path for statvfs on Linux.
        let unknown = std::path::Path::new("/nonexistent-root-xyz/does/not/exist");
        // Either the ancestor resolves (and has space) or it is unknown; both
        // are `Ok`.
        assert!(check_min_free_disk(unknown).is_ok());
    }

    // --------------------------------------------------------------------- //
    // Hardware profile (plans/hardware_profile_auto_scaling.md)
    // --------------------------------------------------------------------- //

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn derive_n_probe_matches_the_measured_ddr4_operating_point() {
        // 1M x 128-D f32 segment index: 200 lists, 512 B/vector, 5 ms budget,
        // DDR4-3200 (20.1 GB/s streaming) -> 16 probes (measured optimum).
        let probes = derive_n_probe(200, 1_000_000, 512, STREAM_BASELINE_GBS, 5.0, 2 * GIB);
        assert_eq!(probes, 16);
    }

    #[test]
    fn derive_n_probe_scales_with_memory_generation() {
        let ddr5_5600 = STREAM_BASELINE_GBS * 1.75;
        let probes = derive_n_probe(200, 1_000_000, 512, ddr5_5600, 5.0, 8 * GIB);
        assert_eq!(probes, 32, "faster memory should buy probes up to the cap");
    }

    #[test]
    fn derive_n_probe_respects_the_latency_budget() {
        let tight = derive_n_probe(200, 1_000_000, 512, STREAM_BASELINE_GBS, 2.0, 2 * GIB);
        let loose = derive_n_probe(200, 1_000_000, 512, STREAM_BASELINE_GBS, 5.0, 2 * GIB);
        assert!(tight < loose, "a smaller budget must probe fewer clusters");
        assert!(tight >= 2);
    }

    #[test]
    fn derive_n_probe_falls_back_to_sqrt_when_shape_is_unknown() {
        // Unknown row count -> sqrt(n_lists) rounded up to 8.
        assert_eq!(
            derive_n_probe(200, 0, 512, STREAM_BASELINE_GBS, 5.0, 2 * GIB),
            16
        );
        // Zero lists -> the conservative default.
        assert_eq!(
            derive_n_probe(0, 1_000_000, 512, STREAM_BASELINE_GBS, 5.0, 2 * GIB),
            16
        );
    }

    #[test]
    fn saturated_probes_are_capped_only_on_wide_vectors() {
        // 20k rows -> 28 lists; quantized arms saturate to 28 probes there.
        // 784/960-D rows are capped back at the sqrt heuristic (25), where the
        // extra clusters cost 5.6% graph visits and bought no recall.
        assert_eq!(cap_saturated_high_dim_probes(28, 28, 784), 25);
        assert_eq!(cap_saturated_high_dim_probes(28, 28, 960), 25);
        assert_eq!(cap_saturated_high_dim_probes(28, 28, 512), 25);
        // Low-dimensional sets keep their extra probes: they buy recall there.
        assert_eq!(cap_saturated_high_dim_probes(28, 28, 256), 28);
        assert_eq!(cap_saturated_high_dim_probes(28, 28, 128), 28);
        // A non-saturated derived value is untouched at any dimension
        // (the 1M f32 optimum is 16 probes).
        assert_eq!(cap_saturated_high_dim_probes(16, 200, 784), 16);
        assert_eq!(heuristic_n_probe(28), 25);
        assert_eq!(heuristic_n_probe(0), 16);
    }

    #[test]
    fn adaptive_max_probes_scales_with_lists_and_ignores_precision() {
        assert_eq!(adaptive_max_probes(28, 25), 25);
        assert_eq!(adaptive_max_probes(28, 28), 28);
        assert_eq!(adaptive_max_probes(200, 16), 70);
        assert_eq!(adaptive_max_probes(217, 24), 70);
        assert_eq!(adaptive_max_probes(217, 32), 70);
        assert_eq!(adaptive_max_probes(512, 16), 110);
        assert_eq!(adaptive_max_probes(1_024, 16), ADAPTIVE_MAX_PROBES_CAP);
        assert_eq!(adaptive_max_probes(65_536, 16), ADAPTIVE_MAX_PROBES_CAP);
        assert_eq!(adaptive_max_probes(0, 16), 16);
    }

    #[test]
    fn select_adaptive_probes_expands_only_within_ratio() {
        assert_eq!(select_adaptive_probes(&[], 16, 70, 1.35), 0);

        // Well-clustered query: stops right at min_probes.
        let tight = [1.0, 1.05, 1.5, 1.8, 2.1];
        assert_eq!(select_adaptive_probes(&tight, 2, 5, 1.35), 2);

        // Ambiguous query: expands past min_probes while <= 1.35 * d_min.
        let flat = [1.0, 1.05, 1.15, 1.30, 1.34, 1.40];
        assert_eq!(select_adaptive_probes(&flat, 2, 6, 1.35), 5);
        // Respects max_probes cap.
        assert_eq!(select_adaptive_probes(&flat, 2, 4, 1.35), 4);

        // Negative inner-product distances: threshold is d_min * (2 - factor).
        let neg_ip = [-1.0, -0.9, -0.8, -0.7, -0.6];
        assert_eq!(select_adaptive_probes(&neg_ip, 2, 5, 1.35), 4);

        // Zero minimum distance uses 1e-4 absolute floor.
        let zeros = [0.0, 1e-5, 5e-5, 2e-4];
        assert_eq!(select_adaptive_probes(&zeros, 1, 4, 1.35), 3);

        // Secondary segment against a tighter global base_min does not over-expand.
        let sec = [1.2, 1.3, 1.4, 1.5];
        assert_eq!(select_adaptive_probes_against(&sec, 1.0, 2, 4, 1.35), 2);
    }

    #[test]
    fn adaptive_probe_factor_scales_with_dim() {
        assert!((adaptive_probe_factor_for_dim(128) - 1.35).abs() < 1e-4);
        assert!(adaptive_probe_factor_for_dim(100) > 1.35);
        assert!(adaptive_probe_factor_for_dim(960) < 1.15);
        assert!(adaptive_probe_factor_for_dim(960) >= 1.10);
        assert_eq!(adaptive_probe_factor_for_dim(10_000), 1.10);
        assert_eq!(adaptive_probe_factor_for_dim(8), 1.50);
        assert_eq!(adaptive_probe_factor_for_dim(0), ADAPTIVE_PROBE_FACTOR);
        assert_eq!(adaptive_min_probes(8, 200), 16);
        assert_eq!(adaptive_min_probes(24, 217), 24);
        assert_eq!(adaptive_min_probes(8, 10), 10);
        assert!((spann_boundary_ratio_for_dim(128) - 1.05).abs() < 1e-4);
        assert!(spann_boundary_ratio_for_dim(100) > 1.05);
        assert_eq!(spann_boundary_ratio_for_dim(960), 1.02);
    }

    #[test]
    fn derive_n_probe_never_exceeds_the_cluster_count() {
        let probes = derive_n_probe(8, 1_000_000, 512, STREAM_BASELINE_GBS * 6.0, 50.0, 64 * GIB);
        assert!(
            probes <= 8,
            "cannot probe more clusters than exist: {probes}"
        );
        assert!(probes >= 1);
    }

    #[test]
    fn parse_pcie_gen_reads_sysfs_link_speeds() {
        assert_eq!(parse_pcie_gen("8.0 GT/s PCIe\n"), Some(3));
        assert_eq!(parse_pcie_gen("16.0 GT/s PCIe"), Some(4));
        assert_eq!(parse_pcie_gen("32.0 GT/s PCIe"), Some(5));
        assert_eq!(parse_pcie_gen("64.0 GT/s PCIe"), Some(6));
        assert_eq!(parse_pcie_gen("2.5 GT/s PCIe"), Some(1));
        assert_eq!(parse_pcie_gen("garbage"), None);
        assert_eq!(parse_pcie_gen(""), None);
    }

    #[test]
    fn storage_generation_reads_nvme_link_speed_from_a_sysfs_fixture() {
        let dir = std::env::temp_dir().join(format!("bdb-pcie-fixture-{}", std::process::id()));
        let dev = dir.join("0000:01:00.0");
        std::fs::create_dir_all(&dev).expect("create fixture");
        std::fs::write(dev.join("class"), "0x010802\n").expect("class");
        // ASPM idle current_link_speed should lose to max_link_speed.
        std::fs::write(dev.join("current_link_speed"), "2.5 GT/s PCIe\n").expect("current");
        std::fs::write(dev.join("max_link_speed"), "16.0 GT/s PCIe\n").expect("max");
        assert_eq!(storage_generation_in(&dir), 4);
        // A non-NVMe device with the same speed must be ignored.
        std::fs::write(dev.join("class"), "0x030000\n").expect("class");
        assert_eq!(storage_generation_in(&dir), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_classes_resolve_by_name() {
        assert_eq!(
            stream_gbs_for_profile_name("ddr5-5600-2ch"),
            Some(STREAM_BASELINE_GBS * 1.75)
        );
        assert_eq!(
            stream_gbs_for_profile_name("DDR5-5600-2CH"),
            Some(STREAM_BASELINE_GBS * 1.75),
            "class names are case-insensitive"
        );
        assert_eq!(stream_gbs_for_profile_name("nonsense"), None);
    }

    #[test]
    fn topology_is_sane_on_this_host() {
        // Portable contract: works on Linux, macOS and Windows without a model
        // table; physical cores never exceed the logical CPUs this process sees.
        let t = cpu_topology();
        assert!(t.logical >= 1);
        assert!(t.physical >= 1 && t.physical <= t.logical);
        assert!(t.sockets >= 1);
        assert!(t.numa_nodes >= 1);
    }

    #[test]
    fn stream_probe_measures_a_plausible_bandwidth() {
        let gbs = measure_stream_gbs().expect("stream probe should succeed");
        // Wide band: an unoptimized (debug) build measures far lower than a
        // release build, and the probe must still return a usable number.
        assert!(
            (0.5..=2000.0).contains(&gbs),
            "implausible bandwidth: {gbs}"
        );
    }

    #[test]
    fn calibration_cache_round_trips_and_rejects_a_different_machine() {
        let dir = std::env::temp_dir().join(format!("bdb-hwcal-{}", std::process::id()));
        let path = dir.join("hwcal");
        write_calibration_cache_at(&path, "key-a", 42.5);
        assert_eq!(read_calibration_cache_at(&path, "key-a"), Some(42.5));
        assert_eq!(read_calibration_cache_at(&path, "key-b"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn derived_probes_shrink_with_segment_fanout() {
        // A 10-segment table searches 10 chunk indexes per query, so each chunk
        // gets a tenth of the latency budget: the derived probe count must fall
        // (this is the fix for 10 chunks x 32 probes at 1M rows).
        let single = derived_probes_for_index(63, 100_000, "hnsw_f32", 128, 1);
        let sharded = derived_probes_for_index(63, 100_000, "hnsw_f32", 128, 10);
        assert!(sharded <= single, "{sharded} should not exceed {single}");
        assert!(sharded >= 2);
    }

    #[test]
    fn cache_defaults_scale_with_memory_and_clamp() {
        assert_eq!(default_cache_gb_for(16 * GIB), 1);
        assert_eq!(default_cache_gb_for(128 * GIB), 8);
        assert_eq!(default_cache_gb_for(1024 * GIB), 16);
        assert_eq!(default_cache_gb_for(2 * GIB), 1, "never zero");
        assert_eq!(default_block_cache_gb_for(16 * GIB), 1);
        assert_eq!(default_block_cache_gb_for(128 * GIB), 8);
        assert_eq!(default_block_cache_gb_for(1024 * GIB), 32);
    }

    #[test]
    fn default_ef_search_scales_and_never_below_k() {
        assert_eq!(default_ef_search(10, false), 40);
        assert_eq!(default_ef_search(10, true), 100);
        assert_eq!(default_ef_search(100, false), 256);
        assert_eq!(default_ef_search(500, false), 500);
    }

    #[test]
    fn strictest_ancestor_limit_walks_parent_cgroups() {
        let dir = std::env::temp_dir().join(format!("bdb-cg-fixture-{}", std::process::id()));
        let parent = dir.join("user.slice");
        let leaf = parent.join("app.scope");
        std::fs::create_dir_all(&leaf).expect("create cgroup fixture");
        std::fs::write(dir.join("memory.max"), "max\n").expect("root");
        std::fs::write(parent.join("memory.max"), "8589934592\n").expect("parent");
        std::fs::write(leaf.join("memory.max"), "max\n").expect("leaf");
        assert_eq!(
            strictest_ancestor_limit(dir.to_str().unwrap(), "/user.slice/app.scope", "memory.max"),
            Some(8 * GIB)
        );
        // Tighter leaf overrides looser parent.
        std::fs::write(leaf.join("memory.max"), "2147483648\n").expect("leaf2");
        assert_eq!(
            strictest_ancestor_limit(dir.to_str().unwrap(), "/user.slice/app.scope", "memory.max"),
            Some(2 * GIB)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn calibration_machine_key_is_stable_across_calls() {
        let k1 = calibration_machine_key();
        let k2 = calibration_machine_key();
        assert_eq!(k1, k2);
        // 6 fields: arch|os|physical|sockets|numa|total_mem (no storage_gen).
        assert_eq!(k1.split('|').count(), 6);
    }

    #[test]
    fn vector_bytes_follow_the_stored_algorithm() {
        assert_eq!(vector_bytes_for_algorithm("hnsw_f32", 128), 512);
        assert_eq!(vector_bytes_for_algorithm("hnsw_turboquant8", 128), 128);
        assert_eq!(vector_bytes_for_algorithm("hnsw_sq8", 128), 128);
        assert_eq!(vector_bytes_for_algorithm("hnsw_tq4", 128), 64);
        assert_eq!(
            vector_bytes_for_algorithm("hnsw_tq4", 127),
            64,
            "odd dim rounds up"
        );
    }
}
