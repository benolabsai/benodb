// Copyright (c) 2026 Richard Albright and BenoDB Contributors.
// Licensed under MIT OR Apache-2.0.

//! Kernel-source drift guard.
//!
//! The CUDA backend compiles each `.cu` file at runtime through NVRTC and then
//! asks `load_ptx` for a specific list of entry points. If the Rust side
//! requests a kernel that the CUDA source does not define, `load_ptx` fails
//! and the backend silently falls back to the CPU path: queries still return
//! answers, just not from the GPU.
//!
//! That is exactly what happened with `batch_l1_distance_kernel` — the backend
//! asked for it while `batch_distance.cu` only defined the L2, cosine and
//! inner-product kernels. This test cross-checks the entry points named in
//! `src/backend/cuda.rs` against the symbols actually defined in
//! `src/kernels/cuda/*.cu`, so the mismatch fails `cargo test` instead of
//! degrading silently at runtime.
//!
//! It is a top-level integration test rather than a `#[cfg(test)] mod` inside
//! `backend::cuda` on purpose: that module is gated behind `feature = "cuda"`,
//! so a test living there would never compile under the default feature set.

const CUDA_BACKEND_SRC: &str = include_str!("../src/backend/cuda.rs");

/// Every `.cu` file the backend includes. Keep this in sync with the
/// `CUDA_SRC_*` constants in `src/backend/cuda.rs`.
const KERNEL_SOURCES: &[&str] = &[
    include_str!("../src/kernels/cuda/l2_distance.cu"),
    include_str!("../src/kernels/cuda/cosine_distance.cu"),
    include_str!("../src/kernels/cuda/inner_product.cu"),
    include_str!("../src/kernels/cuda/l1_distance.cu"),
    include_str!("../src/kernels/cuda/hamming_distance.cu"),
    include_str!("../src/kernels/cuda/jaccard_distance.cu"),
    include_str!("../src/kernels/cuda/hamming_packed.cu"),
    include_str!("../src/kernels/cuda/jaccard_packed.cu"),
    include_str!("../src/kernels/cuda/kmeans_assignment.cu"),
    include_str!("../src/kernels/cuda/batch_distance.cu"),
];

/// Collect every `__global__` entry point defined across all CUDA sources.
fn defined_kernels() -> Vec<String> {
    let mut defined = Vec::new();
    for source in KERNEL_SOURCES {
        for line in source.lines() {
            let Some(idx) = line.find("__global__") else {
                continue;
            };
            let rest = &line[idx + "__global__".len()..];
            let Some(void_idx) = rest.find("void ") else {
                continue;
            };
            let tail = &rest[void_idx + "void ".len()..];
            let name: String = tail
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                defined.push(name);
            }
        }
    }
    defined
}

/// Collect every kernel name the backend passes to `load_ptx` / matches on.
///
/// Entry points are the double-quoted string literals in `cuda.rs` that end in
/// `_kernel` (module names like `"batch_distance"` do not), plus the
/// `kmeans_assignment` entry point which predates the `_kernel` suffix.
fn requested_kernels() -> Vec<String> {
    let mut requested = Vec::new();
    let mut chars = CUDA_BACKEND_SRC.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '"' {
            continue;
        }
        let mut literal = String::new();
        while let Some(&next) = chars.peek() {
            chars.next();
            if next == '"' {
                break;
            }
            if next == '\\' {
                chars.next();
                continue;
            }
            literal.push(next);
        }
        let is_kernel = literal.ends_with("_kernel") || literal == "kmeans_assignment";
        // Skip anything that is obviously prose rather than an identifier.
        let looks_like_ident = literal
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_');
        if is_kernel && looks_like_ident {
            requested.push(literal);
        }
    }
    requested
}

#[test]
fn every_requested_kernel_is_defined_in_cuda_source() {
    let defined = defined_kernels();
    let requested = requested_kernels();

    assert!(
        !requested.is_empty(),
        "no kernel entry points found in src/backend/cuda.rs — extraction is broken"
    );

    let missing: Vec<_> = requested
        .iter()
        .filter(|name| !defined.contains(name))
        .collect();

    assert!(
        missing.is_empty(),
        "backend requests kernels that no .cu file defines: {missing:?}\n\
         defined: {defined:?}"
    );
}

#[test]
fn batch_distance_source_defines_all_four_metrics() {
    let source = include_str!("../src/kernels/cuda/batch_distance.cu");
    for kernel in [
        "batch_l2_distance_kernel",
        "batch_cosine_distance_kernel",
        "batch_inner_product_kernel",
        "batch_l1_distance_kernel",
    ] {
        assert!(
            source.contains(&format!("void {kernel}")),
            "batch_distance.cu does not define {kernel}"
        );
    }
}

#[test]
fn every_metric_maps_to_a_defined_kernel() {
    // The `Metric` match arms in `cuda.rs` are the single-vector path; each one
    // must resolve to a real entry point. The inner-product kernel predates the
    // `*_distance_kernel` naming convention, hence the explicit table.
    for (metric, kernel) in [
        ("l2", "l2_distance_kernel"),
        ("cosine", "cosine_distance_kernel"),
        ("inner_product", "inner_product_kernel"),
        ("l1", "l1_distance_kernel"),
        ("hamming", "hamming_distance_kernel"),
        ("jaccard", "jaccard_distance_kernel"),
    ] {
        assert!(
            CUDA_BACKEND_SRC.contains(&format!("\"{kernel}\"")),
            "cuda.rs has no single-vector kernel mapping for Metric::{metric} ({kernel})"
        );
    }
}
