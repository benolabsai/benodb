// Copyright (c) 2026 Richard Albright and BenoDB Contributors.

//! CPU-oracle differential parity across compute backends.
//!
//! The CPU implementation is the single correctness oracle: every hardware
//! backend must reproduce its distances (and therefore its rankings) within a
//! tight numerical tolerance. GPU cases are skipped when the backend is not
//! compiled/available, so the suite is meaningful on CPU-only CI and strict on
//! GPU runners.

use anyhow::Result;
use benodb::core::index::benoquant::BenoQuantEncoder;
use benodb::core::index::distance;
use benodb::core::index::gpu::{
    compute_batch_distance, compute_kmeans, context_from_device_str, set_thread_gpu_context,
};
use benodb::core::index::pq::{PqConfig, PqEncoder};
use benodb::core::index::sq::SqEncoder;
use benodb::core::index::Quantizer;
use benodb::core::index::VectorMetric;

fn dataset(n_queries: usize, n_vectors: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut queries = Vec::with_capacity(n_queries * dim);
    let mut vectors = Vec::with_capacity(n_vectors * dim);
    for q in 0..n_queries {
        for d in 0..dim {
            queries.push((((q * 37 + d * 11 + 3) % 97) as f32) / 97.0 - 0.5);
        }
    }
    for v in 0..n_vectors {
        for d in 0..dim {
            vectors.push((((v * 53 + d * 7 + 5) % 89) as f32) / 89.0 - 0.5);
        }
    }
    (queries, vectors)
}

/// Scalar reference implementation: one pair at a time.
fn cpu_oracle(queries: &[f32], vectors: &[f32], dim: usize, metric: VectorMetric) -> Vec<f32> {
    let n_q = queries.len() / dim;
    let n_v = vectors.len() / dim;
    let mut out = Vec::with_capacity(n_q * n_v);
    for q in 0..n_q {
        let qv = &queries[q * dim..(q + 1) * dim];
        for v in 0..n_v {
            let vv = &vectors[v * dim..(v + 1) * dim];
            out.push(match metric {
                VectorMetric::L2 => distance::l2_distance(qv, vv),
                VectorMetric::Cosine => distance::cosine_distance(qv, vv),
                // Batched paths report inner product as a distance (negated).
                VectorMetric::InnerProduct => -distance::dot_product(qv, vv),
                VectorMetric::L1 => distance::l1_distance(qv, vv),
                VectorMetric::Hamming => distance::hamming_distance(qv, vv),
                VectorMetric::Jaccard => distance::jaccard_distance(qv, vv),
            });
        }
    }
    out
}

fn assert_close(actual: &[f32], expected: &[f32], metric: VectorMetric, backend: &str) {
    assert_eq!(actual.len(), expected.len(), "{backend}: length mismatch");
    let tol = match metric {
        // Absolute tolerance: distances here are O(1) for the synthetic data.
        VectorMetric::L2 | VectorMetric::L1 => 1e-4,
        VectorMetric::Cosine | VectorMetric::InnerProduct => 2e-4,
        _ => 1e-3,
    };
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{backend} {metric:?} mismatch at {i}: {a} vs {e} (tol {tol})"
        );
    }
}

#[test]
fn cpu_batch_matches_scalar_oracle() -> Result<()> {
    set_thread_gpu_context(Some(context_from_device_str("cpu")));
    let dim = 24;
    let (queries, vectors) = dataset(5, 40, dim);
    for metric in [
        VectorMetric::L2,
        VectorMetric::Cosine,
        VectorMetric::InnerProduct,
        VectorMetric::L1,
    ] {
        let batched = compute_batch_distance(&queries, &vectors, dim, metric)?;
        let oracle = cpu_oracle(&queries, &vectors, dim, metric);
        assert_close(&batched, &oracle, metric, "cpu");
    }
    Ok(())
}

#[test]
fn every_available_backend_matches_cpu_oracle() -> Result<()> {
    let dim = 16;
    let (queries, vectors) = dataset(3, 32, dim);
    let metrics = [
        VectorMetric::L2,
        VectorMetric::Cosine,
        VectorMetric::InnerProduct,
        VectorMetric::L1,
    ];

    let mut exercised = Vec::new();
    for device in ["cpu", "cuda:0", "mps", "intel", "rocm"] {
        let ctx = context_from_device_str(device);
        if !ctx.is_available() {
            continue;
        }
        set_thread_gpu_context(Some(ctx.clone()));
        for metric in metrics {
            let batched = compute_batch_distance(&queries, &vectors, dim, metric)?;
            let oracle = cpu_oracle(&queries, &vectors, dim, metric);
            assert_close(&batched, &oracle, metric, ctx.backend_name());
        }
        exercised.push(ctx.backend_name().to_string());
    }
    set_thread_gpu_context(None);

    assert!(
        !exercised.is_empty(),
        "the CPU oracle backend must always be exercisable"
    );
    Ok(())
}

/// Binary (0/1) dataset for Hamming and Jaccard, which are only meaningful on
/// binary vectors.
fn binary_dataset(n_queries: usize, n_vectors: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut queries = Vec::with_capacity(n_queries * dim);
    let mut vectors = Vec::with_capacity(n_vectors * dim);
    for q in 0..n_queries {
        for d in 0..dim {
            queries.push(if (q * 7 + d * 3) % 5 < 2 { 1.0 } else { 0.0 });
        }
    }
    for v in 0..n_vectors {
        for d in 0..dim {
            vectors.push(if (v * 5 + d * 11) % 7 < 3 { 1.0 } else { 0.0 });
        }
    }
    (queries, vectors)
}

#[test]
fn binary_metrics_match_cpu_oracle_on_every_backend() -> Result<()> {
    let dim = 32;
    let (queries, vectors) = binary_dataset(4, 48, dim);

    let mut exercised = Vec::new();
    for device in ["cpu", "cuda:0", "mps", "intel", "rocm"] {
        let ctx = context_from_device_str(device);
        if !ctx.is_available() {
            continue;
        }
        set_thread_gpu_context(Some(ctx.clone()));
        for metric in [VectorMetric::Hamming, VectorMetric::Jaccard] {
            let batched = compute_batch_distance(&queries, &vectors, dim, metric)?;
            let oracle = cpu_oracle(&queries, &vectors, dim, metric);
            assert_close(&batched, &oracle, metric, ctx.backend_name());
        }
        exercised.push(ctx.backend_name().to_string());
    }
    set_thread_gpu_context(None);

    assert!(!exercised.is_empty(), "CPU backend must be exercisable");
    Ok(())
}

#[test]
fn kmeans_assignments_match_scalar_oracle() -> Result<()> {
    set_thread_gpu_context(Some(context_from_device_str("cpu")));
    let dim = 8;
    let k = 4;
    let n = 64;
    let (_, vectors) = dataset(1, n, dim);

    // Deterministic, well-separated initial centroids taken from the data.
    let mut initial = Vec::with_capacity(k * dim);
    for c in 0..k {
        let idx = c * (n / k);
        initial.extend_from_slice(&vectors[idx * dim..(idx + 1) * dim]);
    }

    let (centroids, assignments) = compute_kmeans(&vectors, &initial, dim, k, 25)?;
    set_thread_gpu_context(None);

    assert_eq!(centroids.len(), k * dim, "centroid count");
    assert_eq!(assignments.len(), n, "assignment count");

    for (i, &assigned) in assignments.iter().enumerate() {
        let v = &vectors[i * dim..(i + 1) * dim];
        let (best, best_d) = (0..k).fold((0usize, f32::INFINITY), |(bi, bd), c| {
            let d = distance::l2_distance(v, &centroids[c * dim..(c + 1) * dim]);
            if d < bd {
                (c, d)
            } else {
                (bi, bd)
            }
        });
        let a = assigned as usize;
        let assigned_d = distance::l2_distance(v, &centroids[a * dim..(a + 1) * dim]);
        assert!(
            (assigned_d - best_d).abs() <= 1e-4,
            "vector {i}: assigned cluster {assigned} (d={assigned_d}) is not the \
             nearest centroid {best} (d={best_d})"
        );
    }
    Ok(())
}

/// Well-separated vectors: each has a single 1.0 in a distinct dimension, so a
/// quantizer that preserves ordering must return a vector's own code first when
/// queried with that vector.
fn separated_vectors(n: usize, dim: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|i| {
            (0..dim)
                .map(|d| {
                    if d == i % dim {
                        1.0
                    } else {
                        0.01 * (((i * 7 + d * 3) % 5) as f32)
                    }
                })
                .collect()
        })
        .collect()
}

#[test]
fn pq_lut_distance_matches_scalar_adc_oracle() -> Result<()> {
    let dim = 32;
    let vectors = separated_vectors(16, dim);
    let pq = PqEncoder::train(&vectors, PqConfig { m: 8, k: 16, dim })?;
    let query: Vec<f32> = (0..dim)
        .map(|d| ((d * 13) % 29) as f32 / 29.0 - 0.5)
        .collect();

    let prepared = pq.prepare_query(&query, VectorMetric::L2);
    for (i, v) in vectors.iter().enumerate() {
        let code = pq.encode(v);
        // `distance_adc` walks the codebooks directly; `PreparedPqQuery` uses a
        // precomputed lookup table. The two implementations must agree.
        let scalar = pq.distance_adc(&query, &code);
        let lut = prepared.distance(&code);
        let tol = 1e-3 * (1.0 + scalar.abs());
        assert!(
            (lut - scalar).abs() <= tol,
            "PQ code {i}: LUT distance {lut} vs scalar ADC {scalar} (tol {tol})"
        );
    }
    Ok(())
}

#[test]
fn quantizers_rank_their_own_vector_first() -> Result<()> {
    let dim = 32;
    let vectors = separated_vectors(16, dim);
    let sq = SqEncoder::train(&vectors, 8, VectorMetric::L2)?;
    let bq = BenoQuantEncoder::train(&vectors, 8, VectorMetric::L2)?;
    let pq = PqEncoder::train(&vectors, PqConfig { m: 8, k: 16, dim })?;

    for target in [0usize, 5, 11, 15] {
        let query = &vectors[target];
        let sq_prepared = sq.prepare_query(query, VectorMetric::L2);
        let bq_prepared = bq.prepare_query(query, VectorMetric::L2);
        let pq_prepared = pq.prepare_query(query, VectorMetric::L2);

        let sq_dist: Vec<f32> = vectors
            .iter()
            .map(|v| sq_prepared.distance(&sq.encode(v)))
            .collect();
        let bq_dist: Vec<f32> = vectors
            .iter()
            .map(|v| bq_prepared.distance(&bq.encode(v)))
            .collect();
        let pq_dist: Vec<f32> = vectors
            .iter()
            .map(|v| pq_prepared.distance(&pq.encode(v)))
            .collect();

        for (name, dist) in [("sq", &sq_dist), ("benoquant", &bq_dist), ("pq", &pq_dist)] {
            let (argmin, _) =
                dist.iter()
                    .enumerate()
                    .fold((0usize, f32::INFINITY), |(bi, bd), (i, &d)| {
                        if d < bd {
                            (i, d)
                        } else {
                            (bi, bd)
                        }
                    });
            assert_eq!(
                argmin, target,
                "{name}: query {target} did not return its own code first"
            );
        }
    }
    Ok(())
}
