// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Models, runs, and checks that the dense-matrix tests of the three kernels
//! share: `tests/dense_kernels.rs`, `tests/sa_dense.rs`,
//! `tests/gibbs_dense.rs`, and `tests/msa_dense.rs`.

use std::path::{Path, PathBuf};

use quip_solver_core::quip_protocol::scoring::energy_milli;
use quip_solver_core::SampleParams;
use quip_solver_metal::capacity::Storage;
use quip_solver_metal::metal_device::MetalDevice;
use quip_solver_metal::model_file::read_model;
use quip_solver_metal::sampler::{sample_ising_tuned, Kernel, TunedRun, Tuning};
use quip_solver_metal::{IsingGraph, SamplerResult};

/// Coefficient precisions of the dense matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Precision {
    /// Couplings and fields in {-1, 0, 1}: an `int8_t` matrix on SA and
    /// Gibbs, a bit matrix on the multi-spin kernel.
    Binary,
    /// Whole units: an `int8_t` matrix on SA and Gibbs. SA needs a local
    /// field that fits `int8_t`.
    Whole,
    /// Milli coefficients that fit `int8_t` after division by their gcd: an
    /// `int8_t` matrix times one integer scale.
    Int8,
    /// Milli coefficients with gcd 1: an `int` matrix.
    Int32,
    /// Coefficients off the milli grid: a `float` matrix.
    Float32,
}

/// The precisions that a 64-node complete model reaches on every kernel. Its
/// local field is past the 63 units an `int8_t` delta holds, so on SA
/// `Binary` and `Int8` take the scaled `int8_t` matrix with `int` deltas.
pub(crate) const PRECISIONS: [Precision; 4] = [
    Precision::Binary,
    Precision::Int8,
    Precision::Int32,
    Precision::Float32,
];

/// Every matrix build of SA and Gibbs.
pub(crate) const ALL_PRECISIONS: [Precision; 5] = [
    Precision::Binary,
    Precision::Whole,
    Precision::Int8,
    Precision::Int32,
    Precision::Float32,
];

/// Coupling magnitudes and field magnitudes of `precision`, picked by `k`.
pub(crate) fn magnitude(precision: Precision, k: usize, field: bool) -> f64 {
    let (couplings, fields): (&[f64], &[f64]) = match precision {
        Precision::Binary => (&[1.0], &[1.0, 0.0]),
        Precision::Whole => (&[2.0, 1.0, 3.0], &[1.0, 0.0, 2.0]),
        Precision::Int8 => (&[0.5, 1.0, 1.5], &[0.5, 0.0, 1.0]),
        Precision::Int32 => (&[1.3, 0.127, 2.0], &[0.5, 0.0, 0.75]),
        Precision::Float32 => (&[1.300_65, 0.127_063_5, 2.001], &[0.500_25, 0.0, 0.750_375]),
    };
    let values = if field { fields } else { couplings };
    values[k % values.len()]
}

/// Signed coefficients of `precision`, picked by `k`.
pub(crate) fn signed(precision: Precision, k: usize, field: bool) -> f64 {
    let value = magnitude(precision, k / 2, field);
    if k.is_multiple_of(2) {
        value
    } else {
        -value
    }
}

/// A complete model on `n` nodes whose ground state is `planted`: every
/// coupling is `-|w| s_u s_v` and every field `-|a| s_i`, so `planted`
/// satisfies every term, and a nonzero field breaks the global flip.
pub(crate) fn planted_complete(n: usize, precision: Precision) -> (IsingGraph, Vec<i8>) {
    let planted: Vec<i8> = (0..n)
        .map(|i| if (i * 7 + i / 3) % 5 < 2 { -1 } else { 1 })
        .collect();
    let mut edges = Vec::new();
    let mut j = Vec::new();
    for u in 0..n {
        for v in u + 1..n {
            edges.push((u, v));
            let w = magnitude(precision, u * 13 + v * 5, false);
            j.push(-w * f64::from(planted[u]) * f64::from(planted[v]));
        }
    }
    let h = (0..n)
        .map(|i| -magnitude(precision, i, true) * f64::from(planted[i]))
        .collect();
    (IsingGraph::new(h, j, edges), planted)
}

/// Circulant graph: node i links to i+1 ..= i+degree/2 (mod n), so every
/// node has `degree` neighbours when n > degree.
pub(crate) fn circulant(n: usize, degree: usize, precision: Precision) -> IsingGraph {
    let mut edges = Vec::new();
    let mut j = Vec::new();
    for i in 0..n {
        for d in 1..=degree / 2 {
            edges.push((i, (i + d) % n));
            j.push(signed(precision, i * 7 + d, false));
        }
    }
    let h = (0..n).map(|i| signed(precision, i, true)).collect();
    IsingGraph::new(h, j, edges)
}

/// A complete graph on `n` nodes with every coupling `j`.
pub(crate) fn complete(n: usize, j: f64) -> IsingGraph {
    let edges: Vec<(usize, usize)> = (0..n)
        .flat_map(|u| ((u + 1)..n).map(move |v| (u, v)))
        .collect();
    IsingGraph::new(vec![0.0; n], vec![j; edges.len()], edges)
}

/// `graph` plus one more coupler.
pub(crate) fn with_edge(graph: &IsingGraph, edge: (usize, usize)) -> IsingGraph {
    let mut edges = graph.edges.to_vec();
    edges.push(edge);
    let mut j = graph.j.to_vec();
    j.push(1.0);
    IsingGraph::new(graph.h.to_vec(), j, edges)
}

pub(crate) fn params(
    reads: usize,
    sweeps: usize,
    sweeps_per_beta: usize,
    seed: u64,
) -> SampleParams {
    SampleParams {
        num_reads: reads,
        num_sweeps: sweeps,
        sweeps_per_beta,
        seed,
        ..SampleParams::default()
    }
}

/// Run `kernel` on `graph` and require samples.
pub(crate) fn run_on(
    kernel: Kernel,
    dev: &MetalDevice,
    graph: &IsingGraph,
    p: &SampleParams,
    tuning: Tuning,
) -> TunedRun {
    sample_ising_tuned(dev, graph, p, kernel, tuning)
        .unwrap_or_else(|err| panic!("{kernel:?} samples: {err:?}"))
}

pub(crate) fn dense(tuning: Tuning) -> Tuning {
    Tuning {
        force_dense: true,
        ..tuning
    }
}

pub(crate) fn spins(reads: &[SamplerResult]) -> Vec<Vec<i8>> {
    reads.iter().map(|r| r.spins.clone()).collect()
}

/// A planning rate so high that the anneal is one command buffer.
pub(crate) const ONE_CHUNK: f64 = 1e18;

/// The best read of `graph` reaches `planted`, whose energy is the ground
/// energy, and every read's energy is its host score.
pub(crate) fn assert_ground_state(out: &TunedRun, graph: &IsingGraph, planted: &[i8], label: &str) {
    let ground = energy_milli(planted, &graph.h, &graph.j, &graph.edges);
    for read in &out.reads {
        assert_eq!(
            read.energy_milli,
            energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges),
            "{label}"
        );
    }
    let best = out.reads.iter().min_by_key(|r| r.energy_milli).unwrap();
    assert_eq!(best.energy_milli, ground, "{label}");
    assert_eq!(best.spins, planted, "{label}");
}

fn portfolio_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/portfolio")
}

/// The proven ground energies, offset included, of every fixture in
/// file-name order.
fn proven_ground_states() -> Vec<(String, f64)> {
    let manifest = std::fs::read_to_string(portfolio_dir().join("ground_states.json")).unwrap();
    let records: Vec<serde_json::Value> = serde_json::from_str(&manifest).unwrap();
    let mut proven: Vec<(String, f64)> = records
        .iter()
        .filter(|r| r["status"] == "optimal" && r["gap"].as_f64() == Some(0.0))
        .map(|r| {
            (
                r["file"].as_str().unwrap().to_owned(),
                r["energy"].as_f64().unwrap(),
            )
        })
        .collect();
    proven.sort_by(|a, b| a.0.cmp(&b.0));
    proven
}

/// `E(s) = sum_i h_i s_i + sum_k J_k s_u s_v` in `f64`, without an offset.
fn real_energy(spins: &[i8], graph: &IsingGraph) -> f64 {
    let fields: f64 = graph
        .h
        .iter()
        .zip(spins)
        .map(|(&h, &s)| h * f64::from(s))
        .sum();
    let couplings: f64 = graph
        .j
        .iter()
        .zip(graph.edges.iter())
        .map(|(&j, &(u, v))| j * f64::from(spins[u]) * f64::from(spins[v]))
        .sum();
    fields + couplings
}

/// The fixtures of the default run: the first six of the proven list.
pub(crate) const DEFAULT_FIXTURES: std::ops::Range<usize> = 0..6;

/// Port of CUDA `933088c`: each fixture in `range` of the proven list, forced
/// dense on `kernel`, reaches its proven ground energy with 128 reads of
/// 8,192 sweeps in 64 beta steps at seed 42. The proven list must hold at
/// least the six fixtures of the default run.
pub(crate) fn portfolio_fixtures_run_dense(kernel: Kernel, range: std::ops::Range<usize>) {
    let dev = MetalDevice::open(0).unwrap();
    let p = params(128, 8_192, 128, 42);
    let proven = proven_ground_states();
    // Fewer proven records would shrink the default run, and an empty list
    // would pass it without a device run.
    assert!(
        proven.len() >= DEFAULT_FIXTURES.end,
        "{} proven fixtures, fewer than the {} of the default run",
        proven.len(),
        DEFAULT_FIXTURES.end
    );
    let end = range.end.min(proven.len());
    let mut failures = Vec::new();
    for (file, ground) in &proven[range.start..end] {
        let model = read_model(&portfolio_dir().join(file)).unwrap();
        let out = run_on(kernel, &dev, &model.graph, &p, dense(Tuning::default()));
        assert_eq!(out.storage, Storage::Dense, "{kernel:?} {file}");
        assert_eq!(out.reads.len(), 128, "{kernel:?} {file}");
        let best = out
            .reads
            .iter()
            .map(|r| real_energy(&r.spins, &model.graph) + model.offset)
            .fold(f64::INFINITY, f64::min);
        let tolerance = 1e-6 * ground.abs().max(1.0);
        if (best - ground).abs() > tolerance {
            failures.push(format!(
                "{kernel:?} {file}: best {best} against proven {ground}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
