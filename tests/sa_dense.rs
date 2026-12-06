// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The dense-matrix SA kernel (`kernels/sa_dense.metal`): each flip reads one
//! row of an `N * N` coupling matrix instead of a CSR row. It keeps the
//! seed, the RNG stream, the spin order, and the arithmetic of the sparse
//! kernel, so a model that both paths hold returns the same reads on each.
//!
//! ```sh
//! cargo test --release --test sa_dense
//! cargo test --release --features measurements --test sa_dense -- --ignored --nocapture
//! ```

use std::io::{self, Write};

use quip_solver_core::SampleParams;
use quip_solver_metal::capacity::Storage;
use quip_solver_metal::metal_device::MetalDevice;
#[cfg(feature = "measurements")]
use quip_solver_metal::sampler::{sample_ising_tuned, SampleError};
use quip_solver_metal::sampler::{Kernel, TunedRun, Tuning};
use quip_solver_metal::IsingGraph;

#[path = "support/dense.rs"]
#[expect(
    dead_code,
    reason = "the shared dense helpers serve four targets; each uses a subset"
)]
mod dense;

use dense::*;

fn run(dev: &MetalDevice, graph: &IsingGraph, p: &SampleParams, tuning: Tuning) -> TunedRun {
    run_on(Kernel::Sa, dev, graph, p, tuning)
}

/// A unit model and a whole-unit model run on the `int8_t` matrix with
/// `int8_t` deltas, which needs a local field under 63 units. A complete model
/// of 64 nodes passes that, so these run on 20-node complete models.
#[test]
fn a_narrow_complete_model_reaches_its_ground_state() {
    let dev = MetalDevice::open(0).unwrap();
    let p = params(64, 512, 8, 5);
    for precision in [Precision::Binary, Precision::Whole] {
        let (graph, planted) = planted_complete(20, precision);
        let out = run(&dev, &graph, &p, dense(Tuning::default()));
        assert_eq!(out.storage, Storage::Dense, "{precision:?}");
        assert_ground_state(&out, &graph, &planted, &format!("{precision:?}"));
    }
}

/// A complete Int32 model at the old whole-sweep cap runs dense at 256
/// reads, with every chunk below the 500 ms ceiling. One more node is
/// admitted as node blocks.
#[test]
#[ignore = "host scoring of 256 reads over millions of couplers: run with --release --ignored"]
fn the_largest_admitted_dense_sweep_runs() {
    let dev = MetalDevice::open(0).unwrap();
    let (graph, _) = planted_complete(LIMIT_NODES, Precision::Int32);
    let p = params(MAX_READS, 2, 1, 5);
    let out = run(&dev, &graph, &p, Tuning::default());
    assert_eq!(out.storage, Storage::Dense);
    assert_eq!(out.reads.len(), MAX_READS);
    writeln!(
        io::stdout().lock(),
        "{LIMIT_NODES} nodes: {} chunks, longest {:.1} ms",
        out.plan.len(),
        out.max_chunk_us as f64 / 1e3
    )
    .unwrap();
    assert!(out.max_chunk_us < 500_000, "{} us", out.max_chunk_us);
}

#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "the fixtures after the first six take minutes: run with --features long-tests"
)]
fn every_later_portfolio_fixture_runs_dense() {
    portfolio_fixtures_run_dense(Kernel::Sa, 6..usize::MAX);
}

/// Reads one dispatch runs at most: the batch path's read cap.
const MAX_READS: usize = 256;

/// The nodes of the largest complete model whose one sweep the admission
/// accepts at the planning rate in `docs/perf/2026-11-12-sa-dense.md`.
const LIMIT_NODES: usize = 1_414;

/// GPU time of the dense kernel on complete models, for the planning rate in
/// `docs/perf/2026-11-12-sa-dense.md`. Each shape runs 256 reads with the
/// production chunk plan and reports the measured column rate of one SIMD
/// group and the longest chunk. The large shapes run a few sweeps (split into
/// node-block parts when a sweep exceeds the chunk budget) up to the old
/// whole-sweep cap.
#[cfg(feature = "measurements")]
#[test]
#[ignore = "minutes of device time: run with --release --ignored --nocapture"]
fn dense_rates() {
    let dev = MetalDevice::open(0).unwrap();
    let shapes = [
        (64, 1 << 20),
        (256, 1 << 20),
        (1_024, 1 << 20),
        (LIMIT_NODES, 1 << 17),
    ];
    for precision in PRECISIONS {
        for (nodes, budget) in shapes {
            let (graph, _) = planted_complete(nodes, precision);
            let sweeps = (budget / nodes).max(4);
            let p = params(MAX_READS, sweeps, (sweeps / 64).max(1), 9);
            let out = run(&dev, &graph, &p, Tuning::default());
            assert_eq!(out.storage, Storage::Dense);
            assert_eq!(out.reads.len(), MAX_READS, "{precision:?} {nodes}");
            // One column walk per node and sweep, at the worst case of every
            // spin flipping.
            let columns = (nodes * sweeps) as f64 * nodes as f64;
            let gpu = out.gpu_time_us.max(1) as f64;
            writeln!(
                io::stdout().lock(),
                "{{\"precision\":\"{precision:?}\",\"nodes\":{nodes},\"sweeps\":{sweeps},\"gpu_ms\":{:.1},\"mcolumns_per_s\":{:.1},\"max_chunk_ms\":{:.1},\"chunks\":{}}}",
                gpu / 1e3,
                columns / gpu,
                out.max_chunk_us as f64 / 1e3,
                out.plan.len()
            )
            .unwrap();
        }
    }
}

/// GPU time of the sparse SA build on the complete models of `dense_rates`,
/// for the comparison in `docs/perf/2026-11-12-sa-dense.md`. The sparse
/// build keeps the CSR of every model, so the rate counts the same `n * n`
/// columns per sweep as the dense rate. A complete model of 2,500 nodes is
/// past the one-sweep limit of the CSR local build (1,476 nodes), so the
/// admission refuses it.
#[cfg(feature = "measurements")]
#[test]
#[ignore = "minutes of device time: run with --release --ignored --nocapture"]
fn sparse_rates() {
    let dev = MetalDevice::open(0).unwrap();
    let sparse = Tuning {
        force_sparse: true,
        ..Tuning::default()
    };
    for precision in [Precision::Int8, Precision::Int32] {
        let (past, _) = planted_complete(2_500, precision);
        let err = sample_ising_tuned(
            &dev,
            &past,
            &params(MAX_READS, 16, 1, 9),
            Kernel::Sa,
            sparse,
        )
        .unwrap_err();
        assert!(
            matches!(&err, SampleError::TooLarge(m) if m.contains("one local sweep")),
            "{err:?}"
        );
        for (nodes, budget) in [(1_024, 1 << 20), (LIMIT_NODES, 1 << 17)] {
            let (graph, _) = planted_complete(nodes, precision);
            let sweeps = (budget / nodes).max(4);
            let p = params(MAX_READS, sweeps, (sweeps / 64).max(1), 9);
            let out = run(&dev, &graph, &p, sparse);
            assert_ne!(out.storage, Storage::Dense);
            assert_eq!(out.reads.len(), MAX_READS, "{precision:?} {nodes}");
            let columns = (nodes * sweeps) as f64 * nodes as f64;
            let gpu = out.gpu_time_us.max(1) as f64;
            writeln!(
                io::stdout().lock(),
                "{{\"storage\":\"{:?}\",\"precision\":\"{precision:?}\",\"nodes\":{nodes},\"sweeps\":{sweeps},\"gpu_ms\":{:.1},\"mcolumns_per_s\":{:.1},\"max_chunk_ms\":{:.1},\"chunks\":{}}}",
                out.storage,
                gpu / 1e3,
                columns / gpu,
                out.max_chunk_us as f64 / 1e3,
                out.plan.len()
            )
            .unwrap();
        }
    }
}
