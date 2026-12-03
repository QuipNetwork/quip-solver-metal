// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The dense-matrix behaviour that SA, Gibbs and the multi-spin kernel share,
//! one table per behaviour. The tests of each kernel's own dense rules stay
//! in `tests/sa_dense.rs`, `tests/gibbs_dense.rs`, and `tests/msa_dense.rs`.
//!
//! Metal GPU tests: need a real device (Apple Silicon).

#[path = "support/dense.rs"]
#[expect(
    dead_code,
    reason = "the shared dense helpers serve four targets; each uses a subset"
)]
mod dense;

use dense::{
    assert_ground_state, complete, params, planted_complete, portfolio_fixtures_run_dense, run_on,
    spins, with_edge, DEFAULT_FIXTURES, PRECISIONS,
};
use quip_solver_metal::capacity::Storage;
use quip_solver_metal::metal_device::MetalDevice;
use quip_solver_metal::sampler::{sample_ising_tuned, Kernel, SampleError, Tuning};
use quip_solver_metal::IsingGraph;

const KERNELS: [Kernel; 3] = [Kernel::Sa, Kernel::Gibbs, Kernel::Msa];

/// A 64-node complete model routes dense on every kernel: degree 63 packs
/// into a quarter of the CSR bytes on SA and Gibbs and is past every sparse
/// lane of the multi-spin kernel. Each kernel reaches the planted ground
/// state at each precision.
#[test]
fn a_complete_model_reaches_its_ground_state_at_each_precision() {
    let dev = MetalDevice::open(0).unwrap();
    let p = params(64, 1_024, 16, 21);
    for kernel in KERNELS {
        for precision in PRECISIONS {
            let label = format!("{kernel:?} {precision:?}");
            let (graph, planted) = planted_complete(64, precision);
            let out = run_on(kernel, &dev, &graph, &p, Tuning::default());
            assert_eq!(out.storage, Storage::Dense, "{label}");
            assert_eq!(out.reads.len(), 64, "{label}");
            assert_ground_state(&out, &graph, &planted, &label);
        }
    }
}

/// Every kernel, forced dense, reaches the proven ground energy of the first
/// six portfolio fixtures.
#[test]
fn every_portfolio_fixture_runs_dense() {
    for kernel in KERNELS {
        portfolio_fixtures_run_dense(kernel, DEFAULT_FIXTURES);
    }
}

/// A repeated coupler has no single matrix cell, so on SA and Gibbs such a
/// model keeps sparse storage: the automatic route takes CSR for it, and a
/// forced dense run refuses it before any buffer. A self-loop never reaches
/// the matrix: the model runs dense, the spins are unchanged, and every
/// energy holds the loop's coupling of 1,000 milli.
#[test]
fn a_repeated_coupler_stays_sparse_and_a_self_loop_runs_dense() {
    let dev = MetalDevice::open(0).unwrap();
    let p = params(32, 16, 4, 3);
    let clean = complete(80, -1.0);
    for kernel in [Kernel::Sa, Kernel::Gibbs] {
        let run = |graph: &IsingGraph, tuning: Tuning| run_on(kernel, &dev, graph, &p, tuning);
        assert_eq!(
            run(&clean, Tuning::default()).storage,
            Storage::Dense,
            "{kernel:?}"
        );
        let repeated = with_edge(&clean, (1, 0));
        let sparse = run(&repeated, Tuning::default());
        assert_ne!(sparse.storage, Storage::Dense, "{kernel:?}");
        assert_eq!(sparse.reads.len(), 32, "{kernel:?}");
        let err = sample_ising_tuned(&dev, &repeated, &p, kernel, dense::dense(Tuning::default()))
            .unwrap_err();
        assert!(
            matches!(err, SampleError::TooLarge(_)),
            "{kernel:?} {err:?}"
        );
        let looped = with_edge(&clean, (5, 5));
        for tuning in [Tuning::default(), dense::dense(Tuning::default())] {
            let want = run(&clean, tuning);
            let got = run(&looped, tuning);
            assert_eq!(got.storage, Storage::Dense, "{kernel:?}");
            assert_eq!(spins(&got.reads), spins(&want.reads), "{kernel:?}");
            for (g, w) in got.reads.iter().zip(&want.reads) {
                assert_eq!(g.energy_milli, w.energy_milli + 1_000, "{kernel:?}");
            }
        }
    }
}

/// The multi-spin kernel has no sparse lane past its degree limit, so the
/// automatic route refuses a repeated coupler above it, and a forced dense
/// run refuses it before any buffer. A self-loop never reaches the matrix,
/// so that model runs dense. Below the sparse degree a repeated coupler runs
/// sparse, and forcing it dense is refused.
#[test]
fn msa_refuses_a_repeated_coupler_above_the_sparse_degree() {
    let dev = MetalDevice::open(0).unwrap();
    let p = params(32, 16, 4, 3);
    let run = |graph: &IsingGraph, tuning: Tuning| run_on(Kernel::Msa, &dev, graph, &p, tuning);
    let clean = complete(80, -1.0);
    assert_eq!(run(&clean, Tuning::default()).storage, Storage::Dense);
    let repeated = with_edge(&clean, (1, 0));
    let err = sample_ising_tuned(&dev, &repeated, &p, Kernel::Msa, Tuning::default()).unwrap_err();
    assert!(matches!(err, SampleError::TooLarge(_)), "{err:?}");
    let looped = run(&with_edge(&clean, (5, 5)), Tuning::default());
    assert_eq!(looped.storage, Storage::Dense);
    assert_eq!(looped.reads.len(), 32);
    let small = with_edge(&complete(40, -1.0), (1, 0));
    assert_eq!(run(&small, Tuning::default()).storage, Storage::Threadgroup);
    let err = sample_ising_tuned(
        &dev,
        &small,
        &p,
        Kernel::Msa,
        dense::dense(Tuning::default()),
    )
    .unwrap_err();
    assert!(matches!(err, SampleError::TooLarge(_)), "{err:?}");
}
