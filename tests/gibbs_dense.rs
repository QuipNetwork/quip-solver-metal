// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The dense-matrix Gibbs kernel (`kernels/gibbs_dense.metal`): each spin
//! update reads one row of an `N * N` coupling matrix instead of a CSR row.
//! It keeps the seed, the colour classes, the RNG streams, and the
//! arithmetic of the sparse chromatic kernel, so a model that both paths
//! hold returns the same reads on each.
//!
//! ```sh
//! cargo test --release --test gibbs_dense
//! cargo test --release --features measurements --test gibbs_dense -- --ignored --nocapture
//! ```

use std::io::{self, Write};

use quip_solver_core::SampleParams;
use quip_solver_metal::capacity::Storage;
use quip_solver_metal::metal_device::MetalDevice;
use quip_solver_metal::sampler::{sample_ising_tuned, Kernel, SampleError, TunedRun, Tuning};
use quip_solver_metal::IsingGraph;

#[path = "support/dense.rs"]
#[expect(
    dead_code,
    reason = "the shared dense helpers serve four targets; each uses a subset"
)]
mod dense;

use dense::*;

fn run(dev: &MetalDevice, graph: &IsingGraph, p: &SampleParams, tuning: Tuning) -> TunedRun {
    run_on(Kernel::Gibbs, dev, graph, p, tuning)
}

/// The dense kernel keeps the sparse kernel's seed, colour classes, RNG
/// streams, and arithmetic, so a model both paths hold returns the same
/// reads, bit for bit, at every precision. Sweep windows change nothing
/// either, and neither does a sparse run that spills.
#[test]
fn the_dense_path_matches_the_sparse_path() {
    let dev = MetalDevice::open(0).unwrap();
    let p = params(64, 64, 4, 7);
    for precision in ALL_PRECISIONS {
        let graph = circulant(200, 20, precision);
        let whole = Tuning {
            planning_rate: Some(ONE_CHUNK),
            ..Tuning::default()
        };
        let sparse = run(&dev, &graph, &p, whole);
        assert_eq!(sparse.storage, Storage::Threadgroup, "{precision:?}");
        let dense_run = run(&dev, &graph, &p, dense(whole));
        assert_eq!(dense_run.storage, Storage::Dense, "{precision:?}");
        assert_eq!(dense_run.plan.len(), 1, "{precision:?}");
        assert_eq!(
            spins(&dense_run.reads),
            spins(&sparse.reads),
            "{precision:?}"
        );
        assert_eq!(dense_run.reads, sparse.reads, "{precision:?} energies");
        // The anneal moved: the reads are not all one state.
        assert!(
            sparse
                .reads
                .iter()
                .any(|r| r.spins != sparse.reads[0].spins),
            "{precision:?}"
        );
        // The sparse spill build, and one-sweep windows that resume every
        // chunk from the carry-over, return the same reads.
        let spilled = run(
            &dev,
            &graph,
            &p,
            Tuning {
                gibbs_prefix_cap: Some(100),
                ..whole
            },
        );
        assert_eq!(spilled.storage, Storage::Spill, "{precision:?}");
        assert_eq!(spilled.reads, sparse.reads, "{precision:?}: sparse spill");
        let windows = run(
            &dev,
            &graph,
            &p,
            dense(Tuning {
                planning_rate: Some(1.0),
                ..Tuning::default()
            }),
        );
        assert!(windows.plan.len() > 16, "{precision:?}");
        assert_eq!(
            windows.reads,
            sparse.reads,
            "{precision:?}: {} chunks",
            windows.plan.len()
        );
    }
    // Rows of 30 neighbours, then 1,400-node models whose rows span many
    // matrix words, then fields that round differently in another order of
    // addition.
    let mut shapes = vec![
        (circulant(200, 30, Precision::Binary), p.clone()),
        (circulant(200, 30, Precision::Int8), p),
    ];
    for precision in ALL_PRECISIONS {
        shapes.push((circulant(1_400, 4, precision), params(64, 16, 4, 7)));
    }
    shapes.push((cancelling_float_model(10), cold(params(64, 64, 4, 7))));
    // A complete model has one node per colour class, so one thread walks each
    // row while the rest of the group waits.
    for precision in [Precision::Int8, Precision::Float32] {
        shapes.push((planted_complete(64, precision).0, params(64, 64, 4, 7)));
    }
    for (graph, p) in shapes {
        let label = format!("{} nodes, {} edges", graph.num_nodes(), graph.edges.len());
        let sparse_tuning = Tuning {
            force_sparse: true,
            ..Tuning::default()
        };
        let sparse = run(&dev, &graph, &p, sparse_tuning);
        assert_ne!(sparse.storage, Storage::Dense, "{label}");
        let dense_run = run(&dev, &graph, &p, dense(Tuning::default()));
        assert_eq!(dense_run.storage, Storage::Dense, "{label}");
        assert_eq!(dense_run.reads, sparse.reads, "{label}");
        assert!(
            sparse
                .reads
                .iter()
                .any(|r| r.spins != sparse.reads[0].spins),
            "{label}"
        );
    }
}

/// `params` on a cold fixed schedule, so a field of 0 and a field of 1 give
/// clearly different heat-bath odds.
fn cold(p: SampleParams) -> SampleParams {
    SampleParams {
        beta_range: Some((1.0, 8.0)),
        ..p
    }
}

/// `gadgets` copies of a node `x` with three neighbours, in ascending
/// columns: couplings `2^24`, `1`, and `-2^24`. In `f32`, `2^24 + 1` rounds
/// to `2^24` but `-2^24 + 1` is exact, so the field of `x` is 0 in one order
/// of addition and 1 in another whenever the two large terms cancel. `x`
/// takes the first colour, so the first sweep updates it from the random
/// start, where the large terms cancel for half of the reads. Its
/// heat-bath odds then differ between the two orders, so one order of
/// addition changes the spin that a draw selects, and with it every later
/// read. One extra node with a field off the milli grid makes the model
/// Float32.
fn cancelling_float_model(gadgets: usize) -> IsingGraph {
    let big = f64::from(1_u32 << 24);
    let mut edges = Vec::new();
    let mut j = Vec::new();
    for g in 0..gadgets {
        let x = 4 * g;
        for (offset, value) in [(1, big), (2, 1.0), (3, -big)] {
            edges.push((x, x + offset));
            j.push(value);
        }
    }
    let n = 4 * gadgets + 1;
    let mut h = vec![0.0; n];
    h[n - 1] = 0.0005;
    IsingGraph::new(h, j, edges)
}

/// A complete Int32 model at the old whole-sweep cap runs dense at 256
/// reads, with every chunk below the 500 ms ceiling. One more node is
/// admitted as one colour class per part. A model past the threadgroup
/// array is refused by
/// `a_model_past_the_sweep_limit_is_refused_under_auto_and_forced_dense`.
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

/// A complete model past the dense Gibbs threadgroup array is refused under
/// Auto and Forced, before any buffer. Colour classes admit a model past the
/// old whole-sweep cap, and this array is the cap that remains.
#[test]
fn a_model_past_the_sweep_limit_is_refused_under_auto_and_forced_dense() {
    let dev = MetalDevice::open(0).unwrap();
    let graph = complete(4_801, -1.0);
    let p = params(32, 2, 1, 5);
    for tuning in [Tuning::default(), dense(Tuning::default())] {
        let err = sample_ising_tuned(&dev, &graph, &p, Kernel::Gibbs, tuning).unwrap_err();
        assert!(
            matches!(&err, SampleError::TooLarge(m) if m.contains("threadgroup array")),
            "{err:?}"
        );
    }
}

#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "the fixtures after the first six take minutes: run with --features long-tests"
)]
fn every_later_portfolio_fixture_runs_dense() {
    portfolio_fixtures_run_dense(Kernel::Gibbs, 6..usize::MAX);
}

/// Reads one dispatch runs at most: the batch path's read cap.
const MAX_READS: usize = 256;

/// The nodes of the largest complete model whose one sweep the admission
/// accepts at the planning rate in `docs/perf/2026-11-12-gibbs-dense.md`.
const LIMIT_NODES: usize = 1_673;

/// GPU time of the dense kernel on complete models, for the planning rate in
/// `docs/perf/2026-11-12-gibbs-dense.md`. Each shape runs 256 reads with the
/// production chunk plan and reports the measured column rate of one SIMD
/// group and the longest chunk. The large shapes run a few sweeps (split into
/// colour-class parts when a sweep exceeds the chunk budget) up to the old
/// whole-sweep cap.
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
            // The per-chunk worst case: the columns of the largest chunk over
            // the time of the longest one.
            let largest = out
                .plan
                .iter()
                .map(|c| i64::from(c.beta_count) * i64::from(c.sweep_count))
                .max()
                .unwrap_or(0);
            let worst =
                (largest * nodes as i64) as f64 * nodes as f64 / out.max_chunk_us.max(1) as f64;
            writeln!(
                io::stdout().lock(),
                "{{\"precision\":\"{precision:?}\",\"nodes\":{nodes},\"sweeps\":{sweeps},\"gpu_ms\":{:.1},\"mcolumns_per_s\":{:.1},\"max_chunk_ms\":{:.1},\"worst_chunk_mcolumns_per_s\":{worst:.1},\"chunks\":{}}}",
                gpu / 1e3,
                columns / gpu,
                out.max_chunk_us as f64 / 1e3,
                out.plan.len()
            )
            .unwrap();
            // A chunk of several sweeps is the planner's own choice, so the
            // planning margin holds it near 200 ms on the slowest shape.
            if out.plan.iter().all(|c| c.beta_count * c.sweep_count > 1) {
                assert!(
                    out.max_chunk_us <= 250_000,
                    "{precision:?} {nodes}: {} us",
                    out.max_chunk_us
                );
            }
        }
    }
}

/// GPU time of the sparse Gibbs build on the complete models of
/// `dense_rates`, for the comparison in `docs/perf/2026-11-12-gibbs-dense.md`.
/// The sparse build keeps the CSR of every model, so the rate counts the same
/// `n * n` columns per sweep as the dense rate.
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
        // Four sweeps only: the sparse planner has no degree term, so it
        // would put far more sweeps than these in one command buffer.
        for nodes in [1_024, LIMIT_NODES] {
            let (graph, _) = planted_complete(nodes, precision);
            let sweeps = 4;
            let p = params(MAX_READS, sweeps, 1, 9);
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

/// The sparse Gibbs planner has no degree term (bead quip-miner-metal-9sp
/// for SA): it plans in spin updates, and an update of a complete model walks
/// a row of `n - 1` columns. One planned run of a complete model of 1,024
/// nodes at 256 reads on CSR storage reports its plan and its longest chunk.
/// The run is short on purpose: the planner's own chunk would hold far more
/// sweeps than this.
#[cfg(feature = "measurements")]
#[test]
#[ignore = "seconds of device time per sweep: run with --release --ignored --nocapture"]
fn sparse_high_degree_chunk() {
    let dev = MetalDevice::open(0).unwrap();
    let sparse = Tuning {
        force_sparse: true,
        ..Tuning::default()
    };
    let nodes = 1_024;
    let (graph, _) = planted_complete(nodes, Precision::Binary);
    for sweeps in [8, 64, 128] {
        let p = params(MAX_READS, sweeps, 1, 9);
        let out = run(&dev, &graph, &p, sparse);
        assert_ne!(out.storage, Storage::Dense);
        assert_eq!(out.reads.len(), MAX_READS);
        writeln!(
            io::stdout().lock(),
            "{{\"storage\":\"{:?}\",\"nodes\":{nodes},\"sweeps\":{sweeps},\"chunks\":{},\"gpu_ms\":{:.1},\"max_chunk_ms\":{:.1}}}",
            out.storage,
            out.plan.len(),
            out.gpu_time_us as f64 / 1e3,
            out.max_chunk_us as f64 / 1e3
        )
        .unwrap();
    }
}
