// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The dense-matrix multi-spin kernel (`kernels/msa_dense.metal`): each
//! update reads one row of an `N * N` coupling matrix instead of a CSR row.
//! Float paths keep one update rule, so a model both paths hold returns the
//! same reads. Unit models draw a per-lane geometric threshold on the dense
//! matrix and bit-sliced Bernoulli masks on CSR, so they agree in distribution
//! rather than spin for spin. Integer weighted sparse visits every node and
//! accepts a flat move 15 times in 16; the dense matrix keeps the earlier
//! rule, so those reads are rescored against the graph.
//!
//! ```sh
//! cargo test --release --test msa_dense
//! cargo test --release --features measurements --test msa_dense -- --ignored --nocapture
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};

use quip_solver_core::quip_protocol::scoring::energy_milli;
use quip_solver_core::SampleParams;
use quip_solver_metal::capacity::{MsaLane, Storage};
use quip_solver_metal::metal_device::MetalDevice;
use quip_solver_metal::sampler::{
    sample_ising_tuned, Chunk, Kernel, ReplicaSplit, TunedRun, Tuning,
};
use quip_solver_metal::{IsingGraph, SamplerResult};

#[path = "support/dense.rs"]
#[expect(
    dead_code,
    reason = "the shared dense helpers serve four targets; each uses a subset"
)]
mod dense;

use dense::*;

fn run(dev: &MetalDevice, graph: &IsingGraph, p: &SampleParams, tuning: Tuning) -> TunedRun {
    run_on(Kernel::Msa, dev, graph, p, tuning)
}

/// Initial 32-lane spin words of nodes `0..n` for word 0, matching the MSA
/// kernels' `kernel_seed` + `seed_rng` + `xoshiro128starstar`
/// initialization: thread `v` seeds its stream from the word seed and draws
/// node `v`'s word first. Valid while `n` is at most the threadgroup width.
fn initial_words(seed: u64, n: u32) -> Vec<u32> {
    fn kernel_seed(seed: u64) -> u32 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 32) as u32
    }
    fn splitmix32(z: &mut u32) -> u32 {
        *z = z.wrapping_add(0x9e37_79b9);
        let mut r = *z;
        r = (r ^ (r >> 16)).wrapping_mul(0x85eb_ca6b);
        r = (r ^ (r >> 13)).wrapping_mul(0xc2b2_ae35);
        r ^ (r >> 16)
    }
    fn first_word(seed: u32) -> u32 {
        let mut z = seed;
        let _s0 = splitmix32(&mut z);
        let s1 = splitmix32(&mut z);
        let _s2 = splitmix32(&mut z);
        let _s3 = splitmix32(&mut z);
        s1.wrapping_mul(5).rotate_left(7).wrapping_mul(9)
    }
    let base = kernel_seed(seed);
    let word_seed = if base == 0 { 1 } else { base };
    (0..n)
        .map(|v| first_word(word_seed ^ v.wrapping_mul(2_246_822_519)))
        .collect()
}

/// Spin of `lane` in a 32-lane word: bit 1 is -1.
fn lane_spin(word: u32, lane: usize) -> i8 {
    if (word >> lane) & 1 == 1 {
        -1
    } else {
        1
    }
}

/// Initial spins of nodes 0 and 1 in each lane of word 0.
fn initial_pair_spins(seed: u64) -> Vec<(i8, i8)> {
    let words = initial_words(seed, 2);
    (0..32)
        .map(|lane| (lane_spin(words[0], lane), lane_spin(words[1], lane)))
        .collect()
}

/// Group the 32 lanes by their initial spin pair and return the largest
/// number of distinct `(flipped_0, flipped_1)` accept patterns seen within
/// any one initial-state group. Shared per-word draws force every lane with
/// the same initial spin pair to see the same delta-E and same draw at each
/// colour step, yielding exactly 1 pattern per group.
fn max_accept_patterns_per_initial_state(seed: u64, reads: &[SamplerResult]) -> usize {
    let init = initial_pair_spins(seed);
    assert_eq!(reads.len(), init.len());
    let mut groups: BTreeMap<(i8, i8), BTreeSet<(bool, bool)>> = BTreeMap::new();
    for (&(s0_init, s1_init), read) in init.iter().zip(reads) {
        let pattern = (read.spins[0] != s0_init, read.spins[1] != s1_init);
        groups
            .entry((s0_init, s1_init))
            .or_default()
            .insert(pattern);
    }
    groups.values().map(BTreeSet::len).max().unwrap_or(0)
}

#[test]
fn dense_int_lanes_draw_independently() {
    let dev = MetalDevice::open(0).unwrap();
    // 2-node antiferromagnet with J = 3000 milli plus a 1 milli field so
    // gcd = 1 and 3000 > 127, routing to `msa_matrix_int` rather than `i8`.
    let graph = IsingGraph::new(vec![0.001, 0.0], vec![3.0], vec![(0, 1)]);
    let seed = 42;
    let p = SampleParams {
        num_reads: 32,
        num_sweeps: 1,
        sweeps_per_beta: 1,
        beta_range: Some((0.1, 0.1)),
        seed,
        ..SampleParams::default()
    };
    let out = run(&dev, &graph, &p, dense(Tuning::default()));
    assert_eq!(out.storage, Storage::Dense);
    let patterns = max_accept_patterns_per_initial_state(seed, &out.reads);
    assert!(
        patterns >= 2,
        "msa_matrix_int lanes shared one acceptance draw (distinct patterns = {patterns})"
    );
}

/// Every unit lane draws its own acceptance, on the matrix and on CSR. A
/// shared draw gives every lane of one initial state the same moves, and
/// every centre lane of a star at one cost the same outcome.
#[test]
fn dense_unit_lanes_draw_independently() {
    let dev = MetalDevice::open(0).unwrap();
    let graph = IsingGraph::new(vec![0.0, 0.0], vec![1.0], vec![(0, 1)]);
    let seed = 42;
    let p = SampleParams {
        num_reads: 32,
        num_sweeps: 1,
        sweeps_per_beta: 1,
        beta_range: Some((0.35, 0.35)),
        seed,
        ..SampleParams::default()
    };
    let csr = Tuning {
        force_sparse: true,
        ..Tuning::default()
    };
    for (label, tuning, storage) in [
        (
            "msa_matrix_bits_unit",
            dense(Tuning::default()),
            Storage::Dense,
        ),
        ("msa", csr, Storage::Threadgroup),
    ] {
        let out = run(&dev, &graph, &p, tuning);
        assert_eq!(out.storage, storage, "{label}");
        let patterns = max_accept_patterns_per_initial_state(seed, &out.reads);
        assert!(
            patterns >= 2,
            "{label} lanes shared one acceptance draw (distinct patterns = {patterns})"
        );
    }

    // The long-row branch: a degree-21 star with zero fields and every bond
    // +1. The centre has the most neighbours, so the greedy colouring puts it
    // in colour 0 and it moves first, against the initial leaves. A centre
    // lane with L satisfied bonds costs 2L - 21.
    let leaves = 21_u32;
    let star = IsingGraph::new(
        vec![0.0; leaves as usize + 1],
        vec![1.0; leaves as usize],
        (1..=leaves as usize).map(|v| (0, v)).collect(),
    );
    let init = initial_words(seed, leaves + 1);
    for (label, cap, storage) in [
        ("msa_unit_dense", None, Storage::Threadgroup),
        ("msa_unit_dense_spill", Some(8), Storage::Spill),
    ] {
        let tuning = Tuning {
            shared_spins_cap: cap,
            ..csr
        };
        let out = run(&dev, &star, &p, tuning);
        assert_eq!(out.storage, storage, "{label}");
        let mut outcomes: BTreeMap<i32, BTreeSet<bool>> = BTreeMap::new();
        for (lane, read) in out.reads.iter().enumerate() {
            let centre = lane_spin(init[0], lane);
            let satisfied = init[1..]
                .iter()
                .filter(|&&leaf| lane_spin(leaf, lane) != centre)
                .count();
            let cost = 2 * i32::try_from(satisfied).unwrap() - 21;
            if cost > 0 {
                outcomes
                    .entry(cost)
                    .or_default()
                    .insert(read.spins[0] != centre);
            }
        }
        assert!(
            outcomes.values().any(|flips| flips.len() == 2),
            "{label}: centre lanes of one cost share one outcome: {outcomes:?}"
        );
    }
}

#[test]
fn weighted_sparse_lanes_draw_independently() {
    let dev = MetalDevice::open(0).unwrap();
    let graph = IsingGraph::new(vec![0.001, 0.0], vec![3.0], vec![(0, 1)]);
    let seed = 42;
    let p = SampleParams {
        num_reads: 32,
        num_sweeps: 1,
        sweeps_per_beta: 1,
        beta_range: Some((0.1, 0.1)),
        seed,
        ..SampleParams::default()
    };
    let sparse = Tuning {
        force_sparse: true,
        ..Tuning::default()
    };
    let out = run(&dev, &graph, &p, sparse);
    assert_eq!(out.storage, Storage::Threadgroup);
    let patterns = max_accept_patterns_per_initial_state(seed, &out.reads);
    assert!(
        patterns >= 2,
        "msa_weighted lanes shared one acceptance draw (distinct patterns = {patterns})"
    );
}

/// Float sparse and float dense keep one update rule, so a model both hold
/// returns the same reads. Integer weighted sparse visits every node and
/// accepts a flat move 15 times in 16; the dense matrix keeps the earlier
/// rule, so those reads are rescored against the graph instead of compared
/// spin for spin. Dense layouts that share a rule (a spilled matrix, a sweep
/// window) still match exactly. Dense unit (`msa_matrix_bits_unit`) hashes
/// one draw per lane while sparse unit (`msa_anneal`) reads bit-sliced
/// Bernoulli masks, so unit models agree in distribution
/// (`dense_and_sparse_unit_agree_in_distribution`).
#[test]
fn the_dense_path_matches_the_sparse_path() {
    let dev = MetalDevice::open(0).unwrap();
    let p = params(64, 64, 4, 7);
    for precision in PRECISIONS {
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
        let expected = if precision == Precision::Binary {
            // Dense unit hashes per lane; sparse unit reads Bernoulli masks.
            &dense_run.reads
        } else if precision == Precision::Float32 {
            assert_eq!(
                spins(&dense_run.reads),
                spins(&sparse.reads),
                "{precision:?}"
            );
            assert_eq!(dense_run.reads, sparse.reads, "{precision:?} energies");
            &sparse.reads
        } else {
            // Sparse integer visits every node and relaxes flat moves. The
            // dense matrix keeps the earlier rule. Both must score the graph.
            for read in sparse.reads.iter().chain(dense_run.reads.iter()) {
                assert_eq!(
                    read.energy_milli,
                    energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges),
                    "{precision:?}"
                );
            }
            &dense_run.reads
        };
        // The anneal moved: the reads are not all one state.
        assert!(
            expected.iter().any(|r| r.spins != expected[0].spins),
            "{precision:?}"
        );
        for (cap, rate) in [
            (Some(0), Some(ONE_CHUNK)),
            (Some(37), Some(ONE_CHUNK)),
            // One-sweep windows: every chunk resumes from the carry-over.
            (None, Some(1.0)),
            (Some(37), Some(1.0)),
        ] {
            let tuning = dense(Tuning {
                shared_spins_cap: cap,
                planning_rate: rate,
                ..Tuning::default()
            });
            let other = run(&dev, &graph, &p, tuning);
            assert_eq!(
                other.reads,
                *expected,
                "{precision:?}: K cap {cap:?}, {} chunks",
                other.plan.len()
            );
        }
    }
    // A unit model past one row chunk stays on the unit kernel. Dense unit
    // hashes one draw per lane and sparse unit reads Bernoulli masks, so the
    // reads are not the same trajectory. Int8 past one row chunk compares
    // dense `int8_t` with the sparse `int` storage of dense rows. 3,000 nodes
    // at degree 4 put about 1,000 nodes in a colour class, so the class wraps
    // the 1,024 RNG streams.
    let csr = Tuning {
        force_sparse: true,
        ..Tuning::default()
    };
    let unit = circulant(200, 30, Precision::Binary);
    let sparse_unit = run(&dev, &unit, &p, csr);
    assert_ne!(sparse_unit.storage, Storage::Dense, "unit degree 30");
    let dense_unit = run(&dev, &unit, &p, dense(Tuning::default()));
    assert_eq!(dense_unit.storage, Storage::Dense, "unit degree 30");
    for (label, reads) in [
        ("sparse unit", &sparse_unit.reads),
        ("dense unit", &dense_unit.reads),
    ] {
        assert!(
            reads.iter().any(|r| r.spins != reads[0].spins),
            "{label} degree 30 moved"
        );
    }
    let mut shapes = vec![(circulant(200, 30, Precision::Int8), p, false)];
    for precision in [Precision::Int8, Precision::Int32, Precision::Float32] {
        shapes.push((
            circulant(3_000, 4, precision),
            params(64, 16, 4, 7),
            precision == Precision::Float32,
        ));
    }
    // Fields that round differently in another order of addition.
    shapes.push((cancelling_float_model(10), cold(params(64, 64, 4, 7)), true));
    for (graph, p, same_rule) in shapes {
        let label = format!("{} nodes, {} edges", graph.num_nodes(), graph.edges.len());
        let sparse = run(&dev, &graph, &p, csr);
        assert_ne!(sparse.storage, Storage::Dense, "{label}");
        let dense_run = run(&dev, &graph, &p, dense(Tuning::default()));
        assert_eq!(dense_run.storage, Storage::Dense, "{label}");
        if same_rule {
            assert_eq!(dense_run.reads, sparse.reads, "{label}");
        } else {
            for read in sparse.reads.iter().chain(dense_run.reads.iter()) {
                assert_eq!(
                    read.energy_milli,
                    energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges),
                    "{label}"
                );
            }
        }
        assert!(
            sparse
                .reads
                .iter()
                .any(|r| r.spins != sparse.reads[0].spins),
            "{label}"
        );
    }
}

/// Dense unit (`msa_matrix_bits_unit`) hashes one draw per lane and sparse
/// unit (`msa_anneal`) reads bit-sliced Bernoulli masks, so they do not match
/// bit for bit. On a 64-node unit ring at 1,024 sweeps, their mean energy
/// over 256 reads agrees within 2%.
///
/// A four-spin ring at the fixed beta 0.5 reaches its Boltzmann
/// distribution: every bond +1 and `h = [1, 0, 0, 0]`, so the ground state
/// (-5,000 milli) has probability 0.3994141175. Each seed's ground count must
/// lie within six standard deviations and the pooled count of seeds 0-7
/// within four. Replicas that share a draw move as one once their states
/// match, which pushes a seed's count toward 0 or all of its reads. Sparse
/// SA and the direct Float32 MSA lane are the controls. The weighted rows
/// force each acceptance lane and name the pipeline that must run: short
/// rows on both lanes, then F32 with a non-unit kernel scale, a long row,
/// and spilled spin words, on `int8_t` and on full-width `int` storage. The
/// rows that name a replica split also check that it ran and that replicas
/// of word 0 that start in one ring state end in more than one: the ring's
/// one-thread-per-lane classes, and free spins that grow one class to the
/// 1-, 2- and 4-byte layouts.
#[test]
fn dense_and_sparse_unit_agree_in_distribution() {
    let dev = MetalDevice::open(0).unwrap();
    let n = 64;
    let edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
    let graph = IsingGraph::new(vec![0.0; n], vec![1.0; n], edges);
    let p = params(256, 1_024, 1, 2026);
    let csr = Tuning {
        force_sparse: true,
        ..Tuning::default()
    };
    let sparse_run = run(&dev, &graph, &p, csr);
    assert_eq!(sparse_run.storage, Storage::Threadgroup);
    let dense_run = run(&dev, &graph, &p, dense(Tuning::default()));
    assert_eq!(dense_run.storage, Storage::Dense);

    let mean_energy = |reads: &[SamplerResult]| -> f64 {
        reads.iter().map(|r| r.energy_milli as f64).sum::<f64>() / reads.len() as f64
    };
    let sparse_mean = mean_energy(&sparse_run.reads);
    let dense_mean = mean_energy(&dense_run.reads);
    assert!(
        sparse_mean < -60_000.0 && dense_mean < -60_000.0,
        "unit ring failed to anneal: dense mean {dense_mean:.1}, sparse mean {sparse_mean:.1}"
    );
    let rel_diff = (dense_mean - sparse_mean).abs() / sparse_mean.abs().max(1.0);
    assert!(
        rel_diff <= 0.02,
        "dense mean {dense_mean:.1} vs sparse mean {sparse_mean:.1} (rel diff {rel_diff:.4} > 0.02)"
    );

    let ring = IsingGraph::new(
        vec![1.0, 0.0, 0.0, 0.0],
        vec![1.0; 4],
        vec![(0, 1), (1, 2), (2, 3), (3, 0)],
    );
    // Every coefficient times 0.25 at beta 2.0 keeps the distribution, so
    // the weighted F32 lane must scale beta by the kernel unit (250 milli).
    let scaled = IsingGraph::new(
        ring.h.iter().map(|v| v * 0.25).collect(),
        ring.j.iter().map(|v| v * 0.25).collect(),
        ring.edges.to_vec(),
    );
    // The ring plus 20 free spins on zero couplers to both node 0 and node 2.
    // Nodes 0 and 2 are non-adjacent and share colour 0, each with degree 22
    // (one full 20-neighbour block plus a partial 2-neighbour final block),
    // so the sparse unit and Float32 long-row walks update node 2 concurrently
    // with node 0 while padding 18 slots. Zero couplers add no energy, so the
    // ring keeps its distribution.
    let mut hub_edges = ring.edges.to_vec();
    hub_edges.extend((4..24).map(|v| (0, v)));
    hub_edges.extend((4..24).map(|v| (2, v)));
    let mut hub_h = ring.h.to_vec();
    hub_h.resize(24, 0.0);
    let mut hub_j = ring.j.to_vec();
    hub_j.resize(hub_edges.len(), 0.0);
    let hub = IsingGraph::new(hub_h, hub_j, hub_edges);
    // `graph` plus one disconnected spin with field 200.001. The milli gcd is
    // then 1, so the coefficients leave the i8 range and the batch keeps
    // full-width `int` storage, and the F32 beta carries 1/1000. The pinned
    // spin's uphill cost of 400.002 at beta 0.5 never accepts, so it sits at
    // -1 and adds -200,001 milli to every ground read while the ring keeps
    // its distribution.
    let pinned = |graph: &IsingGraph| {
        let mut h = graph.h.to_vec();
        h.push(200.001);
        IsingGraph::new(h, graph.j.to_vec(), graph.edges.to_vec())
    };
    // The ring plus `k` uncoupled spins, which join the class of nodes 0
    // and 2. That class of `k + 2` nodes takes the byte layouts of the
    // weighted lanes: one byte past 32 nodes, two past 256, four past 512.
    // Spin 4 carries the field FREE_FIELD and the others none, so spin 4 is
    // +1 with probability 1 / (1 + exp(2 * beta * FREE_FIELD)) whatever the
    // ring does.
    const FREE: usize = 4;
    const FREE_FIELD: f64 = 0.5;
    const FREE_FIELD_MILLI: i64 = 500;
    let padded = |k: usize| {
        let mut h = ring.h.to_vec();
        h.resize(4 + k, 0.0);
        h[FREE] = FREE_FIELD;
        IsingGraph::new(h, ring.j.to_vec(), ring.edges.to_vec())
    };
    let (padded_60, padded_300, padded_600) = (padded(60), padded(300), padded(600));
    let wide_ring = pinned(&ring);
    let wide_hub = pinned(&hub);
    let float = Tuning {
        msa_float_lane: true,
        ..csr
    };
    // The four-spin ring's colour classes would select integer acceptance.
    // Each weighted override forces one lane and keeps integer coefficients.
    let weighted = |lane| Tuning {
        msa_weighted_lane: Some(lane),
        ..csr
    };
    // A threadgroup cap of 2 keeps half the ring's words in the spill buffer.
    let spilled = Tuning {
        shared_spins_cap: Some(2),
        ..weighted(MsaLane::F32)
    };
    for (
        label,
        kernel,
        tuning,
        graph,
        beta,
        ground_milli,
        storage,
        pipeline,
        reads,
        per_seed,
        pooled,
        split,
        free,
    ) in [
        (
            "sparse MSA",
            Kernel::Msa,
            csr,
            &ring,
            0.5,
            -5_000,
            Storage::Threadgroup,
            None,
            1_024,
            315..=503,
            3_095..=3_449,
            None,
            None,
        ),
        (
            "matrix MSA",
            Kernel::Msa,
            dense(Tuning::default()),
            &ring,
            0.5,
            -5_000,
            Storage::Dense,
            None,
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "sparse SA",
            Kernel::Sa,
            csr,
            &ring,
            0.5,
            -5_000,
            Storage::Threadgroup,
            None,
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "Float32 MSA",
            Kernel::Msa,
            float,
            &ring,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_float"),
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "Float32 MSA long row",
            Kernel::Msa,
            float,
            &hub,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_float"),
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "sparse unit long row",
            Kernel::Msa,
            csr,
            &hub,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_unit_dense"),
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "weighted I32",
            Kernel::Msa,
            weighted(MsaLane::I32),
            &ring,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_weighted_i8"),
            256,
            56..=149,
            730..=906,
            Some(ReplicaSplit::Lanes),
            None,
        ),
        (
            "weighted F32",
            Kernel::Msa,
            weighted(MsaLane::F32),
            &ring,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_weighted_i8_f32"),
            256,
            56..=149,
            730..=906,
            Some(ReplicaSplit::Lanes),
            None,
        ),
        (
            "weighted F32, coefficients x0.25",
            Kernel::Msa,
            weighted(MsaLane::F32),
            &scaled,
            2.0,
            -1_250,
            Storage::Threadgroup,
            Some("msa_weighted_i8_f32"),
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "weighted F32 long row",
            Kernel::Msa,
            weighted(MsaLane::F32),
            &hub,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_weighted_i8_dense_f32"),
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "weighted F32 spill",
            Kernel::Msa,
            spilled,
            &ring,
            0.5,
            -5_000,
            Storage::Spill,
            Some("msa_weighted_i8_spill_f32"),
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "weighted F32 int long row",
            Kernel::Msa,
            weighted(MsaLane::F32),
            &wide_hub,
            0.5,
            -205_001,
            Storage::Threadgroup,
            Some("msa_weighted_dense_f32"),
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "weighted F32 int spill",
            Kernel::Msa,
            spilled,
            &wide_ring,
            0.5,
            -205_001,
            Storage::Spill,
            Some("msa_weighted_spill_f32"),
            256,
            56..=149,
            730..=906,
            None,
            None,
        ),
        (
            "weighted I32 one byte",
            Kernel::Msa,
            weighted(MsaLane::I32),
            &padded_60,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_weighted_i8"),
            256,
            56..=149,
            730..=906,
            Some(ReplicaSplit::Bytes(1)),
            Some(FREE),
        ),
        (
            "weighted I32 two bytes",
            Kernel::Msa,
            weighted(MsaLane::I32),
            &padded_300,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_weighted_i8"),
            256,
            56..=149,
            730..=906,
            Some(ReplicaSplit::Bytes(2)),
            Some(FREE),
        ),
        (
            "weighted I32 four bytes",
            Kernel::Msa,
            weighted(MsaLane::I32),
            &padded_600,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_weighted_i8"),
            256,
            56..=149,
            730..=906,
            Some(ReplicaSplit::Bytes(4)),
            Some(FREE),
        ),
        (
            "weighted F32 four bytes",
            Kernel::Msa,
            weighted(MsaLane::F32),
            &padded_600,
            0.5,
            -5_000,
            Storage::Threadgroup,
            Some("msa_weighted_i8_f32"),
            256,
            56..=149,
            730..=906,
            Some(ReplicaSplit::Bytes(4)),
            Some(FREE),
        ),
    ] {
        let mut total = 0;
        let mut counts = Vec::new();
        let mut free_ups = Vec::new();
        for seed in 0..8 {
            let p = SampleParams {
                num_reads: reads,
                num_sweeps: 256,
                sweeps_per_beta: 4,
                beta_range: Some((beta, beta)),
                seed,
                ..SampleParams::default()
            };
            let out = sample_ising_tuned(&dev, graph, &p, kernel, tuning).expect("ring samples");
            assert_eq!(out.storage, storage, "{label}");
            if let Some(pipeline) = pipeline {
                assert_eq!(out.pipeline, pipeline, "{label}");
            }
            if let Some(split) = split {
                let splits = out.weighted_layout.as_ref().map(|l| l.splits.clone());
                assert!(
                    splits.as_ref().is_some_and(|s| s.contains(&split)),
                    "{label}: {split:?} did not run: {splits:?}"
                );
                // Replicas of word 0 that start in one ring state must not
                // move in step: 256 sweeps at a fixed beta leave them in
                // more than one final ring state.
                let init = initial_words(seed, 4);
                let mut groups: BTreeMap<Vec<i8>, BTreeSet<Vec<i8>>> = BTreeMap::new();
                for (lane, read) in out.reads.iter().take(32).enumerate() {
                    let start = init.iter().map(|&w| lane_spin(w, lane)).collect();
                    groups
                        .entry(start)
                        .or_default()
                        .insert(read.spins[..4].to_vec());
                }
                assert!(
                    groups.values().any(|ends| ends.len() > 1),
                    "{label} seed {seed}: replicas that start together stay together"
                );
            }
            if let Some(v) = free {
                // The uncoupled spin's flips depend only on its own spin and
                // its draw. Lanes of one byte that start with the same spin
                // and share a draw would flip as one for every sweep, so
                // some such pair of word 0 must end apart.
                let start = initial_words(seed, u32::try_from(v + 1).unwrap())[v];
                let diverged = out
                    .reads
                    .chunks(8)
                    .take(4)
                    .enumerate()
                    .any(|(byte, lanes)| {
                        let mut ends: BTreeMap<i8, BTreeSet<i8>> = BTreeMap::new();
                        for (i, read) in lanes.iter().enumerate() {
                            let lane = byte * 8 + i;
                            ends.entry(lane_spin(start, lane))
                                .or_default()
                                .insert(read.spins[v]);
                        }
                        ends.values().any(|end| end.len() > 1)
                    });
                assert!(
                    diverged,
                    "{label} seed {seed}: replicas of one byte that start with the same spin {v} never part"
                );
                free_ups.push(out.reads.iter().filter(|read| read.spins[v] == 1).count());
            }
            assert_eq!(out.reads.len(), reads, "{label}");
            let ground = out
                .reads
                .iter()
                .filter(|read| {
                    let host = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
                    assert_eq!(read.energy_milli, host, "{label} seed {seed}");
                    // The uncoupled spin's own energy, `FREE_FIELD * s`.
                    let free_milli =
                        free.map_or(0, |v| FREE_FIELD_MILLI * i64::from(read.spins[v]));
                    host - free_milli == ground_milli
                })
                .count();
            counts.push(ground);
            total += ground;
        }
        assert!(
            counts.iter().all(|count| per_seed.contains(count)),
            "{label}: ground reads per seed {counts:?} outside {per_seed:?}"
        );
        assert!(
            pooled.contains(&total),
            "{label}: {total} pooled ground reads outside {pooled:?}"
        );
        if free.is_some() {
            // The exact single-spin probability of +1, within six standard
            // deviations per seed and four pooled.
            let up = 1.0 / (1.0 + (2.0 * beta * FREE_FIELD).exp());
            let within = |count: usize, n: usize, sds: f64| {
                let n = n as f64;
                (count as f64 - n * up).abs() <= sds * (n * up * (1.0 - up)).sqrt()
            };
            let pooled_ups: usize = free_ups.iter().sum();
            assert!(
                free_ups.iter().all(|&count| within(count, reads, 6.0))
                    && within(pooled_ups, 8 * reads, 4.0),
                "{label}: uncoupled spin at +1 in {free_ups:?} of {reads} reads per seed, \
                 expected probability {up:.6}"
            );
        }
    }

    // Dense unit acceptance across the 63/64 satisfied-bond boundary. On a
    // complete ferromagnet K_n (J = -1, h = 0), every spin in an aligned
    // state has n - 1 satisfied bonds. A draw capped at 63 makes the aligned
    // state absorbing for n = 65 (degree 64) while n = 64 (degree 63) still
    // escapes. At fixed beta = 0.03, both have an exact closed-form Boltzmann
    // aligned fraction (~0.195 for K_64, ~0.217 for K_65) and mix quickly.
    let ferromagnet_beta = 0.03_f64;
    for n in [64_usize, 65_usize] {
        let mut edges = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                edges.push((i, j));
            }
        }
        let fm = IsingGraph::new(vec![0.0; n], vec![-1.0; edges.len()], edges);
        let e0 = -((n * (n - 1) / 2) as f64);
        let aligned_milli = -i64::try_from(n * (n - 1) / 2).unwrap() * 1_000;
        let mut z = 0.0_f64;
        let mut binom = 1.0_f64;
        for k in 0..=n {
            let m = (n as f64) - 2.0 * (k as f64);
            let e = -(m * m - n as f64) / 2.0;
            z += binom * (-ferromagnet_beta * (e - e0)).exp();
            if k < n {
                binom *= (n - k) as f64 / (k + 1) as f64;
            }
        }
        let expected_p = 2.0 / z;
        let reads = 256_usize;
        let mut aligned_counts = Vec::new();
        for seed in 0..8 {
            let p = SampleParams {
                num_reads: reads,
                num_sweeps: 512,
                sweeps_per_beta: 4,
                beta_range: Some((ferromagnet_beta, ferromagnet_beta)),
                seed,
                ..SampleParams::default()
            };
            let out = sample_ising_tuned(&dev, &fm, &p, Kernel::Msa, dense(Tuning::default()))
                .expect("ferromagnet samples");
            assert_eq!(out.storage, Storage::Dense, "K_{n}");
            assert_eq!(out.pipeline, "msa_matrix_bits_unit", "K_{n}");
            let aligned = out
                .reads
                .iter()
                .filter(|r| {
                    let host = energy_milli(&r.spins, &fm.h, &fm.j, &fm.edges);
                    assert_eq!(r.energy_milli, host, "K_{n} seed {seed}");
                    host == aligned_milli
                })
                .count();
            aligned_counts.push(aligned);
        }
        let pooled: usize = aligned_counts.iter().sum();
        let within = |count: usize, total: usize, sds: f64| {
            let t = total as f64;
            (count as f64 - t * expected_p).abs()
                <= sds * (t * expected_p * (1.0 - expected_p)).sqrt()
        };
        assert!(
            aligned_counts.iter().all(|&c| within(c, reads, 6.0)) && within(pooled, 8 * reads, 4.0),
            "K_{n} dense unit aligned reads {aligned_counts:?} (pooled {pooled}/{}) \
             outside exact Boltzmann p = {expected_p:.4}",
            8 * reads
        );
    }
}

/// `params` on a cold fixed schedule, so a field of 0 and a field of 1 flip
/// with clearly different odds.
fn cold(p: SampleParams) -> SampleParams {
    SampleParams {
        beta_range: Some((1.0, 8.0)),
        ..p
    }
}

/// `gadgets` copies of a node `x` with three neighbours, in ascending
/// columns: couplings `2^24`, `1`, and `-2^24`. In `f32`, `2^24 + 1` rounds
/// to `2^24` but `-2^24 + 1` is exact, so the field of `x` is 0 in one order
/// of addition and 1 in another whenever the two large terms cancel. One
/// extra node with a field off the milli grid makes the model Float32.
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
/// admitted as one colour class per part.
#[test]
#[ignore = "host scoring of 256 reads over 13 million couplers: run with --release --ignored"]
fn the_largest_admitted_dense_sweep_runs() {
    let dev = MetalDevice::open(0).unwrap();
    let (graph, _) = planted_complete(4_898, Precision::Int32);
    let p = params(MAX_READS, 2, 1, 5);
    let out = run(&dev, &graph, &p, Tuning::default());
    assert_eq!(out.storage, Storage::Dense);
    assert_eq!(out.reads.len(), MAX_READS);
    writeln!(
        io::stdout().lock(),
        "4,898 nodes: {} chunks, longest {:.1} ms",
        out.plan.len(),
        out.max_chunk_us as f64 / 1e3
    )
    .unwrap();
    assert!(out.max_chunk_us < 500_000, "{} us", out.max_chunk_us);
}

#[test]
#[ignore = "the fixtures after the first six take minutes: run with --release --ignored"]
fn every_later_portfolio_fixture_runs_dense() {
    portfolio_fixtures_run_dense(Kernel::Msa, 6..usize::MAX);
}

/// A parted dense run matches the whole-sweep run of the same seed. The low
/// planning rate forces one chunk per colour class, the middle rate groups
/// two or three classes into each chunk, and the high rate keeps each sweep
/// in one chunk that still covers every class.
#[test]
fn parted_dense_msa_matches_whole_sweeps() {
    let dev = MetalDevice::open(0).unwrap();
    let n = 256;
    let (graph, _) = planted_complete(n, Precision::Int32);
    let p = params(32, 4, 2, 7);
    let whole = run(
        &dev,
        &graph,
        &p,
        dense(Tuning {
            planning_rate: Some(1.0e18),
            ..Tuning::default()
        }),
    );
    let parted = run(
        &dev,
        &graph,
        &p,
        dense(Tuning {
            planning_rate: Some(1.0),
            ..Tuning::default()
        }),
    );
    assert_eq!(whole.storage, Storage::Dense);
    assert_eq!(parted.storage, Storage::Dense);
    assert!(
        whole
            .plan
            .iter()
            .all(|chunk| chunk.part_start == 0 && chunk.part_count == n as i32),
        "unparted plan {:#?}",
        plan_view(&whole.plan)
    );
    assert_eq!(parted.plan.len(), n * 4, "one part per colour per sweep");
    for (i, chunk) in parted.plan.iter().enumerate() {
        assert_eq!(chunk.beta_start, i32::try_from(i / (2 * n)).unwrap());
        assert_eq!(chunk.beta_count, 1);
        assert_eq!(chunk.sweep_start, i32::try_from((i / n) % 2).unwrap());
        assert_eq!(chunk.sweep_count, 1);
        assert_eq!(chunk.part_start, i32::try_from(i % n).unwrap());
        assert_eq!(chunk.part_count, 1);
    }
    let grouped = run(
        &dev,
        &graph,
        &p,
        dense(Tuning {
            planning_rate: Some(1.6e3),
            ..Tuning::default()
        }),
    );
    assert_eq!(grouped.storage, Storage::Dense);
    let mut next = 0;
    for chunk in &grouped.plan {
        assert_eq!(
            chunk.part_start,
            next,
            "grouped plan {:#?}",
            plan_view(&grouped.plan)
        );
        next = (next + chunk.part_count) % n as i32;
    }
    assert_eq!(next, 0, "the last sweep is not finished");
    assert!(
        grouped
            .plan
            .iter()
            .all(|chunk| (1..=3).contains(&chunk.part_count))
            && grouped
                .plan
                .iter()
                .filter(|chunk| chunk.part_count >= 2)
                .count()
                > grouped.plan.len() / 2,
        "two or three classes a chunk {:#?}",
        plan_view(&grouped.plan)
    );
    assert_eq!(spins(&parted.reads), spins(&whole.reads));
    assert_eq!(spins(&grouped.reads), spins(&whole.reads));
    let whole_energy: Vec<i64> = whole.reads.iter().map(|read| read.energy_milli).collect();
    let parted_energy: Vec<i64> = parted.reads.iter().map(|read| read.energy_milli).collect();
    let grouped_energy: Vec<i64> = grouped.reads.iter().map(|read| read.energy_milli).collect();
    assert_eq!(parted_energy, whole_energy);
    assert_eq!(grouped_energy, whole_energy);
}

/// A dense model whose colour classes differ in size runs the same with its
/// sweeps split as whole. Nodes 0 to 39 share no coupler, so they can share
/// one class of many rows; every other node is a class of its own. At the
/// middle rate that class runs alone while the one-row classes share chunks.
#[test]
fn parted_dense_msa_with_unequal_classes_matches_whole_sweeps() {
    let dev = MetalDevice::open(0).unwrap();
    let n = 128;
    let (complete, _) = planted_complete(n, Precision::Int32);
    let keep: Vec<usize> = (0..complete.edges.len())
        .filter(|&k| {
            let (u, v) = complete.edges[k];
            u >= 40 || v >= 40
        })
        .collect();
    let graph = IsingGraph::new(
        complete.h.clone(),
        keep.iter().map(|&k| complete.j[k]).collect(),
        keep.iter().map(|&k| complete.edges[k]).collect(),
    );
    let p = params(32, 2, 2, 9);
    let at = |rate: f64| {
        run(
            &dev,
            &graph,
            &p,
            dense(Tuning {
                planning_rate: Some(rate),
                ..Tuning::default()
            }),
        )
    };
    let whole = at(1.0e18);
    assert_eq!(whole.storage, Storage::Dense);
    let classes = whole.plan[0].part_count;
    assert!(classes < n as i32, "nodes 0 to 39 do not share a class");
    for rate in [1.0, 1.6e3] {
        let parted = at(rate);
        assert_eq!(parted.storage, Storage::Dense);
        let mut next = 0;
        for chunk in &parted.plan {
            assert_eq!(chunk.part_start, next, "{:#?}", plan_view(&parted.plan));
            next = (next + chunk.part_count) % classes;
        }
        assert_eq!(next, 0, "the last sweep is not finished");
        if rate > 1.0 {
            assert!(
                parted.plan.iter().any(|chunk| chunk.part_count == 1)
                    && parted.plan.iter().any(|chunk| chunk.part_count > 1),
                "{:#?}",
                plan_view(&parted.plan)
            );
        }
        assert_eq!(spins(&parted.reads), spins(&whole.reads), "rate {rate}");
        let energies = |run: &TunedRun| -> Vec<i64> {
            run.reads.iter().map(|read| read.energy_milli).collect()
        };
        assert_eq!(energies(&parted), energies(&whole), "rate {rate}");
    }
}

fn plan_view(plan: &[Chunk]) -> Vec<(i32, i32, i32, i32, i32, i32)> {
    plan.iter()
        .map(|chunk| {
            (
                chunk.beta_start,
                chunk.beta_count,
                chunk.sweep_start,
                chunk.sweep_count,
                chunk.part_start,
                chunk.part_count,
            )
        })
        .collect()
}

/// Reads one dispatch runs at most: the batch path's read cap.
const MAX_READS: usize = 256;

/// GPU time of the dense kernel on complete models, for the planning rate in
/// `docs/perf/2026-11-12-msa-dense.md`. Each shape runs 256 reads with the
/// production chunk plan and reports the measured column rate of one
/// threadgroup and the longest chunk. The large shapes run a few sweeps
/// (split into colour-class parts when a sweep exceeds the chunk budget)
/// through a model at the old whole-sweep cap.
#[cfg(feature = "measurements")]
#[test]
#[ignore = "minutes of device time: run with --release --ignored --nocapture"]
fn dense_rates() {
    let dev = MetalDevice::open(0).unwrap();
    let groups = MAX_READS / 32;
    let shapes = [
        (64, 1 << 20),
        (256, 1 << 20),
        (1_024, 1 << 20),
        (4_096, 1 << 20),
        (4_800, 1 << 17),
        // A model at the old whole-sweep cap. Larger complete models are
        // admitted as one colour class per part.
        (4_898, 1 << 17),
    ];
    for precision in PRECISIONS {
        for (nodes, budget) in shapes {
            let (graph, _) = planted_complete(nodes, precision);
            let sweeps = (budget / nodes).max(4);
            let p = params(MAX_READS, sweeps, (sweeps / 64).max(1), 9);
            let out = run(&dev, &graph, &p, Tuning::default());
            assert_eq!(out.storage, Storage::Dense);
            assert_eq!(out.reads.len(), MAX_READS, "{precision:?} {nodes}");
            let columns = (groups * nodes * sweeps) as f64 * nodes as f64;
            let gpu = out.gpu_time_us.max(1) as f64;
            writeln!(
                io::stdout().lock(),
                "{{\"precision\":\"{precision:?}\",\"nodes\":{nodes},\"sweeps\":{sweeps},\"gpu_ms\":{:.1},\"mcolumns_per_s_per_group\":{:.1},\"max_chunk_ms\":{:.1},\"chunks\":{}}}",
                gpu / 1e3,
                columns / gpu / groups as f64,
                out.max_chunk_us as f64 / 1e3,
                out.plan.len()
            )
            .unwrap();
        }
    }
}
