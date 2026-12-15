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
    dense_i32_kt_plan, sample_ising_tuned, Chunk, Kernel, ReplicaSplit, TunedRun, Tuning,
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

/// Initial 32-lane spin words of nodes `0..n` for `word`, matching the MSA
/// kernels' `kernel_seed` + `seed_rng` + `xoshiro128starstar`
/// initialization: thread `v` seeds its stream from the word seed and draws
/// node `v`'s word first. Valid while `n` is at most the threadgroup width.
fn initial_words_for_word(seed: u64, word: u32, n: u32) -> Vec<u32> {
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
    let base = if base == 0 { 1 } else { base };
    let word_seed = base ^ word.wrapping_mul(2_654_435_761);
    (0..n)
        .map(|v| first_word(word_seed ^ v.wrapping_mul(2_246_822_519)))
        .collect()
}

fn initial_words(seed: u64, n: u32) -> Vec<u32> {
    initial_words_for_word(seed, 0, n)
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

/// Group the 32 lanes of each word by their complete 4-spin initial state
/// `(s0, s1, s2, s3)` and return the largest number of distinct 4-spin final
/// states `(r0, r1, r2, r3)` observed within any single word's initial-state
/// group. A shared draw across lanes in a word drives identical initial 4-spin
/// states along identical deterministic trajectories, yielding at most `1`.
fn max_ring4_patterns_per_initial_state_in_word(seed: u64, reads: &[SamplerResult]) -> usize {
    assert!(
        !reads.is_empty() && reads.len().is_multiple_of(32),
        "expected a non-empty multiple of 32 reads, got {}",
        reads.len()
    );
    let mut max_patterns = 0_usize;
    for (w, word_reads) in reads.as_chunks::<32>().0.iter().enumerate() {
        let words = initial_words_for_word(seed, w as u32, 4);
        let mut groups: BTreeMap<[i8; 4], BTreeSet<[i8; 4]>> = BTreeMap::new();
        for (lane, read) in word_reads.iter().enumerate() {
            let init = [
                lane_spin(words[0], lane),
                lane_spin(words[1], lane),
                lane_spin(words[2], lane),
                lane_spin(words[3], lane),
            ];
            let final_state = [read.spins[0], read.spins[1], read.spins[2], read.spins[3]];
            groups.entry(init).or_default().insert(final_state);
        }
        max_patterns = max_patterns.max(groups.values().map(BTreeSet::len).max().unwrap_or(0));
    }
    max_patterns
}

#[test]
fn ring4_grouping_helper_catches_shared_draws() {
    let seed = 42_u64;
    let num_words = 4_usize;
    let mut shared_reads = Vec::with_capacity(num_words * 32);
    for w in 0..num_words {
        let words = initial_words_for_word(seed, w as u32, 4);
        let word_flip_mask = (w as u8) ^ 0b0101;
        for lane in 0..32 {
            let mut s = [
                lane_spin(words[0], lane),
                lane_spin(words[1], lane),
                lane_spin(words[2], lane),
                lane_spin(words[3], lane),
            ];
            for i in 0..4 {
                if ((word_flip_mask >> i) & 1) == 1 && s[(i + 1) % 4] == 1 {
                    s[i] = -s[i];
                }
            }
            shared_reads.push(SamplerResult {
                spins: s.to_vec(),
                energy_milli: 0,
            });
        }
    }
    assert!(
        max_ring4_patterns_per_initial_state_in_word(seed, &shared_reads) <= 1,
        "shared per-word draws must yield at most 1 distinct 4-spin outcome per initial state"
    );

    // Flip one lane that collides in 4-spin initial state with an earlier lane in word 0.
    let words0 = initial_words_for_word(seed, 0, 4);
    let mut seen: BTreeMap<[i8; 4], usize> = BTreeMap::new();
    let mut dup_lane = None;
    for lane in 0..32 {
        let init = [
            lane_spin(words0[0], lane),
            lane_spin(words0[1], lane),
            lane_spin(words0[2], lane),
            lane_spin(words0[3], lane),
        ];
        if seen.insert(init, lane).is_some() {
            dup_lane = Some(lane);
            break;
        }
    }
    let dup_lane = dup_lane.expect("32 lanes over 16 4-spin states must collide");
    shared_reads[dup_lane].spins[0] = -shared_reads[dup_lane].spins[0];
    assert!(
        max_ring4_patterns_per_initial_state_in_word(seed, &shared_reads) >= 2,
        "independent draw on a colliding 4-spin initial state must yield >= 2 outcomes"
    );
}

#[test]
fn dense_int_lanes_draw_independently() {
    let dev = MetalDevice::open(0).unwrap();
    // 2-node antiferromagnet with J = 3000 milli plus a 1 milli field so
    // gcd = 1 and 3000 > 127, routing to `msa_matrix_int` / `msa_matrix_int_f32`.
    let wide_graph = IsingGraph::new(vec![0.001, 0.0], vec![3.0], vec![(0, 1)]);
    // 2-node antiferromagnet with J = 2000 milli so scale = 1000 fits `int8_t`,
    // routing to `msa_matrix_i8` / `msa_matrix_i8_f32`.
    let i8_graph = IsingGraph::new(vec![0.0, 0.0], vec![2.0], vec![(0, 1)]);
    let seed = 42;
    let cases = [
        ("msa_matrix_int", &wide_graph, MsaLane::I32, 0.1_f64),
        ("msa_matrix_int_f32", &wide_graph, MsaLane::F32, 0.1_f64),
        ("msa_matrix_i8", &i8_graph, MsaLane::I32, 0.2_f64),
        ("msa_matrix_i8_f32", &i8_graph, MsaLane::F32, 0.2_f64),
    ];
    for (expected_pipeline, graph, lane, beta) in cases {
        let p = SampleParams {
            num_reads: 32,
            num_sweeps: 1,
            sweeps_per_beta: 1,
            beta_range: Some((beta, beta)),
            seed,
            ..SampleParams::default()
        };
        let out = run(
            &dev,
            graph,
            &p,
            dense(Tuning {
                msa_weighted_lane: Some(lane),
                ..Tuning::default()
            }),
        );
        assert_eq!(out.storage, Storage::Dense, "{expected_pipeline}");
        assert_eq!(out.pipeline, expected_pipeline);
        let patterns = max_accept_patterns_per_initial_state(seed, &out.reads);
        assert!(
            patterns >= 2,
            "{expected_pipeline} lanes shared one acceptance draw (distinct patterns = {patterns})"
        );
    }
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
            // The layout the device picks (which ReplicaSplit runs) depends on
            // its GPU, so the test checks the sampling outcome, not the layout.
            if split.is_some() {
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

/// Binary sparse MSA past degree 62 (`msa_unit_wide`) matches the exact
/// Boltzmann aligned fraction of a complete ferromagnet. A degree-80 unit
/// circulant stays on that pipeline, scores with `energy_milli`, and keeps
/// its reads apart.
#[test]
fn sparse_unit_wide_matches_boltzmann_past_degree_62() {
    let dev = MetalDevice::open(0).unwrap();
    let ferromagnet_beta = 0.03_f64;
    let sparse = Tuning {
        force_sparse: true,
        ..Tuning::default()
    };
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
            let out = sample_ising_tuned(&dev, &fm, &p, Kernel::Msa, sparse)
                .expect("ferromagnet samples");
            assert_eq!(out.storage, Storage::Threadgroup, "K_{n}");
            assert_eq!(out.pipeline, "msa_unit_wide", "K_{n}");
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
            "K_{n} sparse unit aligned reads {aligned_counts:?} (pooled {pooled}/{}) \
             outside exact Boltzmann p = {expected_p:.4}",
            8 * reads
        );
    }

    // Degree 80 is past the 62-neighbour chunked walk. Alternating signs keep
    // the model on the unit lane, and independent draws must not collapse.
    let n = 120_usize;
    let degree = 80_usize;
    let mut edges = Vec::new();
    let mut couplings = Vec::new();
    for i in 0..n {
        for d in 1..=degree / 2 {
            edges.push((i, (i + d) % n));
            couplings.push(if d % 2 == 0 { 1.0 } else { -1.0 });
        }
    }
    let graph = IsingGraph::new(vec![0.0; n], couplings, edges);
    let p = params(64, 256, 1, 9);
    let out = run(&dev, &graph, &p, sparse);
    assert_eq!(out.pipeline, "msa_unit_wide");
    assert_eq!(out.storage, Storage::Threadgroup);
    for read in &out.reads {
        assert_eq!(
            read.energy_milli,
            energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges)
        );
    }
    let distinct = spins(&out.reads).into_iter().collect::<BTreeSet<_>>().len();
    assert!(
        distinct >= 32,
        "degree-80 circulant: {distinct} distinct reads of 64"
    );
}

/// Four-spin ring, `h = [1, 0, 0, 0]` and every bond `+1`. Its ground
/// energy is -5,000 milli.
fn boltzmann_ring() -> IsingGraph {
    IsingGraph::new(
        vec![1.0, 0.0, 0.0, 0.0],
        vec![1.0; 4],
        vec![(0, 1), (1, 2), (2, 3), (3, 0)],
    )
}

/// The ring plus `extra` zero-weight neighbours of nodes 0 and 2. Those
/// nodes are not adjacent, so they share a colour, and each has degree
/// `2 + extra`.
fn ring_plus_zero_neighbours(extra: usize) -> IsingGraph {
    let ring = boltzmann_ring();
    let mut edges = ring.edges.to_vec();
    let leaves = 4..4 + extra;
    edges.extend(leaves.clone().map(|v| (0, v)));
    edges.extend(leaves.map(|v| (2, v)));
    let mut h = ring.h.to_vec();
    h.resize(4 + extra, 0.0);
    let mut j = ring.j.to_vec();
    j.resize(edges.len(), 0.0);
    IsingGraph::new(h, j, edges)
}

/// The ring plus `k` uncoupled spins. Spin 4 has field 0.5; the rest have
/// none. Nodes 0 and 2 and the free spins share a colour class.
fn ring_plus_free_spins(k: usize) -> IsingGraph {
    let ring = boltzmann_ring();
    let mut h = ring.h.to_vec();
    h.resize(4 + k, 0.0);
    h[4] = 0.5;
    IsingGraph::new(h, ring.j.to_vec(), ring.edges.to_vec())
}

/// One disconnected spin of field 200. Its coefficient is 200 at the milli
/// scale, past `i8`, so the weighted batch keeps full-width `int` storage.
/// At beta 0.5 the spin sits at -1 and adds -200,000 milli to the ground.
fn with_wide_pin(graph: &IsingGraph) -> IsingGraph {
    let mut h = graph.h.to_vec();
    h.push(200.0);
    IsingGraph::new(h, graph.j.to_vec(), graph.edges.to_vec())
}

struct SparseBoltzmannCase<'a> {
    label: &'a str,
    graph: IsingGraph,
    tuning: Tuning,
    ground_milli: i64,
    storage: Storage,
    pipeline: &'a str,
    split: Option<ReplicaSplit>,
    sum_bits: Option<u32>,
    free: bool,
}

/// Fixed-beta ground counts of `case.graph`, plus the replica-split and
/// independence checks. `ground_milli` is the ring ground plus any pinned
/// spin. A free spin at index 4 contributes its own ±500 milli and must
/// not move in step with the other lanes of its byte.
fn assert_sparse_boltzmann(dev: &MetalDevice, case: &SparseBoltzmannCase<'_>) {
    const BETA: f64 = 0.5;
    const READS: usize = 256;
    const FREE: usize = 4;
    const FREE_FIELD: f64 = 0.5;
    const FREE_FIELD_MILLI: i64 = 500;
    let label = case.label;
    let graph = &case.graph;
    let per_seed = 56..=149;
    let pooled_range = 730..=906;
    let mut total = 0;
    let mut counts = Vec::new();
    let mut free_ups = Vec::new();
    for seed in 0..8 {
        let p = SampleParams {
            num_reads: READS,
            num_sweeps: 256,
            sweeps_per_beta: 4,
            beta_range: Some((BETA, BETA)),
            seed,
            ..SampleParams::default()
        };
        let out = sample_ising_tuned(dev, graph, &p, Kernel::Msa, case.tuning).expect(label);
        assert_eq!(out.storage, case.storage, "{label}");
        assert_eq!(out.pipeline, case.pipeline, "{label}");
        if case.split.is_some() || case.sum_bits.is_some() {
            let layout = out
                .weighted_layout
                .as_ref()
                .unwrap_or_else(|| panic!("{label}: sparse layout missing"));
            if let Some(expect) = case.split {
                assert!(
                    layout.splits.contains(&expect),
                    "{label}: splits {:?} missing {expect:?}",
                    layout.splits
                );
            }
            if let Some(expect_bits) = case.sum_bits {
                assert_eq!(
                    layout.sum_bits, expect_bits,
                    "{label}: sum_bits {} != {expect_bits}",
                    layout.sum_bits
                );
            }
        }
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
        if case.free {
            let start = initial_words(seed, u32::try_from(FREE + 1).unwrap())[FREE];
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
                            .insert(read.spins[FREE]);
                    }
                    ends.values().any(|end| end.len() > 1)
                });
            assert!(
                diverged,
                "{label} seed {seed}: replicas of one byte that start with the same free spin never part"
            );
            free_ups.push(
                out.reads
                    .iter()
                    .filter(|read| read.spins[FREE] == 1)
                    .count(),
            );
        }
        let ground = out
            .reads
            .iter()
            .filter(|read| {
                let host = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
                assert_eq!(read.energy_milli, host, "{label} seed {seed}");
                let free_milli = if case.free {
                    FREE_FIELD_MILLI * i64::from(read.spins[FREE])
                } else {
                    0
                };
                host - free_milli == case.ground_milli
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
        pooled_range.contains(&total),
        "{label}: {total} pooled ground reads outside {pooled_range:?}"
    );
    if case.free {
        let up = 1.0 / (1.0 + (2.0 * BETA * FREE_FIELD).exp());
        let within = |count: usize, n: usize, sds: f64| {
            let n = n as f64;
            (count as f64 - n * up).abs() <= sds * (n * up * (1.0 - up)).sqrt()
        };
        let pooled_ups: usize = free_ups.iter().sum();
        assert!(
            free_ups.iter().all(|&count| within(count, READS, 6.0))
                && within(pooled_ups, 8 * READS, 4.0),
            "{label}: uncoupled spin at +1 in {free_ups:?} of {READS} reads per seed, \
             expected probability {up:.6}"
        );
    }
}

/// Float32 sparse MSA uses the weighted layout at every degree the CSR
/// holds, and a weighted row past 62 neighbours keeps the ring's Boltzmann
/// ground counts. Replicas of one word draw on their own.
#[test]
fn sparse_weighted_and_float_past_degree_62_match_boltzmann() {
    let dev = MetalDevice::open(0).unwrap();
    let float = Tuning {
        msa_float_lane: true,
        force_sparse: true,
        ..Tuning::default()
    };
    let float_spill = Tuning {
        msa_float_lane: true,
        force_sparse: true,
        shared_spins_cap: Some(2),
        ..Tuning::default()
    };
    let weighted = |lane| Tuning {
        msa_weighted_lane: Some(lane),
        force_sparse: true,
        ..Tuning::default()
    };
    let hub = ring_plus_zero_neighbours(20);
    let wide = ring_plus_zero_neighbours(70);
    // Node 0's degree is the two ring bonds plus the 70 zero bonds.
    let degree0 = wide
        .edges
        .iter()
        .filter(|&&(u, v)| u == 0 || v == 0)
        .count();
    assert!(degree0 > 62, "degree {degree0}");
    let cases = [
        SparseBoltzmannCase {
            label: "Int8Scaled I32 degree 72",
            tuning: weighted(MsaLane::I32),
            graph: wide.clone(),
            ground_milli: -5_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_weighted_i8_dense",
            split: Some(ReplicaSplit::Lanes),
            sum_bits: None,
            free: false,
        },
        SparseBoltzmannCase {
            label: "Int8Scaled F32 degree 72",
            tuning: weighted(MsaLane::F32),
            graph: wide.clone(),
            ground_milli: -5_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_weighted_i8_dense_f32",
            split: Some(ReplicaSplit::Lanes),
            sum_bits: None,
            free: false,
        },
        SparseBoltzmannCase {
            label: "Int32 I32 degree 72",
            tuning: weighted(MsaLane::I32),
            graph: with_wide_pin(&wide),
            ground_milli: -205_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_weighted_dense",
            split: Some(ReplicaSplit::Lanes),
            sum_bits: None,
            free: false,
        },
        SparseBoltzmannCase {
            label: "Int32 F32 degree 72",
            tuning: weighted(MsaLane::F32),
            graph: with_wide_pin(&wide),
            ground_milli: -205_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_weighted_dense_f32",
            split: Some(ReplicaSplit::Lanes),
            sum_bits: None,
            free: false,
        },
        SparseBoltzmannCase {
            label: "Int32 I32 four bytes 16-bit packed",
            tuning: weighted(MsaLane::I32),
            graph: with_wide_pin(&ring_plus_free_spins(600)),
            ground_milli: -205_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_weighted",
            split: Some(ReplicaSplit::Bytes(4)),
            sum_bits: Some(16),
            free: true,
        },
        SparseBoltzmannCase {
            label: "Int32 F32 four bytes 16-bit packed",
            tuning: weighted(MsaLane::F32),
            graph: with_wide_pin(&ring_plus_free_spins(600)),
            ground_milli: -205_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_weighted_f32",
            split: Some(ReplicaSplit::Bytes(4)),
            sum_bits: Some(16),
            free: true,
        },
        SparseBoltzmannCase {
            label: "Float32 degree 72",
            tuning: float,
            graph: wide,
            ground_milli: -5_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_float",
            split: Some(ReplicaSplit::Lanes),
            sum_bits: None,
            free: false,
        },
        SparseBoltzmannCase {
            label: "Float32 ring",
            tuning: float,
            graph: boltzmann_ring(),
            ground_milli: -5_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_float",
            split: Some(ReplicaSplit::Lanes),
            sum_bits: None,
            free: false,
        },
        SparseBoltzmannCase {
            label: "Float32 one byte",
            tuning: float,
            graph: ring_plus_free_spins(60),
            ground_milli: -5_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_float",
            split: Some(ReplicaSplit::Bytes(1)),
            sum_bits: None,
            free: true,
        },
        SparseBoltzmannCase {
            label: "Float32 two bytes",
            tuning: float,
            graph: ring_plus_free_spins(300),
            ground_milli: -5_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_float",
            split: Some(ReplicaSplit::Bytes(2)),
            sum_bits: None,
            free: true,
        },
        SparseBoltzmannCase {
            label: "Float32 four bytes",
            tuning: float,
            graph: ring_plus_free_spins(600),
            ground_milli: -5_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_float",
            split: Some(ReplicaSplit::Bytes(4)),
            sum_bits: None,
            free: true,
        },
        SparseBoltzmannCase {
            label: "Float32 degree 22",
            tuning: float,
            graph: hub,
            ground_milli: -5_000,
            storage: Storage::Threadgroup,
            pipeline: "msa_float",
            split: Some(ReplicaSplit::Lanes),
            sum_bits: None,
            free: false,
        },
        SparseBoltzmannCase {
            label: "Float32 spill",
            tuning: float_spill,
            graph: ring_plus_free_spins(60),
            ground_milli: -5_000,
            storage: Storage::Spill,
            pipeline: "msa_float_spill",
            split: Some(ReplicaSplit::Bytes(1)),
            sum_bits: None,
            free: true,
        },
    ];
    for case in &cases {
        assert_sparse_boltzmann(&dev, case);
    }
}

/// Regression for cross-word draw reuse across rungs: the old XOR hash
/// `(word_seed ^ (rung * 0x9e3779b9) ^ lane)` had `0x9e3779b1 ^ 0x9e3779b9 == 8`,
/// so `(word 0, lane l)` and `(word 1, lane l ^ 8)` received identical draws in
/// reversed rung order and therefore identical 2-rung flip parity on every
/// zero-field uncoupled spin. Verify that no cross-word lane pair collides across
/// all weighted integer and Float32 sparse pipelines.
#[test]
fn cross_word_two_rung_draws_do_not_collide() {
    let dev = MetalDevice::open(0).unwrap();
    const FREE_SPINS: usize = 64;
    const SEEDS: u64 = 4;

    let zero_field_graph = |pins: &[f64]| {
        let mut h = vec![0.0; FREE_SPINS];
        h.extend_from_slice(pins);
        IsingGraph::new(h, Vec::new(), Vec::new())
    };
    let weighted = |lane| Tuning {
        msa_weighted_lane: Some(lane),
        force_sparse: true,
        ..Tuning::default()
    };
    let float = Tuning {
        msa_float_lane: true,
        force_sparse: true,
        ..Tuning::default()
    };

    let cases = [
        (
            "Int8Scaled I32",
            zero_field_graph(&[0.5]),
            weighted(MsaLane::I32),
            "msa_weighted_i8",
        ),
        (
            "Int8Scaled F32",
            zero_field_graph(&[0.5]),
            weighted(MsaLane::F32),
            "msa_weighted_i8_f32",
        ),
        (
            "Int32 I32",
            zero_field_graph(&[1.0, 200.0]),
            weighted(MsaLane::I32),
            "msa_weighted",
        ),
        (
            "Int32 F32",
            zero_field_graph(&[1.0, 200.0]),
            weighted(MsaLane::F32),
            "msa_weighted_f32",
        ),
        ("Float32", zero_field_graph(&[0.5]), float, "msa_float"),
    ];

    for (label, graph, tuning, expected_pipeline) in &cases {
        let mut diffs = [[0_usize; 32]; 32];
        for seed in 0..SEEDS {
            let p = SampleParams {
                num_reads: 64,
                num_sweeps: 2,
                sweeps_per_beta: 1,
                beta_range: Some((0.5, 0.5)),
                seed,
                ..SampleParams::default()
            };
            let out = sample_ising_tuned(&dev, graph, &p, Kernel::Msa, *tuning).expect(label);
            assert_eq!(out.pipeline, *expected_pipeline, "{label}");
            assert_eq!(out.reads.len(), 64, "{label}");

            let init0 = initial_words_for_word(seed, 0, u32::try_from(FREE_SPINS).unwrap());
            let init1 = initial_words_for_word(seed, 1, u32::try_from(FREE_SPINS).unwrap());

            let mut parity0 = [[false; FREE_SPINS]; 32];
            let mut parity1 = [[false; FREE_SPINS]; 32];
            for lane in 0..32 {
                for v in 0..FREE_SPINS {
                    parity0[lane][v] = out.reads[lane].spins[v] != lane_spin(init0[v], lane);
                    parity1[lane][v] = out.reads[32 + lane].spins[v] != lane_spin(init1[v], lane);
                }
            }
            for l0 in 0..32 {
                for l1 in 0..32 {
                    for v in 0..FREE_SPINS {
                        if parity0[l0][v] != parity1[l1][v] {
                            diffs[l0][l1] += 1;
                        }
                    }
                }
            }
        }
        // Across 4 seeds * 64 spins = 256 independent flat-move pairs (p = 15/16
        // per sweep -> 2-rung flip parity q = 15/128 -> disagreement rate ~20.7%,
        // ~53 expected disagreements per pair), no cross-word lane pair may share
        // identical flip parities, especially the old colliding pairs (l, l ^ 8).
        for (l0, row) in diffs.iter().enumerate() {
            for (l1, &count) in row.iter().enumerate() {
                assert!(
                    count > 0,
                    "{label}: word 0 lane {l0} and word 1 lane {l1} matched flip parity on all {} spins",
                    SEEDS as usize * FREE_SPINS
                );
            }
        }
        assert!(
            diffs[0][8] >= 10,
            "{label}: word 0 lane 0 vs word 1 lane 8 had only {} disagreements of {}",
            diffs[0][8],
            SEEDS as usize * FREE_SPINS
        );
    }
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

/// Cooperative 256-thread dense MSA serves 64..=1,024 reads (including
/// non-power-of-two counts like 96, 320, 768, and 1,000) across all six
/// dense pipelines (`MsaMatrixBitsUnit`, `MsaMatrixI8`, `MsaMatrixI8F32`,
/// `MsaMatrixInt`, `MsaMatrixIntF32`, and `MsaMatrixFloat`), keeping exact
/// host scoring, Boltzmann ground counts within 4 SD of 0.3994141175, and
/// distinct trajectories across words.
#[test]
fn dense_msa_scales_to_1024_reads_and_matches_boltzmann() {
    let dev = MetalDevice::open(0).unwrap();
    const BETA: f64 = 0.5;
    const P_GROUND: f64 = 0.399_414_117_5;
    const SEEDS: u64 = 8;
    let ring = boltzmann_ring();
    let wide_ring = with_wide_pin(&ring);
    let weighted = |lane| {
        dense(Tuning {
            msa_weighted_lane: Some(lane),
            ..Tuning::default()
        })
    };
    let float = dense(Tuning {
        msa_float_lane: true,
        ..Tuning::default()
    });
    let cases = [
        (
            "msa_matrix_bits_unit",
            &ring,
            -5_000_i64,
            dense(Tuning::default()),
        ),
        ("msa_matrix_i8", &ring, -5_000, weighted(MsaLane::I32)),
        ("msa_matrix_i8_f32", &ring, -5_000, weighted(MsaLane::F32)),
        (
            "msa_matrix_int",
            &wide_ring,
            -205_000,
            weighted(MsaLane::I32),
        ),
        (
            "msa_matrix_int_f32",
            &wide_ring,
            -205_000,
            weighted(MsaLane::F32),
        ),
        ("msa_matrix_float", &ring, -5_000, float),
    ];
    for &(pipeline, graph, ground_milli, tuning) in &cases {
        for reads in [64_usize, 96, 128, 256, 320, 512, 768, 1_000, 1_024] {
            let mut total_ground = 0_usize;
            for seed in 0..SEEDS {
                let p = SampleParams {
                    num_reads: reads,
                    num_sweeps: 256,
                    sweeps_per_beta: 4,
                    beta_range: Some((BETA, BETA)),
                    seed,
                    ..SampleParams::default()
                };
                let out = sample_ising_tuned(&dev, graph, &p, Kernel::Msa, tuning)
                    .unwrap_or_else(|e| panic!("{pipeline} reads={reads} seed={seed}: {e:?}"));
                assert_eq!(out.storage, Storage::Dense, "{pipeline} reads={reads}");
                assert_eq!(out.pipeline, pipeline, "{pipeline} reads={reads}");
                assert_eq!(out.reads.len(), reads, "{pipeline} reads={reads}");
                let ground = out
                    .reads
                    .iter()
                    .filter(|read| {
                        let host = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
                        assert_eq!(
                            read.energy_milli, host,
                            "{pipeline} reads={reads} seed={seed}"
                        );
                        host == ground_milli
                    })
                    .count();
                total_ground += ground;

                if reads >= 256 && seed == 0 {
                    let full_words = reads / 32;
                    let word_trajectories: BTreeSet<Vec<Vec<i8>>> = (0..full_words)
                        .map(|w| {
                            out.reads[w * 32..(w + 1) * 32]
                                .iter()
                                .map(|r| r.spins.clone())
                                .collect()
                        })
                        .collect();
                    assert_eq!(
                        word_trajectories.len(),
                        full_words,
                        "{pipeline} reads={reads}: duplicate word trajectories ({} distinct of {full_words})",
                        word_trajectories.len()
                    );
                }
            }
            let total_samples = SEEDS as usize * reads;
            let mean = total_samples as f64 * P_GROUND;
            let sd = (total_samples as f64 * P_GROUND * (1.0 - P_GROUND)).sqrt();
            assert!(
                (total_ground as f64 - mean).abs() <= 4.0 * sd,
                "{pipeline} reads={reads}: pooled ground {total_ground}/{total_samples} \
                 outside 4 SD of {mean:.1} (sd {sd:.1})"
            );
        }
    }
}

/// Complete ferromagnet K_65 at beta = 0.03 and 1,024 reads on dense unit
/// MSA matches the exact Boltzmann aligned fraction `2.0 / Z` within 4 SD.
#[test]
fn dense_unit_1024_reads_k65_matches_boltzmann() {
    let dev = MetalDevice::open(0).unwrap();
    let n = 65_usize;
    let ferromagnet_beta = 0.03_f64;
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
    let reads = 1_024_usize;
    let mut pooled = 0_usize;
    for seed in 0..4_u64 {
        let p = SampleParams {
            num_reads: reads,
            num_sweeps: 512,
            sweeps_per_beta: 4,
            beta_range: Some((ferromagnet_beta, ferromagnet_beta)),
            seed,
            ..SampleParams::default()
        };
        let out = sample_ising_tuned(&dev, &fm, &p, Kernel::Msa, dense(Tuning::default()))
            .unwrap_or_else(|e| panic!("K_65 1024 reads seed {seed}: {e:?}"));
        assert_eq!(out.storage, Storage::Dense);
        assert_eq!(out.pipeline, "msa_matrix_bits_unit");
        assert_eq!(out.reads.len(), reads);
        let aligned = out
            .reads
            .iter()
            .filter(|r| {
                let host = energy_milli(&r.spins, &fm.h, &fm.j, &fm.edges);
                assert_eq!(r.energy_milli, host, "K_65 seed {seed}");
                host == aligned_milli
            })
            .count();
        pooled += aligned;
    }
    let total = 4 * reads;
    let mean = total as f64 * expected_p;
    let sd = (total as f64 * expected_p * (1.0 - expected_p)).sqrt();
    assert!(
        (pooled as f64 - mean).abs() <= 4.0 * sd,
        "K_65 1024-read dense unit aligned {pooled}/{total} outside 4 SD of {mean:.1} (p = {expected_p:.4}, sd = {sd:.1})"
    );
}

/// Fixed-beta, same-initial-state independence, and parted-sweep bit-identity
/// coverage for `dense_binary_striped_step` on both staged `tg_spins`
/// (`N = 1,024`, 32 node words -> 16,384 B) and device-backed `by_replica`
/// (`N = 1,025`, 33 node words -> 16,896 B > 16,384 B) at `reads = 128`.
#[test]
fn dense_binary_striped_staged_and_device_match_boltzmann() {
    let dev = MetalDevice::open(0).unwrap();
    const BETA: f64 = 0.5;
    const P_GROUND: f64 = 0.399_414_117_5;
    const SEEDS: u64 = 8;
    const READS: usize = 128;
    let base_ring = boltzmann_ring();
    for (label, n) in [("staged-1024", 1_024_usize), ("device-1025", 1_025_usize)] {
        let mut h = base_ring.h.to_vec();
        h.resize(n, 0.0);
        let graph = IsingGraph::new(h, base_ring.j.to_vec(), base_ring.edges.to_vec());

        // 1. Fixed-beta 4-spin ring marginal across 8 seeds.
        let mut total_ground = 0_usize;
        for seed in 0..SEEDS {
            let p = SampleParams {
                num_reads: READS,
                num_sweeps: 128,
                sweeps_per_beta: 4,
                beta_range: Some((BETA, BETA)),
                seed,
                ..SampleParams::default()
            };
            let out = run(&dev, &graph, &p, dense(Tuning::default()));
            assert_eq!(out.storage, Storage::Dense, "{label} seed={seed}");
            assert_eq!(out.pipeline, "msa_matrix_bits_unit", "{label} seed={seed}");
            assert_eq!(out.reads.len(), READS, "{label} seed={seed}");
            let ground = out
                .reads
                .iter()
                .filter(|read| {
                    let host = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
                    assert_eq!(read.energy_milli, host, "{label} seed={seed}");
                    host == -5_000
                })
                .count();
            total_ground += ground;
        }
        let total_samples = SEEDS as usize * READS;
        let mean = total_samples as f64 * P_GROUND;
        let sd = (total_samples as f64 * P_GROUND * (1.0 - P_GROUND)).sqrt();
        assert!(
            (total_ground as f64 - mean).abs() <= 4.0 * sd,
            "{label}: pooled ground {total_ground}/{total_samples} outside 4 SD of {mean:.1} (sd {sd:.1})"
        );

        // 2. Same-initial-state distinct 4-spin outcomes within a word on ring nodes 0..4.
        let indep_seed = 42_u64;
        let p_indep = SampleParams {
            num_reads: READS,
            num_sweeps: 1,
            sweeps_per_beta: 1,
            beta_range: Some((BETA, BETA)),
            seed: indep_seed,
            ..SampleParams::default()
        };
        let indep = run(&dev, &graph, &p_indep, dense(Tuning::default()));
        assert_eq!(indep.storage, Storage::Dense, "{label} indep");
        assert_eq!(indep.pipeline, "msa_matrix_bits_unit", "{label} indep");
        let patterns = max_ring4_patterns_per_initial_state_in_word(indep_seed, &indep.reads);
        assert!(
            patterns >= 2,
            "{label}: dense_binary_striped_step shared draws on 4-spin ring (distinct patterns = {patterns})"
        );

        // 3. Parted-sweep bit-identity at reads = 128.
        let p_parted = SampleParams {
            num_reads: READS,
            num_sweeps: 4,
            sweeps_per_beta: 2,
            beta_range: Some((BETA, BETA)),
            seed: 7,
            ..SampleParams::default()
        };
        let whole = run(
            &dev,
            &graph,
            &p_parted,
            dense(Tuning {
                planning_rate: Some(1.0e18),
                ..Tuning::default()
            }),
        );
        let parted = run(
            &dev,
            &graph,
            &p_parted,
            dense(Tuning {
                planning_rate: Some(1.0),
                ..Tuning::default()
            }),
        );
        assert_eq!(whole.storage, Storage::Dense, "{label} whole");
        assert_eq!(parted.storage, Storage::Dense, "{label} parted");
        assert_eq!(whole.pipeline, "msa_matrix_bits_unit", "{label} whole");
        assert_eq!(parted.pipeline, "msa_matrix_bits_unit", "{label} parted");
        assert!(
            parted.plan.len() > whole.plan.len(),
            "{label}: expected parted plan ({}) > whole plan ({})",
            parted.plan.len(),
            whole.plan.len()
        );
        assert_eq!(
            spins(&parted.reads),
            spins(&whole.reads),
            "{label}: parted dense_binary_striped_step diverged from whole sweeps"
        );
    }
}

/// Dense I32 weighted MSA's per-rung `kt` threshold table produces bit-identical
/// spins to the exact `-ln(u)` comparison (`msa_exact_neglog: true`) across:
/// 1. eligible `kt` rungs (including within 5% above the true `kt_min_beta` boundary),
/// 2. sentinel cutoff rungs (`0 < g_lim < field_max`, hitting `kt[g_lim + 1] == 0`),
/// 3. low-beta (within 5% below `kt_min_beta`) and oversized-table fallback rungs (`kt_last == 0`),
///
/// while asserting actual encoded `dense_kt_len` activation and short-sweep trajectory parity.
#[test]
fn dense_i32_kt_table_matches_exact_neglog() {
    let dev = MetalDevice::open(0).unwrap();

    // 16-node complete graph with i8 couplings (+-2.0) and h[0] = 1.0 so
    // gcd = 1,000 milli (wide_unit = 1,000) and field_max = 1 + 15 * 2 = 31.
    let n = 16_usize;
    let mut edges = Vec::with_capacity(n * (n - 1) / 2);
    let mut j_i8 = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            edges.push((i, j));
            j_i8.push(if (i + j) % 2 == 0 { 2.0 } else { -2.0 });
        }
    }
    let mut h_i8 = vec![0.0; n];
    h_i8[0] = 1.0;
    let i8_graph = IsingGraph::new(h_i8, j_i8, edges.clone());

    let i8_probe = dense_i32_kt_plan(&dev, &i8_graph, 0.05);
    assert_eq!(
        i8_probe.wide_unit, 1_000,
        "i8 fixture must have gcd = 1,000 milli"
    );
    assert_eq!(
        i8_probe.field_max, 31,
        "i8 fixture must have field_max = 31 steps"
    );
    let i8_kt_min_beta = i8_probe.kt_min_beta_f64;

    // 16-node complete graph with int32 couplings (scale = 1, field_max = 3001).
    let mut h_i32 = vec![0.0; n];
    h_i32[0] = 0.001;
    let j_i32: Vec<f64> = (0..edges.len())
        .map(|k| if k % 2 == 0 { 0.2 } else { -0.2 })
        .collect();
    let i32_graph = IsingGraph::new(h_i32, j_i32, edges.clone());

    // 16-node complete graph with oversized field_max (> MSA_KT_LEN - 2 = 4350):
    // scale = 1, |J| = 1.0 -> field_max = 15 * 1000 + 1 = 15,001.
    let mut h_big = vec![0.0; n];
    h_big[0] = 0.001;
    let j_big: Vec<f64> = (0..edges.len())
        .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let oversized_i32 = IsingGraph::new(h_big, j_big, edges);

    // (label, graph, expected_pipeline, beta, expect_kt_active, expect_sentinel, expect_uphill_and_downhill)
    let cases = [
        // True eligibility boundary: 5% below and 5% above `kt_min_beta_f64`.
        (
            "i8-below-kt-min-beta",
            &i8_graph,
            "msa_matrix_i8",
            0.95 * i8_kt_min_beta,
            false,
            false,
            false,
        ),
        (
            "i8-above-kt-min-beta",
            &i8_graph,
            "msa_matrix_i8",
            1.05 * i8_kt_min_beta,
            true,
            false,
            false,
        ),
        // Eligible moderate-beta rungs on i8 and i32 pipelines.
        (
            "i8-eligible",
            &i8_graph,
            "msa_matrix_i8",
            0.05_f64,
            true,
            false,
            true,
        ),
        (
            "i32-eligible",
            &i32_graph,
            "msa_matrix_int",
            0.05_f64,
            true,
            false,
            true,
        ),
        // True sentinel cutoffs: 0 < g_lim < field_max so moves with g > g_lim hit kt[kt_last] == 0.
        (
            "i8-sentinel",
            &i8_graph,
            "msa_matrix_i8",
            0.8_f64,
            true,
            true,
            false,
        ),
        (
            "i32-sentinel",
            &i32_graph,
            "msa_matrix_int",
            6.0_f64,
            true,
            true,
            false,
        ),
        // Oversized-table fallback: g_lim + 2 > kt_len.
        (
            "i32-oversized-fallback",
            &oversized_i32,
            "msa_matrix_int",
            0.05_f64,
            false,
            false,
            false,
        ),
    ];

    let seed = 17_u64;
    for (
        label,
        graph,
        expected_pipeline,
        beta,
        expect_kt_active,
        expect_sentinel,
        expect_uphill_and_downhill,
    ) in cases
    {
        let plan = dense_i32_kt_plan(&dev, graph, beta as f32);
        if expect_kt_active {
            assert!(
                plan.kt_last > 0,
                "{label}: expected kt_last > 0 (plan={plan:?})"
            );
            assert_eq!(
                plan.kt_last,
                u32::try_from(plan.g_lim + 1).unwrap(),
                "{label}: expected kt_last == g_lim + 1 (plan={plan:?})"
            );
            if expect_sentinel {
                assert!(
                    plan.g_lim > 0 && plan.g_lim < plan.field_max,
                    "{label}: expected true sentinel cutoff 0 < g_lim < field_max (plan={plan:?})"
                );
                assert!(
                    plan.kt_last <= u32::try_from(plan.field_max).unwrap(),
                    "{label}: expected kt_last <= field_max (plan={plan:?})"
                );
                match label {
                    "i8-sentinel" => {
                        assert_eq!(plan.g_lim, 7, "{label}: expected g_lim == 7");
                        assert_eq!(plan.kt_last, 8, "{label}: expected kt_last == 8");
                    }
                    "i32-sentinel" => {
                        assert_eq!(plan.g_lim, 981, "{label}: expected g_lim == 981");
                        assert_eq!(plan.kt_last, 982, "{label}: expected kt_last == 982");
                    }
                    _ => {}
                }
            }
        } else {
            assert_eq!(
                plan.kt_last, 0,
                "{label}: expected fallback kt_last == 0 (plan={plan:?})"
            );
        }

        for sweeps in [1_usize, 2, 4] {
            for reads in [64_usize, 128, 320, 1_024] {
                let p = SampleParams {
                    num_reads: reads,
                    num_sweeps: sweeps,
                    sweeps_per_beta: sweeps,
                    beta_range: Some((beta, beta)),
                    seed,
                    ..SampleParams::default()
                };
                let with_kt = run(
                    &dev,
                    graph,
                    &p,
                    dense(Tuning {
                        msa_weighted_lane: Some(MsaLane::I32),
                        msa_exact_neglog: false,
                        ..Tuning::default()
                    }),
                );
                let exact = run(
                    &dev,
                    graph,
                    &p,
                    dense(Tuning {
                        msa_weighted_lane: Some(MsaLane::I32),
                        msa_exact_neglog: true,
                        ..Tuning::default()
                    }),
                );
                assert_eq!(
                    with_kt.storage,
                    Storage::Dense,
                    "{label} sweeps={sweeps} reads={reads}"
                );
                assert_eq!(
                    with_kt.pipeline, expected_pipeline,
                    "{label} sweeps={sweeps} reads={reads}"
                );
                assert_eq!(
                    exact.pipeline, expected_pipeline,
                    "{label} sweeps={sweeps} reads={reads}"
                );
                assert_eq!(
                    exact.dense_kt_len, 0,
                    "{label} sweeps={sweeps} reads={reads}: msa_exact_neglog must encode kt_len == 0"
                );
                if expect_kt_active {
                    assert!(
                        with_kt.dense_kt_len > 0,
                        "{label} sweeps={sweeps} reads={reads}: encoder disabled kt table (dense_kt_len == 0)"
                    );
                    assert_eq!(
                        with_kt.dense_kt_len, plan.kt_len,
                        "{label} sweeps={sweeps} reads={reads}: encoded dense_kt_len mismatch"
                    );
                }

                let kt_spins = spins(&with_kt.reads);
                let exact_spins = spins(&exact.reads);
                assert_eq!(
                    kt_spins, exact_spins,
                    "{label} sweeps={sweeps} reads={reads}: kt table diverged from exact -ln(u)"
                );
                let distinct: BTreeSet<&Vec<i8>> = kt_spins.iter().collect();
                assert!(
                    distinct.len() >= 2,
                    "{label} sweeps={sweeps} reads={reads}: expected distinct trajectories, got {}",
                    distinct.len()
                );

                // On 1-sweep runs, verify non-trivial state transitions relative
                // to the exact kernel initial spins.
                if sweeps == 1 {
                    let init_spins: Vec<Vec<i8>> = (0..(reads / 32))
                        .flat_map(|w| {
                            let words = initial_words_for_word(seed, w as u32, n as u32);
                            (0..32).map(move |lane| {
                                (0..n)
                                    .map(|v| lane_spin(words[v], lane))
                                    .collect::<Vec<i8>>()
                            })
                        })
                        .collect();
                    assert_ne!(
                        kt_spins, init_spins,
                        "{label} sweeps=1 reads={reads}: spins stayed identical to initial state"
                    );
                    if expect_uphill_and_downhill && reads == 1_024 {
                        let mut uphill_net = 0_usize;
                        let mut downhill_net = 0_usize;
                        for (init_s, final_s) in init_spins.iter().zip(&kt_spins) {
                            let e0 = energy_milli(init_s, &graph.h, &graph.j, &graph.edges);
                            let e1 = energy_milli(final_s, &graph.h, &graph.j, &graph.edges);
                            if e1 > e0 {
                                uphill_net += 1;
                            } else if e1 < e0 {
                                downhill_net += 1;
                            }
                        }
                        assert!(
                            uphill_net > 0 && downhill_net > 0,
                            "{label} sweeps=1 reads={reads}: expected both uphill ({uphill_net}) and downhill ({downhill_net}) net transitions"
                        );
                    }
                    if expect_sentinel && reads == 1_024 {
                        let kept_any = kt_spins
                            .iter()
                            .zip(&init_spins)
                            .any(|(f, i)| f.iter().zip(i).any(|(a, b)| a == b));
                        assert!(
                            kept_any,
                            "{label} sweeps=1 reads={reads}: expected some spins to be rejected/retained under sentinel cutoff"
                        );
                    }
                }
            }
        }
    }
}

/// Real-GPU watchdog check: `max_chunk_us < 400_000` (400 ms) on large dense
/// weighted models at 320, 768, and 1,024 reads, including a `K_2000` case
/// whose sweep splits into colour-class parts.
#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "over 30 s in a debug build: run with --features long-tests"
)]
fn dense_msa_watchdog_max_chunk_under_400ms_at_large_reads() {
    let dev = MetalDevice::open(0).unwrap();
    let cases = [
        (
            "k1000-i8-f32",
            1_000_usize,
            Precision::Int8,
            Tuning::default(),
        ),
        (
            "k1000-i32-f32",
            1_000_usize,
            Precision::Int32,
            Tuning::default(),
        ),
        (
            "k1000-i32-lane",
            1_000_usize,
            Precision::Int32,
            Tuning {
                msa_weighted_lane: Some(MsaLane::I32),
                ..Tuning::default()
            },
        ),
        (
            "k1000-float",
            1_000_usize,
            Precision::Float32,
            Tuning::default(),
        ),
    ];
    for (label, nodes, precision, base_tuning) in cases {
        let (graph, _) = planted_complete(nodes, precision);
        for reads in [320_usize, 768, 1_024] {
            let p = params(reads, 16, 4, 13);
            let out = run(&dev, &graph, &p, dense(base_tuning));
            assert_eq!(out.storage, Storage::Dense, "{label} reads={reads}");
            assert_eq!(out.reads.len(), reads, "{label} reads={reads}");
            assert!(
                out.max_chunk_us < 400_000,
                "{label} reads={reads} ({}): max_chunk_us={} >= 400_000 (chunks={})",
                out.pipeline,
                out.max_chunk_us,
                out.plan.len()
            );
            writeln!(
                io::stdout().lock(),
                "watchdog {label} reads={reads} pipeline={} chunks={} max_chunk_us={}",
                out.pipeline,
                out.plan.len(),
                out.max_chunk_us
            )
            .unwrap();
        }
    }

    // K_2000 at 1,024 reads splits each sweep into colour-class parts.
    let (k2000, _) = planted_complete(2_000, Precision::Int32);
    let p = params(1_024, 2, 1, 13);
    let out = run(&dev, &k2000, &p, dense(Tuning::default()));
    assert_eq!(out.storage, Storage::Dense);
    assert_eq!(out.reads.len(), 1_024);
    assert!(
        out.plan.len() > 2,
        "expected K_2000 at 1,024 reads to split sweeps, got {} chunks",
        out.plan.len()
    );
    assert!(
        out.max_chunk_us < 400_000,
        "k2000-i32-f32 reads=1024 ({}): max_chunk_us={} >= 400_000 (chunks={})",
        out.pipeline,
        out.max_chunk_us,
        out.plan.len()
    );
    writeln!(
        io::stdout().lock(),
        "watchdog k2000-i32-f32 reads=1024 pipeline={} chunks={} max_chunk_us={}",
        out.pipeline,
        out.plan.len(),
        out.max_chunk_us
    )
    .unwrap();
}

/// Automatic MSA routing keeps a sparse high-degree hub graph on `Spill`
/// (`msa_unit_wide_spill`), sends dense `K_64` to `Dense`, falls back to
/// `Threadgroup` on a repeated coupler in `K_64`, and rejects the repeated
/// coupler under `force_dense`.
#[test]
fn msa_routes_sparse_hub_and_dense_complete_and_duplicate_fallback() {
    let dev = MetalDevice::open(0).unwrap();
    let p = SampleParams {
        num_reads: 64,
        num_sweeps: 8,
        sweeps_per_beta: 4,
        seed: 3,
        ..SampleParams::default()
    };

    // 20,000-node hub graph (degree-200 hub + ring, density ~0.0001).
    let mut hub_edges: Vec<(usize, usize)> = (1..=200).map(|i| (0, i)).collect();
    for i in 1..20_000 {
        let next = if i + 1 == 20_000 { 1 } else { i + 1 };
        hub_edges.push((i, next));
    }
    let hub_graph = IsingGraph::new(vec![0.0; 20_000], vec![1.0; hub_edges.len()], hub_edges);
    let hub_out = run(&dev, &hub_graph, &p, Tuning::default());
    assert_eq!(hub_out.reads.len(), 64);
    assert_eq!(hub_out.storage, Storage::Spill);
    assert_eq!(hub_out.pipeline, "msa_unit_wide_spill");

    // Clean K_64 routes automatically to Dense.
    let k64_edges: Vec<(usize, usize)> = (0..64)
        .flat_map(|u| ((u + 1)..64).map(move |v| (u, v)))
        .collect();
    let k64 = IsingGraph::new(vec![0.0; 64], vec![1.0; k64_edges.len()], k64_edges.clone());
    let k64_out = run(&dev, &k64, &p, Tuning::default());
    assert_eq!(k64_out.reads.len(), 64);
    assert_eq!(k64_out.storage, Storage::Dense);

    // K_64 with duplicate edge (0, 1) falls back to Threadgroup under auto
    // routing and fails with TooLarge when dense is forced.
    let mut dup_edges = k64_edges;
    dup_edges.push((0, 1));
    let k64_dup = IsingGraph::new(vec![0.0; 64], vec![1.0; dup_edges.len()], dup_edges);
    let dup_out = run(&dev, &k64_dup, &p, Tuning::default());
    assert_eq!(dup_out.reads.len(), 64);
    assert_eq!(dup_out.storage, Storage::Threadgroup);
    assert_eq!(dup_out.pipeline, "msa_unit_wide");

    let forced_err = sample_ising_tuned(&dev, &k64_dup, &p, Kernel::Msa, dense(Tuning::default()));
    assert!(
        matches!(
            forced_err,
            Err(quip_solver_metal::sampler::SampleError::TooLarge(_))
        ),
        "forced dense on repeated-coupler K_64 must return TooLarge, got {forced_err:?}"
    );
}

/// Self-loops add a spin-independent constant offset (`J_ii * s_i^2 = J_ii`)
/// to every configuration. Both automatic routing and `force_dense` strip
/// self-loops before kernel upload and fold their constant offset back into
/// `energy_milli` on readout.
#[test]
fn msa_self_loops_preserve_exact_energy_under_auto_and_forced_dense() {
    let dev = MetalDevice::open(0).unwrap();
    let n = 32usize;
    let mut base_edges = Vec::new();
    let mut base_j = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            base_edges.push((u, v));
            base_j.push(if (u + v) % 2 == 0 { 1.0 } else { -1.0 });
        }
    }
    let h: Vec<f64> = (0..n)
        .map(|i| if i % 3 == 0 { 0.5 } else { -0.25 })
        .collect();
    let clean = IsingGraph::new(h.clone(), base_j.clone(), base_edges.clone());

    let mut loop_edges = base_edges;
    let mut loop_j = base_j;
    loop_edges.push((0, 0));
    loop_j.push(2.5);
    loop_edges.push((7, 7));
    loop_j.push(-1.25);
    let with_loops = IsingGraph::new(h, loop_j, loop_edges);

    let p = SampleParams {
        num_reads: 64,
        num_sweeps: 16,
        sweeps_per_beta: 4,
        seed: 29,
        ..SampleParams::default()
    };

    for (label, tuning) in [
        ("auto", Tuning::default()),
        ("forced-dense", dense(Tuning::default())),
    ] {
        let out_clean = run(&dev, &clean, &p, tuning);
        let out_loops = run(&dev, &with_loops, &p, tuning);
        assert_eq!(out_loops.storage, Storage::Dense, "{label}: expected Dense");
        assert_eq!(out_clean.reads.len(), out_loops.reads.len());
        for (idx, (r_clean, r_loop)) in out_clean.reads.iter().zip(&out_loops.reads).enumerate() {
            assert_eq!(
                r_loop.energy_milli,
                quip_solver_core::quip_protocol::scoring::energy_milli(
                    &r_loop.spins,
                    &with_loops.h,
                    &with_loops.j,
                    &with_loops.edges,
                ),
                "{label} read {idx}: energy_milli must match exact host scoring with self-loops"
            );
            assert_eq!(
                r_loop.spins, r_clean.spins,
                "{label} read {idx}: self-loop stripping must preserve spin trajectories"
            );
            assert_eq!(
                r_loop.energy_milli - r_clean.energy_milli,
                1_250,
                "{label} read {idx}: self-loop constant offset must equal (+2.5 - 1.25) * 1000"
            );
        }
    }
}

/// Historical 256-read count used by the dense rate measurement and
/// whole-sweep regression below (dense MSA's read cap is 1,024).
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
