// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Cluster anneal on the Metal device: the host reference, chunking, the final
//! descent, and an Advantage2-size instance. Ports of the CUDA device tests.

use quip_solver_core::ising_generators::family::BaseTopology;
use quip_solver_core::ising_generators::ice::TWISTED_DIMER_V1;
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_metal::capacity::DeviceLimits;
use quip_solver_metal::cluster::device::{ClusterDevice, ClusterDeviceError, ClusterParams};
use quip_solver_metal::cluster::{Model, Motifs, PreparedGraph, Weights};

#[path = "support/cluster_fixture.rs"]
mod cluster_fixture;
#[path = "support/cluster_reference.rs"]
mod reference;

const WEIGHTS: [Weights; 3] = [
    Weights::FULL,
    Weights {
        tile_milli: 250,
        pair_milli: 250,
    },
    Weights {
        tile_milli: 1,
        pair_milli: 0,
    },
];

fn limits() -> DeviceLimits {
    DeviceLimits {
        memory_bytes: 1 << 30,
        max_buffer_bytes: 1 << 30,
    }
}

fn device() -> ClusterDevice {
    ClusterDevice::open(0).unwrap()
}

fn corner_sharing(weights: Weights) -> PreparedGraph {
    cluster_fixture::corner_sharing()
        .prepare_with_anneals(weights, &limits(), 32)
        .unwrap()
}

/// A canonical twisted-ice-dimer instance on the 4,577-node Advantage2 working
/// graph, in adjacency mode with `weak_milli` 62 and 256 pairs.
fn advantage2_instance() -> Instance {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for line in include_str!("fixtures/advantage2-system1.edges").lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let mut ends = line.split_whitespace().map(|x| x.parse::<u32>().unwrap());
        edges.push((ends.next().unwrap(), ends.next().unwrap()));
    }
    nodes.extend(0..4577_u32);
    let topology = BaseTopology::new(nodes, &edges).unwrap();
    let mut params = quip_solver_conformance::families::twisted::P_TWISTED_ADJ_W45_P6;
    params[22..24].copy_from_slice(&62_u16.to_le_bytes());
    params[30..34].copy_from_slice(&256_u32.to_le_bytes());
    quip_solver_conformance::families::export_instances(
        &TWISTED_DIMER_V1,
        &params,
        &topology,
        &[[9; 32]],
    )
    .unwrap()
    .remove(0)
    .unwrap()
}

fn advantage2(anneals: usize) -> PreparedGraph {
    PreparedGraph::from_instance(
        &advantage2_instance(),
        &TWISTED_DIMER_V1,
        Weights {
            tile_milli: 250,
            pair_milli: 250,
        },
        &limits(),
        anneals,
    )
    .unwrap()
}

/// Every single flip of every state leaves the energy no lower.
fn assert_local_minima(prepared: &PreparedGraph, states: &[Vec<i8>]) {
    for spins in states {
        let energy = prepared.energy(spins).unwrap();
        let mut moved = spins.clone();
        for node in 0..spins.len() {
            moved[node] *= -1;
            assert!(
                prepared.energy(&moved).unwrap() >= energy,
                "flipping node {node} lowers the energy"
            );
            moved[node] *= -1;
        }
    }
}

// Missing annealing, wrong residual signs, lost RNG, and omitted tail sweeps
// must disagree before final descent can hide their effects.
#[test]
fn sweeps_match_the_host_reference_before_final_descent() {
    let device = device();
    for weights in WEIGHTS {
        let p = corner_sharing(weights);
        for (sweeps, single_every, knee) in [(1, 0, false), (2, 1, false), (7, 2, true)] {
            for seed in [1, u64::MAX] {
                let q = ClusterParams {
                    sweeps,
                    single_every,
                    rounds: 3,
                    beta_min: 0.3,
                    beta_max: 4.0,
                    beta_knee: if knee { 1.2 } else { 0.0 },
                    knee_frac: if knee { 0.4 } else { 0.0 },
                    anneals: 4,
                    seed,
                    ladder: None,
                };
                let (expected, rng) = reference::run(&p, &q);
                let actual = device
                    .trace_for_test(&p, &q, false, None, &|| false)
                    .unwrap();
                assert_eq!(
                    actual.spins, expected,
                    "spins: {q:?}, {weights:?}, seed {seed}"
                );
                assert_eq!(actual.rng, rng, "RNG: {q:?}, {weights:?}, seed {seed}");
            }
        }
    }
}

// The same comparison where union-find is contended: the Advantage2 instance
// has thousands of tiles that share nodes, spread over all 512 threads. Each
// `(sweeps, single_every, rounds, seed)` keeps every reference decision more
// than 1e-5 from its threshold; most other seeds trip the reference's
// near-tie guard, which is not a mismatch. 4577 nodes fit the threadgroup
// kernel, so the device-memory kernel runs too.
#[test]
fn sweeps_match_the_host_reference_at_4577_nodes() {
    for device in [device(), ClusterDevice::open_with(0, false).unwrap()] {
        sweeps_match_at_4577_nodes(&device);
    }
}

fn sweeps_match_at_4577_nodes(device: &ClusterDevice) {
    let p = advantage2(4);
    for (sweeps, single_every, rounds, seed) in [
        (1, 0, 2, 2),
        (1, 0, 2, 4),
        (3, 1, 2, 4),
        (3, 1, 2, 5),
        (2, 1, 3, 1),
        (2, 2, 3, 4),
        (4, 2, 3, 33),
    ] {
        let q = ClusterParams {
            sweeps,
            single_every,
            rounds,
            beta_min: 0.3,
            beta_max: 4.0,
            anneals: 4,
            seed,
            ..ClusterParams::default()
        };
        let (expected, rng) = reference::run(&p, &q);
        let actual = device
            .trace_for_test(&p, &q, false, None, &|| false)
            .unwrap();
        assert_eq!(actual.spins, expected, "spins: {q:?}");
        assert_eq!(actual.rng, rng, "RNG: {q:?}");
    }
}

#[test]
fn chunked_and_unchunked_anneals_match() {
    let device = device();
    for weights in WEIGHTS {
        let p = corner_sharing(weights);
        let one_sweep = ClusterParams {
            sweeps: 32,
            rounds: 3,
            beta_knee: 3.0,
            knee_frac: 0.4,
            anneals: 32,
            seed: 7,
            ..ClusterParams::default()
        };
        // One sweep per command buffer, and one command buffer.
        let trace = |rate, descent| {
            device
                .trace_for_test(&p, &one_sweep, descent, Some(rate), &|| false)
                .unwrap()
        };
        let chunked = trace(1.0, false);
        let unchunked = trace(1e18, false);
        assert_eq!(chunked.chunks.len(), 32);
        assert!(chunked.chunks.iter().all(|c| c.sweeps == 1));
        assert_eq!(unchunked.chunks.len(), 1);
        assert_eq!(unchunked.chunks[0].sweeps, 32);
        assert_eq!(chunked.spins, unchunked.spins);
        assert_eq!(chunked.rng, unchunked.rng);
        // With the final descent, and through the production entry point.
        let a = trace(1.0, true).spins;
        assert_eq!(a, trace(1e18, true).spins);
        assert_eq!(a, device.anneal(&p, &one_sweep, &|| false).unwrap());
        assert_eq!(a, device.anneal(&p, &one_sweep, &|| false).unwrap());
    }
}

/// A ladder run keeps each command buffer inside one rung at that rung's
/// beta. One sweep per command buffer and one command buffer per rung give
/// the same state. A one-rung ladder equals the kernel schedule at that
/// constant beta.
#[test]
fn ladder_runs_match_across_chunking_and_a_constant_schedule() {
    use quip_solver_metal::cluster::device::BetaLadder;
    let device = device();
    for weights in WEIGHTS {
        let p = corner_sharing(weights);
        let ladder = ClusterParams {
            sweeps: 12,
            rounds: 3,
            anneals: 16,
            seed: 11,
            ladder: Some(BetaLadder {
                betas: vec![0.4, 1.1, 2.5],
                sweeps_per_beta: 4,
            }),
            ..ClusterParams::default()
        };
        let trace = |q: &ClusterParams, rate| {
            device
                .trace_for_test(&p, q, false, Some(rate), &|| false)
                .unwrap()
        };
        let chunked = trace(&ladder, 1.0);
        let per_rung = trace(&ladder, 1e18);
        assert_eq!(chunked.chunks.len(), 12);
        assert_eq!(
            per_rung.chunks.iter().map(|c| c.sweeps).collect::<Vec<_>>(),
            [4, 4, 4]
        );
        assert_eq!(chunked.spins, per_rung.spins);
        assert_eq!(chunked.rng, per_rung.rng);
        let one_rung = ClusterParams {
            sweeps: 4,
            ladder: Some(BetaLadder {
                betas: vec![1.1],
                sweeps_per_beta: 4,
            }),
            ..ladder.clone()
        };
        let constant = ClusterParams {
            beta_min: 1.1,
            beta_max: 1.1,
            ladder: None,
            ..one_rung.clone()
        };
        let a = trace(&one_rung, 1e18);
        let b = trace(&constant, 1e18);
        assert_eq!(a.spins, b.spins);
        assert_eq!(a.rng, b.rng);
        // A different rung order changes the anneal.
        let reversed = ClusterParams {
            ladder: Some(BetaLadder {
                betas: vec![2.5, 1.1, 0.4],
                sweeps_per_beta: 4,
            }),
            ..ladder.clone()
        };
        assert_ne!(trace(&reversed, 1e18).rng, per_rung.rng);
    }
}

#[test]
fn the_final_descent_reaches_a_local_minimum() {
    // Tiny anneals reach the exhaustive ground state.
    let device = device();
    for weights in WEIGHTS {
        let p = corner_sharing(weights);
        let ground = (0..256_u32)
            .map(|bits| {
                let s: Vec<i8> = (0..8)
                    .map(|i| if bits >> i & 1 == 0 { 1 } else { -1 })
                    .collect();
                p.energy(&s).unwrap()
            })
            .min()
            .unwrap();
        let q = ClusterParams {
            sweeps: 32,
            anneals: 32,
            seed: 1,
            ..ClusterParams::default()
        };
        let states = device.anneal(&p, &q, &|| false).unwrap();
        assert_eq!(states.len(), 32);
        assert!(states.iter().all(|s| s.len() == 8));
        assert_local_minima(&p, &states);
        assert_eq!(
            states.iter().map(|s| p.energy(s).unwrap()).min(),
            Some(ground)
        );
    }
    // More than ten strides of the 512-thread node loops, an odd spin count,
    // a knee, and no periodic single-spin sweeps: only the descent relaxes.
    let mut edges = vec![(4, 5500), (3, 5500)];
    let mut couplings = vec![-1000, 300];
    for first in 0..4 {
        for second in first + 1..4 {
            edges.push((first, second));
            couplings.push(1000);
        }
    }
    let mut weak = 17_u32;
    for u in 5..5500_u32 {
        edges.push((u, u + 1));
        weak = weak.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        couplings.push(if weak >> 16 & 1 == 0 { 300 } else { -300 });
    }
    let p = PreparedGraph::new(
        &Model {
            h_milli: &vec![0; 5501],
            edges: &edges,
            j_milli: &couplings,
        },
        &Motifs {
            tiles: &[[0, 1, 2, 3]],
            gauges: &[[1; 4]],
            pairs: &[(4, 5500)],
        },
        Weights {
            tile_milli: 250,
            pair_milli: 250,
        },
        &limits(),
        4,
    )
    .unwrap();
    let q = ClusterParams {
        sweeps: 5,
        single_every: 0,
        rounds: 3,
        beta_knee: 3.0,
        knee_frac: 0.4,
        anneals: 4,
        seed: u64::MAX,
        ..ClusterParams::default()
    };
    let before = device
        .trace_for_test(&p, &q, false, Some(1.0), &|| false)
        .unwrap();
    let after = device
        .trace_for_test(&p, &q, true, Some(1.0), &|| false)
        .unwrap();
    assert_eq!(after.spins.len(), 4);
    assert_ne!(before.spins, after.spins, "the descent changed nothing");
    assert_local_minima(&p, &after.spins);
    // Descent passes follow the five sweeps, one command buffer each.
    assert!(after.chunks.len() > 5);
    assert!(after.chunks[5..].iter().all(|c| c.sweeps == 0));
    assert_eq!(after.spins, device.anneal(&p, &q, &|| false).unwrap());
}

#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "over 10 s in a debug build: run with --features long-tests"
)]
fn a_4577_node_instance_runs() {
    let device = device();
    let p = advantage2(8);
    assert_eq!(p.original_graph().num_nodes(), 4577);
    let q = ClusterParams {
        sweeps: 64,
        anneals: 8,
        seed: 3,
        ..ClusterParams::default()
    };
    let states = device.anneal(&p, &q, &|| false).unwrap();
    assert_eq!(states.len(), 8);
    assert!(states
        .iter()
        .all(|s| s.len() == 4577 && s.iter().all(|&v| v == 1 || v == -1)));
    assert_local_minima(&p, &states);
    // Cancellation before the first command buffer returns no reads.
    assert!(matches!(
        device.anneal(&p, &q, &|| true),
        Err(ClusterDeviceError::Cancelled)
    ));
}

#[test]
fn stop_between_command_buffers_cancels() {
    let device = device();
    let p = advantage2(8);
    let q = ClusterParams {
        sweeps: 1024,
        anneals: 8,
        seed: 3,
        ..ClusterParams::default()
    };
    // `stop` runs once before allocation and once before each command
    // buffer: `sweep_chunks` sweep windows, then the descent passes.
    let calls = std::cell::Cell::new(0_usize);
    let counted = || {
        calls.set(calls.get() + 1);
        false
    };
    let full = device.trace_for_test(&p, &q, true, None, &counted).unwrap();
    let sweep_chunks = full.chunks.iter().filter(|c| c.sweeps > 0).count();
    let passes = full.chunks.len() - sweep_chunks;
    assert!(sweep_chunks >= 2, "{sweep_chunks} sweep chunks");
    assert!(passes >= 2, "{passes} descent passes");
    assert_eq!(calls.get(), 1 + full.chunks.len());
    // True before the second sweep chunk, then before the second pass.
    for stop_at in [3, 1 + sweep_chunks + 2] {
        let calls = std::cell::Cell::new(0_usize);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() == stop_at
        };
        assert!(
            matches!(
                device.anneal(&p, &q, &stop),
                Err(ClusterDeviceError::Cancelled)
            ),
            "stop at call {stop_at}"
        );
        assert_eq!(calls.get(), stop_at);
    }
}

#[test]
fn the_two_word_generator_has_full_period() {
    // The step is linear over GF(2) on 64 state bits. It has period 2^64 - 1
    // when its matrix T satisfies T^(2^64-1) = I and T^((2^64-1)/p) != I for
    // each prime p of 2^64 - 1 = 3 * 5 * 17 * 257 * 641 * 65537 * 6700417.
    type Matrix = [u64; 64];
    fn apply(m: &Matrix, v: u64) -> u64 {
        (0..64).fold(
            0,
            |out, bit| {
                if v >> bit & 1 == 1 {
                    out ^ m[bit]
                } else {
                    out
                }
            },
        )
    }
    fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
        // Column `bit` of a * b is a applied to column `bit` of b.
        std::array::from_fn(|bit| apply(a, b[bit]))
    }
    fn power(m: &Matrix, mut e: u64) -> Matrix {
        let mut result: Matrix = std::array::from_fn(|bit| 1 << bit);
        let mut base = *m;
        while e > 0 {
            if e & 1 == 1 {
                result = multiply(&result, &base);
            }
            base = multiply(&base, &base);
            e >>= 1;
        }
        result
    }
    let step: Matrix = std::array::from_fn(|bit| {
        let v = 1_u64 << bit;
        let mut s = [v as u32, (v >> 32) as u32];
        reference::next(&mut s);
        u64::from(s[0]) | u64::from(s[1]) << 32
    });
    let identity: Matrix = std::array::from_fn(|bit| 1 << bit);
    assert_eq!(power(&step, u64::MAX), identity);
    for p in [3, 5, 17, 257, 641, 65_537, 6_700_417] {
        assert_ne!(
            power(&step, u64::MAX / p),
            identity,
            "order divides 2^64-1 / {p}"
        );
    }
}

/// Measure GPU time per command buffer at the Advantage2 size, with the
/// production chunk plan. Run:
/// `cargo test --release --test cluster_device -- --ignored --nocapture cluster_chunks`
#[test]
#[ignore = "measurement: several seconds of GPU time per anneal count"]
#[expect(clippy::print_stderr, reason = "report measured chunk times")]
fn cluster_chunks_stay_under_the_ceiling() {
    let device = device();
    let mut worst = 0.0_f64;
    for anneals in [1, 8, 32, 64, 128, 256] {
        let p = advantage2(anneals);
        let q = ClusterParams {
            sweeps: 4096,
            anneals,
            seed: 5,
            ..ClusterParams::default()
        };
        let trace = device
            .trace_for_test(&p, &q, true, None, &|| false)
            .unwrap();
        let sweeps: Vec<_> = trace.chunks.iter().filter(|c| c.sweeps > 0).collect();
        let max = sweeps.iter().map(|c| c.gpu_ms).fold(0.0, f64::max);
        let ratio = sweeps
            .iter()
            .map(|c| c.gpu_ms / c.planned_ms)
            .fold(0.0, f64::max);
        let descent = trace
            .chunks
            .iter()
            .filter(|c| c.sweeps == 0)
            .map(|c| c.gpu_ms)
            .fold(0.0, f64::max);
        eprintln!(
            "anneals {anneals}: {} sweep chunks of {} sweeps, max {max:.1} ms, \
             measured/planned {ratio:.3}, {} descent passes, max {descent:.2} ms",
            sweeps.len(),
            sweeps[0].sweeps,
            trace.chunks.len() - sweeps.len(),
        );
        worst = worst.max(max).max(descent);
    }
    assert!(worst < 400.0, "a chunk measured {worst:.1} ms");
}

/// Compare the production chunk plan at 256 anneals across cluster schedules.
#[test]
#[ignore = "measurement: thousands of Advantage2 sweeps per schedule"]
#[expect(clippy::print_stderr, reason = "report measured chunk times")]
fn cluster_chunks_on_other_schedules() {
    let device = device();
    let prepared = advantage2(256);
    let mut worst = 0.0_f64;
    for (rounds, single_every) in [(2, 1), (8, 0), (1, 0)] {
        let params = ClusterParams {
            sweeps: 4096,
            anneals: 256,
            seed: 5,
            rounds,
            single_every,
            ..ClusterParams::default()
        };
        let trace = device
            .trace_for_test(&prepared, &params, false, None, &|| false)
            .unwrap();
        let chunks: Vec<_> = trace.chunks.iter().filter(|c| c.sweeps > 0).collect();
        let max = chunks.iter().map(|c| c.gpu_ms).fold(0.0, f64::max);
        let ratio = chunks
            .iter()
            .map(|c| c.gpu_ms / c.planned_ms)
            .fold(0.0, f64::max);
        eprintln!(
            "rounds {rounds}, single_every {single_every}: {} chunks of {} sweeps, max {max:.1} ms, measured/planned {ratio:.3}",
            chunks.len(),
            chunks[0].sweeps,
        );
        worst = worst.max(max);
    }
    assert!(worst < 400.0, "a chunk measured {worst:.1} ms");
}

/// Wall time of one production family job: 256 reads at 2,048 sweeps, one
/// sweep per beta (the session default), on the Advantage2 instance with
/// full weights, as `quip-metal-otsuka` runs it.
#[test]
#[ignore = "measurement: several seconds of GPU time"]
#[expect(clippy::print_stderr, reason = "report the measured job time")]
fn a_production_family_job_time() {
    let device = device();
    let instance = advantage2_instance();
    let params = quip_solver_core::SampleParams {
        num_reads: 256,
        num_sweeps: 2048,
        seed: 3,
        ..Default::default()
    };
    let q = quip_solver_metal::cluster::sampler::cluster_params(&params).unwrap();
    let p =
        PreparedGraph::from_instance(&instance, &TWISTED_DIMER_V1, Weights::FULL, &limits(), 256)
            .unwrap();
    let started = std::time::Instant::now();
    let trace = device
        .trace_for_test(&p, &q, true, None, &|| false)
        .unwrap();
    let wall = started.elapsed().as_secs_f64();
    let gpu: f64 = trace.chunks.iter().map(|c| c.gpu_ms).sum::<f64>() / 1000.0;
    let sweeps = trace.chunks.iter().filter(|c| c.sweeps > 0).count();
    eprintln!(
        "256 reads, 2048 sweeps: {} command buffers ({sweeps} sweep, {} descent), \
         wall {wall:.2} s, GPU {gpu:.2} s, {:.3} ms wall per buffer",
        trace.chunks.len(),
        trace.chunks.len() - sweeps,
        wall * 1000.0 / trace.chunks.len() as f64,
    );
}

/// The canonical parameters of the chain's dimer1200 family: Zephyr z(12, 4),
/// `weak_milli` 62 and 1200 pairs. The same bytes as `DIMER_1200_PARAMS` in
/// the coordinator's chain seed.
const DIMER_1200_PARAMS: [u8; 34] = [
    0x01, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x02, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04,
    0x03, 0x00, 0x02, 0x00, 0x00, 0x00, 0x3e, 0x00, 0x04, 0x00, 0x04, 0x00, 0x00, 0x00, 0xb0, 0x04,
    0x00, 0x00,
];

/// A dimer1200 instance on the live Zephyr z(12, 4) graph at `nonce`, the
/// graph the chain registers dimer1200 on.
fn dimer1200_instance(nonce: [u8; 32]) -> Instance {
    let stored =
        quip_solver_conformance::topology("../topologies/zephyr-z12t4-live.bin.gz").unwrap();
    let topology = BaseTopology::new(stored.nodes, &stored.edges).unwrap();
    quip_solver_conformance::families::export_instances(
        &TWISTED_DIMER_V1,
        &DIMER_1200_PARAMS,
        &topology,
        &[nonce],
    )
    .unwrap()
    .remove(0)
    .unwrap()
}

/// A replay file: the family parameters, the topology, and the label and
/// nonce of each qblock.
struct Replay {
    params: Vec<u8>,
    topology: BaseTopology,
    blocks: Vec<(String, [u8; 32])>,
}

/// Read the replay file at `path`. The file holds a
/// `params <hex>` line, a `nodes` line, an `edges` line of `u,v` pairs, and
/// one `block <id> <winning energy> <target> <nonce hex>` line per qblock.
fn replay(path: &str) -> Replay {
    let text = std::fs::read_to_string(path).unwrap();
    let (mut params, mut nodes, mut edges, mut blocks) = (vec![], vec![], vec![], vec![]);
    let hex = |h: &str| -> Vec<u8> {
        (0..h.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
            .collect()
    };
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("params") => params = hex(words.next().unwrap()),
            Some("nodes") => nodes = words.map(|w| w.parse::<u32>().unwrap()).collect(),
            Some("edges") => {
                edges = words
                    .map(|w| {
                        let (u, v) = w.split_once(',').unwrap();
                        (u.parse::<u32>().unwrap(), v.parse::<u32>().unwrap())
                    })
                    .collect();
            }
            Some("block") => {
                let fields: Vec<&str> = words.collect();
                let nonce: [u8; 32] = hex(fields[3]).try_into().unwrap();
                let label = format!(
                    "qblock {} winner {} target {}",
                    fields[0], fields[1], fields[2]
                );
                blocks.push((label, nonce));
            }
            _ => {}
        }
    }
    Replay {
        params,
        topology: BaseTopology::new(nodes, &edges).unwrap(),
        blocks,
    }
}

/// The instances of `dimer1200_energy_by_sweeps`: three dimer1200 nonces, or,
/// when `OTSUKA_QBLOCKS` names a replay file, the chain instance of each
/// qblock in it.
fn harness_instances() -> Vec<(String, Instance)> {
    let Ok(path) = std::env::var("OTSUKA_QBLOCKS") else {
        return (1..=3_u8)
            .map(|n| (format!("dimer1200 nonce {n}"), dimer1200_instance([n; 32])))
            .collect();
    };
    let Replay {
        params,
        topology,
        blocks,
    } = replay(&path);
    let nonces: Vec<[u8; 32]> = blocks.iter().map(|(_, n)| *n).collect();
    let instances = quip_solver_conformance::families::export_instances(
        &TWISTED_DIMER_V1,
        &params,
        &topology,
        &nonces,
    )
    .unwrap();
    blocks
        .into_iter()
        .zip(instances)
        .map(|((label, _), instance)| (label, instance.unwrap()))
        .collect()
}

/// Best and median energy, and GPU time, of one production-shaped job per
/// sweep count: the schedule from `cluster_params` and the final descent, as
/// `quip-metal-otsuka` runs it. The instances are three dimer1200 nonces, or
/// the qblocks in the replay file that `OTSUKA_QBLOCKS` names.
/// `OTSUKA_SWEEPS` and `OTSUKA_READS` override the arms, `OTSUKA_WEIGHTS`
/// (`tile,pair`) the bond weights, `OTSUKA_BETA` (`hot,cold`) the beta
/// range, `OTSUKA_KNEE` (`beta,fraction`) the schedule knee, and
/// `OTSUKA_ROUNDS` and `OTSUKA_SINGLE` the job's `rounds` and `single_every`.
/// `OTSUKA_DUMP` names a directory for the best spins of each job.
/// `OTSUKA_SEED_OFFSETS` adds each listed offset to the job seed, and
/// `OTSUKA_ARMS` runs several environment settings on each job.
#[test]
#[ignore = "measurement: minutes of GPU time"]
#[expect(clippy::print_stderr, reason = "report the measured energies")]
fn dimer1200_energy_by_sweeps() {
    let device = device();
    let list = |name: &str, default: &str| -> Vec<usize> {
        std::env::var(name)
            .unwrap_or_else(|_| default.to_string())
            .split(',')
            .map(|x| x.trim().parse().unwrap())
            .collect()
    };
    let sweep_arms = list("OTSUKA_SWEEPS", "256,1024,4096,16384");
    let read_arms = list("OTSUKA_READS", "64");
    let seed_offsets: Vec<u64> = list("OTSUKA_SEED_OFFSETS", "0")
        .into_iter()
        .map(|o| o as u64)
        .collect();
    // `OTSUKA_ARMS`: arms separated by `|`, each `name` or
    // `name:VAR=value+VAR=value`. Every job runs each arm in turn with its
    // variables set, so arms see the same load and seeds.
    let arms: Vec<(String, Vec<(String, String)>)> = std::env::var("OTSUKA_ARMS")
        .unwrap_or_else(|_| "base".to_string())
        .split('|')
        .map(|arm| {
            let (name, vars) = arm.split_once(':').unwrap_or((arm, ""));
            let vars = vars
                .split('+')
                .filter(|v| !v.is_empty())
                .map(|v| {
                    let (k, x) = v.split_once('=').unwrap();
                    (k.to_string(), x.to_string())
                })
                .collect();
            (name.to_string(), vars)
        })
        .collect();
    for (nonce_byte, (label, instance)) in (1_u8..).zip(harness_instances()) {
        eprintln!("=== {label}");
        let strong_edges = instance.j().iter().filter(|j| j.abs() >= 1000).count();
        eprintln!(
            "nonce {nonce_byte}: {} nodes, {} edges, {strong_edges} strong edges",
            instance.node_ids().len(),
            instance.edges().len(),
        );
        for &reads in &read_arms {
            let mut jobs = Vec::new();
            for &sweeps in &sweep_arms {
                for &seed_offset in &seed_offsets {
                    for (arm, vars) in &arms {
                        jobs.push((sweeps, seed_offset, arm, vars));
                    }
                }
            }
            for (sweeps, seed_offset, arm, vars) in jobs {
                for (name, value) in vars {
                    std::env::set_var(name, value);
                }
                // An arm may set its own job shape.
                let arm_env = |name: &str, default: usize| {
                    std::env::var(name).map_or(default, |v| v.trim().parse().unwrap())
                };
                let reads = arm_env("OTSUKA_ARM_READS", reads);
                let sweeps = arm_env("OTSUKA_ARM_SWEEPS", sweeps);
                let weights = std::env::var("OTSUKA_WEIGHTS").map_or(Weights::FULL, |v| {
                    let (tile, pair) = v.split_once(',').unwrap();
                    Weights {
                        tile_milli: tile.trim().parse().unwrap(),
                        pair_milli: pair.trim().parse().unwrap(),
                    }
                });
                let p = PreparedGraph::from_instance(
                    &instance,
                    &TWISTED_DIMER_V1,
                    weights,
                    &limits(),
                    reads,
                )
                .unwrap();
                let beta_range = std::env::var("OTSUKA_BETA").ok().map(|v| {
                    let (hot, cold) = v.split_once(',').unwrap();
                    (hot.trim().parse().unwrap(), cold.trim().parse().unwrap())
                });
                let params = quip_solver_core::SampleParams {
                    num_reads: reads,
                    num_sweeps: sweeps,
                    seed: u64::from(nonce_byte) * 1000 + sweeps as u64 + seed_offset,
                    beta_range,
                    ..Default::default()
                };
                let mut q = quip_solver_metal::cluster::sampler::cluster_params(&params).unwrap();
                if let Ok(v) = std::env::var("OTSUKA_ROUNDS") {
                    q.rounds = v.parse().unwrap();
                }
                if let Ok(v) = std::env::var("OTSUKA_SINGLE") {
                    q.single_every = v.parse().unwrap();
                }
                if let Ok(v) = std::env::var("OTSUKA_KNEE") {
                    let (beta, frac) = v.split_once(',').unwrap();
                    q.beta_knee = beta.trim().parse().unwrap();
                    q.knee_frac = frac.trim().parse().unwrap();
                    eprintln!("  knee: beta {} at fraction {}", q.beta_knee, q.knee_frac);
                }
                eprintln!("  rounds {} single_every {}", q.rounds, q.single_every);
                match q.ladder.as_ref() {
                    Some(ladder) => eprintln!(
                        "  ladder: {} betas from {} to {}, {} sweeps each",
                        ladder.betas.len(),
                        ladder.betas[0],
                        ladder.betas[ladder.betas.len() - 1],
                        ladder.sweeps_per_beta,
                    ),
                    None => eprintln!(
                        "  curve: beta {} to {} over {} sweeps",
                        q.beta_min, q.beta_max, q.sweeps
                    ),
                }
                let started = std::time::Instant::now();
                let trace = device
                    .trace_for_test(&p, &q, true, None, &|| false)
                    .unwrap();
                let wall = started.elapsed().as_secs_f64();
                let gpu: f64 = trace.chunks.iter().map(|c| c.gpu_ms).sum::<f64>() / 1000.0;
                let mut energies: Vec<i64> =
                    trace.spins.iter().map(|s| p.energy(s).unwrap()).collect();
                energies.sort_unstable();
                // Split the best read into the strong layer (|J| = 1000: tiles
                // and pairs) and the weak layer, so a gap reads as defects or
                // as an unsettled weak layer.
                let best = trace
                    .spins
                    .iter()
                    .min_by_key(|s| p.energy(s).unwrap())
                    .unwrap();
                if let Ok(dir) = std::env::var("OTSUKA_DUMP") {
                    let text: Vec<String> = best.iter().map(ToString::to_string).collect();
                    std::fs::write(
                        format!("{dir}/nonce{nonce_byte}_{sweeps}_{arm}_{seed_offset}.s"),
                        text.join(" "),
                    )
                    .unwrap();
                }
                let (mut strong, mut weak) = (0_i64, 0_i64);
                for (&(u, v), &j) in instance.edges().iter().zip(instance.j()) {
                    let term =
                        i64::from(j) * i64::from(best[u as usize]) * i64::from(best[v as usize]);
                    if j.abs() >= 1000 {
                        strong += term;
                    } else {
                        weak += term;
                    }
                }
                eprintln!("  best split: strong {strong} weak {weak}");
                eprintln!(
                    "nonce {nonce_byte} reads {reads} sweeps {sweeps}: best {} median {} \
                     offset {} wall {wall:.3} s GPU {gpu:.3} s arm {arm} seed {seed_offset} \
                     strong {strong}",
                    energies[0],
                    energies[energies.len() / 2],
                    instance.offset_milli(),
                );
                for (name, _) in vars {
                    std::env::remove_var(name);
                }
            }
        }
    }
}

/// Where the time of one stage-0 screen goes, and how many screens per second
/// the pipeline reaches at several thread counts: instance generation from a
/// nonce, `PreparedGraph` construction, a 64-sweep anneal of 16 reads, and
/// rescoring. `OTSUKA_SCREENS` sets the nonces per thread count.
#[test]
#[ignore = "measurement: seconds of GPU time"]
#[expect(clippy::print_stderr, reason = "report the measured costs")]
fn screen_pipeline_cost() {
    use std::time::Instant;
    let device = device();
    let count: usize = std::env::var("OTSUKA_SCREENS").map_or(64, |v| v.parse().unwrap());
    let stored =
        quip_solver_conformance::topology("../topologies/zephyr-z12t4-live.bin.gz").unwrap();
    let topology = BaseTopology::new(stored.nodes, &stored.edges).unwrap();
    let nonce = |i: usize| -> [u8; 32] {
        let mut n = [7_u8; 32];
        n[..8].copy_from_slice(&(i as u64).to_le_bytes());
        n
    };
    let generate = |i: usize| -> Instance {
        quip_solver_conformance::families::export_instances(
            &TWISTED_DIMER_V1,
            &DIMER_1200_PARAMS,
            &topology,
            &[nonce(i)],
        )
        .unwrap()
        .remove(0)
        .unwrap()
    };
    let weights = Weights {
        tile_milli: 250,
        pair_milli: 250,
    };
    let screen = |instance: &Instance, seed: u64| -> [f64; 3] {
        let t = Instant::now();
        let p = PreparedGraph::from_instance(instance, &TWISTED_DIMER_V1, weights, &limits(), 16)
            .unwrap();
        let prepare = t.elapsed().as_secs_f64();
        let params = quip_solver_core::SampleParams {
            num_reads: 16,
            num_sweeps: 1_048_576,
            seed,
            ..Default::default()
        };
        let mut q = quip_solver_metal::cluster::sampler::cluster_params(&params).unwrap();
        q.sweeps = 64;
        q.anneals = 16;
        let t = Instant::now();
        let spins = device.anneal(&p, &q, &|| false).unwrap();
        let anneal = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let best = spins.iter().map(|s| p.energy(s).unwrap()).min().unwrap();
        assert!(best < 0);
        [prepare, anneal, t.elapsed().as_secs_f64()]
    };
    let t = Instant::now();
    let instances: Vec<Instance> = (0..count).map(generate).collect();
    eprintln!(
        "generate: {:.1} ms per nonce",
        1e3 * t.elapsed().as_secs_f64() / count as f64
    );
    let mut sum = [0.0; 3];
    for (i, instance) in instances.iter().enumerate() {
        let c = screen(instance, i as u64);
        for k in 0..3 {
            sum[k] += c[k];
        }
    }
    eprintln!(
        "one thread: prepare {:.1} ms, anneal {:.1} ms, score {:.1} ms per nonce",
        1e3 * sum[0] / count as f64,
        1e3 * sum[1] / count as f64,
        1e3 * sum[2] / count as f64,
    );
    for threads in [1, 2, 4, 8, 16, 32] {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let t = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    screen(&instances[i], i as u64);
                });
            }
        });
        eprintln!(
            "{threads} threads: {:.1} screens per second",
            count as f64 / t.elapsed().as_secs_f64()
        );
    }
}

/// Measurement: where one screen anneal spends its wall time. For
/// `OTSUKA_SCREENS` dimer1200 nonces it runs the anneal of each screen stage
/// shape (`sweeps` × `reads`) on one thread and reports the command buffers,
/// the greedy passes among them, their GPU time, and the wall time.
#[test]
#[ignore = "measurement: seconds of GPU time"]
#[expect(clippy::print_stderr, reason = "report the measured costs")]
fn screen_anneal_breakdown() {
    use std::time::Instant;
    let device = device();
    let count: usize = std::env::var("OTSUKA_SCREENS").map_or(32, |v| v.parse().unwrap());
    let weights = Weights {
        tile_milli: 250,
        pair_milli: 250,
    };
    let instances: Vec<Instance> = (0..count)
        .map(|i| {
            let mut n = [7_u8; 32];
            n[..8].copy_from_slice(&(i as u64).to_le_bytes());
            dimer1200_instance(n)
        })
        .collect();
    let prepared: Vec<PreparedGraph> = instances
        .iter()
        .map(|i| {
            PreparedGraph::from_instance(i, &TWISTED_DIMER_V1, weights, &limits(), 16).unwrap()
        })
        .collect();
    for (sweeps, reads) in [(64, 4), (64, 16), (1024, 16), (4096, 16)] {
        let (mut wall, mut gpu, mut buffers, mut passes, mut pass_gpu) = (0.0, 0.0, 0, 0, 0.0);
        for (i, p) in prepared.iter().enumerate() {
            let q = ClusterParams {
                sweeps,
                anneals: reads,
                seed: i as u64,
                beta_min: 1.0,
                beta_max: 40.0,
                beta_knee: 5.0,
                knee_frac: 0.8,
                ..ClusterParams::default()
            };
            let t = Instant::now();
            let trace = device.trace_for_test(p, &q, true, None, &|| false).unwrap();
            wall += t.elapsed().as_secs_f64();
            buffers += trace.chunks.len();
            for c in &trace.chunks {
                gpu += c.gpu_ms;
                if c.sweeps == 0 {
                    passes += 1;
                    pass_gpu += c.gpu_ms;
                }
            }
        }
        let per = count as f64;
        eprintln!(
            "{sweeps} sweeps x {reads} reads: wall {:.1} ms, GPU {:.1} ms ({:.1} ms in greedy \
             passes), {:.1} command buffers, {:.1} greedy passes",
            1e3 * wall / per,
            gpu / per,
            pass_gpu / per,
            buffers as f64 / per,
            passes as f64 / per,
        );
    }
}

/// Measurement: how a full anneal and the screens share the GPU. One thread
/// runs 40 reads of `OTSUKA_DEEP_SWEEPS` sweeps, as a full anneal does, while
/// `k` threads run screens in a loop: 64 sweeps of 4 reads, and every 43rd
/// screen also 1,024 sweeps of 16 reads, the share that passes the first
/// stage at z 2. Reports the sweeps per second of the full anneal and the
/// screens per second for each `k` of `OTSUKA_SCREEN_THREADS`.
#[test]
#[ignore = "measurement: minutes of GPU time"]
#[expect(clippy::print_stderr, reason = "report the measured rates")]
fn full_anneal_and_screens_share_the_gpu() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;
    let device = device();
    let deep_sweeps: usize =
        std::env::var("OTSUKA_DEEP_SWEEPS").map_or(16_384, |v| v.parse().unwrap());
    let arms: Vec<usize> = std::env::var("OTSUKA_SCREEN_THREADS")
        .unwrap_or_else(|_| "0,2,6,10,16".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let weights = Weights {
        tile_milli: 250,
        pair_milli: 250,
    };
    let prepared: Vec<PreparedGraph> = (0..16_u64)
        .map(|i| {
            let mut n = [7_u8; 32];
            n[..8].copy_from_slice(&i.to_le_bytes());
            PreparedGraph::from_instance(
                &dimer1200_instance(n),
                &TWISTED_DIMER_V1,
                weights,
                &limits(),
                40,
            )
            .unwrap()
        })
        .collect();
    let curve = |sweeps, anneals, seed| ClusterParams {
        sweeps,
        anneals,
        seed,
        beta_min: 1.0,
        beta_max: 40.0,
        beta_knee: 5.0,
        knee_frac: 0.8,
        ..ClusterParams::default()
    };
    for &threads in &arms {
        let done = AtomicBool::new(false);
        let screens = AtomicUsize::new(0);
        let mut seconds = 0.0;
        std::thread::scope(|scope| {
            for t in 0..threads {
                let (done, screens, device, prepared) = (&done, &screens, &device, &prepared);
                scope.spawn(move || {
                    let mut i = t;
                    while !done.load(Ordering::Relaxed) {
                        let p = &prepared[i % prepared.len()];
                        device
                            .anneal(p, &curve(64, 4, i as u64), &|| false)
                            .unwrap();
                        if i % 43 == 0 {
                            device
                                .anneal(p, &curve(1024, 16, i as u64), &|| false)
                                .unwrap();
                        }
                        screens.fetch_add(1, Ordering::Relaxed);
                        i += threads;
                    }
                });
            }
            let t = Instant::now();
            if deep_sweeps > 0 {
                device
                    .anneal(&prepared[0], &curve(deep_sweeps, 40, 99), &|| false)
                    .unwrap();
            } else {
                std::thread::sleep(std::time::Duration::from_secs(10));
            }
            seconds = t.elapsed().as_secs_f64();
            done.store(true, Ordering::Relaxed);
        });
        eprintln!(
            "{threads} screen threads: full anneal {:.0} sweeps per second, {:.1} screens per \
             second",
            deep_sweeps as f64 / seconds,
            screens.load(Ordering::Relaxed) as f64 / seconds,
        );
    }
}

/// Measurement: the screen statistics of winning qblocks and random salts,
/// one CSV row per trial, for comparing screen designs offline. A trial
/// runs 64 sweeps of 4 reads (the first screen). Every winner trial, and
/// every random salt whose first-screen median is 2 standard deviations
/// below the random mean, also runs 256 sweeps of 4 reads and 1,024 sweeps
/// of 16 reads. The first 8 reads of a 16-read anneal are the 8-read anneal
/// of the same seed, so one anneal gives both medians.
///
/// `OTSUKA_QBLOCKS` names the replay file; its `w` blocks are the winners
/// and its parameters generate the random salts. `OTSUKA_PROFILE_RANDOM`
/// random salts and `OTSUKA_PROFILE_SEEDS` seeds per winner run on
/// `OTSUKA_PROFILE_THREADS` threads. Rows go to `OTSUKA_PROFILE_OUT`.
#[test]
#[ignore = "measurement: minutes of GPU time"]
#[expect(clippy::print_stderr, reason = "report progress")]
fn screen_design_profile() {
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let env =
        |name: &str, default: usize| std::env::var(name).map_or(default, |v| v.parse().unwrap());
    let randoms = env("OTSUKA_PROFILE_RANDOM", 2000);
    let seeds = env("OTSUKA_PROFILE_SEEDS", 8);
    let threads = env("OTSUKA_PROFILE_THREADS", 16);
    let out = std::env::var("OTSUKA_PROFILE_OUT").unwrap();
    let device = device();
    let weights = Weights {
        tile_milli: 250,
        pair_milli: 250,
    };
    let Replay {
        params, topology, ..
    } = replay(&std::env::var("OTSUKA_QBLOCKS").unwrap());
    let winners: Vec<(String, Instance)> = harness_instances()
        .into_iter()
        .filter(|(label, _)| label.starts_with("qblock w"))
        .collect();
    let prepare = |instance: &Instance| {
        PreparedGraph::from_instance(instance, &TWISTED_DIMER_V1, weights, &limits(), 16).unwrap()
    };
    // Sorted energies of one anneal on the production curve.
    let energies = |p: &PreparedGraph, sweeps: usize, reads: usize, seed: u64| -> Vec<i64> {
        let q = ClusterParams {
            sweeps,
            anneals: reads,
            seed,
            beta_min: 1.0,
            beta_max: 40.0,
            beta_knee: 5.0,
            knee_frac: 0.8,
            ..ClusterParams::default()
        };
        device
            .anneal(p, &q, &|| false)
            .unwrap()
            .iter()
            .map(|s| p.energy(s).unwrap())
            .collect()
    };
    let median = |e: &[i64]| {
        let mut e = e.to_vec();
        e.sort_unstable();
        e[e.len() / 2]
    };
    let mix = |seed: u64, stage: u64| seed ^ 0x5c4e_e7a1_0b5e_ed00_u64.wrapping_mul(stage + 1);
    let later = |p: &PreparedGraph, seed: u64| -> String {
        let b = energies(p, 256, 4, mix(seed, 1));
        let d = energies(p, 1024, 16, mix(seed, 2));
        let mut row = format!(",{},{},{}", median(&b), median(&d[..8]), median(&d));
        for e in &d {
            let _ = write!(row, ",{e}");
        }
        row
    };
    let pool = |count: usize, work: &(dyn Fn(usize) + Sync)| {
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    work(i);
                });
            }
        });
    };
    // First screen of every random salt.
    let first: Mutex<Vec<(usize, i64)>> = Mutex::new(Vec::new());
    let random_instance = |i: usize| -> Instance {
        let mut nonce = [0x5a_u8; 32];
        nonce[..8].copy_from_slice(&(i as u64).to_le_bytes());
        quip_solver_conformance::families::export_instances(
            &TWISTED_DIMER_V1,
            &params,
            &topology,
            &[nonce],
        )
        .unwrap()
        .remove(0)
        .unwrap()
    };
    pool(randoms, &|i| {
        let p = prepare(&random_instance(i));
        let a = median(&energies(&p, 64, 4, mix(i as u64, 0)));
        first.lock().unwrap().push((i, a));
    });
    let first = first.into_inner().unwrap();
    let mean = first.iter().map(|&(_, a)| a as f64).sum::<f64>() / first.len() as f64;
    let sd = (first
        .iter()
        .map(|&(_, a)| (a as f64 - mean).powi(2))
        .sum::<f64>()
        / first.len() as f64)
        .sqrt();
    eprintln!(
        "{} random salts: first screen mean {mean:.0} sd {sd:.0}",
        first.len()
    );
    let rows: Mutex<Vec<String>> = Mutex::new(Vec::new());
    pool(first.len(), &|k| {
        let (i, a) = first[k];
        let mut row = format!("r,{i},0,{a}");
        if (a as f64 - mean) / sd <= -2.0 {
            row += &later(&prepare(&random_instance(i)), i as u64);
        }
        rows.lock().unwrap().push(row);
    });
    eprintln!("random salts done");
    let prepared: Vec<PreparedGraph> = winners.iter().map(|(_, i)| prepare(i)).collect();
    pool(winners.len() * seeds, &|k| {
        let (w, s) = (k / seeds, k % seeds);
        let seed = 0x7777_0000_u64 + (k as u64) * 0x9e37_79b9;
        let p = &prepared[w];
        let a = median(&energies(p, 64, 4, mix(seed, 0)));
        let label = winners[w].0.split_whitespace().nth(1).unwrap();
        let row = format!("w,{label},{s},{a}") + &later(p, seed);
        rows.lock().unwrap().push(row);
    });
    std::fs::write(out, rows.into_inner().unwrap().join("\n") + "\n").unwrap();
}
