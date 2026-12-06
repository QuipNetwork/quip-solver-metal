// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The structural pre-screen score on canonical twisted-ice instances (CPU
//! only), and a measurement that writes the score parts of chain instances.

use quip_solver_conformance::families::{export_instances, reference_revision};
use quip_solver_core::ising_generators::{
    family::BaseTopology, ice::TWISTED_DIMER_V1, instance::Instance,
};
use quip_solver_metal::cluster::structure::{Structure, DEFAULT_WEIGHTS};
use quip_solver_metal::cluster::Model;
#[cfg(feature = "measurements")]
use std::fmt::Write as _;
#[cfg(feature = "measurements")]
use std::time::Instant;

fn structure(inst: &Instance) -> Structure {
    Structure::of(Model {
        h_milli: inst.h(),
        edges: inst.edges(),
        j_milli: inst.j(),
    })
}

/// The admitted instances of the conformance reference recipes for 24 nonces.
fn reference_instances() -> Vec<Instance> {
    let reference = reference_revision(TWISTED_DIMER_V1.family_id, 1).unwrap();
    let stored = quip_solver_conformance::topology(reference.topology).unwrap();
    let base = BaseTopology::new(stored.nodes, &stored.edges).unwrap();
    let nonces: Vec<[u8; 32]> = (1..=24u8).map(|b| [b; 32]).collect();
    reference
        .params
        .iter()
        .flat_map(|p| {
            export_instances(reference.contract, p, &base, &nonces)
                .into_iter()
                .flatten()
                .flatten()
        })
        .collect()
}

#[test]
fn the_score_is_a_weighted_sum_of_four_counts() {
    let instances = reference_instances();
    assert!(instances.len() >= 2, "the reference recipes admit salts");
    for inst in &instances {
        let s = structure(inst);
        let nodes = inst.node_ids().len();
        assert!(s.free <= nodes);
        assert!(s.tiled_pairs <= nodes / 2);
        assert!(s.f_mean.is_finite() && s.m2.is_finite());
        let expected = DEFAULT_WEIGHTS[0] * f64::from(u32::try_from(s.free).unwrap())
            + DEFAULT_WEIGHTS[1] * f64::from(u32::try_from(s.tiled_pairs).unwrap())
            + DEFAULT_WEIGHTS[2] * s.f_mean
            + DEFAULT_WEIGHTS[3] * s.m2;
        let total = s.score(&DEFAULT_WEIGHTS);
        assert!((total - expected).abs() < 1e-6, "{total} vs {expected}");
        // A screened-out salt reports the energy of its all-up state.
        let sum: i64 = inst.h().iter().chain(inst.j()).map(|&w| i64::from(w)).sum();
        assert_eq!(s.all_up_milli, sum);
    }
}

#[test]
fn the_score_is_deterministic_and_separates_salts() {
    let instances = reference_instances();
    let scores = || -> Vec<u64> {
        instances
            .iter()
            .map(|i| structure(i).score(&DEFAULT_WEIGHTS).to_bits())
            .collect()
    };
    assert_eq!(scores(), scores());
    let scores: Vec<f64> = instances
        .iter()
        .map(|i| structure(i).score(&DEFAULT_WEIGHTS))
        .collect();
    let low = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let high = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(high > low, "every salt scored {low}");
}

/// The label and nonce of one replay instance.
#[cfg(feature = "measurements")]
type Block = (String, [u8; 32]);

/// A replay file: `params <hex>`, `nodes ...`, `edges u,v ...`, and
/// `block <id> <energy> <target> <nonce hex>` lines, as `harness_instances`
/// in `tests/cluster_device.rs` reads them.
#[cfg(feature = "measurements")]
fn replay(path: &str) -> (Vec<u8>, BaseTopology, Vec<Block>) {
    let text = std::fs::read_to_string(path).unwrap();
    let hex = |h: &str| -> Vec<u8> {
        (0..h.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
            .collect()
    };
    let (mut params, mut nodes, mut edges, mut blocks) = (vec![], vec![], vec![], vec![]);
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
                blocks.push((fields[0].to_string(), hex(fields[3]).try_into().unwrap()));
            }
            _ => {}
        }
    }
    (params, BaseTopology::new(nodes, &edges).unwrap(), blocks)
}

/// Write one CSV row of score parts per instance to `STRUCTURE_OUT`: the
/// qblocks of the replay file `STRUCTURE_REPLAY`, then `STRUCTURE_RANDOM`
/// random nonces (default 2,000) of the same recipe and topology, labelled
/// `r<n>`. Generation and scoring run on `STRUCTURE_THREADS` threads
/// (default 8); the test prints the scoring rate.
#[cfg(feature = "measurements")]
#[test]
#[ignore = "measurement: about a minute of CPU"]
#[expect(clippy::print_stderr, reason = "report the scoring rate")]
fn structure_scores_of_a_replay() {
    let path = std::env::var("STRUCTURE_REPLAY").unwrap();
    let out = std::env::var("STRUCTURE_OUT").unwrap();
    let env = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let randoms = env("STRUCTURE_RANDOM", 2000);
    let threads = env("STRUCTURE_THREADS", 8);
    let (params, topology, mut blocks) = replay(&path);
    // SplitMix64 over a fixed seed, so reruns score the same random nonces.
    let mut state = 0x2026_1116_u64;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for r in 0..randoms {
        let mut nonce = [0u8; 32];
        for chunk in nonce.chunks_mut(8) {
            chunk.copy_from_slice(&next().to_le_bytes());
        }
        blocks.push((format!("r{r}"), nonce));
    }
    let started = Instant::now();
    let rows: Vec<Vec<String>> = std::thread::scope(|scope| {
        let workers: Vec<_> = blocks
            .chunks(blocks.len().div_ceil(threads))
            .map(|chunk| {
                let (params, topology) = (&params, &topology);
                scope.spawn(move || {
                    let mut rows = Vec::new();
                    let (mut generate_ns, mut score_ns) = (0u128, 0u128);
                    for (label, nonce) in chunk {
                        let t = Instant::now();
                        let inst = export_instances(&TWISTED_DIMER_V1, params, topology, &[*nonce])
                            .unwrap()
                            .remove(0);
                        generate_ns += t.elapsed().as_nanos();
                        let Ok(inst) = inst else {
                            continue;
                        };
                        let t = Instant::now();
                        let s = structure(&inst);
                        score_ns += t.elapsed().as_nanos();
                        rows.push(format!(
                            "{label},{},{},{},{},{},{},{}",
                            s.free,
                            s.tiled_pairs,
                            s.f_mean,
                            s.m2,
                            s.score(&DEFAULT_WEIGHTS),
                            s.all_up_milli,
                            inst.offset_milli()
                        ));
                    }
                    (rows, generate_ns, score_ns)
                })
            })
            .collect();
        let mut all = Vec::new();
        let (mut generate_ns, mut score_ns) = (0u128, 0u128);
        for w in workers {
            let (rows, g, s) = w.join().unwrap();
            all.push(rows);
            generate_ns += g;
            score_ns += s;
        }
        let n = blocks.len() as f64;
        eprintln!(
            "{} instances on {threads} threads in {:.1} s: generate {:.2} ms, score {:.2} ms per instance per thread",
            blocks.len(),
            started.elapsed().as_secs_f64(),
            generate_ns as f64 / n / 1e6,
            score_ns as f64 / n / 1e6,
        );
        all
    });
    let mut csv =
        String::from("label,free,tiled_pairs,f_mean,m2,score,all_up_milli,offset_milli\n");
    for row in rows.into_iter().flatten() {
        writeln!(csv, "{row}").unwrap();
    }
    std::fs::write(out, csv).unwrap();
}
