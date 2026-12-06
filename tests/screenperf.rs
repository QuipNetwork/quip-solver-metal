// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Reproducible CPU funnel measurements and canonical equivalence checks.

#[path = "support/structure_reference.rs"]
mod reference;

#[cfg(feature = "measurements")]
use quip_solver_core::ising_generators::{
    descriptor::{admit, params_digest, AdvertisedLimits},
    family::{admit_topology, generate_instance},
    ice::TWISTED_DIMER_V1,
};
#[cfg(feature = "measurements")]
use quip_solver_metal::cluster::calibrate::Replay;
use quip_solver_metal::cluster::{structure::Structure, Model};
#[cfg(feature = "measurements")]
use std::hint::black_box;
use std::sync::Barrier;
#[cfg(feature = "measurements")]
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex,
};
#[cfg(feature = "measurements")]
use std::time::Instant;

#[cfg(feature = "measurements")]
fn replay() -> Replay {
    let path = std::env::var("SCREENPERF_REPLAY").expect("set SCREENPERF_REPLAY to a replay file");
    Replay::parse(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn nonce(index: usize) -> [u8; 32] {
    let mut x = index as u64 ^ 0x53c4_ee98_d71b_2906;
    let mut nonce = [0; 32];
    for word in nonce.as_chunks_mut::<8>().0 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    nonce
}

#[cfg(feature = "measurements")]
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |s| s.parse().unwrap())
}

#[cfg(feature = "measurements")]
#[test]
#[ignore = "phase profile on an external replay"]
#[expect(clippy::print_stderr, reason = "requested phase timings")]
fn profile_structure() {
    let replay = replay();
    let nonces: Vec<_> = (0..240).map(nonce).collect();
    let instances = quip_solver_conformance::families::export_instances(
        &TWISTED_DIMER_V1,
        &replay.params,
        &replay.topology,
        &nonces,
    )
    .unwrap();
    let mut total = [0; 5];
    for inst in instances {
        let inst = inst.unwrap();
        let (score, phases) = reference::Structure::profiled(Model {
            h_milli: inst.h(),
            edges: inst.edges(),
            j_milli: inst.j(),
        });
        black_box(score);
        for (sum, ns) in total.iter_mut().zip(phases) {
            *sum += ns;
        }
    }
    eprintln!(
        "reference phases ms [strong adjacency, pairs, tiles, weak adjacency and f_mean, m2]: {:?}",
        total.map(|ns| ns as f64 / nonces.len() as f64 / 1e6)
    );
}

#[cfg(feature = "measurements")]
#[test]
#[ignore = "CPU throughput measurement on an external replay"]
#[expect(clippy::print_stderr, reason = "requested benchmark timings")]
fn screen_funnel_throughput() {
    let replay = replay();
    let contracts = [TWISTED_DIMER_V1];
    let digest = params_digest(&replay.params);
    let admitted = admit(
        &contracts,
        TWISTED_DIMER_V1.family_id.as_bytes(),
        1,
        &replay.params,
        &digest,
    )
    .unwrap();
    let bounds = admit_topology(
        &admitted,
        &replay.topology,
        replay.topology.order_digest(),
        &AdvertisedLimits::default(),
    )
    .unwrap();
    let threads = setting("SCREENPERF_THREADS", 1);
    let count = setting("SCREENPERF_COUNT", 2400);
    let original = std::env::var("SCREENPERF_ORIGINAL").is_ok();
    let stats = Mutex::new(reference::ScreenStats::default());
    let next = AtomicUsize::new(0);
    let ready = Barrier::new(threads + 1);
    let barrier = Barrier::new(threads + 1);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    // Warm each worker before the synchronized timed interval.
                    for i in 0..4 {
                        let inst =
                            generate_instance(&admitted, &replay.topology, &bounds, nonce(i))
                                .unwrap();
                        let model = Model {
                            h_milli: inst.h(),
                            edges: inst.edges(),
                            j_milli: inst.j(),
                        };
                        if original {
                            black_box(reference::Structure::of(model));
                        } else {
                            black_box(Structure::of(model));
                        }
                    }
                    ready.wait();
                    barrier.wait();
                    let (mut generation, mut scoring, mut n) = (0u128, 0u128, 0usize);
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        let start = Instant::now();
                        // FamilyLease::generate repeats descriptor admission per salt.
                        let admitted = admit(
                            &contracts,
                            TWISTED_DIMER_V1.family_id.as_bytes(),
                            1,
                            &replay.params,
                            &digest,
                        )
                        .unwrap();
                        let inst =
                            generate_instance(&admitted, &replay.topology, &bounds, nonce(i))
                                .unwrap();
                        generation += start.elapsed().as_nanos();
                        let model = Model {
                            h_milli: inst.h(),
                            edges: inst.edges(),
                            j_milli: inst.j(),
                        };
                        let start = Instant::now();
                        let score = if original {
                            reference::Structure::of(model).score(&reference::DEFAULT_WEIGHTS)
                        } else {
                            Structure::of(model).score(&reference::DEFAULT_WEIGHTS)
                        };
                        let (z, seen) = stats.lock().unwrap().score(
                            (inst.h().len(), inst.edges().len(), 0),
                            (score * 1000.0).round() as i64,
                        );
                        black_box(seen < 256 || z <= -1.5);
                        scoring += start.elapsed().as_nanos();
                        n += 1;
                    }
                    (generation, scoring, n)
                })
            })
            .collect();
        ready.wait();
        let start = Instant::now();
        barrier.wait();
        let (mut generation, mut scoring, mut total) = (0u128, 0u128, 0usize);
        for worker in workers {
            let (g, s, n) = worker.join().unwrap();
            generation += g;
            scoring += s;
            total += n;
        }
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(total, count);
        eprintln!("screenperf original={original} threads={threads} count={total} seconds={seconds:.6} generate_ms={:.6} structure_ms={:.6} salts_per_second={:.3}", generation as f64 / count as f64 / 1e6, scoring as f64 / count as f64 / 1e6, count as f64 / seconds);
        if std::env::var("SCREENPERF_ASSERT_TARGETS").is_ok() {
            assert!(
                generation as f64 / count as f64 / 1e6 < 5.0,
                "generation target"
            );
            assert!(
                scoring as f64 / count as f64 / 1e6 <= 1.0,
                "structural scoring target"
            );
        }
    });
}

fn assert_structure(model: Model<'_>) {
    let expected = reference::Structure::of(model);
    let actual = Structure::of(model);
    assert_eq!(actual.free, expected.free);
    assert_eq!(actual.tiled_pairs, expected.tiled_pairs);
    assert_eq!(actual.all_up_milli, expected.all_up_milli);
    for (name, actual, expected) in [
        ("f_mean", actual.f_mean, expected.f_mean),
        ("m2", actual.m2, expected.m2),
    ] {
        assert!(
            (actual - expected).abs() <= expected.abs() * 1e-9,
            "{name}: {actual} != {expected}"
        );
    }
}

#[cfg(feature = "measurements")]
#[test]
#[ignore = "2,000 replay nonces against the original scorer"]
#[expect(clippy::print_stderr, reason = "requested correctness counts")]
fn structure_matches_original_on_replay() {
    let replay = replay();
    let mut nonces: Vec<_> = replay.winners.iter().map(|w| w.nonce).collect();
    nonces.extend((nonces.len()..2000).map(nonce));
    let instances = quip_solver_conformance::families::export_instances(
        &TWISTED_DIMER_V1,
        &replay.params,
        &replay.topology,
        &nonces,
    )
    .unwrap();
    for inst in instances {
        let inst = inst.unwrap();
        assert_structure(Model {
            h_milli: inst.h(),
            edges: inst.edges(),
            j_milli: inst.j(),
        });
    }
    eprintln!(
        "structure parity: {} nonces, including {} winners",
        nonces.len(),
        replay.winners.len()
    );
}

#[cfg(feature = "measurements")]
#[test]
#[ignore = "10,000 complete canonical instance comparisons on an external replay"]
#[expect(clippy::print_stderr, reason = "requested correctness counts")]
fn generation_matches_canonical_on_replay() {
    let replay = replay();
    let contracts = [TWISTED_DIMER_V1];
    let digest = params_digest(&replay.params);
    let admitted = admit(
        &contracts,
        TWISTED_DIMER_V1.family_id.as_bytes(),
        1,
        &replay.params,
        &digest,
    )
    .unwrap();
    let bounds = admit_topology(
        &admitted,
        &replay.topology,
        replay.topology.order_digest(),
        &AdvertisedLimits::default(),
    )
    .unwrap();
    let mut nonces: Vec<_> = replay.winners.iter().map(|w| w.nonce).collect();
    nonces.extend((nonces.len()..10000).map(nonce));
    // Generation stays in the canonical crate. Check all instance fields,
    // including metadata and digests, against conformance exports in batches.
    for batch in nonces.chunks(24) {
        let expected = quip_solver_conformance::families::export_instances(
            &TWISTED_DIMER_V1,
            &replay.params,
            &replay.topology,
            batch,
        )
        .unwrap();
        for (&nonce, expected) in batch.iter().zip(expected) {
            let actual = generate_instance(&admitted, &replay.topology, &bounds, nonce).unwrap();
            assert_eq!(actual, expected.unwrap());
        }
    }
    eprintln!(
        "generation parity: {} nonces, including {} winners",
        nonces.len(),
        replay.winners.len()
    );
}

#[test]
fn structure_matches_original_on_concurrent_small_graphs() {
    // Shuffled edge order, gauges, extra cliques, disconnected nodes, zero
    // couplings, and pairs that become part of a clique exercise inference.
    let start = Barrier::new(4);
    std::thread::scope(|scope| {
        for worker in 0..4 {
            let start = &start;
            scope.spawn(move || {
                start.wait();
                for seed in worker * 16..(worker + 1) * 16 {
                    let bytes = nonce(seed);
                    let h = [0; 10];
                    let mut edges = Vec::new();
                    let mut j = Vec::new();
                    for a in 0..10u32 {
                        for b in a + 1..10 {
                            let choice = bytes[(a * 10 + b) as usize % 32];
                            if choice.is_multiple_of(5) {
                                continue;
                            }
                            edges.push((a, b));
                            j.push([1000, -1000, 45, -45, 62, -62, 0][choice as usize % 7]);
                        }
                    }
                    if seed % 2 == 0 {
                        edges.reverse();
                        j.reverse();
                    }
                    assert_structure(Model {
                        h_milli: &h,
                        edges: &edges,
                        j_milli: &j,
                    });
                    for weight in &mut j {
                        if weight.unsigned_abs() != 1000 {
                            *weight = weight.signum() * 45;
                        }
                    }
                    assert_structure(Model {
                        h_milli: &h,
                        edges: &edges,
                        j_milli: &j,
                    });
                }
            });
        }
    });
}

fn tile_model(tiles: &[[u32; 4]], extra: &[(u32, u32, i32)]) -> (Vec<(u32, u32)>, Vec<i32>) {
    let mut model = std::collections::BTreeMap::new();
    for tile in tiles {
        for a in 0..4 {
            for b in a + 1..4 {
                model.insert((tile[a].min(tile[b]), tile[a].max(tile[b])), 1000);
            }
        }
    }
    for &(a, b, weight) in extra {
        assert!(model.insert((a.min(b), a.max(b)), weight).is_none());
    }
    model.into_iter().unzip()
}

#[test]
fn overlapping_tiles_and_changed_gauges_match_original() {
    let h = [0; 10];
    for second in [[0, 4, 5, 6], [0, 1, 4, 5], [0, 1, 2, 4]] {
        let (mut edges, mut j) = tile_model(
            &[[0, 1, 2, 3], second],
            &[(3, 4, 45), (1, 8, -1000), (2, 8, 45)],
        );
        for iteration in 0..8 {
            assert_structure(Model {
                h_milli: &h,
                edges: &edges,
                j_milli: &j,
            });
            for (&(a, b), weight) in edges.iter().zip(&mut j) {
                if (a + b) % 2 != 0 {
                    *weight = -*weight;
                }
                if weight.unsigned_abs() != 1000 {
                    *weight = weight.signum() * if iteration % 2 == 0 { 62 } else { 45 };
                }
            }
            if iteration % 2 == 0 {
                edges.reverse();
                j.reverse();
            }
            for edge in &mut edges {
                *edge = (edge.1, edge.0);
            }
        }
    }
}

#[test]
fn integer_fits_cancel_exactly_to_zero() {
    let h = [0; 9];
    let (edges, j) = tile_model(
        &[[0, 1, 2, 3], [0, 4, 5, 6]],
        &[
            (1, 8, -1000),
            (2, 8, 45),
            (3, 8, -45),
            (1, 4, 45),
            (1, 5, -45),
        ],
    );
    let model = Model {
        h_milli: &h,
        edges: &edges,
        j_milli: &j,
    };
    assert_structure(model);
    let score = Structure::of(model);
    assert_eq!(score.f_mean, 0.0);
    assert_eq!(score.m2, 0.0);
}

#[test]
fn membership_overflow_and_repeated_representatives_match_original() {
    let h = [0; 16];
    let (edges, j) = tile_model(
        &[
            [0, 1, 2, 3],
            [0, 4, 5, 6],
            [0, 7, 8, 9],
            [0, 10, 11, 12],
            [0, 13, 14, 15],
        ],
        &[(1, 4, 45), (1, 13, 45)],
    );
    assert_structure(Model {
        h_milli: &h,
        edges: &edges,
        j_milli: &j,
    });
    let h = [0; 6];
    let (edges, j) = tile_model(&[[2, 3, 4, 5]], &[(0, 2, -1000), (0, 3, -1000), (0, 4, 45)]);
    assert_structure(Model {
        h_milli: &h,
        edges: &edges,
        j_milli: &j,
    });
    // Same edge count and order, with the repeated representative removed.
    let mut j = j;
    j[1] = 45;
    assert_structure(Model {
        h_milli: &h,
        edges: &edges,
        j_milli: &j,
    });
}
