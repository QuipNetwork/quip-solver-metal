// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Metal GPU integration tests for `TorusSampler` (`kernels/torus.metal`).

use quip_solver_core::quip_protocol::scoring::energy_milli;
use quip_solver_core::{IsingGraph, SampleError, SampleParams, Sampler};
use quip_solver_metal::capacity::DeviceLimits;
use quip_solver_metal::torus::{
    chunk_sweeps_for_colours, edge_colouring, TorusSampler, TorusStorage, TORUS_ADAPT,
};
use std::collections::BTreeSet;
use std::io::{self, Write};
use std::process::{Command, Stdio};

fn make_2d_torus(side: usize, field_mag: f64, seed: u64) -> IsingGraph {
    let n = side * side;
    let mut edges = Vec::with_capacity(2 * n);
    let mut j = Vec::with_capacity(2 * n);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let idx = |r: usize, c: usize| (r % side) * side + (c % side);
    for r in 0..side {
        for c in 0..side {
            edges.push((idx(r, c), idx(r, c + 1)));
            j.push(if next_u64() & 1 == 0 { 1.0 } else { -1.0 });
            edges.push((idx(r, c), idx(r + 1, c)));
            j.push(if next_u64() & 1 == 0 { 1.0 } else { -1.0 });
        }
    }
    let h = if field_mag == 0.0 {
        vec![0.0; n]
    } else {
        (0..n)
            .map(|_| match next_u64() % 3 {
                0 => -field_mag,
                1 => 0.0,
                _ => field_mag,
            })
            .collect()
    };
    IsingGraph::new(h, j, edges)
}

fn make_ring(n: usize) -> IsingGraph {
    let edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
    let j = vec![-1.0; n];
    let h: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 0.25 } else { -0.25 })
        .collect();
    IsingGraph::new(h, j, edges)
}

fn make_star(n: usize) -> IsingGraph {
    let edges: Vec<(usize, usize)> = (1..n).map(|v| (0, v)).collect();
    let j = vec![-1.0; edges.len()];
    let h = vec![0.1; n];
    IsingGraph::new(h, j, edges)
}

fn make_advantage2_graph(seed: u64) -> IsingGraph {
    let edges: Vec<(usize, usize)> = include_str!("fixtures/advantage2-system1.edges")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace().map(|t| t.parse::<usize>().unwrap());
            (it.next().unwrap(), it.next().unwrap())
        })
        .collect();
    let n = 4_577usize;
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_sign = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        if (z ^ (z >> 31)) & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    };
    let h: Vec<f64> = (0..n).map(|_| 0.25 * next_sign()).collect();
    let j: Vec<f64> = (0..edges.len()).map(|_| next_sign()).collect();
    IsingGraph::new(h, j, edges)
}

#[test]
fn finds_ground_state_with_fields_and_is_deterministic() {
    let edges = vec![
        (0, 1),
        (1, 2),
        (2, 0),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 3),
        (0, 5),
        (1, 4),
    ];
    let j = vec![1.0, 1.0, 1.0, -0.5, 0.75, 1.0, -1.0, 0.25, 0.5];
    let h = vec![0.3, -0.2, 0.0, 0.1, -0.4, 0.25];
    let graph = IsingGraph::new(h.clone(), j.clone(), edges.clone());
    let best = (0..1u32 << 6)
        .map(|m| {
            let s: Vec<i8> = (0..6)
                .map(|i| if (m >> i) & 1 == 1 { 1 } else { -1 })
                .collect();
            energy_milli(&s, &h, &j, &edges)
        })
        .min()
        .unwrap();

    let sampler = TorusSampler::open(0).unwrap();
    let params = SampleParams {
        num_reads: 64,
        num_sweeps: 2_000,
        seed: 7,
        ..SampleParams::default()
    };
    let a = sampler.sample(&graph, &params).unwrap();
    assert_eq!(a.len(), 64);
    assert_eq!(a.iter().map(|r| r.energy_milli).min(), Some(best));

    let b = sampler.sample(&graph, &params).unwrap();
    assert_eq!(
        a.iter().map(|r| &r.spins).collect::<Vec<_>>(),
        b.iter().map(|r| &r.spins).collect::<Vec<_>>(),
        "same seed must produce identical reads"
    );
}

#[test]
fn shared_and_global_storage_match_on_2d_torus() {
    let mut sampler = TorusSampler::open(0).unwrap();

    // Without fields: Shared vs Global AND all widths (< 32, == 32, > 32)
    // must match bit-identically because edge classes and DWT are width-invariant.
    let graph_no_h = make_2d_torus(16, 0.0, 42);
    assert_eq!(
        sampler.storage_for(graph_no_h.num_nodes()),
        TorusStorage::Shared
    );
    for num_reads in [64usize, 37] {
        let params = SampleParams {
            num_reads,
            num_sweeps: 1_000,
            seed: 19,
            ..SampleParams::default()
        };

        sampler.force_width = Some(256);
        sampler.force_storage = Some(TorusStorage::Shared);
        let reference = sampler.sample(&graph_no_h, &params).unwrap();

        for width in [1usize, 2, 4, 8, 16, 32, 96, 256] {
            sampler.force_width = Some(width);
            for storage in [TorusStorage::Shared, TorusStorage::Global] {
                sampler.force_storage = Some(storage);
                let got = sampler.sample(&graph_no_h, &params).unwrap();
                assert_eq!(reference.len(), got.len());
                for (i, (a, b)) in reference.iter().zip(&got).enumerate() {
                    assert_eq!(
                        a.energy_milli, b.energy_milli,
                        "no-field energy mismatch on read {i} (reads={num_reads}, width={width}, storage={storage:?})"
                    );
                    assert_eq!(
                        a.spins, b.spins,
                        "no-field spin mismatch on read {i} (reads={num_reads}, width={width}, storage={storage:?})"
                    );
                }
            }
        }

        // With fields: exercises the per-trial torque reduction. For every width
        // (< 32 sub-SIMD, == 32 single-SIMD, > 32 multi-SIMD including 96),
        // Shared (1 trial/TG) and Global (multiple trials/TG, including
        // partially filled groups at 37 reads) must match bit-identically.
        let graph_with_h = make_2d_torus(16, 0.25, 43);
        for width in [1usize, 2, 4, 8, 16, 32, 96, 256] {
            sampler.force_width = Some(width);
            sampler.force_storage = Some(TorusStorage::Shared);
            let smem = sampler.sample(&graph_with_h, &params).unwrap();

            sampler.force_storage = Some(TorusStorage::Global);
            let global = sampler.sample(&graph_with_h, &params).unwrap();

            assert_eq!(smem.len(), global.len());
            for (i, (a, b)) in smem.iter().zip(&global).enumerate() {
                assert_eq!(
                    a.energy_milli, b.energy_milli,
                    "field energy mismatch on read {i} (reads={num_reads}, width={width})"
                );
                assert_eq!(
                    a.spins, b.spins,
                    "field spin mismatch on read {i} (reads={num_reads}, width={width})"
                );
            }
        }
    }
}

#[test]
fn reads_stay_distinct_and_solve_2d_torus_with_and_without_fields() {
    let sampler = TorusSampler::open(0).unwrap();
    for field_mag in [0.0, 0.25] {
        let graph = make_2d_torus(32, field_mag, 99);
        let params = SampleParams {
            num_reads: 64,
            num_sweeps: 2_000,
            seed: 11,
            ..SampleParams::default()
        };
        let res = sampler.sample(&graph, &params).unwrap();
        assert_eq!(res.len(), 64);
        let unique: BTreeSet<&[i8]> = res.iter().map(|r| r.spins.as_slice()).collect();
        assert!(
            unique.len() >= 32,
            "expected diverse reads on 32x32 torus (h={field_mag}), got {}",
            unique.len()
        );
        // Ground energy per spin on a 2D +-J torus is near -1.40; 2,000 sweeps
        // reliably reach below -1.25 per spin (-1,250 milli per spin).
        let best = res.iter().map(|r| r.energy_milli).min().unwrap();
        let threshold = -1_250 * i64::try_from(graph.num_nodes()).unwrap();
        assert!(
            best < threshold,
            "unexpectedly weak energy {best} (threshold {threshold}) for h={field_mag}"
        );
        for r in &res {
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
            );
        }
    }
}

#[test]
fn solves_complete_graph_past_degree_64_and_edgeless_graphs() {
    let mut sampler = TorusSampler::open(0).unwrap();

    // Ferromagnetic K_80 (degree 79 > 64): aligned spins achieve -3,160,000 milli.
    let n = 80usize;
    let mut edges = Vec::new();
    let mut j = Vec::new();
    for a in 0..n {
        for b in (a + 1)..n {
            edges.push((a, b));
            j.push(-1.0);
        }
    }
    let k80 = IsingGraph::new(vec![0.0; n], j, edges);
    let params = SampleParams {
        num_reads: 32,
        num_sweeps: 500,
        seed: 3,
        ..SampleParams::default()
    };
    let res = sampler.sample(&k80, &params).unwrap();
    let n_i64 = i64::try_from(n).unwrap();
    let expected = -(n_i64 * (n_i64 - 1) / 2) * 1000;
    assert_eq!(res.iter().map(|r| r.energy_milli).min(), Some(expected));

    // Edgeless field-only graph: all spins align opposite to h.
    let edgeless = IsingGraph::new(vec![1.0, -2.0, 0.5, -0.5], Vec::new(), Vec::new());
    let res_e = sampler.sample(&edgeless, &params).unwrap();
    assert_eq!(res_e.iter().map(|r| r.energy_milli).min(), Some(-4000));

    // Boundary shapes: n == 0, n == 1, num_reads == 0, num_sweeps == 0.
    let empty_graph = IsingGraph::new(Vec::new(), Vec::new(), Vec::new());
    let res_empty = sampler.sample(&empty_graph, &params).unwrap();
    assert_eq!(res_empty.len(), 32);
    assert!(res_empty
        .iter()
        .all(|r| r.spins.is_empty() && r.energy_milli == 0));

    let single = IsingGraph::new(vec![1.5], Vec::new(), Vec::new());
    let res_one = sampler
        .sample(
            &single,
            &SampleParams {
                num_reads: 8,
                num_sweeps: 0,
                seed: 1,
                ..SampleParams::default()
            },
        )
        .unwrap();
    assert_eq!(res_one.len(), 8);
    for r in &res_one {
        assert_eq!(r.spins.len(), 1);
        assert_eq!(
            r.energy_milli,
            energy_milli(&r.spins, &single.h, &single.j, &single.edges)
        );
    }
    assert_eq!(res_one.iter().map(|r| r.energy_milli).min(), Some(-1500));

    let zero_reads = sampler
        .sample(
            &single,
            &SampleParams {
                num_reads: 0,
                num_sweeps: 10,
                seed: 1,
                ..SampleParams::default()
            },
        )
        .unwrap();
    assert!(zero_reads.is_empty());

    // Capacity check refuses when device limits are too small before allocation.
    sampler.limits = DeviceLimits {
        memory_bytes: 64,
        max_buffer_bytes: 64,
    };
    let err = sampler.sample(&k80, &params).unwrap_err();
    assert!(matches!(err, SampleError::Capacity), "got {err:?}");
}

#[test]
fn multi_chunk_launches_match_single_launch() {
    let graph = make_2d_torus(16, 0.2, 77);
    let mut sampler = TorusSampler::open(0).unwrap();
    let params = SampleParams {
        num_reads: 32,
        num_sweeps: 1_000,
        seed: 5,
        ..SampleParams::default()
    };
    for storage in [TorusStorage::Shared, TorusStorage::Global] {
        sampler.force_storage = Some(storage);
        let single = sampler
            .sample_with_chunk(&graph, &params, Some(1_000))
            .unwrap();
        let chunked = sampler
            .sample_with_chunk(&graph, &params, Some(250))
            .unwrap();
        assert_eq!(single.len(), chunked.len());
        for (i, (a, b)) in single.iter().zip(&chunked).enumerate() {
            assert_eq!(
                a.energy_milli, b.energy_milli,
                "chunk mismatch on read {i} ({storage:?})"
            );
            assert_eq!(
                a.spins, b.spins,
                "chunk spin mismatch on read {i} ({storage:?})"
            );
        }
    }
}

#[test]
fn threadgroup_boundary_switches_cleanly_at_8128_nodes() {
    let sampler = TorusSampler::open(0).unwrap();
    assert_eq!(sampler.max_dyn_smem(), 32_512);
    assert_eq!(sampler.storage_for(8_128), TorusStorage::Shared);
    assert_eq!(sampler.storage_for(8_129), TorusStorage::Global);

    let params = SampleParams {
        num_reads: 8,
        num_sweeps: 2,
        seed: 123,
        ..SampleParams::default()
    };
    for n in [8_128usize, 8_129] {
        let graph = make_ring(n);
        let res = sampler.sample(&graph, &params).unwrap();
        assert_eq!(res.len(), 8);
        for r in &res {
            assert_eq!(r.spins.len(), n);
            assert!(r.spins.iter().all(|&s| s == 1 || s == -1));
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges),
                "host energy mismatch at N={n}"
            );
        }
    }
}

#[test]
fn rejects_malformed_graphs_invalid_widths_and_excess_reads() {
    let mut sampler = TorusSampler::open(0).unwrap();
    let valid_params = SampleParams {
        num_reads: 8,
        num_sweeps: 10,
        seed: 1,
        ..SampleParams::default()
    };
    let zero_read_params = SampleParams {
        num_reads: 0,
        num_sweeps: 10,
        seed: 1,
        ..SampleParams::default()
    };

    // I1: mismatched j.len() != edges.len().
    let mismatched = IsingGraph::new(vec![0.0, 0.0], Vec::new(), vec![(0, 1)]);
    assert!(matches!(
        sampler.sample(&mismatched, &valid_params),
        Err(SampleError::Declined(_))
    ));
    assert!(matches!(
        sampler.sample(&mismatched, &zero_read_params),
        Err(SampleError::Declined(_))
    ));

    // I1: non-finite local fields and couplings.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_h = IsingGraph::new(vec![bad, 0.0], vec![1.0], vec![(0, 1)]);
        assert!(matches!(
            sampler.sample(&bad_h, &valid_params),
            Err(SampleError::Declined(_))
        ));
        let bad_j = IsingGraph::new(vec![0.0, 0.0], vec![bad], vec![(0, 1)]);
        assert!(matches!(
            sampler.sample(&bad_j, &valid_params),
            Err(SampleError::Declined(_))
        ));
    }

    // I1: empty node list (n == 0) with nonempty edges must error, not return empty reads.
    let empty_with_edges = IsingGraph::new(Vec::new(), vec![1.0], vec![(0, 1)]);
    assert!(matches!(
        sampler.sample(&empty_with_edges, &valid_params),
        Err(SampleError::Declined(_))
    ));
    assert!(matches!(
        sampler.sample(&empty_with_edges, &zero_read_params),
        Err(SampleError::Declined(_))
    ));

    // Self-loop and out-of-range endpoints.
    let self_loop = IsingGraph::new(vec![0.0, 0.0], vec![1.0], vec![(1, 1)]);
    assert!(matches!(
        sampler.sample(&self_loop, &valid_params),
        Err(SampleError::Declined(_))
    ));
    let out_of_range = IsingGraph::new(vec![0.0, 0.0], vec![1.0], vec![(0, 2)]);
    assert!(matches!(
        sampler.sample(&out_of_range, &valid_params),
        Err(SampleError::Declined(_))
    ));

    // I5: reads above TORUS_ADAPT.max_reads rejected on both empty and non-empty graphs.
    let empty_graph = IsingGraph::new(Vec::new(), Vec::new(), Vec::new());
    let tiny_graph = IsingGraph::new(vec![0.5, -0.5], vec![1.0], vec![(0, 1)]);
    for excess in [TORUS_ADAPT.max_reads as usize + 1, usize::MAX] {
        let excess_params = SampleParams {
            num_reads: excess,
            num_sweeps: 10,
            seed: 1,
            ..SampleParams::default()
        };
        assert_eq!(
            sampler.sample(&empty_graph, &excess_params).unwrap_err(),
            SampleError::Capacity,
            "empty graph must reject excess reads={excess}"
        );
        assert_eq!(
            sampler.sample(&tiny_graph, &excess_params).unwrap_err(),
            SampleError::Capacity,
            "non-empty graph must reject excess reads={excess}"
        );
    }

    // M3: invalid force_width values (0, 3, 17, 33, and > max_total_threads_per_threadgroup).
    for storage in [TorusStorage::Shared, TorusStorage::Global] {
        sampler.force_storage = Some(storage);
        for bad_w in [0usize, 3, 17, 33, 2_048] {
            sampler.force_width = Some(bad_w);
            assert_eq!(
                sampler.sample(&tiny_graph, &valid_params).unwrap_err(),
                SampleError::Capacity,
                "invalid width={bad_w} must be rejected ({storage:?})"
            );
        }
    }
    sampler.force_width = None;
    sampler.force_storage = None;

    // I3: preliminary admission rejects an oversized high-degree star before colouring.
    let big_star = make_star(20_000);
    sampler.limits = DeviceLimits {
        memory_bytes: 1_000_000,
        max_buffer_bytes: 1_000_000,
    };
    assert_eq!(
        sampler
            .sample(
                &big_star,
                &SampleParams {
                    num_reads: 64,
                    num_sweeps: 10,
                    seed: 1,
                    ..SampleParams::default()
                },
            )
            .unwrap_err(),
        SampleError::Capacity
    );
}

#[test]
fn duplicate_edges_match_cuda_parity() {
    let mut sampler = TorusSampler::open(0).unwrap();
    let params = SampleParams {
        num_reads: 16,
        num_sweeps: 200,
        seed: 7,
        ..SampleParams::default()
    };

    // 1. Repeated edge in same orientation: net coupling = 2.0, two colour classes.
    let dup_same = IsingGraph::new(vec![0.0, 0.0], vec![1.0, 1.0], vec![(0, 1), (0, 1)]);
    let (order_same, starts_same) = edge_colouring(dup_same.num_nodes(), &dup_same.edges).unwrap();
    assert_eq!(order_same.len(), 2);
    assert_eq!(starts_same, vec![0, 1, 2]);

    // 2. Repeated edge in opposite orientation: zero-net-coupling valid model.
    let dup_rev = IsingGraph::new(vec![0.0, 0.0], vec![1.0, -1.0], vec![(0, 1), (1, 0)]);
    let (order_rev, starts_rev) = edge_colouring(dup_rev.num_nodes(), &dup_rev.edges).unwrap();
    assert_eq!(order_rev.len(), 2);
    assert_eq!(starts_rev, vec![0, 1, 2]);

    for storage in [TorusStorage::Shared, TorusStorage::Global] {
        sampler.force_storage = Some(storage);

        let res_same = sampler.sample(&dup_same, &params).unwrap();
        assert_eq!(res_same.len(), params.num_reads);
        for r in &res_same {
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &dup_same.h, &dup_same.j, &dup_same.edges),
                "dup_same exact host energy mismatch ({storage:?})"
            );
            assert_eq!(
                r.energy_milli.abs(),
                2_000,
                "dup_same must sum both couplings to net +-2.0 ({storage:?})"
            );
        }
        let best_same = res_same.iter().map(|r| r.energy_milli).min().unwrap();
        assert_eq!(
            best_same, -2_000,
            "dup_same should reach ground state -2000 ({storage:?})"
        );

        let res_rev = sampler.sample(&dup_rev, &params).unwrap();
        assert_eq!(res_rev.len(), params.num_reads);
        for r in &res_rev {
            assert_eq!(
                r.energy_milli, 0,
                "dup_rev zero-net-coupling model must have energy_milli == 0 ({storage:?})"
            );
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &dup_rev.h, &dup_rev.j, &dup_rev.edges),
                "dup_rev exact host energy mismatch ({storage:?})"
            );
        }
    }
}

#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "over 10 s in a debug build: run with --features long-tests"
)]
fn long_sweep_chunks_stay_under_watchdog_ceiling() {
    let graph = make_advantage2_graph(42);
    let (_, starts) = edge_colouring(graph.num_nodes(), &graph.edges).unwrap();
    let colours = starts.len() - 1;
    let sampler = TorusSampler::open(0).unwrap();
    let params = SampleParams {
        num_reads: 64,
        num_sweeps: 20_000,
        seed: 7,
        ..SampleParams::default()
    };

    let (res, timings) = sampler
        .sample_with_chunk_timings(&graph, &params, None)
        .unwrap();
    assert_eq!(res.len(), 64);
    let expected_chunk = chunk_sweeps_for_colours(
        params.num_reads,
        graph.num_nodes(),
        graph.edges.len(),
        colours,
    );
    let expected_chunks = params.num_sweeps.div_ceil(expected_chunk);
    assert_eq!(
        timings.anneal_gpu_ms.len(),
        expected_chunks,
        "unexpected anneal chunk count (chunk={expected_chunk})"
    );

    let mut sorted = timings.anneal_gpu_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let min_ms = sorted[0];
    let median_ms = sorted[sorted.len() / 2];
    let max_ms = *sorted.last().unwrap();
    let _ = writeln!(
        io::stdout(),
        "torus 4577-node advantage2 20k-sweep 64-read colours={colours} chunk={expected_chunk} chunks={}: anneal min={min_ms:.2}ms median={median_ms:.2}ms max={max_ms:.2}ms, bisect={:.2}ms",
        timings.anneal_gpu_ms.len(),
        timings.bisect_gpu_ms,
    );

    for (idx, &ms) in timings.anneal_gpu_ms.iter().enumerate() {
        assert!(
            ms.is_finite() && ms > 0.0 && ms < 400.0,
            "anneal chunk {idx} took {ms:.2} ms (must be finite, > 0, and < 400 ms)"
        );
    }
    assert!(
        timings.bisect_gpu_ms.is_finite()
            && timings.bisect_gpu_ms > 0.0
            && timings.bisect_gpu_ms < 400.0,
        "bisect pass took {:.2} ms (must be finite, > 0, and < 400 ms)",
        timings.bisect_gpu_ms
    );
    for r in &res {
        assert_eq!(
            r.energy_milli,
            energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
        );
    }
}

#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "over 10 s in a debug build: run with --features long-tests"
)]
fn high_degree_star_chunks_stay_under_watchdog_ceiling() {
    let graph = make_star(4_577);
    let colours = 4_576usize;
    let mut sampler = TorusSampler::open(0).unwrap();
    let chunk = chunk_sweeps_for_colours(64, graph.num_nodes(), graph.edges.len(), colours);
    let sweeps = chunk * 2;
    let params = SampleParams {
        num_reads: 64,
        num_sweeps: sweeps,
        seed: 13,
        ..SampleParams::default()
    };

    for storage in [TorusStorage::Shared, TorusStorage::Global] {
        sampler.force_storage = Some(storage);
        let (res, timings) = sampler
            .sample_with_chunk_timings(&graph, &params, None)
            .unwrap();
        assert_eq!(res.len(), 64);
        assert_eq!(
            timings.anneal_gpu_ms.len(),
            2,
            "expected 2 full chunks for {storage:?} star (chunk={chunk})"
        );
        let max_ms = timings.anneal_gpu_ms.iter().copied().fold(0.0f64, f64::max);
        let _ = writeln!(
            io::stdout(),
            "torus 4577-node star ({storage:?}) {sweeps}-sweep 64-read colours={colours} chunk={chunk} chunks={}: anneal={:?} max={max_ms:.2}ms, bisect={:.2}ms",
            timings.anneal_gpu_ms.len(),
            timings.anneal_gpu_ms,
            timings.bisect_gpu_ms,
        );
        for (idx, &ms) in timings.anneal_gpu_ms.iter().enumerate() {
            assert!(
                ms.is_finite() && ms > 0.0 && ms < 400.0,
                "{storage:?} star chunk {idx} took {ms:.2} ms (must be finite, > 0, and < 400 ms)"
            );
        }
        assert!(
            timings.bisect_gpu_ms.is_finite()
                && timings.bisect_gpu_ms > 0.0
                && timings.bisect_gpu_ms < 400.0,
            "{storage:?} star bisect took {:.2} ms (must be finite, > 0, and < 400 ms)",
            timings.bisect_gpu_ms
        );
        for r in &res {
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
            );
        }
    }
}

#[test]
fn torus_cli_capabilities_check_and_solve() {
    let bin = env!("CARGO_BIN_EXE_quip-metal-torus");

    // 1. --capabilities (opens no device).
    let out = Command::new(bin).arg("--capabilities").output().unwrap();
    assert!(
        out.status.success(),
        "quip-metal-torus --capabilities failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let caps: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(caps["backend"], "metal");
    assert_eq!(caps["algorithm"], "external");
    assert_eq!(caps["protocolVersion"], 3);
    assert_eq!(caps["maxDegree"], 0);
    assert!(
        caps["features"]
            .as_array()
            .is_some_and(|f| f.iter().any(|v| v == "exact-coefficients")),
        "features missing exact-coefficients: {caps}"
    );
    let max_nodes = caps["maxNodes"].as_u64().unwrap();
    assert!(
        max_nodes >= 10_000,
        "expected maxNodes >= 10_000, got {max_nodes}"
    );

    // 2. --max-nodes 1024 --capabilities.
    let out = Command::new(bin)
        .args(["--max-nodes", "1024", "--capabilities"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "quip-metal-torus --max-nodes 1024 --capabilities failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let capped: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(capped["maxNodes"], 1024);

    // 3. --check opens the Metal device and compiles Torus kernels.
    let status = Command::new(bin)
        .args(["--check", "--device", "0"])
        .status()
        .unwrap();
    assert!(status.success(), "quip-metal-torus --check failed");

    // 4. --solve on a 6-node weighted model with fields reaches exact ground state.
    let edges = vec![
        (0, 1),
        (1, 2),
        (2, 0),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 3),
        (0, 5),
        (1, 4),
    ];
    let j = vec![1.0, 1.0, 1.0, -0.5, 0.75, 1.0, -1.0, 0.25, 0.5];
    let h = vec![0.3, -0.2, 0.0, 0.1, -0.4, 0.25];
    let expected_best = (0..1u32 << 6)
        .map(|m| {
            let s: Vec<i8> = (0..6)
                .map(|i| if (m >> i) & 1 == 1 { 1 } else { -1 })
                .collect();
            energy_milli(&s, &h, &j, &edges)
        })
        .min()
        .unwrap();
    let problem = serde_json::json!({
        "h": h,
        "j": j,
        "edges": edges.iter().map(|&(a, b)| [a, b]).collect::<Vec<_>>(),
        "num_reads": 32,
        "num_sweeps": 1000,
        "sweeps_per_beta": 1,
        "seed": 7,
    });

    let mut child = Command::new(bin)
        .arg("--solve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(problem.to_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "quip-metal-torus --solve failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let reads: Vec<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(reads.len(), 32);
    let best = reads
        .iter()
        .map(|r| r["energy_milli"].as_i64().unwrap())
        .min();
    assert_eq!(best, Some(expected_best));
}

#[test]
fn torus_cli_rejects_invalid_args() {
    let bin = env!("CARGO_BIN_EXE_quip-metal-torus");

    for max_nodes in ["0", "999999999999"] {
        let out = Command::new(bin)
            .args(["--max-nodes", max_nodes, "--capabilities"])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(64),
            "expected exit 64 for --max-nodes {max_nodes}, got {:?}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let out = Command::new(bin)
        .args(["--check", "--device", "99999"])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(69),
        "expected exit 69 for --check --device 99999, got {:?}: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn bisector_multi_chunk_matches_single_launch() {
    let mut sampler = TorusSampler::open(0).unwrap();
    let params = SampleParams {
        num_reads: 37,
        num_sweeps: 200,
        seed: 41,
        ..SampleParams::default()
    };
    for (label, graph) in [
        ("no-fields", make_2d_torus(16, 0.0, 51)),
        ("with-fields", make_2d_torus(16, 0.25, 52)),
    ] {
        for storage in [TorusStorage::Shared, TorusStorage::Global] {
            sampler.force_storage = Some(storage);
            let (single, single_timings) = sampler
                .sample_with_chunks_timings(&graph, &params, None, None)
                .unwrap();
            assert_eq!(
                single_timings.bisect_chunk_gpu_ms.len(),
                1,
                "{label} {storage:?}: expected single bisector launch"
            );
            for chunk_trials in [1usize, 7] {
                let (chunked, chunk_timings) = sampler
                    .sample_with_chunks_timings(&graph, &params, None, Some(chunk_trials))
                    .unwrap();
                assert_eq!(
                    chunk_timings.bisect_chunk_gpu_ms.len(),
                    params.num_reads.div_ceil(chunk_trials),
                    "{label} {storage:?} chunk={chunk_trials}: unexpected bisector launch count"
                );
                assert_eq!(single.len(), chunked.len());
                for (i, (a, b)) in single.iter().zip(&chunked).enumerate() {
                    assert_eq!(
                        a.energy_milli, b.energy_milli,
                        "{label} {storage:?} chunk={chunk_trials} read={i}: energy mismatch"
                    );
                    assert_eq!(
                        a.spins, b.spins,
                        "{label} {storage:?} chunk={chunk_trials} read={i}: spin mismatch"
                    );
                }
            }
        }
    }
}

#[test]
fn oversized_star_rejected_by_watchdog_admission() {
    let sampler = TorusSampler::open(0).unwrap();
    // 1,000,000-edge star at 256 reads: ~98.8B work units per sweep (> 32B cap).
    let huge_star = make_star(1_000_001);
    let err = sampler
        .sample(
            &huge_star,
            &SampleParams {
                num_reads: 256,
                num_sweeps: 1,
                seed: 1,
                ..SampleParams::default()
            },
        )
        .unwrap_err();
    assert_eq!(
        err,
        SampleError::Capacity,
        "1M-edge star at 256 reads must fail watchdog admission with Capacity"
    );
}
