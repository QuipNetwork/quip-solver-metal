// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Integer host model of the wide SA, Gibbs, and weighted MSA kernels.
//!
//! Kernel rules mirrored here (`r = rng & (NEGLOG_LEN - 1)` for SA/Gibbs;
//! weighted MSA draws `h = lane_hash(base, lane)` and takes `k = h >> 16`):
//! - SA Metropolis: accept when `de <= 0 || (de <= cut && i64::from(de) * beta_fixed < table[r])`.
//! - Weighted MSA Metropolis: accept when `de < 0`, when `de == 0` and
//!   `k < MSA_ZERO_ACCEPT`, or when `de > 0 && de <= cut && i64::from(de) * beta_fixed < table[k]`.
//!   `base` mixes the word seed, anneal-relative rung, sweep, and spin. Every
//!   node is visited.
//! - Heat-bath: set `+1` when `f < -cut`, set `-1` when `f > cut`, and otherwise
//!   set `+1` when `2 * i64::from(f) * beta_fixed < -table[r]`.

use quip_solver_core::{IsingGraph, SampleParams};

use crate::metal_device::MetalDevice;
use crate::sampler::{build_beta_schedule, sample_ising, Kernel};
use crate::topology::{fill_h_j_wide, SelfFeedingTopology};
use crate::wide_tables::{wide_accept_buffer, AcceptRule, NEGLOG_LEN};

fn sa_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The SA kernels' xoshiro128++ stream of one read.
struct SaRng([u32; 4]);

impl SaRng {
    /// The stream of read `read` within its problem, keyed as the kernels
    /// key it: `(base_seed << 32) | read`.
    fn for_read(base_seed: u32, read: u32) -> Self {
        let s0 = sa_splitmix64((u64::from(base_seed) << 32) | u64::from(read));
        let s1 = sa_splitmix64(s0);
        // Each cast keeps one 32-bit half of the word.
        Self([s0 as u32, (s0 >> 32) as u32, s1 as u32, (s1 >> 32) as u32])
    }

    fn next(&mut self) -> u32 {
        let [a, b, c, d] = &mut self.0;
        let r = a.wrapping_add(*d).rotate_left(7).wrapping_add(*a);
        let t = *b << 9;
        *c ^= *a;
        *d ^= *b;
        *b ^= *c;
        *a ^= *d;
        *c ^= t;
        *d = d.rotate_left(11);
        r
    }
}

fn splitmix32(z: &mut u32) -> u32 {
    *z = z.wrapping_add(0x9e37_79b9);
    let mut r = *z;
    r = (r ^ (r >> 16)).wrapping_mul(0x85eb_ca6b);
    r = (r ^ (r >> 13)).wrapping_mul(0xc2b2_ae35);
    r ^ (r >> 16)
}

fn lane_hash(draw: u32, lane: u32) -> u32 {
    let mut z = draw ^ lane;
    splitmix32(&mut z)
}

/// Weighted integer flat moves accept `k < MSA_ZERO_ACCEPT` of 65,536.
/// `k` is the high 16 bits of the lane draw, the same index as the I32 table.
const MSA_ZERO_ACCEPT: u32 = 61_440;

/// Keyed draw for one weighted integer update: word seed, anneal-relative
/// rung, sweep within the rung, and spin. The constants are the ones
/// `sit_out_node` uses for seed, rung, and sweep, plus the next splitmix
/// constant for the spin.
fn msa_draw_base(word_seed: u32, rung: u32, sweep: u32, spin: u32) -> u32 {
    word_seed
        ^ rung.wrapping_mul(0x9e37_79b9)
        ^ sweep.wrapping_mul(0x85eb_ca6b)
        ^ spin.wrapping_mul(0xc2b2_ae35)
}

fn weighted_flat_accepts(h: u32) -> bool {
    (h >> 16) < MSA_ZERO_ACCEPT
}

/// Flat-move test of the weighted float lane. `u` is the 23-bit midpoint
/// uniform `((h >> 9) + 0.5) / 2^23`. The cutoff 0.9375 is 61,440/65,536.
fn weighted_f32_flat_accepts(h: u32) -> bool {
    let u = ((h >> 9) as f32 + 0.5) / 8_388_608.0;
    u < 0.9375
}

struct Xoshiro([u32; 4]);

impl Xoshiro {
    fn seeded(seed: u32) -> Self {
        let mut z = seed;
        Self([
            splitmix32(&mut z),
            splitmix32(&mut z),
            splitmix32(&mut z),
            splitmix32(&mut z),
        ])
    }

    fn next(&mut self) -> u32 {
        let s = &mut self.0;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 9;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(11);
        result
    }
}

struct Csr {
    row: Vec<i32>,
    col: Vec<i32>,
    j: Vec<i32>,
    h: Vec<i32>,
}

/// Milli per kernel unit, as the sampler picks it for a one-graph batch.
fn unit(graph: &IsingGraph) -> i32 {
    crate::representation::batch_wide_unit(&[graph]).expect("a wide model")
}

fn csr(graph: &IsingGraph) -> (SelfFeedingTopology, Csr) {
    let topo = SelfFeedingTopology::build(graph);
    let (j, h) = fill_h_j_wide(&topo, graph, unit(graph));
    let csr = Csr {
        row: topo.row_ptr.clone(),
        col: topo.col_ind.clone(),
        j,
        h,
    };
    (topo, csr)
}

fn field(c: &Csr, var: usize, spins: &[i32]) -> i32 {
    let (a, b) = (c.row[var] as usize, c.row[var + 1] as usize);
    (a..b).fold(c.h[var], |acc, p| acc + c.j[p] * spins[c.col[p] as usize])
}

// Heat-bath rule: set +1 when f < -cut, set -1 when f > cut, and otherwise
// set +1 when 2 * i64::from(f) * beta_fixed < -table[r] with r = rng & (NEGLOG_LEN - 1).
// |f| <= cut guarantees |2 * f * beta_fixed| <= |table[0]|, far below i64::MAX.
fn heat_bath_spin(f: i32, beta_fixed: i64, cut: i64, table: &[i64], rng: &mut Xoshiro) -> i32 {
    if i64::from(f) < -cut {
        1
    } else if i64::from(f) > cut {
        -1
    } else {
        let r = rng.next() as usize & (NEGLOG_LEN - 1);
        if 2 * i64::from(f) * beta_fixed < -table[r] {
            1
        } else {
            -1
        }
    }
}

pub(crate) fn reference_sa(graph: &IsingGraph, params: &SampleParams) -> Vec<Vec<i8>> {
    let (_, c) = csr(graph);
    let n = graph.h.len();
    let (betas, sweeps_per) = build_beta_schedule(
        graph,
        params.num_sweeps,
        params.sweeps_per_beta,
        params.beta_range,
        params.schedule,
    );
    let accept = wide_accept_buffer(&betas, unit(graph), AcceptRule::Metropolis);
    let (table, rungs) = accept.split_at(NEGLOG_LEN);
    let base = crate::sampler::kernel_seed(params.seed);
    (0..params.num_reads as u32)
        .map(|read| {
            let mut rng = SaRng::for_read(base, read);
            let mut s: Vec<i32> = (0..n)
                .map(|_| if rng.next() & 1 == 1 { -1 } else { 1 })
                .collect();
            let mut de: Vec<i32> = (0..n).map(|v| -2 * s[v] * field(&c, v, &s)).collect();
            let mut sweeps_left = betas.len() * sweeps_per;
            for &[beta_fixed, cut] in rungs.as_chunks::<2>().0 {
                for _ in 0..sweeps_per {
                    // One draw per sweep picks the node that sits it out;
                    // the last sweep and a model of one node leave none out.
                    let draw = rng.next();
                    sweeps_left -= 1;
                    let skip = if sweeps_left == 0 || n < 2 {
                        usize::MAX
                    } else {
                        ((u64::from(draw) * n as u64) >> 32) as usize
                    };
                    for var in 0..n {
                        if var == skip {
                            continue;
                        }
                        let d = de[var];
                        // Metropolis rule: accept when de <= 0 || (de <= cut && i64::from(de) * beta_fixed < table[r]),
                        // with r = rng & (NEGLOG_LEN - 1). cut keeps d * beta_fixed inside i64.
                        let flip = d <= 0
                            || (i64::from(d) <= cut && {
                                let r = (rng.next() as usize) & (NEGLOG_LEN - 1);
                                i64::from(d) * beta_fixed < table[r]
                            });
                        if flip {
                            let m = 4 * s[var];
                            for p in c.row[var] as usize..c.row[var + 1] as usize {
                                let nb = c.col[p] as usize;
                                de[nb] += m * c.j[p] * s[nb];
                            }
                            s[var] = -s[var];
                            de[var] = -d;
                        }
                    }
                }
            }
            s.into_iter().map(|v| v as i8).collect()
        })
        .collect()
}

pub(crate) fn reference_gibbs_parallel(
    graph: &IsingGraph,
    params: &SampleParams,
    group: usize,
) -> Vec<Vec<i8>> {
    let (topo, c) = csr(graph);
    let colors = &topo.colors;
    let n = graph.h.len();
    let (betas, sweeps_per) = build_beta_schedule(
        graph,
        params.num_sweeps,
        params.sweeps_per_beta,
        params.beta_range,
        params.schedule,
    );
    let accept = wide_accept_buffer(&betas, unit(graph), AcceptRule::HeatBath);
    let (table, rungs) = accept.split_at(NEGLOG_LEN);
    let base = crate::sampler::kernel_seed(params.seed);
    let base = if base == 0 { 1 } else { base };
    (0..params.num_reads as u32)
        .map(|sample_id| {
            let mut rngs: Vec<Xoshiro> = (0..group as u32)
                .map(|t| {
                    Xoshiro::seeded(
                        base ^ sample_id.wrapping_mul(2_654_435_761)
                            ^ t.wrapping_mul(2_246_822_519),
                    )
                })
                .collect();
            let mut s = vec![0_i32; n];
            for (t, rng) in rngs.iter_mut().enumerate() {
                for var in (t..n).step_by(group) {
                    s[var] = if rng.next() & 1 == 1 { -1 } else { 1 };
                }
            }
            for &[beta_fixed, cut] in rungs.as_chunks::<2>().0 {
                for _ in 0..sweeps_per {
                    for color in 0..colors.num_colors as usize {
                        let start = colors.starts[color] as usize;
                        let count = colors.counts[color] as usize;
                        for (t, rng) in rngs.iter_mut().enumerate() {
                            for i in (t..count).step_by(group) {
                                let var = colors.nodes[start + i] as usize;
                                let f = field(&c, var, &s);
                                s[var] = heat_bath_spin(f, beta_fixed, cut, table, rng);
                            }
                        }
                    }
                }
            }
            s.into_iter().map(|v| v as i8).collect()
        })
        .collect()
}

fn reference_gibbs_sequential(graph: &IsingGraph, params: &SampleParams) -> Vec<Vec<i8>> {
    let (topo, c) = csr(graph);
    let colors = &topo.colors;
    let n = graph.h.len();
    let (betas, sweeps_per) = build_beta_schedule(
        graph,
        params.num_sweeps,
        params.sweeps_per_beta,
        params.beta_range,
        params.schedule,
    );
    let accept = wide_accept_buffer(&betas, unit(graph), AcceptRule::HeatBath);
    let (table, rungs) = accept.split_at(NEGLOG_LEN);
    let base = crate::sampler::kernel_seed(params.seed);
    let base = if base == 0 { 1 } else { base };
    (0..params.num_reads as u32)
        .map(|thread_id| {
            let mut rng = Xoshiro::seeded(base ^ thread_id.wrapping_mul(2_654_435_761));
            let mut s: Vec<i32> = (0..n)
                .map(|_| if rng.next() & 1 == 1 { -1 } else { 1 })
                .collect();
            for &[beta_fixed, cut] in rungs.as_chunks::<2>().0 {
                for _ in 0..sweeps_per {
                    for color in 0..colors.num_colors as usize {
                        let start = colors.starts[color] as usize;
                        let count = colors.counts[color] as usize;
                        for i in 0..count {
                            let var = colors.nodes[start + i] as usize;
                            let f = field(&c, var, &s);
                            s[var] = heat_bath_spin(f, beta_fixed, cut, table, &mut rng);
                        }
                    }
                }
            }
            s.into_iter().map(|v| v as i8).collect()
        })
        .collect()
}

pub(crate) fn reference_msa(
    graph: &IsingGraph,
    params: &SampleParams,
    group: usize,
) -> Vec<Vec<i8>> {
    let (topo, c) = csr(graph);
    let colors = &topo.colors;
    let n = graph.h.len();
    let (betas, sweeps_per) = build_beta_schedule(
        graph,
        params.num_sweeps,
        params.sweeps_per_beta,
        params.beta_range,
        params.schedule,
    );
    let accept = wide_accept_buffer(&betas, unit(graph), AcceptRule::Metropolis);
    let (table, rungs) = accept.split_at(NEGLOG_LEN);
    let base = crate::sampler::kernel_seed(params.seed);
    let base = if base == 0 { 1 } else { base };
    let words = params.num_reads.div_ceil(32);
    let mut reads = Vec::with_capacity(params.num_reads);
    for w in 0..words {
        let word_seed = base ^ (w as u32).wrapping_mul(2_654_435_761);
        let mut rngs: Vec<Xoshiro> = (0..group as u32)
            .map(|tid| Xoshiro::seeded(word_seed ^ tid.wrapping_mul(2_246_822_519)))
            .collect();
        let mut state = vec![0_u32; n];
        for (tid, rng) in rngs.iter_mut().enumerate() {
            for var in (tid..n).step_by(group) {
                state[var] = rng.next();
            }
        }
        for (beta_idx, &[beta_fixed, cut]) in rungs.as_chunks::<2>().0.iter().enumerate() {
            for sweep in 0..sweeps_per {
                for color in 0..colors.num_colors as usize {
                    let start = colors.starts[color] as usize;
                    let count = colors.counts[color] as usize;
                    for k in 0..count {
                        let var = colors.nodes[start + k] as usize;
                        // Anneal-relative rung: this reference runs one whole schedule.
                        let draw_base =
                            msa_draw_base(word_seed, beta_idx as u32, sweep as u32, var as u32);
                        let bi = state[var];
                        let mut flip = 0_u32;
                        for lane in 0..32_u32 {
                            let mut f = c.h[var];
                            for p in c.row[var] as usize..c.row[var + 1] as usize {
                                let sj = state[c.col[p] as usize];
                                f += if (sj >> lane) & 1 == 1 {
                                    -c.j[p]
                                } else {
                                    c.j[p]
                                };
                            }
                            let de = if (bi >> lane) & 1 == 1 { 2 * f } else { -2 * f };
                            // k = h >> 16 indexes the I32 table and the flat test.
                            // cut keeps de * beta_fixed inside i64.
                            let h = lane_hash(draw_base, lane);
                            let index = (h >> 16) as usize;
                            let ok = if de < 0 {
                                true
                            } else if de == 0 {
                                weighted_flat_accepts(h)
                            } else {
                                i64::from(de) <= cut && i64::from(de) * beta_fixed < table[index]
                            };
                            flip |= u32::from(ok) << lane;
                        }
                        state[var] = bi ^ flip;
                    }
                }
            }
        }
        for lane in 0..32_u32 {
            if reads.len() == params.num_reads {
                break;
            }
            let spins: Vec<i8> = state
                .iter()
                .map(|&word| if (word >> lane) & 1 == 1 { -1 } else { 1 })
                .collect();
            reads.push(spins);
        }
    }
    reads
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::MsaLane;
    use crate::sampler::{energy_milli, sample_ising_tuned, Tuning};

    fn quarter_model() -> IsingGraph {
        let n = 12;
        let mut edges = Vec::new();
        let mut j = Vec::new();
        for v in 0..n {
            edges.push((v, (v + 1) % n));
            j.push(if v % 3 == 0 { -0.75 } else { 0.25 });
            if v % 4 == 0 {
                edges.push((v, (v + 5) % n));
                j.push(0.5);
            }
        }
        let h = (0..n)
            .map(|v| if v % 2 == 0 { 0.125 } else { -0.375 })
            .collect();
        IsingGraph::new(h, j, edges)
    }

    fn params() -> SampleParams {
        SampleParams {
            num_reads: 64,
            num_sweeps: 48,
            sweeps_per_beta: 2,
            seed: 0x5EED,
            beta_range: Some((0.1, 4.0)),
            ..Default::default()
        }
    }

    #[test]
    fn wide_sa_matches_the_host_reference_bit_for_bit() {
        if MetalDevice::device_count() == 0 {
            return;
        }
        let dev = MetalDevice::open(0).unwrap();
        let graph = quarter_model();
        let got: Vec<Vec<i8>> = sample_ising(&dev, &graph, &params(), Kernel::Sa)
            .unwrap()
            .into_iter()
            .map(|r| r.spins)
            .collect();
        assert_eq!(got, reference_sa(&graph, &params()));
    }

    #[test]
    fn wide_gibbs_matches_the_host_reference_bit_for_bit() {
        if MetalDevice::device_count() == 0 || !crate::sampler::gibbs_node_parallel() {
            return;
        }
        let dev = MetalDevice::open(0).unwrap();
        let graph = quarter_model();
        let got: Vec<Vec<i8>> = sample_ising(&dev, &graph, &params(), Kernel::Gibbs)
            .unwrap()
            .into_iter()
            .map(|r| r.spins)
            .collect();
        let want = reference_gibbs_parallel(&graph, &params(), crate::sampler::WIDE_GIBBS_GROUP);
        assert_eq!(got, want);
    }

    #[test]
    fn wide_gibbs_sequential_matches_the_host_reference_bit_for_bit() {
        if MetalDevice::device_count() == 0 || crate::sampler::gibbs_node_parallel() {
            return;
        }
        let dev = MetalDevice::open(0).unwrap();
        let graph = quarter_model();
        let tuning = crate::sampler::Tuning {
            force_sparse: true,
            ..Default::default()
        };
        let got: Vec<Vec<i8>> =
            crate::sampler::sample_ising_tuned(&dev, &graph, &params(), Kernel::Gibbs, tuning)
                .unwrap()
                .reads
                .into_iter()
                .map(|r| r.spins)
                .collect();
        assert_eq!(got, reference_gibbs_sequential(&graph, &params()));
    }

    #[test]
    fn wide_msa_runs_16384_rungs() {
        assert!(weighted_flat_accepts(0xEFFF_FFFF));
        assert!(!weighted_flat_accepts(0xF000_0000));
        // The two hash words sit on opposite sides of the 23-bit flat cutoff.
        assert_eq!(0xEFFF_FFFFu32 >> 9, 7_864_319);
        assert_eq!(0xF000_0000u32 >> 9, 7_864_320);
        assert!(weighted_f32_flat_accepts(0xEFFF_FFFF));
        assert!(!weighted_f32_flat_accepts(0xF000_0000));
        if MetalDevice::device_count() == 0 {
            return;
        }
        let dev = MetalDevice::open(0).unwrap();
        let ring_n = 12;
        let ring_edges: Vec<(usize, usize)> = (0..ring_n).map(|i| (i, (i + 1) % ring_n)).collect();
        let ring = IsingGraph::new(vec![0.0; ring_n], vec![-0.25; ring_n], ring_edges);
        let ring_params = SampleParams {
            num_reads: 64,
            num_sweeps: 1_000,
            sweeps_per_beta: 1,
            seed: 7,
            ..Default::default()
        };
        let group = crate::sampler::MSA_THREADS
            .min(
                dev.pipeline(crate::metal_device::PipelineId::MsaWeightedI8)
                    .unwrap()
                    .max_total_threads_per_threadgroup() as usize,
            )
            .max(1);
        let force_i32 = Tuning {
            msa_weighted_lane: Some(MsaLane::I32),
            ..Tuning::default()
        };
        let i32_run =
            sample_ising_tuned(&dev, &ring, &ring_params, Kernel::Msa, force_i32).unwrap();
        assert_eq!(i32_run.pipeline, "msa_weighted_i8");
        let got: Vec<Vec<i8>> = i32_run.reads.iter().map(|r| r.spins.clone()).collect();
        let want = reference_msa(&ring, &ring_params, group);
        assert_eq!(
            got, want,
            "weighted I32 decisions differ from the flat-move reference"
        );
        for read in &i32_run.reads {
            assert_eq!(
                read.energy_milli,
                energy_milli(&read.spins, &ring.h, &ring.j, &ring.edges)
            );
        }
        let at_ground = got
            .iter()
            .filter(|spins| energy_milli(spins, &ring.h, &ring.j, &ring.edges) == -3_000)
            .count();
        assert!(at_ground >= 48, "{at_ground}/64 reads at -3000 milli");
        let force_f32 = Tuning {
            msa_weighted_lane: Some(MsaLane::F32),
            ..Tuning::default()
        };
        let f32_run =
            sample_ising_tuned(&dev, &ring, &ring_params, Kernel::Msa, force_f32).unwrap();
        assert_eq!(f32_run.pipeline, "msa_weighted_i8_f32");
        // The ring's largest flip cost is far below 2^24 steps, so automatic
        // mode is the float lane.
        let auto =
            sample_ising_tuned(&dev, &ring, &ring_params, Kernel::Msa, Tuning::default()).unwrap();
        assert_eq!(auto.pipeline, f32_run.pipeline);
        assert_eq!(
            auto.reads
                .iter()
                .map(|read| &read.spins)
                .collect::<Vec<_>>(),
            f32_run
                .reads
                .iter()
                .map(|read| &read.spins)
                .collect::<Vec<_>>()
        );
        for read in &f32_run.reads {
            assert_eq!(
                read.energy_milli,
                energy_milli(&read.spins, &ring.h, &ring.j, &ring.edges)
            );
        }
        let f32_ground = f32_run
            .reads
            .iter()
            .filter(|read| read.energy_milli == -3_000)
            .count();
        assert!(
            f32_ground >= 48,
            "F32: {f32_ground}/64 reads at -3000 milli"
        );
        let n = 64;
        let edges: Vec<(usize, usize)> = (0..n).map(|v| (v, (v + 1) % n)).collect();
        // Include a 0.127 coupler so gcd is 1 milli (plain `msa_weighted` path).
        let j: Vec<f64> = (0..n)
            .map(|v| match v % 3 {
                0 => -0.75,
                1 => 0.127,
                _ => 0.375,
            })
            .collect();
        let h: Vec<f64> = (0..n)
            .map(|v| if v % 2 == 0 { 0.125 } else { -0.25 })
            .collect();
        let graph = IsingGraph::new(h, j, edges);
        let p = SampleParams {
            num_reads: 32,
            num_sweeps: 16_384,
            sweeps_per_beta: 1,
            seed: 0x16384,
            beta_range: Some((0.1, 4.0)),
            ..Default::default()
        };
        // The integer lane must match the flat-move reference. The float lane
        // has no host reference, so every read is rescored.
        for (tuning, pipeline, reference) in [
            (force_i32, "msa_weighted", true),
            (force_f32, "msa_weighted_f32", false),
        ] {
            let run = sample_ising_tuned(&dev, &graph, &p, Kernel::Msa, tuning)
                .expect("16384-rung weighted MSA must succeed");
            assert_eq!(run.pipeline, pipeline);
            assert_eq!(run.reads.len(), 32, "{pipeline}");
            for read in &run.reads {
                assert_eq!(
                    read.energy_milli,
                    energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges),
                    "{pipeline}"
                );
            }
            if reference {
                let got: Vec<Vec<i8>> = run.reads.iter().map(|r| r.spins.clone()).collect();
                let group = crate::sampler::MSA_THREADS
                    .min(
                        dev.pipeline(crate::metal_device::PipelineId::MsaWeighted)
                            .unwrap()
                            .max_total_threads_per_threadgroup() as usize,
                    )
                    .max(1);
                assert_eq!(got, reference_msa(&graph, &p, group));
            }
        }
    }
}
