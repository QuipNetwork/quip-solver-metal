// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! ±1 throughput and quality on the Advantage2 topology, for a before and
//! after comparison of the int8 path. Run on an idle host:
//!
//! ```sh
//! cargo test --release --features measurements --test pm1_rates -- --ignored --nocapture
//! ```
//!
//! `QUIP_PM1_SCALE=wide` multiplies every coefficient by 1.5 so the same jobs
//! run on the wide SA and Gibbs paths and the weighted MSA path, for the cost
//! factors in `sampler.rs`. `QUIP_PM1_SCALE=float` multiplies by 1.0005, off
//! the milli grid, so the jobs run on the kernels with a Float32 build.
//! `QUIP_PM1_KERNEL=Msa` (or `Sa`, `Gibbs`) runs only that kernel.

#[cfg(feature = "measurements")]
use std::io::{self, Write};
#[cfg(feature = "measurements")]
use std::time::Instant;

#[cfg(feature = "measurements")]
use quip_solver_core::SampleParams;
#[cfg(feature = "measurements")]
use quip_solver_metal::metal_device::MetalDevice;
#[cfg(feature = "measurements")]
use quip_solver_metal::sampler::{sample_ising, Kernel};
#[cfg(feature = "measurements")]
use quip_solver_metal::IsingGraph;
use quip_solver_metal::SamplerResult;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[cfg(feature = "measurements")]
fn edges() -> Vec<(usize, usize)> {
    include_str!("fixtures/advantage2-system1.edges")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace().map(|t| t.parse::<usize>().unwrap());
            (it.next().unwrap(), it.next().unwrap())
        })
        .collect()
}

#[cfg(feature = "measurements")]
fn pm1_job(edges: &[(usize, usize)], seed: u64, scale: f64) -> IsingGraph {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut sign = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if x & 1 == 1 {
            scale
        } else {
            -scale
        }
    };
    let h = (0..4577).map(|_| sign()).collect();
    let j = edges.iter().map(|_| sign()).collect();
    IsingGraph::new(h, j, edges.to_vec())
}

fn digest_read(mut digest: u64, read: &SamplerResult) -> u64 {
    for byte in read.energy_milli.to_le_bytes() {
        digest = (digest ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
    }
    for spin in &read.spins {
        digest = (digest ^ u64::from(spin.to_le_bytes()[0])).wrapping_mul(FNV_PRIME);
    }
    digest
}

#[test]
fn digest_uses_little_endian_energy_then_spins() {
    let read = SamplerResult {
        energy_milli: -1234,
        spins: vec![-1, 1],
    };
    assert_eq!(digest_read(FNV_OFFSET_BASIS, &read), 0xd053_f08c_e477_cea4);
}

#[cfg(feature = "measurements")]
#[test]
#[ignore = "minutes of device time; see the module comment"]
fn pm1_rates() {
    let dev = MetalDevice::open(0).unwrap();
    let (scale, kernels): (f64, &[Kernel]) = match std::env::var("QUIP_PM1_SCALE").as_deref() {
        Ok("wide") => (1.5, &[Kernel::Sa, Kernel::Gibbs, Kernel::Msa]),
        Ok("float") => (1.0005, &[Kernel::Sa, Kernel::Gibbs, Kernel::Msa]),
        _ => (1.0, &[Kernel::Sa, Kernel::Gibbs, Kernel::Msa]),
    };
    let only = std::env::var("QUIP_PM1_KERNEL").ok();
    let edges = edges();
    for &kernel in kernels {
        if only.as_deref().is_some_and(|k| k != format!("{kernel:?}")) {
            continue;
        }
        let params = SampleParams {
            num_reads: 64,
            num_sweeps: 4096,
            seed: 3,
            ..Default::default()
        };
        let mut seconds = Vec::new();
        let mut bests = Vec::new();
        let mut digest = FNV_OFFSET_BASIS;
        for job in 0..8 {
            let graph = pm1_job(&edges, job, scale);
            let start = Instant::now();
            let reads = sample_ising(&dev, &graph, &params, kernel).unwrap();
            seconds.push(start.elapsed().as_secs_f64());
            bests.push(reads.iter().map(|r| r.energy_milli).min().unwrap());
            for read in &reads {
                digest = digest_read(digest, read);
            }
        }
        seconds.sort_by(f64::total_cmp);
        let mean_best = bests.iter().sum::<i64>() as f64 / bests.len() as f64;
        writeln!(
            io::stdout().lock(),
            "{{\"kernel\":\"{kernel:?}\",\"scale\":{scale},\"median_s\":{:.4},\"mean_best_milli\":{mean_best:.1},\"digest\":\"{digest:016x}\"}}",
            seconds[seconds.len() / 2]
        )
        .unwrap();
    }
}
