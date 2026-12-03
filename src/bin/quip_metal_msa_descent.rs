// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Metal multi-spin coded annealing with host descent
//! (`quip-metal-msa-descent`). macOS-only at runtime.
//!
//! The same device, kernel, and CLI as `quip-metal-msa`, with the ANE off
//! for the life of the process, whatever the coordinator configures.
//! After each job the host runs the `msa-nat-loop/1` descent: natural-move
//! greedy on every read, then the alternating greedy and worm schedule on
//! the lowest raw read ([`quip_solver_metal::descent`]). It rejects
//! coordinator leases. Select it in the coordinator's `config.toml` with
//! `[metal.N] binary = "<path>/quip-metal-msa-descent"`.

// Binary is a separate crate; lib.rs crate-root panic discipline does not apply here.
#![deny(clippy::unwrap_used)]
#![deny(clippy::panic)]
#![warn(clippy::expect_used)]

use clap::Parser;
use quip_solver_core::{run, CommonArgs};
use quip_solver_metal::descent::MsaDescentSampler;
use quip_solver_metal::streaming::StallPolicy;
use quip_solver_metal::{host_msa_descent_identity, Kernel};
use std::process::ExitCode;

#[derive(Parser)]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " protocol 3"))]
struct Cli {
    #[command(flatten)]
    common: CommonArgs,
    /// Metal device index. Default 0 → miner id `metal-0`.
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Target GPU utilization ceiling percent (1–100). Used by IOKit governor.
    #[arg(long, default_value_t = 100)]
    utilization: u32,
    /// Yield to other GPU users under thermal/display pressure.
    #[arg(long, default_value_t = false)]
    yielding: bool,
    #[command(flatten)]
    stall: StallPolicy,
    /// Advertise at most this many nodes. Default: the largest count the
    /// capacity model and the one-sweep limit admit on this host. A value
    /// past that limit is a configuration error.
    #[arg(long)]
    max_nodes: Option<usize>,
    /// Print the largest model each connectivity and precision admits, beside the identity
    /// `--capabilities` advertises and the planned slowdown of each tier, then exit. The grid
    /// applies the memory model only; the identity also applies the one-sweep limit. Opens no
    /// device unless `--measure` is given.
    #[arg(long, conflicts_with_all = ["quip_coordinator", "capabilities", "check", "solve"])]
    probe_capacity: bool,
    /// Print the probe as JSON. Only with `--probe-capacity`.
    #[arg(long, requires = "probe_capacity")]
    json: bool,
    /// Open the device and time one sweep per tier on a degree-20 model, beside the modelled
    /// time. Only with `--probe-capacity`.
    #[arg(long, requires = "probe_capacity")]
    measure: bool,
}

fn main() -> ExitCode {
    let mut cli = Cli::parse();
    if cli.probe_capacity {
        return match host_msa_descent_identity(cli.max_nodes) {
            Ok(identity) => quip_solver_metal::probe::print_probe(
                Kernel::Msa,
                &identity,
                cli.json,
                cli.measure.then_some(cli.device),
            ),
            Err(code) => code,
        };
    }
    if cli.common.miner_id.is_none() {
        cli.common.miner_id = Some(format!("metal-{}", cli.device));
    }
    let identity = match host_msa_descent_identity(cli.max_nodes) {
        Ok(identity) => identity,
        Err(code) => return code,
    };
    run(identity, &cli.common, || {
        MsaDescentSampler::open(
            cli.device,
            cli.utilization,
            cli.yielding,
            cli.common.check,
            cli.stall,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_stall_flags() {
        let stall = Cli::try_parse_from([
            "quip-metal-msa-descent",
            "--stall-secs-per-sweep",
            "0.001",
            "--stall-floor-secs",
            "1800",
        ])
        .map(|cli| cli.stall)
        .ok();
        assert_eq!(
            stall,
            Some(StallPolicy {
                secs_per_sweep: 0.001,
                floor_secs: Some(1800.0),
            })
        );
    }

    #[test]
    fn capacity_probe_conflicts_with_solve() {
        let error =
            Cli::try_parse_from(["quip-metal-msa-descent", "--probe-capacity", "--solve"]).err();
        assert_eq!(
            error.map(|error| error.kind()),
            Some(clap::error::ErrorKind::ArgumentConflict)
        );
    }
}
