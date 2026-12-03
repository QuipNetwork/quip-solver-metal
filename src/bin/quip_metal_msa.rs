// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Metal multi-spin coded annealing miner (`quip-metal-msa`). macOS-only at
//! runtime. Same wire protocol and CLI as `quip-metal-sa`; selected in
//! `config.toml` with `[metal.N] binary = ".../quip-metal-msa"`.

// Binary is a separate crate; lib.rs crate-root panic discipline does not apply here.
#![deny(clippy::unwrap_used)]
#![deny(clippy::panic)]
#![warn(clippy::expect_used)]

use clap::Parser;
use quip_solver_core::CommonArgs;
use quip_solver_metal::streaming::StallPolicy;
use quip_solver_metal::{host_identity, run_metal, EngineOverride, Kernel, MsaTag};
use std::process::ExitCode;

#[derive(Parser)]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " protocol 3"))]
struct Cli {
    #[arg(long, hide = true,
        conflicts_with_all = ["quip_coordinator", "capabilities", "check", "solve"])]
    ane_worker: Option<u32>,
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
    /// Turn off the Apple Neural Engine and run every job on the Metal GPU,
    /// as `enable_ane = false` in the backend TOML does.
    #[arg(long)]
    no_ane: bool,
    /// Advertise at most this many nodes. Default: the largest count the
    /// capacity model and the one-sweep limit admit on this host. A value
    /// past that limit is a configuration error.
    #[arg(long)]
    max_nodes: Option<usize>,
    /// Print the largest model each connectivity and precision admits, beside the identity
    /// `--capabilities` advertises and the planned slowdown of each tier, then exit. The grid
    /// applies the memory model only; the identity also applies the one-sweep limit. Opens no
    /// device unless `--measure` is given.
    #[arg(long, conflicts_with_all = ["quip_coordinator", "capabilities", "check", "solve", "ane_worker"])]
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
        return match host_identity(Kernel::Msa, cli.max_nodes) {
            Ok(identity) => quip_solver_metal::probe::print_probe(
                Kernel::Msa,
                &identity,
                cli.json,
                cli.measure.then_some(cli.device),
            ),
            Err(code) => code,
        };
    }
    if let Some(parent_pid) = cli.ane_worker {
        return quip_solver_ane::worker_main(parent_pid);
    }
    if cli.common.miner_id.is_none() {
        cli.common.miner_id = Some(format!("metal-{}", cli.device));
    }
    let identity = match host_identity(Kernel::Msa, cli.max_nodes) {
        Ok(identity) => identity,
        Err(code) => return code,
    };
    run_metal::<MsaTag>(
        identity,
        &cli.common,
        cli.device,
        cli.utilization,
        cli.yielding,
        engines(&cli),
        cli.stall,
    )
}

/// The engine settings the command line sets before the first job.
fn engines(cli: &Cli) -> EngineOverride {
    EngineOverride {
        enable_ane: cli.no_ane.then_some(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_ane_flag_disables_ane() {
        let parsed = Cli::try_parse_from(["quip-metal-msa", "--solve", "--no-ane"]);
        assert_eq!(
            parsed.map(|cli| engines(&cli).enable_ane).ok(),
            Some(Some(false))
        );
        let parsed = Cli::try_parse_from(["quip-metal-msa", "--solve"]);
        assert_eq!(parsed.map(|cli| engines(&cli).enable_ane).ok(), Some(None));
    }

    #[test]
    fn capacity_probe_conflicts_with_ane_worker() {
        let error =
            Cli::try_parse_from(["quip-metal-msa", "--probe-capacity", "--ane-worker", "1"]).err();
        assert_eq!(
            error.map(|error| error.kind()),
            Some(clap::error::ErrorKind::ArgumentConflict)
        );
    }
}
