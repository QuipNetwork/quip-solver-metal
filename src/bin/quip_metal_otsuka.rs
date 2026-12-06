// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Metal Otsuka miner (`quip-metal-otsuka`). macOS-only at runtime. Runs the
//! Otsuka cluster anneal on validated `quip/twisted-ice-dimer` revision 1
//! jobs, and Metal simulated annealing on every other job.

// Binary is a separate crate; lib.rs crate-root panic discipline does not apply here.
#![deny(clippy::unwrap_used)]
#![deny(clippy::panic)]
#![warn(clippy::expect_used)]

use clap::Parser;
use quip_solver_core::{run, CommonArgs, OpenError};
use quip_solver_metal::cluster::sampler::OtsukaSampler;
use quip_solver_metal::streaming::StallPolicy;
use quip_solver_metal::{host_otsuka_identity, Kernel};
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
    /// Advertise at most this many nodes. Default: the largest count the SA
    /// capacity model and the one-sweep limit admit on this host. A value
    /// past that limit is a configuration error.
    #[arg(long)]
    max_nodes: Option<usize>,
    /// Print the largest model each connectivity and precision admits on the SA kernel, which
    /// runs plain jobs, beside the identity `--capabilities` advertises and the planned slowdown
    /// of each tier, then exit. The grid applies the memory model only; the identity also applies
    /// the one-sweep limit and the Otsuka degree bound. Opens no device unless `--measure` is
    /// given.
    #[arg(long, conflicts_with_all = ["quip_coordinator", "capabilities", "check", "solve"])]
    probe_capacity: bool,
    /// Print the probe as JSON. Only with `--probe-capacity`.
    #[arg(long, requires = "probe_capacity")]
    json: bool,
    /// Open the device and time one sweep per tier on a degree-20 model, beside the modelled
    /// time. Only with `--probe-capacity`.
    #[arg(long, requires = "probe_capacity")]
    measure: bool,
    /// Calibrate the mining loop on the winning qblocks of this replay file,
    /// write the statistics file, print a report, and exit.
    #[arg(long)]
    calibrate: Option<std::path::PathBuf>,
    /// Random salts the calibration screens for its reference.
    #[arg(long, default_value_t = 16_384)]
    calibrate_randoms: usize,
    /// Ordinary salts solved to completion for the energy fits.
    #[arg(long, default_value_t = 16)]
    calibrate_anneals: usize,
    /// Read-only node RPC used for chain settings and round times.
    #[arg(long, default_value = "http://127.0.0.1:9944")]
    calibrate_rpc: String,
    /// Saved qblock JSON with submitted_at block numbers. Otherwise query the node.
    #[arg(long)]
    calibrate_qblocks: Option<std::path::PathBuf>,
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "the calibration command reports to the terminal"
)]
fn calibrate(cli: &Cli, path: &std::path::Path) -> ExitCode {
    use quip_solver_metal::cluster::calibrate::{calibrate, Options, Replay};
    use quip_solver_metal::cluster::device::ClusterDevice;
    let result = std::fs::read_to_string(path)
        .map_err(|e| format!("{}: {e}", path.display()))
        .and_then(|text| Replay::parse(&text))
        .and_then(|replay| {
            let device = ClusterDevice::open(cli.device).map_err(|e| format!("device: {e}"))?;
            let options = Options {
                randoms: cli.calibrate_randoms,
                anneals: cli.calibrate_anneals,
                rpc: cli.calibrate_rpc.clone(),
                qblocks: cli
                    .calibrate_qblocks
                    .as_ref()
                    .map(std::fs::read_to_string)
                    .transpose()
                    .map_err(|e| format!("qblock records: {e}"))?,
            };
            calibrate(&device, &replay, &options)
        });
    match result {
        Ok(report) => {
            print!("{report}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("calibration failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let mut cli = Cli::parse();
    if let Some(path) = cli.calibrate.clone() {
        return calibrate(&cli, &path);
    }
    if cli.common.miner_id.is_none() {
        cli.common.miner_id = Some(format!("metal-{}", cli.device));
    }
    let identity = match host_otsuka_identity(cli.max_nodes) {
        Ok(identity) => identity,
        Err(code) => return code,
    };
    if cli.probe_capacity {
        return quip_solver_metal::probe::print_probe(
            Kernel::Sa,
            &identity,
            cli.json,
            cli.measure.then_some(cli.device),
        );
    }
    if cli.common.capabilities {
        return run(identity, &cli.common, || {
            Err::<OtsukaSampler, _>(OpenError("capabilities open no device".into()))
        });
    }
    run(identity, &cli.common, || {
        OtsukaSampler::open(
            cli.device,
            cli.utilization,
            cli.yielding,
            cli.common.check,
            cli.stall,
        )
    })
}
