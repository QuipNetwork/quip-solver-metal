// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Constrained Metal loop search for adapted P and F-static revision 1
//! (`quip-metal-flow-loops`). macOS-only at runtime.
//!
//! The deterministic policy uses up to ten passes and ignores the session seed
//! and sweep count. Cold reads are identical copies of the exact baseline.
//! The family sampler runs one dispatch per job and no sweep stream, so this
//! binary has no stall flags, as the CUDA `quip-cuda-flow-loops` has none.

// Binary is a separate crate; lib.rs crate-root panic discipline does not apply here.
#![deny(clippy::unwrap_used)]
#![deny(clippy::panic)]
#![warn(clippy::expect_used)]

use clap::Parser;
use quip_solver_core::{run, CommonArgs, OpenError};
use quip_solver_metal::families::flow_loops::{FlowLoopsSampler, METAL_FLOW_LOOPS_IDENTITY};
use quip_solver_metal::metal_device::MetalDevice;
use std::process::ExitCode;

#[derive(Parser)]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " protocol 3"))]
struct Cli {
    #[command(flatten)]
    common: CommonArgs,
    /// Metal device index. Default 0 → miner id `metal-0`.
    #[arg(long, default_value_t = 0)]
    device: usize,
}

fn main() -> ExitCode {
    let mut cli = Cli::parse();
    if cli.common.miner_id.is_none() {
        cli.common.miner_id = Some(format!("metal-{}", cli.device));
    }
    run(METAL_FLOW_LOOPS_IDENTITY, &cli.common, || {
        if cli.device >= MetalDevice::device_count() {
            return Err(OpenError(format!(
                "no Metal device at index {}",
                cli.device
            )));
        }
        Ok(FlowLoopsSampler::new(cli.device))
    })
}
