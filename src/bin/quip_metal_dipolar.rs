// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! D-static Metal string and loop competitor for explicit family instances
//! (`quip-metal-dipolar`). macOS-only at runtime.

// Binary is a separate crate; lib.rs crate-root panic discipline does not apply here.
#![deny(clippy::unwrap_used)]
#![deny(clippy::panic)]
#![warn(clippy::expect_used)]

use clap::Parser;
use quip_solver_core::{run, CommonArgs, OpenError};
use quip_solver_metal::families::dipolar::{DipolarSampler, METAL_DIPOLAR_IDENTITY};
use quip_solver_metal::metal_device::MetalDevice;
use std::process::ExitCode;

#[derive(Parser)]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " protocol 2"))]
struct Cli {
    #[command(flatten)]
    common: CommonArgs,
    /// Metal device index. Default 0 → miner id `metal-0`. Device opening
    /// waits for an admitted job.
    #[arg(long, default_value_t = 0)]
    device: usize,
}

fn main() -> ExitCode {
    let mut cli = Cli::parse();
    if cli.common.miner_id.is_none() {
        cli.common.miner_id = Some(format!("metal-{}", cli.device));
    }
    run(METAL_DIPOLAR_IDENTITY, &cli.common, || {
        if cli.device >= MetalDevice::device_count() {
            return Err(OpenError(format!(
                "no Metal device at index {}",
                cli.device
            )));
        }
        Ok(DipolarSampler::new(cli.device))
    })
}
