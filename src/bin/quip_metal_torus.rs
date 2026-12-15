// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Metal Torus miner (`quip-metal-torus`). macOS-only at runtime.
//!
//! Runs continuous-angle Collective Switched Motion (arXiv:2605.30355) on one
//! Apple GPU, keeping angle rows in dynamic threadgroup memory when they fit
//! (up to 8,128 nodes) and falling back to global device memory for larger
//! models.

// Binary is a separate crate; lib.rs crate-root panic discipline does not apply here.
#![deny(clippy::unwrap_used)]
#![deny(clippy::panic)]
#![warn(clippy::expect_used)]

use clap::Parser;
use quip_solver_core::{run, CommonArgs, OpenError};
use quip_solver_metal::metal_device::MetalDevice;
use quip_solver_metal::torus::{host_torus_identity, TorusSampler};
use std::process::ExitCode;

#[derive(Parser)]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " protocol 3"))]
struct Cli {
    #[command(flatten)]
    common: CommonArgs,
    /// Metal device index. Default 0 → miner id `metal-0`.
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Advertise at most this many nodes. Default: the largest count the
    /// capacity model admits on this host. A value of 0 or past that limit is
    /// a configuration error.
    #[arg(long)]
    max_nodes: Option<usize>,
}

fn main() -> ExitCode {
    let mut cli = Cli::parse();
    if cli.common.miner_id.is_none() {
        cli.common.miner_id = Some(format!("metal-{}", cli.device));
    }
    let identity = match host_torus_identity(cli.max_nodes) {
        Ok(identity) => identity,
        Err(code) => return code,
    };
    run(identity, &cli.common, || {
        if cli.device >= MetalDevice::device_count() {
            return Err(OpenError(format!(
                "no Metal device at index {}",
                cli.device
            )));
        }
        TorusSampler::open(cli.device)
    })
}
