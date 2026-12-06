// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Metal timing at the device's stream width (`quip-metal-bench`). macOS-only at
//! runtime. `quip-metal-bench run --out DIR` writes one JSONL file of bench
//! records per `--sweeps` value.

// Binary is a separate crate; lib.rs crate-root panic discipline does not apply here.
#![deny(clippy::unwrap_used)]
#![deny(clippy::panic)]
#![warn(clippy::expect_used)]

use clap::Parser;
use quip_solver_metal::bench::{run_bench, BenchAction};
use std::process::ExitCode;

#[derive(Parser)]
#[command(version = env!("CARGO_PKG_VERSION"))]
struct Cli {
    /// Log level for the run.
    #[arg(long, default_value = "info")]
    log_level: String,
    #[command(subcommand)]
    action: BenchAction,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(error) = quip_solver_core::logging::init(&cli.log_level) {
        tracing::warn!(%error, "logging init failed");
    }
    match run_bench(&cli.action) {
        Ok(paths) => {
            for path in paths {
                tracing::info!(path = %path.display(), "bench cell written");
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            tracing::error!(%error, "bench failed");
            ExitCode::FAILURE
        }
    }
}
