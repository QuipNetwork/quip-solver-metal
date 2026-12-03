// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! `--probe-capacity` on each binary: twelve cells beside the identity, no
//! device, no coordinator.

use quip_solver_metal::capacity::{footprint, host_limits, DeviceLimits, ModelShape, Precision};
use quip_solver_metal::sampler::Kernel;
use quip_solver_metal::{
    metal_gibbs_identity, metal_msa_identity, metal_otsuka_identity, metal_sa_identity,
};
use serde_json::Value;
use std::process::Command;

fn probe(path: &str) -> Value {
    let out = Command::new(path)
        .args(["--probe-capacity", "--json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{path} --probe-capacity --json failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn each_binary_prints_twelve_cells() {
    let limits = host_limits();
    let bins = [
        (
            "sa",
            env!("CARGO_BIN_EXE_quip-metal-sa"),
            metal_sa_identity(&limits, None),
        ),
        (
            "gibbs",
            env!("CARGO_BIN_EXE_quip-metal-gibbs"),
            metal_gibbs_identity(&limits, None),
        ),
        (
            "msa",
            env!("CARGO_BIN_EXE_quip-metal-msa"),
            metal_msa_identity(&limits, None),
        ),
        (
            "msa",
            env!("CARGO_BIN_EXE_quip-metal-msa-descent"),
            metal_msa_identity(&limits, None),
        ),
        (
            "sa",
            env!("CARGO_BIN_EXE_quip-metal-otsuka"),
            metal_otsuka_identity(&limits, None),
        ),
    ];
    for (kernel, path, identity) in bins {
        let report = probe(path);
        assert_eq!(report["kernel"], kernel, "{path}");
        assert_eq!(report["one_part_ms_limit"], 400.0, "{path}");
        // The identity is what `--capabilities` advertises, with the
        // one-sweep limit applied, not the memory-only grid.
        let identity = identity.unwrap();
        assert_eq!(
            report["identity"]["max_nodes"], identity.max_nodes,
            "{path}"
        );
        assert_eq!(
            report["identity"]["max_edges"], identity.max_edges,
            "{path}"
        );
        assert_eq!(report["tiers"].as_array().unwrap().len(), 3, "{path}");
        let cells = report["cells"].as_array().unwrap();
        assert_eq!(cells.len(), 12, "{path}");
        for cell in cells {
            assert!(cell["slowdown"].as_f64().unwrap() > 0.0, "{path}: {cell}");
        }
        assert_eq!(cells[0]["connectivity"], "degree-20");
        assert_eq!(cells[0]["precision"], "binary");
        assert_eq!(cells[4]["connectivity"], "degree-60");
        assert_eq!(cells[8]["connectivity"], "complete");
    }
    // Under a constrained budget, every multi-spin cell names the tier the
    // runtime routes its model to, at the most reads that tier serves: CSR
    // storage at 1,024 reads through degree 62, dense-matrix storage at 256
    // reads past it. Each model's slot holds its 64-rung ladder: 4 bytes a
    // rung, and a 16-byte pair more on the wide tier, inside the bytes the
    // footprint charges per model.
    let limits = DeviceLimits {
        memory_bytes: 1 << 28,
        max_buffer_bytes: 1 << 26,
    };
    for cell in quip_solver_metal::probe::probe(Kernel::Msa, &limits) {
        assert!(cell.nodes > 0, "{cell:?}");
        let max_degree = if cell.connectivity == "complete" {
            cell.nodes - 1
        } else {
            2 * cell.couplers / cell.nodes
        };
        let dense = cell.tier == "dense";
        assert_eq!(dense, max_degree > 62, "{cell:?}");
        let shape = ModelShape {
            nodes: cell.nodes,
            edges: cell.couplers,
            max_degree,
            precision: cell.precision,
            dense_precision: cell.precision,
            betas: 64,
            reads: if dense { 256 } else { 1_024 },
        };
        assert_eq!(cell.reads, shape.reads, "{cell:?}");
        let per_rung = if cell.precision == Precision::Int32 {
            20
        } else {
            4
        };
        assert_eq!(cell.rung_bytes, 64 * per_rung, "{cell:?}");
        assert!(cell.rung_bytes < cell.bytes_per_instance, "{cell:?}");
        let routed = footprint(Kernel::Msa, &shape, &limits).unwrap();
        assert_eq!(routed.storage.name(Kernel::Msa), cell.tier, "{cell:?}");
        assert_eq!(
            routed.per_instance_bytes, cell.bytes_per_instance,
            "{cell:?}"
        );
    }
}

#[test]
fn each_binary_prints_the_probe_table_in_grid_order() {
    for (kernel, path) in [
        ("sa", env!("CARGO_BIN_EXE_quip-metal-sa")),
        ("gibbs", env!("CARGO_BIN_EXE_quip-metal-gibbs")),
        ("msa", env!("CARGO_BIN_EXE_quip-metal-msa")),
        ("msa", env!("CARGO_BIN_EXE_quip-metal-msa-descent")),
        ("sa", env!("CARGO_BIN_EXE_quip-metal-otsuka")),
    ] {
        let output = Command::new(path).arg("--probe-capacity").output().unwrap();
        assert!(
            output.status.success(),
            "{path}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let table = String::from_utf8(output.stdout).unwrap();
        let lines: Vec<_> = table.lines().collect();
        // Header, identity, column names, twelve cells, then the slowdown
        // heading and one curve per tier.
        assert_eq!(lines.len(), 19, "{kernel}: {table}");
        assert!(lines[0].starts_with(&format!("kernel {kernel}: ")));
        assert!(lines[1].starts_with("identity: "));
        assert!(lines[2].contains("bytes/instance"));
        assert!(lines[15].starts_with("slowdown per spin update"));
        assert!(lines[15].ends_with("a complete model of degree + 1 nodes:"));
        for (row, connectivity) in ["degree-20", "degree-60", "complete"]
            .into_iter()
            .enumerate()
        {
            for (column, precision) in ["binary", "int8", "int32", "float32"]
                .into_iter()
                .enumerate()
            {
                let cells: Vec<_> = lines[3 + row * 4 + column].split_whitespace().collect();
                assert_eq!(cells.len(), 9, "{kernel}: {cells:?}");
                assert_eq!(cells[0], connectivity);
                assert_eq!(cells[1], precision);
                for value in &cells[2..7] {
                    value.parse::<usize>().unwrap();
                }
                cells[7].parse::<f64>().unwrap();
                assert!(
                    ["local", "global", "shared", "spill", "dense", "none"].contains(&cells[8]),
                    "{kernel}: {cells:?}"
                );
            }
        }
    }
}
