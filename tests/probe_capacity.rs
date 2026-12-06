// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! `--probe-capacity` on each binary: twelve cells beside the identity, no
//! device, no coordinator.

use std::process::Command;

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
