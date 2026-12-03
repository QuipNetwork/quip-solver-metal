// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! `--probe-capacity`: the largest model each connectivity and precision
//! admits, from the capacity model alone. It opens no device and connects
//! nowhere. The probe applies the memory model only. A running session also
//! applies the one-sweep limit and `maxDegree`, so it can advertise less than
//! the probe reports.

use crate::capacity::{
    max_model, max_model_in, Connectivity, DeviceLimits, Footprint, ModelShape, Precision, Storage,
};
use crate::sampler::{max_storage_reads, Kernel, MSA_SPARSE_MAX_DEG};
use serde::{Serialize, Serializer};
use std::io::Write;

/// The largest model of one connectivity and precision.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProbeCell {
    /// `degree-20`, `degree-60`, or `complete`.
    pub connectivity: String,
    /// Coefficient type.
    #[serde(serialize_with = "serialize_precision")]
    pub precision: Precision,
    /// Nodes of the largest admitted model; 0 when none fits.
    pub nodes: usize,
    /// Couplers of that model; 0 when none fits.
    pub couplers: usize,
    /// Bytes one model needs in the chosen tier; 0 when none fits.
    pub bytes_per_instance: usize,
    /// Storage tier name, or `none` when no model fits.
    pub tier: &'static str,
    /// Measured slowdown against the threadgroup tier. Always `None`: the
    /// capacity model measures no speed.
    pub slowdown: Option<f64>,
}

/// The four precisions the probe grid reports, in declaration order.
/// `Precision::Int8Scaled` is a storage variant of the wide tier, not a column.
const PRECISIONS: [Precision; 4] = [
    Precision::Binary,
    Precision::Int8,
    Precision::Int32,
    Precision::Float32,
];

/// Lowercase name of a precision, as the JSON output prints it.
const fn precision_name(precision: Precision) -> &'static str {
    match precision {
        Precision::Binary => "binary",
        Precision::Int8 => "int8",
        Precision::Int32 => "int32",
        Precision::Int8Scaled => "int8_scaled",
        Precision::Float32 => "float32",
    }
}

/// Serialize a precision as its lowercase name.
fn serialize_precision<S: Serializer>(precision: &Precision, out: S) -> Result<S::Ok, S::Error> {
    out.serialize_str(precision_name(*precision))
}

/// The JSON object `--probe-capacity --json` prints.
#[derive(Serialize)]
struct ProbeReport<'a> {
    kernel: &'static str,
    cells: &'a [ProbeCell],
}

/// Name of a kernel, as the binaries and the JSON output print it.
const fn kernel_name(kernel: Kernel) -> &'static str {
    match kernel {
        Kernel::Sa => "sa",
        Kernel::Gibbs => "gibbs",
        Kernel::Msa => "msa",
    }
}

/// The largest model of `connectivity` and `precision` that the runtime
/// runs, with each storage tier searched at the most reads it serves
/// (`sampler::max_storage_reads`). SA and Gibbs serve one read count on
/// every tier and take the cheapest. A multi-spin model runs on CSR storage
/// through degree `sampler::MSA_SPARSE_MAX_DEG` and on dense-matrix storage
/// only past it (`capacity::route`), so a dense result at or under that
/// degree is not runnable and is dropped. The larger runnable model wins.
fn largest_model(
    kernel: Kernel,
    connectivity: Connectivity,
    precision: Precision,
    limits: &DeviceLimits,
) -> Option<(ModelShape, Footprint)> {
    let csr_reads = max_storage_reads(kernel, Storage::Threadgroup);
    let dense_reads = max_storage_reads(kernel, Storage::Dense);
    if kernel != Kernel::Msa {
        debug_assert_eq!(csr_reads, dense_reads);
        return max_model(kernel, connectivity, precision, limits, csr_reads);
    }
    let csr = [Storage::Threadgroup, Storage::Spill];
    let sparse = max_model_in(kernel, connectivity, precision, limits, csr_reads, &csr);
    let dense = max_model_in(
        kernel,
        connectivity,
        precision,
        limits,
        dense_reads,
        &[Storage::Dense],
    )
    .filter(|(shape, _)| shape.max_degree > MSA_SPARSE_MAX_DEG);
    match (sparse, dense) {
        (Some(sparse), Some(dense)) if dense.0.nodes > sparse.0.nodes => Some(dense),
        (None, dense) => dense,
        (sparse, _) => sparse,
    }
}

/// The twelve cells: degree 20, degree 60, then complete, each at the four
/// precisions, with each tier sized at the most reads it serves.
#[must_use]
pub fn probe(kernel: Kernel, limits: &DeviceLimits) -> Vec<ProbeCell> {
    let connectivities = [
        ("degree-20", Connectivity::Degree(20)),
        ("degree-60", Connectivity::Degree(60)),
        ("complete", Connectivity::Complete),
    ];
    let mut cells = Vec::with_capacity(connectivities.len() * PRECISIONS.len());
    for (name, connectivity) in connectivities {
        for precision in PRECISIONS {
            let (nodes, couplers, bytes_per_instance, tier) =
                match largest_model(kernel, connectivity, precision, limits) {
                    Some((shape, footprint)) => (
                        shape.nodes,
                        shape.edges,
                        footprint.per_instance_bytes,
                        footprint.storage.name(kernel),
                    ),
                    None => (0, 0, 0, "none"),
                };
            cells.push(ProbeCell {
                connectivity: name.to_owned(),
                precision,
                nodes,
                couplers,
                bytes_per_instance,
                tier,
                slowdown: None,
            });
        }
    }
    cells
}

/// Print [`probe`] for `kernel` on stdout, as JSON or as a table.
pub fn print_probe(kernel: Kernel, limits: &DeviceLimits, json: bool) {
    let text = render_probe(kernel, limits, json);
    if let Err(error) = std::io::stdout().write_all(text.as_bytes()) {
        tracing::warn!(%error, "could not write the capacity probe to stdout");
    }
}

/// The text [`print_probe`] prints.
fn render_probe(kernel: Kernel, limits: &DeviceLimits, json: bool) -> String {
    let cells = probe(kernel, limits);
    if json {
        let report = ProbeReport {
            kernel: kernel_name(kernel),
            cells: &cells,
        };
        return match serde_json::to_string(&report) {
            Ok(text) => text + "\n",
            Err(error) => {
                tracing::warn!(%error, "could not serialize the capacity probe");
                String::new()
            }
        };
    }
    let mut text = format!(
        "kernel {}: {} usable bytes\n{:<10} {:<8} {:>12} {:>16} {:>18} tier\n",
        kernel_name(kernel),
        limits.usable_bytes(),
        "graph",
        "type",
        "nodes",
        "couplers",
        "bytes/instance",
    );
    for cell in &cells {
        text.push_str(&format!(
            "{:<10} {:<8} {:>12} {:>16} {:>18} {}\n",
            cell.connectivity,
            precision_name(cell.precision),
            cell.nodes,
            cell.couplers,
            cell.bytes_per_instance,
            cell.tier
        ));
    }
    text
}
