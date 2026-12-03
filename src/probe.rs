// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! `--probe-capacity`: the largest model each connectivity and precision
//! admits, from the capacity model alone, beside the identity that
//! `--capabilities` advertises. The grid applies the memory model only, with
//! each tier searched at the most reads it serves. The identity also applies
//! the one-sweep limit at every read count the miner accepts, so it can
//! advertise less than the grid reports. Each cell carries the planned
//! slowdown of its tier and degree, from the cost tables the sampler plans
//! chunks with. Without `--measure`, the probe opens no device and connects
//! nowhere.

use crate::capacity::{
    host_limits, max_model, max_model_in, rung_bytes, runnable_storages, Connectivity,
    DeviceLimits, Footprint, ModelShape, Precision, Storage,
};
use crate::sampler::{
    kernel_max_nodes, max_storage_reads, time_one_sweep, update_ns, Kernel, MAX_READS,
    MSA_SPARSE_MAX_DEG, ONE_PART_MAX_MS,
};
use quip_solver_core::quip_protocol::session::ExitCode as SessionExit;
use quip_solver_core::BackendIdentity;
use serde::{Serialize, Serializer};
use std::io::Write;
use std::process::ExitCode;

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
    /// Bytes of [`Self::bytes_per_instance`] that hold the model's ladder in
    /// its slot: 4 per rung, and 16 more per rung on the wide tier.
    pub rung_bytes: usize,
    /// Reads per job the tier is sized at (`sampler::max_storage_reads`); 0
    /// when none fits.
    pub reads: usize,
    /// Storage tier name, or `none` when no model fits.
    pub tier: &'static str,
    /// Planned time of one spin update of the model on its tier, against
    /// the threadgroup tier at degree 20. `None` when no model fits.
    pub slowdown: Option<f64>,
}

/// One point of a [`TierCurve`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CurvePoint {
    /// Mean degree of the model.
    pub degree: usize,
    /// Nodes of the model the point prices: the complete model of
    /// `degree + 1` nodes. A CSR update costs the same at any node count; a
    /// dense-matrix update walks a row of every node, so a dense model of
    /// more nodes at the same degree costs more.
    pub nodes: usize,
    /// Planned time of one spin update at that degree, against the
    /// threadgroup tier at degree 20.
    pub slowdown: f64,
}

/// The planned slowdown of one storage tier across degrees.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TierCurve {
    /// Storage tier name.
    pub tier: &'static str,
    /// Reads per job the tier serves.
    pub reads: usize,
    /// The probed node degrees that the tier runs, in ascending order.
    pub slowdown: Vec<CurvePoint>,
}

/// One sweep timed on the device by `--measure`.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct MeasuredSweep {
    tier: &'static str,
    nodes: usize,
    degree: usize,
    reads: usize,
    pipeline: &'static str,
    measured_ms: f64,
    modelled_ms: f64,
}

/// The identity limits `--capabilities` advertises.
#[derive(Clone, Copy, Serialize)]
struct IdentityLimits {
    max_nodes: u32,
    max_edges: u32,
}

/// The four precisions the probe grid reports, in declaration order.
/// `Precision::Int8Scaled` is a storage variant of the wide tier, not a column.
const PRECISIONS: [Precision; 4] = [
    Precision::Binary,
    Precision::Int8,
    Precision::Int32,
    Precision::Float32,
];

/// The degree of the slowdown baseline and of the `--measure` model.
const BASELINE_DEGREE: usize = 20;

/// The degrees each [`TierCurve`] samples, where its tier runs them.
const CURVE_DEGREES: [usize; 4] = [BASELINE_DEGREE, 62, 200, 1_000];

/// Nodes of the dense-matrix model `--measure` times. A dense sweep walks
/// `nodes * nodes` columns whatever the degree.
const MEASURE_DENSE_NODES: usize = 1_000;

/// Multiple of the threadgroup node cap that `--measure` times on the
/// spill tier.
const MEASURE_SPILL_SCALE: usize = 8;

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
    usable_bytes: usize,
    one_part_ms_limit: f64,
    identity: IdentityLimits,
    cells: &'a [ProbeCell],
    tiers: &'a [TierCurve],
    #[serde(skip_serializing_if = "Option::is_none")]
    measured: Option<&'a [MeasuredSweep]>,
}

/// Name of a kernel, as the binaries and the JSON output print it.
const fn kernel_name(kernel: Kernel) -> &'static str {
    match kernel {
        Kernel::Sa => "sa",
        Kernel::Gibbs => "gibbs",
        Kernel::Msa => "msa",
    }
}

/// Whether `storage` runs a model of mean degree `degree` on `kernel`: the
/// multi-spin kernel walks CSR rows through `MSA_SPARSE_MAX_DEG` and takes
/// the matrix only past it, and a threadgroup model holds at most the
/// kernel's node cap.
fn tier_runs(kernel: Kernel, storage: Storage, degree: usize) -> bool {
    match (kernel, storage) {
        (Kernel::Msa, Storage::Dense) => degree > MSA_SPARSE_MAX_DEG,
        (Kernel::Msa, _) => degree <= MSA_SPARSE_MAX_DEG,
        (_, Storage::Threadgroup) => degree < kernel_max_nodes(kernel),
        (_, Storage::Spill | Storage::Dense) => true,
    }
}

/// Planned time of one spin update of a model of `nodes` nodes and mean
/// degree `degree` on `storage`, against the threadgroup tier of `kernel`
/// at [`BASELINE_DEGREE`], where the cost does not depend on the nodes.
fn slowdown(kernel: Kernel, storage: Storage, degree: f64, nodes: usize) -> f64 {
    update_ns(kernel, storage, degree, nodes)
        / update_ns(
            kernel,
            Storage::Threadgroup,
            BASELINE_DEGREE as f64,
            BASELINE_DEGREE + 1,
        )
}

/// The slowdown curve of each tier `kernel` runs, in the order threadgroup,
/// spill, dense.
#[must_use]
pub fn slowdown_curves(kernel: Kernel) -> Vec<TierCurve> {
    runnable_storages(kernel)
        .iter()
        .map(|&storage| TierCurve {
            tier: storage.name(kernel),
            reads: max_storage_reads(kernel, storage),
            slowdown: CURVE_DEGREES
                .into_iter()
                .filter(|&degree| tier_runs(kernel, storage, degree))
                .map(|degree| CurvePoint {
                    degree,
                    nodes: degree + 1,
                    slowdown: slowdown(kernel, storage, degree as f64, degree + 1),
                })
                .collect(),
        })
        .collect()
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
            let found = largest_model(kernel, connectivity, precision, limits);
            let cell = ProbeCell {
                connectivity: name.to_owned(),
                precision,
                nodes: 0,
                couplers: 0,
                bytes_per_instance: 0,
                rung_bytes: 0,
                reads: 0,
                tier: "none",
                slowdown: None,
            };
            cells.push(match found {
                Some((shape, footprint)) => ProbeCell {
                    nodes: shape.nodes,
                    couplers: shape.edges,
                    bytes_per_instance: footprint.per_instance_bytes,
                    rung_bytes: rung_bytes(&shape),
                    reads: shape.reads,
                    tier: footprint.storage.name(kernel),
                    slowdown: Some(slowdown(
                        kernel,
                        footprint.storage,
                        2.0 * shape.edges as f64 / shape.nodes as f64,
                        shape.nodes,
                    )),
                    ..cell
                },
                None => cell,
            });
        }
    }
    cells
}

/// Time one sweep of a degree-20 model on each tier `kernel` runs, on
/// device `device`.
fn measure(kernel: Kernel, device: usize) -> Result<Vec<MeasuredSweep>, String> {
    let device = crate::metal_device::MetalDevice::open(device)
        .map_err(|error| format!("device {device}: {error}"))?;
    let threadgroup_nodes = kernel_max_nodes(kernel);
    runnable_storages(kernel)
        .iter()
        .map(|&storage| {
            let nodes = match storage {
                Storage::Threadgroup => threadgroup_nodes,
                Storage::Spill => MEASURE_SPILL_SCALE * threadgroup_nodes,
                Storage::Dense => MEASURE_DENSE_NODES,
            };
            let timing = time_one_sweep(&device, kernel, storage, nodes, BASELINE_DEGREE)
                .map_err(|error| format!("{} tier: {error}", storage.name(kernel)))?;
            Ok(MeasuredSweep {
                tier: timing.storage.name(kernel),
                nodes: timing.nodes,
                degree: BASELINE_DEGREE,
                reads: MAX_READS,
                pipeline: timing.pipeline,
                measured_ms: timing.measured_ms,
                modelled_ms: timing.modelled_ms,
            })
        })
        .collect()
}

/// Print the probe of `kernel` on this host, beside `identity`, on stdout as
/// JSON or as a table. With `measure_on`, open that device first and time
/// one sweep per tier.
///
/// Returns success, or `EnvIncompatible` (69) when the device does not open
/// or a timed sweep fails.
#[must_use]
pub fn print_probe(
    kernel: Kernel,
    identity: &BackendIdentity,
    json: bool,
    measure_on: Option<usize>,
) -> ExitCode {
    let measured = match measure_on.map(|device| measure(kernel, device)).transpose() {
        Ok(measured) => measured,
        Err(error) => {
            #[expect(
                clippy::print_stderr,
                reason = "the probe exits before any subscriber is installed"
            )]
            {
                eprintln!("--probe-capacity --measure: {error}");
            }
            let code = SessionExit::EnvIncompatible.as_i32();
            return ExitCode::from(u8::try_from(code).unwrap_or(u8::MAX));
        }
    };
    let limits = IdentityLimits {
        max_nodes: identity.max_nodes,
        max_edges: identity.max_edges,
    };
    let text = render_probe(kernel, &host_limits(), &limits, json, measured.as_deref());
    if let Err(error) = std::io::stdout().write_all(text.as_bytes()) {
        #[expect(
            clippy::print_stderr,
            reason = "the probe exits before any subscriber is installed"
        )]
        {
            eprintln!("--probe-capacity: could not write to stdout: {error}");
        }
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// The text [`print_probe`] prints.
fn render_probe(
    kernel: Kernel,
    limits: &DeviceLimits,
    identity: &IdentityLimits,
    json: bool,
    measured: Option<&[MeasuredSweep]>,
) -> String {
    let cells = probe(kernel, limits);
    let tiers = slowdown_curves(kernel);
    if json {
        let report = ProbeReport {
            kernel: kernel_name(kernel),
            usable_bytes: limits.usable_bytes(),
            one_part_ms_limit: ONE_PART_MAX_MS,
            identity: *identity,
            cells: &cells,
            tiers: &tiers,
            measured,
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
        "kernel {}: {} usable bytes, one part at most {ONE_PART_MAX_MS:.0} ms\n\
         identity: {} nodes, {} couplers (--capabilities)\n\
         {:<10} {:<8} {:>12} {:>16} {:>18} {:>10} {:>6} {:>9} tier\n",
        kernel_name(kernel),
        limits.usable_bytes(),
        identity.max_nodes,
        identity.max_edges,
        "graph",
        "type",
        "nodes",
        "couplers",
        "bytes/instance",
        "rung_bytes",
        "reads",
        "slowdown",
    );
    for cell in &cells {
        let slowdown = cell
            .slowdown
            .map_or_else(|| "-".to_owned(), |value| format!("{value:.2}"));
        text.push_str(&format!(
            "{:<10} {:<8} {:>12} {:>16} {:>18} {:>10} {:>6} {:>9} {}\n",
            cell.connectivity,
            precision_name(cell.precision),
            cell.nodes,
            cell.couplers,
            cell.bytes_per_instance,
            cell.rung_bytes,
            cell.reads,
            slowdown,
            cell.tier
        ));
    }
    text.push_str(&format!(
        "slowdown per spin update against the {} tier at degree {BASELINE_DEGREE}; \
         each point prices a complete model of degree + 1 nodes:\n",
        Storage::Threadgroup.name(kernel)
    ));
    for curve in &tiers {
        let points: Vec<String> = curve
            .slowdown
            .iter()
            .map(|point| format!("degree {} {:.2}", point.degree, point.slowdown))
            .collect();
        text.push_str(&format!(
            "{} ({} reads): {}\n",
            curve.tier,
            curve.reads,
            points.join(", ")
        ));
    }
    if let Some(measured) = measured {
        text.push_str(&format!(
            "one sweep of a degree-{BASELINE_DEGREE} model, measured against modelled:\n\
             {:<7} {:>8} {:>6} {:>12} {:>12} {:>7} pipeline\n",
            "tier", "nodes", "reads", "measured_ms", "modelled_ms", "ratio"
        ));
        for row in measured {
            text.push_str(&format!(
                "{:<7} {:>8} {:>6} {:>12.3} {:>12.3} {:>7.2} {}\n",
                row.tier,
                row.nodes,
                row.reads,
                row.measured_ms,
                row.modelled_ms,
                row.measured_ms / row.modelled_ms,
                row.pipeline
            ));
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::one_problem_sweep_ms;

    #[test]
    fn probe_reports_a_slowdown_curve() {
        let limits = host_limits();
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let curves = slowdown_curves(kernel);
            let tiers: Vec<_> = curves.iter().map(|curve| curve.tier).collect();
            let names: Vec<_> = runnable_storages(kernel)
                .iter()
                .map(|storage| storage.name(kernel))
                .collect();
            assert_eq!(tiers, names, "{kernel:?}");
            for curve in &curves {
                assert!(!curve.slowdown.is_empty(), "{kernel:?} {curve:?}");
                for pair in curve.slowdown.windows(2) {
                    assert!(pair[0].degree < pair[1].degree, "{kernel:?} {curve:?}");
                    assert!(pair[0].slowdown < pair[1].slowdown, "{kernel:?} {curve:?}");
                }
            }
            let baseline = &curves[0].slowdown[0];
            assert_eq!((baseline.degree, baseline.slowdown), (BASELINE_DEGREE, 1.0));
            for cell in probe(kernel, &limits) {
                assert!(cell.slowdown.is_some_and(|value| value > 0.0), "{cell:?}");
            }
            // A dense row spans every node, not the degree: a degree-20
            // model of 1,000 nodes walks 1,000 columns per update, as the
            // planner charges it.
            let (nodes, degree) = (1_000, BASELINE_DEGREE as f64);
            let per_update = update_ns(kernel, Storage::Dense, degree, nodes);
            let planned = one_problem_sweep_ms(kernel, Storage::Dense, nodes, degree);
            let updates = (nodes * MAX_READS) as f64;
            assert!(
                (per_update * updates / 1e6 - planned).abs() <= 1e-9 * planned,
                "{kernel:?}: {per_update} ns per update, {planned} ms per sweep"
            );
        }
    }
}
