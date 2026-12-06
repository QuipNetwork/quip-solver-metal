// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Pack validated motifs and energy layers into bounded device arrays.

use std::sync::Arc;

use super::{GraphError, Model, Motifs, OtsukaGraph, Topology, Weights};

use crate::capacity::{
    cluster_ell_slots, cluster_footprint, ClusterShape, DeviceLimits, Footprint,
};
use quip_solver_core::families::FamilyContext;
use quip_solver_core::ising_generators::descriptor::Contract;
use quip_solver_core::ising_generators::ice::twisted_dimer::local_gauges;
use quip_solver_core::ising_generators::ice::TWISTED_DIMER_V1;
use quip_solver_core::ising_generators::instance::Instance;
use thiserror::Error;

/// A packed neighbor uses 16 bits (`gpucluster.cu:123-124,226-228`).
/// Node positions 0 through 65535 are representable.
pub const MAX_PACKED_NODES: usize = 1 << 16;

/// ELL addressing multiplies slot by node count in signed int (`gpucluster.cu:123,226`).
pub const MAX_ELL_ENTRIES: usize = i32::MAX as usize;

/// Component sums use signed int atomic addition (`gpucluster.cu:233`).
const MAX_COMPONENT_FIELD: u64 = i32::MAX as u64;

/// Scale of the weak couplings in the anneal model of a session job, as the
/// CUDA miner runs; `QUIP_OTSUKA_WEAK_SCALE` overrides it. At 160 reads x
/// 65,536 sweeps on winning qblock 748 (2026-11-17), scales 1.0, 1.5, 2.0
/// and 3.0 reached -5,062.3k, -5,070.9k, -5,065.0k and -5,026.5k.
const WEAK_SCALE: f64 = 1.5;

/// `QUIP_OTSUKA_WEAK_SCALE` when it is set to a number, else `default`.
fn weak_scale(default: f64) -> f64 {
    std::env::var("QUIP_OTSUKA_WEAK_SCALE")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(default)
}

/// A rejection before device allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PrepareError {
    /// The model does not satisfy the CPU Otsuka graph contract.
    #[error(transparent)]
    Graph(#[from] GraphError),
    /// Only twisted-ice-dimer revision 1 is supported.
    #[error("the cluster preparation supports only quip/twisted-ice-dimer revision 1")]
    UnsupportedFamily,
    /// The canonical metadata does not contain readable tiles, gauges, and pairs.
    #[error("the family metadata does not contain valid tiles, gauges, and pairs")]
    Metadata,
    /// A device index or array length exceeds the kernel integer width.
    #[error("{array} exceeds the cluster kernel index width")]
    IndexOverflow {
        /// Array or index that failed the width check.
        array: &'static str,
    },
    /// A component could overflow its signed 32-bit residual accumulator.
    #[error("the sum of absolute residual couplings exceeds the component accumulator")]
    AccumulatorOverflow,
    /// No anneals were requested.
    #[error("the cluster launch must contain at least one anneal")]
    EmptyLaunch,
    /// Device allocations exceed the usable device memory.
    #[error("cluster device memory {requested} exceeds the usable budget {budget}")]
    DeviceMemory {
        /// Required device bytes.
        requested: usize,
        /// Usable device bytes after headroom.
        budget: usize,
    },
}

/// Why a state cannot be scored or permuted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SpinError {
    /// The spin count differs from the node count.
    #[error("the spin count differs from the node count")]
    Length,
    /// A spin is not a sign.
    #[error("spin {node} is not 1 or -1")]
    Value {
        /// Position in the supplied order.
        node: usize,
    },
}

/// Upload arrays for `Dev` in `gpucluster.cu:68-74`, in device node order.
/// All int arrays are 32-bit. Gauges upload as signed bytes, not file int32.
/// Tile, pair, gauge, and ELL arrays are flat for aligned device allocation
/// and reinterpretation as `int4`, `int2`, `char4`, and `int4` respectively.
#[derive(Debug)]
pub struct DeviceLayout {
    /// `[n, tiles, links, weak_width, all_width, colors]` (`gpucluster.cu:15-18`).
    pub header: [i32; 6],
    /// Four node indices per tile.
    pub tiles: Vec<i32>,
    /// Four local gauge signs per tile, in tile-position order.
    pub gauges: Vec<i8>,
    /// Two node indices per metadata pair.
    pub pairs: Vec<i32>,
    /// Packed residual adjacency in four-slot groups, padded with zero words;
    /// see [`ell_slot`].
    pub weak_ell: Vec<i32>,
    /// Packed original adjacency in four-slot groups, padded with zero words;
    /// see [`ell_slot`].
    pub all_ell: Vec<i32>,
    /// Contiguous color offsets, including zero and the final node count.
    pub color_off: Vec<i32>,
    /// Zero fields, uploaded explicitly for the kernel field pointer.
    pub h: Vec<i32>,
    /// One positive milli weight per tile.
    pub tile_w: Vec<i32>,
    /// One nonnegative milli bond weight per pair, subtracted from energy.
    pub link_w: Vec<i32>,
}

/// A validated original graph, its permutations, and bounded device inputs.
#[derive(Debug)]
pub struct PreparedGraph {
    original: OtsukaGraph,
    layout: DeviceLayout,
    footprint: Footprint,
}

impl PreparedGraph {
    /// Validate canonical coefficients and verified motifs, then prepare arrays.
    ///
    /// This low-level entry checks the same graph rules as the CPU port.
    /// The caller verifies the family metadata before supplying motifs.
    /// `anneals` counts concurrent anneals, one threadgroup each.
    ///
    /// # Errors
    /// Returns a graph, width, accumulator, launch, or capacity rejection before
    /// any device allocation. This module makes no Metal calls.
    pub fn new(
        model: &Model<'_>,
        motifs: &Motifs<'_>,
        weights: Weights,
        limits: &DeviceLimits,
        anneals: usize,
    ) -> Result<Self, PrepareError> {
        Self::build(
            OtsukaGraph::new(model, motifs, weights)?,
            limits,
            anneals,
            weak_scale(1.0),
        )
    }

    /// [`Self::new`] on a checked topology, for the salts of one lease:
    /// `h_milli` has one field per node of `topology` and `j_milli` one
    /// coupling per edge.
    ///
    /// # Errors
    /// The errors of [`Self::new`].
    pub fn on(
        topology: Arc<Topology>,
        h_milli: &[i32],
        j_milli: &[i32],
        motifs: &Motifs<'_>,
        weights: Weights,
        limits: &DeviceLimits,
        anneals: usize,
    ) -> Result<Self, PrepareError> {
        Self::on_scaled(
            topology,
            h_milli,
            j_milli,
            motifs,
            weights,
            limits,
            anneals,
            weak_scale(1.0),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the arguments of `on` and a scale"
    )]
    fn on_scaled(
        topology: Arc<Topology>,
        h_milli: &[i32],
        j_milli: &[i32],
        motifs: &Motifs<'_>,
        weights: Weights,
        limits: &DeviceLimits,
        anneals: usize,
        scale: f64,
    ) -> Result<Self, PrepareError> {
        Self::build(
            OtsukaGraph::on(topology, h_milli, j_milli, motifs, weights)?,
            limits,
            anneals,
            scale,
        )
    }

    /// Prepare the device arrays, with the weak couplings (|J| < 500 milli)
    /// of the anneal model scaled by `scale`. Energies stay exact.
    fn build(
        original: OtsukaGraph,
        limits: &DeviceLimits,
        anneals: usize,
        scale: f64,
    ) -> Result<Self, PrepareError> {
        let weights = original.weights;
        let n = original.num_nodes();
        if n > MAX_PACKED_NODES {
            return Err(PrepareError::IndexOverflow { array: "nodes" });
        }
        if anneals == 0 {
            return Err(PrepareError::EmptyLaunch);
        }
        check_residual_sum(original.weak.iter().copied())?;
        let coloring = original.topology.coloring();
        let ends = original.topology.ends();
        let inverse = &coloring.original_to_device;
        let all_deg = degrees(n, ends, &original.j, inverse);
        // Keep original edge order for the residual ELL, as prep.py does.
        let weak_deg = degrees(n, ends, &original.weak, inverse);
        let shape = ClusterShape {
            nodes: n,
            tiles: original.tiles.len(),
            links: original.pairs.len(),
            weak_width: weak_deg.iter().copied().max().unwrap_or(0),
            all_width: all_deg.iter().copied().max().unwrap_or(0),
            colors: coloring.offsets.len() - 1,
        };
        check_widths(shape)?;
        let footprint = cluster_footprint(shape);
        if footprint.total(anneals, 1) > limits.usable_bytes() {
            return Err(PrepareError::DeviceMemory {
                requested: footprint.total(anneals, 1),
                budget: limits.usable_bytes(),
            });
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a weak coupling is below 500 milli and the scale is small"
        )]
        let scaled = |j: i32| {
            if j.abs() < 500 {
                (f64::from(j) * scale).round() as i32
            } else {
                j
            }
        };
        let dev_j: Vec<i32> = original.j.iter().map(|&j| scaled(j)).collect();
        let dev_weak: Vec<i32> = original
            .j
            .iter()
            .zip(&original.weak)
            .map(|(&j, &w)| if j.abs() < 500 { scaled(w) } else { w })
            .collect();
        let weak_ell = ell(ends, &dev_weak, inverse, &weak_deg)?;
        let all_ell = ell(ends, &dev_j, inverse, &all_deg)?;
        let original_to_device = inverse;
        let id = |u: usize| int_index(original_to_device[u], "motif node");
        let tiles = original
            .tiles
            .iter()
            .flat_map(|tile| tile.nodes)
            .map(id)
            .collect::<Result<_, _>>()?;
        let gauges = original.tiles.iter().flat_map(|tile| tile.gauge).collect();
        let pairs = original
            .pairs
            .iter()
            .flat_map(|&(u, v)| [u, v])
            .map(id)
            .collect::<Result<_, _>>()?;
        let header = [
            shape.nodes,
            shape.tiles,
            shape.links,
            shape.weak_width,
            shape.all_width,
            shape.colors,
        ]
        .map(|value| int_index(value, "header"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let layout = DeviceLayout {
            header: [
                header[0], header[1], header[2], header[3], header[4], header[5],
            ],
            tiles,
            gauges,
            pairs,
            weak_ell,
            all_ell,
            color_off: coloring
                .offsets
                .iter()
                .map(|&off| int_index(off, "color offsets"))
                .collect::<Result<_, _>>()?,
            h: vec![0; n],
            tile_w: vec![weights.tile_milli; shape.tiles],
            link_w: vec![weights.pair_milli; shape.links],
        };
        Ok(Self {
            original,
            layout,
            footprint,
        })
    }

    /// Prepare a session-validated canonical instance under its family contract.
    ///
    /// The caller must validate the instance against `contract` and its declared
    /// parameters first. Prefer [`Self::from_family`] for session jobs.
    ///
    /// # Errors
    /// Returns unsupported family or unreadable metadata, then the same errors
    /// as [`Self::new`]. The instance offset stays with the session for scoring.
    pub fn from_instance(
        instance: &Instance,
        contract: &Contract,
        weights: Weights,
        limits: &DeviceLimits,
        anneals: usize,
    ) -> Result<Self, PrepareError> {
        Self::from_instance_scaled(
            instance,
            contract,
            weights,
            limits,
            anneals,
            weak_scale(1.0),
        )
    }

    fn from_instance_scaled(
        instance: &Instance,
        contract: &Contract,
        weights: Weights,
        limits: &DeviceLimits,
        anneals: usize,
        scale: f64,
    ) -> Result<Self, PrepareError> {
        if contract.family_id != TWISTED_DIMER_V1.family_id
            || contract.revision != TWISTED_DIMER_V1.revision
        {
            return Err(PrepareError::UnsupportedFamily);
        }
        let (tiles, gauges) = local_gauges(instance).ok_or(PrepareError::Metadata)?;
        let pairs = metadata_pairs(instance.metadata()).ok_or(PrepareError::Metadata)?;
        let motifs = Motifs {
            tiles: &tiles,
            gauges: &gauges,
            pairs: &pairs,
        };
        // The salts of a lease share their nodes and edges. An edge list
        // that fails its checks goes through `new`, which reports the first
        // error in the order of the CPU port.
        match Topology::shared(instance.h().len(), instance.edges()) {
            Ok(topology) => Self::on_scaled(
                topology,
                instance.h(),
                instance.j(),
                &motifs,
                weights,
                limits,
                anneals,
                scale,
            ),
            Err(_) => Self::build(
                OtsukaGraph::new(
                    &Model {
                        h_milli: instance.h(),
                        edges: instance.edges(),
                        j_milli: instance.j(),
                    },
                    &motifs,
                    weights,
                )?,
                limits,
                anneals,
                scale,
            ),
        }
    }

    /// Prepare a salt that a family lease generated, with the weak couplings
    /// scaled by 1.5 as for session jobs; `QUIP_OTSUKA_WEAK_SCALE`
    /// overrides the scale.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::from_instance`].
    pub fn from_lease(
        instance: &Instance,
        contract: &Contract,
        weights: Weights,
        limits: &DeviceLimits,
        anneals: usize,
    ) -> Result<Self, PrepareError> {
        Self::from_instance_scaled(
            instance,
            contract,
            weights,
            limits,
            anneals,
            weak_scale(WEAK_SCALE),
        )
    }

    /// Read the bound canonical instance supplied by a lease or explicit job.
    /// The anneal model scales the weak couplings by 1.5, as the CUDA miner
    /// runs; `QUIP_OTSUKA_WEAK_SCALE` overrides the scale.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::from_instance`].
    pub fn from_family(
        family: &FamilyContext,
        weights: Weights,
        limits: &DeviceLimits,
        anneals: usize,
    ) -> Result<Self, PrepareError> {
        Self::from_instance_scaled(
            family.instance(),
            family.contract(),
            weights,
            limits,
            anneals,
            weak_scale(WEAK_SCALE),
        )
    }

    /// Immutable upload arrays in device node order.
    #[must_use]
    pub fn layout(&self) -> &DeviceLayout {
        &self.layout
    }

    /// Original coefficients and motifs for rescoring in original node order.
    #[must_use]
    pub fn original_graph(&self) -> &OtsukaGraph {
        &self.original
    }

    /// Device position to original position: `device[k] = original[perm[k]]`.
    #[must_use]
    pub fn device_to_original(&self) -> &[usize] {
        &self.original.topology.coloring().device_to_original
    }

    /// Original position to device position, the explicit inverse permutation.
    #[must_use]
    pub fn original_to_device(&self) -> &[usize] {
        &self.original.topology.coloring().original_to_device
    }

    /// Checked device allocation estimate for the requested concurrent anneals.
    #[must_use]
    pub fn footprint(&self) -> Footprint {
        self.footprint
    }

    fn check_spins(&self, spins: &[i8]) -> Result<(), SpinError> {
        if spins.len() != self.original.num_nodes() {
            return Err(SpinError::Length);
        }
        if let Some(node) = spins.iter().position(|&s| s != 1 && s != -1) {
            return Err(SpinError::Value { node });
        }
        Ok(())
    }

    /// Convert an original-order state to device order.
    ///
    /// # Errors
    /// Returns [`SpinError`] for a wrong length or a spin that is not a sign.
    pub fn permute(&self, spins: &[i8]) -> Result<Vec<i8>, SpinError> {
        self.check_spins(spins)?;
        Ok(self
            .device_to_original()
            .iter()
            .map(|&old| spins[old])
            .collect())
    }

    /// Restore a device-order state to original order before returning spins.
    ///
    /// # Errors
    /// Returns [`SpinError`] for a wrong length or a spin that is not a sign.
    pub fn unpermute(&self, spins: &[i8]) -> Result<Vec<i8>, SpinError> {
        self.check_spins(spins)?;
        Ok(self
            .original_to_device()
            .iter()
            .map(|&new| spins[new])
            .collect())
    }

    /// Original energy in milli, without the session-owned offset.
    ///
    /// # Errors
    /// Returns [`SpinError`] for a wrong length or a spin that is not a sign.
    pub fn energy(&self, spins: &[i8]) -> Result<i64, SpinError> {
        self.check_spins(spins)?;
        Ok(self.original.energy(spins))
    }

    /// Weighted tile and pair energy in milli, on original-order spins.
    ///
    /// # Errors
    /// Returns [`SpinError`] for a wrong length or a spin that is not a sign.
    pub fn strong_energy(&self, spins: &[i8]) -> Result<i64, SpinError> {
        self.check_spins(spins)?;
        Ok(self.original.strong_energy(spins))
    }

    /// Non-motif energy plus softened motif residuals, on original-order spins.
    ///
    /// # Errors
    /// Returns [`SpinError`] for a wrong length or a spin that is not a sign.
    pub fn weak_energy(&self, spins: &[i8]) -> Result<i64, SpinError> {
        self.check_spins(spins)?;
        Ok(self.original.weak_energy(spins))
    }

    /// `(tile, link, residual)` energies in milli, on original-order spins.
    /// Fields are zero under the admitted contract.
    ///
    /// # Errors
    /// Returns [`SpinError`] for a wrong length or a spin that is not a sign.
    pub fn split_energies(&self, spins: &[i8]) -> Result<(i64, i64, i64), SpinError> {
        self.check_spins(spins)?;
        let link: i64 = self
            .original
            .pairs
            .iter()
            .map(|&(u, v)| {
                -i64::from(self.original.weights.pair_milli) * i64::from(spins[u] * spins[v])
            })
            .sum();
        let strong = self.original.strong_energy(spins);
        Ok((strong - link, link, self.original.energy(spins) - strong))
    }
}

fn int_index(value: usize, array: &'static str) -> Result<i32, PrepareError> {
    i32::try_from(value).map_err(|_| PrepareError::IndexOverflow { array })
}

fn check_widths(shape: ClusterShape) -> Result<(), PrepareError> {
    for (array, count) in [
        ("tile indices", shape.tiles.saturating_mul(4)),
        ("pair indices", shape.links.saturating_mul(2)),
        (
            "weak ELL",
            shape
                .nodes
                .saturating_mul(cluster_ell_slots(shape.weak_width)),
        ),
        (
            "all ELL",
            shape
                .nodes
                .saturating_mul(cluster_ell_slots(shape.all_width)),
        ),
        ("color offsets", shape.colors.saturating_add(1)),
    ] {
        if count > MAX_ELL_ENTRIES {
            return Err(PrepareError::IndexOverflow { array });
        }
    }
    Ok(())
}

fn check_residual_sum(couplings: impl Iterator<Item = i32>) -> Result<(), PrepareError> {
    let sum = couplings.fold(0_u64, |sum, j| {
        sum.saturating_add(u64::from(j.unsigned_abs()))
    });
    if sum > MAX_COMPONENT_FIELD {
        return Err(PrepareError::AccumulatorOverflow);
    }
    Ok(())
}

/// The nonzero degree of each device node. An edge with a zero coupling has
/// no table entry.
fn degrees(n: usize, ends: &[(usize, usize)], j: &[i32], inverse: &[usize]) -> Vec<usize> {
    let mut deg = vec![0; n];
    for (&(u, v), &j) in ends.iter().zip(j) {
        if j != 0 {
            deg[inverse[u]] += 1;
            deg[inverse[v]] += 1;
        }
    }
    deg
}

/// The index of slot `slot` of node `node` in an ELL table of `n` nodes: the
/// table stores four-slot groups, group-major, so each node's group is one
/// aligned `int4`.
#[must_use]
pub fn ell_slot(n: usize, node: usize, slot: usize) -> usize {
    ((slot / 4) * n + node) * 4 + slot % 4
}

/// The packed adjacency of the nonzero couplings, in the order of
/// [`ell_slot`]. Each row holds the edges that start at its node, in edge
/// order, then the edges that end there: `prep.py` concatenates the forward
/// halves before the reverse halves.
fn ell(
    ends: &[(usize, usize)],
    j: &[i32],
    inverse: &[usize],
    deg: &[usize],
) -> Result<Vec<i32>, PrepareError> {
    let n = deg.len();
    let width = deg.iter().copied().max().unwrap_or(0);
    let mut table = vec![0; cluster_ell_slots(width) * n];
    let mut filled = vec![0; n];
    for reverse in [false, true] {
        for (&(u, v), &j) in ends.iter().zip(j) {
            if j == 0 {
                continue;
            }
            let (u, v) = if reverse { (v, u) } else { (u, v) };
            let (u, v) = (inverse[u], inverse[v]);
            let neighbor =
                u16::try_from(v).map_err(|_| PrepareError::IndexOverflow { array: "neighbor" })?;
            let coupling =
                i16::try_from(j).map_err(|_| PrepareError::IndexOverflow { array: "coupling" })?;
            let word =
                u32::from(neighbor) << 16 | u32::from(u16::from_ne_bytes(coupling.to_ne_bytes()));
            table[ell_slot(n, u, filled[u])] = i32::from_ne_bytes(word.to_ne_bytes());
            filled[u] += 1;
        }
    }
    Ok(table)
}

fn metadata_pairs(region: &[u8]) -> Option<Vec<(u32, u32)>> {
    let (count, mut rest) = region.split_first_chunk::<2>()?;
    for _ in 0..u16::from_le_bytes(*count) {
        let (header, tail) = rest.split_first_chunk::<6>()?;
        let len = usize::try_from(u32::from_le_bytes(header[2..6].try_into().ok()?)).ok()?;
        let (payload, next) = tail.split_at_checked(len)?;
        rest = next;
        if u16::from_le_bytes([header[0], header[1]]) != 3 {
            continue;
        }
        let (count, data) = payload.split_first_chunk::<4>()?;
        let (pairs, tail) = data.as_chunks::<8>();
        if !tail.is_empty() || usize::try_from(u32::from_le_bytes(*count)).ok()? != pairs.len() {
            return None;
        }
        return pairs
            .iter()
            .map(|p| {
                Some((
                    u32::from_le_bytes(p[..4].try_into().ok()?),
                    u32::from_le_bytes(p[4..].try_into().ok()?),
                ))
            })
            .collect();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_accumulator_rejects_the_first_overflow() {
        assert_eq!(check_residual_sum([i32::MAX].into_iter()), Ok(()));
        assert_eq!(
            check_residual_sum([i32::MAX, -1].into_iter()),
            Err(PrepareError::AccumulatorOverflow)
        );
        assert_eq!(
            check_residual_sum([i32::MIN].into_iter()),
            Err(PrepareError::AccumulatorOverflow)
        );
    }

    #[test]
    fn kernel_array_products_cannot_overflow_signed_addressing() {
        let shape = ClusterShape {
            nodes: 65_536,
            tiles: 0,
            links: 0,
            weak_width: 0,
            all_width: 32_768,
            colors: 1,
        };
        assert_eq!(
            check_widths(shape),
            Err(PrepareError::IndexOverflow { array: "all ELL" })
        );
        // Rows pad to whole four-slot groups.
        assert_eq!(
            check_widths(ClusterShape {
                all_width: 32_765,
                ..shape
            }),
            Err(PrepareError::IndexOverflow { array: "all ELL" })
        );
        assert_eq!(
            check_widths(ClusterShape {
                all_width: 32_764,
                ..shape
            }),
            Ok(())
        );
        assert_eq!(
            check_widths(ClusterShape {
                tiles: usize::MAX,
                ..shape
            }),
            Err(PrepareError::IndexOverflow {
                array: "tile indices"
            })
        );
    }

    #[test]
    fn pair_payload_lengths_and_truncation_are_checked() {
        let mut region = vec![1, 0, 3, 0, 12, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0];
        assert_eq!(metadata_pairs(&region), Some(vec![(1, 3)]));
        region[8] = 2;
        assert_eq!(metadata_pairs(&region), None);
        for end in 0..region.len() {
            assert_eq!(metadata_pairs(&region[..end]), None);
        }
    }
}
