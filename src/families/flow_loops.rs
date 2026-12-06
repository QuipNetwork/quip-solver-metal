// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Independent constrained Metal chains for F-static and adapted P. Port of
//! the CUDA `src/families/flow_loops.rs`; the kernel is `kernels/flow_loops.metal`.
//!
//! CPU-12 ec84be8a, src/families/flow_loops.rs:1-55 defines the conserved
//! moves and score. This policy uses fixed work and strict improvements.
//! Every returned replica receives an independent direct check and exact
//! original-model rescore. Replica positions always retain start order.
//! The deterministic policy ignores the session seed and sweep count.
//! Cold reads are identical copies of the exact baseline orientation.

mod device;
mod sampler;
pub mod task;

pub use sampler::{FlowLoopsSampler, METAL_FLOW_LOOPS_IDENTITY};
pub use task::{
    orient, parse_charges, parse_incidence, parse_link_costs, FlowError, LinkCosts, LinkTask, Mode,
    Outcome, TaskError,
};

use crate::capacity::{flow_loop_footprint, DeviceLimits, Footprint};
use quip_solver_core::ising_generators::descriptor::Contract;
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::ising_generators::square::{Axis, Boundary};
use std::collections::BTreeMap;
use std::time::Duration;

/// Largest F-static link count Metal admits: open side 10.
/// See [`max_links`].
pub const MAX_LINKS_FLOW_STATIC: usize = 220;

/// Largest adapted-P link count Metal admits: open side 20. See
/// [`max_links`].
pub const MAX_LINKS_POLARITON: usize = 840;

/// The advertised node limit: the smaller cap, because a capability lists
/// one size for every claimed family. Each family is admitted up to its own
/// cap ([`max_links`]).
pub const MAX_LINKS: usize = if MAX_LINKS_FLOW_STATIC < MAX_LINKS_POLARITON {
    MAX_LINKS_FLOW_STATIC
} else {
    MAX_LINKS_POLARITON
};

/// Largest link count Metal admits for `mode`. One pass runs in one command
/// buffer, and its worst measured time must stay at or under a third of the
/// 400 ms budget of one GPU part (`sampler::ONE_PART_MAX_MS`), for slower
/// Apple GPUs. CUDA advertises 8,320 for both families.
///
/// Worst single pass from random starts, 256 replicas, release build, on an
/// Apple M4 Max with 40 GPU cores (the time barely changes from 16 to 256
/// replicas):
///
/// | links (open side) | F-static | adapted P |
/// |---|---|---|
/// | 180 (9) | 55.1 ms | |
/// | 220 (10) | 104.7 ms | 8.9 ms |
/// | 264 (11) | 159.4 ms | |
/// | 312 (12) | 137.7 ms | 20.3 ms |
/// | 420 (14) | 325.8 ms | 33.8 ms |
/// | 544 (16) | 304.2 ms | 50.3 ms |
/// | 684 (18) | 510.1 ms | 91.1 ms |
/// | 840 (20) | | 119.2 ms |
/// | 924 (21) | | 152.8 ms |
/// | 1,012 (22) | | 192.5 ms |
/// | 1,200 (24) | | 291.5 ms |
/// | 1,624 (28) | | 473.0 ms |
/// | 2,112 (32) | 1,484.5 ms | 842.3 ms |
/// | 4,704 (48) | 3,570.8 ms | 3,220.9 ms |
///
/// F-static stops at 220 links: the worst of four runs was 104.7 ms, and
/// 264 links take 159.4 ms. Adapted P stops at 840 links (119.2 ms).
#[must_use]
pub const fn max_links(mode: Mode) -> usize {
    match mode {
        Mode::FlowStatic => MAX_LINKS_FLOW_STATIC,
        Mode::AdaptedP => MAX_LINKS_POLARITON,
    }
}

/// Score ordered first by pin loss, then by mismatched link costs.
/// CPU-12 flow_loops.rs:94-136.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Score {
    /// Sum of squared charge gaps at labeled vertices.
    pub gap_squares: u64,
    /// Cost of links whose spin differs from the requested direction.
    pub objective: u64,
}

/// Direct CPU-12 score. Invalid orientations return `None`.
#[must_use]
pub fn score(task: &LinkTask, spins: &[i8]) -> Option<Score> {
    let check = task.check(spins)?;
    let mut gap_squares = 0_u64;
    for (label, &charge) in task.labels().iter().zip(&check.charges) {
        if let Some(label) = label {
            let gap = i64::from(charge) - i64::from(*label);
            gap_squares = gap_squares.checked_add(gap.unsigned_abs().pow(2))?;
        }
    }
    Some(Score {
        gap_squares,
        objective: check.objective,
    })
}

/// Admission, execution, or validation failure. No invalid replica is returned.
#[derive(Debug, thiserror::Error)]
pub enum LoopError {
    /// Canonical family decoding failed.
    #[error(transparent)]
    Task(#[from] TaskError),
    /// There are no starts.
    #[error("no input state")]
    Empty,
    /// A supplied start has the wrong length or an invalid spin.
    #[error("input state {index}: {why}")]
    Start {
        /// Position in start order.
        index: usize,
        /// Rejection detail.
        why: &'static str,
    },
    /// Invalid work count or integer range.
    #[error("flow-loop parameter: {0}")]
    Parameter(&'static str),
    /// The admitted shape exceeds usable free memory.
    #[error("flow-loop allocation needs {requested} bytes, budget {budget}")]
    Memory {
        /// Total estimated allocation including headroom.
        requested: usize,
        /// Usable memory budget.
        budget: usize,
    },
    /// A returned state disagrees with direct host checks.
    #[error("replica {replica} fails direct validation: {why}")]
    Rescore {
        /// Position in start order.
        replica: usize,
        /// Rejection detail.
        why: &'static str,
    },
    /// Opening the device or compiling the kernel failed.
    #[error(transparent)]
    Metal(#[from] crate::metal_device::MetalError),
    /// The command buffer did not complete.
    #[error("flow-loop command buffer ended with status {0}")]
    CommandBuffer(String),
}

/// Signed physical incidence and directed short cycles. Indices retain link order.
#[derive(Clone, Debug)]
pub struct LoopLayout {
    ends: Vec<i32>,
    incidence: Vec<i32>,
    labels: Vec<i32>,
    costs: Vec<i64>,
    targets: Vec<i8>,
    cycles: Vec<i32>,
}

impl LoopLayout {
    /// Pack the oracle lattice, including free vertices and parallel links.
    ///
    /// # Panics
    /// Only if `SquareLattice` breaks its bounded index contract.
    #[must_use]
    #[expect(
        clippy::expect_used,
        reason = "every index below link_count names a lattice link"
    )]
    pub fn new(task: &LinkTask) -> Self {
        let lattice = task.lattice();
        let mut ends = Vec::new();
        for e in 0..lattice.link_count() {
            let link = lattice.link(e).expect("lattice link");
            ends.extend([int(link.tail), int(link.head)]);
        }
        let mut incidence = Vec::new();
        for v in 0..lattice.vertex_count() {
            let mut row = [0_i32; 4];
            for (slot, &(e, sign)) in row.iter_mut().zip(lattice.incident(v)) {
                *slot = int(e + 1) * i32::from(sign);
            }
            incidence.extend(row);
        }
        let links = task.positions().len();
        Self {
            ends,
            incidence,
            labels: task
                .labels()
                .iter()
                .map(|l| l.map_or(127, i32::from))
                .collect(),
            costs: task.costs().map_or_else(
                || vec![0; links],
                |c| c.costs.iter().map(|&v| i64::from(v)).collect(),
            ),
            targets: task
                .costs()
                .map_or_else(|| vec![1; links], |c| c.targets.clone()),
            cycles: short_cycles(task),
        }
    }

    /// Five integers per cycle: length, then signed one-based link indices.
    #[must_use]
    pub fn cycles(&self) -> &[i32] {
        &self.cycles
    }
}

#[expect(clippy::expect_used, reason = "the square lattice bounds every index")]
fn int(v: u32) -> i32 {
    // SquareLattice bounds the side at 64: at most 8,320 links.
    i32::try_from(v).expect("square lattice index fits i32")
}

// CPU-12 flow_loops.rs:380-419, with signed one-based links in each row.
#[expect(
    clippy::expect_used,
    reason = "every index below link_count names a lattice link"
)]
fn short_cycles(task: &LinkTask) -> Vec<i32> {
    let lattice = task.lattice();
    let side = u32::from(lattice.side());
    let width = match lattice.boundary() {
        Boundary::Open => side + 1,
        Boundary::Periodic => side,
    };
    let mut owned = vec![[0; 2]; lattice.vertex_count() as usize];
    let mut parallel = BTreeMap::<(u32, u32), Vec<(i32, i32)>>::new();
    for e in 0..lattice.link_count() {
        let l = lattice.link(e).expect("lattice link");
        owned[l.tail as usize][usize::from(l.axis == Axis::Y)] = int(e + 1);
        let key = (l.tail.min(l.head), l.tail.max(l.head));
        parallel
            .entry(key)
            .or_default()
            .push((int(e + 1), if l.tail < l.head { 1 } else { -1 }));
    }
    let at = |x: u32, y: u32| ((y % width) * width + x % width) as usize;
    let mut cycles = Vec::new();
    for y in 0..side {
        for x in 0..side {
            cycles.extend([
                4,
                owned[at(x, y)][0],
                owned[at(x + 1, y)][1],
                -owned[at(x, y + 1)][0],
                -owned[at(x, y)][1],
            ]);
        }
    }
    for links in parallel.values() {
        for (i, &(e, sense)) in links.iter().enumerate() {
            for &(f, other) in &links[i + 1..] {
                cycles.extend([2, e, -sense * other * f, 0, 0]);
            }
        }
    }
    cycles
}

/// Validated family task and the original integer model.
#[derive(Clone, Debug)]
pub struct FlowProblem {
    task: LinkTask,
    instance: Instance,
    layout: LoopLayout,
    weight: u64,
    mode: Mode,
}

impl FlowProblem {
    /// Decode with CPU-12's canonical admission before packing device data.
    ///
    /// # Errors
    /// Returns typed metadata or accumulator errors, without opening Metal.
    pub fn from_instance(
        contract: &Contract,
        params: &[u8],
        instance: &Instance,
    ) -> Result<Self, LoopError> {
        let (mode, task) = LinkTask::from_instance(contract, params, instance)?;
        let weight = match mode {
            Mode::FlowStatic => {
                let bytes =
                    section(instance.metadata(), task::KIND_FLOW).ok_or(TaskError::Metadata)?;
                u64::from_le_bytes(bytes[..8].try_into().map_err(|_| TaskError::Metadata)?)
            }
            Mode::AdaptedP => 250,
        };
        let mut gaps = 0_u64;
        for (v, label) in (0_u32..).zip(task.labels()) {
            if let Some(q) = label {
                let bound = u64::from(lattice_degree(&task, v)) + i64::from(*q).unsigned_abs();
                gaps = gaps
                    .checked_add(bound * bound)
                    .ok_or(LoopError::Parameter("gap range overflow"))?;
            }
        }
        let objective: u64 = task
            .costs()
            .map_or(0, |c| c.costs.iter().map(|&c| u64::from(c)).sum());
        let max_energy = i128::from(weight) * i128::from(gaps) / 2 + i128::from(objective);
        let model_bound: i128 = instance
            .h()
            .iter()
            .chain(instance.j())
            .map(|&c| i128::from(c).abs())
            .sum();
        if max_energy > i128::from(i64::MAX)
            || model_bound + i128::from(instance.offset_milli()).abs() > i128::from(i64::MAX)
        {
            return Err(LoopError::Parameter("exact milli accumulator exceeds i64"));
        }
        let layout = LoopLayout::new(&task);
        Ok(Self {
            task,
            instance: instance.clone(),
            layout,
            weight,
            mode,
        })
    }

    /// The physical task in canonical link order.
    #[must_use]
    pub const fn task(&self) -> &LinkTask {
        &self.task
    }

    /// Check work counts, starts, integer dimensions, and memory before allocation.
    /// Starts are in original model node order.
    ///
    /// `free_bytes` is the planning memory; 4/5 of it is usable, as
    /// [`DeviceLimits::usable_bytes`] computes.
    ///
    /// # Errors
    /// Returns a start, parameter, or memory error. This method makes no Metal calls.
    pub fn admit(
        &self,
        starts: &[Vec<i8>],
        passes: u32,
        free_bytes: usize,
    ) -> Result<Footprint, LoopError> {
        if starts.is_empty() {
            return Err(LoopError::Empty);
        }
        if self.task.positions().len() > max_links(self.mode) {
            return Err(LoopError::Parameter(
                "links exceed the Metal per-pass watchdog bound",
            ));
        }
        if passes == 0 || passes > 10_000 || i32::try_from(starts.len()).is_err() {
            return Err(LoopError::Parameter(
                "passes must be in 1..=10000 and replicas must fit i32",
            ));
        }
        for (index, start) in starts.iter().enumerate() {
            if start.len() != self.task.positions().len()
                || start.iter().any(|&s| s != 1 && s != -1)
            {
                return Err(LoopError::Start {
                    index,
                    why: "expected one +1 or -1 per node",
                });
            }
        }
        let footprint = flow_loop_footprint(
            self.task.positions().len(),
            self.task.labels().len(),
            self.layout.cycles.len() / 5,
        );
        let total = footprint.total(starts.len(), 1);
        let budget = DeviceLimits {
            memory_bytes: free_bytes,
            max_buffer_bytes: free_bytes,
        }
        .usable_bytes();
        if total > budget || total > isize::MAX.unsigned_abs() {
            return Err(LoopError::Memory {
                requested: total,
                budget,
            });
        }
        Ok(footprint)
    }

    /// Exact original-model energy, without the instance offset, in node order.
    ///
    /// # Errors
    /// Rejects invalid spin vectors or an overflowing result.
    pub fn energy(&self, spins: &[i8]) -> Result<i64, LoopError> {
        if spins.len() != self.instance.h().len() || spins.iter().any(|&s| s != 1 && s != -1) {
            return Err(LoopError::Parameter("invalid model orientation"));
        }
        let mut total = 0_i128;
        for (&s, &h) in spins.iter().zip(self.instance.h()) {
            total += i128::from(s) * i128::from(h);
        }
        for (&(u, v), &j) in self.instance.edges().iter().zip(self.instance.j()) {
            total += i128::from(j) * i128::from(spins[u as usize]) * i128::from(spins[v as usize]);
        }
        i64::try_from(total).map_err(|_| LoopError::Parameter("model energy exceeds i64"))
    }

    /// Physical loss including the instance offset.
    ///
    /// # Errors
    /// Rejects scores outside the exact integer range.
    pub fn score_energy(&self, score: Score) -> Result<i64, LoopError> {
        let loss = i128::from(score.objective)
            + i128::from(self.weight) * i128::from(score.gap_squares) / 2;
        i64::try_from(loss).map_err(|_| LoopError::Parameter("score energy exceeds i64"))
    }

    /// Run independent fixed-work chains. Every replica is returned in start order.
    ///
    /// # Errors
    /// Rejects admission, device, compilation, or direct-check failures.
    pub fn run(
        &self,
        device: usize,
        starts: &[Vec<i8>],
        passes: u32,
    ) -> Result<FlowRun, LoopError> {
        self.admit(starts, passes, usize::MAX)?;
        device::run(self, device, starts, passes, device::Dispatch::PerPass)
    }

    /// [`Self::run`] with every pass in one command buffer, as the CUDA
    /// launch runs them. Test builds only: the reference for the per-pass
    /// split, which a library caller cannot reach.
    #[cfg(test)]
    fn run_single_launch(
        &self,
        device: usize,
        starts: &[Vec<i8>],
        passes: u32,
    ) -> Result<FlowRun, LoopError> {
        self.admit(starts, passes, usize::MAX)?;
        device::run(self, device, starts, passes, device::Dispatch::Single)
    }

    // CPU-12 flow_loops.rs:488-530, extended to compare each final replica
    // against its start and the device's running charges and exact score.
    fn validate(
        &self,
        replica: usize,
        start: &[i8],
        links: &[i8],
        charges: &[i32],
        reported: &[i64],
        status: i32,
    ) -> Result<(Vec<i8>, Score, i64), LoopError> {
        let bad = |why| LoopError::Rescore { replica, why };
        if status != 0 {
            return Err(bad("a device move failed its direct check"));
        }
        let check = self
            .task
            .check(links)
            .ok_or_else(|| bad("invalid returned orientation"))?;
        let direct = score(&self.task, links).ok_or_else(|| bad("direct score overflow"))?;
        if !check
            .charges
            .iter()
            .map(|&q| i32::from(q))
            .eq(charges.iter().copied())
        {
            return Err(bad("running charges differ"));
        }
        let values = [
            i64::try_from(direct.gap_squares).map_err(|_| bad("gap range"))?,
            i64::try_from(direct.objective).map_err(|_| bad("objective range"))?,
        ];
        if reported != values {
            return Err(bad("running score differs"));
        }
        let before = self.task.check(start).ok_or_else(|| bad("invalid start"))?;
        let mut flux = 0_i64;
        for ((label, &a), &b) in self
            .task
            .labels()
            .iter()
            .zip(&check.charges)
            .zip(&before.charges)
        {
            flux += i64::from(a) - i64::from(b);
            if let Some(label) = label {
                if (i64::from(a) - i64::from(*label)).abs()
                    > (i64::from(b) - i64::from(*label)).abs()
                {
                    return Err(bad("a pin moved further from its label"));
                }
            }
        }
        if flux != 0 || direct > score(&self.task, start).ok_or_else(|| bad("start score"))? {
            return Err(bad("flux or score worsened"));
        }
        let nodes = self
            .task
            .node_spins(links)
            .ok_or_else(|| bad("permutation failed"))?;
        let energy = self.energy(&nodes)?;
        if energy.checked_add(self.instance.offset_milli()) != Some(self.score_energy(direct)?) {
            return Err(bad("original model and physical score disagree"));
        }
        Ok((nodes, direct, energy))
    }
}

#[expect(
    clippy::expect_used,
    reason = "labels has one entry per lattice vertex"
)]
fn lattice_degree(task: &LinkTask, v: u32) -> u8 {
    task.lattice().degree(v).expect("lattice vertex")
}

/// Every replica final state with measured execution stages.
#[derive(Debug)]
pub struct FlowRun {
    /// Final states in original model node order.
    pub spins: Vec<Vec<i8>>,
    /// Direct host scores, in start order.
    pub scores: Vec<Score>,
    /// Exact original-model energies without the instance offset.
    pub energies: Vec<i64>,
    /// Synchronized kernel execution time, excluding compilation and transfers.
    pub launch_time: Duration,
    /// GPU time of each command buffer, in order: one per pass that ran,
    /// or one for a single launch.
    pub pass_times: Vec<Duration>,
    /// Synchronized upload and download time.
    pub transfer_time: Duration,
    /// Final direct host validation time.
    pub validation_time: Duration,
}

// CPU-12 otsuka_sampler.rs:68-85: counted little-endian TLV sections.
pub(crate) fn section(metadata: &[u8], kind: u16) -> Option<&[u8]> {
    let (count, mut rest) = metadata.split_first_chunk::<2>()?;
    for _ in 0..u16::from_le_bytes(*count) {
        let (head, tail) = rest.split_first_chunk::<6>()?;
        let len = usize::try_from(u32::from_le_bytes([head[2], head[3], head[4], head[5]])).ok()?;
        let (payload, next) = tail.split_at_checked(len)?;
        if u16::from_le_bytes([head[0], head[1]]) == kind {
            return Some(payload);
        }
        rest = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{orient, FlowProblem, Outcome};
    use quip_solver_core::ising_generators::descriptor::Contract;
    use quip_solver_core::ising_generators::family::BaseTopology;
    use quip_solver_core::ising_generators::flow::FLOW_V1;
    use quip_solver_core::ising_generators::instance::Instance;
    use quip_solver_core::ising_generators::polariton::POLARITON_V1;

    fn instance(contract: &Contract, name: &str, nonce: u8) -> (Vec<u8>, Instance) {
        use quip_solver_conformance::families::{export_instances, reference_revision};
        let t = quip_solver_conformance::topology(name).unwrap();
        let topology = BaseTopology::new(t.nodes, &t.edges).unwrap();
        let reference = reference_revision(contract.family_id, contract.revision).unwrap();
        for &params in reference.params {
            if let Ok(built) = export_instances(contract, params, &topology, &[[nonce; 32]]) {
                if let Some(i) = built.into_iter().find_map(Result::ok) {
                    return (params.to_vec(), i);
                }
            }
        }
        panic!("no instance for {} on {name}", contract.family_id)
    }

    /// Seeded xorshift starts, one per replica.
    fn random_starts(replicas: u64, n: usize) -> Vec<Vec<i8>> {
        (0..replicas)
            .map(|k| {
                let mut state = k * 2_654_435_761 + 1;
                (0..n)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        if state & 1 == 0 {
                            -1
                        } else {
                            1
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn per_pass_command_buffers_match_one_launch() {
        for contract in [FLOW_V1, POLARITON_V1] {
            for (topology_name, nonce) in [
                ("../topologies/routing-small.bin.gz", 1),
                ("../topologies/polariton-l3-permuted.bin.gz", 0),
            ] {
                let (params, i) = instance(&contract, topology_name, nonce);
                let problem = FlowProblem::from_instance(&contract, &params, &i).unwrap();
                let n = problem.task().positions().len();
                let mut starts = random_starts(32, n);
                let Outcome::Optimal(o) = orient(problem.task(), &mut || false).unwrap() else {
                    panic!("feasible fixture")
                };
                starts.push(problem.task().node_spins(&o.link_spins).unwrap());
                for passes in [1, 2, 10] {
                    let split = problem.run(0, &starts, passes).unwrap();
                    let single = problem.run_single_launch(0, &starts, passes).unwrap();
                    assert_eq!(single.pass_times.len(), 1);
                    assert!((1..=passes as usize).contains(&split.pass_times.len()));
                    assert_eq!(split.spins, single.spins, "{topology_name} {passes}");
                    assert_eq!(split.scores, single.scores, "{topology_name} {passes}");
                    assert_eq!(split.energies, single.energies);
                }
            }
        }
    }
}
