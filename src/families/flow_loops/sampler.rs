// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Session adapter. CPU-12 flow_loops_sampler.rs:163-234 defines start order,
//! exact cold starts, and original-model result energies.
//!
//! The policy is deterministic and ignores the session seed and sweep count.
//! Cold reads are identical copies of the exact baseline orientation.

use super::{orient, FlowProblem, LoopError, Outcome};
use quip_solver_core::families::{Declaration, FamilyClaim, FamilyContext};
use quip_solver_core::ising_generators::flow::FLOW_V1;
use quip_solver_core::ising_generators::polariton::POLARITON_V1;
use quip_solver_core::{
    BackendIdentity, IsingGraph, SampleError, SampleParams, Sampler, SamplerResult, WarmStart,
};

/// Static identity. Capabilities open no Metal device.
pub const METAL_FLOW_LOOPS_IDENTITY: BackendIdentity = BackendIdentity {
    backend: quip_solver_core::quip_proto::v1::Backend::Metal,
    algorithm: quip_solver_core::quip_proto::v1::Algorithm::FlowLoops,
    // One node per link. `MAX_LINKS` is 312, exact in `u32`.
    max_nodes: super::MAX_LINKS as u32,
    max_edges: 50000,
    features: &["streaming"],
    adapt: quip_solver_core::adapt::AdaptBounds {
        min_sweeps: 10,
        max_sweeps: 10,
        min_reads: 1,
        max_reads: 256,
        reads_solution_min_factor: 0,
        reads_solution_max_factor: 0,
        reads_solution_floor_factor: 0,
    },
    limits: quip_solver_core::ModelLimits {
        max_degree: Some(0),
        max_local_field_milli: None,
        exact_resolution_milli: Some(1),
    },
};

const FAMILIES: &[FamilyClaim] = &[
    FamilyClaim {
        revisions: &[FLOW_V1],
        only_params: &[],
    },
    FamilyClaim {
        revisions: &[POLARITON_V1],
        only_params: &[],
    },
];
const DECLINE: &str = "quip-metal-flow-loops solves only validated quip/flow-static@1 and quip/polariton-static@1 jobs";

/// Serial family sampler. Device opening is deferred until an admitted job.
///
/// Each chain uses up to ten passes, independent of the session seed and sweep
/// count. Cold reads are identical copies of the exact baseline orientation.
/// The deterministic policy accepts only strict score improvements.
#[derive(Debug)]
pub struct FlowLoopsSampler {
    device: usize,
}

impl FlowLoopsSampler {
    /// Use Metal device `device` in `Device::all()` order, with up to ten
    /// passes per chain.
    #[must_use]
    pub const fn new(device: usize) -> Self {
        Self { device }
    }
}

fn failure(e: &LoopError) -> SampleError {
    match e {
        LoopError::Metal(_) | LoopError::CommandBuffer(_) | LoopError::Rescore { .. } => {
            SampleError::DeviceFault(e.to_string())
        }
        _ => SampleError::Declined(e.to_string()),
    }
}

impl Sampler for FlowLoopsSampler {
    fn sample(
        &self,
        _graph: &IsingGraph,
        _params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        Err(SampleError::Declined(DECLINE.to_owned()))
    }
    fn accepts_warm_start() -> bool {
        true
    }
    fn accepts_family_metadata() -> bool {
        true
    }
    fn declaration() -> Declaration {
        Declaration {
            solver_id: "quip-metal-flow-loops/1",
            generated: FAMILIES,
            accepted: FAMILIES,
        }
    }
    #[expect(
        clippy::float_cmp,
        reason = "require the exact coefficient conversion used by the session"
    )]
    #[expect(
        clippy::expect_used,
        reason = "the baseline orientation has one spin per link"
    )]
    fn sample_family(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        warm: Option<&WarmStart>,
        family: &FamilyContext,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        let problem =
            FlowProblem::from_instance(family.contract(), family.params(), family.instance())
                .map_err(|e| failure(&e))?;
        // Refuse mismatched direct API callers before opening a device.
        let i = family.instance();
        let fields_match = graph.h.len() == i.h().len()
            && graph
                .h
                .iter()
                .zip(i.h())
                .all(|(&a, &b)| a == f64::from(b) / 1000.0);
        let edges_match = graph.edges.len() == i.edges().len()
            && graph
                .edges
                .iter()
                .zip(i.edges())
                .all(|(&(a, b), &(u, v))| (a, b) == (u as usize, v as usize));
        let weights_match = graph.j.len() == i.j().len()
            && graph
                .j
                .iter()
                .zip(i.j())
                .all(|(&a, &b)| a == f64::from(b) / 1000.0);
        if !fields_match || !edges_match || !weights_match {
            return Err(SampleError::Declined(
                "family instance differs from job graph".into(),
            ));
        }
        let starts = if let Some(warm) = warm {
            warm.spins.clone()
        } else {
            match orient(problem.task(), &mut || false)
                .map_err(|e| SampleError::Declined(e.to_string()))?
            {
                Outcome::Optimal(o) => vec![
                    problem
                        .task()
                        .node_spins(&o.link_spins)
                        .expect("baseline permutation");
                    params.num_reads.max(1)
                ],
                Outcome::Infeasible(e) => {
                    return Err(SampleError::Declined(format!("infeasible labels: {e}")))
                }
            }
        };
        let run = problem
            .run(self.device, &starts, 10)
            .map_err(|e| failure(&e))?;
        tracing::info!(policy = "flow-loops-greedy-metal/1", passes = 10, replicas = run.spins.len(), deterministic = true,
            launch_seconds = run.launch_time.as_secs_f64(), transfer_seconds = run.transfer_time.as_secs_f64(), validation_seconds = run.validation_time.as_secs_f64(),
            scores = ?run.scores, "flow-loop final states");
        Ok(run
            .spins
            .into_iter()
            .zip(run.energies)
            .map(|(spins, energy_milli)| SamplerResult {
                spins,
                energy_milli,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::failure;
    use crate::families::flow_loops::{LoopError, TaskError};
    use quip_solver_core::SampleError;

    #[test]
    fn validation_faults_are_device_faults_and_admission_errors_decline() {
        for error in [
            LoopError::Rescore {
                replica: 3,
                why: "score differs",
            },
            LoopError::Metal(crate::metal_device::MetalError::Compile(
                "invalid source".into(),
            )),
            LoopError::CommandBuffer("Error".into()),
        ] {
            assert!(
                matches!(failure(&error), SampleError::DeviceFault(message) if message == error.to_string())
            );
        }
        for error in [
            LoopError::Empty,
            LoopError::Task(TaskError::Metadata),
            LoopError::Start {
                index: 2,
                why: "invalid spin",
            },
            LoopError::Parameter("invalid passes"),
            LoopError::Memory {
                requested: 10,
                budget: 1,
            },
        ] {
            assert!(
                matches!(failure(&error), SampleError::Declined(message) if message == error.to_string())
            );
        }
    }
}
