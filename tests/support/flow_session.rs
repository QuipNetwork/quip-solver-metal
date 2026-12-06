// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Obtain session-validated contexts without exposing a production test
//! constructor. The session runs in a child process
//! ([`super::local_session::in_child`]).

use quip_solver_core::families::{Declaration, FamilyContext};
use quip_solver_core::ising_generators::descriptor::params_digest;
use quip_solver_core::quip_proto::v1::{
    ising_problem, CoefficientEncoding, EdgeList, FamilyBinding, FamilyDescriptor, IsingProblem,
    Job, JobKind,
};
use quip_solver_core::quip_protocol::wire::encode_i32_le;
use quip_solver_core::{IsingGraph, SampleError, SampleParams, Sampler, SamplerResult, WarmStart};
use quip_solver_metal::families::flow_loops::{FlowLoopsSampler, METAL_FLOW_LOOPS_IDENTITY};
use std::sync::{Arc, Mutex, OnceLock};

type Contexts = Vec<(FamilyContext, WarmStart)>;

struct Capture(Arc<Mutex<Contexts>>);

impl Sampler for Capture {
    #[expect(
        clippy::panic_in_result_fn,
        reason = "a family job that reaches sample fails the test"
    )]
    fn sample(&self, _: &IsingGraph, _: &SampleParams) -> Result<Vec<SamplerResult>, SampleError> {
        panic!("family job must reach sample_family")
    }
    fn accepts_family_metadata() -> bool {
        true
    }
    fn accepts_warm_start() -> bool {
        true
    }
    fn declaration() -> Declaration {
        FlowLoopsSampler::declaration()
    }
    fn sample_family(
        &self,
        _: &IsingGraph,
        _: &SampleParams,
        warm: Option<&WarmStart>,
        family: &FamilyContext,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        self.0
            .lock()
            .unwrap()
            .push((family.clone(), warm.unwrap().clone()));
        Err(SampleError::Declined("context captured".into()))
    }
}

/// The two session-validated contexts. Call only inside
/// [`super::local_session::in_child`].
pub(super) fn contexts() -> &'static Contexts {
    static CONTEXTS: OnceLock<Contexts> = OnceLock::new();
    CONTEXTS.get_or_init(|| {
        let jobs = [super::FLOW_V1, super::POLARITON_V1]
            .iter()
            .enumerate()
            .map(|(k, contract)| {
                let (params, i) =
                    super::instance(contract, "../topologies/routing-small.bin.gz", 1);
                Job {
                    job_id: vec![u8::try_from(k).unwrap()],
                    kind: JobKind::IsingSample as i32,
                    deadline_ms: u64::MAX,
                    ising: Some(IsingProblem {
                        graph: Some(ising_problem::Graph::Edges(EdgeList {
                            u: i.edges().iter().map(|&(u, _)| u).collect(),
                            v: i.edges().iter().map(|&(_, v)| v).collect(),
                        })),
                        encoding: CoefficientEncoding::I32 as i32,
                        scale: 1000,
                        h: encode_i32_le(i.h()),
                        j: encode_i32_le(i.j()),
                        num_reads: 5,
                        num_sweeps: 10,
                        initial_spins: vec![vec![0; i.h().len().div_ceil(8)]],
                        family: Some(FamilyBinding {
                            family: Some(FamilyDescriptor {
                                family_id: contract.family_id.into(),
                                revision: contract.revision,
                                params_digest: params_digest(&params).to_vec(),
                                params,
                            }),
                            nonce: i.nonce().unwrap().to_vec(),
                            instance_digest: i.digest().to_vec(),
                            metadata: i.metadata().to_vec(),
                            topology_order_digest: i.topology_order_digest().to_vec(),
                            node_ids: i.node_ids().to_vec(),
                            offset_milli: i.offset_milli(),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                }
            })
            .collect();
        let captured = Arc::new(Mutex::new(Vec::new()));
        super::local_session::serve(
            jobs,
            METAL_FLOW_LOOPS_IDENTITY,
            "flow-test",
            Capture(Arc::clone(&captured)),
        );
        let values = Arc::try_unwrap(captured).unwrap().into_inner().unwrap();
        assert_eq!(values.len(), 2);
        values
    })
}
