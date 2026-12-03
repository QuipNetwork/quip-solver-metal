// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Obtain session-validated `quip/charged-ice@1` contexts for the descent
//! binary's declaration, without a production test constructor. The session
//! runs in a child process ([`super::local_session::in_child`]).

use quip_solver_core::families::{Declaration, FamilyContext};
use quip_solver_core::ising_generators::descriptor::params_digest;
use quip_solver_core::ising_generators::ice::CHARGED_ICE_V1;
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::quip_proto::v1::{
    ising_problem, CoefficientEncoding, EdgeList, FamilyBinding, FamilyDescriptor, IsingProblem,
    Job, JobKind,
};
use quip_solver_core::quip_protocol::wire::encode_i32_le;
use quip_solver_core::{IsingGraph, SampleError, SampleParams, Sampler, SamplerResult, WarmStart};
use quip_solver_metal::capacity::host_limits;
use quip_solver_metal::descent::MsaDescentSampler;
use quip_solver_metal::metal_msa_identity;
use std::sync::{Arc, Mutex};

type Contexts = Vec<FamilyContext>;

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
    fn declaration() -> Declaration {
        MsaDescentSampler::<Self>::declaration()
    }
    fn sample_family(
        &self,
        _: &IsingGraph,
        _: &SampleParams,
        _: Option<&WarmStart>,
        family: &FamilyContext,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        self.0.lock().unwrap().push(family.clone());
        Err(SampleError::Declined("context captured".into()))
    }
}

/// Send one explicit job per `(params, instance)` binding through a real
/// session, and return the contexts that reached `sample_family`. A binding
/// the session refuses never reaches the sampler. Call only inside
/// [`super::local_session::in_child`].
pub(super) fn contexts(bindings: &[(Vec<u8>, Instance)]) -> Contexts {
    let jobs: Vec<Job> = bindings
        .iter()
        .enumerate()
        .map(|(k, (params, i))| {
            let contract = CHARGED_ICE_V1;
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
                    num_reads: 4,
                    num_sweeps: 10,
                    family: Some(FamilyBinding {
                        family: Some(FamilyDescriptor {
                            family_id: contract.family_id.into(),
                            revision: contract.revision,
                            params_digest: params_digest(params).to_vec(),
                            params: params.clone(),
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
        metal_msa_identity(&host_limits(), None).unwrap(),
        "descent-test",
        Capture(Arc::clone(&captured)),
    );
    Arc::try_unwrap(captured).unwrap().into_inner().unwrap()
}
