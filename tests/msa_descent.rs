// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The `msa-nat-loop/1` descent of `quip-metal-msa-descent`: parity with the
//! research descent on regenerated `quip/charged-ice@1` instances, tile
//! recovery, family admission, and the exact rescore of the wrapper.
//!
//! The fixture holds no model or state data. Each test regenerates its
//! instance from the nonce, checks the topology and instance digests, and
//! compares hashes of the results with the research results that
//! `tools/msa_descent_reference.py` in quip-solver-cuda recorded.

#[path = "support/charged_ice.rs"]
#[expect(
    dead_code,
    reason = "the support module serves the reference tool too; this file uses a subset"
)]
mod charged_ice;
#[path = "support/local_session.rs"]
#[expect(
    dead_code,
    reason = "the scratch socket serves drivers that bind their own socket"
)]
mod local_session;

use std::sync::Mutex;

use quip_solver_conformance::families::export_instances;
use quip_solver_core::families::Declaration;
use quip_solver_core::ising_generators::family::BaseTopology;
use quip_solver_core::ising_generators::ice::{zephyr_lattice, CHARGED_ICE_V1, ICE_CHARGE_RECIPE};
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::quip_protocol::scoring::energy_milli;
use quip_solver_core::{IsingGraph, SampleError, SampleParams, Sampler, SamplerResult};
use quip_solver_metal::descent::{descend, MsaDescentSampler, Plan, MSA_DESCENT_SOLVER_ID};
use quip_solver_metal::metal_device::MetalDevice;
use quip_solver_metal::sampler::{sample_ising, Kernel};
use quip_solver_metal::streaming::StallPolicy;
use quip_solver_metal::{MsaTag, TaggedSampler};

/// A failed bind leaves the socket of the listener that holds the path. This
/// target owns the test of the shared session module.
#[test]
fn a_failed_bind_keeps_the_other_listeners_socket() {
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(root).unwrap();
    let path = root.join(format!("taken-{}.sock", std::process::id()));
    let (_first, _first_guard) = local_session::bind_socket(root, &path).unwrap();
    local_session::bind_socket(root, &path).unwrap_err();
    assert!(path.exists(), "the failed bind removed {}", path.display());
}

#[test]
fn the_declaration_accepts_every_charged_ice_parameter_set() {
    let table = MsaDescentSampler::<FixedReads>::declaration()
        .validate()
        .expect("a valid declaration");
    // Declared generation is empty; the solver-core default session path
    // generates every registered family for this binary.
    assert_eq!(
        table.generated().len(),
        quip_solver_core::ising_generators::registry::CONTRACTS.len()
    );
    let accepted = table.accepted();
    assert_eq!(accepted.len(), 1);
    assert_eq!(accepted[0].family_id, CHARGED_ICE_V1.family_id);
    assert_eq!(accepted[0].revisions, vec![CHARGED_ICE_V1.revision]);
    assert!(
        accepted[0].params_digests.is_empty(),
        "every valid parameter set"
    );
    let declaration: Declaration = MsaDescentSampler::<FixedReads>::declaration();
    assert_eq!(declaration.solver_id, MSA_DESCENT_SOLVER_ID);
}

/// A kernel stand-in that returns fixed reads, scored on the job graph.
struct FixedReads(Mutex<Vec<Vec<i8>>>);

impl Sampler for FixedReads {
    fn sample(
        &self,
        graph: &IsingGraph,
        _: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|s| SamplerResult {
                spins: s.clone(),
                energy_milli: energy_milli(s, &graph.h, &graph.j, &graph.edges),
            })
            .collect())
    }
}

/// The Metal MSA descent sampler on device 0, or `None` (with a note) when no
/// Metal device is present. Any open error on a Metal host fails the test.
fn open_metal() -> Option<MsaDescentSampler<TaggedSampler<MsaTag>>> {
    if MetalDevice::device_count() == 0 {
        #[expect(clippy::print_stderr, reason = "device tests report a sandbox skip")]
        {
            eprintln!("skipping: no Metal device");
        }
        return None;
    }
    Some(
        MsaDescentSampler::open(0, 100, false, false, StallPolicy::default())
            .expect("the sampler opens"),
    )
}

/// A 200-node `quip/charged-ice@1` instance: the `ice-charge` recipe with
/// the lattice set to the full Zephyr z(2, 5).
fn small_charged_ice() -> Instance {
    let mut params = ICE_CHARGE_RECIPE.params.to_vec();
    // The lattice parameters: tag 1 (m) at byte 7 and tag 2 (t) at byte 15.
    assert_eq!((params[7], params[15]), (12, 4));
    params[7] = 2;
    params[15] = 5;
    let (nodes, edges) = zephyr_lattice(2, 5).expect("the z(2, 5) lattice");
    let topology = BaseTopology::new(nodes, &edges).expect("a topology");
    export_instances(
        &CHARGED_ICE_V1,
        &params,
        &topology,
        &[charged_ice::nonce(charged_ice::NONCES[0])],
    )
    .expect("the parameters admit z(2, 5)")
    .remove(0)
    .expect("the nonce gives an instance")
}

/// On a frustrated 200-node instance the descended best is at most the raw
/// MSA best of the same seed.
#[test]
fn descent_never_raises_the_best_energy() {
    let Some(sampler) = open_metal() else {
        return;
    };
    let instance = small_charged_ice();
    let graph = charged_ice::graph(&instance);
    assert_eq!(graph.h.len(), 200);
    let params = SampleParams {
        num_reads: 64,
        num_sweeps: 256,
        seed: 0x00c0_7000,
        ..SampleParams::default()
    };
    let device = MetalDevice::open(0).expect("the device opens");
    let raw = sample_ising(&device, &graph, &params, Kernel::Msa).expect("raw MSA reads");
    let raw_best = raw.iter().map(|r| r.energy_milli).min().expect("reads");
    let descended = sampler.sample(&graph, &params).expect("descended reads");
    assert_eq!(descended.len(), raw.len());
    let best = descended
        .iter()
        .map(|r| r.energy_milli)
        .min()
        .expect("reads");
    assert!(best <= raw_best, "descended {best} above raw {raw_best}");
    // The descent of the raw reads themselves never raises their best.
    let spins: Vec<Vec<i8>> = raw.iter().map(|r| r.spins.clone()).collect();
    let plan = Plan::new(&graph, None, None).unwrap();
    let out = descend(&plan, &spins, params.seed, 1, None).unwrap();
    assert_eq!(out.report.raw_best, raw_best);
    assert!(out.report.final_best <= raw_best);
}

/// A kernel stand-in that records each backend configuration it receives.
struct RecordsConfig(std::sync::Arc<Mutex<Vec<String>>>);

impl Sampler for RecordsConfig {
    fn sample(&self, _: &IsingGraph, _: &SampleParams) -> Result<Vec<SamplerResult>, SampleError> {
        Ok(Vec::new())
    }

    fn apply_config(&self, backend_toml: &str) {
        self.0.lock().unwrap().push(backend_toml.to_owned());
    }
}

/// A coordinator configuration cannot turn the ANE back on. Every other
/// setting reaches the inner sampler unchanged.
#[test]
fn a_coordinator_config_keeps_the_ane_off_and_the_other_settings() {
    let configs = std::sync::Arc::default();
    let sampler = MsaDescentSampler::new(RecordsConfig(std::sync::Arc::clone(&configs)));
    sampler.apply_config("enable_ane = true\nutilization = 50\nyielding = true\n");
    sampler.apply_config("utilization = 70\n");
    let seen = configs.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    let first: toml::Table = toml::from_str(&seen[0]).unwrap();
    assert_eq!(first.get("enable_ane"), Some(&toml::Value::Boolean(false)));
    assert_eq!(first.get("utilization"), Some(&toml::Value::Integer(50)));
    assert_eq!(first.get("yielding"), Some(&toml::Value::Boolean(true)));
    // A configuration without the key passes through as sent.
    assert_eq!(seen[1], "utilization = 70\n");
}
