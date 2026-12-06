// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The Otsuka session: family routing, cancellation, refusals, and the
//! serialization of cluster and SA jobs, with fake engines, then the real
//! `quip-metal-otsuka` on the Metal device. Port of the CUDA
//! `tests/cluster_session.rs`.
//!
//! Metal GPU tests: need a real device (Apple Silicon). Run with
//! `--test-threads=1`.

use quip_solver_core::{
    CancelToken, IsingGraph, SampleError, SampleParams, Sampler, SamplerResult, StreamJob,
    StreamOutcome, StreamResult,
};
use quip_solver_metal::capacity::{CapacityError, DeviceLimits};
use quip_solver_metal::cluster::device::{BetaLadder, ClusterDeviceError, ClusterParams, Watch};
use quip_solver_metal::cluster::sampler::{
    cluster_params, ClusterBackend, ClusterGovernor, OtsukaSampler, MAX_READS,
};
use quip_solver_metal::cluster::{Model, Motifs, PreparedGraph, Weights};
use quip_solver_metal::iokit_gov::UtilGovernor;
use quip_solver_metal::metal_otsuka_identity;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[expect(
    dead_code,
    reason = "the shared lease coordinator has helpers this file does not call"
)]
mod support;

/// Longest wait for one session phase. It detects a hang, not a slow run.
const PHASE_LIMIT: Duration = Duration::from_secs(60);

/// Command buffers of one fake anneal: sweep chunks, then descent passes.
const SWEEP_CHUNKS: usize = 7;
const DESCENT_PASSES: usize = 3;

/// GPU microseconds a fake command buffer reports.
const LAUNCH_US: u64 = 1_000;

/// How long a fake SA job or a fake cluster job holds the fake GPU in the
/// serialization test.
const HOLD: Duration = Duration::from_millis(50);

const HEADLESS_LIMITS: DeviceLimits = DeviceLimits {
    memory_bytes: 64 << 20,
    max_buffer_bytes: 64 << 20,
};

/// Which engine holds the fake GPU, and how often both did.
#[derive(Clone, Default)]
struct Probe {
    sa_active: Arc<AtomicUsize>,
    cluster_active: Arc<AtomicBool>,
    overlaps: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct FakeDevice {
    launches: Arc<Mutex<usize>>,
    calls: Arc<Mutex<Vec<ClusterParams>>>,
    cancel: Option<CancelToken>,
    fail: bool,
    short: bool,
    cancel_after: usize,
    capacity_for_reads: Option<usize>,
    yield_after: Option<Arc<AtomicBool>>,
    probe: Option<Probe>,
    /// How long each anneal runs before its first command buffer.
    hold: Option<Duration>,
}

impl ClusterBackend for FakeDevice {
    fn anneal(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
        stop: &dyn Fn() -> bool,
        busy_us: &dyn Fn(u64),
        watch: Option<&Watch<'_>>,
    ) -> Result<Vec<Vec<i8>>, ClusterDeviceError> {
        self.calls.lock().unwrap().push(params.clone());
        if self.capacity_for_reads == Some(params.anneals) {
            return Err(CapacityError::Memory {
                needed: 1024,
                usable: 512,
            }
            .into());
        }
        if let Some(probe) = &self.probe {
            if probe.sa_active.load(Ordering::SeqCst) > 0 {
                probe.overlaps.fetch_add(1, Ordering::SeqCst);
            }
            probe.cluster_active.store(true, Ordering::SeqCst);
            std::thread::sleep(HOLD);
            probe.cluster_active.store(false, Ordering::SeqCst);
        }
        if let Some(hold) = self.hold {
            std::thread::sleep(hold);
        }
        for _ in 0..SWEEP_CHUNKS + DESCENT_PASSES {
            if stop() {
                return Err(ClusterDeviceError::Cancelled);
            }
            let launches = {
                let mut launches = self.launches.lock().unwrap();
                *launches += 1;
                *launches
            };
            busy_us(LAUNCH_US);
            if let Some(token) = &self.cancel {
                if launches >= self.cancel_after {
                    token.cancel_through(1);
                }
            }
            if self.fail {
                return Err(ClusterDeviceError::Parameter("scripted device error"));
            }
        }
        if let Some(yielding) = &self.yield_after {
            yielding.store(true, Ordering::SeqCst);
        }
        let count = if self.short { 1 } else { params.anneals };
        let n = prepared.original_graph().num_nodes();
        let reads: Vec<Vec<i8>> = (0..count)
            .map(|read| {
                (0..n)
                    .map(|node| if (read + node) % 2 == 0 { 1 } else { -1 })
                    .collect()
            })
            .collect();
        if let Some(watch) = watch {
            for (index, fraction) in watch.fracs.iter().enumerate() {
                if let Some(report) = watch.report {
                    report(
                        (fraction * params.sweeps as f64) as usize,
                        params.sweeps,
                        &reads,
                    );
                }
                let best = reads
                    .iter()
                    .map(|r| prepared.original_graph().energy(r))
                    .min()
                    .unwrap();
                if (watch.stop)(index, best) {
                    break;
                }
            }
        }
        Ok(reads)
    }
}

#[derive(Clone, Default)]
struct FakeSa {
    calls: Arc<Mutex<usize>>,
    yielding: bool,
    late_yield: Arc<AtomicBool>,
    streams: Arc<Mutex<usize>>,
    probe: Option<Probe>,
    governor: Option<Arc<UtilGovernor>>,
    busy_us: Arc<AtomicU64>,
    governor_error: Option<&'static str>,
}

impl ClusterGovernor for FakeSa {
    fn yields_to_others(&self) -> bool {
        self.yielding
            || self.late_yield.load(Ordering::SeqCst)
            || self
                .governor
                .as_ref()
                .is_some_and(|g| g.should_yield_to_others())
    }

    fn record_gpu_busy_us(&self, us: u64) {
        self.busy_us.fetch_add(us, Ordering::SeqCst);
        if let Some(governor) = &self.governor {
            governor.record_gpu_busy_us(us);
        }
    }

    fn open_governor(&self) -> Result<(), String> {
        self.governor_error.map_or(Ok(()), |e| Err(e.to_owned()))
    }
}

impl Sampler for FakeSa {
    fn sample(
        &self,
        _graph: &IsingGraph,
        params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        *self.calls.lock().unwrap() += 1;
        Ok((0..params.num_reads)
            .map(|_| SamplerResult {
                spins: vec![1, 1],
                energy_milli: -1000,
            })
            .collect())
    }

    fn sample_stream(
        &self,
        mut jobs: tokio::sync::mpsc::Receiver<StreamJob>,
        out: tokio::sync::mpsc::Sender<StreamResult>,
        _cancel: CancelToken,
    ) {
        *self.streams.lock().unwrap() += 1;
        while let Some(job) = jobs.blocking_recv() {
            if let Some(probe) = &self.probe {
                if probe.cluster_active.load(Ordering::SeqCst) {
                    probe.overlaps.fetch_add(1, Ordering::SeqCst);
                }
                probe.sa_active.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(HOLD);
            }
            let result = self.sample(&job.graph, &job.params);
            if let Some(probe) = &self.probe {
                probe.sa_active.fetch_sub(1, Ordering::SeqCst);
            }
            if out
                .blocking_send(StreamResult {
                    job_id: job.job_id,
                    outcome: StreamOutcome::Completed(result),
                    device_access_time_us: 1,
                })
                .is_err()
            {
                return;
            }
        }
    }

    fn stream_width(&self) -> usize {
        4
    }

    fn declared_stream_width() -> u32 {
        0
    }
}

fn graph() -> IsingGraph {
    IsingGraph::new(vec![0.0; 2], vec![-1.0], vec![(0, 1)])
}

fn prepared(limits: &DeviceLimits) -> PreparedGraph {
    PreparedGraph::new(
        &Model {
            h_milli: &[0, 0],
            edges: &[(0, 1)],
            j_milli: &[-1000],
        },
        &Motifs {
            tiles: &[],
            gauges: &[],
            pairs: &[(0, 1)],
        },
        Weights::FULL,
        limits,
        3,
    )
    .unwrap()
}

fn job() -> StreamJob {
    StreamJob {
        job_id: b"cluster".to_vec(),
        graph: graph(),
        params: SampleParams {
            num_reads: 3,
            num_sweeps: 7,
            seed: 0x5eed,
            ..Default::default()
        },
        watermark: Some(1),
    }
}

fn sampler(device: FakeDevice, sa: FakeSa) -> OtsukaSampler<FakeDevice, FakeSa> {
    OtsukaSampler::with_backends(device, sa, HEADLESS_LIMITS)
}

#[test]
fn every_read_is_returned_in_order_and_rescored() {
    let sampler = sampler(FakeDevice::default(), FakeSa::default());
    let result = sampler.sample_prepared_for_test(
        &job(),
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    let StreamOutcome::Completed(Ok(reads)) = result.outcome else {
        panic!("expected complete reads")
    };
    assert_eq!(reads.len(), 3);
    assert_eq!(
        reads.iter().map(|r| r.spins.clone()).collect::<Vec<_>>(),
        [vec![1, -1], vec![-1, 1], vec![1, -1]]
    );
    // The sampler scores the original coefficients: J = -1 on opposite spins.
    assert!(reads.iter().all(|r| r.energy_milli == 1000));
}

/// The device gets the job's beta ladder, one anneal per read, and the job
/// seed, with the CUDA defaults for the other schedule fields.
#[test]
fn the_job_ladder_and_the_job_seed_reach_the_device() {
    let device = FakeDevice::default();
    let sampler = sampler(device.clone(), FakeSa::default());
    let mut request = job();
    request.params.num_sweeps = 7;
    request.params.sweeps_per_beta = 2;
    request.params.beta_range = Some((0.5, 1.5));
    request.params.schedule = quip_solver_core::BetaSchedule::Linear;
    let result = sampler.sample_prepared_for_test(
        &request,
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    assert!(matches!(result.outcome, StreamOutcome::Completed(Ok(reads)) if reads.len() == 3));
    let calls = device.calls.lock().unwrap();
    assert_eq!(
        *calls,
        [ClusterParams {
            sweeps: 6,
            anneals: 3,
            seed: 0x5eed,
            ladder: Some(BetaLadder {
                betas: vec![0.5, 1.0, 1.5],
                sweeps_per_beta: 2,
            }),
            ..ClusterParams::default()
        }]
    );
}

/// A family job runs the sweeps the job asks for, not a fixed count. A curve
/// of more than 64 sweeps runs the screens first
/// (`a_long_curve_job_runs_the_first_screen`).
#[test]
fn a_family_job_sweep_count_follows_num_sweeps() {
    let device = FakeDevice::default();
    let sampler = sampler(device.clone(), FakeSa::default());
    for (num_sweeps, sweeps_per_beta) in [(64, 1), (16, 1), (4096, 64), (3, 100)] {
        let mut request = job();
        request.params.num_sweeps = num_sweeps;
        request.params.sweeps_per_beta = sweeps_per_beta;
        let result = sampler.sample_prepared_for_test(
            &request,
            &prepared(&HEADLESS_LIMITS),
            &CancelToken::default(),
        );
        assert!(matches!(result.outcome, StreamOutcome::Completed(Ok(_))));
        let params = device.calls.lock().unwrap().pop().unwrap();
        assert_eq!(
            params.sweeps, num_sweeps,
            "{num_sweeps} / {sweeps_per_beta}"
        );
        // One sweep per rung runs as the kernel curve, with no ladder.
        assert_eq!(params.ladder.is_none(), sweeps_per_beta == 1);
        if let Some(ladder) = params.ladder {
            assert_eq!(ladder.betas.len() * ladder.sweeps_per_beta, num_sweeps);
            // A rung never runs more sweeps than the job asks for.
            assert!(ladder.sweeps_per_beta <= num_sweeps);
        }
    }
}

/// An explicit job has no calibrated lease policy or live target. It completes
/// its requested schedule instead of being discarded by a screen warmup.
#[test]
fn an_explicit_curve_job_runs_without_uncalibrated_screen_rejection() {
    let device = FakeDevice::default();
    let sampler = sampler(device.clone(), FakeSa::default());
    let mut request = job();
    request.params.num_sweeps = 256;
    let result = sampler.sample_prepared_for_test(
        &request,
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    let StreamOutcome::Completed(Ok(reads)) = result.outcome else {
        panic!("the job did not complete")
    };
    assert_eq!(reads.len(), 3);
    let calls = device.calls.lock().unwrap();
    assert_eq!(calls.len(), 1, "the explicit job runs once");
    assert_eq!((calls[0].sweeps, calls[0].anneals), (256, 3));
    assert_eq!(calls[0].seed, request.params.seed);
    assert!(calls[0].ladder.is_none());
}

/// Job parameters the ladder cannot run are refusals, as in CUDA.
#[test]
fn job_parameters_are_refusals_and_never_launch() {
    let device = FakeDevice::default();
    let sampler = sampler(device.clone(), FakeSa::default());
    let mut bad_params = vec![];
    for (sweeps, per_beta) in [(3_000_000_000, 1), (7, 3_000_000_000)] {
        bad_params.push(SampleParams {
            num_sweeps: sweeps,
            sweeps_per_beta: per_beta,
            ..job().params
        });
    }
    for range in [
        (f64::NAN, 1.0),
        (0.0, 1.0),
        (-1.0, 2.0),
        (0.1, f64::INFINITY),
        (0.1, f64::MAX),
        (f64::MIN_POSITIVE, 1.0),
    ] {
        bad_params.push(SampleParams {
            beta_range: Some(range),
            ..job().params
        });
    }
    for params in bad_params {
        let mut request = job();
        request.params = params.clone();
        let result = sampler.sample_prepared_for_test(
            &request,
            &prepared(&HEADLESS_LIMITS),
            &CancelToken::default(),
        );
        assert!(
            matches!(
                result.outcome,
                StreamOutcome::Completed(Err(SampleError::Capacity))
            ),
            "{params:?}"
        );
    }
    assert!(device.calls.lock().unwrap().is_empty());
}

/// A job with a zero sweep count runs one rung of `sweeps_per_beta`.
#[test]
fn a_zero_sweep_job_runs_one_rung() {
    let params = SampleParams {
        num_sweeps: 0,
        sweeps_per_beta: 5,
        num_reads: 2,
        ..Default::default()
    };
    let cluster = cluster_params(&params).unwrap();
    assert_eq!(cluster.sweeps, 5);
    assert_eq!(cluster.ladder.unwrap().betas.len(), 1);
}

/// A default job runs as the kernel's geometric curve over the Otsuka beta
/// range, not as one command buffer per one-sweep rung.
#[test]
fn a_default_job_runs_the_otsuka_curve() {
    let params = SampleParams {
        num_sweeps: 4096,
        num_reads: 2,
        ..Default::default()
    };
    let cluster = cluster_params(&params).unwrap();
    assert!(cluster.ladder.is_none());
    assert_eq!(cluster.sweeps, 4096);
    assert_eq!(
        (f64::from(cluster.beta_min), f64::from(cluster.beta_max)),
        quip_solver_metal::cluster::sampler::OTSUKA_BETA_RANGE
    );
    assert_eq!((cluster.beta_knee, cluster.knee_frac), (0.0, 0.0));
}

/// A job that names its beta range keeps the plain curve, without the knee.
#[test]
fn a_named_beta_range_runs_without_the_knee() {
    let params = SampleParams {
        num_sweeps: 4096,
        num_reads: 2,
        beta_range: Some((1.0, 40.0)),
        ..Default::default()
    };
    let cluster = cluster_params(&params).unwrap();
    assert!(cluster.ladder.is_none());
    assert_eq!((cluster.beta_knee, cluster.knee_frac), (0.0, 0.0));
}

#[test]
fn cancellation_between_chunks_returns_cancelled_outcome() {
    let cancel = CancelToken::default();
    let device = FakeDevice {
        cancel: Some(cancel.clone()),
        ..Default::default()
    };
    let sampler = sampler(device.clone(), FakeSa::default());
    let result = sampler.sample_prepared_for_test(&job(), &prepared(&HEADLESS_LIMITS), &cancel);
    assert!(matches!(result.outcome, StreamOutcome::Cancelled));
    assert_eq!(*device.launches.lock().unwrap(), 1);
}

#[test]
fn cancellation_during_final_descent_stops_before_the_next_pass() {
    let cancel = CancelToken::default();
    let device = FakeDevice {
        cancel: Some(cancel.clone()),
        cancel_after: SWEEP_CHUNKS + 1,
        ..Default::default()
    };
    let sampler = sampler(device.clone(), FakeSa::default());
    let result = sampler.sample_prepared_for_test(&job(), &prepared(&HEADLESS_LIMITS), &cancel);
    assert!(matches!(result.outcome, StreamOutcome::Cancelled));
    assert_eq!(*device.launches.lock().unwrap(), SWEEP_CHUNKS + 1);
}

#[test]
fn a_device_error_is_a_job_error() {
    let device = FakeDevice {
        fail: true,
        ..Default::default()
    };
    let sampler = sampler(device, FakeSa::default());
    let result = sampler.sample_prepared_for_test(
        &job(),
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    let StreamOutcome::Completed(Err(error)) = result.outcome else {
        panic!("expected job error")
    };
    assert!(error.is_fatal());
    assert!(error.to_string().contains("scripted device error"));
}

#[test]
fn a_device_fault_remains_visible_when_cancellation_races_it() {
    let cancel = CancelToken::default();
    let device = FakeDevice {
        cancel: Some(cancel.clone()),
        fail: true,
        ..Default::default()
    };
    let sampler = sampler(device, FakeSa::default());
    let result = sampler.sample_prepared_for_test(&job(), &prepared(&HEADLESS_LIMITS), &cancel);
    let StreamOutcome::Completed(Err(error)) = result.outcome else {
        panic!("device fault was suppressed")
    };
    assert!(error.is_fatal());
}

#[test]
fn incomplete_device_output_is_rejected() {
    let device = FakeDevice {
        short: true,
        ..Default::default()
    };
    let sampler = sampler(device, FakeSa::default());
    let result = sampler.sample_prepared_for_test(
        &job(),
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    assert!(matches!(result.outcome, StreamOutcome::Completed(Err(error)) if error.is_fatal()));
}

/// A launch that does not fit is a non-fatal `Capacity` refusal.
#[test]
fn a_device_capacity_refusal_is_a_capacity_reject() {
    let device = FakeDevice {
        capacity_for_reads: Some(3),
        ..Default::default()
    };
    let sampler = sampler(device.clone(), FakeSa::default());
    let result = sampler.sample_prepared_for_test(
        &job(),
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    assert!(matches!(
        result.outcome,
        StreamOutcome::Completed(Err(SampleError::Capacity))
    ));
    // The device was asked once, and its refusal became the reject.
    assert_eq!(device.calls.lock().unwrap().len(), 1);
}

#[test]
fn read_counts_outside_the_cap_are_refusals_and_never_launch() {
    let device = FakeDevice::default();
    let sampler = sampler(device.clone(), FakeSa::default());
    for reads in [0, MAX_READS + 1] {
        let mut request = job();
        request.params.num_reads = reads;
        let result = sampler.sample_prepared_for_test(
            &request,
            &prepared(&HEADLESS_LIMITS),
            &CancelToken::default(),
        );
        assert!(matches!(
            result.outcome,
            StreamOutcome::Completed(Err(SampleError::Capacity))
        ));
    }
    assert!(device.calls.lock().unwrap().is_empty());
}

#[test]
fn governor_yield_is_busy_and_never_reaches_the_cluster_device() {
    let device = FakeDevice::default();
    let sa = FakeSa {
        yielding: true,
        ..Default::default()
    };
    let sampler = sampler(device.clone(), sa);
    let result = sampler.sample_prepared_for_test(
        &job(),
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    assert!(matches!(
        result.outcome,
        StreamOutcome::Completed(Err(SampleError::DeviceBusy))
    ));
    assert!(device.calls.lock().unwrap().is_empty());
}

#[test]
fn governor_yield_after_device_completion_keeps_finished_reads() {
    let late_yield = Arc::new(AtomicBool::new(false));
    let device = FakeDevice {
        yield_after: Some(late_yield.clone()),
        ..Default::default()
    };
    let sa = FakeSa {
        late_yield,
        ..Default::default()
    };
    let sampler = sampler(device, sa);
    let result = sampler.sample_prepared_for_test(
        &job(),
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    assert!(matches!(result.outcome, StreamOutcome::Completed(Ok(reads)) if reads.len() == 3));
}

/// The miner's own cluster load does not stop a family job: the total load
/// is above the ceiling, but the load of other processes is below it.
#[test]
fn own_gpu_load_above_the_ceiling_does_not_stop_a_family_job() {
    let device = FakeDevice::default();
    let sa = FakeSa {
        governor: Some(Arc::new(UtilGovernor::with_sample_for_test(
            80, true, 100, 90,
        ))),
        ..Default::default()
    };
    let sampler = sampler(device.clone(), sa.clone());
    let result = sampler.sample_prepared_for_test(
        &job(),
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    assert!(matches!(result.outcome, StreamOutcome::Completed(Ok(reads)) if reads.len() == 3));
    let launches = SWEEP_CHUNKS + DESCENT_PASSES;
    assert_eq!(*device.launches.lock().unwrap(), launches);
    // Every command buffer reports its GPU time as the miner's own load.
    assert_eq!(
        sa.busy_us.load(Ordering::SeqCst),
        LAUNCH_US * launches as u64
    );
}

/// Load of other processes above the ceiling stops a family job as busy.
#[test]
fn foreign_gpu_load_above_the_ceiling_stops_a_family_job() {
    let device = FakeDevice::default();
    let sa = FakeSa {
        governor: Some(Arc::new(UtilGovernor::with_sample_for_test(
            80, true, 100, 10,
        ))),
        ..Default::default()
    };
    let sampler = sampler(device.clone(), sa);
    let result = sampler.sample_prepared_for_test(
        &job(),
        &prepared(&HEADLESS_LIMITS),
        &CancelToken::default(),
    );
    assert!(matches!(
        result.outcome,
        StreamOutcome::Completed(Err(SampleError::DeviceBusy))
    ));
    assert_eq!(*device.launches.lock().unwrap(), 0);
}

/// An SA engine that does not open is logged at warn once per process,
/// and every cluster job still runs, with no governor yield. No other test
/// in this binary fails the governor open, so the warning is this test's.
#[test]
fn a_missing_governor_is_logged_and_the_job_still_runs() {
    #[derive(Clone)]
    struct LogWriter(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for LogWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let output = Arc::new(Mutex::new(Vec::new()));
    let writer = LogWriter(Arc::clone(&output));
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(move || writer.clone())
        .finish();
    let device = FakeDevice::default();
    let sa = FakeSa {
        governor_error: Some("Metal device 0: scripted open failure"),
        ..Default::default()
    };
    let sampler = sampler(device.clone(), sa);
    let results = tracing::subscriber::with_default(subscriber, || {
        [0, 1].map(|_| {
            sampler.sample_prepared_for_test(
                &job(),
                &prepared(&HEADLESS_LIMITS),
                &CancelToken::default(),
            )
        })
    });
    for result in results {
        assert!(matches!(result.outcome, StreamOutcome::Completed(Ok(reads)) if reads.len() == 3));
    }
    assert_eq!(
        *device.launches.lock().unwrap(),
        2 * (SWEEP_CHUNKS + DESCENT_PASSES)
    );
    let log = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    assert!(log.contains("WARN"), "{log}");
    assert!(log.contains("scripted open failure"), "{log}");
    // Two jobs, one warning per process.
    assert_eq!(log.matches("no governor yield").count(), 1, "{log}");
}

#[test]
fn an_abandoned_job_never_reaches_the_device() {
    let cancel = CancelToken::default();
    cancel.cancel_through(1);
    let device = FakeDevice::default();
    let sampler = sampler(device.clone(), FakeSa::default());
    let result = sampler.sample_prepared_for_test(&job(), &prepared(&HEADLESS_LIMITS), &cancel);
    assert!(matches!(result.outcome, StreamOutcome::Cancelled));
    assert!(device.calls.lock().unwrap().is_empty());
}

#[test]
fn a_job_without_a_watermark_keeps_all_its_reads() {
    let cancel = CancelToken::default();
    cancel.cancel_through(u64::MAX);
    let mut request = job();
    request.watermark = None;
    let sampler = sampler(FakeDevice::default(), FakeSa::default());
    let result = sampler.sample_prepared_for_test(&request, &prepared(&HEADLESS_LIMITS), &cancel);
    assert!(matches!(result.outcome, StreamOutcome::Completed(Ok(reads)) if reads.len() == 3));
}

#[test]
fn plain_jobs_use_the_sa_stream() {
    let device = FakeDevice::default();
    let sa = FakeSa::default();
    let sampler = sampler(device.clone(), sa.clone());
    let (tx, rx) = tokio::sync::mpsc::channel(1);
    let (out, mut results) = tokio::sync::mpsc::channel(1);
    tx.blocking_send(job()).unwrap();
    drop(tx);
    sampler.sample_stream(rx, out, CancelToken::default());
    assert!(matches!(
        results.blocking_recv().unwrap().outcome,
        StreamOutcome::Completed(Ok(_))
    ));
    assert_eq!(*sa.calls.lock().unwrap(), 1);
    assert_eq!(*sa.streams.lock().unwrap(), 1);
    assert!(device.calls.lock().unwrap().is_empty());
    // The family worker pool widens the stream past the SA width of 4.
    assert_eq!(sampler.stream_width(), 24);
}

#[test]
fn capabilities_are_headless_and_bounded() {
    assert!(<OtsukaSampler as Sampler>::generates_locally());
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_quip-metal-otsuka"))
        .args(["--capabilities", "--device", "2147483647"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let caps: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(caps["solverId"], "quip-metal-otsuka/1");
    assert_eq!(caps["backend"], "metal");
    assert_eq!(caps["algorithm"], "otsuka");
    assert_eq!(caps["maxDegree"], 128);
    for list in ["generatedFamilies", "acceptedFamilies"] {
        assert_eq!(caps[list][0]["familyId"], "quip/twisted-ice-dimer");
        assert_eq!(caps[list][0]["revisions"], serde_json::json!([1]));
        assert!(caps[list][0].get("paramsDigests").is_none());
    }
}

/// The modes of [`headless_miner_entry`], passed in `QUIP_OTSUKA_TEST_MODE`.
const ROUTING: &str = "routing";
const SERIAL: &str = "serial";
const TINY: &str = "tiny";
const UNSUPPORTED: &str = "unsupported";
/// A family lease at 4 sweeps, below every screen, so every salt runs its
/// full anneal.
const LEASE_FULL: &str = "lease-full";
/// A family lease at 4,096 sweeps: every salt stops in the warmup of the
/// first screen.
const LEASE_SCREENED: &str = "lease-screened";
/// A lease of plain draws.
const LEASE_PLAIN: &str = "lease-plain";
/// A family lease beside plain jobs, with the overlap probe.
const LEASE_SERIAL: &str = "lease-serial";

/// A family lease whose anneals each run for [`SLOW_ANNEAL`].
const LEASE_SLOW: &str = "lease-slow";

/// Longer than the second that the session gives a finished lease thread to
/// exit (`LEASE_RETIRE_GRACE` in quip-solver-core).
const SLOW_ANNEAL: Duration = Duration::from_millis(1500);

/// Salts of each lease the lease tests send.
const LEASE_SALTS: u64 = 6;

/// Reads of the family job that the routing fake device refuses.
const REFUSED_READS: u32 = 5;

// The SDK constructs WarmStreamJob and FamilyContext only inside its session.
// The test executable runs as a headless miner to exercise that exact path.
#[test]
fn headless_miner_entry() {
    let Ok(socket) = std::env::var("QUIP_OTSUKA_TEST_COORDINATOR") else {
        return;
    };
    let mode = std::env::var("QUIP_OTSUKA_TEST_MODE").unwrap();
    let probe = Probe::default();
    let device = FakeDevice {
        capacity_for_reads: (mode == ROUTING).then_some(REFUSED_READS as usize),
        probe: (mode == SERIAL || mode == LEASE_SERIAL).then(|| probe.clone()),
        hold: (mode == LEASE_SLOW).then_some(SLOW_ANNEAL),
        ..Default::default()
    };
    let sa = FakeSa {
        probe: (mode == SERIAL || mode == LEASE_SERIAL).then(|| probe.clone()),
        ..Default::default()
    };
    // The tiny budget refuses every family job in preparation.
    let limits = if mode == TINY {
        DeviceLimits {
            memory_bytes: 64,
            max_buffer_bytes: 64,
        }
    } else {
        HEADLESS_LIMITS
    };
    let sampler = OtsukaSampler::with_backends(device.clone(), sa.clone(), limits);
    let args = quip_solver_core::CommonArgs {
        quip_coordinator: Some(socket),
        miner_id: Some("headless-cluster".into()),
        capabilities: false,
        solve: false,
        check: false,
        log_level: "error".into(),
        sweeps_per_beta: None,
    };
    let identity =
        metal_otsuka_identity(&quip_solver_metal::capacity::host_limits(), None).unwrap();
    let exit = quip_solver_core::run_code(identity, &args, || Ok(sampler));
    assert_eq!(exit as u8, 0);
    assert_eq!(
        *sa.streams.lock().unwrap(),
        1,
        "plain jobs must share one persistent stream"
    );
    let annealed = device.calls.lock().unwrap().len();
    match mode.as_str() {
        ROUTING => {
            assert_eq!(*sa.calls.lock().unwrap(), 2);
            assert_eq!(annealed, 2, "both family jobs reach the cluster backend");
        }
        SERIAL => {
            assert_eq!(*sa.calls.lock().unwrap(), 4);
            assert_eq!(annealed, 2);
            assert_eq!(
                probe.overlaps.load(Ordering::SeqCst),
                0,
                "a cluster job ran while an SA job held the GPU"
            );
        }
        TINY => assert_eq!(annealed, 0, "a refused family job never reaches the device"),
        UNSUPPORTED => {
            assert_eq!(*sa.calls.lock().unwrap(), 1, "the job runs on SA");
            assert_eq!(
                annealed, 0,
                "an unsupported family never reaches the cluster"
            );
        }
        LEASE_FULL | LEASE_SCREENED | LEASE_SLOW => {
            assert_eq!(*sa.calls.lock().unwrap(), 0);
            assert!(annealed > 0, "the lease reaches the cluster backend");
        }
        LEASE_PLAIN => {
            assert_eq!(*sa.calls.lock().unwrap() as u64, LEASE_SALTS);
            assert_eq!(annealed, 0, "plain draws never reach the cluster");
        }
        LEASE_SERIAL => {
            assert_eq!(*sa.calls.lock().unwrap(), 3);
            assert!(annealed > 0, "the lease reaches the cluster backend");
            assert_eq!(
                probe.overlaps.load(Ordering::SeqCst),
                0,
                "a lease salt ran while an SA job held the GPU"
            );
        }
        other => panic!("unknown mode {other}"),
    }
}

/// Start the test executable as a headless miner in `mode`.
async fn headless_session(mode: &str) -> support::Session {
    let mode = mode.to_owned();
    support::Session::start_with(4, "", move |socket| {
        let mut command = tokio::process::Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "headless_miner_entry", "--nocapture"])
            .args(["--test-threads", "1"])
            .env("QUIP_OTSUKA_TEST_COORDINATOR", socket)
            .env("QUIP_OTSUKA_TEST_MODE", mode);
        command
    })
    .await
}

fn plain_job(id: &[u8]) -> quip_solver_core::quip_proto::v1::Job {
    use quip_solver_core::quip_proto::v1::{
        ising_problem, CoefficientEncoding, EdgeList, IsingProblem, Job, JobKind,
    };
    use quip_solver_core::quip_protocol::wire::encode_i32_le;
    Job {
        job_id: id.to_vec(),
        kind: JobKind::IsingSample as i32,
        generation: 1,
        ising: Some(IsingProblem {
            graph: Some(ising_problem::Graph::Edges(EdgeList {
                u: vec![0],
                v: vec![1],
            })),
            encoding: CoefficientEncoding::I32 as i32,
            scale: 1000,
            h: encode_i32_le(&[0, 0]),
            j: encode_i32_le(&[-1000]),
            num_reads: 3,
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn warm_routing_keeps_sa_width_and_refuses_only_the_bad_family_job() {
    use quip_solver_core::quip_proto::v1::{coord_msg, RejectReason};
    let mut session = headless_session(ROUTING).await;
    // The initial credits resolve the live width and permit both jobs before either completes.
    assert!(session.log.credits[0] >= 4);
    session
        .send(coord_msg::Msg::SetTarget(support::target(i64::MAX, 4)))
        .await;
    for id in [b"plain-1", b"plain-2"] {
        session.send(coord_msg::Msg::Job(plain_job(id))).await;
    }
    session
        .until("both plain jobs", PHASE_LIMIT, |log| {
            log.results.len() == 2 && log.refunds() == 2
        })
        .await;
    let (base, params) = canonical::fixture();
    let instance = canonical::instance(&base, &params, [7; 32]).unwrap();
    session
        .send(coord_msg::Msg::Job(canonical::job(
            &instance,
            &params,
            b"bad-family",
            REFUSED_READS,
        )))
        .await;
    session
        .until("bad job refusal and refund", PHASE_LIMIT, |log| {
            log.refunds() == 3 || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert_eq!(session.log.rejects.len(), 1);
    assert_eq!(session.log.rejects[0].job_id, b"bad-family");
    assert_eq!(session.log.rejects[0].reason, RejectReason::TooLarge as i32);
    assert_eq!(session.log.results.len(), 2);
    session
        .send(coord_msg::Msg::Job(canonical::job(
            &instance,
            &params,
            b"good-family",
            3,
        )))
        .await;
    session
        .until(
            "next family completes in same session",
            PHASE_LIMIT,
            |log| log.results.len() == 3 && log.refunds() == 4,
        )
        .await;
    assert_eq!(session.log.results[2].job_id, b"good-family");
    assert!(session.log.fatal.is_none());
    assert_eq!(session.log.rejects.len(), 1);
    assert_eq!(session.shutdown(2000).await, 0);
}

/// Plain and family jobs sent together: each family job starts only after
/// every plain job ahead of it answers, and no plain job starts while a
/// family job runs. The headless miner counts overlaps and exits nonzero on
/// any.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_jobs_never_run_beside_sa_jobs() {
    use quip_solver_core::quip_proto::v1::coord_msg;
    let mut session = headless_session(SERIAL).await;
    session
        .send(coord_msg::Msg::SetTarget(support::target(i64::MAX, 4)))
        .await;
    let (base, params) = canonical::fixture();
    let instance = canonical::instance(&base, &params, [7; 32]).unwrap();
    let family = |id: &[u8]| canonical::job(&instance, &params, id, 3);
    // Each round fits the initial credits.
    assert!(session.log.credits[0] >= 4);
    let rounds = [
        vec![
            plain_job(b"plain-1"),
            plain_job(b"plain-2"),
            family(b"family-1"),
            plain_job(b"plain-3"),
        ],
        vec![family(b"family-2"), plain_job(b"plain-4")],
    ];
    let mut sent = 0;
    for round in rounds {
        sent += round.len();
        for job in round {
            session.send(coord_msg::Msg::Job(job)).await;
        }
        session
            .until("every job of the round answers", PHASE_LIMIT, |log| {
                log.results.len() == sent || log.fatal.is_some()
            })
            .await;
    }
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert!(session.log.rejects.is_empty(), "{:?}", session.log.rejects);
    assert_eq!(session.shutdown(2000).await, 0);
}

/// An explicit job bound to a family this binary does not list runs on SA
/// as the plain model.
#[tokio::test(flavor = "multi_thread")]
async fn an_unsupported_family_job_runs_on_sa() {
    use quip_solver_core::quip_proto::v1::coord_msg;
    let mut session = headless_session(UNSUPPORTED).await;
    session
        .send(coord_msg::Msg::SetTarget(support::target(i64::MAX, 4)))
        .await;
    let instance = canonical::uniform_instance();
    session
        .send(coord_msg::Msg::Job(canonical::uniform_job(
            &instance,
            b"uniform-field",
        )))
        .await;
    session
        .until("the plain result", PHASE_LIMIT, |log| {
            !log.results_for(b"uniform-field").is_empty() || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert!(session.log.rejects.is_empty(), "{:?}", session.log.rejects);
    assert_eq!(session.shutdown(2000).await, 0);
}

/// A family job past the cluster memory budget is a `TooLarge` reject with
/// one refund, refused in preparation before any allocation.
#[tokio::test(flavor = "multi_thread")]
async fn a_family_job_past_the_cluster_budget_is_refused_before_allocation() {
    use quip_solver_core::quip_proto::v1::{coord_msg, RejectReason};
    let mut session = headless_session(TINY).await;
    session
        .send(coord_msg::Msg::SetTarget(support::target(i64::MAX, 4)))
        .await;
    let (base, params) = canonical::fixture();
    let instance = canonical::instance(&base, &params, [7; 32]).unwrap();
    session
        .send(coord_msg::Msg::Job(canonical::job(
            &instance,
            &params,
            b"too-large",
            3,
        )))
        .await;
    session
        .until("refusal and refund", PHASE_LIMIT, |log| {
            log.refunds() == 1 || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert_eq!(session.log.rejects.len(), 1);
    assert_eq!(session.log.rejects[0].reason, RejectReason::TooLarge as i32);
    assert_eq!(session.shutdown(2000).await, 0);
}

/// Send the conformance topology and a twisted-ice-dimer lease of
/// [`LEASE_SALTS`] salts of `generation` at `num_sweeps` sweeps, under a target of
/// `max_energy_milli`. Returns the instance of
/// each salt that generates one, by nonce.
async fn send_family_lease(
    session: &mut support::Session,
    id: &[u8],
    generation: u64,
    max_energy_milli: i64,
    num_sweeps: u32,
) -> Vec<(
    [u8; 32],
    quip_solver_core::ising_generators::instance::Instance,
)> {
    use quip_solver_core::quip_proto::v1::{coord_msg, EdgeList, GeneratorAlgorithm, Topology};
    use quip_solver_core::quip_protocol::lease::LeaseSpec;
    const HASH: [u8; 32] = [0x74; 32];
    let (base, params) = canonical::fixture();
    let mut request = support::lease(id, generation, HASH, 0, LEASE_SALTS);
    let generator = request.generator.as_mut().unwrap();
    generator.algorithm = GeneratorAlgorithm::FamilyChacha8V1 as i32;
    generator.family = Some(canonical::descriptor(&params));
    generator.topology_order_digest = base.order_digest().to_vec();
    let spec = LeaseSpec::from_proto(generator).unwrap();
    session
        .send(coord_msg::Msg::Topology(Topology {
            hash: HASH.to_vec(),
            nodes: base.node_ids().to_vec(),
            edges: Some(EdgeList {
                u: base.edges().iter().map(|&(u, _)| u).collect(),
                v: base.edges().iter().map(|&(_, v)| v).collect(),
            }),
            allowed_h_milli: vec![0],
            allowed_j_milli: vec![-1000, 1000],
        }))
        .await;
    session
        .send(coord_msg::Msg::SetTarget(support::target(
            max_energy_milli,
            num_sweeps,
        )))
        .await;
    session.send(coord_msg::Msg::Job(request)).await;
    (0..LEASE_SALTS)
        .filter_map(|index| {
            let nonce = spec.nonce(index).unwrap();
            canonical::instance(&base, &params, nonce).map(|instance| (nonce, instance))
        })
        .collect()
}

/// The energy on `instance` of the spins that read `read` of the fake
/// device returns.
fn fake_read_energy(
    instance: &quip_solver_core::ising_generators::instance::Instance,
    read: usize,
) -> i64 {
    let spins: Vec<i8> = (0..instance.node_ids().len())
        .map(|node| {
            if (read + node).is_multiple_of(2) {
                1
            } else {
                -1
            }
        })
        .collect();
    let edges: Vec<_> = instance
        .edges()
        .iter()
        .map(|&(u, v)| (u as usize, v as usize))
        .collect();
    instance.offset_milli()
        + quip_solver_core::quip_protocol::scoring::energy_from_milli(
            &spins,
            instance.h(),
            instance.j(),
            &edges,
        )
}

/// The miner works a family lease itself and sends one `Result`: the reads
/// of the first salt whose full anneal meets the target, scored on its
/// instance. The lease summary counts every salt.
#[tokio::test(flavor = "multi_thread")]
async fn a_family_lease_sends_the_reads_of_one_full_anneal() {
    use quip_solver_core::quip_protocol::wire::decode_spins_packed;
    let mut session = headless_session(LEASE_FULL).await;
    let instances = send_family_lease(&mut session, b"full", 1, i64::MAX, 4).await;
    assert!(instances.len() > 1);
    session
        .until("lease done and credit", PHASE_LIMIT, |log| {
            (log.done_count(b"full") == 1 && log.refunds() == 1) || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert!(session.log.rejects.is_empty(), "{:?}", session.log.rejects);
    assert_eq!(
        session.log.results.len(),
        instances.len(),
        "one result per salt"
    );
    let result = &session.log.results[0];
    let (_, instance) = instances
        .iter()
        .find(|(nonce, _)| result.nonce == nonce)
        .expect("the result names a salt of the lease");
    assert!(!result.solutions.is_empty());
    for (read, solution) in result.solutions.iter().enumerate() {
        let n = instance.node_ids().len();
        let spins = decode_spins_packed(&solution.spins, n).unwrap();
        assert_eq!(spins[0], if read.is_multiple_of(2) { 1 } else { -1 });
        assert_eq!(solution.energy_milli, fake_read_energy(instance, read));
    }
    let done = session.log.done(b"full").unwrap();
    assert_eq!(done.salts_done, instances.len() as u64);
    let best = instances
        .iter()
        .map(|(_, instance)| fake_read_energy(instance, 0).min(fake_read_energy(instance, 1)))
        .min()
        .unwrap();
    assert_eq!(done.best_energy_milli, best);
    assert_eq!(session.shutdown(2000).await, 0);
}

/// When no salt meets the target, the lease still sends the reads of every
/// salt, and its best energy is the lowest energy it sent.
#[tokio::test(flavor = "multi_thread")]
async fn a_lease_sends_every_salt_and_its_best_energy() {
    let mut session = headless_session(LEASE_SCREENED).await;
    // No read reaches this target, so no salt is sent before the lease ends.
    let instances = send_family_lease(&mut session, b"screened", 1, i64::MIN, 4096).await;
    assert!(instances.len() > 1);
    session
        .until("lease done and credit", PHASE_LIMIT, |log| {
            (log.done_count(b"screened") == 1 && log.refunds() == 1) || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    let done = session.log.done(b"screened").unwrap();
    assert_eq!(done.salts_done, instances.len() as u64);
    let energy = |instance| fake_read_energy(instance, 0).min(fake_read_energy(instance, 1));
    let best = instances.iter().map(|(_, i)| energy(i)).min().unwrap();
    assert_eq!(done.best_energy_milli, best);
    assert_eq!(
        session.log.results.len(),
        instances.len(),
        "one result per salt"
    );
    let result = session
        .log
        .results
        .iter()
        .min_by_key(|r| r.solutions.iter().map(|s| s.energy_milli).min())
        .unwrap();
    let (_, instance) = instances
        .iter()
        .find(|(nonce, _)| result.nonce == nonce)
        .expect("the result names a salt of the lease");
    assert_eq!(energy(instance), best, "the result is the best salt");
    assert_eq!(result.solutions.len(), 4, "the reads of the best salt");
    assert_eq!(
        result.solutions.iter().map(|s| s.energy_milli).min(),
        Some(best)
    );
    assert_eq!(session.shutdown(2000).await, 0);
}

/// A lease stays open while a full anneal of one of its salts runs, so an
/// anneal that outlasts the rest of the lease still sends its reads. Here
/// every anneal runs longer than the session gives a finished lease thread
/// to exit.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_full_anneal_still_sends_its_reads() {
    let mut session = headless_session(LEASE_SLOW).await;
    let started = std::time::Instant::now();
    let instances = send_family_lease(&mut session, b"slow", 1, i64::MAX, 4).await;
    assert!(!instances.is_empty());
    session
        .until("lease done and credit", PHASE_LIMIT, |log| {
            (log.done_count(b"slow") == 1 && log.refunds() == 1) || log.fatal.is_some()
        })
        .await;
    assert!(started.elapsed() >= SLOW_ANNEAL);
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert_eq!(session.log.results.len(), instances.len());
    assert_eq!(
        session.log.done(b"slow").unwrap().salts_done,
        instances.len() as u64
    );
    assert_eq!(session.shutdown(2000).await, 0);
}

/// Every fake checkpoint enters the actual gate callback. A nested statistics
/// lock would hold the GPU turn forever and prevent this lease from finishing.
#[tokio::test(flavor = "multi_thread")]
async fn lease_checkpoints_update_gate_value_and_finish() {
    let mut session = headless_session(LEASE_FULL).await;
    let instances = send_family_lease(&mut session, b"gates", 1, i64::MIN, 262_144).await;
    session
        .until("gated lease finishes", PHASE_LIMIT, |log| {
            log.done_count(b"gates") == 1 || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert_eq!(
        session.log.done(b"gates").unwrap().salts_done,
        instances.len() as u64
    );
    assert_eq!(session.log.results_for(b"gates").len(), instances.len());
    assert_eq!(session.shutdown(2000).await, 0);
}

/// A round cancel ends a lease while its anneals run: the summary comes at
/// once with no reads, and the lease of the next round runs to its result
/// while the threads of the cancelled lease still leave.
#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_lease_gives_way_to_the_next_round() {
    use quip_solver_core::quip_proto::v1::{coord_msg, Cancel};
    let mut session = headless_session(LEASE_SLOW).await;
    send_family_lease(&mut session, b"old-round", 1, i64::MAX, 4).await;
    tokio::time::sleep(SLOW_ANNEAL / 5).await;
    let cancelled = std::time::Instant::now();
    session
        .send(coord_msg::Msg::Cancel(Cancel { max_generation: 1 }))
        .await;
    session
        .until("cancel summary and credit", PHASE_LIMIT, |log| {
            (log.done_count(b"old-round") == 1 && log.refunds() == 1) || log.fatal.is_some()
        })
        .await;
    assert!(
        cancelled.elapsed() < SLOW_ANNEAL / 2,
        "the summary waits for no anneal"
    );
    assert!(
        session.log.results.is_empty(),
        "a cancelled lease sends no reads"
    );
    let instances = send_family_lease(&mut session, b"new-round", 2, i64::MAX, 4).await;
    assert!(!instances.is_empty());
    session
        .until("next lease done", PHASE_LIMIT, |log| {
            (log.done_count(b"new-round") == 1 && log.refunds() == 2) || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert_eq!(session.log.results.len(), instances.len());
    assert!(session.log.results.iter().all(|r| r.job_id == b"new-round"));
    assert_eq!(session.shutdown(4000).await, 0);
}

/// A lease of plain draws runs on the SA engine. It sends one `Result`,
/// whose reads verify against the redrawn problem of its salt, and the
/// lease summary counts every salt.
#[tokio::test(flavor = "multi_thread")]
async fn a_plain_lease_runs_on_sa_and_verifies() {
    use quip_solver_core::quip_proto::v1::{coord_msg, EdgeList, Topology};
    use quip_solver_core::quip_protocol::lease::{verify_lease_result, TopologyView};
    const HASH: [u8; 32] = [0x75; 32];
    let mut session = headless_session(LEASE_PLAIN).await;
    // The fake SA engine returns two spins.
    let topology = Topology {
        hash: HASH.to_vec(),
        nodes: vec![0, 1],
        edges: Some(EdgeList {
            u: vec![0],
            v: vec![1],
        }),
        allowed_h_milli: vec![0],
        allowed_j_milli: vec![-1000, 1000],
    };
    let view = TopologyView::from_proto(&topology).unwrap();
    session.send(coord_msg::Msg::Topology(topology)).await;
    session
        .send(coord_msg::Msg::SetTarget(support::target(i64::MAX, 4)))
        .await;
    let request = support::lease(b"plain-lease", 1, HASH, 0, LEASE_SALTS);
    let spec = request.generator.clone().unwrap();
    session.send(coord_msg::Msg::Job(request)).await;
    session
        .until("lease done and credit", PHASE_LIMIT, |log| {
            (log.done_count(b"plain-lease") == 1 && log.refunds() == 1) || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert!(session.log.rejects.is_empty(), "{:?}", session.log.rejects);
    assert_eq!(
        session.log.results.len() as u64,
        LEASE_SALTS,
        "one result per salt"
    );
    for result in &session.log.results {
        verify_lease_result(&spec, &view, &support::permissive_target(), result)
            .expect("the reads verify against the redrawn problem");
    }
    let done = session.log.done(b"plain-lease").unwrap();
    assert_eq!(done.salts_done, LEASE_SALTS);
    assert_eq!(session.shutdown(2000).await, 0);
}

/// A family lease and plain jobs at the same time: no lease salt runs while
/// an SA job holds the GPU, and no SA job starts while a lease salt runs.
/// The headless miner counts overlaps and exits nonzero on any.
#[tokio::test(flavor = "multi_thread")]
async fn lease_salts_never_run_beside_sa_jobs() {
    use quip_solver_core::quip_proto::v1::coord_msg;
    let mut session = headless_session(LEASE_SERIAL).await;
    let instances = send_family_lease(&mut session, b"beside", 1, i64::MAX, 4).await;
    assert!(!instances.is_empty());
    for id in [b"plain-1", b"plain-2", b"plain-3"] {
        session.send(coord_msg::Msg::Job(plain_job(id))).await;
    }
    session
        .until("the lease and every plain job", PHASE_LIMIT, |log| {
            (log.done_count(b"beside") == 1 && log.results.len() == instances.len() + 3)
                || log.fatal.is_some()
        })
        .await;
    assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
    assert!(session.log.rejects.is_empty(), "{:?}", session.log.rejects);
    assert_eq!(session.shutdown(2000).await, 0);
}

mod canonical {
    use quip_solver_conformance::families::{export_instances, reference_revision};
    use quip_solver_core::ising_generators::{
        descriptor::params_digest, family::BaseTopology, ice::TWISTED_DIMER_V1, instance::Instance,
    };
    use quip_solver_core::quip_proto::v1::{
        ising_problem, CoefficientEncoding, EdgeList, FamilyBinding, FamilyDescriptor,
        IsingProblem, Job, JobKind,
    };
    use quip_solver_core::quip_protocol::wire::encode_i32_le;

    /// The conformance topology of twisted-ice-dimer revision 1, and its
    /// first parameter set that generates an instance at nonce `[7; 32]`.
    pub(super) fn fixture() -> (BaseTopology, Vec<u8>) {
        let reference = reference_revision(TWISTED_DIMER_V1.family_id, 1).unwrap();
        let stored = quip_solver_conformance::topology(reference.topology).unwrap();
        let base = BaseTopology::new(stored.nodes, &stored.edges).unwrap();
        let params = reference
            .params
            .iter()
            .find(|p| {
                export_instances(reference.contract, p, &base, &[[7; 32]])
                    .is_ok_and(|instances| instances.into_iter().any(|i| i.is_ok()))
            })
            .unwrap()
            .to_vec();
        (base, params)
    }

    pub(super) fn job(instance: &Instance, params: &[u8], id: &[u8], reads: u32) -> Job {
        Job {
            job_id: id.to_vec(),
            kind: JobKind::IsingSample as i32,
            generation: 1,
            ising: Some(IsingProblem {
                graph: Some(ising_problem::Graph::Edges(EdgeList {
                    u: instance.edges().iter().map(|&(u, _)| u).collect(),
                    v: instance.edges().iter().map(|&(_, v)| v).collect(),
                })),
                encoding: CoefficientEncoding::I32 as i32,
                scale: 1000,
                h: encode_i32_le(instance.h()),
                j: encode_i32_le(instance.j()),
                num_reads: reads,
                num_sweeps: 4,
                family: Some(FamilyBinding {
                    family: Some(descriptor(params)),
                    nonce: vec![7; 32],
                    instance_digest: instance.digest().to_vec(),
                    metadata: instance.metadata().to_vec(),
                    topology_order_digest: instance.topology_order_digest().to_vec(),
                    node_ids: instance.node_ids().to_vec(),
                    offset_milli: instance.offset_milli(),
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    /// The canonical `vectors/uniform-field` revision 1 instance at
    /// `P_SPEC` on `T_SPARSE`, a family that `quip-metal-otsuka` does not
    /// list.
    pub(super) fn uniform_instance() -> Instance {
        use quip_solver_conformance::families::layered::{P_SPEC, UNIFORM_V1};
        let stored = quip_solver_conformance::t_sparse().unwrap();
        let topology = BaseTopology::new(stored.nodes, &stored.edges).unwrap();
        let nonces: Vec<[u8; 32]> = (0..=u8::MAX).map(|byte| [byte; 32]).collect();
        export_instances(&UNIFORM_V1, &P_SPEC, &topology, &nonces)
            .unwrap()
            .into_iter()
            .find_map(Result::ok)
            .expect("one of 256 nonces generates")
    }

    /// An explicit job of `instance`, bound to `vectors/uniform-field`.
    pub(super) fn uniform_job(instance: &Instance, id: &[u8]) -> Job {
        use quip_solver_conformance::families::layered::{P_SPEC, UNIFORM_V1};
        Job {
            job_id: id.to_vec(),
            kind: JobKind::IsingSample as i32,
            generation: 1,
            ising: Some(IsingProblem {
                graph: Some(ising_problem::Graph::Edges(EdgeList {
                    u: instance.edges().iter().map(|&(u, _)| u).collect(),
                    v: instance.edges().iter().map(|&(_, v)| v).collect(),
                })),
                encoding: CoefficientEncoding::I32 as i32,
                scale: 1000,
                h: encode_i32_le(instance.h()),
                j: encode_i32_le(instance.j()),
                num_reads: 3,
                num_sweeps: 4,
                family: Some(FamilyBinding {
                    family: Some(FamilyDescriptor {
                        family_id: UNIFORM_V1.family_id.into(),
                        revision: UNIFORM_V1.revision,
                        params: P_SPEC.to_vec(),
                        params_digest: params_digest(&P_SPEC).to_vec(),
                    }),
                    nonce: instance.nonce().unwrap().to_vec(),
                    instance_digest: instance.digest().to_vec(),
                    metadata: instance.metadata().to_vec(),
                    topology_order_digest: instance.topology_order_digest().to_vec(),
                    node_ids: instance.node_ids().to_vec(),
                    offset_milli: instance.offset_milli(),
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    pub(super) fn descriptor(params: &[u8]) -> FamilyDescriptor {
        FamilyDescriptor {
            family_id: TWISTED_DIMER_V1.family_id.into(),
            revision: 1,
            params: params.to_vec(),
            params_digest: params_digest(params).to_vec(),
        }
    }

    pub(super) fn instance(
        base: &BaseTopology,
        params: &[u8],
        nonce: [u8; 32],
    ) -> Option<Instance> {
        export_instances(&TWISTED_DIMER_V1, params, base, &[nonce])
            .unwrap()
            .pop()
            .unwrap()
            .ok()
    }
}

/// The real binary and the production sampler on the Metal device.
mod gpu {
    use super::canonical::{descriptor, fixture, instance};
    use super::support::{lease, target, Session};
    use super::PHASE_LIMIT;
    use quip_solver_core::ising_generators::instance::Instance;
    use quip_solver_core::quip_proto::v1::{coord_msg, EdgeList, GeneratorAlgorithm, Topology};
    use quip_solver_core::quip_protocol::lease::LeaseSpec;
    use quip_solver_core::quip_protocol::scoring::energy_from_milli;
    use quip_solver_core::quip_protocol::wire::decode_spins_packed;
    use quip_solver_core::{
        CancelToken, IsingGraph, SampleParams, Sampler, StreamJob, StreamOutcome,
    };
    use quip_solver_metal::cluster::sampler::OtsukaSampler;
    use quip_solver_metal::metal_device::MetalDevice;
    use quip_solver_metal::{sample_ising, Kernel};

    const BIN: &str = env!("CARGO_BIN_EXE_quip-metal-otsuka");
    const HASH: [u8; 32] = [0x73; 32];

    fn assert_scores(result: &quip_solver_core::quip_proto::v1::Result, instance: &Instance) {
        let edges: Vec<_> = instance
            .edges()
            .iter()
            .map(|&(u, v)| (u as usize, v as usize))
            .collect();
        assert!(!result.solutions.is_empty());
        for solution in &result.solutions {
            let spins = decode_spins_packed(&solution.spins, instance.node_ids().len()).unwrap();
            assert_eq!(
                solution.energy_milli,
                energy_from_milli(&spins, instance.h(), instance.j(), &edges)
            );
        }
    }

    /// A ring with alternating couplings, as in `tests/stream_contract.rs`.
    fn ring(n: usize) -> IsingGraph {
        let edges: Vec<(usize, usize)> = (0..n).map(|u| (u, (u + 1) % n)).collect();
        let j = (0..n)
            .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        IsingGraph::new(vec![0.0; n], j, edges)
    }

    /// A plain job on `quip-metal-otsuka` runs the sampler of
    /// `quip-metal-sa`: the SA stream that the session path forwards plain
    /// jobs to returns the reads of `sample_ising` on SA with the same seed,
    /// and the direct call does too. The session seeds each job from OS
    /// entropy, so this compares the engines in process.
    #[test]
    fn a_plain_job_returns_the_sa_reads_for_the_same_seed() {
        let sampler = OtsukaSampler::open(
            0,
            100,
            false,
            false,
            quip_solver_metal::streaming::StallPolicy::default(),
        )
        .unwrap();
        let graph = ring(64);
        let params = SampleParams {
            num_reads: 64,
            num_sweeps: 64,
            seed: 41,
            ..Default::default()
        };
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let (out, mut results) = tokio::sync::mpsc::channel(1);
        tx.blocking_send(StreamJob {
            job_id: b"plain".to_vec(),
            graph: graph.clone(),
            params: params.clone(),
            watermark: None,
        })
        .unwrap();
        drop(tx);
        sampler.sample_stream(rx, out, CancelToken::default());
        let StreamOutcome::Completed(Ok(streamed)) = results.blocking_recv().unwrap().outcome
        else {
            panic!("the plain job did not complete")
        };
        let device = MetalDevice::open(0).unwrap();
        let direct = sample_ising(&device, &graph, &params, Kernel::Sa).unwrap();
        assert_eq!(streamed, direct);
        assert_eq!(sampler.sample(&graph, &params).unwrap(), direct);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn explicit_twisted_dimer_job_scores_on_original_model() {
        let (base, params) = fixture();
        let instance = instance(&base, &params, [7; 32]).unwrap();
        let mut session = Session::start(BIN, 1, "").await;
        session
            .send(coord_msg::Msg::SetTarget(target(i64::MAX, 4)))
            .await;
        session
            .send(coord_msg::Msg::Job(super::canonical::job(
                &instance,
                &params,
                b"explicit-cluster",
                64,
            )))
            .await;
        session
            .until("explicit result and credit", PHASE_LIMIT, |log| {
                !log.results.is_empty() && log.refunds() == 1
            })
            .await;
        assert!(session.log.rejects.is_empty());
        assert_eq!(session.log.results[0].solutions.len(), 64);
        assert_scores(&session.log.results[0], &instance);
        assert_eq!(session.shutdown(2000).await, 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn canonical_host_family_lease_reaches_cluster_and_refunds_credit() {
        let (base, params) = fixture();
        let mut request = lease(b"host-cluster", 1, HASH, 0, 2);
        let generator = request.generator.as_mut().unwrap();
        generator.algorithm = GeneratorAlgorithm::FamilyChacha8V1 as i32;
        generator.family = Some(descriptor(&params));
        generator.topology_order_digest = base.order_digest().to_vec();
        let spec = LeaseSpec::from_proto(generator).unwrap();
        let mut session = Session::start(BIN, 1, "").await;
        session
            .send(coord_msg::Msg::Topology(Topology {
                hash: HASH.to_vec(),
                nodes: base.node_ids().to_vec(),
                edges: Some(EdgeList {
                    u: base.edges().iter().map(|&(u, _)| u).collect(),
                    v: base.edges().iter().map(|&(_, v)| v).collect(),
                }),
                allowed_h_milli: vec![0],
                allowed_j_milli: vec![-1000, 1000],
            }))
            .await;
        session
            .send(coord_msg::Msg::SetTarget(target(i64::MAX, 4)))
            .await;
        session.send(coord_msg::Msg::Job(request)).await;
        session
            .until("family lease and credit", PHASE_LIMIT, |log| {
                log.done_count(b"host-cluster") == 1 && log.refunds() == 1
            })
            .await;
        assert!(session.log.rejects.is_empty());
        // At 4 sweeps no screen runs. Each salt sends the reads of one full
        // anneal, scored on the instance of that salt.
        let generated: Vec<_> = (0..2)
            .filter_map(|index| {
                let nonce = spec.nonce(index).unwrap();
                instance(&base, &params, nonce).map(|instance| (nonce, instance))
            })
            .collect();
        assert!(!generated.is_empty());
        assert_eq!(session.log.results.len(), generated.len());
        let result = &session.log.results[0];
        let (_, instance) = generated
            .iter()
            .find(|(nonce, _)| result.nonce == nonce)
            .unwrap();
        assert_scores(result, instance);
        let done = session.log.done(b"host-cluster").unwrap();
        assert_eq!(done.salts_done, generated.len() as u64);
        assert_eq!(session.shutdown(2000).await, 0);
    }

    /// The canonical parameters of the chain's dimer1200 family, as in
    /// `tests/cluster_device.rs`.
    #[cfg(feature = "measurements")]
    const DIMER_1200_PARAMS: [u8; 34] = [
        0x01, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x02, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x04, 0x03, 0x00, 0x02, 0x00, 0x00, 0x00, 0x3e, 0x00, 0x04, 0x00, 0x04, 0x00, 0x00, 0x00,
        0xb0, 0x04, 0x00, 0x00,
    ];

    /// Measurement: the salts per second of the real binary on dimer1200
    /// leases of the live Zephyr z(12, 4) graph, against a test coordinator
    /// that accepts every frame at once. `OTSUKA_LEASES` leases of
    /// `OTSUKA_LEASE_SALTS` salts run at the same time. The miner inherits
    /// the environment, so `QUIP_SCREEN` and the other knobs apply; a third
    /// stage at z 99 passes no salt to the full anneal. `OTSUKA_BIN` names
    /// another build of the miner to measure.
    #[cfg(feature = "measurements")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "measurement: minutes of GPU time"]
    #[expect(clippy::print_stderr, reason = "report the measured rate")]
    async fn live_lease_rate() {
        let env =
            |name: &str, default: u64| std::env::var(name).map_or(default, |v| v.parse().unwrap());
        let leases = env("OTSUKA_LEASES", 2);
        let salts = env("OTSUKA_LEASE_SALTS", 2000);
        let stored =
            quip_solver_conformance::topology("../topologies/zephyr-z12t4-live.bin.gz").unwrap();
        let base = quip_solver_core::ising_generators::family::BaseTopology::new(
            stored.nodes.clone(),
            &stored.edges,
        )
        .unwrap();
        let binary = std::env::var("OTSUKA_BIN").unwrap_or_else(|_| BIN.to_owned());
        let mut session = Session::start(&binary, 2, "").await;
        session
            .send(coord_msg::Msg::Topology(Topology {
                hash: HASH.to_vec(),
                nodes: stored.nodes,
                edges: Some(EdgeList {
                    u: stored.edges.iter().map(|&(u, _)| u).collect(),
                    v: stored.edges.iter().map(|&(_, v)| v).collect(),
                }),
                allowed_h_milli: vec![0],
                allowed_j_milli: vec![-1000, 1000],
            }))
            .await;
        // The live job shape: 40 reads at 1,048,576 sweeps.
        session
            .send(coord_msg::Msg::SetTarget(
                quip_solver_core::quip_proto::v1::SetTarget {
                    num_reads: 40,
                    ..target(i64::MIN, 1_048_576)
                },
            ))
            .await;
        let ids: Vec<Vec<u8>> = (0..leases)
            .map(|k| format!("rate-{k}").into_bytes())
            .collect();
        let started = std::time::Instant::now();
        for (k, id) in ids.iter().enumerate() {
            let mut request = lease(id, 1, HASH, k as u64 * salts, salts);
            let generator = request.generator.as_mut().unwrap();
            generator.algorithm = GeneratorAlgorithm::FamilyChacha8V1 as i32;
            generator.family = Some(descriptor(&DIMER_1200_PARAMS));
            generator.topology_order_digest = base.order_digest().to_vec();
            session.send(coord_msg::Msg::Job(request)).await;
        }
        let limit = std::time::Duration::from_secs(env("OTSUKA_RATE_LIMIT_S", 1800));
        session
            .until("every lease done", limit, |log| {
                !log.rejects.is_empty() || ids.iter().all(|id| log.done_count(id) == 1)
            })
            .await;
        let seconds = started.elapsed().as_secs_f64();
        assert!(session.log.rejects.is_empty(), "{:?}", session.log.rejects);
        let done: u64 = session.log.lease_done.iter().map(|d| d.salts_done).sum();
        let best = session
            .log
            .lease_done
            .iter()
            .map(|d| d.best_energy_milli)
            .min()
            .unwrap();
        eprintln!(
            "{leases} leases of {salts} salts: {done} salts in {seconds:.1} s, {:.1} salts per \
             second, {} results, best {best}",
            done as f64 / seconds,
            session.log.results.len(),
        );
        assert_eq!(session.shutdown(5000).await, 0);
    }

    /// Measurement: lease turnover with real full anneals, as the live
    /// coordinator drives it. `OTSUKA_LEASES_IN_FLIGHT` dimer1200 leases of
    /// `OTSUKA_LEASE_SALTS` salts stay in flight for `OTSUKA_TURNOVER_S`
    /// seconds: each lease summary brings the next lease. Prints every summary and every
    /// `Result` with its arrival time. The miner inherits the environment;
    /// a `QUIP_SCREEN` with low z values sends more salts to the full
    /// anneal.
    #[cfg(feature = "measurements")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "measurement: many minutes of GPU time"]
    #[expect(clippy::print_stderr, reason = "report the measured events")]
    async fn live_lease_turnover() {
        let env =
            |name: &str, default: u64| std::env::var(name).map_or(default, |v| v.parse().unwrap());
        let salts = env("OTSUKA_LEASE_SALTS", 2700);
        let seconds = env("OTSUKA_TURNOVER_S", 900);
        let in_flight = env("OTSUKA_LEASES_IN_FLIGHT", 2);
        let stored =
            quip_solver_conformance::topology("../topologies/zephyr-z12t4-live.bin.gz").unwrap();
        let base = quip_solver_core::ising_generators::family::BaseTopology::new(
            stored.nodes.clone(),
            &stored.edges,
        )
        .unwrap();
        let binary = std::env::var("OTSUKA_BIN").unwrap_or_else(|_| BIN.to_owned());
        let mut session = Session::start(&binary, 2, "").await;
        let credits: u32 = session.log.credits.iter().sum();
        eprintln!("the miner granted {credits} credits");
        session
            .send(coord_msg::Msg::Topology(Topology {
                hash: HASH.to_vec(),
                nodes: stored.nodes,
                edges: Some(EdgeList {
                    u: stored.edges.iter().map(|&(u, _)| u).collect(),
                    v: stored.edges.iter().map(|&(_, v)| v).collect(),
                }),
                allowed_h_milli: vec![0],
                allowed_j_milli: vec![-1000, 1000],
            }))
            .await;
        session
            .send(coord_msg::Msg::SetTarget(
                quip_solver_core::quip_proto::v1::SetTarget {
                    num_reads: 40,
                    ..target(i64::MIN, 1_048_576)
                },
            ))
            .await;
        let started = std::time::Instant::now();
        let limit = std::time::Duration::from_secs(seconds);
        let (mut issued, mut done, mut results) = (0_u64, 0, 0);
        while started.elapsed() < limit {
            while issued < done as u64 + in_flight {
                let id = format!("turn-{issued}").into_bytes();
                let mut request = lease(&id, 1, HASH, issued * salts, salts);
                let generator = request.generator.as_mut().unwrap();
                generator.algorithm = GeneratorAlgorithm::FamilyChacha8V1 as i32;
                generator.family = Some(descriptor(&DIMER_1200_PARAMS));
                generator.topology_order_digest = base.order_digest().to_vec();
                session.send(coord_msg::Msg::Job(request)).await;
                issued += 1;
            }
            session
                .until("a summary or a result", PHASE_LIMIT * 20, |log| {
                    log.lease_done.len() > done
                        || log.results.len() > results
                        || !log.rejects.is_empty()
                        || log.fatal.is_some()
                })
                .await;
            assert!(session.log.fatal.is_none(), "{:?}", session.log.fatal);
            assert!(session.log.rejects.is_empty(), "{:?}", session.log.rejects);
            let at = started.elapsed().as_secs_f64();
            for result in &session.log.results[results..] {
                let best = result.solutions.iter().map(|s| s.energy_milli).min();
                eprintln!(
                    "{at:7.1} s result {} reads {} best {best:?}",
                    String::from_utf8_lossy(&result.job_id),
                    result.solutions.len(),
                );
            }
            for summary in &session.log.lease_done[done..] {
                eprintln!(
                    "{at:7.1} s done {} salts {} best {}",
                    String::from_utf8_lossy(&summary.job_id),
                    summary.salts_done,
                    summary.best_energy_milli,
                );
            }
            results = session.log.results.len();
            done = session.log.lease_done.len();
        }
        eprintln!("{issued} leases issued, {done} done, {results} results");
        let _ = session.shutdown(5000).await;
    }
}
