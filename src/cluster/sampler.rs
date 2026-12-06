// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Otsuka on validated twisted-ice-dimer jobs, Metal SA on every other job.
//! Port of the CUDA `src/cluster/sampler.rs`.
//!
//! The cluster device and Metal SA each have their own command queue, and
//! each plans its command buffers against the 500 ms ceiling on the
//! assumption that it owns the GPU. So the sampler never runs a cluster job
//! while an SA job is in flight: a family job waits until every plain job it
//! forwarded to the SA stream has answered, and the dispatcher forwards no
//! plain job while a cluster job runs. Cluster jobs run on a pool of worker
//! threads: their short screen anneals share the GPU, and their full anneals
//! take turns.
//!
//! The miner works each lease itself (`Sampler::sample_lease`). A pool of
//! threads generates, prepares, and screens the salts, so no salt waits for
//! the session to generate it, and a lease sends one `Result` at most.
//! Against a test coordinator that takes every frame at once
//! (Apple M4 Max, 2026-11-16, two dimer1200 leases of 2,000 salts, GPU
//! shared with a second miner), the lease path screened 95 salts per second
//! and the miner before this change 68, the mean of nine runs each. Both
//! were bound by their share of the GPU.

use super::device::{BetaLadder, ClusterDevice, ClusterDeviceError, ClusterParams, Watch};
use super::learn::{audit, Predictor, Scores, StageAction, Statistics, StatsKey, GATES};
use super::pick::{Candidate, DeepLine};
use super::structure::{Structure, DEFAULT_WEIGHTS};
use super::{Model, PreparedGraph, Weights};
use crate::capacity::DeviceLimits;
use crate::combined::CombinedSampler;
use crate::Kernel;
use quip_solver_core::families::{Declaration, FamilyClaim, FamilyContext};
use quip_solver_core::ising_generators::family::SaltFault;
use quip_solver_core::ising_generators::ice::TWISTED_DIMER_V1;
use quip_solver_core::quip_protocol::scoring::{energy_from_milli, energy_milli};
use quip_solver_core::{
    BetaSchedule, CancelToken, FamilyLease, IsingGraph, Lease, LeaseSink, OpenError, SampleError,
    SampleParams, Sampler, SamplerResult, StreamJob, StreamOutcome, StreamResult, TopologyView,
    WarmStart, WarmStreamJob,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{channel, Receiver, Sender};

/// Stable binary identity.
pub const OTSUKA_SOLVER_ID: &str = "quip-metal-otsuka/1";

/// The degree bound of the Otsuka identity. The session enforces it for
/// family and plain jobs.
pub const MAX_DEGREE: usize = 128;

/// Reads per job at most: one anneal each, one threadgroup per anneal.
pub const MAX_READS: usize = 512;

const TWISTED_DIMER: &[FamilyClaim] = &[FamilyClaim {
    revisions: &[TWISTED_DIMER_V1],
    only_params: &[],
}];

/// How often a job that waits for the other engine to leave the GPU checks
/// whether the session has closed.
const DRAIN_POLL: Duration = Duration::from_millis(10);

/// The cluster anneal boundary, so the session tests can run without a GPU.
#[doc(hidden)]
pub trait ClusterBackend: Send + Sync + 'static {
    fn hardware_id(&self) -> String {
        std::any::type_name::<Self>().into()
    }

    /// Anneal `params.anneals` copies of `prepared`, as
    /// [`ClusterDevice::anneal_reporting`] does: pass the GPU microseconds of
    /// each command buffer to `busy_us`, and check a long anneal at the
    /// checkpoints of `watch`.
    ///
    /// # Errors
    /// Refusals, cancellation, and device failures.
    fn anneal(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
        stop: &dyn Fn() -> bool,
        busy_us: &dyn Fn(u64),
        watch: Option<&Watch<'_>>,
    ) -> Result<Vec<Vec<i8>>, ClusterDeviceError>;
}

impl ClusterBackend for ClusterDevice {
    fn hardware_id(&self) -> String {
        Self::hardware_id(self)
    }

    fn anneal(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
        stop: &dyn Fn() -> bool,
        busy_us: &dyn Fn(u64),
        watch: Option<&Watch<'_>>,
    ) -> Result<Vec<Vec<i8>>, ClusterDeviceError> {
        self.anneal_reporting(prepared, params, stop, busy_us, watch)
    }
}

/// The utilization governor as the cluster job sees it.
#[doc(hidden)]
pub trait ClusterGovernor {
    /// Whether the load of other processes asks the cluster job to stop.
    /// Its own load never does, as with the CUDA governor.
    fn yields_to_others(&self) -> bool;

    /// Count `us` GPU microseconds of a cluster command buffer as the
    /// miner's own load.
    fn record_gpu_busy_us(&self, us: u64);

    /// Make the governor ready. The error says why there is none: the job
    /// then runs with no governor yield.
    ///
    /// # Errors
    /// The reason the governor is not available.
    fn open_governor(&self) -> Result<(), String> {
        Ok(())
    }
}

/// The Metal SA engine of `quip-metal-otsuka`: the sampler of
/// `quip-metal-sa`, and its IOKit governor for the cluster job.
pub struct MetalSa(CombinedSampler);

impl ClusterGovernor for MetalSa {
    // Both read a governor that `open_governor` already reported on, so a
    // missing governor is quiet here: no yield and no accounting.
    fn yields_to_others(&self) -> bool {
        self.0
            .governor()
            .is_ok_and(crate::iokit_gov::UtilGovernor::should_yield_to_others)
    }

    fn record_gpu_busy_us(&self, us: u64) {
        if let Ok(governor) = self.0.governor() {
            governor.record_gpu_busy_us(us);
        }
    }

    fn open_governor(&self) -> Result<(), String> {
        self.0.governor().map(|_| ()).map_err(|e| e.to_string())
    }
}

impl Sampler for MetalSa {
    fn beta_ladder(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Option<quip_solver_core::BetaLadder> {
        self.0.beta_ladder(graph, params)
    }

    fn sample(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        self.0.sample(graph, params)
    }

    fn sample_stream(
        &self,
        jobs: Receiver<StreamJob>,
        out: Sender<StreamResult>,
        cancel: CancelToken,
    ) {
        self.0.sample_stream(jobs, out, cancel);
    }

    fn stream_width(&self) -> usize {
        self.0.stream_width()
    }

    fn declared_stream_width() -> u32 {
        u32::try_from(crate::combined::stream_width(Kernel::Sa)).unwrap_or(u32::MAX)
    }

    fn utilization(&self) -> f64 {
        self.0.utilization()
    }

    fn should_throttle(&self) -> bool {
        self.0.should_throttle()
    }

    fn max_reads(&self) -> u32 {
        self.0.max_reads()
    }

    fn apply_config(&self, backend_toml: &str) {
        self.0.apply_config(backend_toml);
    }
}

/// Whose turn the GPU is: SA jobs or cluster jobs, never both. The stream
/// dispatcher and the lease workers share it.
#[derive(Default)]
struct GpuTurn {
    state: Mutex<Turn>,
    changed: Condvar,
}

#[derive(Default)]
struct Turn {
    /// SA jobs forwarded to the SA stream that have not answered.
    sa: usize,
    /// SA jobs that wait for the cluster jobs to end. No cluster job starts
    /// while one waits.
    sa_waiting: usize,
    /// Cluster jobs that run.
    family: usize,
}

impl GpuTurn {
    fn lock(&self) -> MutexGuard<'_, Turn> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn wait<'a>(&self, turn: MutexGuard<'a, Turn>) -> MutexGuard<'a, Turn> {
        self.changed
            .wait_timeout(turn, DRAIN_POLL)
            .unwrap_or_else(|poison| poison.into_inner())
            .0
    }

    /// Count a cluster job once no SA job runs or waits. False when
    /// `abandon` returns true first.
    fn begin_family(&self, abandon: &dyn Fn() -> bool) -> bool {
        let mut turn = self.lock();
        while turn.sa > 0 || turn.sa_waiting > 0 {
            if abandon() {
                return false;
            }
            turn = self.wait(turn);
        }
        turn.family += 1;
        true
    }

    fn end_family(&self) {
        let mut turn = self.lock();
        turn.family = turn.family.saturating_sub(1);
        if turn.family == 0 {
            self.changed.notify_all();
        }
    }

    /// Count an SA job once no cluster job runs. False when `abandon`
    /// returns true first.
    fn begin_sa(&self, abandon: &dyn Fn() -> bool) -> bool {
        let mut turn = self.lock();
        turn.sa_waiting += 1;
        while turn.family > 0 {
            if abandon() {
                turn.sa_waiting -= 1;
                self.changed.notify_all();
                return false;
            }
            turn = self.wait(turn);
        }
        turn.sa_waiting -= 1;
        turn.sa += 1;
        true
    }

    fn end_sa(&self) {
        let mut turn = self.lock();
        turn.sa = turn.sa.saturating_sub(1);
        if turn.sa == 0 {
            self.changed.notify_all();
        }
    }
}

/// A cluster job's turn on the GPU, ended on drop.
struct FamilyTurn<'a>(&'a GpuTurn);

impl Drop for FamilyTurn<'_> {
    fn drop(&mut self) {
        self.0.end_family();
    }
}

/// Where the family pipeline spends its time, summed over the dispatcher
/// and the workers since the last report.
#[derive(Default)]
struct PipelineStats {
    /// Family jobs answered.
    salts: AtomicU64,
    /// The dispatcher waited for the session to send a job.
    feed_wait_ns: AtomicU64,
    /// The dispatcher waited for a free worker.
    hand_wait_ns: AtomicU64,
    /// Workers waited for a job.
    idle_ns: AtomicU64,
    /// Lease workers generated instances.
    generate_ns: AtomicU64,
    /// Lease workers scored instances on their structure.
    structure_ns: AtomicU64,
    /// Lease salts that the structural pre-screen stopped.
    structure_out: AtomicU64,
    /// Running weight, mean and variance of live structural scores.
    structure_moments: Mutex<(f64, f64, f64)>,
    /// The same moments for the first GPU screen stage.
    stage1_moments: Mutex<(f64, f64, f64)>,
    /// Salts that the first GPU screen stage stopped.
    stage1_out: AtomicU64,
    /// Workers prepared device arrays.
    prepare_ns: AtomicU64,
    /// Workers waited for a screen slot during a full anneal.
    slot_ns: AtomicU64,
    /// Anneals of each screen stage, and their wall time.
    stage_runs: [AtomicU64; SCREEN_STAGES],
    stage_ns: [AtomicU64; SCREEN_STAGES],
    /// Workers scored reads on the original model.
    score_ns: AtomicU64,
    /// Workers waited for the session to take a result.
    reply_wait_ns: AtomicU64,
    /// When the last report was logged.
    reported: Mutex<Option<Instant>>,
}

/// How often the dispatcher logs the [`PipelineStats`].
const PIPELINE_REPORT: Duration = Duration::from_secs(30);

fn add_ns(counter: &AtomicU64, since: Instant) {
    let ns = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
    counter.fetch_add(ns, Ordering::Relaxed);
}

/// Structural z cut. A live salt above it skips the GPU stages. Lower scores
/// are better. The cut at -1.5 kept about 7 percent of random salts and 69
/// percent of winners. Without it every salt reached a GPU stage, the screen
/// slots saturated, and the screen rate fell from about 300 to 5 to 13 salts
/// per second. `QUIP_STRUCTURE_Z` overrides it.
const STRUCTURE_Z: f64 = -1.5;
/// Salts seen before the cut applies, and the averaging window.
const STRUCTURE_WARMUP: f64 = 256.0;
const STRUCTURE_WINDOW: f64 = 4096.0;

/// Update the running moments with `score` and return its z against the
/// moments before the update, or `None` during warm-up.
fn structure_z(moments: &mut (f64, f64, f64), score: f64) -> Option<f64> {
    let (n, mean, variance) = *moments;
    let z = (n >= STRUCTURE_WARMUP && variance > 0.0).then(|| (score - mean) / variance.sqrt());
    let weight = (n + 1.0).min(STRUCTURE_WINDOW);
    let rate = 1.0 / weight;
    let delta = score - mean;
    *moments = (
        weight,
        mean + rate * delta,
        (1.0 - rate) * (variance + rate * delta * delta),
    );
    z
}

/// Running z cut for the 64-sweep screen. Calibration dropped this stage
/// because it adds little information after the structural score, but at
/// about 6 ms it filters salts before the 1,024-sweep stage, which costs about
/// 72 ms. Four reads at 64 sweeps separated winners from random salts in 91
/// percent of pairs. -1.28 keeps about 10 percent. `QUIP_STAGE1_Z` overrides
/// it, and `QUIP_STAGE1=off` restores the calibrated choice.
const STAGE1_Z: f64 = -1.28;

pub(super) fn stage1_forced() -> bool {
    std::env::var("QUIP_STAGE1").as_deref() != Ok("off")
}

impl PipelineStats {
    /// True when the first GPU stage score passes its live z cut.
    fn stage1_pass(&self, score: f64) -> bool {
        let cut = std::env::var("QUIP_STAGE1_Z")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(STAGE1_Z);
        let z = structure_z(
            &mut self
                .stage1_moments
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
            score,
        );
        let pass = z.is_none_or(|z| z <= cut);
        if !pass {
            self.stage1_out.fetch_add(1, Ordering::Relaxed);
        }
        pass
    }

    /// True when the structural score passes the live z cut. When the screen
    /// slots are `busy`, only a salt at or below [`STRUCTURE_WAIT_Z`] passes.
    fn structure_pass(&self, score: f64, busy: bool) -> bool {
        let env = |name: &str, default: f64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        let cut = if busy {
            env("QUIP_STRUCTURE_WAIT_Z", STRUCTURE_WAIT_Z)
        } else {
            env("QUIP_STRUCTURE_Z", STRUCTURE_Z)
        };
        let z = structure_z(
            &mut self
                .structure_moments
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
            score,
        );
        let pass = z.is_none_or(|z| z <= cut);
        if !pass {
            self.structure_out.fetch_add(1, Ordering::Relaxed);
        }
        pass
    }

    /// Log a report when [`PIPELINE_REPORT`] has passed since the last one.
    /// `workers` threads share the worker counters.
    fn report_if_due(&self, workers: usize) {
        let Ok(mut reported) = self.reported.try_lock() else {
            return;
        };
        let now = Instant::now();
        let elapsed = now.duration_since(*reported.get_or_insert(now));
        if elapsed >= PIPELINE_REPORT {
            *reported = Some(now);
            self.report(elapsed, workers);
        }
    }

    /// Log the rates since the last report over `elapsed`, and start over.
    fn report(&self, elapsed: Duration, workers: usize) {
        let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed);
        let salts = take(&self.salts);
        let seconds = elapsed.as_secs_f64();
        #[expect(clippy::cast_precision_loss, reason = "counts and nanoseconds fit f64")]
        let share = |ns: u64, threads: usize| 100.0 * ns as f64 / (1e9 * seconds * threads as f64);
        #[expect(clippy::cast_precision_loss, reason = "counts and nanoseconds fit f64")]
        let per_salt_ms = |ns: u64| 1e-6 * ns as f64 / salts.max(1) as f64;
        let stage_runs: Vec<u64> = self.stage_runs.iter().map(take).collect();
        let stage_ms: Vec<f64> = self
            .stage_ns
            .iter()
            .zip(&stage_runs)
            .map(|(ns, &runs)| {
                #[expect(clippy::cast_precision_loss, reason = "counts and nanoseconds fit f64")]
                let ms = 1e-6 * take(ns) as f64 / runs.max(1) as f64;
                ms
            })
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "a salt count fits f64")]
        let rate = salts as f64 / seconds;
        tracing::info!(
            salts_per_s = format_args!("{rate:.1}"),
            feed_wait_pct = format_args!("{:.0}", share(take(&self.feed_wait_ns), 1)),
            hand_wait_pct = format_args!("{:.0}", share(take(&self.hand_wait_ns), 1)),
            worker_idle_pct = format_args!("{:.0}", share(take(&self.idle_ns), workers)),
            reply_wait_pct = format_args!("{:.0}", share(take(&self.reply_wait_ns), workers)),
            slot_wait_pct = format_args!("{:.0}", share(take(&self.slot_ns), workers)),
            generate_ms = format_args!("{:.2}", per_salt_ms(take(&self.generate_ns))),
            structure_ms = format_args!("{:.2}", per_salt_ms(take(&self.structure_ns))),
            structure_out = take(&self.structure_out),
            stage1_out = take(&self.stage1_out),
            prepare_ms = format_args!("{:.2}", per_salt_ms(take(&self.prepare_ns))),
            score_ms = format_args!("{:.2}", per_salt_ms(take(&self.score_ns))),
            ?stage_runs,
            stage_ms = format_args!("{stage_ms:.1?}"),
            "Otsuka family pipeline"
        );
    }
}

/// Family jobs on a pool of workers beside one persistent Metal SA stream,
/// never at the same time as an SA job.
pub struct OtsukaSampler<D = ClusterDevice, S = MetalSa> {
    cluster: D,
    sa: S,
    limits: DeviceLimits,
    /// Held by each direct call and each full cluster anneal, so two of
    /// them never share the GPU. Screens run beside them.
    exclusive: Mutex<()>,
    /// Picks the screened salt that gets the full anneal.
    deep_line: DeepLine,
    /// Screen anneals on the GPU, capped while a full anneal runs.
    screens: ScreenSlots,
    turn: GpuTurn,
    /// Lease salts that run at once, over every lease.
    lease_jobs: Slots,
    lease_turn: LeaseTurn,
    stats: PipelineStats,
    learning: Mutex<StatisticsStore>,
}

impl OtsukaSampler {
    /// Open the cluster kernel on Metal device `device`, and bind the SA
    /// engine of `quip-metal-sa` to the same device. The SA engine opens on
    /// first use, unless `check` opens it now. `stall` sets the SA stream's
    /// no-completion watchdog.
    ///
    /// # Errors
    /// The cluster device or kernel fails to open, or `check` fails.
    pub fn open(
        device: usize,
        utilization: u32,
        yielding: bool,
        check: bool,
        stall: crate::streaming::StallPolicy,
    ) -> Result<Self, OpenError> {
        let cluster =
            ClusterDevice::open(device).map_err(|e| OpenError(format!("cluster device: {e}")))?;
        let limits = cluster.limits();
        let sa = CombinedSampler::new(Kernel::Sa, device, utilization, yielding).with_stall(stall);
        if check {
            sa.check()?;
        }
        let learning = StatisticsStore::load().map_err(OpenError)?;
        let shape = super::calibrate::live_params().map_err(OpenError)?;
        for (key, saved) in &learning.entries {
            if key.hardware != cluster.hardware_id() {
                continue;
            }
            let expected = statistics_key(&key.params, key.topology, &shape, cluster.hardware_id());
            if key != &expected {
                continue;
            }
            let text = lock_stats(saved).proof_replay.clone().ok_or_else(|| {
                OpenError("saved calibration has no winner replay for the startup proof".into())
            })?;
            let replay = super::calibrate::Replay::parse(&text).map_err(OpenError)?;
            if replay.params != key.params || replay.topology.order_digest() != &key.topology {
                return Err(OpenError(
                    "saved job-shape proof belongs to another problem".into(),
                ));
            }
            let build = super::learn::binary_digest();
            let proved = lock_stats(saved)
                .shape
                .as_ref()
                .is_some_and(|shape| build.is_some() && shape.binary == build);
            if proved {
                tracing::info!("job-shape proof reused: same binary, shape and hardware");
                continue;
            }
            let proof = super::calibrate::prove_shape(&cluster, &replay).map_err(OpenError)?;
            lock_stats(saved).shape = Some(proof);
            if let Err(error) = learning.save() {
                tracing::warn!(%error, "job-shape proof not saved");
            }
        }
        let sampler = Self::with_backends(cluster, MetalSa(sa), limits);
        *sampler.learning.lock().unwrap_or_else(|p| p.into_inner()) = learning;
        Ok(sampler)
    }
}

impl<D: ClusterBackend, S: Sampler + ClusterGovernor> OtsukaSampler<D, S> {
    /// Inject a cluster backend and an SA engine.
    #[doc(hidden)]
    #[must_use]
    pub fn with_backends(cluster: D, sa: S, limits: DeviceLimits) -> Self {
        Self {
            cluster,
            sa,
            limits,
            exclusive: Mutex::new(()),
            deep_line: DeepLine::new(),
            screens: ScreenSlots::default(),
            turn: GpuTurn::default(),
            lease_jobs: Slots::new(lease_jobs()),
            lease_turn: LeaseTurn::default(),
            stats: PipelineStats::default(),
            learning: Mutex::new(StatisticsStore::default()),
        }
    }

    fn exclusive(&self) -> MutexGuard<'_, ()> {
        self.exclusive
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// [`Self::exclusive`] for a cluster job: stop waiting when `stopped`
    /// returns true, so a stopped lease does not wait out another job's
    /// full anneal.
    fn exclusive_until(
        &self,
        stopped: &dyn Fn() -> bool,
    ) -> Result<MutexGuard<'_, ()>, ClusterDeviceError> {
        loop {
            match self.exclusive.try_lock() {
                Ok(guard) => return Ok(guard),
                Err(std::sync::TryLockError::Poisoned(poison)) => return Ok(poison.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    checkpoint(stopped)?;
                    std::thread::sleep(SLOT_POLL);
                }
            }
        }
    }

    /// Anneal one read per anneal on the job's beta ladder
    /// ([`cluster_params`]), then score every read on the original model.
    fn reads(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        prepared: &PreparedGraph,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        let cluster = cluster_params(params).map_err(|reason| {
            tracing::warn!(reason, "cluster job parameters refused");
            SampleError::Capacity
        })?;
        let score = |expected, spins| Self::scored(graph, expected, spins, cancelled);
        self.screened(
            &cluster,
            prepared,
            &score,
            SolveContext {
                stats: None,
                target: &|| None,
                cancelled,
                report: &|_| {},
                offset: 0,
            },
            [None; 4],
        )
        .map(Screened::into_reads)
    }

    /// All available stage scores enter the same predictor. A paused solve
    /// releases both GPU guards, waits in the queue, then restores its snapshot.
    fn screened(
        &self,
        cluster: &ClusterParams,
        prepared: &PreparedGraph,
        score: &dyn Fn(usize, Vec<Vec<i8>>) -> Result<Vec<SamplerResult>, SampleError>,
        context: SolveContext<'_>,
        mut scores: Scores,
    ) -> Result<Screened, SampleError> {
        if let Err(error) = self.sa.open_governor() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(%error, "cluster jobs run with no governor yield"));
        }
        let stopped = || (context.cancelled)() || self.sa.yields_to_others();
        let busy_us = |us| self.sa.record_gpu_busy_us(us);
        checkpoint(&stopped).map_err(sample_error)?;
        let predictor = context.stats.map(|s| lock_stats(s).predictor.clone());
        let mut reads = Vec::new();
        if let Some(predictor) = &predictor {
            for (stage, screen) in screen_stages().iter().enumerate() {
                if cluster.ladder.is_some() || cluster.sweeps <= screen.sweeps {
                    break;
                }
                let feature = stage + 1;
                let action = if stage == 0 && stage1_forced() {
                    StageAction::Run
                } else {
                    predictor.stage_action(scores, feature)
                };
                match action {
                    StageAction::Skip => continue,
                    StageAction::Reject => return Ok(Screened::Out(reads)),
                    StageAction::Run => {}
                }
                let screen_reads = screen_reads(screen).min(cluster.anneals);
                let short = ClusterParams {
                    sweeps: screen.sweeps,
                    anneals: screen_reads,
                    seed: cluster.seed ^ SCREEN_SEED_MIX.wrapping_mul(stage as u64 + 1),
                    ..cluster.clone()
                };
                let waited = Instant::now();
                let spins = {
                    let Some(_slot) = self.screens.enter(&stopped) else {
                        // Enough salts already wait; this worker returns to generation.
                        return Ok(Screened::Out(reads));
                    };
                    add_ns(&self.stats.slot_ns, waited);
                    let started = Instant::now();
                    let spins = self
                        .cluster
                        .anneal(prepared, &short, &stopped, &busy_us, None);
                    add_ns(&self.stats.stage_ns[stage], started);
                    self.stats.stage_runs[stage].fetch_add(1, Ordering::Relaxed);
                    spins
                }
                .map_err(sample_error)?;
                reads = score(screen_reads, spins)?;
                (context.report)(reads.clone());
                let mut energies: Vec<i64> = reads.iter().map(|r| r.energy_milli).collect();
                energies.sort_unstable();
                let median = energies[energies.len() / 2] as f64;
                scores[feature] = Some(median);
                if stage == 0 && stage1_forced() && !self.stats.stage1_pass(median) {
                    return Ok(Screened::Out(reads));
                }
            }
            if predictor.ready()
                && predictor.probability(scores) < predictor.cutoff(Predictor::mask(scores))
            {
                return Ok(Screened::Out(reads));
            }
        }
        let probability = predictor.as_ref().map_or(0.5, |p| p.probability(scores));
        let selected = audit(cluster.seed);
        let resume = Mutex::new(None);
        let checkpoint_best = Mutex::new([None; GATES.len()]);
        let incumbent = Mutex::new(reads);
        let failed = Mutex::new(None);
        let progress = Mutex::new(0_usize);
        let mut active_seconds = 0.0;
        let mut resumed = false;
        loop {
            let remaining = || {
                let sweeps = *progress.lock().unwrap_or_else(|p| p.into_inner());
                let seconds = context
                    .stats
                    .map_or(1.0, |s| lock_stats(s).seconds.max(0.001));
                seconds * (1.0 - sweeps as f64 / cluster.sweeps as f64).max(0.001)
            };
            let candidate = || {
                let remaining = remaining();
                let chance = context.stats.map_or(probability, |s| {
                    let mut stats = lock_stats(s);
                    (context.target)().map_or(probability, |target| {
                        stats.easing.observe(self.deep_line.age(), target);
                        stats
                            .finish_chance(probability, stats.easing.forecast(target, remaining))
                            .unwrap_or(probability)
                    })
                });
                Candidate {
                    score: probability,
                    chance,
                    remaining,
                }
            };
            let rounds = || {
                context
                    .stats
                    .map_or_else(Default::default, |s| lock_stats(s).rounds.clone())
            };
            let tick =
                || (context.report)(incumbent.lock().unwrap_or_else(|p| p.into_inner()).clone());
            let turn = if context.stats.is_some() {
                let Some(turn) = self
                    .deep_line
                    .wait(&candidate, &rounds, &stopped, &tick, resumed)
                else {
                    return Ok(Screened::Out(
                        incumbent.into_inner().unwrap_or_else(|p| p.into_inner()),
                    ));
                };
                Some(turn)
            } else {
                None
            };
            let gpu = self.exclusive_until(&stopped).map_err(sample_error)?;
            let deep = self.screens.deep();
            let gated = AtomicBool::new(false);
            let check = |index: usize, energy: i64| {
                let best = energy.saturating_add(context.offset);
                checkpoint_best.lock().unwrap_or_else(|p| p.into_inner())[index] = Some(best);
                let mut hopeless = false;
                if let (Some(shared), Some(target)) = (context.stats, (context.target)()) {
                    let remaining = remaining();
                    let mut stats = lock_stats(shared);
                    stats.easing.observe(self.deep_line.age(), target);
                    if let Some(turn) = &turn {
                        let chance = stats.gates[index]
                            .chance(best as f64, stats.easing.forecast(target, remaining))
                            .unwrap_or(probability);
                        turn.progress(chance, remaining);
                    }
                    hopeless = !selected && stats.hopeless(index, best, target, remaining);
                }
                if hopeless {
                    gated.store(true, Ordering::Relaxed);
                }
                hopeless
            };
            let report = |done: usize, _total: usize, spins: &[Vec<i8>]| {
                *progress.lock().unwrap_or_else(|p| p.into_inner()) = done;
                match score(cluster.anneals, spins.to_vec()) {
                    Ok(reads) => {
                        (context.report)(reads.clone());
                        *incumbent.lock().unwrap_or_else(|p| p.into_inner()) = reads;
                    }
                    Err(error) => {
                        *failed.lock().unwrap_or_else(|p| p.into_inner()) = Some(error);
                    }
                }
            };
            let pause = || turn.as_ref().is_some_and(|t| t.preempted());
            let watch = Watch {
                fracs: &GATES,
                stop: &check,
                report: Some(&report),
                pause: Some(&pause),
                resume: Some(&resume),
            };
            let deep_stopped =
                || stopped() || failed.lock().unwrap_or_else(|p| p.into_inner()).is_some();
            let started = Instant::now();
            let result =
                self.cluster
                    .anneal(prepared, cluster, &deep_stopped, &busy_us, Some(&watch));
            active_seconds += started.elapsed().as_secs_f64();
            drop(deep);
            drop(gpu);
            drop(turn);
            if let Some(error) = failed.lock().unwrap_or_else(|p| p.into_inner()).take() {
                return Err(error);
            }
            let spins = result.map_err(sample_error)?;
            let reads = score(cluster.anneals, spins)?;
            (context.report)(reads.clone());
            if resume.lock().unwrap_or_else(|p| p.into_inner()).is_some() {
                *incumbent.lock().unwrap_or_else(|p| p.into_inner()) = reads;
                resumed = true;
                continue;
            }
            let best = reads
                .iter()
                .map(|r| r.energy_milli)
                .min()
                .unwrap_or(i64::MAX);
            if !gated.load(Ordering::Relaxed) {
                if let Some(stats) = context.stats {
                    lock_stats(stats).completed(
                        probability,
                        *checkpoint_best.lock().unwrap_or_else(|p| p.into_inner()),
                        best,
                        active_seconds,
                        cluster.seed,
                        selected,
                    );
                }
            }
            self.save_stats();
            tracing::info!(
                best,
                probability,
                // Structural and screen-stage scores, to measure which predicts `best`.
                scores = ?scores,
                selected,
                resumed,
                gated = gated.load(Ordering::Relaxed),
                active_seconds,
                "long anneal finished"
            );
            return Ok(Screened::Full(reads));
        }
    }

    fn save_stats(&self) {
        if let Err(error) = self
            .learning
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .save()
        {
            tracing::warn!(%error, "mining statistics not saved");
        }
    }

    /// Check the anneal output and score every read on the original model.
    fn scored(
        graph: &IsingGraph,
        expected: usize,
        spins: Vec<Vec<i8>>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        if spins.len() != expected
            || spins
                .iter()
                .any(|s| s.len() != graph.h.len() || s.iter().any(|v| ![-1, 1].contains(v)))
        {
            return Err(SampleError::DeviceFault(
                "incomplete or invalid cluster output".into(),
            ));
        }
        let mut reads = Vec::with_capacity(spins.len());
        for spins in spins {
            checkpoint(cancelled).map_err(sample_error)?;
            reads.push(SamplerResult {
                energy_milli: energy_milli(&spins, &graph.h, &graph.j, &graph.edges),
                spins,
            });
        }
        Ok(reads)
    }

    fn prepared(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        family: &FamilyContext,
    ) -> Result<PreparedGraph, SampleError> {
        if family.instance().h().len() != graph.h.len()
            || family.instance().edges().len() != graph.edges.len()
        {
            return Err(SampleError::Capacity);
        }
        PreparedGraph::from_family(family, OTSUKA_WEIGHTS, &self.limits, params.num_reads).map_err(
            |e| {
                tracing::warn!(error = %e, "cluster admission refused");
                SampleError::Capacity
            },
        )
    }

    fn family_reads(
        &self,
        job: &StreamJob,
        family: &FamilyContext,
        cancel: &CancelToken,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        let started = Instant::now();
        let prepared = self.prepared(&job.graph, &job.params, family)?;
        add_ns(&self.stats.prepare_ns, started);
        self.reads(&job.graph, &job.params, &prepared, &|| {
            cancel.is_cancelled(job.watermark)
        })
    }

    /// Work a twisted-ice-dimer lease: generate, prepare, and screen each
    /// salt on a pool of threads, and report each to `report`.
    fn family_lease(
        &self,
        lease: &Lease,
        family: &FamilyLease,
        params: &SampleParams,
        report: &LeaseReport<'_>,
    ) -> Result<(), SampleError> {
        let out = report.out;
        let cluster = cluster_params(params).map_err(|reason| {
            tracing::warn!(reason, "cluster lease parameters refused");
            SampleError::Capacity
        })?;
        let key = statistics_key(
            family.params(),
            *family.topology().order_digest(),
            &cluster,
            self.cluster.hardware_id(),
        );
        let learning = self
            .learning
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .select(key);
        let long = cluster.sweeps >= 262_144;
        if long
            && self
                .learning
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .require_shape
            && lock_stats(&learning).shape.is_none()
        {
            tracing::error!(
                reads = cluster.anneals,
                sweeps = cluster.sweeps,
                "job shape has no matching calibration proof"
            );
            return Err(SampleError::Capacity);
        }
        let next = AtomicU64::new(0);
        let failure: Mutex<Option<SampleError>> = Mutex::new(None);
        let failed = || {
            failure
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .is_some()
        };
        let stopped = || out.is_stopped() || failed();
        let Some(turn) = self.lease_turn.take(&|| out.is_stopped()) else {
            return Ok(());
        };
        let jobs = lease_jobs();
        let threads = u64::try_from(jobs).map_or(1, |jobs| jobs.min(lease.salt_count()));
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let Some(_slot) = self.lease_jobs.take(&stopped) else {
                        turn.release();
                        break;
                    };
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= lease.salt_count() || stopped() {
                        // Every salt is taken: the next lease starts while
                        // the last salts of this one run.
                        turn.release();
                        break;
                    }
                    if let Err(error) =
                        self.lease_salt(lease, family, &cluster, index, report, &learning)
                    {
                        failure
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner())
                            .get_or_insert(error);
                        turn.release();
                        break;
                    }
                    self.stats.salts.fetch_add(1, Ordering::Relaxed);
                    self.stats.report_if_due(jobs);
                });
            }
        });
        if out.is_stopped() && report.completed() < lease.salt_count() {
            if let Some(seconds) = self.deep_line.end_round(report.epoch) {
                let mut stats = lock_stats(&learning);
                stats.rounds.add(seconds);
                stats.easing.reset_round();
            }
            self.save_stats();
        }
        failure
            .into_inner()
            .unwrap_or_else(|poison| poison.into_inner())
            .map_or(Ok(()), Err)
    }

    /// Generate and run salt `index` of a family lease, and report it.
    fn lease_salt(
        &self,
        lease: &Lease,
        family: &FamilyLease,
        cluster: &ClusterParams,
        index: u64,
        report: &LeaseReport<'_>,
        learning: &SharedStatistics,
    ) -> Result<(), SampleError> {
        let out = report.out;
        let started = Instant::now();
        let generated = family.generate(lease.nonce(index));
        add_ns(&self.stats.generate_ns, started);
        let instance = match generated {
            Ok(instance) => instance,
            Err(fault) => {
                if let SaltFault::Defect(defect) = fault {
                    tracing::error!(
                        ?defect,
                        salt_index = index,
                        "family construction broke its contract; skipping the salt"
                    );
                }
                // A stopped lease refuses the report, and the pool sees the stop.
                report.skip(index);
                return Ok(());
            }
        };
        let mut scores = [None; 4];
        let predictor = lock_stats(learning).predictor.clone();
        if prescreen_enabled() && predictor.useful(0, 0) {
            let started = Instant::now();
            let structure = Structure::of(Model {
                h_milli: instance.h(),
                edges: instance.edges(),
                j_milli: instance.j(),
            });
            let structural = structure.score(&DEFAULT_WEIGHTS);
            scores[0] = Some(structural);
            add_ns(&self.stats.structure_ns, started);
            if !self.stats.structure_pass(structural, self.screens.busy()) {
                report.salt(index, Vec::new(), false);
                return Ok(());
            }
        }
        let started = Instant::now();
        let prepared = PreparedGraph::from_lease(
            &instance,
            family.contract(),
            OTSUKA_WEIGHTS,
            &self.limits,
            cluster.anneals,
        )
        .map_err(|e| {
            tracing::warn!(error = %e, "cluster admission refused");
            SampleError::Capacity
        })?;
        add_ns(&self.stats.prepare_ns, started);
        let offset = instance.offset_milli();
        let score = |expected: usize, spins: Vec<Vec<i8>>| {
            if spins.len() != expected {
                return Err(SampleError::DeviceFault("incomplete cluster output".into()));
            }
            spins
                .into_iter()
                .map(|spins| {
                    let energy = prepared
                        .energy(&spins)
                        .map_err(|e| SampleError::DeviceFault(e.to_string()))?;
                    Ok(SamplerResult {
                        energy_milli: energy + offset,
                        spins,
                    })
                })
                .collect()
        };
        let cluster = ClusterParams {
            seed: fresh_seed(),
            ..cluster.clone()
        };
        let cancelled = || out.is_stopped();
        let screened = loop {
            if !self.turn.begin_family(&cancelled) {
                return Ok(());
            }
            let turn = FamilyTurn(&self.turn);
            let target = || out.target_energy_milli();
            let early = |reads| report.checkpoint(index, reads);
            let screened = self.screened(
                &cluster,
                &prepared,
                &score,
                SolveContext {
                    stats: (cluster.sweeps > 64).then_some(learning),
                    target: &target,
                    cancelled: &cancelled,
                    report: &early,
                    offset,
                },
                scores,
            );
            drop(turn);
            match screened {
                // The governor yielded the GPU to another process.
                Err(SampleError::DeviceBusy) if !cancelled() => std::thread::sleep(YIELD_POLL),
                Err(SampleError::DeviceBusy) => return Ok(()),
                other => break other?,
            }
        };
        match screened {
            Screened::Out(reads) => report.salt(index, reads, false),
            Screened::Full(reads) => report.salt(index, reads, true),
        }
        Ok(())
    }

    /// Work a lease of plain draws on the SA engine, one salt at a time.
    fn plain_lease(
        &self,
        lease: &Lease,
        topology: &TopologyView,
        params: &SampleParams,
        report: &LeaseReport<'_>,
    ) -> Result<(), SampleError> {
        let out = report.out;
        let edges: Arc<[(usize, usize)]> = topology.edges.as_slice().into();
        let cancelled = || out.is_stopped();
        let Some(_turn) = self.lease_turn.take(&cancelled) else {
            return Ok(());
        };
        for index in 0..lease.salt_count() {
            let (h, j) = topology
                .draw(lease.nonce(index))
                .map_err(|e| SampleError::DeviceFault(format!("lease draw: {e}")))?;
            let unit = |milli: &[i32]| milli.iter().map(|&v| f64::from(v) / 1000.0).collect();
            let graph = IsingGraph {
                h: unit(&h),
                j: unit(&j),
                edges: Arc::clone(&edges),
            };
            let params = SampleParams {
                seed: fresh_seed(),
                ..params.clone()
            };
            let reads = loop {
                if !self.turn.begin_sa(&cancelled) {
                    return Ok(());
                }
                let reads = self.sample(&graph, &params);
                self.turn.end_sa();
                match reads {
                    Err(SampleError::DeviceBusy) if !cancelled() => std::thread::sleep(YIELD_POLL),
                    Err(SampleError::DeviceBusy) => return Ok(()),
                    other => break other?,
                }
            };
            let reads = reads
                .into_iter()
                .map(|read| SamplerResult {
                    energy_milli: energy_from_milli(&read.spins, &h, &j, &topology.edges),
                    spins: read.spins,
                })
                .collect();
            report.salt(index, reads, true);
            if cancelled() {
                break;
            }
        }
        Ok(())
    }

    fn finish(
        job: &StreamJob,
        cancel: &CancelToken,
        run: impl FnOnce() -> Result<Vec<SamplerResult>, SampleError>,
    ) -> StreamResult {
        let start = Instant::now();
        let result = if cancel.is_cancelled(job.watermark) {
            Ok(Vec::new())
        } else {
            run()
        };
        let fatal = result.as_ref().is_err_and(SampleError::is_fatal);
        let outcome = if cancel.is_cancelled(job.watermark) && !fatal {
            StreamOutcome::Cancelled
        } else {
            StreamOutcome::Completed(result)
        };
        StreamResult {
            job_id: job.job_id.clone(),
            outcome,
            device_access_time_us: u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX),
        }
    }

    /// Run the production result and cancellation path on a prepared fixture.
    #[doc(hidden)]
    #[must_use]
    pub fn sample_prepared_for_test(
        &self,
        job: &StreamJob,
        prepared: &PreparedGraph,
        cancel: &CancelToken,
    ) -> StreamResult {
        Self::finish(job, cancel, || {
            self.reads(&job.graph, &job.params, prepared, &|| {
                cancel.is_cancelled(job.watermark)
            })
        })
    }
}

/// The reads of a cluster job.
enum Screened {
    /// A screen stopped the job, or the full anneal had no free place: the
    /// reads of its last screen anneal.
    Out(Vec<SamplerResult>),
    /// The reads of the full anneal.
    Full(Vec<SamplerResult>),
}

impl Screened {
    fn into_reads(self) -> Vec<SamplerResult> {
        match self {
            Self::Out(reads) | Self::Full(reads) => reads,
        }
    }
}

/// A measured screen stage. Pass rules come from calibration.
#[derive(Clone, Copy, Debug)]
pub(super) struct Screen {
    pub sweeps: usize,
    pub reads: usize,
}

type SharedStatistics = Arc<Mutex<Statistics>>;

fn lock_stats(stats: &SharedStatistics) -> MutexGuard<'_, Statistics> {
    stats.lock().unwrap_or_else(|p| p.into_inner())
}

struct SolveContext<'a> {
    stats: Option<&'a SharedStatistics>,
    target: &'a dyn Fn() -> Option<i64>,
    cancelled: &'a dyn Fn() -> bool,
    report: &'a dyn Fn(Vec<SamplerResult>),
    offset: i64,
}

/// Screen anneals that may share the GPU with a full anneal. Unlimited
/// screens stretched a 1,048,576-sweep anneal from about 5 to 8.5 minutes,
/// longer than the median round. Two screens held the screen rate to 16
/// salts per second during a full anneal, against about 46 per second that
/// the leases deliver. With local leases at 100 salts per second, six
/// screens stretched it to 5.6 to 7.2 minutes, longer than most rounds, so
/// it is back to two. `QUIP_SCREENS_DURING_DEEP` overrides it.
const SCREENS_DURING_DEEP: usize = 2;

/// How often a job that waits for a slot or for the full-anneal lock checks
/// for cancellation.
const SLOT_POLL: Duration = Duration::from_millis(20);

/// Share of a full anneal's elapsed time that screens may hold the GPU.
/// Live, two unbudgeted screens took about 60 GPU-seconds per 30 seconds and
/// stretched a 154-second anneal to 450 to 616 seconds, so few anneals
/// finished in a round. `QUIP_SCREEN_SHARE` overrides it.
const SCREEN_SHARE: f64 = 0.3;

/// Screens that may share the GPU when no full anneal runs. With no limit,
/// 24 workers ran screens at once and a 72 ms stage took 1 to 4 seconds.
const SCREENS_IDLE: usize = 4;

/// Workers that may wait for a screen slot. Live, about 12 of 24 workers
/// waited, and generation fell to about 100 salts per second. A salt that
/// finds this many waiters is dropped. `QUIP_SCREEN_WAITERS` overrides it.
const SCREEN_WAITERS: usize = 4;

/// Structural z at or below which a salt waits for a busy screen slot. A
/// weaker salt that finds the slots busy is dropped so generation does not
/// stall behind the GPU stages. `QUIP_STRUCTURE_WAIT_Z` overrides it.
const STRUCTURE_WAIT_Z: f64 = -2.5;

/// Counts the screen anneals on the GPU, and whether a full anneal runs.
#[derive(Default)]
struct ScreenSlots {
    state: Mutex<SlotState>,
    changed: Condvar,
}

fn slot_limits() -> (usize, f64) {
    let cap = std::env::var("QUIP_SCREENS_DURING_DEEP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(SCREENS_DURING_DEEP);
    let share = std::env::var("QUIP_SCREEN_SHARE")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|x: &f64| x.is_finite() && *x > 0.0)
        .unwrap_or(SCREEN_SHARE);
    (cap, share)
}

#[derive(Default)]
struct SlotState {
    screens: usize,
    /// Workers that wait for a slot.
    waiting: usize,
    /// Start of the running full anneal.
    deep: Option<Instant>,
    /// Screen time spent while the running full anneal ran.
    busy: Duration,
}

impl SlotState {
    fn over_budget(&self, cap: usize, share: f64) -> bool {
        let Some(since) = self.deep else {
            return self.screens >= SCREENS_IDLE;
        };
        self.screens >= cap || self.busy.as_secs_f64() > share * since.elapsed().as_secs_f64()
    }
}

impl ScreenSlots {
    fn lock(&self) -> MutexGuard<'_, SlotState> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Wait for a screen slot. While a full anneal runs, at most
    /// [`SCREENS_DURING_DEEP`] screens hold one, and screens use at most
    /// [`SCREEN_SHARE`] of the anneal's elapsed time. A cancelled job takes
    /// its slot at once and stops at its first checkpoint.
    fn enter(&self, stopped: &dyn Fn() -> bool) -> Option<ScreenSlot<'_>> {
        let (cap, share) = slot_limits();
        let mut state = self.lock();
        let waiters = std::env::var("QUIP_SCREEN_WAITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(SCREEN_WAITERS);
        if state.over_budget(cap, share) && state.waiting >= waiters && !stopped() {
            return None;
        }
        state.waiting += 1;
        while state.over_budget(cap, share) && !stopped() {
            state = self
                .changed
                .wait_timeout(state, SLOT_POLL)
                .unwrap_or_else(|poison| poison.into_inner())
                .0;
        }
        state.waiting -= 1;
        state.screens += 1;
        Some(ScreenSlot(self, Instant::now()))
    }

    /// True when a new screen would wait for a slot.
    fn busy(&self) -> bool {
        let (cap, share) = slot_limits();
        self.lock().over_budget(cap, share)
    }

    /// Mark a full anneal as running until the guard drops.
    fn deep(&self) -> DeepRun<'_> {
        let mut state = self.lock();
        state.deep = Some(Instant::now());
        state.busy = Duration::ZERO;
        DeepRun(self)
    }
}

struct ScreenSlot<'a>(&'a ScreenSlots, Instant);

impl Drop for ScreenSlot<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.screens -= 1;
        if let Some(since) = state.deep {
            state.busy += self.1.elapsed().min(since.elapsed());
        }
        drop(state);
        self.0.changed.notify_all();
    }
}

struct DeepRun<'a>(&'a ScreenSlots);

impl Drop for DeepRun<'_> {
    fn drop(&mut self) {
        self.0.lock().deep = None;
        self.0.changed.notify_all();
    }
}

/// The stage's read count, or `QUIP_SCREEN_READS` for every stage. Each
/// read is one threadgroup on one GPU core, so fewer reads leave cores for
/// other salts. On the same 64 qblocks, the median of 4 reads separated
/// winners from random salts in 91 percent of pairs at 64 sweeps and 96
/// percent at 1,024, against 92 and 99 percent for 16 reads. A 64-sweep
/// screen of 4 reads holds a quarter of the cores that 16 reads hold for
/// the same 20 to 25 ms.
pub(super) fn screen_reads(screen: &Screen) -> usize {
    std::env::var("QUIP_SCREEN_READS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(screen.reads)
}

/// Checkpoint reads stay live until their salt finishes. Sending a proof counts
/// that salt once, so its later completion must not send a second report.
struct LeaseReport<'a> {
    out: &'a LeaseSink,
    line: &'a DeepLine,
    epoch: u64,
    state: Mutex<ReportState>,
}

#[derive(Default)]
struct ReportState {
    /// The index and best energy of the salt last pushed. A later salt that
    /// beats it is pushed too, so the lease's best energy is always one it
    /// reported.
    sent: Option<(u64, i64)>,
    held: Option<HeldSalt>,
    active: std::collections::BTreeMap<u64, HeldSalt>,
    completed: std::collections::HashSet<u64>,
}

#[derive(Clone)]
struct HeldSalt {
    index: u64,
    reads: Vec<SamplerResult>,
    best: i64,
    full: bool,
}

enum ReportAction {
    Push(HeldSalt, bool),
    Screen(u64, i64),
}

impl ReportState {
    fn retain(&mut self, index: u64, reads: Vec<SamplerResult>, full: bool) {
        if reads.is_empty() || self.completed.contains(&index) {
            return;
        }
        let best = reads
            .iter()
            .map(|r| r.energy_milli)
            .min()
            .unwrap_or(i64::MAX);
        let candidate = HeldSalt {
            index,
            reads,
            best,
            full,
        };
        if self.active.get(&index).is_none_or(|old| best < old.best) {
            self.active.insert(index, candidate);
        } else if full {
            if let Some(old) = self.active.get_mut(&index) {
                old.full = true;
            }
        }
    }

    fn refresh(&mut self, target: Option<i64>) -> Vec<ReportAction> {
        if self.sent.is_some() {
            return vec![];
        }
        let Some(target) = target else {
            return vec![];
        };
        let best = self
            .active
            .values()
            .chain(self.held.iter())
            .filter(|s| s.best < target)
            .min_by_key(|s| s.best)
            .cloned();
        let Some(best) = best else {
            return vec![];
        };
        self.sent = Some((best.index, best.best));
        let sent_index = best.index;
        let mut actions = vec![ReportAction::Push(best, true)];
        if let Some(held) = self.held.take() {
            if held.index != sent_index {
                actions.push(ReportAction::Screen(held.index, held.best));
            }
        }
        actions
    }

    fn finish_salt(
        &mut self,
        index: u64,
        reads: Vec<SamplerResult>,
        full: bool,
        target: Option<i64>,
    ) -> Vec<ReportAction> {
        if self.completed.contains(&index) {
            return vec![];
        }
        self.retain(index, reads, full);
        let mut actions = self.refresh(target);
        self.completed.insert(index);
        let candidate = self.active.remove(&index);
        if self.sent.is_some_and(|(sent, _)| sent == index) {
            return actions;
        }
        let Some(candidate) = candidate else {
            actions.push(ReportAction::Screen(index, i64::MAX));
            return actions;
        };
        if let Some((_, sent_best)) = self.sent {
            if candidate.best < sent_best {
                let qualifying = target.is_some_and(|target| candidate.best < target);
                self.sent = Some((index, candidate.best));
                actions.push(ReportAction::Push(candidate, qualifying));
            } else {
                actions.push(ReportAction::Screen(index, candidate.best));
            }
        } else if self.held.as_ref().is_none_or(|held| {
            candidate.best < held.best
                || (candidate.best == held.best && candidate.full && !held.full)
        }) {
            if let Some(held) = self.held.replace(candidate) {
                actions.push(ReportAction::Screen(held.index, held.best));
            }
        } else {
            actions.push(ReportAction::Screen(index, candidate.best));
        }
        actions
    }
}

impl<'a> LeaseReport<'a> {
    fn new(out: &'a LeaseSink, line: &'a DeepLine) -> Self {
        Self {
            out,
            line,
            epoch: line.begin_lease(),
            state: Mutex::new(ReportState::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ReportState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn deliver(&self, actions: Vec<ReportAction>) {
        for action in actions {
            match action {
                ReportAction::Push(salt, qualifying) => {
                    if self.out.push(salt.index, salt.reads).is_ok() && qualifying {
                        self.line.mark_hit(self.epoch);
                    }
                }
                ReportAction::Screen(index, best) => {
                    let _ = self.out.screen(index, best);
                }
            }
        }
    }

    fn checkpoint(&self, index: u64, reads: Vec<SamplerResult>) {
        let mut state = self.lock();
        state.retain(index, reads, false);
        let actions = state.refresh(self.out.target_energy_milli());
        // Keep the reservation locked through delivery so completion cannot
        // close the lease before its checkpoint proof reaches the sink.
        self.deliver(actions);
    }

    fn salt(&self, index: u64, reads: Vec<SamplerResult>, full: bool) {
        let mut state = self.lock();
        let actions = state.finish_salt(index, reads, full, self.out.target_energy_milli());
        self.deliver(actions);
    }

    fn completed(&self) -> u64 {
        self.lock().completed.len() as u64
    }

    fn skip(&self, index: u64) {
        let mut state = self.lock();
        if state.completed.insert(index) {
            let _ = self.out.skip(index);
        }
    }

    fn finish(&self) {
        let mut state = self.lock();
        if state.sent.is_none() {
            if let Some(held) = state.held.take() {
                let qualifying = self
                    .out
                    .target_energy_milli()
                    .is_some_and(|target| held.best < target);
                state.sent = Some((held.index, held.best));
                self.deliver(vec![ReportAction::Push(held, qualifying)]);
            }
        }
    }
}

/// The order in which leases take their salts: one lease at a time, first
/// come first served. The session grants the coordinator 48 lease credits,
/// and the live coordinator uses them, so many leases are open at once.
/// Without the turn, every open lease ran its own pool of threads and the
/// salts of all leases interleaved: on the live miner (2026-11-16) the load
/// average reached 448 on 16 cores, generation took 9 to 23 ms a salt
/// against 1.1 ms, and no lease ended for minutes.
///
/// A lease holds the turn until its last salt is taken, not until that salt
/// ends, so a full anneal of one lease does not hold back the next lease.
#[derive(Default)]
struct LeaseTurn {
    /// Tickets of the leases that wait or run, the holder first.
    queue: Mutex<(u64, std::collections::VecDeque<u64>)>,
    changed: Condvar,
}

impl LeaseTurn {
    fn lock(&self) -> MutexGuard<'_, (u64, std::collections::VecDeque<u64>)> {
        self.queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Wait for the turn. `None` when `abandon` returns true first.
    fn take(&self, abandon: &dyn Fn() -> bool) -> Option<TurnHeld<'_>> {
        let mut queue = self.lock();
        let ticket = queue.0;
        queue.0 += 1;
        queue.1.push_back(ticket);
        let held = TurnHeld { turn: self, ticket };
        while queue.1.front() != Some(&ticket) {
            if abandon() {
                // Dropping `held` takes the ticket out of the line.
                drop(queue);
                return None;
            }
            queue = self
                .changed
                .wait_timeout(queue, TURN_POLL)
                .unwrap_or_else(|poison| poison.into_inner())
                .0;
        }
        drop(queue);
        Some(held)
    }

    fn leave(&self, ticket: u64) {
        let mut queue = self.lock();
        queue.1.retain(|&waiting| waiting != ticket);
        self.changed.notify_all();
    }
}

/// How often a lease that waits for its turn checks whether it has stopped.
const TURN_POLL: Duration = Duration::from_millis(50);

/// A lease's place in the line, left on drop or by [`TurnHeld::release`].
struct TurnHeld<'a> {
    turn: &'a LeaseTurn,
    ticket: u64,
}

impl TurnHeld<'_> {
    /// Pass the turn to the next lease. Later calls change nothing.
    fn release(&self) {
        self.turn.leave(self.ticket);
    }
}

impl Drop for TurnHeld<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

/// A counting semaphore.
struct Slots {
    free: Mutex<usize>,
    changed: Condvar,
}

impl Slots {
    fn new(free: usize) -> Self {
        Self {
            free: Mutex::new(free),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, usize> {
        self.free
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Wait for a slot. `None` when `abandon` returns true first.
    fn take(&self, abandon: &dyn Fn() -> bool) -> Option<Slot<'_>> {
        let mut free = self.lock();
        while *free == 0 {
            if abandon() {
                return None;
            }
            free = self
                .changed
                .wait_timeout(free, SLOT_POLL)
                .unwrap_or_else(|poison| poison.into_inner())
                .0;
        }
        *free -= 1;
        Some(Slot(self))
    }
}

struct Slot<'a>(&'a Slots);

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        *self.0.lock() += 1;
        self.0.changed.notify_one();
    }
}

/// Lease salts that run at once, over every lease the session works.
/// `QUIP_OTSUKA_LEASE_JOBS` overrides it.
const LEASE_JOBS: usize = 24;

fn lease_jobs() -> usize {
    std::env::var("QUIP_OTSUKA_LEASE_JOBS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(LEASE_JOBS, |n: usize| n.clamp(1, 256))
}

/// How long a lease salt waits before it tries again after the governor
/// yielded the GPU to another process.
const YIELD_POLL: Duration = Duration::from_millis(100);

/// A seed from the entropy of the process, as the session seeds each job.
fn fresh_seed() -> u64 {
    use std::hash::BuildHasher as _;
    std::collections::hash_map::RandomState::new().hash_one(0_u8)
}

/// Family jobs of the session stream that run at once, each on its own
/// thread. Screens share the GPU; full anneals take turns. With 8 workers,
/// the 64-sweep screen ran at about 70 salts per second, short of what the
/// GPU holds. `QUIP_OTSUKA_WORKERS` lowers it.
const OTSUKA_WORKERS: usize = 24;

fn otsuka_workers() -> usize {
    std::env::var("QUIP_OTSUKA_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(OTSUKA_WORKERS, |n: usize| n.clamp(1, OTSUKA_WORKERS))
}

/// The most screen stages.
const SCREEN_STAGES: usize = 3;

const SCREEN_DEFAULT: [Screen; SCREEN_STAGES] = [
    Screen {
        sweeps: 64,
        reads: 4,
    },
    Screen {
        sweeps: 1024,
        reads: 16,
    },
    Screen {
        sweeps: 4096,
        reads: 16,
    },
];

/// The optional override contains sweep counts only. There are no manual z cuts.
pub(super) fn screen_stages() -> Vec<Screen> {
    let Ok(value) = std::env::var("QUIP_SCREEN") else {
        return SCREEN_DEFAULT.to_vec();
    };
    if value == "off" {
        return vec![];
    }
    let counts: Option<Vec<usize>> = value.split(',').map(|v| v.trim().parse().ok()).collect();
    if let Some(counts) =
        counts.filter(|v| !v.is_empty() && v.len() <= SCREEN_STAGES && v.iter().all(|n| *n > 0))
    {
        return counts
            .iter()
            .zip(SCREEN_DEFAULT)
            .map(|(&sweeps, default)| Screen { sweeps, ..default })
            .collect();
    }
    tracing::warn!(
        value,
        "invalid screen sweep counts; using the measured stage definitions"
    );
    SCREEN_DEFAULT.to_vec()
}

pub(super) fn prescreen_enabled() -> bool {
    std::env::var("QUIP_PRESCREEN").as_deref() != Ok("off")
}

pub(super) fn statistics_key(
    params: &[u8],
    topology: [u8; 32],
    cluster: &ClusterParams,
    hardware: String,
) -> StatsKey {
    let mut shape = cluster.clone();
    shape.seed = 0;
    let settings: Vec<_> = [
        "QUIP_POP",
        "QUIP_RESAMPLE",
        "QUIP_RESAMPLE_KEY",
        "QUIP_CROSS",
        "QUIP_SCREEN_READS",
        "QUIP_PRESCREEN",
        "QUIP_OTSUKA_WEAK_SCALE",
    ]
    .iter()
    .map(|name| (*name, std::env::var(name).ok()))
    .collect();
    StatsKey {
        family: TWISTED_DIMER_V1.family_id.into(),
        revision: TWISTED_DIMER_V1.revision,
        params: params.to_vec(),
        topology,
        solver: format!("{OTSUKA_SOLVER_ID}/loop-2"),
        job: format!(
            "{shape:?}|{:?}|{settings:?}|weights={OTSUKA_WEIGHTS:?}",
            screen_stages()
        ),
        hardware,
    }
}

fn stats_path() -> Option<std::path::PathBuf> {
    match std::env::var("QUIP_OTSUKA_STATS") {
        Ok(value) if value == "off" => None,
        Ok(value) => Some(value.into()),
        Err(_) => std::env::current_exe()
            .ok()?
            .parent()
            .map(|p| p.join("otsuka-statistics.json")),
    }
}

#[derive(Default)]
struct StatisticsStore {
    entries: Vec<(StatsKey, SharedStatistics)>,
    path: Option<std::path::PathBuf>,
    require_shape: bool,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct StoredStatistics {
    version: u32,
    entries: Vec<(StatsKey, Statistics)>,
}

impl StatisticsStore {
    fn load() -> Result<Self, String> {
        Self::load_path(stats_path(), false)
    }

    fn load_path(path: Option<std::path::PathBuf>, recalibrating: bool) -> Result<Self, String> {
        let mut store = Self {
            path,
            require_shape: true,
            ..Self::default()
        };
        if let Some(path) = &store.path {
            match std::fs::read_to_string(path) {
                Ok(text) => {
                    let parsed = serde_json::from_str::<StoredStatistics>(&text)
                        .map_err(|e| format!("statistics {}: {e}; run calibration", path.display()))
                        .and_then(|saved| {
                            if saved.version == 2 {
                                Ok(saved)
                            } else {
                                Err("statistics version changed; run calibration".into())
                            }
                        });
                    let saved = match parsed {
                        Ok(saved) => saved,
                        Err(error) if recalibrating => {
                            tracing::info!(%error, "successful calibration replaces obsolete statistics");
                            return Ok(store);
                        }
                        Err(error) => return Err(error),
                    };
                    for (key, stats) in saved.entries {
                        store.entries.push((key, Arc::new(Mutex::new(stats))));
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(format!("statistics {}: {error}", path.display())),
            }
        }
        Ok(store)
    }

    fn select(&mut self, key: StatsKey) -> SharedStatistics {
        self.entries
            .retain(|(old, _)| !old.same_problem(&key) || old.job == key.job);
        if let Some((_, stats)) = self.entries.iter().find(|(old, _)| old == &key) {
            return Arc::clone(stats);
        }
        let stats = Arc::new(Mutex::new(Statistics::default()));
        self.entries.push((key, Arc::clone(&stats)));
        stats
    }

    fn save(&self) -> Result<(), String> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let entries = self
            .entries
            .iter()
            .map(|(key, stats)| (key.clone(), lock_stats(stats).clone()))
            .collect();
        let text = serde_json::to_vec_pretty(&StoredStatistics {
            version: 2,
            entries,
        })
        .map_err(|e| e.to_string())?;
        let temp = path.with_extension("pending");
        std::fs::write(&temp, text)
            .and_then(|()| std::fs::rename(&temp, path))
            .map_err(|e| e.to_string())
    }
}

pub(super) fn save_calibration(key: StatsKey, stats: Statistics) -> Result<(), String> {
    let mut store = StatisticsStore::load_path(stats_path(), true)?;
    *lock_stats(&store.select(key)) = stats;
    store.save()
}

/// Seed mix of the screen anneal, so its reads differ from the full run.
pub(super) const SCREEN_SEED_MIX: u64 = 0x5c4e_e7a1_0b5e_ed00;

/// Bond-draw weights for family jobs: tile and pair bonds at 250 milli.
///
/// Measured 2026-11-14 on Apple M4 Max, dimer1200 on `zephyr-z12t4-live`,
/// 64 reads at 4096 sweeps, beta 1 to 40, mean best of three nonces:
/// 250/250 reached -5,008.9k against -4,990.6k for full weights.
pub const OTSUKA_WEIGHTS: Weights = Weights {
    tile_milli: 250,
    pair_milli: 250,
};

/// Beta range of a job that does not name one, run as a plain geometric
/// curve. Measured 2026-11-17 on Apple M4 Max at 256 reads x 262,144 sweeps
/// with the population step and weak scale 1.5, on winning qblocks 748 and
/// 745: the CUDA miner's 1 to 8 reached -5,085.7k and -5,083.2k, and 1 to 12
/// reached -5,089.3k and -5,085.9k (winners -5,088.4k and -5,087.7k).
pub const OTSUKA_BETA_RANGE: (f64, f64) = (1.0, 12.0);

/// The cluster schedule of a job, as the CUDA cluster sampler builds it
/// (`ClusterWork::new`): the job's beta ladder from its `BetaSchedule`
/// (over [`OTSUKA_BETA_RANGE`] when the job
/// names no range), with `sweeps_per_beta` capped at a
/// positive `num_sweeps`, one anneal per read, and the job seed. The other
/// fields are the [`ClusterParams`] defaults that CUDA runs with: 2 rounds
/// and a single-spin sweep after each cluster sweep.
///
/// # Errors
/// The reason, for a sweep count past `i32`, a read count outside
/// `1..=MAX_READS`, or a beta range or ladder that is not finite and
/// positive. The sampler refuses such a job as `Capacity`.
#[doc(hidden)]
pub fn cluster_params(params: &SampleParams) -> Result<ClusterParams, &'static str> {
    let int_max = i32::MAX.unsigned_abs() as usize;
    if params.num_sweeps > int_max || params.sweeps_per_beta > int_max {
        return Err("sweep count exceeds i32");
    }
    if params.num_reads == 0
        || params.num_reads > MAX_READS
        || params.beta_range.is_some_and(|(hot, cold)| {
            !hot.is_finite() || !cold.is_finite() || hot <= 0.0 || cold <= 0.0
        })
    {
        return Err("invalid read count or beta range");
    }
    let per_beta = if params.num_sweeps == 0 {
        params.sweeps_per_beta.max(1)
    } else {
        params.sweeps_per_beta.max(1).min(params.num_sweeps)
    };
    let (hot, cold) = params.beta_range.unwrap_or(OTSUKA_BETA_RANGE);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the kernel takes each beta as f32"
    )]
    let betas = params
        .schedule
        .build(hot, cold, (params.num_sweeps / per_beta).max(1))
        .iter()
        .map(|&beta| beta as f32)
        .collect();
    let ladder = BetaLadder {
        betas,
        sweeps_per_beta: per_beta,
    };
    let sweeps = ladder
        .sweeps()
        .filter(|&n| n > 0 && n <= int_max)
        .ok_or("invalid read count or beta ladder")?;
    if ladder.betas.iter().any(|b| !b.is_finite() || *b <= 0.0) {
        return Err("invalid read count or beta ladder");
    }
    // A geometric ladder with one sweep per rung is the kernel's own
    // `beta_at` curve from the first beta to the last. Running it as that
    // curve lets one command buffer span many sweeps; as a ladder, every
    // sweep is its own command buffer and host wait.
    let curve = params.schedule == BetaSchedule::Geometric
        && ladder.sweeps_per_beta == 1
        && ladder.betas.len() > 1;
    if curve {
        let beta_min = ladder.betas[0];
        let beta_max = ladder.betas[ladder.betas.len() - 1];
        return Ok(ClusterParams {
            sweeps,
            anneals: params.num_reads,
            seed: params.seed,
            beta_min,
            beta_max,
            ladder: None,
            ..ClusterParams::default()
        });
    }
    Ok(ClusterParams {
        sweeps,
        anneals: params.num_reads,
        seed: params.seed,
        ladder: Some(ladder),
        ..ClusterParams::default()
    })
}

fn checkpoint(stopped: &dyn Fn() -> bool) -> Result<(), ClusterDeviceError> {
    if stopped() {
        Err(ClusterDeviceError::Cancelled)
    } else {
        Ok(())
    }
}

fn supported(family: &FamilyContext) -> bool {
    family.family_id() == TWISTED_DIMER_V1.family_id
        && family.revision() == TWISTED_DIMER_V1.revision
}

/// A refusal that does not fit is `Capacity`, with one refund. A stop is
/// `DeviceBusy`; `finish` reports it as Cancelled when the session cancelled
/// the job. A device failure is fatal.
fn sample_error(error: ClusterDeviceError) -> SampleError {
    match error {
        ClusterDeviceError::Cancelled => SampleError::DeviceBusy,
        e @ (ClusterDeviceError::Capacity(_)
        | ClusterDeviceError::Prepare(_)
        | ClusterDeviceError::SweepTooLong { .. }) => {
            tracing::warn!(error = %e, "cluster job refused for capacity");
            SampleError::Capacity
        }
        e @ (ClusterDeviceError::Parameter(_)
        | ClusterDeviceError::Metal(_)
        | ClusterDeviceError::CommandBuffer(_)
        | ClusterDeviceError::Spin(_)) => SampleError::DeviceFault(e.to_string()),
    }
}

impl<D: ClusterBackend, S: Sampler + ClusterGovernor> Sampler for OtsukaSampler<D, S> {
    fn beta_ladder(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Option<quip_solver_core::BetaLadder> {
        self.sa.beta_ladder(graph, params)
    }

    fn sample(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        let _gpu = self.exclusive();
        self.sa.sample(graph, params)
    }

    /// The miner works each lease itself: it generates the instances on its
    /// workers and sends one `Result` per lease at most ([`LeaseReport`]). `QUIP_OTSUKA_LOCAL_LEASES=0` leaves the leases to the
    /// session, which generates each salt and sends it as a stream job.
    fn generates_locally() -> bool {
        std::env::var("QUIP_OTSUKA_LOCAL_LEASES").map_or(true, |v| v != "0")
    }

    fn sample_lease(
        &self,
        lease: &Lease,
        topology: &TopologyView,
        params: &SampleParams,
        out: &LeaseSink,
    ) -> Result<(), SampleError> {
        let report = LeaseReport::new(out, &self.deep_line);
        let worked = match lease.family() {
            None => self.plain_lease(lease, topology, params, &report),
            Some(family)
                if family.family_id() == TWISTED_DIMER_V1.family_id
                    && family.revision() == TWISTED_DIMER_V1.revision =>
            {
                self.family_lease(lease, family, params, &report)
            }
            Some(family) => Err(SampleError::DeviceFault(format!(
                "a lease of {} revision {} reached the cluster miner",
                family.family_id(),
                family.revision()
            ))),
        };
        report.finish();
        worked
    }

    fn accepts_family_metadata() -> bool {
        true
    }

    fn declaration() -> Declaration {
        Declaration {
            solver_id: OTSUKA_SOLVER_ID,
            generated: TWISTED_DIMER,
            accepted: TWISTED_DIMER,
        }
    }

    fn sample_family(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        _warm: Option<&WarmStart>,
        family: &FamilyContext,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        if !supported(family) {
            return self.sample(graph, params);
        }
        let prepared = self.prepared(graph, params, family)?;
        self.reads(graph, params, &prepared, &|| false)
    }

    fn sample_stream(
        &self,
        jobs: Receiver<StreamJob>,
        out: Sender<StreamResult>,
        cancel: CancelToken,
    ) {
        self.sa.sample_stream(jobs, out, cancel);
    }

    fn sample_stream_warm(
        &self,
        mut jobs: Receiver<WarmStreamJob>,
        out: Sender<StreamResult>,
        cancel: CancelToken,
    ) {
        let workers = otsuka_workers();
        let (family_tx, family_rx) = mpsc::sync_channel::<(StreamJob, FamilyContext)>(workers);
        let family_rx = Mutex::new(family_rx);
        std::thread::scope(|scope| {
            // Keep the SA stream alive across plain jobs. Its results pass
            // through a relay that counts the jobs still in flight.
            let width = self.sa.stream_width().max(1);
            let (sa_tx, sa_rx) = channel(width.saturating_mul(2));
            let (sa_out, mut sa_results) = channel(width);
            let sa_cancel = cancel.clone();
            scope.spawn(|| self.sa.sample_stream(sa_rx, sa_out, sa_cancel));
            let relay_out = out.clone();
            scope.spawn(move || {
                while let Some(result) = sa_results.blocking_recv() {
                    self.turn.end_sa();
                    if relay_out.blocking_send(result).is_err() {
                        break;
                    }
                }
            });
            // Family jobs run on a pool of workers, so many salts screen at
            // once.
            for _ in 0..workers {
                let family_rx = &family_rx;
                let out = out.clone();
                let cancel = &cancel;
                scope.spawn(move || loop {
                    let idle = Instant::now();
                    let next = family_rx
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner())
                        .recv();
                    add_ns(&self.stats.idle_ns, idle);
                    let Ok((job, family)) = next else { break };
                    let result =
                        Self::finish(&job, cancel, || self.family_reads(&job, &family, cancel));
                    self.turn.end_family();
                    self.stats.salts.fetch_add(1, Ordering::Relaxed);
                    let replied = Instant::now();
                    if out.blocking_send(result).is_err() {
                        break;
                    }
                    add_ns(&self.stats.reply_wait_ns, replied);
                });
            }
            tracing::info!(workers, "Otsuka family workers started");
            loop {
                let fed = Instant::now();
                let Some(item) = jobs.blocking_recv() else {
                    break;
                };
                if out.is_closed() {
                    break;
                }
                let job = item.job;
                if let Some(family) = item.family.filter(supported) {
                    add_ns(&self.stats.feed_wait_ns, fed);
                    if !self.turn.begin_family(&|| out.is_closed()) {
                        break;
                    }
                    let handed = Instant::now();
                    if family_tx.send((job, family)).is_err() {
                        self.turn.end_family();
                        break;
                    }
                    add_ns(&self.stats.hand_wait_ns, handed);
                    self.stats.report_if_due(workers);
                } else {
                    if !self.turn.begin_sa(&|| out.is_closed()) {
                        break;
                    }
                    if sa_tx.blocking_send(job).is_err() {
                        self.turn.end_sa();
                        break;
                    }
                }
            }
            drop(family_tx);
            drop(sa_tx);
        });
    }

    fn stream_width(&self) -> usize {
        self.sa.stream_width().max(OTSUKA_WORKERS)
    }

    fn declared_stream_width() -> u32 {
        S::declared_stream_width().max(u32::try_from(OTSUKA_WORKERS).unwrap_or(u32::MAX))
    }

    fn max_reads(&self) -> u32 {
        u32::try_from(MAX_READS).unwrap_or(u32::MAX)
    }

    fn utilization(&self) -> f64 {
        self.sa.utilization()
    }

    fn should_throttle(&self) -> bool {
        self.sa.should_throttle()
    }

    fn apply_config(&self, backend_toml: &str) {
        self.sa.apply_config(backend_toml);
    }
}

#[cfg(test)]
mod tests {
    use super::GpuTurn;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn read(energy_milli: i64) -> Vec<quip_solver_core::SamplerResult> {
        vec![quip_solver_core::SamplerResult {
            energy_milli,
            spins: vec![1, -1],
        }]
    }

    #[test]
    fn structural_z_warms_up_then_cuts_the_upper_tail() {
        let mut moments = (0.0, 0.0, 0.0);
        for i in 0..300 {
            let z = super::structure_z(&mut moments, f64::from(i % 10));
            assert_eq!(z.is_some(), i >= 256, "salt {i}");
        }
        let low = super::structure_z(&mut moments.clone(), -5.0).unwrap();
        let high = super::structure_z(&mut moments.clone(), 9.0).unwrap();
        assert!(low < -1.5 && high > 1.0, "{low} {high}");
    }

    #[test]
    fn the_first_gpu_stage_keeps_only_its_low_tail() {
        let stats = super::PipelineStats::default();
        for i in 0..300 {
            assert_eq!(stats.stage1_pass(f64::from(i % 10)), i < 256 || i % 10 == 0);
        }
        assert!(stats.stage1_pass(-20.0));
        assert!(!stats.stage1_pass(4.5));
    }

    #[test]
    fn a_salt_that_finds_enough_waiters_is_dropped() {
        let slots = super::ScreenSlots::default();
        let _deep = slots.deep();
        {
            let mut state = slots.lock();
            state.screens = super::SCREENS_DURING_DEEP;
            state.waiting = super::SCREEN_WAITERS;
        }
        assert!(slots.enter(&|| false).is_none());
        slots.lock().waiting = 0;
        // A cancelled job still takes its slot at once.
        assert!(slots.enter(&|| true).is_some());
    }

    #[test]
    fn screens_keep_to_their_share_of_a_full_anneal() {
        use super::SlotState;
        use std::time::{Duration, Instant};
        let idle = SlotState::default();
        assert!(!idle.over_budget(2, 0.3));
        let crowded = SlotState {
            screens: super::SCREENS_IDLE,
            ..SlotState::default()
        };
        assert!(crowded.over_budget(2, 0.3));
        let mut state = SlotState {
            screens: 0,
            waiting: 0,
            deep: Some(Instant::now() - Duration::from_secs(10)),
            busy: Duration::from_secs(2),
        };
        assert!(!state.over_budget(2, 0.3));
        state.busy = Duration::from_secs(4);
        assert!(state.over_budget(2, 0.3));
        state.busy = Duration::ZERO;
        state.screens = 2;
        assert!(state.over_budget(2, 0.3));
    }

    #[test]
    fn checkpoint_proofs_report_early_and_survive_a_pause() {
        let mut state = super::ReportState::default();
        state.retain(7, read(-100), false);
        assert!(state.refresh(Some(-110)).is_empty());
        // No completion occurs during a pause. An easing target can use the held reads.
        let actions = state.refresh(Some(-90));
        assert!(
            matches!(&actions[..], [super::ReportAction::Push(salt, true)] if salt.index == 7 && salt.best == -100)
        );
        assert!(state.finish_salt(7, read(-80), true, Some(-90)).is_empty());
        assert_eq!(state.completed.len(), 1);
    }

    #[test]
    fn replacing_an_active_incumbent_does_not_count_an_unfinished_salt() {
        let mut state = super::ReportState::default();
        state.retain(1, read(-100), false);
        state.retain(2, read(-110), false);
        assert_eq!(state.active.len(), 2);
        assert!(state.completed.is_empty());
        let actions = state.finish_salt(2, read(-110), true, Some(-120));
        assert!(actions.is_empty());
        // Salt 1 can still improve and submit, even after another salt became the fallback.
        state.retain(1, read(-130), false);
        let actions = state.refresh(Some(-120));
        assert!(matches!(&actions[0], super::ReportAction::Push(salt, true) if salt.index == 1));
        assert!(matches!(&actions[1], super::ReportAction::Screen(2, -110)));
    }

    #[test]
    fn a_salt_that_beats_the_sent_proof_is_pushed_not_screened() {
        let mut state = super::ReportState::default();
        state.retain(1, read(-100), false);
        let actions = state.refresh(Some(-90));
        assert!(matches!(&actions[..], [super::ReportAction::Push(salt, true)] if salt.index == 1));
        // A worse salt is screened with its own energy.
        let actions = state.finish_salt(2, read(-95), true, Some(-90));
        assert!(matches!(
            &actions[..],
            [super::ReportAction::Screen(2, -95)]
        ));
        // A better salt is pushed, so the lease's best energy is one it reported.
        let actions = state.finish_salt(3, read(-120), true, Some(-90));
        assert!(
            matches!(&actions[..], [super::ReportAction::Push(salt, true)] if salt.index == 3 && salt.best == -120)
        );
        assert!(matches!(
            &state.finish_salt(4, read(-110), true, Some(-90))[..],
            [super::ReportAction::Screen(4, -110)]
        ));
    }

    #[test]
    fn job_shape_change_discards_every_fit_and_its_proof() {
        let cluster = super::ClusterParams::default();
        let key = super::statistics_key(&[1], [0; 32], &cluster, "test".into());
        let mut store = super::StatisticsStore::default();
        let shared = store.select(key.clone());
        super::lock_stats(&shared).finish.add(1.0, 2.0, false);
        let mut changed = key;
        changed.job.push_str("-different-sweeps");
        let next = store.select(changed);
        assert!(super::lock_stats(&next).finish.train.is_empty());
        assert!(super::lock_stats(&next).shape.is_none());
        assert_eq!(store.entries.len(), 1);
    }

    #[test]
    fn statistics_round_trip_and_explicit_calibration_replace_obsolete_data() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("statistics.json");
        let key = super::statistics_key(
            &[1],
            [0; 32],
            &super::ClusterParams::default(),
            "test".into(),
        );
        let mut store = super::StatisticsStore::load_path(Some(path.clone()), false).unwrap();
        super::lock_stats(&store.select(key.clone()))
            .finish
            .add(0.2, -10.0, false);
        store.save().unwrap();
        let mut restored = super::StatisticsStore::load_path(Some(path.clone()), false).unwrap();
        assert_eq!(
            super::lock_stats(&restored.select(key)).finish.train[0].y,
            -10.0
        );
        std::fs::write(&path, "old incompatible statistics").unwrap();
        assert!(super::StatisticsStore::load_path(Some(path.clone()), false).is_err());
        let replacement = super::StatisticsStore::load_path(Some(path), true).unwrap();
        assert!(replacement.entries.is_empty());
    }

    #[test]
    fn a_family_job_waits_until_every_sa_job_answers() {
        let turn = GpuTurn::default();
        assert!(turn.begin_sa(&|| false));
        assert!(turn.begin_sa(&|| false));
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(turn.begin_family(&|| false));
                done.store(true, Ordering::SeqCst);
            });
            turn.end_sa();
            std::thread::sleep(super::DRAIN_POLL * 3);
            assert!(
                !done.load(Ordering::SeqCst),
                "one SA job is still in flight"
            );
            turn.end_sa();
        });
        assert!(done.load(Ordering::SeqCst));
    }

    #[test]
    fn a_waiting_sa_job_holds_back_new_family_jobs() {
        let turn = GpuTurn::default();
        assert!(turn.begin_family(&|| false));
        let (sa_ran, family_ran) = (AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(turn.begin_sa(&|| false));
                sa_ran.store(true, Ordering::SeqCst);
            });
            while turn.lock().sa_waiting == 0 {
                std::thread::yield_now();
            }
            scope.spawn(|| {
                assert!(turn.begin_family(&|| false));
                family_ran.store(true, Ordering::SeqCst);
            });
            std::thread::sleep(super::DRAIN_POLL * 3);
            assert!(!sa_ran.load(Ordering::SeqCst), "a family job still runs");
            assert!(!family_ran.load(Ordering::SeqCst), "an SA job waits");
            turn.end_family();
            while !sa_ran.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            assert!(!family_ran.load(Ordering::SeqCst), "the SA job runs");
            turn.end_sa();
        });
        assert!(family_ran.load(Ordering::SeqCst));
    }

    #[test]
    fn leases_take_their_turn_in_order_and_a_stopped_lease_leaves_the_line() {
        let turn = super::LeaseTurn::default();
        let first = turn.take(&|| false).unwrap();
        // A lease that stops while it waits leaves the line.
        assert!(turn.take(&|| true).is_none());
        let order = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for lease in 1..=2 {
                let (turn, order) = (&turn, &order);
                while turn.lock().1.len() < lease {
                    std::thread::yield_now();
                }
                scope.spawn(move || {
                    let held = turn.take(&|| false).unwrap();
                    order.lock().unwrap().push(lease);
                    held.release();
                });
            }
            while turn.lock().1.len() < 3 {
                std::thread::yield_now();
            }
            assert!(
                order.lock().unwrap().is_empty(),
                "the first lease holds the turn"
            );
            first.release();
            first.release();
        });
        assert_eq!(*order.lock().unwrap(), [1, 2]);
        assert!(turn.lock().1.is_empty());
    }

    #[test]
    fn a_closed_session_stops_the_wait() {
        let turn = GpuTurn::default();
        assert!(turn.begin_sa(&|| false));
        assert!(!turn.begin_family(&|| true));
        turn.end_sa();
        assert!(turn.begin_family(&|| false));
        assert!(!turn.begin_sa(&|| true));
        assert_eq!(turn.lock().sa_waiting, 0);
    }
}
