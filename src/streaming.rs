//! Host-driven batched Metal streaming.
//!
//! Mirrors v0.2 `GPU/metal_sa.py::stream_read_split_batches` /
//! `_dispatch_batch`: collect up to [`stream_width`] queued jobs that share a
//! topology, sampling params, and cancellation watermark. Each batch shares
//! device buffers across chunks, then host-scores and emits one result per job.
//! Two batches can run concurrently, with one committed chunk each.
//! SA and sequential Gibbs use one threadgroup per problem; chromatic Gibbs
//! uses one per read, and MSA uses one per 32-replica word.
//!
//! This is the throughput mechanism: on Metal the GPU is filled *inside* one
//! dispatch (many threadgroups). Chunk submission checks cancellation before
//! committing more work, while the next batch overlaps host preparation.
//!
//! # Threading
//!
//! `run_stream` runs on the single blocking thread the harness gives
//! `Sampler::sample_stream`; every Metal object stays on that thread.

use crate::metal_device::MetalDevice;
use crate::sampler::{self, Kernel};
#[cfg(test)]
use quip_solver_core::beta::default_ising_beta_range;
use quip_solver_core::{
    CancelToken, IsingGraph, SampleError, SamplerResult, StreamJob, StreamOutcome, StreamResult,
};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{Receiver, Sender};

/// Fallback GPU core count when IOKit can't report `gpu-core-count`. Sizes the
/// batch (problems per dispatch), so a miss costs throughput tuning, not
/// correctness.
const DEFAULT_GPU_CORES: usize = 10;

/// Batches the stream keeps on the GPU at once ([`run_stream`]).
pub(crate) const STREAM_IN_FLIGHT: usize = 2;

/// Command-line settings of the streaming no-completion watchdog.
///
/// # Examples
///
/// ```
/// use quip_solver_metal::streaming::StallPolicy;
/// use std::time::Duration;
///
/// let policy = StallPolicy::default();
/// assert_eq!(policy.floor(1_000), Duration::from_secs(600));
/// assert_eq!(policy.floor(10_000_000), Duration::from_secs(4_000));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, clap::Args)]
pub struct StallPolicy {
    /// Seconds allowed per sweep. Floor = max(600 seconds, total sweeps times
    /// this value), unless --stall-floor-secs is set. Must be positive and finite.
    #[arg(
        long = "stall-secs-per-sweep",
        default_value_t = 0.0004,
        value_name = "SECONDS",
        value_parser = positive_finite_seconds
    )]
    pub secs_per_sweep: f64,
    /// Fixed floor in seconds, replacing max(600 seconds, total sweeps times
    /// --stall-secs-per-sweep). Cutoff = max(floor, 4 times the longest
    /// observed completion gap). Must be positive and finite.
    #[arg(
        long = "stall-floor-secs",
        value_name = "SECONDS",
        value_parser = positive_finite_seconds
    )]
    pub floor_secs: Option<f64>,
}

impl Default for StallPolicy {
    fn default() -> Self {
        Self {
            secs_per_sweep: 0.0004,
            floor_secs: None,
        }
    }
}

impl StallPolicy {
    /// Floor for the largest total sweep count the stream holds. The total is
    /// the built schedule length times its sweeps per beta.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "sweep counts only need wall-clock precision here"
    )]
    pub fn floor(self, total_sweeps: usize) -> Duration {
        let seconds = self
            .floor_secs
            .unwrap_or_else(|| (total_sweeps as f64 * self.secs_per_sweep).max(600.0));
        Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX)
    }
}

fn positive_finite_seconds(value: &str) -> Result<f64, String> {
    let seconds: f64 = value.parse().map_err(|e| format!("invalid seconds: {e}"))?;
    if seconds.is_finite() && seconds > 0.0 {
        Ok(seconds)
    } else {
        Err("seconds must be positive and finite".to_owned())
    }
}

/// Multiple of the longest observed completion gap that still counts as
/// healthy. Four leaves room for a batch that runs long without letting a
/// wedged stream wait indefinitely.
const STALL_FACTOR: u32 = 4;

/// How often the stream checks a committed chunk while it waits. Metal has no
/// timed wait on a command buffer, so the watchdog polls its status.
const STALL_POLL: Duration = Duration::from_micros(250);

/// How long the stream may hold jobs with no chunk completing before it is
/// treated as wedged: `STALL_FACTOR` times the longest gap between
/// completions so far, and never less than `floor`.
///
/// # Examples
///
/// ```
/// use quip_solver_metal::streaming::stall_cutoff;
/// use std::time::Duration;
///
/// let floor = Duration::from_secs(600);
/// assert_eq!(stall_cutoff(floor, Duration::from_secs(30)), floor);
/// assert_eq!(stall_cutoff(floor, Duration::from_secs(300)), Duration::from_secs(1200));
/// ```
#[must_use]
pub fn stall_cutoff(floor: Duration, longest_gap: Duration) -> Duration {
    floor.max(longest_gap.saturating_mul(STALL_FACTOR))
}

/// Total sweeps one job anneals: the built schedule length times its sweeps
/// per beta, as [`sampler::build_beta_schedule`] builds it.
pub(crate) fn total_sweeps(params: &quip_solver_core::SampleParams) -> usize {
    let per = params.sweeps_per_beta.max(1);
    (params.num_sweeps / per).max(1).saturating_mul(per)
}

/// The device side of a committed batch, as the stall watchdog sees it.
pub(crate) trait Pending {
    /// True once the batch's committed chunk has retired.
    fn retired(&self) -> bool;
    /// GPU time of the chunks run so far, microseconds.
    fn gpu_time_us(&self) -> u64;
}

/// A batch that commits its chunks one at a time.
pub(crate) trait Chunked: Pending {
    /// Number of chunks in the batch.
    fn chunk_count(&self) -> usize;
    /// Commit the next chunk unless `cancelled`. False when nothing was
    /// committed.
    fn commit_next(&mut self, cancelled: impl FnMut() -> bool) -> bool;
}

impl Pending for sampler::EncodedBatch {
    fn retired(&self) -> bool {
        Self::retired(self)
    }

    fn gpu_time_us(&self) -> u64 {
        Self::gpu_time_us(self)
    }
}

impl Chunked for sampler::EncodedBatch {
    fn chunk_count(&self) -> usize {
        Self::chunk_count(self)
    }

    fn commit_next(&mut self, cancelled: impl FnMut() -> bool) -> bool {
        Self::commit_next(self, cancelled)
    }
}

/// Tracks chunk completions while the stream holds jobs.
pub(crate) struct Watchdog {
    policy: StallPolicy,
    /// The last chunk completion, or when the stream last committed work
    /// while it held none.
    last_progress: Instant,
    longest_gap: Duration,
}

impl Watchdog {
    pub(crate) fn new(policy: StallPolicy) -> Self {
        Self {
            policy,
            last_progress: Instant::now(),
            longest_gap: Duration::ZERO,
        }
    }

    /// Restart the clock when an idle stream commits work.
    pub(crate) fn start(&mut self) {
        self.last_progress = Instant::now();
    }

    /// Record one chunk completion.
    fn progress(&mut self) {
        let now = Instant::now();
        self.longest_gap = self.longest_gap.max(now - self.last_progress);
        self.last_progress = now;
    }

    /// How long a stream holding `total_sweeps` may go without a completion.
    fn cutoff(&self, total_sweeps: usize) -> Duration {
        stall_cutoff(self.policy.floor(total_sweeps), self.longest_gap)
    }

    /// Wait for `batch`'s committed chunk to retire and record the
    /// completion. `Err` carries the time since the last completion once it
    /// passes the cutoff for `total_sweeps`.
    pub(crate) fn wait_retired(
        &mut self,
        batch: &impl Pending,
        total_sweeps: usize,
    ) -> Result<(), Duration> {
        let cutoff = self.cutoff(total_sweeps);
        loop {
            if batch.retired() {
                self.progress();
                return Ok(());
            }
            let waited = self.last_progress.elapsed();
            if waited >= cutoff {
                return Err(waited);
            }
            std::thread::sleep((cutoff - waited).min(STALL_POLL));
        }
    }
}

/// Wait for `head`'s committed chunk to retire. When the watchdog fires
/// first, refuse every held job, in `head`, in `behind`, and in
/// `ctx.pending`, as `DeviceBusy`,
/// and return `None`: the coordinator gets the credits back and the stream
/// starts over on fresh batches.
///
/// `DeviceBusy`, not `DeviceFault`: the rebuild is the recovery, and a fault
/// would end the session before it runs.
fn await_head<B: Pending>(
    watchdog: &mut Watchdog,
    head: InFlight<B>,
    behind: &mut std::collections::VecDeque<InFlight<B>>,
    ctx: &mut StreamCtx<'_>,
) -> Option<InFlight<B>> {
    let held_sweeps = behind
        .iter()
        .map(|batch| batch.total_sweeps)
        .fold(head.total_sweeps, usize::max);
    let Err(stalled) = watchdog.wait_retired(&head.encoded, held_sweeps) else {
        return Some(head);
    };
    tracing::error!(
        ?stalled,
        batches = behind.len() + 1,
        "no Metal chunk completed; rejecting held jobs and rebuilding the stream"
    );
    for batch in std::iter::once(head).chain(behind.drain(..)) {
        let gpu_us = batch.encoded.gpu_time_us();
        ctx.gov.record_gpu_busy_us(gpu_us);
        for job in batch.jobs {
            send_reject_with_time(ctx.out, job, SampleError::DeviceBusy, gpu_us);
        }
    }
    // A job the stream already dequeued, such as one waiting to run alone,
    // holds a credit too. It never ran on the GPU, so its time stays zero.
    if let Some(job) = ctx.pending.take() {
        send_reject(ctx.out, job, SampleError::DeviceBusy);
    }
    ctx.solo_next = false;
    None
}

/// When the result receiver has closed, account `head` and wait for each batch
/// in `behind` up to the watchdog's cutoff before returning `true`. A wedged
/// batch is left on the GPU, so shutdown never hangs.
fn drain_if_closed<B: Pending>(
    watchdog: &mut Watchdog,
    head: &InFlight<B>,
    behind: &mut std::collections::VecDeque<InFlight<B>>,
    out: &Sender<StreamResult>,
    gov: &dyn GpuGovernor,
) -> bool {
    if !out.is_closed() {
        return false;
    }
    gov.record_gpu_busy_us(head.encoded.gpu_time_us());
    for batch in behind.drain(..) {
        match watchdog.wait_retired(&batch.encoded, batch.total_sweeps) {
            Ok(()) => gov.record_gpu_busy_us(batch.encoded.gpu_time_us()),
            Err(stalled) => tracing::error!(
                ?stalled,
                "a Metal batch did not complete after the stream closed; leaving it"
            ),
        }
    }
    true
}

/// Backend-facing read cap for `MetalSampler::max_reads` (mirrors CUDA).
///
/// # Examples
///
/// A multi-spin job gets up to 1,024 reads on CSR storage and 256 on
/// dense-matrix storage. The capacity model refuses a job whose storage
/// serves fewer reads than it asks for, or whose footprint does not fit.
///
/// ```
/// use quip_solver_metal::{streaming, Kernel};
///
/// assert_eq!(streaming::max_reads(Kernel::Sa), 256);
/// assert_eq!(streaming::max_reads(Kernel::Gibbs), 256);
/// assert_eq!(streaming::max_reads(Kernel::Msa), 1_024);
/// ```
pub fn max_reads(kernel: Kernel) -> u32 {
    u32::try_from(sampler::kernel_max_reads(kernel)).unwrap_or(u32::MAX)
}

/// Threadgroup budget per GPU core, per kernel — the measured definition of
/// "fully loaded" for this backend.
///
/// The three kernels map to hardware differently, so a single problems-per-core
/// constant means three different occupancies:
///
/// ```text
/// SA / sequential Gibbs:  threadgroups = P           (one per problem, R threads each)
/// chromatic Gibbs:        threadgroups = P * R       (one per SAMPLE, 256 threads each)
/// multi-spin:             threadgroups = P * (R/32)  (one per 32-lane word)
/// ```
///
/// Budgeting in threadgroups instead makes one constant mean one thing. The SA
/// and Gibbs values are from the occupancy sweep on an M4 Max (40 cores), full
/// Advantage2 topology, 64 reads / 128 sweeps, measured in spin-updates/s from
/// per-dispatch GPU time. Multi-spin measurements are in [`MSA_TG_PER_CORE`].
///
/// ```text
/// SA      tg/core:  0.2   0.5   1     2     3     4     6     8
///         Gupd/s:   0.32  0.49  0.83  1.40  1.54  1.83  2.03  2.10
///         dispatch: 1.11  1.46  1.75  2.16  2.57  2.90  4.17  5.33 s
///
/// Gibbs   tg/core:  16    32    64    128   182   256   384   512
///         Gupd/s:   2.06  2.05  2.12  2.09  2.05  2.00  1.98  1.98
///         dispatch: 0.36  0.73  1.43  2.82  4.10  5.95  8.88  11.87 s
/// ```
///
/// SA climbs to 8 and is still gaining; 6 is the knee (+45% over the old
/// 2-problems-per-core default) and is chosen over 8 because dispatch length —
/// the GPU lock-up a foreground app feels, and the latency a `Cancel` waits on —
/// grows faster than throughput past it.
///
/// Chromatic Gibbs is flat from 16 upward: it is saturated at the *bottom* of
/// the range, and everything above merely lengthens dispatches. The old default
/// put it at 128 tg/core, paying 8x the dispatch length for nothing.
///
/// Run-to-run variance is ~13%, so treat neighbouring points as ties.
/// `QUIP_METAL_TG_PER_CORE` overrides for GPUs where the optimum differs.
const SA_TG_PER_CORE: f64 = 6.0;
/// See [`SA_TG_PER_CORE`]. Chromatic Gibbs saturates here; higher only costs
/// dispatch length.
const GIBBS_TG_PER_CORE: f64 = 16.0;
/// Multi-spin threadgroup budget per GPU core.
///
/// Measured 2026-09-15 on Apple M4 Max (40 GPU cores), using
/// `tests/fixtures/advantage2-system1.edges`: 4577 nodes, 41515 edges, eight
/// greedy colour classes. Each run used 80 jobs, 128 reads and 7392 sweeps.
///
/// ```text
/// T, tg/core:  1      2      4      6      8
/// jobs/s:     13.64  14.23  12.16  11.57  10.85
/// wall, s:     5.9    5.6    6.6    6.9    7.4
/// ```
///
/// T=1 is the smallest within 10% of the best: 13.64 >= 0.9 * 14.23.
/// Each group uses 256 threads and 26,756 bytes of memory on this fixture.
const MSA_TG_PER_CORE: f64 = 1.0;

/// Nominal reads used to size [`stream_width`] before any job has arrived:
/// each kernel's adapt envelope `min_reads`, the smallest count the adapt
/// path issues. Read from the envelopes themselves so the width follows a
/// change to them.
fn nominal_reads(kernel: Kernel) -> usize {
    let bounds = match kernel {
        Kernel::Sa | Kernel::Gibbs => crate::METAL_ADAPT,
        Kernel::Msa => crate::METAL_MSA_ADAPT,
    };
    bounds.min_reads as usize
}

/// Threadgroups this dispatch aims to have in flight.
fn tg_budget(kernel: Kernel) -> usize {
    let cores = crate::iokit_gov::gpu_core_count()
        .unwrap_or(DEFAULT_GPU_CORES)
        .max(1);
    let default = match kernel {
        Kernel::Sa => SA_TG_PER_CORE,
        Kernel::Msa => MSA_TG_PER_CORE,
        Kernel::Gibbs => GIBBS_TG_PER_CORE,
    };
    let per_core = std::env::var("QUIP_METAL_TG_PER_CORE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|m| m.is_finite() && *m > 0.0)
        .unwrap_or(default);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "core count times a small positive multiplier is far below usize::MAX"
    )]
    let budget = (cores as f64 * per_core).round() as usize;
    budget.max(1)
}

/// Problems per dispatch for a job with `num_reads` reads.
///
/// Converts the threadgroup budget into a problem count using the kernel's own
/// mapping: chromatic Gibbs spends `num_reads` threadgroups per problem and
/// multi-spin spends `num_reads / 32`, so their batches shrink as reads grow.
/// SA spends one.
pub(crate) fn batch_size_for_reads(kernel: Kernel, num_reads: usize) -> usize {
    let budget = tg_budget(kernel);
    let per_problem = match kernel {
        Kernel::Gibbs if sampler::gibbs_node_parallel() => {
            sampler::simd_rounded_reads(num_reads).max(1)
        }
        Kernel::Msa => sampler::simd_rounded_reads(num_reads)
            .div_ceil(sampler::MSA_LANES)
            .max(1),
        Kernel::Sa | Kernel::Gibbs => 1,
    };
    budget.div_ceil(per_problem).max(1)
}

/// Apply the governor's budget scale to a nominal problem count.
///
/// Never returns 0: one problem per dispatch is the floor, because a dispatch
/// of nothing makes no progress and would never free the coordinator's credit.
pub(crate) fn scale_budget(nominal: usize, scale: f64) -> usize {
    if !scale.is_finite() || scale >= 1.0 {
        return nominal.max(1);
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "batch sizes are small positive counts; scale is clamped to 0..1"
    )]
    let scaled = (nominal as f64 * scale.max(0.0)).round() as usize;
    scaled.max(1)
}

/// The width [`stream_width`] resolves to for `kernel`, with no device.
///
/// A pure function of the kernel — the device does not participate in the
/// Metal width — split out so `Sampler::declared_stream_width` can advertise
/// the same number without opening a device (`--capabilities` must not).
/// For the multi-spin kernel the width also covers the resident runner's
/// preparation queue, `resident::PREP_BOUND`.
///
/// # Examples
///
/// ```
/// use quip_solver_metal::{streaming, Kernel};
///
/// assert!(streaming::declared_stream_width(Kernel::Sa) >= 1);
/// ```
#[must_use]
pub fn declared_stream_width(kernel: Kernel) -> usize {
    let batches = batch_size_for_reads(kernel, nominal_reads(kernel)) * 2;
    if kernel == Kernel::Msa {
        // Two live slot pools plus the resident preparation queue. The
        // session's lease expander and the coordinator's credits both stop at
        // this width, and each salt needs a host draw before it can prepare.
        batches + crate::resident::PREP_BOUND
    } else {
        batches.max(1)
    }
}

/// `Sampler::stream_width`: how many models the backend keeps in flight.
///
/// Sized from `nominal_reads` because it is fixed at startup, before any job
/// reveals its read count. Two batches' worth, so the harness buffers the next
/// batch while one dispatches.
///
/// The `_device` parameter is unused today (width is core-count driven via
/// IOKit), but kept so the signature matches the harness and stays ready for
/// per-device overrides. Until such an override exists, this and
/// [`declared_stream_width`] are the same number by construction.
///
/// # Examples
///
/// ```no_run
/// use quip_solver_metal::{streaming, Kernel, metal_device::MetalDevice};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let device = MetalDevice::open(0)?;
/// let width = streaming::stream_width(&device, Kernel::Sa);
/// assert!(width >= 1);
/// # Ok(())
/// # }
/// ```
pub fn stream_width(_device: &MetalDevice, kernel: Kernel) -> usize {
    declared_stream_width(kernel)
}

/// Structural + sampling identity a single dispatch batches over: same topology
/// (so the shared CSR/coloring stay valid), the same reads and sweeps (one
/// `num_reads` and one rung count per dispatch), and the same coefficient
/// path. Each problem runs its own beta ladder, so the range and schedule
/// kind are not part of the key.
/// Jobs also share a watermark, so cancellation can stop their carry-over state
/// together without removing a live problem from the device buffer layout.
///
/// `edges` is borrowed from the seed job rather than cloned: at Advantage2
/// scale that list is ~40k pairs (~640 KB), and an owned copy existed only to
/// free the seed for `batch.push` while `fill_batch` still needed the key.
/// Callers keep the seed live across `fill_batch`, then assemble `batch`.
pub(crate) struct BatchKey<'a> {
    watermark: Option<u64>,
    n: usize,
    representation: Option<crate::representation::Representation>,
    edges: &'a [(usize, usize)],
    /// The requested reads, not clamped to the kernel's cap, so a job past
    /// the cap never joins a valid job's batch and takes its read count.
    num_reads: usize,
    num_sweeps: usize,
    sweeps_per_beta: usize,
    /// Whether the seed's own ladder is refused ([`ladder_refused`]).
    ladder_refused: bool,
    /// The seed's kernel scale when it runs on the wide tier. A wide job
    /// joins only while the batch keeps one scale that holds every field
    /// ([`joins`]).
    pub(crate) wide: Option<crate::representation::WideScale>,
}

/// Whether `job` joins a batch whose wide jobs so far share `wide`, updating
/// it. A job that is not wide always joins: [`BatchKey::matches`] already
/// requires the seed's tier. A wide job joins only while every member keeps
/// its own kernel scale and (on MSA) its own weighted acceptance lane, so no
/// job changes arithmetic because of a neighbour.
pub(crate) fn joins(
    wide: &mut Option<crate::representation::WideScale>,
    job: &StreamJob,
    kernel: Kernel,
) -> bool {
    let Some(shared) = *wide else {
        return true;
    };
    let Some(own) = crate::representation::WideScale::of(&job.graph) else {
        return false;
    };
    if own.scale() != shared.scale() {
        return false;
    }
    let Some(joined) = shared.join(own) else {
        return false;
    };
    if kernel == Kernel::Msa {
        let lane = |w: crate::representation::WideScale| {
            crate::capacity::msa_weighted_lane(w.max_field_steps())
        };
        if lane(shared) != lane(own) || lane(joined) != lane(shared) {
            return false;
        }
    }
    *wide = Some(joined);
    true
}

/// The coefficient path `kernel` runs `job` on, or `None` when it refuses it.
fn representation(
    job: &StreamJob,
    kernel: Kernel,
) -> Option<crate::representation::Representation> {
    crate::sampler::kernel_representation(&job.graph, kernel).ok()
}

/// Whether the encoder refuses `job`'s own ladder on the `representation`
/// it runs: a `Float32` rung past half of `f32::MAX`
/// (`sampler::check_float_schedule`). Every rung lies between the two ends
/// of the range, so the larger end decides. Such a job never shares a batch
/// with a job whose ladder runs, so the refusal stays its own.
fn ladder_refused(
    job: &StreamJob,
    representation: Option<crate::representation::Representation>,
) -> bool {
    if representation != Some(crate::representation::Representation::Float32) {
        return false;
    }
    let (hot, cold) = job
        .params
        .beta_range
        .unwrap_or_else(|| sampler::default_beta_range(&job.graph));
    let top = hot.max(cold) as f32;
    !top.is_finite() || top > f32::MAX / 2.0
}

/// The ladders of `batch`: its distinct pairs of resolved `(hot, cold)`
/// range, as `f64` bits, and schedule kind.
pub(crate) fn distinct_ladders<'a>(batch: impl IntoIterator<Item = &'a StreamJob>) -> usize {
    let mut ladders = Vec::new();
    for job in batch {
        let (hot, cold) = job
            .params
            .beta_range
            .unwrap_or_else(|| sampler::default_beta_range(&job.graph));
        let ladder = (hot.to_bits(), cold.to_bits(), job.params.schedule);
        if !ladders.contains(&ladder) {
            ladders.push(ladder);
        }
    }
    ladders.len()
}

impl<'a> BatchKey<'a> {
    pub(crate) fn from_job(job: &'a StreamJob, kernel: Kernel) -> Self {
        let representation = representation(job, kernel);
        Self {
            watermark: job.watermark,
            n: job.graph.h.len(),
            representation,
            edges: &job.graph.edges,
            num_reads: job.params.num_reads.max(1),
            num_sweeps: job.params.num_sweeps,
            sweeps_per_beta: job.params.sweeps_per_beta.max(1),
            ladder_refused: ladder_refused(job, representation),
            wide: (representation == Some(crate::representation::Representation::Wide))
                .then(|| crate::representation::WideScale::of(&job.graph))
                .flatten(),
        }
    }

    pub(crate) fn matches(&self, job: &StreamJob, kernel: Kernel) -> bool {
        let job_representation = representation(job, kernel);
        self.watermark == job.watermark
            && self.n == job.graph.h.len()
            && self.num_reads == job.params.num_reads.max(1)
            && self.num_sweeps == job.params.num_sweeps
            && self.sweeps_per_beta == job.params.sweeps_per_beta.max(1)
            && self.representation == job_representation
            && self.ladder_refused == ladder_refused(job, job_representation)
            && self.edges == &*job.graph.edges
    }
}

/// Whether [`next_seed`] / [`form_and_commit`] may block waiting for a job.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seed {
    /// Wait for a job; returns `None` only on channel close.
    Blocking,
    /// Return `None` immediately if nothing is queued (overlap path).
    NonBlocking,
}

/// What the streaming loop needs from the GPU governor.
///
/// A trait rather than the closure this used to take, because dispatch sizing
/// is now a feedback loop: the loop reports how much device time it consumed,
/// and reads back a budget scale derived from it. Those two halves have to see
/// the same state.
pub trait GpuGovernor {
    /// True while the miner should hold off dispatching entirely.
    fn should_throttle(&self) -> bool;
    /// Fraction of the nominal threadgroup budget to dispatch (0 < s <= 1).
    fn budget_scale(&self) -> f64;
    /// Report a completed batch's GPU-busy microseconds (device time).
    fn record_gpu_busy_us(&self, us: u64);
}

impl GpuGovernor for crate::iokit_gov::UtilGovernor {
    fn should_throttle(&self) -> bool {
        Self::should_throttle(self)
    }
    fn budget_scale(&self) -> f64 {
        Self::budget_scale(self)
    }
    fn record_gpu_busy_us(&self, us: u64) {
        Self::record_gpu_busy_us(self, us);
    }
}

/// How long to pause per throttle check. Shorter than the governor's 250 ms
/// sensor poll, so a cleared ceiling is noticed within roughly one poll rather
/// than one sleep.
const THROTTLE_PAUSE: Duration = Duration::from_millis(50);

/// Upper bound on one throttle gate. The miner is itself the main GPU load, so
/// `should_throttle` stays true until *we* stop — without a cap, a ceiling
/// below the miner's own steady-state utilization would stall it forever
/// instead of duty-cycling it. Capping the pause turns the ceiling into a duty
/// cycle: work, yield, re-measure.
const THROTTLE_MAX_PAUSE: Duration = Duration::from_millis(500);

/// Shared borrow cluster threaded through the streaming helpers.
struct StreamCtx<'a> {
    jobs: &'a mut Receiver<StreamJob>,
    out: &'a Sender<StreamResult>,
    pending: &'a mut Option<StreamJob>,
    kernel: Kernel,
    /// Utilization ceiling, external-load accounting, and dispatch backpressure.
    gov: &'a dyn GpuGovernor,
    /// Reseed watermark: job watermarks at or below it were abandoned by the
    /// coordinator and must not consume GPU time.
    cancel: &'a CancelToken,
    /// The job in `pending` fails beside a second batch in flight but may
    /// pass alone, so it waits for the GPU to empty and runs as the only
    /// batch.
    solo_next: bool,
    /// The queue that replaced the device queue after the stall watchdog
    /// abandoned a wedged batch. `None` keeps the device queue.
    queue: Option<metal::CommandQueue>,
}

impl StreamCtx<'_> {
    /// Hold off the next dispatch while the governor asks us to yield, bounded
    /// by [`THROTTLE_MAX_PAUSE`].
    ///
    /// Called only from the batch-forming path, which is the one point where no
    /// GPU work of ours is queued behind us, so pausing here actually leaves the
    /// device idle rather than merely delaying our own enqueue.
    ///
    /// The pause is the coarse, immediate lever. Sustained sharing is
    /// [`GpuGovernor::budget_scale`]'s job — it shrinks the dispatch itself, so
    /// the miner keeps running at a smaller size instead of stopping and
    /// starting.
    fn yield_gate(&self) {
        yield_gate(self.out, self.gov);
    }
}

pub(crate) fn yield_gate(out: &Sender<StreamResult>, gov: &dyn GpuGovernor) {
    if !gov.should_throttle() {
        return;
    }
    tracing::debug!("yield gate: pausing");
    let deadline = Instant::now() + THROTTLE_MAX_PAUSE;
    while !out.is_closed() && Instant::now() < deadline && gov.should_throttle() {
        std::thread::sleep(THROTTLE_PAUSE);
    }
}

/// Emit an empty-graph job's answer directly (no GPU work needed). A job
/// past `kernel`'s read cap or the sweep limit is refused as capacity, as
/// the direct path refuses it.
pub(crate) fn answer_empty(out: &Sender<StreamResult>, job: StreamJob, kernel: Kernel) {
    let reads = job.params.num_reads.max(1);
    let outcome = if reads > sampler::kernel_max_reads(kernel)
        || job.params.num_sweeps > sampler::MAX_SWEEPS
    {
        Err(quip_solver_core::SampleError::Capacity)
    } else {
        Ok((0..reads)
            .map(|_| SamplerResult {
                spins: vec![],
                energy_milli: 0,
            })
            .collect())
    };
    if out
        .blocking_send(StreamResult {
            job_id: job.job_id,
            outcome: StreamOutcome::Completed(outcome),
            device_access_time_us: 0,
        })
        .is_err()
    {
        // consumer gone — nobody to tell
    }
}

/// Report a job abandoned because its watermark was cancelled. Produces no
/// `Result` upstream — the harness only refunds its credit — so the pipeline
/// keeps its depth for the live round.
fn send_cancelled(out: &Sender<StreamResult>, job: StreamJob) {
    if out
        .blocking_send(StreamResult {
            job_id: job.job_id,
            outcome: StreamOutcome::Cancelled,
            device_access_time_us: 0,
        })
        .is_err()
    {
        // consumer gone — nobody to tell
    }
}

pub(crate) fn send_reject(out: &Sender<StreamResult>, job: StreamJob, err: SampleError) {
    send_reject_with_time(out, job, err, 0);
}

fn send_reject_with_time(
    out: &Sender<StreamResult>,
    job: StreamJob,
    err: SampleError,
    device_access_time_us: u64,
) {
    if out
        .blocking_send(StreamResult {
            job_id: job.job_id,
            outcome: StreamOutcome::Completed(Err(err)),
            device_access_time_us,
        })
        .is_err()
    {
        // consumer gone — nobody to tell
    }
}

/// Pull the next non-empty, in-range job to seed a batch. Empty-graph jobs are
/// answered inline and oversized jobs rejected without occupying a batch slot.
///
/// [`Seed::Blocking`] waits for a job (returns `None` only on channel close);
/// [`Seed::NonBlocking`] returns `None` the moment no job is immediately
/// queued — the overlap path uses this so it never blocks while an in-flight
/// batch is un-harvested.
fn next_seed(ctx: &mut StreamCtx<'_>, seed: Seed) -> Option<StreamJob> {
    loop {
        let job = match ctx.pending.take() {
            Some(j) => j,
            None if seed == Seed::Blocking => ctx.jobs.blocking_recv()?,
            None => ctx.jobs.try_recv().ok()?,
        };
        // Drop abandoned watermarks before they reach the GPU: a reseed can
        // leave a full prefetch window of stale nonces queued, and computing
        // them would burn a dispatch on work the coordinator has moved past.
        if ctx.cancel.is_cancelled(job.watermark) {
            send_cancelled(ctx.out, job);
            continue;
        }
        if job.graph.num_nodes() == 0 {
            answer_empty(ctx.out, job, ctx.kernel);
            continue;
        }
        return Some(job);
    }
}

/// Collect jobs matching `key` into `matches` up to `cap - already` more
/// slots (the seed already occupies `already` of the batch). Drains what's
/// queued and briefly waits for a fuller batch. A topology/param mismatch is
/// stashed in `pending` to seed the next batch. Returns `false` once the
/// channel has closed.
///
/// `matches` does not include the seed: the seed stays borrowed by `key`
/// (edge list) for the duration of this call, then is prepended by the caller.
fn fill_batch(
    ctx: &mut StreamCtx<'_>,
    key: &BatchKey<'_>,
    matches: &mut Vec<StreamJob>,
    already: usize,
    cap: usize,
) -> bool {
    // Steady state: the previous batch's GPU time already filled the channel,
    // so try_recv drains a near-full batch immediately. The short idle wait
    // only matters at cold start.
    let hard_cap = Instant::now() + Duration::from_secs(2);
    let idle_timeout = Duration::from_millis(50);
    let mut last_arrival = Instant::now();
    let mut wide = key.wide;
    while matches.len() + already < cap && Instant::now() < hard_cap {
        match ctx.jobs.try_recv() {
            Ok(job) if ctx.cancel.is_cancelled(job.watermark) => send_cancelled(ctx.out, job),
            Ok(job) if job.graph.num_nodes() == 0 => answer_empty(ctx.out, job, ctx.kernel),
            Ok(job) if key.matches(&job, ctx.kernel) && joins(&mut wide, &job, ctx.kernel) => {
                matches.push(job);
                last_arrival = Instant::now();
            }
            Ok(job) => {
                // Different topology, params, or wide scale: next batch.
                *ctx.pending = Some(job);
                return true;
            }
            Err(TryRecvError::Empty) => {
                if last_arrival.elapsed() > idle_timeout {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(TryRecvError::Disconnected) => return false,
        }
    }
    true
}

/// One committed batch awaiting completion + harvest.
struct InFlight<B = sampler::EncodedBatch> {
    encoded: B,
    jobs: Vec<StreamJob>,
    /// The batch runs alone: the stream forms no second batch beside it.
    solo: bool,
    /// Sweeps each job anneals, for the stall watchdog's floor.
    total_sweeps: usize,
}

impl InFlight {
    fn commit_next(&mut self, cancel: &CancelToken) -> bool {
        self.encoded.commit_next(|| {
            self.jobs
                .iter()
                .any(|job| cancel.is_cancelled(job.watermark))
        })
    }
}

/// Drive the batched streaming loop for the lifetime of `jobs`.
///
/// Keep two batches in flight, with one committed chunk per batch. After each
/// chunk completes, check cancellation before submitting its successor. Batch
/// preparation and host scoring overlap the other batch's GPU execution.
pub fn run_stream(
    device: &MetalDevice,
    kernel: Kernel,
    mut jobs: Receiver<StreamJob>,
    out: &Sender<StreamResult>,
    gov: &dyn GpuGovernor,
    cancel: &CancelToken,
    stall: StallPolicy,
) {
    let mut pending: Option<StreamJob> = None;
    let mut ctx = StreamCtx {
        jobs: &mut jobs,
        out,
        pending: &mut pending,
        kernel,
        gov,
        cancel,
        solo_next: false,
        queue: None,
    };
    let mut watchdog = Watchdog::new(stall);

    // Each batch owns at most one committed chunk. Alternate batches so host
    // submission and scoring overlap the other batch's GPU execution.
    let mut inflight = std::collections::VecDeque::with_capacity(2);
    if let Some(batch) = form_and_commit(device, &mut ctx, Seed::Blocking) {
        inflight.push_back(batch);
        watchdog.start();
    }
    while let Some(current) = inflight.pop_front() {
        // Never wait for another seed while a batch holds coordinator credits.
        // During throttling, drain both batches before the next yield gate.
        if inflight.is_empty() && !current.solo && !ctx.gov.should_throttle() {
            if let Some(next) = form_and_commit(device, &mut ctx, Seed::NonBlocking) {
                inflight.push_back(next);
            }
        }
        let Some(mut current) = await_head(&mut watchdog, current, &mut inflight, &mut ctx) else {
            // The wedged command buffers stay on the old queue. New batches
            // commit on a fresh one, so they do not wait behind them.
            ctx.queue = Some(device.device.new_command_queue());
            if let Some(next) = form_and_commit(device, &mut ctx, Seed::Blocking) {
                inflight.push_back(next);
                watchdog.start();
            }
            continue;
        };
        if drain_if_closed(&mut watchdog, &current, &mut inflight, ctx.out, ctx.gov) {
            return;
        }
        if current.commit_next(ctx.cancel) {
            inflight.push_back(current);
        } else {
            ctx.gov
                .record_gpu_busy_us(finish_batch(current, ctx.out, ctx.cancel));
        }
        if inflight.is_empty() {
            if let Some(next) = form_and_commit(device, &mut ctx, Seed::Blocking) {
                inflight.push_back(next);
                watchdog.start();
            }
        }
    }
}

/// Collect the next batch and commit it to the GPU without waiting. With
/// [`Seed::Blocking`], waits for a seed and retries after rejecting a batch
/// or cancelling all its jobs. Returns `None` only when the job channel closes.
/// The non-blocking overlap path also returns `None` if no job is queued,
/// encoding fails, or cancellation empties the batch. The caller then finishes
/// the in-flight batch before retrying with a blocking seed.
fn form_and_commit(device: &MetalDevice, ctx: &mut StreamCtx<'_>, seed: Seed) -> Option<InFlight> {
    loop {
        if ctx.out.is_closed() {
            return None;
        }
        // A job that must run alone waits until no batch is in flight.
        if seed == Seed::NonBlocking && ctx.solo_next {
            return None;
        }
        // Yield before taking a seed, not after: once a job is dequeued it is ours
        // to answer, and holding it through a pause would stall the coordinator's
        // credit for no benefit.
        ctx.yield_gate();
        if ctx.out.is_closed() {
            return None;
        }
        let seed_job = next_seed(ctx, seed)?;
        ctx.solo_next = false;
        // Batch size follows the seed's read count: chromatic Gibbs spends
        // `num_reads` threadgroups per problem, so the same threadgroup budget is a
        // different number of problems at 64 reads than at 256.
        //
        // Scaled by the governor: the utilization ceiling, less any external load
        // while yielding. Sizing the dispatch is what actually shares the GPU —
        // a smaller grid leaves cores free for whoever else wants them, for the
        // whole duration of the dispatch rather than only in the gaps.
        let nominal = batch_size_for_reads(ctx.kernel, seed_job.params.num_reads);
        let cap = scale_budget(nominal, ctx.gov.budget_scale());
        // Fewer problems when one sweep of the whole batch, beside the other
        // batch in flight, would pass the chunk limit. The rest of the queue
        // waits for the next batches.
        let (cap, in_flight) = match sampler::one_sweep_problem_cap(
            &seed_job.graph,
            &seed_job.params,
            ctx.kernel,
            STREAM_IN_FLIGHT,
            cap,
        ) {
            Some(cap) => (cap, STREAM_IN_FLIGHT),
            // The seed fails beside a second batch. It waits for the batch in
            // flight to finish, then runs alone, and the admission refuses it
            // only if it fails alone, as `sample_ising` does.
            None if seed == Seed::NonBlocking => {
                *ctx.pending = Some(seed_job);
                ctx.solo_next = true;
                return None;
            }
            None => (1, 1),
        };
        // Keep `seed_job` live while `key` borrows its edge list; collect further
        // matches into a side vec, then assemble the full batch.
        let mut matches = Vec::with_capacity(cap.saturating_sub(1));
        {
            let key = BatchKey::from_job(&seed_job, ctx.kernel);
            fill_batch(ctx, &key, &mut matches, 1, cap);
        }
        let mut batch = Vec::with_capacity(matches.len() + 1);
        batch.push(seed_job);
        batch.append(&mut matches);

        // Last checkpoint before the GPU commits: filling a batch can take up to
        // `hard_cap`, and a `Cancel` arriving in that window would otherwise buy a
        // full dispatch of abandoned work. Re-check every job now that the batch is
        // final. Each chunk also checks cancellation immediately before commit.
        if batch.iter().any(|j| ctx.cancel.is_cancelled(j.watermark)) {
            let (live, stale): (Vec<StreamJob>, Vec<StreamJob>) = batch
                .into_iter()
                .partition(|j| !ctx.cancel.is_cancelled(j.watermark));
            for job in stale {
                send_cancelled(ctx.out, job);
            }
            batch = live;
            if batch.is_empty() {
                if seed == Seed::NonBlocking {
                    return None;
                }
                continue;
            }
        }

        // Scope `graphs` so its borrow of `batch` ends before `batch` moves.
        if ctx.out.is_closed() {
            return None;
        }
        let encoded = {
            let problems: Vec<_> = batch.iter().map(|j| (&j.graph, &j.params)).collect();
            sampler::encode_batch(device, &problems, ctx.kernel, in_flight)
        };
        match encoded {
            Ok(mut enc) => {
                if ctx.out.is_closed() {
                    return None;
                }
                if let Some(queue) = &ctx.queue {
                    enc.set_queue(queue);
                }
                tracing::debug!(
                    batch = batch.len(),
                    ladders = distinct_ladders(&batch),
                    cap,
                    chunks = enc.chunk_count(),
                    seed = ?seed,
                    "prepared batch"
                );
                let total_sweeps = total_sweeps(&batch[0].params);
                let mut inflight = InFlight {
                    encoded: enc,
                    jobs: batch,
                    solo: in_flight == 1,
                    total_sweeps,
                };
                inflight.commit_next(ctx.cancel);
                return Some(inflight);
            }
            Err(e) => {
                // Every job in a batch shares the encode inputs that can be
                // refused for size (the batch key holds the topology and
                // `num_sweeps`), so a capacity refusal applies to all of them
                // alike — reject the batch with the condition the
                // failure actually carries rather than a blanket `DeviceFault`.
                let err = e.to_sample_error();
                tracing::error!(error = %e, ?err, "metal batch encode failed");
                for job in batch {
                    send_reject(ctx.out, job, err.clone());
                }
            }
        }
        if seed == Seed::NonBlocking {
            return None;
        }
    }
}

/// Wait on a committed batch, then host-score (rayon) and emit one result per
/// job. `device_access_time_us` is the true GPU execution time
/// (`GPUEndTime - GPUStartTime`), not the wall clock — the wall includes this
/// batch's overlap with host work on either side.
fn finish_batch(inflight: InFlight, out: &Sender<StreamResult>, cancel: &CancelToken) -> u64 {
    let InFlight { encoded, jobs, .. } = inflight;

    encoded.wait_until_completed();
    let device_access_time_us = encoded.gpu_time_us();
    // The watchdog judges a single command buffer, not the batch, so the max is
    // the number that matters for staying alive.
    tracing::debug!(
        chunks = encoded.committed_chunks(),
        max_chunk_ms = encoded.max_chunk_us() / 1000,
        total_ms = device_access_time_us / 1000,
        "batch complete"
    );

    if let Some(status) = encoded.failed_status() {
        tracing::error!(
            ?status,
            chunks = encoded.chunk_count(),
            "metal batch command buffer did not complete"
        );
        // A command buffer that did not complete (device reset, kernel fault,
        // GPU watchdog timeout) is a state this backend will not recover from
        // on its own — `DeviceFault`, not a transient per-job reject, so the
        // session ends for a supervisor restart. Mirrors `sample_ising`'s
        // identical check on the synchronous path.
        let err = SampleError::DeviceFault(format!(
            "metal command buffer did not complete: status {status:?}"
        ));
        for job in jobs {
            send_reject(out, job, err.clone());
        }
        // A failed batch still occupied the device; report it or the governor
        // would read the failure as idle time and size the next batch up.
        return device_access_time_us;
    }

    if jobs.iter().any(|job| cancel.is_cancelled(job.watermark)) {
        for job in jobs {
            // Every job has the same watermark, so partial state is discarded
            // without changing the layout or RNG identity of a live job.
            let _ = out.blocking_send(StreamResult {
                job_id: job.job_id,
                outcome: StreamOutcome::Cancelled,
                device_access_time_us,
            });
        }
        return device_access_time_us;
    }

    let per_problem = {
        let graphs: Vec<&IsingGraph> = jobs.iter().map(|j| &j.graph).collect();
        sampler::harvest_batch(&encoded, &graphs)
    };
    let per_problem = match per_problem {
        Ok(p) => p,
        Err(e) => {
            tracing::error!(error = %e, "metal batch harvest failed");
            let err = e.to_sample_error();
            for job in jobs {
                send_reject(out, job, err.clone());
            }
            return device_access_time_us;
        }
    };

    for (job, results) in jobs.into_iter().zip(per_problem) {
        let take = job.params.num_reads.max(1);
        let outcome = StreamOutcome::Completed(Ok(results
            .into_iter()
            .take(take)
            .collect::<Vec<SamplerResult>>()));
        if out
            .blocking_send(StreamResult {
                job_id: job.job_id,
                outcome,
                device_access_time_us,
            })
            .is_err()
        {
            break; // consumer gone
        }
    }
    device_access_time_us
}

/// Host scoring threads per completed job, from `QUIP_SCORE_THREADS`.
///
/// Ported from quip-solver-cuda 02a9597, src/streaming.rs:349-367, where the
/// single sampler thread scored every read serially and capped a fast
/// kernel at about 20 jobs per second with the GPU idle between batches.
/// Four is the default rather than `available_parallelism` because a CPU
/// miner often shares the host.
fn score_threads_from(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(4)
}

/// [`score_threads_from`] over the real environment, read once.
pub(crate) fn score_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| score_threads_from(std::env::var("QUIP_SCORE_THREADS").ok().as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use quip_solver_core::SampleParams;

    #[test]
    fn score_threads_default_and_parse() {
        assert_eq!(score_threads_from(None), 4);
        assert_eq!(score_threads_from(Some("2")), 2);
        assert_eq!(
            score_threads_from(Some("0")),
            4,
            "zero threads is not a thing"
        );
        assert_eq!(score_threads_from(Some("many")), 4);
        assert_eq!(score_threads_from(Some("")), 4);
    }

    fn params(num_reads: usize, num_sweeps: usize, sweeps_per_beta: usize) -> SampleParams {
        SampleParams {
            num_reads,
            num_sweeps,
            sweeps_per_beta,
            schedule: quip_solver_core::BetaSchedule::Geometric,
            beta_range: None,
            seed: 0,
            ..Default::default()
        }
    }

    fn job(
        job_id: &[u8],
        graph: IsingGraph,
        num_reads: usize,
        num_sweeps: usize,
        sweeps_per_beta: usize,
    ) -> StreamJob {
        StreamJob {
            job_id: job_id.to_vec(),
            graph,
            params: params(num_reads, num_sweeps, sweeps_per_beta),
            // generation 0 maps to watermark None (never cancelled), the same
            // rule `quip-solver-core`'s `prepare_job` applies on the real path.
            watermark: None,
        }
    }

    /// Each problem of a batch runs its own ladder, so jobs that differ only
    /// in their range or schedule kind share a batch: an explicit range
    /// beside a derived one, a linear and a geometric ladder with equal
    /// endpoints, and two models of one coefficient step whose derived
    /// ranges differ. A `Float32` ladder the encoder refuses runs apart.
    #[test]
    fn jobs_on_different_ladders_share_a_batch() {
        let ring = |j: [f64; 4]| {
            IsingGraph::new(
                vec![0.0; 4],
                j.to_vec(),
                vec![(0, 1), (1, 2), (2, 3), (3, 0)],
            )
        };
        let quarter = ring([-0.25; 4]);
        let mixed = ring([-0.25, 0.75, -0.25, 0.75]);
        assert_ne!(
            default_ising_beta_range(&quarter),
            default_ising_beta_range(&mixed)
        );
        let hot = {
            let mut j = job(b"hot", quarter.clone(), 16, 64, 1);
            j.params.beta_range = Some((1e-4, 2e-4));
            j
        };
        let ranged = |schedule| {
            let mut j = job(b"ranged", quarter.clone(), 16, 64, 1);
            j.params.beta_range = Some((0.1, 5.0));
            j.params.schedule = schedule;
            j
        };
        let float = |range| {
            let mut j = job(b"float", ring([-1.0; 4]), 16, 64, 1);
            j.graph.h[0] = 0.0005;
            j.params.beta_range = range;
            j
        };
        let cases = [
            (
                "explicit beside derived",
                job(b"derived", quarter.clone(), 16, 64, 1),
                hot,
                true,
            ),
            (
                "linear beside geometric",
                ranged(quip_solver_core::BetaSchedule::Geometric),
                ranged(quip_solver_core::BetaSchedule::Linear),
                true,
            ),
            (
                "two derived ranges of one step",
                job(b"quarter", quarter.clone(), 16, 64, 1),
                job(b"mixed", mixed, 16, 64, 1),
                true,
            ),
            (
                "a refused Float32 ladder",
                float(None),
                float(Some((0.1, 1e39))),
                false,
            ),
        ];
        for (name, first, second, shares) in &cases {
            for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
                let key = BatchKey::from_job(first, kernel);
                let mut wide = key.wide;
                assert_eq!(
                    key.matches(second, kernel) && joins(&mut wide, second, kernel),
                    *shares,
                    "{name}: {kernel:?}"
                );
            }
        }
    }

    #[test]
    fn batch_key_separates_cancellation_watermarks() {
        let graph = IsingGraph::new(vec![0.0], vec![], vec![]);
        let mut first = job(b"first", graph.clone(), 32, 4, 1);
        first.watermark = Some(1);
        let mut second = job(b"second", graph, 32, 4, 1);
        second.watermark = Some(2);
        assert!(!BatchKey::from_job(&first, Kernel::Sa).matches(&second, Kernel::Sa));
        second.watermark = None;
        assert!(!BatchKey::from_job(&first, Kernel::Sa).matches(&second, Kernel::Sa));
        second.watermark = Some(1);
        assert!(BatchKey::from_job(&first, Kernel::Sa).matches(&second, Kernel::Sa));
    }

    #[test]
    fn cancelling_inflight_batch_refunds_each_job_and_accounts_for_executed_work() {
        let device = MetalDevice::open(0).unwrap();
        let graph = IsingGraph::new(vec![1.0; 1024], vec![], vec![]);
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            for committed in [false, true] {
                let mut first = job(b"first", graph.clone(), 128, 65536, 1);
                first.watermark = Some(1);
                let mut second = job(b"second", graph.clone(), 128, 65536, 1);
                second.watermark = Some(1);
                let encoded = sampler::encode_batch(
                    &device,
                    &[
                        (&first.graph, &first.params),
                        (&second.graph, &second.params),
                    ],
                    kernel,
                    2,
                )
                .unwrap();
                assert!(encoded.chunk_count() > 1);
                let mut inflight = InFlight {
                    encoded,
                    jobs: vec![first, second],
                    solo: false,
                    total_sweeps: 65536,
                };
                let cancel = CancelToken::default();
                if committed {
                    assert!(inflight.commit_next(&cancel));
                }
                cancel.cancel_through(1);
                inflight.encoded.wait_until_completed();
                assert!(!inflight.commit_next(&cancel));
                assert_eq!(inflight.encoded.committed_chunks(), usize::from(committed));
                let expected_time = inflight.encoded.gpu_time_us();
                assert_eq!(expected_time > 0, committed);
                let (out, mut results) = tokio::sync::mpsc::channel(4);
                assert_eq!(finish_batch(inflight, &out, &cancel), expected_time);
                for id in [b"first".as_slice(), b"second".as_slice()] {
                    let result = results.try_recv().unwrap();
                    assert_eq!(result.job_id, id);
                    assert!(matches!(result.outcome, StreamOutcome::Cancelled));
                    assert_eq!(result.device_access_time_us, expected_time);
                }
                assert!(matches!(results.try_recv(), Err(TryRecvError::Empty)));
            }
        }
    }

    #[test]
    fn run_stream_cancels_a_committed_batch_and_completes_the_live_watermark() {
        struct CancelOnSecondBatch {
            cancel: CancelToken,
            batches: std::cell::Cell<usize>,
            busy_us: std::cell::Cell<u64>,
        }
        impl GpuGovernor for CancelOnSecondBatch {
            fn should_throttle(&self) -> bool {
                false
            }
            fn budget_scale(&self) -> f64 {
                self.batches.set(self.batches.get() + 1);
                if self.batches.get() == 2 {
                    // The stream commits the first chunk before collecting
                    // this batch, so cancellation exercises the resume path.
                    self.cancel.cancel_through(1);
                }
                1.0
            }
            fn record_gpu_busy_us(&self, us: u64) {
                self.busy_us.set(self.busy_us.get() + us);
            }
        }
        let device = MetalDevice::open(0).unwrap();
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let graph = IsingGraph::new(vec![1.0; 1024], vec![], vec![]);
            let mut stale = job(b"stale", graph.clone(), 128, 65536, 1);
            stale.watermark = Some(1);
            let mut live = job(b"live", graph, 32, 1, 1);
            live.watermark = Some(2);
            let (job_tx, job_rx) = tokio::sync::mpsc::channel(4);
            job_tx.blocking_send(stale).unwrap();
            job_tx.blocking_send(live).unwrap();
            drop(job_tx);
            let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(4);
            let cancel = CancelToken::default();
            let gov = CancelOnSecondBatch {
                cancel: cancel.clone(),
                batches: std::cell::Cell::new(0),
                busy_us: std::cell::Cell::new(0),
            };
            run_stream(
                &device,
                kernel,
                job_rx,
                &out_tx,
                &gov,
                &cancel,
                StallPolicy::default(),
            );
            let stale = out_rx.try_recv().unwrap();
            assert_eq!(stale.job_id, b"stale");
            assert!(matches!(stale.outcome, StreamOutcome::Cancelled));
            assert!(stale.device_access_time_us > 0);
            let live = out_rx.try_recv().unwrap();
            assert_eq!(live.job_id, b"live");
            let StreamOutcome::Completed(Ok(samples)) = live.outcome else {
                panic!("live watermark did not complete");
            };
            assert_eq!(samples.len(), 32);
            assert!(samples.iter().all(|sample| sample.spins.len() == 1024));
            assert_eq!(
                gov.busy_us.get(),
                stale.device_access_time_us + live.device_access_time_us
            );
            assert!(matches!(out_rx.try_recv(), Err(TryRecvError::Empty)));
        }
    }

    /// A queue of jobs that pass alone but not in one full batch runs in
    /// several capped batches, and no job is rejected: 240 SA jobs of 4,593
    /// nodes, mean degree 150 and 256 reads. Run:
    /// `cargo test --release --lib a_queue_past_one_sweep -- --ignored`.
    #[test]
    #[ignore = "seconds of device time and host scoring; see the doc comment"]
    fn a_queue_past_one_sweep_runs_in_several_batches() {
        struct CountBatches(std::cell::Cell<usize>);
        impl GpuGovernor for CountBatches {
            fn should_throttle(&self) -> bool {
                false
            }
            fn budget_scale(&self) -> f64 {
                self.0.set(self.0.get() + 1);
                1.0
            }
            fn record_gpu_busy_us(&self, _: u64) {}
        }
        let n = sampler::kernel_max_nodes(Kernel::Sa);
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| (1..=75).map(move |k| (u, (u + k) % n)))
            .collect();
        let j: Vec<f64> = (0..edges.len())
            .map(|k| if k % 2 == 0 { 1.3 } else { -0.127 })
            .collect();
        let graph = IsingGraph::new(vec![0.0; n], j, edges);
        let jobs = 240;
        let (job_tx, job_rx) = tokio::sync::mpsc::channel(jobs);
        for index in 0..jobs {
            let id = format!("job-{index}");
            job_tx
                .blocking_send(job(id.as_bytes(), graph.clone(), 256, 2, 1))
                .unwrap();
        }
        drop(job_tx);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(jobs);
        let gov = CountBatches(std::cell::Cell::new(0));
        let device = MetalDevice::open(0).unwrap();
        run_stream(
            &device,
            Kernel::Sa,
            job_rx,
            &out_tx,
            &gov,
            &CancelToken::default(),
            StallPolicy::default(),
        );
        let mut completed = 0;
        while let Ok(result) = out_rx.try_recv() {
            let StreamOutcome::Completed(Ok(samples)) = result.outcome else {
                panic!(
                    "{:?} was not completed",
                    String::from_utf8_lossy(&result.job_id)
                );
            };
            assert_eq!(samples.len(), 256);
            completed += 1;
        }
        assert_eq!(completed, jobs);
        // One `budget_scale` call per formed batch. The cap depends on the
        // host's core count, so the count comes from the same function.
        let params = params(256, 2, 1);
        let nominal = batch_size_for_reads(Kernel::Sa, 256);
        let cap =
            sampler::one_sweep_problem_cap(&graph, &params, Kernel::Sa, STREAM_IN_FLIGHT, nominal)
                .unwrap();
        assert!(cap < jobs, "{cap}");
        assert_eq!(gov.0.get(), jobs.div_ceil(cap), "cap {cap}");
        // The stream exposes no per-chunk timings, only each job's share of
        // its batch's GPU time, so this test cannot check the longest chunk.
        // `the_stream_cap_splits_a_batch_whose_jobs_pass_alone` checks that a
        // batch at the cap passes the one-sweep admission.
    }

    /// A Gibbs job that fails beside a second batch in flight but passes
    /// alone (4,800 nodes, mean degree 1,200, 256 reads) waits for the batch
    /// in flight, runs as the only batch, and completes. The job after it
    /// streams as before.
    #[test]
    #[cfg_attr(
        not(feature = "long-tests"),
        ignore = "over 10 s in a debug build: run with --features long-tests"
    )]
    fn a_job_that_passes_only_alone_runs_as_the_only_batch() {
        let n = sampler::kernel_max_nodes(Kernel::Gibbs);
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| (1..=600).map(move |k| (u, (u + k) % n)))
            .collect();
        let j: Vec<f64> = (0..edges.len())
            .map(|k| if k % 2 == 0 { 1.3 } else { -0.127 })
            .collect();
        let dense = IsingGraph::new(vec![0.0; n], j, edges);
        let small = IsingGraph::new(vec![1.0; 1024], vec![], vec![]);
        let (job_tx, job_rx) = tokio::sync::mpsc::channel(3);
        job_tx
            .blocking_send(job(b"before", small.clone(), 64, 64, 1))
            .unwrap();
        job_tx
            .blocking_send(job(b"alone", dense, 256, 4, 1))
            .unwrap();
        job_tx
            .blocking_send(job(b"after", small, 64, 32, 1))
            .unwrap();
        drop(job_tx);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(3);
        let device = MetalDevice::open(0).unwrap();
        run_stream(
            &device,
            Kernel::Gibbs,
            job_rx,
            &out_tx,
            &NoGovernor,
            &CancelToken::default(),
            StallPolicy::default(),
        );
        for (id, reads) in [(&b"before"[..], 64), (b"alone", 256), (b"after", 64)] {
            let result = out_rx.try_recv().unwrap();
            assert_eq!(result.job_id, id);
            let StreamOutcome::Completed(Ok(samples)) = result.outcome else {
                panic!("{} was not completed", String::from_utf8_lossy(id));
            };
            assert_eq!(samples.len(), reads);
        }
        assert!(matches!(out_rx.try_recv(), Err(TryRecvError::Empty)));
    }

    #[test]
    fn closed_result_channel_does_not_dispatch_queued_jobs() {
        struct NoDispatch;
        impl GpuGovernor for NoDispatch {
            fn should_throttle(&self) -> bool {
                panic!("closed result channel must stop before the dispatch gate");
            }
            fn budget_scale(&self) -> f64 {
                panic!("closed result channel must not form a batch");
            }
            fn record_gpu_busy_us(&self, _: u64) {
                panic!("no GPU work should run");
            }
        }
        let device = MetalDevice::open(0).unwrap();
        let (job_tx, job_rx) = tokio::sync::mpsc::channel(1);
        job_tx
            .blocking_send(job(
                b"queued",
                IsingGraph::new(vec![1.0], vec![], vec![]),
                128,
                16384,
                1,
            ))
            .unwrap();
        let (out_tx, out_rx) = tokio::sync::mpsc::channel(1);
        drop(out_rx);
        run_stream(
            &device,
            Kernel::Msa,
            job_rx,
            &out_tx,
            &NoDispatch,
            &CancelToken::default(),
            StallPolicy::default(),
        );
        assert!(job_tx.is_closed());
    }

    /// A dispatch must never scale to zero problems: an empty batch makes no
    /// progress and never frees the coordinator's credit.
    #[test]
    fn scale_budget_never_reaches_zero() {
        assert_eq!(scale_budget(4, 0.0), 1);
        assert_eq!(scale_budget(1, 0.5), 1);
        assert_eq!(scale_budget(0, 1.0), 1);
    }

    #[test]
    fn scale_budget_halves_and_saturates() {
        assert_eq!(scale_budget(240, 0.5), 120);
        assert_eq!(scale_budget(240, 0.8), 192);
        // At or above 1.0 the nominal budget passes through untouched.
        assert_eq!(scale_budget(240, 1.0), 240);
        assert_eq!(scale_budget(240, 2.0), 240);
        // A NaN scale (impossible from the governor, but the cast would be UB)
        // degrades to the nominal budget rather than poisoning the batch size.
        assert_eq!(scale_budget(240, f64::NAN), 240);
    }

    /// Governor stub: never throttles, never scales. Keeps the batch-forming
    /// tests measuring batching logic rather than governor state.
    struct NoGovernor;

    impl GpuGovernor for NoGovernor {
        fn should_throttle(&self) -> bool {
            false
        }
        fn budget_scale(&self) -> f64 {
            1.0
        }
        fn record_gpu_busy_us(&self, _us: u64) {}
    }

    fn ring4() -> IsingGraph {
        IsingGraph::new(
            vec![1.0, -1.0, 0.0, 1.0],
            vec![1.0, -1.0, 1.0, -1.0],
            vec![(0, 1), (1, 2), (2, 3), (3, 0)],
        )
    }

    /// A job with the batch's shared beta range, which the default range of
    /// these models would otherwise keep apart.
    fn ranged(id: &[u8], graph: IsingGraph, sweeps: usize) -> StreamJob {
        let mut j = job(id, graph, 32, sweeps, 1);
        j.params.beta_range = Some((0.1, 4.0));
        j
    }

    /// A wide job joins a batch only while the batch keeps one scale that
    /// holds every field, so neither job runs on Float32.
    #[test]
    fn wide_jobs_of_different_scales_take_separate_batches() {
        let edges = vec![(0, 1)];
        let whole = ranged(
            b"whole",
            IsingGraph::new(vec![0.0; 2], vec![300_000.0], edges.clone()),
            8,
        );
        let milli = ranged(
            b"milli",
            IsingGraph::new(vec![0.0; 2], vec![0.001], edges.clone()),
            8,
        );
        let again = ranged(
            b"again",
            IsingGraph::new(vec![0.0; 2], vec![-300_000.0], edges),
            8,
        );
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let key = BatchKey::from_job(&whole, kernel);
            assert!(key.matches(&milli, kernel), "{kernel:?}");
            let mut wide = key.wide;
            assert!(!joins(&mut wide, &milli, kernel), "{kernel:?}");
            assert!(joins(&mut wide, &again, kernel), "{kernel:?}");
        }
        // Two sparse rings that each qualify for weighted F32 alone, yet whose
        // combined milli scale pushes the first ring's flip bound above 2^24
        // (forcing I32 for both). Neither may change arithmetic because of its
        // neighbour.
        let ring_edges = vec![(0, 1), (1, 2), (2, 3), (3, 0)];
        let big_ring = ranged(
            b"big-ring",
            IsingGraph::new(vec![10_000.0; 4], vec![10_000.0; 4], ring_edges.clone()),
            8,
        );
        let small_ring = ranged(
            b"small-ring",
            IsingGraph::new(vec![0.001; 4], vec![0.002; 4], ring_edges.clone()),
            8,
        );
        // Same milli scale (1), yet different MSA weighted lanes (F32 vs I32).
        let same_scale_i32 = ranged(
            b"same-scale-i32",
            IsingGraph::new(vec![10_000.001; 4], vec![10_000.0; 4], ring_edges),
            8,
        );
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let key = BatchKey::from_job(&big_ring, kernel);
            assert!(key.matches(&small_ring, kernel), "{kernel:?}");
            let mut wide = key.wide;
            assert!(
                !joins(&mut wide, &small_ring, kernel),
                "{kernel:?}: two rings of different scale must not share a batch"
            );
        }
        let key = BatchKey::from_job(&small_ring, Kernel::Msa);
        assert!(key.matches(&same_scale_i32, Kernel::Msa));
        let mut wide = key.wide;
        assert!(
            !joins(&mut wide, &same_scale_i32, Kernel::Msa),
            "MSA F32 and I32 jobs at the same scale must not share a batch"
        );
    }

    #[test]
    fn run_stream_runs_mixed_wide_scales_exactly() {
        let device = MetalDevice::open(0).unwrap();
        let edges = vec![(0, 1)];
        let whole = IsingGraph::new(vec![0.0; 2], vec![300_000.0], edges.clone());
        let milli = IsingGraph::new(vec![0.0; 2], vec![0.001], edges);
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let (job_tx, job_rx) = tokio::sync::mpsc::channel(2);
            let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(2);
            job_tx
                .blocking_send(ranged(b"whole", whole.clone(), 32))
                .unwrap();
            job_tx
                .blocking_send(ranged(b"milli", milli.clone(), 32))
                .unwrap();
            drop(job_tx);
            run_stream(
                &device,
                kernel,
                job_rx,
                &out_tx,
                &NoGovernor,
                &CancelToken::default(),
                StallPolicy::default(),
            );
            drop(out_tx);
            for (id, graph) in [(b"whole".as_slice(), &whole), (b"milli".as_slice(), &milli)] {
                let r = out_rx.blocking_recv().expect("a result");
                assert_eq!(r.job_id, id, "{kernel:?}");
                let StreamOutcome::Completed(Ok(reads)) = r.outcome else {
                    panic!("{kernel:?}: {:?} did not complete", r.job_id);
                };
                for read in &reads {
                    let want =
                        crate::sampler::energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
                    assert_eq!(read.energy_milli, want, "{kernel:?}");
                }
            }
        }
        // Stream the two-ring pair together on MSA and verify each returns
        // identical reads to running alone (neither switched from F32 to I32).
        let ring_edges = vec![(0, 1), (1, 2), (2, 3), (3, 0)];
        let big_ring = IsingGraph::new(vec![10_000.0; 4], vec![10_000.0; 4], ring_edges.clone());
        let small_ring = IsingGraph::new(vec![0.001; 4], vec![0.002; 4], ring_edges);
        let big_job = ranged(b"big", big_ring.clone(), 32);
        let small_job = ranged(b"small", small_ring.clone(), 32);
        let solo_big =
            sampler::sample_ising(&device, &big_ring, &big_job.params, Kernel::Msa).unwrap();
        let solo_small =
            sampler::sample_ising(&device, &small_ring, &small_job.params, Kernel::Msa).unwrap();
        let (job_tx, job_rx) = tokio::sync::mpsc::channel(2);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(2);
        job_tx.blocking_send(big_job).unwrap();
        job_tx.blocking_send(small_job).unwrap();
        drop(job_tx);
        run_stream(
            &device,
            Kernel::Msa,
            job_rx,
            &out_tx,
            &NoGovernor,
            &CancelToken::default(),
            StallPolicy::default(),
        );
        drop(out_tx);
        for (id, expected) in [(b"big".as_slice(), &solo_big), (b"small", &solo_small)] {
            let r = out_rx.blocking_recv().expect("a ring result");
            assert_eq!(r.job_id, id);
            let StreamOutcome::Completed(Ok(reads)) = r.outcome else {
                panic!("{:?} did not complete", r.job_id);
            };
            assert_eq!(
                &reads, expected,
                "{:?} changed arithmetic when queued beside a different-scale ring",
                r.job_id
            );
        }
    }

    #[test]
    fn batch_key_matches_identical_job() {
        let j = job(b"a", ring4(), 16, 64, 1);
        let key = BatchKey::from_job(&j, Kernel::Sa);
        assert!(key.matches(&j, Kernel::Sa));
    }

    #[test]
    fn batch_key_rejects_different_edges() {
        let j = job(b"a", ring4(), 16, 64, 1);
        let key = BatchKey::from_job(&j, Kernel::Sa);
        let mut other = job(b"b", ring4(), 16, 64, 1);
        other.graph.edges = vec![(0, 1), (1, 2), (2, 3)].into(); // drop one edge
        assert!(!key.matches(&other, Kernel::Sa));
    }

    #[test]
    fn batch_key_separates_representations() {
        let ring = |scale: f64| {
            IsingGraph::new(
                vec![0.0; 4],
                vec![-scale; 4],
                vec![(0, 1), (1, 2), (2, 3), (3, 0)],
            )
        };
        let mut int8 = job(b"int8", ring(1.0), 16, 64, 1);
        let mut wide = job(b"wide", ring(0.5), 16, 64, 1);
        int8.watermark = None;
        wide.watermark = None;
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            assert!(!BatchKey::from_job(&int8, kernel).matches(&wide, kernel));
            assert!(BatchKey::from_job(&int8, kernel)
                .matches(&job(b"same", ring(1.0), 16, 64, 1), kernel));
        }
    }

    /// A batch whose committed chunk has retired, or never will.
    struct Fake {
        retired: bool,
        gpu_us: u64,
    }

    const WEDGED: Fake = Fake {
        retired: false,
        gpu_us: 0,
    };
    const RETIRED: Fake = Fake {
        retired: true,
        gpu_us: 0,
    };

    impl Pending for Fake {
        fn retired(&self) -> bool {
            self.retired
        }
        fn gpu_time_us(&self) -> u64 {
            self.gpu_us
        }
    }

    fn held(encoded: Fake, ids: &[&[u8]]) -> InFlight<Fake> {
        InFlight {
            encoded,
            jobs: ids.iter().map(|id| job(id, ring4(), 16, 64, 1)).collect(),
            solo: false,
            total_sweeps: 64,
        }
    }

    fn fast_stall() -> StallPolicy {
        StallPolicy {
            secs_per_sweep: 0.0004,
            floor_secs: Some(0.05),
        }
    }

    /// A batch whose chunk never retires trips the watchdog: every held job,
    /// in the head batch, behind it, and the solo job the stream already
    /// dequeued, is refused as `DeviceBusy`.
    #[test]
    fn stall_watchdog_rejects_held_jobs() {
        let mut watchdog = Watchdog::new(fast_stall());
        let (_job_tx, mut job_rx) = tokio::sync::mpsc::channel(1);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(8);
        let mut pending = Some(job(b"d", ring4(), 16, 64, 1));
        let cancel = CancelToken::default();
        let mut ctx = StreamCtx {
            jobs: &mut job_rx,
            out: &out_tx,
            pending: &mut pending,
            kernel: Kernel::Sa,
            gov: &NoGovernor,
            cancel: &cancel,
            solo_next: true,
            queue: None,
        };
        let mut behind = std::collections::VecDeque::from([held(
            Fake {
                retired: false,
                gpu_us: 567,
            },
            &[b"c"],
        )]);
        let started = Instant::now();
        let head = await_head(
            &mut watchdog,
            held(
                Fake {
                    retired: false,
                    gpu_us: 1_234,
                },
                &[b"a", b"b"],
            ),
            &mut behind,
            &mut ctx,
        );
        assert!(head.is_none());
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(behind.is_empty());
        assert!(!ctx.solo_next);
        assert!(pending.is_none());
        drop(out_tx);
        let mut rejected = Vec::new();
        while let Some(result) = out_rx.blocking_recv() {
            assert!(matches!(
                result.outcome,
                StreamOutcome::Completed(Err(SampleError::DeviceBusy))
            ));
            rejected.push((result.job_id, result.device_access_time_us));
        }
        assert_eq!(
            rejected,
            [
                (b"a".to_vec(), 1_234),
                (b"b".to_vec(), 1_234),
                (b"c".to_vec(), 567),
                (b"d".to_vec(), 0),
            ]
        );
    }

    /// A retired chunk passes the watchdog and keeps its batch.
    #[test]
    fn stall_watchdog_passes_a_retired_batch() {
        let mut watchdog = Watchdog::new(StallPolicy::default());
        let (_job_tx, mut job_rx) = tokio::sync::mpsc::channel(1);
        let (out_tx, _out_rx) = tokio::sync::mpsc::channel(1);
        let mut pending = None;
        let cancel = CancelToken::default();
        let mut ctx = StreamCtx {
            jobs: &mut job_rx,
            out: &out_tx,
            pending: &mut pending,
            kernel: Kernel::Sa,
            gov: &NoGovernor,
            cancel: &cancel,
            solo_next: false,
            queue: None,
        };
        let mut behind = std::collections::VecDeque::new();
        let head = await_head(&mut watchdog, held(RETIRED, &[b"a"]), &mut behind, &mut ctx);
        assert!(head.is_some());
    }

    /// After the receiver closes, a wedged batch behind a retired head does
    /// not hold the stream open past the watchdog's cutoff.
    #[test]
    fn closed_stream_leaves_a_wedged_batch_after_the_cutoff() {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut watchdog = Watchdog::new(fast_stall());
            let (out_tx, out_rx) = tokio::sync::mpsc::channel(1);
            let head = held(RETIRED, &[b"a"]);
            let mut behind = std::collections::VecDeque::from([held(WEDGED, &[b"b"])]);
            assert!(!drain_if_closed(
                &mut watchdog,
                &head,
                &mut behind,
                &out_tx,
                &NoGovernor,
            ));
            drop(out_rx);
            assert!(drain_if_closed(
                &mut watchdog,
                &head,
                &mut behind,
                &out_tx,
                &NoGovernor,
            ));
            assert!(behind.is_empty());
            let _ = done_tx.send(());
        });
        assert_eq!(done_rx.recv_timeout(Duration::from_secs(1)), Ok(()));
    }

    #[test]
    fn stall_floor_follows_sweeps_or_the_fixed_floor() {
        let policy = StallPolicy::default();
        assert_eq!(policy.floor(1_000), Duration::from_secs(600));
        assert_eq!(policy.floor(10_000_000), Duration::from_secs(4_000));
        let fixed = StallPolicy {
            floor_secs: Some(2.5),
            ..policy
        };
        assert_eq!(fixed.floor(10_000_000), Duration::from_millis(2_500));
        let floor = Duration::from_secs(600);
        assert_eq!(stall_cutoff(floor, Duration::from_secs(30)), floor);
        assert_eq!(
            stall_cutoff(floor, Duration::from_secs(300)),
            Duration::from_secs(1_200)
        );
    }

    #[test]
    fn stall_flags_parse_and_refuse_non_positive_seconds() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            stall: StallPolicy,
        }
        let parsed = Cli::try_parse_from(["miner"]).map(|cli| cli.stall).ok();
        assert_eq!(parsed, Some(StallPolicy::default()));
        let parsed = Cli::try_parse_from([
            "miner",
            "--stall-secs-per-sweep",
            "0.001",
            "--stall-floor-secs",
            "30",
        ])
        .map(|cli| cli.stall)
        .ok();
        assert_eq!(
            parsed,
            Some(StallPolicy {
                secs_per_sweep: 0.001,
                floor_secs: Some(30.0),
            })
        );
        for bad in ["0", "-1", "inf", "NaN"] {
            assert!(Cli::try_parse_from(["miner", "--stall-floor-secs", bad]).is_err());
            assert!(Cli::try_parse_from(["miner", "--stall-secs-per-sweep", bad]).is_err());
        }
    }

    #[test]
    fn batch_key_refuses_float32_coefficients_outside_the_device_range() {
        let valid = job(
            b"valid",
            IsingGraph::new(vec![0.0005, 0.0], vec![1.0], vec![(0, 1)]),
            16,
            64,
            1,
        );
        let invalid = job(
            b"invalid",
            IsingGraph::new(
                vec![f64::from(f32::MAX) * 2.0, 0.0],
                vec![1.0],
                vec![(0, 1)],
            ),
            16,
            64,
            1,
        );
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            assert!(representation(&valid, kernel).is_some(), "{kernel:?}");
            assert!(representation(&invalid, kernel).is_none(), "{kernel:?}");
            assert!(!BatchKey::from_job(&valid, kernel).matches(&invalid, kernel));
        }
    }

    #[test]
    fn batch_key_groups_msa_jobs_by_path_not_by_coefficients() {
        let ring = |j: f64| {
            IsingGraph::new(
                vec![0.0; 4],
                vec![j; 4],
                vec![(0, 1), (1, 2), (2, 3), (3, 0)],
            )
        };
        // One explicit range, so only the coefficient path can split them.
        let unit = |name: &[u8], j: f64| {
            let mut job = job(name, ring(j), 16, 64, 1);
            job.params.beta_range = Some((0.1, 5.0));
            job
        };
        fn key(j: &StreamJob) -> BatchKey<'_> {
            BatchKey::from_job(j, Kernel::Msa)
        }
        // Unit jobs of different signs share the unit kernel, and weighted
        // jobs of different weights share the weighted one.
        assert!(key(&unit(b"a", 1.0)).matches(&unit(b"b", -1.0), Kernel::Msa));
        assert!(key(&unit(b"c", 0.5)).matches(&unit(b"d", 2.0), Kernel::Msa));
        // A whole-unit weight of 2 is int8 for SA but weighted for MSA.
        assert!(!key(&unit(b"e", 1.0)).matches(&unit(b"f", 2.0), Kernel::Msa));
        assert!(!key(&unit(b"g", 1.0)).matches(&unit(b"h", 0.5), Kernel::Msa));
    }

    #[test]
    fn batch_key_rejects_different_n() {
        let j = job(b"a", ring4(), 16, 64, 1);
        let key = BatchKey::from_job(&j, Kernel::Sa);
        let other = job(
            b"b",
            IsingGraph::new(vec![0.0, 0.0], vec![-1.0], vec![(0, 1)]),
            16,
            64,
            1,
        );
        assert!(!key.matches(&other, Kernel::Sa));
    }

    #[test]
    fn batch_key_rejects_different_num_sweeps() {
        let j = job(b"a", ring4(), 16, 64, 1);
        let key = BatchKey::from_job(&j, Kernel::Sa);
        let other = job(b"b", ring4(), 16, 128, 1);
        assert!(!key.matches(&other, Kernel::Sa));
    }

    #[test]
    fn batch_key_keeps_the_requested_num_reads() {
        // A job past the cap does not share the batch of a job at the cap.
        let at_cap = job(b"a", ring4(), sampler::MAX_READS, 64, 1);
        let key = BatchKey::from_job(&at_cap, Kernel::Sa);
        assert_eq!(key.num_reads, sampler::MAX_READS);
        let over = job(b"b", ring4(), sampler::MAX_READS + 1, 64, 1);
        assert!(!key.matches(&over, Kernel::Sa));
    }

    #[test]
    fn batch_key_matches_zero_num_reads_via_clamp() {
        // 0 and 1 both clamp to 1.
        let j = job(b"a", ring4(), 0, 64, 1);
        let key = BatchKey::from_job(&j, Kernel::Sa);
        assert_eq!(key.num_reads, 1);
        let other = job(b"b", ring4(), 1, 64, 1);
        assert!(key.matches(&other, Kernel::Sa));
    }

    #[test]
    fn batch_key_matches_zero_sweeps_per_beta_via_max() {
        // 0 and 1 both become 1 via max(1).
        let j = job(b"a", ring4(), 16, 64, 0);
        let key = BatchKey::from_job(&j, Kernel::Sa);
        assert_eq!(key.sweeps_per_beta, 1);
        let other = job(b"b", ring4(), 16, 64, 1);
        assert!(key.matches(&other, Kernel::Sa));
    }

    #[test]
    fn threadgroup_budget_converts_to_problems_per_algorithm() {
        // Recompute the formula in-process rather than mutating the
        // environment (avoids cross-test races under `cargo test`).
        let cores = crate::iokit_gov::gpu_core_count()
            .unwrap_or(DEFAULT_GPU_CORES)
            .max(1);
        let env = std::env::var("QUIP_METAL_TG_PER_CORE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|m| m.is_finite() && *m > 0.0);

        // SA spends one threadgroup per problem, so problems == budget and the
        // batch does not shrink as reads grow.
        let sa_budget = ((cores as f64 * env.unwrap_or(SA_TG_PER_CORE)).round() as usize).max(1);
        assert_eq!(batch_size_for_reads(Kernel::Sa, 64), sa_budget);
        assert_eq!(batch_size_for_reads(Kernel::Sa, 256), sa_budget);

        // Chromatic Gibbs spends `num_reads` threadgroups per problem, so the
        // same budget buys 4x fewer problems at 4x the reads. This is the whole
        // point of budgeting in threadgroups: one constant, one meaning.
        if sampler::gibbs_node_parallel() {
            let g_budget =
                ((cores as f64 * env.unwrap_or(GIBBS_TG_PER_CORE)).round() as usize).max(1);
            assert_eq!(
                batch_size_for_reads(Kernel::Gibbs, 64),
                g_budget.div_ceil(64).max(1)
            );
            assert_eq!(
                batch_size_for_reads(Kernel::Gibbs, 256),
                g_budget.div_ceil(256).max(1)
            );
        }
        assert!(batch_size_for_reads(Kernel::Gibbs, 4096) >= 1, "never zero");

        // Multi-spin spends one threadgroup per 32-lane word, so 128 reads
        // cost four threadgroups per problem and 32 reads cost one.
        let m_budget = ((cores as f64 * env.unwrap_or(MSA_TG_PER_CORE)).round() as usize).max(1);
        assert_eq!(
            batch_size_for_reads(Kernel::Msa, 128),
            m_budget.div_ceil(4).max(1)
        );
        assert_eq!(batch_size_for_reads(Kernel::Msa, 32), m_budget);
        assert_eq!(
            batch_size_for_reads(Kernel::Msa, 256),
            m_budget.div_ceil(8).max(1)
        );
    }

    #[test]
    fn declared_width_uses_each_kernels_nominal_reads() {
        // The width is sized before any job arrives, from the smallest read
        // count the adapt envelope issues, so it follows the envelope.
        assert_eq!(
            nominal_reads(Kernel::Sa),
            crate::METAL_ADAPT.min_reads as usize
        );
        assert_eq!(
            nominal_reads(Kernel::Gibbs),
            crate::METAL_ADAPT.min_reads as usize
        );
        assert_eq!(
            nominal_reads(Kernel::Msa),
            crate::METAL_MSA_ADAPT.min_reads as usize
        );
        assert_eq!(nominal_reads(Kernel::Msa), 64);
        assert_eq!(
            declared_stream_width(Kernel::Msa),
            batch_size_for_reads(Kernel::Msa, 64) * 2 + crate::resident::PREP_BOUND
        );
    }

    /// The session keeps at most `stream_width` salts in flight. The resident
    /// runner holds two live slot pools plus `PREP_BOUND` jobs in preparation,
    /// so a narrower window leaves slots idle between salts.
    #[test]
    fn msa_width_covers_live_slots_and_preparation() {
        let batch = batch_size_for_reads(Kernel::Msa, nominal_reads(Kernel::Msa));
        assert_eq!(
            declared_stream_width(Kernel::Msa),
            2 * batch + crate::resident::PREP_BOUND
        );
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            assert_eq!(
                declared_stream_width(kernel),
                (batch_size_for_reads(kernel, nominal_reads(kernel)) * 2).max(1)
            );
        }
    }

    #[test]
    fn next_seed_answers_empty_graph() {
        let (job_tx, mut job_rx) = tokio::sync::mpsc::channel(4);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(4);
        let empty = job(b"empty", IsingGraph::new(vec![], vec![], vec![]), 3, 64, 1);
        job_tx.blocking_send(empty).unwrap();
        drop(job_tx);

        let mut pending = None;
        let mut ctx = StreamCtx {
            jobs: &mut job_rx,
            out: &out_tx,
            pending: &mut pending,
            kernel: Kernel::Sa,
            gov: &NoGovernor,
            cancel: &CancelToken::default(),
            solo_next: false,
            queue: None,
        };
        // Empty job is answered inline; channel then closes → None.
        assert!(next_seed(&mut ctx, Seed::Blocking).is_none());

        let Some(r) = out_rx.blocking_recv() else {
            assert_eq!("got", "empty-graph answer on out channel");
            return;
        };
        assert_eq!(r.job_id, b"empty");
        let StreamOutcome::Completed(Ok(reads)) = r.outcome else {
            assert_eq!("got", "Ok empty reads");
            return;
        };
        assert_eq!(reads.len(), 3);
        assert!(reads
            .iter()
            .all(|s| s.spins.is_empty() && s.energy_milli == 0));
        assert_eq!(r.device_access_time_us, 0);
    }

    /// The stream refuses a model the capacity model refuses, and the next
    /// job still completes. No tier holds a coupling to a node outside the
    /// model. A complete SA model past the old whole-sweep cap is
    /// admitted: its sweep splits into node blocks.
    #[test]
    fn run_stream_rejects_a_model_the_capacity_model_refuses() {
        let device = MetalDevice::open(0).unwrap();
        let outside = IsingGraph::new(vec![0.0, 0.0], vec![1.0], vec![(0, 5)]);
        let (job_tx, job_rx) = tokio::sync::mpsc::channel(2);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(2);
        job_tx
            .blocking_send(job(b"huge", outside, 64, 32, 1))
            .unwrap();
        job_tx
            .blocking_send(job(b"ring", ring4(), 64, 32, 1))
            .unwrap();
        drop(job_tx);
        run_stream(
            &device,
            Kernel::Sa,
            job_rx,
            &out_tx,
            &NoGovernor,
            &CancelToken::default(),
            StallPolicy::default(),
        );
        drop(out_tx);
        let rejected = out_rx.blocking_recv().expect("huge rejection");
        assert_eq!(rejected.job_id, b"huge");
        assert!(matches!(
            rejected.outcome,
            StreamOutcome::Completed(Err(SampleError::Capacity))
        ));
        let completed = out_rx.blocking_recv().expect("ring result after rejection");
        assert_eq!(completed.job_id, b"ring");
        assert!(matches!(completed.outcome, StreamOutcome::Completed(Ok(_))));
        assert!(out_rx.blocking_recv().is_none());
    }

    #[test]
    fn run_stream_continues_after_msa_degree_rejection() {
        let device = MetalDevice::open(0).unwrap();
        let (job_tx, job_rx) = tokio::sync::mpsc::channel(2);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(2);
        // Past the weighted lane's 62 neighbours, and a repeated coupler
        // keeps it off dense-matrix storage, so capacity on MSA.
        let leaves = crate::sampler::MSA_SPARSE_MAX_DEG;
        let star = IsingGraph::new(
            vec![0.0; leaves + 1],
            vec![1.0; leaves + 1],
            (1..=leaves)
                .map(|leaf| (0, leaf))
                .chain(std::iter::once((0, 1)))
                .collect(),
        );
        job_tx.blocking_send(job(b"star", star, 64, 32, 1)).unwrap();
        job_tx
            .blocking_send(job(b"ring", ring4(), 64, 32, 1))
            .unwrap();
        drop(job_tx);

        run_stream(
            &device,
            Kernel::Msa,
            job_rx,
            &out_tx,
            &NoGovernor,
            &CancelToken::default(),
            StallPolicy::default(),
        );
        drop(out_tx);

        let rejected = out_rx.blocking_recv().expect("star rejection");
        assert_eq!(rejected.job_id, b"star");
        assert!(matches!(
            rejected.outcome,
            StreamOutcome::Completed(Err(SampleError::Capacity))
        ));
        let completed = out_rx.blocking_recv().expect("ring result after rejection");
        assert_eq!(completed.job_id, b"ring");
        let StreamOutcome::Completed(Ok(reads)) = completed.outcome else {
            panic!("expected successful ring result");
        };
        assert_eq!(reads.len(), 64);
        assert!(out_rx.blocking_recv().is_none());
    }

    #[test]
    fn next_seed_nonblocking_empty_channel() {
        let (_job_tx, mut job_rx) = tokio::sync::mpsc::channel::<StreamJob>(1);
        let (out_tx, _out_rx) = tokio::sync::mpsc::channel(1);
        let mut pending = None;
        let mut ctx = StreamCtx {
            jobs: &mut job_rx,
            out: &out_tx,
            pending: &mut pending,
            kernel: Kernel::Sa,
            gov: &NoGovernor,
            cancel: &CancelToken::default(),
            solo_next: false,
            queue: None,
        };
        assert!(next_seed(&mut ctx, Seed::NonBlocking).is_none());
    }

    #[test]
    fn next_seed_returns_in_range_job() {
        let (job_tx, mut job_rx) = tokio::sync::mpsc::channel(4);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(4);
        let j = job(b"ok", ring4(), 8, 32, 1);
        job_tx.blocking_send(j).unwrap();
        drop(job_tx);

        let mut pending = None;
        let mut ctx = StreamCtx {
            jobs: &mut job_rx,
            out: &out_tx,
            pending: &mut pending,
            kernel: Kernel::Sa,
            gov: &NoGovernor,
            cancel: &CancelToken::default(),
            solo_next: false,
            queue: None,
        };
        let Some(got) = next_seed(&mut ctx, Seed::Blocking) else {
            assert_eq!("got", "in-range seed job");
            return;
        };
        assert_eq!(got.job_id, b"ok");
        assert_eq!(got.graph.num_nodes(), 4);
        // No reject / empty answer emitted.
        assert!(out_rx.try_recv().is_err());
    }

    // -----------------------------------------------------------------------
    // Property tests (proptest is a dev-dep; private fns are reachable here)
    // -----------------------------------------------------------------------

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 256,
            ..ProptestConfig::default()
        })]

        /// Floor of one problem: NaN, ±inf, 0, negatives, and all other scales.
        #[test]
        fn scale_budget_never_zero_for_any_f64(
            nominal in any::<usize>(),
            scale in proptest::num::f64::ANY
        ) {
            prop_assert!(
                scale_budget(nominal, scale) >= 1,
                "scale_budget({}, {:?}) returned 0",
                nominal,
                scale
            );
        }

        /// Problem batch size is always at least one, for any read count.
        #[test]
        fn batch_size_for_reads_never_zero(
            kernel in prop_oneof![Just(Kernel::Sa), Just(Kernel::Msa), Just(Kernel::Gibbs)],
            num_reads in any::<usize>()
        ) {
            prop_assert!(
                batch_size_for_reads(kernel, num_reads) >= 1,
                "batch_size_for_reads({:?}, {}) returned 0",
                kernel,
                num_reads
            );
        }
    }
}
