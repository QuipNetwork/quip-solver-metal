//! Launch the v0.2 Metal SA / Gibbs kernels and score with consensus energy.
//!
//! SA and Gibbs select int8 or integer-milli CSR by model representation.
//! Both use D-Wave incremental delta-energy SA or color-block Gibbs, with
//! bit-packed thread-local state on their sequential paths. The multi-spin kernel computes
//! energies on the device for whole-unit graphs, with one job in 1,000 audited
//! on the host. SA, Gibbs, and non-integer graphs are scored on the host with
//! [`quip_solver_core::quip_protocol::scoring::energy_milli`] (f64 consensus).
//!
//! # Batched dispatch (throughput)
//!
//! Int8 sequential SA and Gibbs use one threadgroup per problem and one thread
//! per read. Wide sequential SA and Gibbs pack reads into groups sized for the
//! pipeline, so one problem can occupy several groups. Chromatic Gibbs uses
//! one group per sample, while multi-spin SA uses one group per 32-read word.
//! The streaming loop batches problems to keep the GPU busy
//! ([`crate::streaming`]).
//!
//! `encode_batch` builds one batch's buffers and encodes the dispatch without
//! committing; `harvest_batch` reads the bit-packed samples per problem. The
//! synchronous [`sample_ising`] runs a single-problem batch and waits.

use quip_solver_core::{IsingGraph, SampleParams, SamplerResult};
use thiserror::Error;

/// Which GPU kernel a binary drives.
///
/// Distinct from [`quip_solver_core::Algorithm`], which does not have a
/// variant for every kernel. The crate keys pipelines, node caps, chunk
/// rates, and threadgroup budgets on `Kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// Metropolis simulated annealing, one thread per read
    /// (`kernels/sa.metal`, `pure_simulated_annealing`).
    Sa,
    /// Multi-spin coded simulated annealing: 32 replicas per `uint` word, one
    /// threadgroup per (problem, word) (`kernels/msa.metal`, `msa_anneal`).
    Msa,
    /// Chromatic heat-bath Gibbs, one threadgroup per sample
    /// (`kernels/gibbs.metal`, `block_gibbs_parallel` / `block_gibbs_sampler`).
    Gibbs,
}

use crate::capacity::{host_limits, DeviceLimits, ModelShape, MsaLane, Storage};
use crate::metal_device::PipelineId;
use crate::representation::{
    batch_wide_i8_scale, batch_wide_unit, classify, classify_msa, Representation,
};
use crate::topology::{fill_h_j, fill_h_j_float, fill_h_j_wide, SelfFeedingTopology};
use quip_solver_core::beta::default_ising_beta_range;
pub(crate) use quip_solver_core::quip_protocol::scoring::energy_milli;
use quip_solver_core::BetaSchedule;

/// Failure from a Metal sample attempt: capacity refusal or driver fault.
#[derive(Debug, Error)]
pub enum SampleError {
    /// Device open, kernel compile, or pipeline construction failed.
    #[error(transparent)]
    Metal(#[from] crate::metal_device::MetalError),
    /// Command buffer or buffer readback failed after a dispatch.
    #[error("Metal driver: {0}")]
    Driver(String),
    /// The job exceeds a fixed capacity of this backend (kernel node cap,
    /// `MAX_SWEEPS`). Distinct from [`Self::Driver`] because it maps to a
    /// different harness condition: `Capacity` tells the coordinator to route
    /// the job elsewhere, while [`Self::Driver`] and [`Self::Metal`] describe
    /// the device itself, not this one job's size.
    #[error("job exceeds Metal backend capacity: {0}")]
    TooLarge(String),
}

impl SampleError {
    /// Map to the harness's device-condition report
    /// ([`quip_solver_core::SampleError`], "Gotchas" in `MIGRATING.md`): a
    /// capacity refusal maps to `Capacity`. Everything else here — a kernel
    /// compile failure, a device reset, a GPU watchdog timeout, or an
    /// internal invariant violation — is a state this backend will not
    /// recover from without a restart, so it maps to `DeviceFault` rather
    /// than `DeviceBusy`. Reporting these as transient load (`OVERLOADED`
    /// pre-migration) is exactly the "wedged GPU forever" failure mode
    /// `MIGRATING.md` warns against: `DeviceBusy` invites the coordinator to
    /// keep sending jobs a broken device can never serve, where `DeviceFault`
    /// ends the session for a supervisor restart. Arms are listed explicitly
    /// so a new variant forces a decision rather than silently inheriting one.
    ///
    /// # Examples
    ///
    /// ```
    /// use quip_solver_metal::sampler::SampleError;
    /// use quip_solver_core::SampleError as HarnessSampleError;
    ///
    /// let err = SampleError::TooLarge("nodes > SA cap".into());
    /// assert_eq!(err.to_sample_error(), HarnessSampleError::Capacity);
    ///
    /// let err = SampleError::Driver("command buffer failed".into());
    /// assert!(matches!(err.to_sample_error(), HarnessSampleError::DeviceFault(_)));
    /// ```
    pub fn to_sample_error(&self) -> quip_solver_core::SampleError {
        match self {
            Self::TooLarge(_) => quip_solver_core::SampleError::Capacity,
            Self::Driver(msg) => quip_solver_core::SampleError::DeviceFault(msg.clone()),
            Self::Metal(e) => quip_solver_core::SampleError::DeviceFault(e.to_string()),
        }
    }
}

/// Largest `num_reads` an SA or Gibbs dispatch serves (mirrors CUDA). Also the
/// SA per-threadgroup thread count, well under
/// `maxTotalThreadsPerThreadgroup`. A multi-spin job serves up to
/// [`MSA_JOB_MAX_READS`] on every storage tier ([`max_storage_reads`]).
pub(crate) const MAX_READS: usize = 256;

/// Fixed threadgroup width of the cooperative dense-matrix multi-spin kernel
/// (`kernels/msa_dense.metal`): 256 threads (8 SIMD groups) per problem.
pub(crate) const MSA_MATRIX_THREADS: usize = 256;

/// The most reads one job of `kernel` gets on any storage: the cap
/// `Sampler::max_reads` reports.
pub(crate) const fn kernel_max_reads(kernel: Kernel) -> usize {
    match kernel {
        Kernel::Msa => MSA_JOB_MAX_READS,
        Kernel::Sa | Kernel::Gibbs => MAX_READS,
    }
}

/// The most reads one job of `kernel` gets on `storage`: [`MSA_JOB_MAX_READS`]
/// for every multi-spin storage tier (CSR and dense matrix), and [`MAX_READS`]
/// for SA and Gibbs.
pub(crate) const fn max_storage_reads(kernel: Kernel, storage: Storage) -> usize {
    match (kernel, storage) {
        (Kernel::Msa, Storage::Threadgroup | Storage::Spill | Storage::Dense) => MSA_JOB_MAX_READS,
        _ => MAX_READS,
    }
}

/// Apple GPU SIMD width (threads per simdgroup).
///
/// `num_reads` becomes the thread count of a threadgroup on the SA and
/// sequential-Gibbs kernels, so a count that is not a multiple of this leaves
/// lanes of the final simdgroup permanently idle — they are issued either way.
/// Measured at a constant total sample count, `reads = 16` (half a simdgroup)
/// costs ~20% against `reads = 64`.
pub(crate) const SIMD_WIDTH: usize = 32;

/// Round a job's `num_reads` up to a full simdgroup, capped at
/// [`MSA_JOB_MAX_READS`], the most any job gets. The capacity model refuses
/// a count past the cap of the job's kernel and storage
/// ([`max_storage_reads`]) before any dispatch, so an SA or Gibbs dispatch
/// never rounds past [`MAX_READS`].
///
/// The dispatch computes the rounded count; the extra samples are discarded
/// when the result is assembled — `streaming::finish_batch` on the batched path
/// and [`sample_ising`] on the synchronous one both truncate to the count the
/// job asked for — so this never changes what the coordinator sees.
/// It costs nothing: those lanes execute regardless of whether we use them.
/// Both caps are multiples of `SIMD_WIDTH`, so a cap cannot round back down
/// below the request.
pub(crate) fn simd_rounded_reads(num_reads: usize) -> usize {
    num_reads
        .clamp(1, MSA_JOB_MAX_READS)
        .div_ceil(SIMD_WIDTH)
        .saturating_mul(SIMD_WIDTH)
        .min(MSA_JOB_MAX_READS)
}

/// SA local-build `N` cap: `thread int8_t delta_energy[4593]` in
/// `kernels/sa.metal`. A larger model runs the `QUIP_SA_GLOBAL` build on the
/// batch path, with each read's state in device memory, so the advertised
/// node limit (`capacity::advertised_nodes`) is not bounded by this cap.
pub(crate) const SA_MAX_NODES: usize = 4593;
/// Gibbs threadgroup-build `N` cap: `threadgroup int8_t shared_state[4800]` of
/// the chromatic kernel and `thread int8_t packed_state[600]` (600*8) of the
/// sequential kernel in `kernels/gibbs.metal`. The batch path runs a larger
/// model on the chromatic kernel's spill build, which keeps the spins past
/// this prefix in device memory.
pub(crate) const GIBBS_MAX_NODES: usize = 4800;

/// Replicas per 32-bit word in `kernels/msa.metal`.
///
/// Equal to [`SIMD_WIDTH`], so [`simd_rounded_reads`] always yields whole
/// words and `words = num_reads / MSA_LANES` is exact.
pub(crate) const MSA_LANES: usize = 32;
const _: () = assert!(
    MSA_LANES == SIMD_WIDTH,
    "simd_rounded_reads must produce whole 32-lane multi-spin words"
);
/// Replicas per logical multi-spin word: CUDA's 64-bit word. The read limit
/// of a multi-spin job counts these words. Metal keeps 32-bit spin words, so
/// one logical word is two [`MSA_LANES`] words on the device.
const MSA_LOGICAL_LANES: usize = 64;

/// Most logical words per spin one multi-spin job runs on CSR storage
/// (CUDA's `MSA_SESSION_MAX_WORDS`): 32 device words of 32 lanes.
pub const MSA_SESSION_MAX_WORDS: usize = 16;

/// Most reads one multi-spin job gets on CSR storage (CUDA's
/// `MSA_JOB_MAX_READS`): [`MSA_SESSION_MAX_WORDS`] logical words. A job runs
/// the count it asks for where its footprint fits the device. Dense-matrix
/// storage, SA, and Gibbs stay at `MAX_READS`.
pub const MSA_JOB_MAX_READS: usize = MSA_LOGICAL_LANES * MSA_SESSION_MAX_WORDS;

/// Logical 64-lane words per spin that hold `reads` reads, rounded up to a
/// power of two as CUDA's `msa_words` rounds them. A job is within the
/// multi-spin limit while this is at most [`MSA_SESSION_MAX_WORDS`].
#[must_use]
pub fn msa_words(reads: usize) -> usize {
    reads
        .max(1)
        .div_ceil(MSA_LOGICAL_LANES)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
}

/// 1,024 threads split each colour class, bounded at dispatch by the pipeline's
/// `max_total_threads_per_threadgroup`. The persistent RNG buffer is sized by
/// that clamped width, not by this constant.
pub(crate) const MSA_THREADS: usize = 1024;
/// Fixed group width for wide node-parallel Gibbs RNG streams.
pub(crate) const WIDE_GIBBS_GROUP: usize = 128;

/// Wide SA work per spin update for chunk sizing, measured in
/// `docs/perf/2026-10-11-wide-path.md`.
const WIDE_SA_COST_FACTOR: f64 = 1.4;
/// Wide Gibbs work per spin update for chunk sizing, measured in
/// `docs/perf/2026-10-11-wide-path.md`.
const WIDE_GIBBS_COST_FACTOR: f64 = 2.0;
/// Weighted MSA work per word update for chunk sizing, measured in
/// `docs/perf/2026-11-09-weighted-msa.md`.
const WEIGHTED_MSA_COST_FACTOR: f64 = 3.5;
/// Extra SA work per spin update on the global build, which keeps each
/// read's state in device memory, for chunk sizing. It multiplies the
/// representation's factor. Measured in `docs/perf/2026-11-12-sa-global.md`.
const SA_GLOBAL_COST_FACTOR: f64 = 2.0;
/// Extra Gibbs work per spin update on the spill build, which reads and
/// writes the spins past its threadgroup prefix in device memory, for chunk
/// sizing. It multiplies the representation's factor. It covers the measured
/// ratio at 4,000 nodes (at most 2.53). The degree-20 ratios at 60,000 and
/// 200,000 nodes (3.50 and 4.61) exceed it, so those models rely on the
/// pessimistic Gibbs base rate; see `docs/perf/2026-11-12-gibbs-spill.md`.
const GIBBS_SPILL_COST_FACTOR: f64 = 3.0;
/// Float32 SA work per spin update for chunk sizing, measured in
/// `docs/perf/2026-11-11-float-kernels.md`.
const FLOAT_SA_COST_FACTOR: f64 = 1.3;
/// Float32 Gibbs work per spin update for chunk sizing, measured in
/// `docs/perf/2026-11-11-float-kernels.md`.
const FLOAT_GIBBS_COST_FACTOR: f64 = 1.3;
/// Float32 MSA work per word update for chunk sizing, measured in
/// `docs/perf/2026-11-11-float-kernels.md`: 1.5 times the weighted lane's
/// [`WEIGHTED_MSA_COST_FACTOR`], rounded up.
const FLOAT_MSA_COST_FACTOR: f64 = 5.3;
/// Weighted MSA work per word update and row chunk on the dense pipeline
/// (`int` storage, a row past one chunk), for chunk sizing. Measured against
/// the Float32 lane on degree-62 circulants: see
/// `weighted_msa_high_degree_chunks_stay_under_the_ceiling`.
const WEIGHTED_MSA_DENSE_COST_FACTOR: f64 = 6.8;

/// Matrix columns one cooperative 256-thread threadgroup of the dense-matrix
/// multi-spin kernel walks per second per replica pass: a spin update of an
/// `n`-node model walks `n` columns across `passes = ceil(replicas / 256)`
/// passes (1 to 4 for 32 to 1,024 reads). The slowest single chunk measured on
/// a quiet GPU in `docs/perf/2026-11-12-msa-dense.md` (M4 Max, 1 to 8
/// threadgroups) ran at 68.2 million columns per second, one sweep of an Int32
/// model of 6,016 nodes. This value keeps a margin under it for contention from
/// other GPU work, which slowed a 5,099-node sweep to 408 and 467 ms. The
/// planner and the one-sweep admission limit both use it. Each problem runs as
/// one 256-thread cooperative threadgroup, so [`msa_matrix_rate`] scales with
/// problem count up to [`host_gpu_cores`].
const MSA_MATRIX_COLUMNS_PER_SEC: f64 = 6.0e7;
/// Margin on [`MSA_MATRIX_COLUMNS_PER_SEC`], so a chunk planned at the
/// 500 ms ceiling runs about 200 ms on the slowest measured shape.
const MSA_MATRIX_THROUGHPUT_SAFETY: f64 = 0.4;
/// Longest piece of one sweep a command buffer may hold, in milliseconds.
/// Dense multi-spin, dense Gibbs, dense SA, and global SA split a longer
/// sweep into colour classes or node blocks. Every other kernel's part is a
/// whole sweep, so [`check_one_sweep`] refuses that sweep.
pub(crate) const ONE_PART_MAX_MS: f64 = 400.0;

/// Planned column updates per second of `groups` cooperative 256-thread
/// dense-matrix threadgroups (one per problem) that share the GPU with
/// `in_flight` batches of the same shape. Core scaling saturates at
/// [`host_gpu_cores`].
fn msa_matrix_rate(groups: usize, in_flight: usize) -> f64 {
    MSA_MATRIX_COLUMNS_PER_SEC
        * MSA_MATRIX_THROUGHPUT_SAFETY
        * groups.min(host_gpu_cores().max(1)).max(1) as f64
        / in_flight.max(1) as f64
}

/// Matrix columns the reads of one dense-matrix SA dispatch walk per
/// second, at most [`MAX_READS`] reads of one problem: a flip walks the `n`
/// columns of its row, and the SIMD groups of a dispatch run side by side,
/// so one sweep of every read costs `n * n` columns of the one rate, at
/// every read count. The slowest single chunk measured on a quiet GPU in
/// `docs/perf/2026-11-12-sa-dense.md` (M4 Max, hot start of the schedule,
/// where every read flips most spins) ran at 5.76 million columns per
/// second, one sweep of an Int8 model of 4,898 nodes. This value keeps a
/// margin under it for contention from other GPU work. The planner and the
/// one-sweep admission limit both use it.
const SA_MATRIX_COLUMNS_PER_SEC: f64 = 5.0e6;

/// Planned column walks per second of one dense-matrix SA dispatch that
/// shares the GPU with `in_flight` batches of the same shape.
fn sa_matrix_rate(in_flight: usize) -> f64 {
    SA_MATRIX_COLUMNS_PER_SEC * MSA_MATRIX_THROUGHPUT_SAFETY / in_flight.max(1) as f64
}

/// Matrix columns the reads of one dense-matrix Gibbs dispatch walk per
/// second, at most [`MAX_READS`] reads of one problem: an update walks the
/// `n` columns of its row, the threadgroups of a dispatch run side by side,
/// and one sweep of every read costs `n * n` columns of the one rate, at
/// every read count. It is a per-chunk worst case: the slowest single chunk
/// measured on a shared host in `docs/perf/2026-11-12-gibbs-dense.md`, less a
/// margin for contention from other GPU work. The planner and the one-sweep
/// admission limit both use it.
const GIBBS_MATRIX_COLUMNS_PER_SEC: f64 = 7.0e6;

/// Planned column walks per second of one dense-matrix Gibbs dispatch that
/// shares the GPU with `in_flight` batches of the same shape.
fn gibbs_matrix_rate(in_flight: usize) -> f64 {
    GIBBS_MATRIX_COLUMNS_PER_SEC * MSA_MATRIX_THROUGHPUT_SAFETY / in_flight.max(1) as f64
}

/// The batch shape [`one_sweep_ms`] estimates one sweep of.
#[derive(Clone, Copy, Debug)]
struct SweepShape {
    kernel: Kernel,
    /// The storage tier the batch runs on: [`Storage::Threadgroup`] is the
    /// SA local, Gibbs shared and multi-spin shared build, and
    /// [`Storage::Spill`] the SA global, Gibbs spill and multi-spin spill
    /// build.
    storage: Storage,
    nodes: usize,
    /// Mean CSR degree, `2 * edges / nodes` ([`mean_degree`]).
    degree: f64,
    problems: usize,
    /// Dispatched reads per problem ([`simd_rounded_reads`]).
    reads: usize,
    /// Batches of this shape on the GPU at once: 2 for the stream, which
    /// keeps a second batch in flight, and 1 for every single-batch path.
    in_flight: usize,
    /// GPU cores of the device.
    cores: usize,
}

/// GPU cores of this host, or 10 when IOKit does not report them, as the
/// stream's batch budget assumes.
fn host_gpu_cores() -> usize {
    crate::iokit_gov::gpu_core_count().unwrap_or(10).max(1)
}

/// Margin on the worst measured sparse sweep, for contention from other GPU
/// work: the estimate is the worst one-sweep chunk times 1.15, so its rate
/// is 13 percent under the worst measured rate, as the dense column rates
/// keep about 13 percent under theirs ([`SA_MATRIX_COLUMNS_PER_SEC`]).
const SPARSE_SWEEP_MARGIN: f64 = 1.15;

/// Worst GPU time of one sweep per spin update, in nanoseconds, of one
/// problem of [`MAX_READS`] reads on the SA local build, by mean degree.
/// Source: `docs/perf/2026-11-metal-capacity.jsonl` (M4 Max, crate commit
/// `7a03688`), the largest `worst_ms_per_sweep / (256 * nodes)` over the
/// `local` rows of each degree, times 1.3. The grid ran these rows in
/// chunks of several sweeps, and the first chunk of a run initializes the
/// state: a one-sweep first chunk measured 1.26 to 1.30 times the next
/// chunk (`batch_sweep_probe` at 4,500 nodes and degree 200, and at 1,414
/// and 2,000 nodes and degrees 1,412 and 1,998). Points: degree 4 (6.29 ns,
/// 1,000 nodes `int8`), 20 (6.23 ns, 4,500 nodes `int8`; held at the degree
/// 4 value), 62 (18.38 ns, 1,000 nodes `int8` sparse), 200 (75.71 ns, 4,500
/// nodes `int8`), 999 (477.4 ns, complete 1,000 nodes `int32` sparse), and
/// 2,499 (1,058.1 ns, complete 2,500 nodes `int8` sparse). The points at
/// 1,412 and 1,998 are the measured one-sweep first chunks, 320.1 and
/// 625.9 ms.
const SA_LOCAL_SWEEP_NS: [(f64, f64); 8] = [
    (4.0, 8.2),
    (20.0, 8.2),
    (62.0, 23.9),
    (200.0, 98.4),
    (999.0, 620.6),
    (1412.0, 884.0),
    (1998.0, 1222.0),
    (2499.0, 1375.5),
];
/// [`SA_LOCAL_SWEEP_NS`] for the SA global build. Source: the `global` rows
/// of the same file, which ran one sweep per chunk from 10,000 nodes up, so
/// the first chunk is in the worst value. Points: degree 4 (8.13 ns, the
/// worst one-sweep chunk of a `batch_sweep_probe` run at 196,343 nodes,
/// 408.4 ms, above the grid's 6.92 ns at 40,000 nodes `int32`), 20 (40,000 nodes `float`), 62 (20,000 nodes `int32`, the
/// largest of three repeats), and 200 (10,000 nodes `int32`).
const SA_GLOBAL_SWEEP_NS: [(f64, f64); 4] =
    [(4.0, 8.13), (20.0, 15.34), (62.0, 41.29), (200.0, 145.75)];
/// [`SA_LOCAL_SWEEP_NS`] for the Gibbs shared build. Source: the `shared`
/// rows; the first chunk of a Gibbs run is not slower than the rest. Points:
/// degree 4 (2,000 nodes `int32`), 20 (2,000 nodes `float`), 62 (1,000
/// nodes `int8`), 200 (1,000 nodes `int32`), and the complete models forced
/// sparse at 1,000 (`int8`) and 1,414 (`int32`) nodes. The complete points
/// from 2,000 nodes up are the worst one-sweep chunks of 16-sweep runs in
/// `docs/perf/2026-11-metal-capacity-5.3b.jsonl` (2,000 nodes `binary`,
/// 2,500 nodes `binary`, 2,700 nodes `binary`, 2,900 nodes `int32`), and at
/// 3,098 nodes the 785.8 ms chunk of a `binary` run of
/// `the_largest_admitted_high_degree_sweeps_stay_under_400_ms`. That run
/// shared the GPU, but its chunks stayed past 600 ms for 11 sweeps, so the
/// point keeps it.
const GIBBS_SHARED_SWEEP_NS: [(f64, f64); 11] = [
    (4.0, 0.121),
    (20.0, 0.182),
    (62.0, 0.766),
    (200.0, 4.458),
    (999.0, 103.8),
    (1413.0, 165.8),
    (1999.0, 290.0),
    (2499.0, 392.0),
    (2699.0, 410.0),
    (2899.0, 420.0),
    (3097.0, 991.0),
];
/// [`SA_LOCAL_SWEEP_NS`] for the Gibbs spill build. The cost per update of
/// this build grows with the node count, and its late sweeps run slower than
/// its first ones, so the grid, which ran few sweeps at large sizes, misses
/// the worst sweep. The points come from `batch_sweep_probe` runs of 16
/// one-sweep chunks (M4 Max, Int8 coefficients): degree 4 (0.239 ns, the
/// worst chunk at 8,335,556 nodes, 509.6 ms in the second of two runs), 20 (1.388 ns, the worst chunk
/// at 1,170,280 nodes, 415.8 ms), and 62 (3.79 ns, the worst chunk of
/// `the_largest_admitted_high_degree_sweeps_stay_under_400_ms`
/// at 553,665 nodes, which took 537.3 ms). Degree 200 (14.775 ns) is the
/// slower of the two worst chunks of 16-sweep runs at 107,927 nodes `int32`
/// at a load average under 8: 405.4 ms at 5.79 and 408.2 ms at 7.51
/// (`docs/perf/2026-11-metal-capacity.md`). It is above the grid's worst of
/// 12.589 ns (400,000 nodes `int32`). The grid has no spill row past degree 200, so
/// the points past it are the shared build's: a spill update is never
/// cheaper than a shared one at the measured degrees.
const GIBBS_SPILL_SWEEP_NS: [(f64, f64); 11] = [
    (4.0, 0.239),
    (20.0, 1.388),
    (62.0, 3.79),
    (200.0, 14.775),
    (999.0, 103.8),
    (1413.0, 165.8),
    (1999.0, 290.0),
    (2499.0, 392.0),
    (2699.0, 410.0),
    (2899.0, 420.0),
    (3097.0, 991.0),
];
/// [`SA_LOCAL_SWEEP_NS`] for the multi-spin shared build, per replica (one
/// read is one of the 32 replicas of a word). Source: the `shared` rows.
/// Points: degree 4 (1,000 nodes `int8`), 20 (1,000 nodes `float`; held at
/// the degree 4 value), and 62 (1,000 nodes `int8` sparse, the last measured
/// point in this table; higher degrees extrapolate linearly, and binary
/// sparse jobs switch from `Msa` to `MsaUnitWide` past [`MSA_SPARSE_MAX_DEG`]).
const MSA_SHARED_SWEEP_NS: [(f64, f64); 3] = [(4.0, 0.399), (20.0, 0.399), (62.0, 7.859)];
/// [`MSA_SHARED_SWEEP_NS`] for the multi-spin spill build. Source: the
/// `spill` rows. Points: degree 4 (0.12 ns, the worst one-sweep chunk of
/// `batch_sweep_probe` runs of 16 sweeps of one 1,024-read problem at low
/// degree: 122.4 ms at 4,000,000 nodes and degree 2 `binary`, 0.1196 ns,
/// and 152.9 ms at 5,000,000 nodes and degree 4 `int32`, 0.1194 ns; the
/// grid's 0.099 ns at 8,000 nodes `int8` let a 1,024-read sweep at 5,000,000
/// nodes run past its estimate), 20 (40,000 nodes `float`), and 62 (400,000
/// nodes `int32`, the largest of three repeats, which ran one sweep per
/// chunk). A job of 1,024 reads costs one unit on 40 cores, as one of 256
/// does, so the degree 4 point carries the 1,024-read time.
const MSA_SPILL_SWEEP_NS: [(f64, f64); 3] = [(4.0, 0.12), (20.0, 0.196), (62.0, 0.948)];

/// Reads per GPU core that run side by side at the time of one problem of
/// [`MAX_READS`] reads. Measured with `batch_sweep_probe` on the M4 Max (40
/// cores), one sweep per chunk: SA runs one 256-read problem per core (the
/// worst chunk of 40 problems of 256 reads at 10,000 nodes and degree 62
/// took 108.9 ms against 100.5 ms for two problems; 120 problems took
/// 218.5 ms). Gibbs is saturated at one problem of 256 reads, so its
/// 6.4 reads per core are 256 reads on 40 cores. The multi-spin kernel runs
/// one 32-replica word per core (5 problems of 256 reads at 100,000 nodes
/// and degree 62 took 35.0 ms against 34.0 ms for one).
const fn parallel_reads_per_core(kernel: Kernel) -> f64 {
    match kernel {
        Kernel::Sa => 256.0,
        Kernel::Gibbs => 6.4,
        Kernel::Msa => 32.0,
    }
}

/// How much more a sweep of a batch of several problems past the parallel
/// reads costs than its reads alone say: the problems of a batch hold their
/// own couplings, so they compete for the cache where the reads of one
/// problem share them. Measured with `batch_sweep_probe`: Gibbs at 100,000
/// nodes and degree 62 took 258.0 ms for 3 problems of 256 reads, 5.2 times
/// one problem, and 237.1 ms for 10 problems of 64 reads, 4.8 times; the
/// multi-spin kernel took 265.6 ms for 20 problems of 256 reads, 7.6 times
/// one problem at 4 times the parallel reads. SA grew less than its reads
/// (2.2 times at 3 times the parallel reads).
const fn crowd_factor(kernel: Kernel) -> f64 {
    match kernel {
        Kernel::Sa => 1.0,
        Kernel::Gibbs | Kernel::Msa => 2.0,
    }
}

/// `points` at `x`: linear between points, the first value below the first
/// point, and along the last segment past the last point.
fn piecewise_linear(points: &[(f64, f64)], x: f64) -> f64 {
    let (first_x, first_y) = points[0];
    if x <= first_x || points.len() == 1 {
        return first_y;
    }
    let hi = points
        .iter()
        .position(|&(px, _)| px >= x)
        .unwrap_or(points.len() - 1);
    let (x0, y0) = points[hi - 1];
    let (x1, y1) = points[hi];
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

/// The mean CSR degree of `graph`, `2 * edges / nodes`: the neighbours a
/// sweep walks per spin update.
fn mean_degree(graph: &IsingGraph) -> f64 {
    2.0 * graph.edges.len() as f64 / graph.num_nodes().max(1) as f64
}

/// The estimated GPU time of one sweep of a batch of `shape`, in
/// milliseconds. [`check_one_sweep`] compares one part of that sweep with
/// [`ONE_PART_MAX_MS`].
///
/// A dense-matrix batch runs one problem at the kernel's column rate: dense
/// SA and Gibbs walk `n * n` columns per sweep at every read count, while
/// cooperative 256-thread dense MSA scales by
/// `passes = ceil(simd_rounded_reads(reads) / 256)` (1 to 4 passes for 32 to
/// 1,024 reads).
/// A CSR batch costs one problem of [`MAX_READS`] reads at the worst
/// measured time per spin update of its build and mean degree, times
/// [`SPARSE_SWEEP_MARGIN`]. A batch whose reads pass
/// [`parallel_reads_per_core`] times the GPU cores costs that many units of
/// one problem, times [`crowd_factor`] when it holds several problems. Fewer
/// reads than one unit cost a whole unit, as measured: one SA problem of 64
/// reads takes about as long as one of 256. Batches in flight together share
/// the GPU, so the reads of all of them count.
///
/// The tables come from the chromatic Gibbs kernel. The limits are not
/// calibrated for the sequential Gibbs kernel that the
/// `QUIP_METAL_GIBBS_SEQUENTIAL` operator override selects.
fn one_sweep_ms(shape: &SweepShape) -> f64 {
    let n = shape.nodes as f64;
    let Some(table) = sparse_sweep_ns(shape.kernel, shape.storage) else {
        let passes = if shape.kernel == Kernel::Msa {
            simd_rounded_reads(shape.reads)
                .div_ceil(MSA_MATRIX_THREADS)
                .max(1) as f64
        } else {
            1.0
        };
        return n * n * passes / matrix_columns_per_sec(shape.kernel) * 1000.0;
    };
    let unit_ms = MAX_READS as f64 * n * piecewise_linear(table, shape.degree) / 1e6;
    let parallel = parallel_reads_per_core(shape.kernel) * shape.cores.max(1) as f64;
    let batch_problems = shape.problems.saturating_mul(shape.in_flight.max(1));
    let units = (batch_problems.saturating_mul(shape.reads) as f64 / parallel).max(1.0);
    let crowd = if batch_problems > 1 && units > 1.0 {
        crowd_factor(shape.kernel)
    } else {
        1.0
    };
    unit_ms * units * crowd * SPARSE_SWEEP_MARGIN
}

/// The dense-matrix column rate [`one_sweep_ms`] plans `kernel` with.
const fn matrix_columns_per_sec(kernel: Kernel) -> f64 {
    match kernel {
        Kernel::Sa => SA_MATRIX_COLUMNS_PER_SEC,
        Kernel::Gibbs => GIBBS_MATRIX_COLUMNS_PER_SEC,
        Kernel::Msa => MSA_MATRIX_COLUMNS_PER_SEC,
    }
}

/// The nanoseconds per spin update table of the CSR build of `kernel` on
/// `storage`, or `None` on dense-matrix storage.
const fn sparse_sweep_ns(kernel: Kernel, storage: Storage) -> Option<&'static [(f64, f64)]> {
    Some(match (kernel, storage) {
        (_, Storage::Dense) => return None,
        (Kernel::Sa, Storage::Threadgroup) => &SA_LOCAL_SWEEP_NS,
        (Kernel::Sa, Storage::Spill) => &SA_GLOBAL_SWEEP_NS,
        (Kernel::Gibbs, Storage::Threadgroup) => &GIBBS_SHARED_SWEEP_NS,
        (Kernel::Gibbs, Storage::Spill) => &GIBBS_SPILL_SWEEP_NS,
        (Kernel::Msa, Storage::Threadgroup) => &MSA_SHARED_SWEEP_NS,
        (Kernel::Msa, Storage::Spill) => &MSA_SPILL_SWEEP_NS,
    })
}

/// The planned nanoseconds of one spin update of one read of a model of
/// `nodes` nodes and mean degree `degree` on `storage`: the cost
/// [`one_sweep_ms`] plans one problem of [`MAX_READS`] reads with. A CSR
/// update costs its build's table value times [`SPARSE_SWEEP_MARGIN`],
/// whatever the node count. A dense-matrix update walks a row of `nodes`
/// columns, whatever the degree, and the [`MAX_READS`] reads of the problem
/// share that walk.
pub(crate) fn update_ns(kernel: Kernel, storage: Storage, degree: f64, nodes: usize) -> f64 {
    match sparse_sweep_ns(kernel, storage) {
        Some(table) => piecewise_linear(table, degree) * SPARSE_SWEEP_MARGIN,
        None => nodes as f64 / matrix_columns_per_sec(kernel) * 1e9 / MAX_READS as f64,
    }
}

/// [`one_sweep_ms`] of one problem of [`MAX_READS`] reads of `nodes` nodes
/// and mean degree `degree` on `storage`, alone on this host's GPU.
pub(crate) fn one_problem_sweep_ms(
    kernel: Kernel,
    storage: Storage,
    nodes: usize,
    degree: f64,
) -> f64 {
    one_sweep_ms(&SweepShape {
        kernel,
        storage,
        nodes,
        degree,
        problems: 1,
        reads: MAX_READS,
        in_flight: 1,
        cores: host_gpu_cores(),
    })
}

/// One timed sweep of [`time_one_sweep`]: the measured GPU time beside the
/// time [`one_sweep_ms`] plans.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SweepTiming {
    /// Nodes of the synthetic model.
    pub(crate) nodes: usize,
    /// The tier the batch ran on.
    pub(crate) storage: Storage,
    /// The compute pipeline the batch ran.
    pub(crate) pipeline: &'static str,
    /// Mean GPU time of one sweep, in milliseconds.
    pub(crate) measured_ms: f64,
    /// [`one_sweep_ms`] of the same batch, in milliseconds.
    pub(crate) modelled_ms: f64,
}

/// Sweeps [`time_one_sweep`] runs, each in its own chunk or parts.
const TIMED_SWEEPS: usize = 4;

/// A circulant model of `nodes` nodes and degree `degree`: node `i` links to
/// the next `degree / 2` nodes, with unit couplings of hashed sign.
fn circulant(nodes: usize, degree: usize) -> IsingGraph {
    let edges: Vec<(usize, usize)> = (0..nodes)
        .flat_map(|u| (1..=degree / 2).map(move |k| (u, (u + k) % nodes)))
        .collect();
    let j = (0..edges.len() as u64)
        .map(|e| {
            if (e + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 63 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    IsingGraph::new(vec![0.0; nodes], j, edges)
}

/// Time [`TIMED_SWEEPS`] sweeps of one problem of [`MAX_READS`] reads of a
/// synthetic degree-`degree` model of `nodes` nodes on `storage`, and plan
/// the same batch with [`one_sweep_ms`]. CSR tiers follow from `nodes`; a
/// dense batch is forced onto the matrix.
///
/// # Errors
///
/// The errors of encoding the batch, and [`SampleError::Driver`] when a
/// chunk does not complete.
pub(crate) fn time_one_sweep(
    device: &crate::metal_device::MetalDevice,
    kernel: Kernel,
    storage: Storage,
    nodes: usize,
    degree: usize,
) -> Result<SweepTiming, SampleError> {
    let graph = circulant(nodes, degree);
    let params = SampleParams {
        num_reads: MAX_READS,
        num_sweeps: TIMED_SWEEPS,
        sweeps_per_beta: 1,
        seed: 5,
        ..Default::default()
    };
    let plan: Vec<(i32, i32)> = (0..TIMED_SWEEPS as i32).map(|rung| (rung, 1)).collect();
    let dense = if storage == Storage::Dense {
        DenseMode::Forced
    } else {
        DenseMode::Off
    };
    let mut batch = encode_batch_storage(
        device,
        &[(&graph, &params)],
        kernel,
        1,
        Some(&plan),
        true,
        Tuning::default(),
        dense,
    )?;
    while batch.commit_next(|| false) {
        batch.wait_until_completed();
    }
    if let Some(status) = batch.failed_status() {
        return Err(SampleError::Driver(format!(
            "a timed {} chunk ended {status:?}",
            batch.pipeline_name
        )));
    }
    let total_us = batch.gpu_time_us();
    Ok(SweepTiming {
        nodes,
        storage: batch.storage,
        pipeline: batch.pipeline_name,
        measured_ms: total_us as f64 / 1000.0 / TIMED_SWEEPS as f64,
        modelled_ms: one_problem_sweep_ms(kernel, batch.storage, nodes, mean_degree(&graph)),
    })
}

/// Smallest node-block count whose largest block of a `sweep_ms` sweep is
/// at most [`ONE_PART_MAX_MS`]. One block is `ceil(nodes / parts)` nodes.
fn node_block_parts(nodes: usize, sweep_ms: f64) -> usize {
    let nodes = nodes.max(1);
    if !(sweep_ms.is_finite() && sweep_ms > ONE_PART_MAX_MS) {
        return 1;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to 1..=nodes immediately below"
    )]
    let max_block = ((ONE_PART_MAX_MS * nodes as f64 / sweep_ms).floor() as u64)
        .clamp(1, nodes as u64) as usize;
    let mut parts = nodes.div_ceil(max_block).clamp(1, nodes);
    if parts > 1 {
        let bigger = nodes.div_ceil(parts - 1);
        if sweep_ms * bigger as f64 / nodes as f64 <= ONE_PART_MAX_MS {
            parts -= 1;
        }
    }
    let block = nodes.div_ceil(parts);
    if sweep_ms * block as f64 / nodes as f64 > ONE_PART_MAX_MS && parts < nodes {
        parts += 1;
    }
    parts
}

/// Nodes of each of the `parts` node blocks of an `nodes`-node sweep, as the
/// SA kernels cut them: blocks of `ceil(nodes / parts)`, the last one short.
fn node_block_sizes(nodes: usize, parts: usize) -> Vec<usize> {
    let parts = parts.max(1);
    let block = nodes.div_ceil(parts);
    (0..parts)
        .map(|part| nodes.saturating_sub(part * block).min(block))
        .collect()
}

/// How many parts one sweep of `shape` splits into for admission.
///
/// A complete dense multi-spin or Gibbs model has one node per colour class,
/// so each part is one row. Any other dense colouring is admitted as one
/// part: the colouring is not built here, and a large class must not pass a
/// check that assumed every class was one node. Dense SA and global SA split
/// into node blocks. Every other build keeps the whole sweep.
fn admission_parts(shape: &SweepShape, sweep_ms: f64) -> usize {
    match (shape.kernel, shape.storage) {
        (Kernel::Msa | Kernel::Gibbs, Storage::Dense) => {
            let complete = shape.degree + 1.0 >= shape.nodes.max(1) as f64;
            if complete {
                shape.nodes.max(1)
            } else {
                1
            }
        }
        (Kernel::Sa, Storage::Dense | Storage::Spill) => node_block_parts(shape.nodes, sweep_ms),
        _ => 1,
    }
}

/// Estimated milliseconds of the longest part of one sweep.
fn chunk_part_ms(shape: &SweepShape, sweep_ms: f64, parts: usize) -> f64 {
    if parts <= 1 {
        return sweep_ms;
    }
    let nodes = shape.nodes.max(1) as f64;
    match (shape.kernel, shape.storage) {
        (Kernel::Msa | Kernel::Gibbs, Storage::Dense) => sweep_ms / nodes,
        (Kernel::Sa, Storage::Dense | Storage::Spill) => {
            let block = shape.nodes.max(1).div_ceil(parts) as f64;
            sweep_ms * block / nodes
        }
        _ => sweep_ms,
    }
}

/// Refuse a batch of `shape` whose longest part estimates past
/// [`ONE_PART_MAX_MS`], as [`SampleError::TooLarge`]. A dense Gibbs model
/// past [`GIBBS_MAX_NODES`] is refused whatever the part estimate: the kernel
/// keeps every spin in that threadgroup array.
fn check_one_sweep(shape: &SweepShape) -> Result<(), SampleError> {
    if shape.kernel == Kernel::Gibbs
        && shape.storage == Storage::Dense
        && shape.nodes > GIBBS_MAX_NODES
    {
        return Err(SampleError::TooLarge(format!(
            "{:?} model of {} nodes: the dense Gibbs kernel keeps every spin in a threadgroup \
             array of {GIBBS_MAX_NODES}",
            shape.kernel, shape.nodes
        )));
    }
    let sweep_ms = one_sweep_ms(shape);
    let parts = admission_parts(shape, sweep_ms);
    let part_ms = chunk_part_ms(shape, sweep_ms, parts);
    if part_ms <= ONE_PART_MAX_MS {
        return Ok(());
    }
    let tier = match shape.storage {
        Storage::Dense => "dense-matrix",
        storage => storage.name(shape.kernel),
    };
    let piece = if parts > 1 { "part" } else { "sweep" };
    Err(SampleError::TooLarge(format!(
        "{:?} model of {} nodes: one {tier} {piece} is estimated at {part_ms:.3} ms for {} \
         problems of {} reads, past the {ONE_PART_MAX_MS:.0} ms limit of one chunk",
        shape.kernel, shape.nodes, shape.problems, shape.reads
    )))
}

/// The most problems of `graph` that one stream batch may hold, at most
/// `max` and at least 1, so that [`one_sweep_ms`] of the whole batch with
/// `in_flight` batches on the GPU fits [`ONE_PART_MAX_MS`], and every
/// 32-bit kernel index of the batch stays in range
/// (`capacity::check_indices`). The stream caps its batches with it, so a
/// batch is never refused when its jobs pass alone. `None` when one problem of `graph` fails with `in_flight` batches,
/// or when the capacity model routes `graph` to dense-matrix storage: the
/// stream then runs it as the only batch on the GPU, where the admission
/// applies the rule of [`sample_ising`]. The dense-matrix estimate covers
/// one problem with nothing else on the GPU, the only shape it was measured
/// at.
pub(crate) fn one_sweep_problem_cap(
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    in_flight: usize,
    max: usize,
) -> Option<usize> {
    one_sweep_problem_cap_with_mode(graph, params, kernel, in_flight, max, DenseMode::Auto)
}

/// [`one_sweep_problem_cap`] under an explicit [`DenseMode`] so forced-sparse
/// benchmarks plan concurrent sparse batches rather than inheriting automatic
/// dense routing's `(1, 1)` cap.
fn one_sweep_problem_cap_with_mode(
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    in_flight: usize,
    max: usize,
    dense: DenseMode,
) -> Option<usize> {
    let max = max.max(1);
    let Ok(batch) = validate_batch_within(
        &[graph],
        params,
        kernel,
        host_device_limits(),
        I8Storage::batch_path(kernel, graph.num_nodes()),
        None,
        dense,
        in_flight,
    ) else {
        return None;
    };
    if batch.storage == Storage::Dense {
        return None;
    }
    let fits = |problems: usize| {
        // Parts can make the per-part estimate dip as the problem count
        // grows, so this cap stays on the whole sweep. It never admits more
        // problems than the one-sweep budget, and [`check_one_sweep`] still
        // judges each problem by its part.
        crate::capacity::check_indices(kernel, batch.storage, &batch.shape, problems).is_ok()
            && one_sweep_ms(&SweepShape {
                kernel,
                storage: batch.storage,
                nodes: batch.n,
                degree: mean_degree(graph),
                problems,
                reads: simd_rounded_reads(params.num_reads),
                in_flight,
                cores: host_gpu_cores(),
            }) <= ONE_PART_MAX_MS
    };
    // Neither the estimate nor an index falls as the problems grow, and one
    // problem fits.
    let (mut lo, mut hi) = (1, max);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(lo)
}

/// Mean GPU time per spin update relative to degree 20, for the SA chunk
/// planner, by mean degree. The planner's rates were calibrated near degree
/// 20, so the factor is 1 up to it. Source: `docs/perf/2026-11-metal-capacity.jsonl`,
/// the largest ratio of `ns_per_update` at a degree to `ns_per_update` at
/// degree 20 of the same nodes, precision and tier: degree 62 (2.94, global
/// 80,000 nodes `int8` against 40,000 nodes), 200 (10.65, local 2,000 nodes
/// `int32`), and the complete models forced sparse against degree 20 at
/// 1,000 nodes `int32` (76), at 1,414 nodes `int32` against 1,000 nodes
/// (116), and at 2,500 nodes `int32` against 1,000 nodes (290).
const SA_DEGREE_FACTOR: [(f64, f64); 6] = [
    (20.0, 1.0),
    (62.0, 3.0),
    (200.0, 10.6),
    (999.0, 76.0),
    (1413.0, 116.0),
    (2499.0, 290.0),
];
/// [`SA_DEGREE_FACTOR`] for the Gibbs chunk planner. Source: the same file,
/// the shared and spill rows: degree 62 (4.25, shared 4,700 nodes `int32`),
/// 200 (29.7, shared 1,000 nodes `int32`), and the complete models forced
/// sparse against degree 20 at 1,000 nodes (570, `int8`), at 1,414 nodes
/// (1,100, `int32`), and at 2,500 nodes (2,500, `int8` against 2,000 nodes).
/// A small model of high degree has few nodes in each colour class, so its
/// sweep is bound by the class steps and the ratio grows as the nodes fall.
const GIBBS_DEGREE_FACTOR: [(f64, f64); 6] = [
    (20.0, 1.0),
    (62.0, 4.3),
    (200.0, 29.7),
    (999.0, 570.0),
    (1413.0, 1100.0),
    (2499.0, 2500.0),
];

/// How much a CSR spin update at mean `degree` costs the chunk planner
/// beyond one at degree 20: [`SA_DEGREE_FACTOR`] or [`GIBBS_DEGREE_FACTOR`].
/// The multi-spin planner models degree in [`msa_row_chunks`], so its
/// factor is 1.
fn sweep_degree_factor(kernel: Kernel, degree: f64) -> f64 {
    match kernel {
        Kernel::Sa => piecewise_linear(&SA_DEGREE_FACTOR, degree),
        Kernel::Gibbs => piecewise_linear(&GIBBS_DEGREE_FACTOR, degree),
        Kernel::Msa => 1.0,
    }
}

/// Fill whole SIMD groups while keeping each wide sequential read's global ID.
fn wide_sa_group(num_reads: usize, pipeline_max: usize) -> usize {
    if pipeline_max < SIMD_WIDTH {
        return pipeline_max.max(1);
    }
    num_reads.min(pipeline_max / SIMD_WIDTH * SIMD_WIDTH)
}
/// Static threadgroup bytes `msa_anneal` declares: 32 atomic lane totals.
/// `msa_pipeline_compiles_and_admits_at_least_256_threads` checks the compiled figure
/// against a bound using the literal 144 bytes (16 bytes of alignment headroom),
/// rather than reading this constant.
pub(crate) const MSA_STATIC_TG_BYTES: usize = MSA_LANES * 4;
/// Threadgroup memory every Apple GPU family offers per threadgroup, bytes.
/// There is no opt-in above it (CUDA's `MAX_DYNAMIC_SHARED_SIZE_BYTES` has no
/// counterpart), which is why the kernel uses 32-bit words: one `u64` per
/// spin does not fit Advantage2's 4577 spins.
const APPLE_TG_MEMORY_BYTES: usize = 32 * 1024;
/// Multi-spin kernel `N` cap: `N * 4` bytes of spin words must fit beside the
/// lane totals under [`APPLE_TG_MEMORY_BYTES`] (6016 * 4 + 128 = 24,192). A
/// larger weighted model runs the spill build, so the advertised node limit
/// is not bounded by this cap.
pub(crate) const MSA_MAX_NODES: usize = 6016;
const _: () = assert!(
    MSA_MAX_NODES * 4 + MSA_STATIC_TG_BYTES <= APPLE_TG_MEMORY_BYTES,
    "MSA_MAX_NODES spin words must fit in Apple threadgroup memory"
);
/// Bytes `wide_cut[49]` occupies in the wide unit build. The 49 floats are
/// 196 bytes; the next threadgroup object is 16-byte aligned, so the host
/// charges 208. Only the `QUIP_MSA_UNIT_WIDE` build declares the array.
const MSA_WIDE_CUT_TG_BYTES: usize = 208;
const _: () = assert!(
    MSA_MAX_NODES * 4 + MSA_STATIC_TG_BYTES + MSA_WIDE_CUT_TG_BYTES <= APPLE_TG_MEMORY_BYTES,
    "wide unit cut table and MSA_MAX_NODES spin words must fit in Apple threadgroup memory"
);
/// Spin words the weighted multi-spin kernel keeps in threadgroup memory,
/// `K`: at most [`MSA_MAX_NODES`], at most what `tg_bytes` of threadgroup
/// memory holds beside the lane totals, and at most `cap`. A model of more
/// than `K` nodes keeps words `K..N` in device memory (`SplitSpins` in
/// `kernels/msa.metal`).
pub(crate) fn msa_shared_spins(tg_bytes: usize, cap: Option<usize>) -> usize {
    let fits = tg_bytes.saturating_sub(MSA_STATIC_TG_BYTES) / 16 * 4;
    MSA_MAX_NODES.min(fits).min(cap.unwrap_or(usize::MAX))
}

/// Entries of the I32 rung threshold table at most: quip-solver-cuda's
/// `MSA_KT_LEN`, `((MSA_MAX_FIELD + 1) * 8 + MSA_ROW) / 2`. The table holds
/// one unsigned 16-bit entry per cost step and lives in threadgroup memory
/// beside the spin words, which it never displaces: a dispatch gets the
/// entries that fit what the spins leave (4,288 beside 6,016 words in 32 KB).
pub(crate) const MSA_KT_LEN: usize = ((63 + 1) * 8 + 8192) / 2;

/// How the sparse weighted integer-coefficient kernel splits one colour
/// class's word updates among the threads of a threadgroup
/// (quip-solver-cuda 62b6dc6a).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReplicaSplit {
    /// One thread per replica lane: a SIMD group updates one word.
    Lanes,
    /// A thread updates this many bytes (1, 2, or 4) of one word.
    Bytes(u8),
}

/// The work layout of a sparse weighted dispatch, bound at buffer 29 of
/// `msa_anneal_weighted`. The float lane uses the same splits and stores
/// `sum_bits` 32 with no rung table.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightedLayout {
    /// Largest `|h_i| + sum_j |J_ij|` of the batch, in coefficient steps.
    pub field_max: i32,
    /// Bits of one packed partial field sum: 8 below a bound of 256, 16
    /// below 65,536, else 32. At 16 and 32 bits only a row past one chunk
    /// of [`MSA_UNIT_MAX_DEG`] neighbours packs its sums; a shorter row sums
    /// each lane's field on its own, which measured faster.
    pub sum_bits: u32,
    /// Entries of the I32 rung threshold table; zero on the F32 lane and
    /// when every rung keeps the exact `-ln(u)` comparison.
    pub threshold_entries: usize,
    /// Rungs of the first problem's ladder that read the table: those whose
    /// thresholds fit its entries and 16 bits (`rung_test` in
    /// `kernels/msa.metal`). The others keep the exact comparison.
    pub table_rungs: usize,
    /// The split of each colour class, in class order.
    pub splits: Vec<ReplicaSplit>,
}

impl WeightedLayout {
    /// The layout for colour classes of `counts` nodes, `threads` threads
    /// per threadgroup in SIMD groups of `simd_width`. A class of at most
    /// one node per full 32-thread SIMD group runs one thread per lane.
    /// A larger class gives each thread 4, 2, or 1 bytes of a word: the
    /// fewest bytes whose work items still fit in the threads.
    fn new(
        field_max: i32,
        threshold_entries: usize,
        rungs: &[(i64, i64, i64)],
        counts: &[i32],
        threads: usize,
        simd_width: usize,
    ) -> Self {
        // `(beta_fixed, cut, neglog[65535])` per rung.
        let table_rungs = rungs
            .iter()
            .filter(|&&(beta_fixed, cut, neglog_last)| {
                let g_lim = i64::from(field_max).min(cut >> 1);
                g_lim + 2 <= i64::try_from(threshold_entries).unwrap_or(i64::MAX)
                    && beta_fixed >= (neglog_last + 1) / 2
            })
            .count();
        let sum_bits = if field_max < 256 {
            8
        } else if field_max < 65_536 {
            16
        } else {
            32
        };
        let splits = counts
            .iter()
            .map(|&count| {
                let count = usize::try_from(count).unwrap_or(0);
                if simd_width == MSA_LANES && count <= threads / MSA_LANES {
                    return ReplicaSplit::Lanes;
                }
                let mut bytes = 4_usize;
                while bytes > 1 && count.saturating_mul(4 / bytes * 2) <= threads {
                    bytes /= 2;
                }
                ReplicaSplit::Bytes(bytes as u8)
            })
            .collect();
        Self {
            field_max,
            sum_bits,
            threshold_entries,
            table_rungs,
            splits,
        }
    }

    /// Buffer 29: `MSA_LAYOUT_*` in `kernels/msa.metal`. The table starts
    /// at word `table_word` of the threadgroup(0) allocation, past the spin
    /// words.
    fn words(&self, table_word: i32) -> Vec<i32> {
        let mut words = vec![
            self.field_max,
            self.sum_bits as i32,
            i32::try_from(self.threshold_entries).unwrap_or(i32::MAX),
            table_word,
        ];
        words.extend(self.splits.iter().map(|split| match split {
            ReplicaSplit::Lanes => 0,
            ReplicaSplit::Bytes(bytes) => i32::from(*bytes),
        }));
        words
    }
}

/// Largest CSR degree the unit kernel's unrolled 20-neighbour prefetch
/// admits, and the neighbours per row chunk of the weighted lanes' walk.
/// Zephyr (Advantage2) is degree 20. A nonzero field is a 21st input, which
/// the kernel's `popcount21` covers.
pub(crate) const MSA_UNIT_MAX_DEG: usize = 20;
/// CSR degree above which the binary sparse multi-spin kernel switches from the
/// chunked `msa_unit_dense` pipeline to the 25-plane wide `msa_unit_wide`
/// pipeline (`MSA_UNIT_MAX_DEGREE` ceiling). SA and Gibbs still advertise this
/// degree cap.
pub const MSA_SPARSE_MAX_DEG: usize = 62;

/// Largest CSR degree a binary multi-spin row may have on the wide unit
/// pipelines. `2^24 - 2` matches CUDA's wide degree cap.
pub const MSA_UNIT_MAX_DEGREE: usize = (1 << 24) - 2;

/// Nodes one colour class held per threadgroup step when
/// [`MSA_OCCUPANCY_CURVE`] was measured: 4577 Advantage2 nodes in eight
/// classes, each class one step of a 1,024-thread group.
const MSA_CURVE_NODES_PER_STEP: f64 = 4577.0 / 8.0;

/// How much a sweep of this colouring costs beyond `n` word updates, at least
/// one. Each colour class is `ceil(count / threads)` threadgroup steps closed
/// by a barrier, and a step takes about as long with one node as with the
/// calibration's 572 (`docs/perf/2026-11-11-float-kernels.md`), so a dense
/// model of few nodes in many classes is planned by its steps, not its nodes.
fn msa_colour_step_factor(counts: &[i32], threads_per_group: usize, n: usize) -> f64 {
    let steps: usize = counts
        .iter()
        .map(|&count| {
            usize::try_from(count)
                .unwrap_or(0)
                .div_ceil(threads_per_group.max(1))
                .max(1)
        })
        .sum();
    (steps as f64 * MSA_CURVE_NODES_PER_STEP / n.max(1) as f64).max(1.0)
}

/// Row chunks of [`MSA_UNIT_MAX_DEG`] neighbours the weighted lanes walk for
/// a node of `degree`; at least one.
fn msa_row_chunks(degree: usize) -> usize {
    degree.div_ceil(MSA_UNIT_MAX_DEG).max(1)
}

/// Largest CSR degree a sparse multi-spin batch admits for `rep`. `Wide` and
/// `Float32` walk a row of any length. A binary row may run to
/// [`MSA_UNIT_MAX_DEGREE`] on the wide unit pipelines. `Int8` is not an MSA
/// layout; it keeps the one-chunk cap.
pub(crate) const fn msa_max_degree(rep: Representation) -> usize {
    match rep {
        Representation::Int8 => MSA_UNIT_MAX_DEG,
        Representation::Binary => MSA_UNIT_MAX_DEGREE,
        Representation::Wide | Representation::Float32 => usize::MAX,
    }
}

/// Largest `num_sweeps` a dispatch accepts.
///
/// `num_sweeps` arrives from the coordinator and nothing upstream bounds it:
/// `quip_solver_core`'s `pick_param` returns the job's value verbatim when
/// non-zero, and unlike `num_reads` (rejected `TooLarge` against `max_reads`)
/// there is no identity-const gate for it. Unbounded, it sizes the beta
/// schedule — `geometric_beta_schedule` collects `num_sweeps / sweeps_per_beta`
/// `f64`s, so `u32::MAX` sweeps is a ~34 GB allocation — and then drives that
/// many kernel sweeps, i.e. both an OOM and a GPU-watchdog denial of service.
///
/// 16,777,216 admits long schedules while bounding host schedule memory:
/// each problem's ladder holds 4 bytes per rung, or 20 on the wide tier, and
/// `capacity::check_ladders` bounds a batch's ladders. It must stay at least
/// `2 * METAL_ADAPT.max_sweeps`, which a `const _: () = assert!(..)` in
/// `lib.rs` enforces at compile time.
pub const MAX_SWEEPS: usize = 16_777_216;

/// Target GPU time for one command buffer, in milliseconds.
///
/// macOS runs a non-configurable GPU watchdog that aborts a command buffer
/// running more than a few seconds, and a hang freezes the whole machine for
/// ~10 s while the GPU resets. Apple's guidance is to split long compute into
/// tiles well under ~100-250 ms; MLX measured watchdog kills at ~1.2 s per
/// operation with a display attached. Before chunking, this backend ran
/// 23-33 s command buffers at mining settings (82 s at max effort) and did
/// crash the host.
///
/// 500 ms is above Apple's conservative ~100-250 ms tiling guidance, trading
/// margin for efficiency: chunk overhead is ~2.5 ms of dispatch setup per
/// command buffer, so a longer chunk amortizes it to well under 1%. It still
/// keeps ~2x margin under the ~1.2 s at which watchdog kills were actually
/// observed, and is ~50-160x shorter than the 23-82 s this backend ran before
/// chunking — the regime that crashed the host.
///
/// This is a *ceiling*, not a goal: [`estimated_updates_per_sec`] is
/// deliberately pessimistic, so real chunks usually land well under it. Lower
/// this if a machine still stutters; the cost is throughput, not correctness.
const TARGET_DISPATCH_MS: f64 = 500.0;

/// Measured SA spin-update rate as a function of occupancy, in Gupd/s.
///
/// A single constant cannot size chunks correctly: throughput varies ~6x with
/// how full the GPU is, so an estimate tuned for a full batch produces
/// dangerously long chunks for a small one. (Measured: a 20-problem SA batch
/// runs at 0.65 Gupd/s where a 320-problem batch reaches 2.10.)
///
/// Points are `(threadgroups per core, Gupd/s)` from the occupancy sweep on an
/// M4 Max, full Advantage2 topology. SA only — chromatic Gibbs has a different
/// shape and gets its own estimate ([`GIBBS_UPDATES_PER_SEC`]).
const OCCUPANCY_CURVE: [(f64, f64); 8] = [
    (0.2, 0.32),
    (0.5, 0.49),
    (1.0, 0.83),
    (2.0, 1.40),
    (3.0, 1.54),
    (4.0, 1.83),
    (6.0, 2.03),
    (8.0, 2.10),
];

/// Margin applied to [`OCCUPANCY_CURVE`]. Overestimating throughput produces
/// chunks that run *longer* than the target — the failure mode that crashes the
/// host — so the estimate is deliberately pessimistic. Underestimating only
/// costs a few extra command buffers at ~2.5 ms each.
///
/// Measured at 0.7: SA adapt chunks peaked at 360 ms against a 500 ms ceiling.
const SA_THROUGHPUT_SAFETY: f64 = 0.7;

/// Chromatic Gibbs spin-update rate, flat rather than a curve.
///
/// Gibbs is saturated across the whole occupancy range we run it at (2.06-2.12
/// Gupd/s from 16 to 512 threadgroups/core), so occupancy is not the variable
/// that predicts it — the sampling shape is. The same kernel measured 2.21
/// Gupd/s at 64 reads / 256 sweeps but only 1.41 at 160 reads / 2308 sweeps.
/// This is the low end of that range, so chunk sizing is bounded by the
/// slowest configuration rather than the average.
///
/// Kept separate from SA's curve deliberately: sharing one estimate meant
/// tightening it for Gibbs also shrank SA's chunks, which were already well
/// inside the ceiling, and paid for it in extra command buffers.
const GIBBS_UPDATES_PER_SEC: f64 = 1.2e9;

/// See [`SA_THROUGHPUT_SAFETY`]. Gibbs carries its own margin because its
/// per-chunk cost includes work SA's does not — rebuilding the threadgroup spin
/// array from device memory on resume, and recomputing energies every chunk —
/// which the aggregate rate above does not separate out.
const GIBBS_THROUGHPUT_SAFETY: f64 = 0.7;

/// Multi-spin occupancy curve: `(threadgroups per core, word-updates/s)`.
/// One word update advances 32 replicas of one spin.
///
/// Measured 2026-09-15 on Apple M4 Max (40 GPU cores), using
/// `tests/fixtures/advantage2-system1.edges`: 4577 nodes, 41515 edges, eight
/// greedy colour classes. At T=1 and 7392 sweeps, calibration used 1, 2, 5,
/// 10, 40 jobs at 128 reads and 1, 2 jobs at 256 reads. Each point takes the
/// slowest batch at that occupancy, rounded to two significant figures.
const MSA_OCCUPANCY_CURVE: [(f64, f64); 5] = [
    (0.1, 2.6e8),
    (0.2, 5.2e8),
    (0.4, 1.0e9),
    (0.5, 1.2e9),
    (1.0, 1.2e9),
];
/// Margin for per-chunk timing variation after accounting for shared occupancy.
/// The streaming planner reserves two batches; synchronous sampling reserves one.
/// Measured 2026-09-16 on M4 Max: all 25 combinations of 1, 2, 5, 10, 40 jobs
/// and 2048, 4096, 7392, 8192, 16384 sweeps at 128 reads stayed below 400 ms.
/// The largest chunk was 374 ms. A 0.7 margin reached 627 ms with two batches.
const MSA_THROUGHPUT_SAFETY: f64 = 0.4;

/// Expected updates per second for a dispatch of `groups` threadgroups: spin
/// updates for SA and Gibbs, word updates (32 replicas each) for the
/// multi-spin kernel.
///
/// Below the first measured point the curve is extrapolated linearly toward the
/// origin (a nearly-empty GPU really is proportionally slow); above the last it
/// is held flat, since throughput has saturated by then.
fn estimated_updates_per_sec(kernel: Kernel, groups: usize) -> f64 {
    let (curve, safety, unit): (&[(f64, f64)], f64, f64) = match kernel {
        Kernel::Sa => (&OCCUPANCY_CURVE, SA_THROUGHPUT_SAFETY, 1e9),
        Kernel::Msa => (&MSA_OCCUPANCY_CURVE, MSA_THROUGHPUT_SAFETY, 1.0),
        Kernel::Gibbs => return GIBBS_UPDATES_PER_SEC * GIBBS_THROUGHPUT_SAFETY,
    };
    let cores = crate::iokit_gov::gpu_core_count().unwrap_or(10).max(1);
    let x = groups as f64 / cores as f64;
    let (first_x, first_y) = curve[0];
    let (last_x, last_y) = curve[curve.len() - 1];
    let rate = if x <= first_x {
        // Straight line through the origin, so a tiny batch is never credited
        // with more throughput than it can reach.
        first_y * x / first_x
    } else if x >= last_x {
        last_y
    } else {
        let hi = curve
            .iter()
            .position(|&(px, _)| px >= x)
            .unwrap_or(curve.len() - 1);
        let (x0, y0) = curve[hi - 1];
        let (x1, y1) = curve[hi];
        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    };
    rate * unit * safety
}

/// One command buffer of an anneal: sweeps `sweep_start..sweep_start +
/// sweep_count` of each rung in `beta_start..beta_start + beta_count`, and
/// parts `part_start..part_start + part_count` of each of those sweeps. A
/// chunk is either whole rungs (`sweep_start == 0`, `sweep_count ==
/// sweeps_per_beta`) or a window inside one rung (`beta_count == 1`); the
/// SA and weighted multi-spin kernels take windows. A whole sweep has
/// `part_start == 0` and `part_count` equal to the sweep's part count. A
/// part chunk has `beta_count == 1` and `sweep_count == 1`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// First rung.
    pub beta_start: i32,
    /// Rungs.
    pub beta_count: i32,
    /// First sweep of each rung.
    pub sweep_start: i32,
    /// Sweeps of each rung.
    pub sweep_count: i32,
    /// First colour class or node block of each sweep.
    pub part_start: i32,
    /// Colour classes or node blocks of each sweep.
    pub part_count: i32,
}

impl Chunk {
    /// Whole rungs `beta_start..beta_start + beta_count` of `sweeps_per`
    /// sweeps each, covering part 0 only until the caller sets `part_count`.
    fn rungs(beta_start: i32, beta_count: i32, sweeps_per: usize) -> Self {
        Self {
            beta_start,
            beta_count,
            sweep_start: 0,
            sweep_count: i32::try_from(sweeps_per).unwrap_or(i32::MAX),
            part_start: 0,
            part_count: 1,
        }
    }
}

/// Parts of one sweep on the four pipelines that split a dispatch.
///
/// Dense multi-spin and dense Gibbs have one part per colour class. Dense
/// SA uses node blocks of `ceil(nodes / parts)` from the dense column rate.
/// Global SA uses the same blocks at degree 20, one problem of [`MAX_READS`]
/// reads, and this host's core count: the signature has no degree, and
/// admission and encode pass the real sweep time to [`node_block_parts`].
/// Every other build is one part, the whole sweep.
fn sweep_parts(kernel: Kernel, storage: Storage, colours: usize, nodes: usize) -> usize {
    match (kernel, storage) {
        (Kernel::Msa | Kernel::Gibbs, Storage::Dense) => colours.max(1),
        (Kernel::Sa, Storage::Dense) => {
            let n = nodes.max(1) as f64;
            let sweep_ms = n * n / SA_MATRIX_COLUMNS_PER_SEC * 1000.0;
            node_block_parts(nodes, sweep_ms)
        }
        (Kernel::Sa, Storage::Spill) => {
            let shape = SweepShape {
                kernel: Kernel::Sa,
                storage: Storage::Spill,
                nodes,
                degree: 20.0,
                problems: 1,
                reads: MAX_READS,
                in_flight: 1,
                cores: host_gpu_cores(),
            };
            node_block_parts(nodes, one_sweep_ms(&shape))
        }
        _ => 1,
    }
}

/// Test settings of the batch kernels. The default is production behaviour.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tuning {
    /// Caps `K`, the spin words the weighted multi-spin kernel keeps in
    /// threadgroup memory ([`msa_shared_spins`]).
    pub shared_spins_cap: Option<usize>,
    /// Plans chunks at this many updates per second instead of the measured
    /// rate.
    pub planning_rate: Option<f64>,
    /// Runs an SA model of at most [`SA_MAX_NODES`] nodes on the global
    /// build, which a larger model always takes.
    pub sa_global: bool,
    /// Refuses a model of more nodes, as a node cap below the kernel's own
    /// limit does.
    pub node_cap: Option<usize>,
    /// Caps `K`, the spins the chromatic Gibbs kernel keeps in threadgroup
    /// memory, at most [`GIBBS_MAX_NODES`]. A model of more nodes runs the
    /// spill build.
    pub gibbs_prefix_cap: Option<usize>,
    /// Runs a model on dense-matrix storage
    /// ([`crate::capacity::Storage::Dense`]) whatever tier the capacity
    /// model routes it to. A model with a repeated coupler or a self-loop
    /// is refused.
    pub force_dense: bool,
    /// Keeps a batch on CSR storage whatever tier the capacity model routes
    /// it to, so tests and measurements can compare the two storages.
    pub force_sparse: bool,
    /// Runs an integer (milli) multi-spin model on the `Float32` MSA lane
    /// instead of the integer lane. Applies only when [`Self::msa_weighted_lane`]
    /// is `None`. That path stores real coefficients.
    pub msa_float_lane: bool,
    /// Forces the weighted acceptance lane on both CSR and dense-matrix
    /// storage. `Some` promotes a unit model to wide integer coefficients and
    /// selects that lane. `None` selects the lane from the largest local field
    /// in coefficient steps.
    pub msa_weighted_lane: Option<MsaLane>,
    /// Gives the weighted I32 lane (on both CSR and dense-matrix storage) no
    /// rung threshold table, so every lane takes the exact `-ln(u)` comparison
    /// and tests can compare the two on the same draws.
    pub msa_exact_neglog: bool,
}

/// Threadgroup `kt` table entry count for a dense weighted `I32` dispatch
/// with `field_max` and `tg_limit` bytes of threadgroup memory.
fn dense_i32_kt_entries(field_max: i32, tg_limit: usize) -> usize {
    let base_bytes = 2 * MSA_MATRIX_THREADS * 4;
    let spare = tg_limit.saturating_sub(base_bytes) / 16 * 8;
    (usize::try_from(field_max).unwrap_or(0) + 2)
        .min(MSA_KT_LEN)
        .min(spare)
}

/// Host mirror of `kernels/msa_dense.metal`'s per-rung `kt` eligibility check
/// for dense weighted `I32` dispatches.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct DenseI32KtPlan {
    /// Coefficient step in milli-units (`batch_wide_unit`).
    pub wide_unit: i32,
    /// Maximum local field in units of `wide_unit`.
    pub field_max: i32,
    /// Maximum `g` indexed before the sentinel cutoff (`min(field_max, cut >> 1)`).
    pub g_lim: i32,
    /// Threadgroup `kt` table entry count (`dense_i32_kt_entries`).
    pub kt_len: usize,
    /// Kernel `kt_last` (`g_lim + 1` when eligible, `0` on fallback).
    pub kt_last: u32,
    /// Fixed-point beta from `wide_accept_buffer`.
    pub beta_fixed: i64,
    /// Minimum fixed-point beta for `kt` eligibility (`(table[NEGLOG_LEN - 1] + 1) / 2`).
    pub kt_min_beta: i64,
    /// Minimum floating-point beta corresponding to `kt_min_beta` for this `wide_unit`.
    pub kt_min_beta_f64: f64,
}

/// Host mirror of `kernels/msa_dense.metal`'s per-rung `kt` eligibility check
/// for dense weighted `I32` builds: returns the planned [`DenseI32KtPlan`] for
/// `graph` at `beta` under `device`'s threadgroup memory limit.
///
/// `kt_last > 0` means the kernel populates `kt[0..=kt_last]` with
/// `kt[kt_last] == 0` as the sentinel cutoff; `kt_last == 0` means the rung
/// falls back to exact `-ln(u)` (`wide_accept`).
#[doc(hidden)]
#[must_use]
pub fn dense_i32_kt_plan(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    beta: f32,
) -> DenseI32KtPlan {
    let tg_limit = device.device.max_threadgroup_memory_length() as usize;
    let wide_unit = crate::representation::batch_wide_unit(&[graph]).unwrap_or(1_000);
    let field_max = crate::representation::max_field_milli(graph)
        .and_then(|milli| i32::try_from(milli / i64::from(wide_unit)).ok())
        .unwrap_or(0);
    let kt_len = dense_i32_kt_entries(field_max, tg_limit);
    let table = crate::wide_tables::wide_accept_buffer(
        &[beta],
        wide_unit,
        crate::wide_tables::AcceptRule::Metropolis,
    );
    let neglog_len = crate::wide_tables::NEGLOG_LEN;
    let beta_fixed = table[neglog_len];
    let cut = i32::try_from(table[neglog_len + 1]).unwrap_or(i32::MAX);
    let kt_min_beta = (table[neglog_len - 1] + 1) / 2;
    let kt_min_beta_f64 = (kt_min_beta as f64) * 1000.0
        / (f64::from(wide_unit) * ((1_u64 << crate::wide_tables::FIXED_SHIFT) as f64));
    let g_lim = field_max.min(cut >> 1).max(0);
    let kt_last = if kt_len > 0
        && usize::try_from(g_lim).unwrap_or(usize::MAX) + 2 <= kt_len
        && beta_fixed >= kt_min_beta
    {
        u32::try_from(g_lim + 1).unwrap_or(0)
    } else {
        0
    };
    DenseI32KtPlan {
        wide_unit,
        field_max,
        g_lim,
        kt_len,
        kt_last,
        beta_fixed,
        kt_min_beta,
        kt_min_beta_f64,
    }
}

/// Compact chunk schedule: O(1) host memory for rung and sweep-window plans
/// and O(pieces per sweep) for colour/block-part plans, so long schedules
/// never materialize a per-sweep `Vec<Chunk>`.
#[derive(Clone, Debug)]
enum ChunkPlan {
    /// Each sweep splits into `pieces` of `(part_start, part_count)`,
    /// repeated for every `(beta_idx, sweep)`.
    Parts {
        num_betas: i32,
        sweeps_per: i32,
        pieces: Vec<(i32, i32)>,
    },
    /// Each rung splits into sweep windows of up to `window` sweeps.
    Windows {
        num_betas: i32,
        sweeps_per: i32,
        window: i32,
        parts: i32,
    },
    /// Whole rungs grouped in chunks of up to `betas_per_chunk` rungs.
    Rungs {
        num_betas: i32,
        sweeps_per: i32,
        betas_per_chunk: i32,
        parts: i32,
    },
    /// Explicit chunk list from a test `plan_override`.
    Explicit(Vec<Chunk>),
}

impl ChunkPlan {
    fn len(&self) -> usize {
        match self {
            Self::Parts {
                num_betas,
                sweeps_per,
                pieces,
            } => usize::try_from(*num_betas)
                .unwrap_or(0)
                .saturating_mul(usize::try_from(*sweeps_per).unwrap_or(0))
                .saturating_mul(pieces.len()),
            Self::Windows {
                num_betas,
                sweeps_per,
                window,
                ..
            } => {
                let per_rung = usize::try_from(*sweeps_per)
                    .unwrap_or(0)
                    .div_ceil(usize::try_from(*window).unwrap_or(1).max(1));
                usize::try_from(*num_betas)
                    .unwrap_or(0)
                    .saturating_mul(per_rung)
            }
            Self::Rungs {
                num_betas,
                betas_per_chunk,
                ..
            } => usize::try_from(*num_betas)
                .unwrap_or(0)
                .div_ceil(usize::try_from(*betas_per_chunk).unwrap_or(1).max(1)),
            Self::Explicit(chunks) => chunks.len(),
        }
    }

    fn get(&self, index: usize) -> Option<Chunk> {
        if index >= self.len() {
            return None;
        }
        Some(match self {
            Self::Parts {
                sweeps_per, pieces, ..
            } => {
                let p = pieces.len();
                let s = usize::try_from(*sweeps_per).unwrap_or(1).max(1);
                let per_beta = s * p;
                let beta_start = i32::try_from(index / per_beta).unwrap_or(i32::MAX);
                let rem = index % per_beta;
                let sweep_start = i32::try_from(rem / p).unwrap_or(i32::MAX);
                let (part_start, part_count) = pieces[rem % p];
                Chunk {
                    beta_start,
                    beta_count: 1,
                    sweep_start,
                    sweep_count: 1,
                    part_start,
                    part_count,
                }
            }
            Self::Windows {
                sweeps_per,
                window,
                parts,
                ..
            } => {
                let win = usize::try_from(*window).unwrap_or(1).max(1);
                let per_rung = usize::try_from(*sweeps_per).unwrap_or(1).div_ceil(win);
                let beta_start = i32::try_from(index / per_rung).unwrap_or(i32::MAX);
                let slot = index % per_rung;
                let sweep_start = i32::try_from(slot * win).unwrap_or(i32::MAX);
                let sweep_count = (*window).min(*sweeps_per - sweep_start);
                Chunk {
                    beta_start,
                    beta_count: 1,
                    sweep_start,
                    sweep_count,
                    part_start: 0,
                    part_count: *parts,
                }
            }
            Self::Rungs {
                num_betas,
                sweeps_per,
                betas_per_chunk,
                parts,
            } => {
                let step = usize::try_from(*betas_per_chunk).unwrap_or(1).max(1);
                let beta_start = i32::try_from(index * step).unwrap_or(i32::MAX);
                let beta_count = (*betas_per_chunk).min(*num_betas - beta_start);
                let mut chunk = Chunk::rungs(
                    beta_start,
                    beta_count,
                    usize::try_from(*sweeps_per).unwrap_or(1),
                );
                chunk.part_count = *parts;
                chunk
            }
            Self::Explicit(chunks) => chunks[index],
        })
    }

    fn iter(&self) -> ChunkPlanIter<'_> {
        ChunkPlanIter {
            plan: self,
            index: 0,
            end: self.len(),
        }
    }

    fn to_vec(&self) -> Vec<Chunk> {
        self.iter().collect()
    }
}

struct ChunkPlanIter<'a> {
    plan: &'a ChunkPlan,
    index: usize,
    end: usize,
}

impl Iterator for ChunkPlanIter<'_> {
    type Item = Chunk;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.end {
            return None;
        }
        let chunk = self.plan.get(self.index);
        self.index += 1;
        chunk
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end.saturating_sub(self.index);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ChunkPlanIter<'_> {}

/// Split a beta schedule into a compact [`ChunkPlan`] whose dispatches each
/// land near [`TARGET_DISPATCH_MS`].
///
/// Covers every sweep of `0..num_betas` in order. One sweep touches every spin
/// of every sample, so a rung's cost is `threads * sweeps_per_beta * N` spin
/// updates. When `windows` is set and one rung costs more than a dispatch's
/// budget, each rung splits into windows of whole sweeps instead. `forced_rate`
/// replaces the measured update rate, for tests.
///
/// All kernels can resume mid-schedule: the first chunk initializes, any
/// other restores the carry-over state the previous chunk wrote.
///
/// `part_nodes` holds the nodes of each colour class or node block of one
/// sweep, in part order; an empty slice is one part, the whole sweep. A part
/// costs its share of the sweep's nodes. When there is more than one part
/// and one sweep costs more than the dispatch budget, each sweep splits into
/// chunks of consecutive parts, in part order. Each chunk takes parts while
/// their summed cost fits the budget, and holds one part when that part
/// alone costs the budget. Otherwise the plan is the rung or sweep-window
/// plan, and every chunk covers every part.
#[expect(
    clippy::too_many_arguments,
    reason = "part_nodes is the sweep split beside the existing plan inputs"
)]
fn build_chunk_plan(
    kernel: Kernel,
    dims: &BatchDims,
    groups: usize,
    in_flight: usize,
    cost: f64,
    windows: bool,
    forced_rate: Option<f64>,
    part_nodes: &[usize],
) -> ChunkPlan {
    let num_betas = dims.num_betas.max(1);
    let sweeps_per = dims.sweeps_per.max(1);
    let sweeps_i = i32::try_from(sweeps_per).unwrap_or(i32::MAX);
    let per_sweep = (dims.num_threads as f64) * (dims.n.max(1) as f64) * cost;
    let per_beta = per_sweep * sweeps_per as f64;
    let budget = dispatch_budget(kernel, groups, in_flight, forced_rate);
    let parts = part_nodes.len().max(1);
    let parts_i = i32::try_from(parts).unwrap_or(i32::MAX);

    if parts > 1 && per_sweep > budget {
        let total = part_nodes.iter().sum::<usize>().max(1) as f64;
        let part_cost = |part: usize| per_sweep * part_nodes[part] as f64 / total;
        // `(first part, parts)` of each chunk of one sweep.
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < parts {
            let mut end = start + 1;
            let mut cost = part_cost(start);
            while end < parts && cost + part_cost(end) <= budget {
                cost += part_cost(end);
                end += 1;
            }
            pieces.push((
                i32::try_from(start).unwrap_or(i32::MAX),
                i32::try_from(end - start).unwrap_or(i32::MAX),
            ));
            start = end;
        }
        return ChunkPlan::Parts {
            num_betas,
            sweeps_per: sweeps_i,
            pieces,
        };
    }
    if windows && sweeps_per > 1 && budget < per_beta.max(1.0) {
        let window = units_per_dispatch(budget, per_sweep, sweeps_i);
        return ChunkPlan::Windows {
            num_betas,
            sweeps_per: sweeps_i,
            window,
            parts: parts_i,
        };
    }
    let betas_per_chunk = units_per_dispatch(budget, per_beta, num_betas);
    ChunkPlan::Rungs {
        num_betas,
        sweeps_per: sweeps_i,
        betas_per_chunk,
        parts: parts_i,
    }
}

/// Materialize [`build_chunk_plan`] into a `Vec<Chunk>` for callers that need
/// an explicit slice (cluster window list and tests).
#[expect(clippy::too_many_arguments, reason = "forwards to build_chunk_plan")]
fn chunk_plan(
    kernel: Kernel,
    dims: &BatchDims,
    groups: usize,
    in_flight: usize,
    cost: f64,
    windows: bool,
    forced_rate: Option<f64>,
    part_nodes: &[usize],
) -> Vec<Chunk> {
    build_chunk_plan(
        kernel,
        dims,
        groups,
        in_flight,
        cost,
        windows,
        forced_rate,
        part_nodes,
    )
    .to_vec()
}

/// The command buffers of one Otsuka cluster anneal.
pub(crate) struct ClusterPlan {
    /// `(first sweep, sweeps)` of each command buffer, covering the schedule
    /// in order.
    pub(crate) windows: Vec<(usize, usize)>,
    /// Planned milliseconds of one sweep of every anneal.
    pub(crate) sweep_ms: f64,
}

/// [`chunk_plan`] for a cluster anneal: one rung of `sweeps` sweeps, split
/// into windows, for `anneals` threadgroups of an `n`-node model at `cost`
/// times the SA rate. The SA occupancy curve is linear below its first
/// point, so a few threadgroups are not credited with the rate of a full
/// GPU. `forced_rate` replaces the measured rate, for tests.
pub(crate) fn cluster_plan(
    anneals: usize,
    n: usize,
    sweeps: usize,
    cost: f64,
    forced_rate: Option<f64>,
) -> ClusterPlan {
    let dims = BatchDims {
        n,
        num_betas: 1,
        sweeps_per: sweeps,
        num_threads: anneals,
        num_problems: 1,
        num_reads: anneals,
        packed_size: 0,
    };
    let windows = chunk_plan(Kernel::Sa, &dims, anneals, 1, cost, true, forced_rate, &[])
        .into_iter()
        .map(|c| {
            (
                usize::try_from(c.sweep_start).unwrap_or(0),
                usize::try_from(c.sweep_count).unwrap_or(0),
            )
        })
        .collect();
    let budget = dispatch_budget(Kernel::Sa, anneals, 1, forced_rate);
    let per_sweep = anneals.max(1) as f64 * n.max(1) as f64 * cost;
    ClusterPlan {
        windows,
        sweep_ms: per_sweep / budget * TARGET_DISPATCH_MS,
    }
}

/// Updates one dispatch may run: [`TARGET_DISPATCH_MS`] at the estimated
/// rate, or at `forced_rate` when set.
fn dispatch_budget(
    kernel: Kernel,
    groups: usize,
    in_flight: usize,
    forced_rate: Option<f64>,
) -> f64 {
    // Concurrent batches share the aggregate rate at their combined occupancy.
    // Reserve the full stream window even while priming or draining it.
    let in_flight = in_flight.max(1);
    let rate = forced_rate.unwrap_or_else(|| {
        estimated_updates_per_sec(kernel, groups.saturating_mul(in_flight)) / in_flight as f64
    });
    TARGET_DISPATCH_MS / 1000.0 * rate
}

/// Whole units of `per_unit` updates that fit `budget`, in `1..=max`.
fn units_per_dispatch(budget: f64, per_unit: f64, max: i32) -> i32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to 1..=max immediately below"
    )]
    let limit =
        ((budget / per_unit.max(1.0)).floor() as i64).clamp(1, i64::from(max.max(1))) as i32;
    limit
}

fn dispatch_beta_limit(
    kernel: Kernel,
    per_beta: f64,
    groups: usize,
    in_flight: usize,
    num_betas: i32,
) -> i32 {
    units_per_dispatch(
        dispatch_budget(kernel, groups, in_flight, None),
        per_beta,
        num_betas,
    )
}

/// Bound slot commands with the batch estimate, reserving both resident pools.
pub(crate) fn msa_step_limit(n: usize, groups: usize, slice: usize) -> usize {
    dispatch_beta_limit(
        Kernel::Msa,
        groups as f64 * n.max(1) as f64,
        groups,
        2,
        slice.clamp(1, MAX_SWEEPS) as i32,
    ) as usize
}

/// Whether Gibbs uses the chromatic (node-parallel) kernel — the default.
///
/// `block_gibbs_parallel` puts one threadgroup per *sample* and lets its
/// threads split each color's nodes over `threadgroup`-shared state, exploiting
/// the chromatic independence of a sweep. `block_gibbs_sampler` instead runs
/// one thread per read and walks all N nodes serially. Measured on an M4 Max
/// over the full Advantage2 topology (4577 nodes): 36.5 vs 13.2 jobs/s — 2.75x
/// — at equal solution quality (mean best energy within 0.01%, same diversity).
///
/// v0.2 shipped the sequential kernel as its default (`parallel=False`), so it
/// has more field exposure; `QUIP_METAL_GIBBS_SEQUENTIAL=1` forces it as an
/// escape hatch. SA is unaffected — its incremental delta-energy chain is
/// inherently serial, so it has no node-parallel variant.
pub(crate) fn gibbs_node_parallel() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("QUIP_METAL_GIBBS_SEQUENTIAL").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// Parses `QUIP_METAL_MSA_FOUR_COLOR`: on unless `0`, `false`, or `off`.
fn four_color_from(value: Option<&str>) -> bool {
    !matches!(
        value.map(str::to_ascii_lowercase).as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Whether the multi-spin MSA kernel uses the Advantage2 four-colouring — the
/// default. Set `QUIP_METAL_MSA_FOUR_COLOR` to `0`, `false`, or `off`
/// (case-insensitive) to disable it and fall back to the greedy colouring.
/// `build_with_advantage2_coloring` already falls back to the greedy colouring
/// when the graph is not Advantage2.
///
/// Read once per process so a streaming session keeps the same update order.
/// Other kernels always use their usual coloring.
fn msa_four_color() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| four_color_from(std::env::var("QUIP_METAL_MSA_FOUR_COLOR").ok().as_deref()))
}

/// Largest `N` the kernel's fixed-size arrays admit. For MSA this is the
/// threadgroup cap that the resident, streaming, and combined paths route
/// by; the batch path admits more nodes on the unit and weighted spill builds.
pub(crate) fn kernel_max_nodes(kernel: Kernel) -> usize {
    match kernel {
        Kernel::Sa => SA_MAX_NODES,
        Kernel::Msa => MSA_MAX_NODES,
        Kernel::Gibbs => GIBBS_MAX_NODES,
    }
}

fn score_spins(spins: &[i8], graph: &IsingGraph) -> SamplerResult {
    let energy = energy_milli(spins, &graph.h, &graph.j, &graph.edges);
    SamplerResult {
        spins: spins.to_vec(),
        energy_milli: energy,
    }
}

/// Largest `sum |h| + sum |J|` in whole units for which the kernel's `int`
/// energy cannot overflow: every term is at most 1000 in magnitude per unit.
pub(crate) const DEVICE_ENERGY_MAX_UNITS: f64 = (i32::MAX / 1000) as f64;

/// Whether the multi-spin kernel's energy equals consensus `energy_milli` for
/// `graph`. The kernel truncates each coefficient to `i8` and sums in `int`,
/// so it matches only when every coefficient is a whole number in `i8` range
/// and the total magnitude cannot overflow. Consensus instances always pass.
pub(crate) fn device_energy_exact(graph: &IsingGraph) -> bool {
    let whole = |v: f64| v.is_finite() && v.fract() == 0.0 && (-128.0..=127.0).contains(&v);
    let mut units = 0.0;
    for &v in graph.h.iter().chain(graph.j.iter()) {
        if !whole(v) {
            return false;
        }
        units += v.abs();
    }
    units <= DEVICE_ENERGY_MAX_UNITS
}

/// Jobs harvested with device energies so far, for the 1-in-1,000 audit.
static ENERGY_AUDIT_JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// One device-energy job in this many is rescored on the host.
const ENERGY_AUDIT_EVERY: u64 = 1000;

/// The executed schedule shape Metal runs for `params`: effective
/// `sweeps_per_beta`, rung count (`(num_sweeps / sweeps_per_beta).max(1)`),
/// and total executed sweeps (`rungs * sweeps_per_beta`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScheduleDims {
    pub(crate) sweeps_per_beta: usize,
    pub(crate) rungs: usize,
    pub(crate) executed_sweeps: usize,
}

/// Derive the schedule dimensions Metal executes, refusing overflow or
/// requested / executed sweeps past [`MAX_SWEEPS`].
pub(crate) fn schedule_dims(params: &SampleParams) -> Result<ScheduleDims, SampleError> {
    let sweeps_per_beta = params.sweeps_per_beta.max(1);
    let rungs = (params.num_sweeps / sweeps_per_beta).max(1);
    let executed_sweeps = rungs.checked_mul(sweeps_per_beta).ok_or_else(|| {
        SampleError::TooLarge(format!(
            "num_sweeps={} with sweeps_per_beta={sweeps_per_beta} overflows Metal sampler limit {MAX_SWEEPS}",
            params.num_sweeps
        ))
    })?;
    if params.num_sweeps > MAX_SWEEPS || executed_sweeps > MAX_SWEEPS {
        return Err(SampleError::TooLarge(format!(
            "num_sweeps={} (executed_sweeps={executed_sweeps}, sweeps_per_beta={sweeps_per_beta}) \
             exceeds Metal sampler limit {MAX_SWEEPS}",
            params.num_sweeps
        )));
    }
    Ok(ScheduleDims {
        sweeps_per_beta,
        rungs,
        executed_sweeps,
    })
}

/// The physical graph a kernel executes: `graph` with constant self-loops
/// `(u, u)` stripped, or borrowed directly when none are present.
pub(crate) fn physical_graph(graph: &IsingGraph) -> std::borrow::Cow<'_, IsingGraph> {
    match crate::representation::without_self_loops(graph) {
        Some(stripped) => std::borrow::Cow::Owned(stripped),
        None => std::borrow::Cow::Borrowed(graph),
    }
}

/// The default `(hot, cold)` beta range of `graph` after stripping constant
/// self-loops, matching the graph the kernels execute.
pub(crate) fn default_beta_range(graph: &IsingGraph) -> (f64, f64) {
    default_ising_beta_range(&physical_graph(graph))
}

/// Beta schedule of the kind `schedule` names, cast to f32 for kernel upload,
/// plus sweeps-per-beta.
///
/// Uses the shared f64 schedule on the loop-stripped physical graph and casts
/// each element to f32 — for a geometric ladder, bit-identical to the prior
/// in-crate f32 schedule.
pub(crate) fn build_beta_schedule(
    graph: &IsingGraph,
    num_sweeps: usize,
    sweeps_per_beta: usize,
    beta_range: Option<(f64, f64)>,
    schedule: BetaSchedule,
) -> (Vec<f32>, usize) {
    let sweeps_per = sweeps_per_beta.max(1);
    let num_betas = (num_sweeps / sweeps_per).max(1);
    let (hot, cold) = beta_range.unwrap_or_else(|| default_beta_range(graph));
    let sched: Vec<f32> = schedule
        .build(hot, cold, num_betas)
        .iter()
        .map(|&b| b as f32)
        .collect();
    (sched, sweeps_per)
}

/// Ladder staging budget `(recommended_working_set, max_buffer_length)` of a
/// Metal device. Both Float32 routing (`combined`) and GPU upload (`sampler`)
/// apply this exact budget to `capacity::check_ladders` before building any
/// ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LadderBudget {
    pub(crate) staging_bytes: usize,
    pub(crate) max_buffer_bytes: usize,
}

impl LadderBudget {
    pub(crate) fn of_device(device: &metal::DeviceRef) -> Self {
        Self {
            staging_bytes: usize::try_from(device.recommended_max_working_set_size())
                .unwrap_or(usize::MAX),
            max_buffer_bytes: usize::try_from(device.max_buffer_length()).unwrap_or(usize::MAX),
        }
    }

    pub(crate) fn host_fallback() -> Self {
        let limits = host_device_limits();
        Self {
            staging_bytes: limits.usable_bytes(),
            max_buffer_bytes: limits.max_buffer_bytes,
        }
    }

    /// Ladder budget of the Metal device at `device_index`, or host fallback
    /// limits when no Metal device exists at that index. Queries
    /// `MTLCopyAllDevices()` at most once per process so routing never
    /// contends on repeated device enumeration.
    pub(crate) fn for_device_index(device_index: usize) -> Self {
        static DEVICE_BUDGETS: std::sync::OnceLock<Vec<LadderBudget>> = std::sync::OnceLock::new();
        let budgets = DEVICE_BUDGETS.get_or_init(|| {
            metal::Device::all()
                .iter()
                .map(|device| Self::of_device(device))
                .collect()
        });
        budgets
            .get(device_index)
            .copied()
            .unwrap_or_else(Self::host_fallback)
    }
}

/// A Metal beta schedule resolved once from the loop-stripped physical graph.
/// Carries the exact `f64` reported ladder and the `f32` narrowed schedule
/// used by Float32 eligibility and GPU upload so no step rebuilds a ladder.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedMetalSchedule {
    pub(crate) ladder: quip_solver_core::BetaLadder,
    pub(crate) beta_f32: Vec<f32>,
}

/// Resolve a Metal schedule once from a loop-stripped `physical` graph after
/// checking `budget` so no ladder is allocated for an over-budget request.
pub(crate) fn resolve_metal_schedule(
    physical: &IsingGraph,
    params: &SampleParams,
    budget: LadderBudget,
    accept_table: bool,
) -> Result<ResolvedMetalSchedule, SampleError> {
    let dims = schedule_dims(params)?;
    crate::capacity::check_ladders(
        1,
        dims.rungs,
        accept_table,
        budget.staging_bytes,
        budget.max_buffer_bytes,
    )
    .map_err(|e| SampleError::TooLarge(format!("1 ladders of {} rungs: {e}", dims.rungs)))?;
    let (hot, cold) = params
        .beta_range
        .unwrap_or_else(|| default_ising_beta_range(physical));
    let betas = params.schedule.build(hot, cold, dims.rungs);
    let beta_f32: Vec<f32> = betas.iter().map(|&b| b as f32).collect();
    Ok(ResolvedMetalSchedule {
        ladder: quip_solver_core::BetaLadder {
            kind: params.schedule,
            betas,
        },
        beta_f32,
    })
}

/// Resolved ladder of a completed synchronous solve, keyed by the exact
/// `(graph, params)` that ran so `Sampler::beta_ladder` reports the executed
/// ladder without re-reading live settings or rebuilding it.
#[derive(Clone, Debug)]
pub(crate) struct ExecutedSolve {
    h_bits: Vec<u64>,
    j_bits: Vec<u64>,
    edges: Vec<(usize, usize)>,
    num_reads: usize,
    num_sweeps: usize,
    sweeps_per_beta: usize,
    beta_range_bits: Option<(u64, u64)>,
    schedule: BetaSchedule,
    seed: u64,
    pub(crate) ladder: quip_solver_core::BetaLadder,
}

impl ExecutedSolve {
    pub(crate) fn new(
        graph: &IsingGraph,
        params: &SampleParams,
        ladder: quip_solver_core::BetaLadder,
    ) -> Self {
        Self {
            h_bits: graph.h.iter().map(|v| v.to_bits()).collect(),
            j_bits: graph.j.iter().map(|v| v.to_bits()).collect(),
            edges: graph.edges.to_vec(),
            num_reads: params.num_reads,
            num_sweeps: params.num_sweeps,
            sweeps_per_beta: params.sweeps_per_beta,
            beta_range_bits: params.beta_range.map(|(a, b)| (a.to_bits(), b.to_bits())),
            schedule: params.schedule,
            seed: params.seed,
            ladder,
        }
    }

    pub(crate) fn matches(&self, graph: &IsingGraph, params: &SampleParams) -> bool {
        self.num_reads == params.num_reads
            && self.num_sweeps == params.num_sweeps
            && self.sweeps_per_beta == params.sweeps_per_beta
            && self.beta_range_bits == params.beta_range.map(|(a, b)| (a.to_bits(), b.to_bits()))
            && self.schedule == params.schedule
            && self.seed == params.seed
            && self.edges.as_slice() == graph.edges.as_ref()
            && self.h_bits.len() == graph.h.len()
            && self.j_bits.len() == graph.j.len()
            && self
                .h_bits
                .iter()
                .zip(graph.h.iter())
                .all(|(&a, &b)| a == b.to_bits())
            && self
                .j_bits
                .iter()
                .zip(graph.j.iter())
                .all(|(&a, &b)| a == b.to_bits())
    }
}

/// The kernels' `uint` seed argument, mixed from all 64 bits of a host seed.
///
/// The kernel RNG state is 32-bit, so the seed must be narrowed. Keeping the
/// low half made seeds that differ only in their high 32 bits run identical
/// trajectories. The `SplitMix64` finalizer spreads every input bit over the
/// high word it returns, so any change to the seed changes the kernel seed,
/// short of a 2^-32 collision.
pub(crate) fn kernel_seed(seed: u64) -> u32 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // The high word always fits, so the cast never truncates.
    (z >> 32) as u32
}

/// Unpack one read's bit-packed spins (LSB-first per byte, bit=1 -> -1,
/// bit=0 -> +1; matches the kernel's `set_spin_packed`). Identical to the
/// CUDA crate's unpacker — both kernels share the v0.2 packing convention.
///
/// `packed` is expected to hold `n.div_ceil(8)` bytes. A short slice reads as
/// zero past its end (i.e. `+1`, the initialized value) instead of panicking:
/// the caller sizes both the allocation and the harvest count from the same
/// `packed_size`, so a mismatch is a bug, not a reason to abort the miner.
pub(crate) fn unpack_spins(packed: &[i8], n: usize) -> Vec<i8> {
    let mut spins = vec![1i8; n];
    for (i, s) in spins.iter_mut().enumerate() {
        let byte = packed.get(i >> 3).copied().unwrap_or(0) as u8;
        let bit = (byte >> (i & 7)) & 1;
        *s = if bit == 1 { -1 } else { 1 };
    }
    spins
}

/// One built topology and the device buffers that depend only on its edges.
#[derive(Debug)]
pub(crate) struct CachedTopology {
    pub(crate) n: usize,
    pub(crate) edges: std::sync::Arc<[(usize, usize)]>,
    pub(crate) four_color: bool,
    /// What `topo` holds: CSR and colours, or less for dense-matrix storage.
    pub(crate) kind: TopologyKind,
    pub(crate) topo: SelfFeedingTopology,
    pub(crate) colors: Vec<metal::Buffer>,
    pub(crate) row: metal::Buffer,
    pub(crate) col: metal::Buffer,
}

impl CachedTopology {
    /// Bytes of the device buffers this topology holds.
    pub(crate) fn allocated_bytes(&self) -> usize {
        std::iter::once(&self.row)
            .chain([&self.col])
            .chain(&self.colors)
            .map(|buffer| usize::try_from(buffer.length()).unwrap_or(usize::MAX))
            .fold(0, usize::saturating_add)
    }
}

/// Bytes [`TopologyCache::get_or_build`] allocates for the CSR topology of
/// `graph` with `four_color`: `row_ptr`, `col_ind`, and the colour starts,
/// counts, and nodes, each at least one `int`. The colouring is the one
/// `host_topology` builds, so `starts` and `counts` hold one entry per class
/// and `nodes` holds one entry per node.
pub(crate) fn csr_topology_bytes(graph: &IsingGraph, four_color: bool) -> [usize; 5] {
    let colors = SelfFeedingTopology::colors_only(graph, four_color).colors;
    let int = |entries: usize| entries.max(1).saturating_mul(4);
    [
        int(graph.num_nodes().saturating_add(1)),
        int(graph.edges.len().saturating_mul(2)),
        int(colors.starts.len()),
        int(colors.counts.len()),
        int(colors.nodes.len()),
    ]
}

/// Single cached topology. A miss replaces the entry.
#[derive(Debug, Default)]
pub(crate) struct TopologyCache {
    slot: std::sync::Mutex<Option<std::sync::Arc<CachedTopology>>>,
}

impl TopologyCache {
    /// The cached entry, whatever topology it holds.
    pub(crate) fn entry(&self) -> Option<std::sync::Arc<CachedTopology>> {
        self.slot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    /// Whether `entry` is what [`Self::get_or_build`] returns for `graph`.
    pub(crate) fn holds(entry: &CachedTopology, graph: &IsingGraph, four_color: bool) -> bool {
        entry.n == graph.num_nodes()
            && entry.four_color == four_color
            && entry.kind == TopologyKind::Csr
            && entry.edges == graph.edges
    }

    pub(crate) fn get_or_build(
        &self,
        device: &crate::metal_device::MetalDevice,
        graph: &IsingGraph,
        four_color: bool,
    ) -> Result<std::sync::Arc<CachedTopology>, SampleError> {
        self.get_or_build_as(device, graph, four_color, TopologyKind::Csr)
    }

    /// [`Self::get_or_build`] for dense-matrix storage: the colouring alone,
    /// with no CSR on the host or the device.
    pub(crate) fn get_or_build_colors(
        &self,
        device: &crate::metal_device::MetalDevice,
        graph: &IsingGraph,
        four_color: bool,
    ) -> Result<std::sync::Arc<CachedTopology>, SampleError> {
        self.get_or_build_as(device, graph, four_color, TopologyKind::Colors)
    }

    /// [`Self::get_or_build`] for the dense-matrix SA kernel: no CSR and no
    /// colouring.
    pub(crate) fn get_or_build_bare(
        &self,
        device: &crate::metal_device::MetalDevice,
        graph: &IsingGraph,
    ) -> Result<std::sync::Arc<CachedTopology>, SampleError> {
        self.get_or_build_as(device, graph, false, TopologyKind::Bare)
    }

    fn get_or_build_as(
        &self,
        device: &crate::metal_device::MetalDevice,
        graph: &IsingGraph,
        four_color: bool,
        kind: TopologyKind,
    ) -> Result<std::sync::Arc<CachedTopology>, SampleError> {
        let mut slot = self
            .slot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(entry) = slot.as_ref() {
            if entry.n == graph.num_nodes()
                && entry.four_color == four_color
                && entry.kind == kind
                && entry.edges == graph.edges
            {
                return Ok(std::sync::Arc::clone(entry));
            }
        }
        let topo = host_topology(graph, four_color, kind);
        let cached = std::sync::Arc::new(build_cached_topology(
            device, graph, four_color, kind, topo,
        )?);
        *slot = Some(std::sync::Arc::clone(&cached));
        Ok(cached)
    }
}

/// The host arrays a cached topology of `kind` holds for `graph`.
fn host_topology(graph: &IsingGraph, four_color: bool, kind: TopologyKind) -> SelfFeedingTopology {
    match kind {
        TopologyKind::Bare => SelfFeedingTopology::bare(graph.num_nodes()),
        TopologyKind::Colors => SelfFeedingTopology::colors_only(graph, four_color),
        TopologyKind::Csr if four_color => {
            SelfFeedingTopology::build_with_advantage2_coloring(graph)
        }
        TopologyKind::Csr => SelfFeedingTopology::build(graph),
    }
}

/// The device buffers of `topo`, the host topology of `kind` for `graph`.
fn build_cached_topology(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    four_color: bool,
    kind: TopologyKind,
    topo: SelfFeedingTopology,
) -> Result<CachedTopology, SampleError> {
    let colors = [&topo.colors.starts, &topo.colors.counts, &topo.colors.nodes]
        .into_iter()
        .map(|values| checked_buffer(device.try_buffer_from_slice(&pad_i32(values))))
        .collect::<Result<_, _>>()?;
    let zero = [0i32];
    let base_row: &[i32] = if topo.row_ptr.is_empty() {
        &zero
    } else {
        &topo.row_ptr
    };
    let base_col: &[i32] = if topo.nnz == 0 { &zero } else { &topo.col_ind };
    let row = checked_buffer(device.try_buffer_from_slice(base_row))?;
    let col = checked_buffer(device.try_buffer_from_slice(base_col))?;
    Ok(CachedTopology {
        n: graph.num_nodes(),
        edges: std::sync::Arc::clone(&graph.edges),
        four_color,
        kind,
        topo,
        colors,
        row,
        col,
    })
}

/// What a cached topology holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TopologyKind {
    /// The CSR arrays and the colouring.
    Csr,
    /// The colouring alone, for the dense-matrix multi-spin kernel: `topo`
    /// has no CSR arrays, and `row` and `col` are four-byte stubs.
    Colors,
    /// Neither, for the dense-matrix SA kernel: `topo` has no CSR arrays and
    /// no colours.
    Bare,
}

/// Free shared-storage buffers for later batches. At most 64.
#[derive(Debug, Default)]
pub(crate) struct BufferPool {
    free: std::sync::Mutex<Vec<metal::Buffer>>,
}

impl BufferPool {
    /// Bytes still allocated in the free list, unavailable to other device users.
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.free
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .iter()
            .map(|buffer| usize::try_from(buffer.length()).unwrap_or(usize::MAX))
            .fold(0, usize::saturating_add)
    }

    /// Smallest free buffer with `len <= length <= 2 * len`, else a new
    /// shared buffer, refusing as a capacity error when the device cannot
    /// allocate one.
    pub(crate) fn take(
        &self,
        device: &metal::DeviceRef,
        len: u64,
    ) -> Result<metal::Buffer, SampleError> {
        let max_buffer_bytes = device_limits(device).max_buffer_bytes as u64;
        if len > max_buffer_bytes {
            return Err(SampleError::TooLarge(format!(
                "buffer needs {len} bytes, limit is {max_buffer_bytes}"
            )));
        }
        match self.take_free(len) {
            Some(buf) => Ok(buf),
            None => checked_buffer(crate::metal_device::try_new_buffer(
                device,
                len,
                metal::MTLResourceOptions::StorageModeShared,
            )),
        }
    }

    /// Bytes that [`Self::take`] of each of `lens`, in order, allocates
    /// anew: a length that a free buffer of `len..=2 * len` bytes serves
    /// reuses it and allocates nothing.
    pub(crate) fn new_bytes(&self, lens: &[u64]) -> usize {
        let mut free: Vec<u64> = self
            .free
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .iter()
            .map(|buffer| buffer.length())
            .collect();
        let mut new = 0usize;
        for &len in lens {
            let reused = free
                .iter()
                .enumerate()
                .filter(|&(_, &length)| length >= len && length <= len.saturating_mul(2))
                .min_by_key(|&(_, &length)| length)
                .map(|(index, _)| index);
            match reused {
                Some(index) => {
                    free.swap_remove(index);
                }
                None => new = new.saturating_add(usize::try_from(len).unwrap_or(usize::MAX)),
            }
        }
        new
    }

    /// The smallest free buffer that fits `len`, if any.
    fn take_free(&self, len: u64) -> Option<metal::Buffer> {
        let mut free = self
            .free
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut best_index = None;
        let mut best_len = u64::MAX;
        for (index, buf) in free.iter().enumerate() {
            let length = buf.length();
            if length >= len && length <= len.saturating_mul(2) && length < best_len {
                best_index = Some(index);
                best_len = length;
            }
        }
        best_index.map(|index| free.swap_remove(index))
    }

    /// Keep `buf` if the pool holds fewer than 64 buffers.
    pub(crate) fn give(&self, buf: metal::Buffer) {
        let mut free = self
            .free
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if free.len() < 64 {
            free.push(buf);
        }
    }
}

/// Copy `data` into a pooled shared buffer.
///
/// An empty slice becomes a 4-byte zero stub, matching
/// [`crate::metal_device::MetalDevice::new_buffer_from_slice`].
fn pooled_from_slice<T: Copy>(
    pool: &BufferPool,
    device: &metal::DeviceRef,
    data: &[T],
) -> Result<metal::Buffer, SampleError> {
    let bytes = std::mem::size_of_val(data);
    if bytes == 0 {
        let buf = pool.take(device, 4)?;
        // SAFETY: `take(4)` returns StorageModeShared storage of at least 4
        // bytes, so `contents()` maps those bytes on the host. The write stays
        // inside that mapping.
        unsafe {
            std::ptr::write_bytes(buf.contents().cast::<u8>(), 0, 4);
        }
        return Ok(buf);
    }
    let buf = pool.take(device, bytes as u64)?;
    // SAFETY: `take` returns StorageModeShared storage of at least `bytes`
    // bytes, so `contents()` is a non-null host mapping of that many bytes.
    // `data` is a separate allocation and cannot overlap the mapping.
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr().cast::<u8>(),
            buf.contents().cast::<u8>(),
            bytes,
        );
    }
    Ok(buf)
}

/// A prepared batch retaining its inputs and carry-over state between chunks.
/// Only `commit_next` submits work, with at most one unfinished chunk per batch.
pub(crate) struct EncodedBatch {
    /// Energies come from the kernel's `final_energies` buffer instead of the host rescore.
    device_energy: bool,
    /// The single active (in-flight or most recently completed) command buffer.
    /// Completed command buffers are retired into the running timing/status
    /// aggregates before the next chunk commits, keeping host memory bounded
    /// by the in-flight window regardless of total sweep count.
    active_cmd: Option<metal::CommandBuffer>,
    /// Number of chunks committed so far.
    committed_chunks: usize,
    /// Accumulated GPU microseconds across already-retired command buffers.
    retired_gpu_us: u64,
    /// Longest already-retired chunk in microseconds.
    retired_max_chunk_us: u64,
    /// First non-`Completed` status observed on an already-retired chunk.
    retired_failed: Option<metal::MTLCommandBufferStatus>,
    /// Per-chunk GPU microseconds, recorded only when a caller opts in via
    /// [`Self::enable_chunk_timings`] (tests and measurement harnesses).
    chunk_timings: Option<Vec<u64>>,
    d_samples: metal::Buffer,
    n: usize,
    num_reads: usize,
    num_problems: usize,
    packed_size: usize,
    queue: metal::CommandQueue,
    pipeline: metal::ComputePipelineState,
    /// [`PipelineId::name`] of `pipeline`.
    pipeline_name: &'static str,
    /// The work layout of a sparse weighted integer-coefficient batch.
    weighted_layout: Option<WeightedLayout>,
    inputs: InputBuffers,
    out: DispatchBuffers,
    dims: BatchDims,
    kstate: KernelEncode,
    wide_accept: Option<(u64, metal::Buffer)>,
    /// Milli per kernel unit: the batch scale of a wide batch, and 1 for
    /// every other tier. Only a batch at 1 may return device energies.
    wide_unit: i32,
    /// The batch holds wide coefficients as `int8_t`.
    #[cfg(test)]
    i8_storage: bool,
    colors: Vec<metal::Buffer>,
    num_colors: i32,
    groups: usize,
    threads_per_group: usize,
    plan: ChunkPlan,
    /// Colour classes or node blocks in one sweep. A part chunk's
    /// `part_count` is 1, so the kernel reads the total from here.
    num_parts: i32,
    /// Retains the topology buffers after a later miss replaces the device slot.
    #[expect(
        dead_code,
        reason = "keeps cached Metal buffers alive until the batch drops"
    )]
    cached: std::sync::Arc<CachedTopology>,
    pool: std::sync::Arc<BufferPool>,
    /// Multi-spin and SA carry-over buffers rented from `pool`.
    pooled: Vec<metal::Buffer>,
    /// The storage tier the batch runs on.
    pub(crate) storage: crate::capacity::Storage,
}

impl EncodedBatch {
    /// Actual `kt_len` encoded into slot 29 (`MsaWindow.kt_len`) on dense
    /// multi-spin dispatches, or `0` on every other dispatch.
    fn dense_kt_len(&self) -> usize {
        match &self.kstate {
            KernelEncode::Msa {
                dense_window: Some((_, kt_len, _)),
                ..
            } => usize::try_from(*kt_len).unwrap_or(0),
            _ => 0,
        }
    }

    /// Record per-chunk GPU timings for [`Self::chunk_us`] (opt-in for tests
    /// and measurement harnesses; left off in production so memory stays O(1)).
    fn enable_chunk_timings(&mut self) {
        if self.chunk_timings.is_none() {
            self.chunk_timings = Some(Vec::new());
        }
    }

    /// Fold a finished `active_cmd` into the running aggregates and release
    /// its Metal handle, returning its `(start, end)` GPU span if present.
    fn retire_active(&mut self) -> Option<(f64, f64)> {
        let cmd = self.active_cmd.take()?;
        let status = cmd.status();
        if status != metal::MTLCommandBufferStatus::Completed && self.retired_failed.is_none() {
            self.retired_failed = Some(status);
        }
        let span = gpu_span(&cmd);
        let us = gpu_time_us(&cmd);
        self.retired_gpu_us = self.retired_gpu_us.saturating_add(us);
        self.retired_max_chunk_us = self.retired_max_chunk_us.max(us);
        if let Some(timings) = &mut self.chunk_timings {
            timings.push(us);
        }
        span
    }

    /// Submit one chunk after its predecessor retires, checking cancellation
    /// and any prior command-buffer failure (active or already retired)
    /// immediately before commit. Preparing all command buffers up front can
    /// deadlock at Metal's queue limit of 64 outstanding command buffers.
    pub(crate) fn commit_next(&mut self, mut cancelled: impl FnMut() -> bool) -> bool {
        if cancelled() || self.failed_status().is_some() {
            return false;
        }
        let Some(chunk) = self.plan.get(self.committed_chunks) else {
            return false;
        };
        let _ = self.retire_active();
        let cmd = self.queue.new_command_buffer().to_owned();
        let encoder = cmd.new_compute_command_encoder();
        self.encode_chunk(encoder, chunk);
        encoder.end_encoding();
        if cancelled() {
            return false;
        }
        cmd.commit();
        self.active_cmd = Some(cmd);
        self.committed_chunks += 1;
        true
    }

    fn encode_chunk(&self, encoder: &metal::ComputeCommandEncoderRef, chunk: Chunk) {
        let Chunk {
            beta_start,
            beta_count,
            sweep_start,
            sweep_count,
            part_start,
            part_count,
        } = chunk;
        encoder.set_compute_pipeline_state(&self.pipeline);
        bind_shared_args(encoder, &self.inputs, &self.out, &self.dims);
        match &self.kstate {
            KernelEncode::Sa { persist } => {
                bind_sa_chunk(encoder, persist, chunk);
                // Local SA has no part arguments. Dense and global SA do.
                if self.storage != Storage::Threadgroup {
                    set_bytes_i32(encoder, 25, part_start);
                    set_bytes_i32(encoder, 26, part_count);
                    set_bytes_i32(encoder, 27, self.num_parts);
                }
            }
            KernelEncode::Gibbs {
                persist,
                shared_spins,
            } => {
                self.bind_colors(encoder, 0);
                bind_color_kernel_chunk(encoder, persist, beta_start, beta_count);
                // Only the chromatic kernel declares these; the sequential
                // kernel ignores them and its plans never window a rung.
                set_bytes_i32(encoder, 26, sweep_start);
                set_bytes_i32(encoder, 27, sweep_count);
                if self.storage == Storage::Dense {
                    // Slot 28 is free on the dense kernel. The spill kernel
                    // keeps its shared-spin count there.
                    set_bytes_i32s(encoder, 28, &[part_start, part_count, self.num_parts]);
                } else if let Some(shared) = shared_spins {
                    set_bytes_i32(encoder, 28, *shared);
                }
            }
            KernelEncode::Msa {
                persist,
                words,
                state_bytes,
                shared_spins,
                dense_window,
                weighted,
            } => {
                self.bind_colors(encoder, *words);
                set_bytes_i32(encoder, 21, beta_start);
                set_bytes_i32(encoder, 22, beta_count);
                encoder.set_buffer(23, Some(&persist.0), 0);
                if let Some(aux) = &persist.1 {
                    encoder.set_buffer(24, Some(aux), 0);
                }
                encoder.set_threadgroup_memory_length(0, *state_bytes);
                // Every multi-spin entry declares the sweep window. Only a
                // sparse spill entry declares `K`.
                set_bytes_i32(encoder, 27, sweep_start);
                set_bytes_i32(encoder, 28, sweep_count);
                if let Some(shared) = shared_spins {
                    set_bytes_i32(encoder, 26, *shared);
                }
                if let Some((field_max, kt_len, tg_spin_words)) = dense_window {
                    // Slot 29 holds the colour-class window plus `field_max`,
                    // `kt_len`, and `tg_spin_words`. Indices past 30 are not
                    // legal arguments.
                    set_bytes_i32s(
                        encoder,
                        29,
                        &[
                            part_start,
                            part_count,
                            self.num_parts,
                            *field_max,
                            *kt_len,
                            *tg_spin_words,
                        ],
                    );
                } else if let Some(layout) = weighted {
                    encoder.set_buffer(29, Some(layout), 0);
                }
            }
        }
        if let Some((index, accept)) = &self.wide_accept {
            encoder.set_buffer(*index, Some(accept), 0);
        }
        encoder.dispatch_thread_groups(
            mtl_size_1d(self.groups),
            mtl_size_1d(self.threads_per_group),
        );
    }

    fn bind_colors(&self, encoder: &metal::ComputeCommandEncoderRef, slot19: i32) {
        for (index, buffer) in self.colors.iter().enumerate() {
            encoder.set_buffer((16 + index) as u64, Some(buffer), 0);
        }
        set_bytes_i32(encoder, 19, slot19);
        set_bytes_i32(encoder, 20, self.num_colors);
    }

    /// True once the last committed chunk has retired, completed or failed,
    /// or when nothing is committed yet.
    pub(crate) fn retired(&self) -> bool {
        self.active_cmd.as_ref().is_none_or(|cmd| {
            matches!(
                cmd.status(),
                metal::MTLCommandBufferStatus::Completed | metal::MTLCommandBufferStatus::Error
            )
        })
    }

    /// Commit the remaining chunks on `queue`. The stream moves new batches to
    /// a fresh queue after its stall watchdog abandons a wedged one.
    pub(crate) fn set_queue(&mut self, queue: &metal::CommandQueue) {
        self.queue = queue.clone();
    }

    /// The queue the batch commits its chunks on.
    #[cfg(test)]
    pub(crate) fn queue(&self) -> &metal::CommandQueueRef {
        &self.queue
    }

    /// Block until the last chunk retires. Earlier chunks already retired
    /// before this one committed.
    pub(crate) fn wait_until_completed(&self) {
        if let Some(last) = &self.active_cmd {
            last.wait_until_completed();
        }
    }

    /// The first chunk that did not complete, if any. A mid-sequence failure
    /// matters as much as the last one: a watchdog abort or fault partway
    /// through leaves the persistent state garbage, so the whole batch's
    /// samples are suspect.
    pub(crate) fn failed_status(&self) -> Option<metal::MTLCommandBufferStatus> {
        self.retired_failed.or_else(|| {
            self.active_cmd
                .as_ref()
                .map(|c| c.status())
                .filter(|s| *s != metal::MTLCommandBufferStatus::Completed)
        })
    }

    /// Total GPU execution time across chunks, microseconds.
    pub(crate) fn gpu_time_us(&self) -> u64 {
        self.retired_gpu_us
            .saturating_add(self.active_cmd.as_ref().map_or(0, |c| gpu_time_us(c)))
    }

    /// Longest single chunk, microseconds — the quantity the macOS GPU watchdog
    /// actually judges. The sum above says how much work ran; this says whether
    /// any one command buffer got close to the abort threshold.
    pub(crate) fn max_chunk_us(&self) -> u64 {
        self.retired_max_chunk_us
            .max(self.active_cmd.as_ref().map_or(0, |c| gpu_time_us(c)))
    }

    /// GPU time of each command buffer, in order, microseconds (populated when
    /// [`Self::enable_chunk_timings`] was called before committing).
    pub(crate) fn chunk_us(&self) -> Vec<u64> {
        let mut out = self.chunk_timings.clone().unwrap_or_default();
        if let Some(cmd) = &self.active_cmd {
            out.push(gpu_time_us(cmd));
        }
        out
    }

    /// Number of command buffers this batch was split into.
    pub(crate) fn chunk_count(&self) -> usize {
        self.plan.len()
    }

    /// Number of chunks committed so far.
    pub(crate) fn committed_chunks(&self) -> usize {
        self.committed_chunks
    }
}

impl Drop for EncodedBatch {
    fn drop(&mut self) {
        // Earlier chunks already retired before being released; give every
        // pooled buffer back when no active command buffer is still running.
        let retired = self.active_cmd.as_ref().is_none_or(|cmd| {
            matches!(
                cmd.status(),
                metal::MTLCommandBufferStatus::Completed | metal::MTLCommandBufferStatus::Error
            )
        });
        if retired {
            for buf in self.pooled.drain(..) {
                self.pool.give(buf);
            }
        }
    }
}

/// True GPU execution time of a completed command buffer, in microseconds,
/// from `GPUEndTime - GPUStartTime` (`CFTimeInterval` seconds). Returns 0 if
/// the timestamps are unavailable / non-positive.
pub(crate) fn gpu_time_us(cmd: &metal::CommandBufferRef) -> u64 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "guarded finite and positive; GPU spans are far below u64::MAX microseconds"
    )]
    gpu_span(cmd).map_or(0, |(start, end)| ((end - start) * 1_000_000.0) as u64)
}

/// Host time in seconds, on the clock `MTLCommandBuffer.GPUStartTime` and
/// `GPUEndTime` report.
pub(crate) fn host_seconds() -> f64 {
    #[repr(C)]
    struct Timebase {
        numer: u32,
        denom: u32,
    }
    extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut Timebase) -> i32;
    }
    static SCALE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let scale = *SCALE.get_or_init(|| {
        let mut info = Timebase { numer: 0, denom: 0 };
        // SAFETY: `info` is a valid, writable `mach_timebase_info_data_t`.
        let status = unsafe { mach_timebase_info(&mut info) };
        if status == 0 && info.denom != 0 {
            f64::from(info.numer) / f64::from(info.denom) * 1e-9
        } else {
            1e-9
        }
    });
    // SAFETY: `mach_absolute_time` takes no arguments and cannot fail.
    unsafe { mach_absolute_time() as f64 * scale }
}

/// `(GPUStartTime, GPUEndTime)` of a completed command buffer, in seconds on
/// the host's absolute clock, or `None` if unavailable or non-positive.
/// metal-rs 0.33 exposes no accessor, so read the properties via `objc`.
#[expect(
    unexpected_cfgs,
    reason = "objc 0.2 msg_send! expands to cfg(cargo-clippy) the compiler no longer recognizes"
)]
pub(crate) fn gpu_span(cmd: &metal::CommandBufferRef) -> Option<(f64, f64)> {
    use objc::{msg_send, sel, sel_impl};
    // SAFETY: `GPUStartTime`/`GPUEndTime` are `CFTimeInterval` (f64) properties
    // on a completed `MTLCommandBuffer`; `cmd` implements `objc::Message`.
    let (start, end): (f64, f64) =
        unsafe { (msg_send![cmd, GPUStartTime], msg_send![cmd, GPUEndTime]) };
    let dur = end - start;
    (dur.is_finite() && dur > 0.0).then_some((start, end))
}

fn set_bytes_i32(enc: &metal::ComputeCommandEncoderRef, index: u64, val: i32) {
    enc.set_bytes(
        index as metal::NSUInteger,
        4,
        &val as *const i32 as *const std::ffi::c_void,
    );
}

/// Several `i32`s in one buffer slot. A kernel argument index stops at 30.
fn set_bytes_i32s(enc: &metal::ComputeCommandEncoderRef, index: u64, vals: &[i32]) {
    enc.set_bytes(
        index as metal::NSUInteger,
        (vals.len() * 4) as metal::NSUInteger,
        vals.as_ptr().cast(),
    );
}

/// Tile a slice `times` times into one contiguous `Vec`.
fn tile_i32(src: &[i32], times: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(src.len() * times);
    for _ in 0..times {
        out.extend_from_slice(src);
    }
    out
}

/// A 1-D `MTLSize` — every dispatch here is one-dimensional.
fn mtl_size_1d(width: usize) -> metal::MTLSize {
    metal::MTLSize {
        width: width as metal::NSUInteger,
        height: 1,
        depth: 1,
    }
}

/// Scalar kernel arguments plus the sizes the algorithm-specific setup needs.
struct BatchDims {
    n: usize,
    num_betas: i32,
    sweeps_per: usize,
    num_threads: usize,
    num_problems: usize,
    num_reads: usize,
    packed_size: usize,
}

/// Per-batch input buffers: shared CSR structure plus per-problem `J` / `h`.
struct InputBuffers {
    row: metal::Buffer,
    col: metal::Buffer,
    j: metal::Buffer,
    h: metal::Buffer,
    row_off: metal::Buffer,
    col_off: metal::Buffer,
}

/// Each problem's beta ladder and seed, plus the kernel's two output buffers.
struct DispatchBuffers {
    beta: metal::Buffer,
    /// One kernel seed per problem (`kernel_seed`), in problem order.
    seeds: metal::Buffer,
    samples: metal::Buffer,
    energies: metal::Buffer,
}

/// Largest CSR row length `SelfFeedingTopology::build` produces for the
/// graph the kernels see: an out-of-range endpoint skips the edge, and a
/// self-loop, which [`encode_batch`] drops before upload, adds nothing.
pub(crate) fn max_csr_degree(graph: &IsingGraph) -> usize {
    let n = graph.num_nodes();
    let mut degree = vec![0usize; n];
    for &(u, v) in graph.edges.iter() {
        if u >= n || v >= n || u == v {
            continue;
        }
        degree[u] += 1;
        degree[v] += 1;
    }
    degree.into_iter().max().unwrap_or(0)
}

/// The int8 SA and Gibbs build runs `Binary` and `Int8` models alike, so the
/// two tiers are one batch group there. MSA keeps `Binary` for its unit kernel.
pub(crate) fn sa_tier(rep: Representation, kernel: Kernel) -> Representation {
    if kernel != Kernel::Msa && rep == Representation::Binary {
        Representation::Int8
    } else {
        rep
    }
}

/// Whether `kernel` has a `QUIP_FLOAT` build. A kernel gains Float32 models
/// by its arm here, its pipeline in `MetalDevice`, its cost factor in
/// `encode_batch_inner`, and its coefficient upload in `upload_inputs`.
pub(crate) fn has_float32_kernel(kernel: Kernel) -> bool {
    match kernel {
        Kernel::Sa | Kernel::Gibbs | Kernel::Msa => true,
    }
}

/// The coefficient tier `kernel` runs `graph` on, or the capacity reason it
/// refuses the model: a classifier refusal, or a Float32 model on a kernel
/// with no Float32 build.
pub(crate) fn kernel_representation(
    graph: &IsingGraph,
    kernel: Kernel,
) -> Result<Representation, String> {
    let rep = if kernel == Kernel::Msa {
        classify_msa(graph)
    } else {
        classify(graph)
    }?;
    if rep == Representation::Float32 && !has_float32_kernel(kernel) {
        return Err(format!(
            "the model needs Float32 coefficients, and the {kernel:?} kernel has no Float32 build"
        ));
    }
    Ok(sa_tier(rep, kernel))
}

/// Refuse a Float32 model that the `float` kernel arithmetic cannot hold:
/// a beta past the finite `f32` range, or a rounded local field whose delta
/// `2 * field` overflows.
///
/// The field rule sums the `f32` magnitudes of `h` and the row's couplings in
/// `f64`, then widens that sum for `degree + 1` rounded `f32` additions.
/// CUDA's MSA precheck sums the original `f64` coefficients instead, which
/// cannot bound the rounded field in Metal's Float32 MSA lane. CUDA's SA and
/// Gibbs session checks also use separate limits and CSR-order sums. Keep
/// this order-independent bound for all three Metal kernels, including the
/// cached SA delta updated with `fma(±4, J, delta)`.
/// The beta rule also keeps `2 * beta` finite in Gibbs and MSA; CUDA's
/// `build_planned_beta_schedule` checks only that beta itself is finite.
pub(crate) fn check_float_schedule(graph: &IsingGraph, beta: &[f32]) -> Result<(), SampleError> {
    if let Some(index) = beta.iter().position(|b| !b.is_finite()) {
        return Err(SampleError::TooLarge(format!(
            "beta schedule value at index {index} is outside the finite f32 range"
        )));
    }
    // Metal's fast math may compute `2 * beta` before it multiplies the field,
    // and a zero field then gives `inf * 0`. Bounding beta by half of
    // `f32::MAX` keeps every order of the product free of NaN.
    if let Some(index) = beta.iter().position(|b| b.abs() > f32::MAX / 2.0) {
        return Err(SampleError::TooLarge(format!(
            "beta schedule value at index {index} exceeds half of f32::MAX, so its double overflows f32"
        )));
    }
    let physical = physical_graph(graph);
    let n = physical.num_nodes();
    let mut field: Vec<f64> = physical
        .h
        .iter()
        .map(|&v| f64::from((v as f32).abs()))
        .collect();
    let mut degree = vec![0_u32; n];
    for (&(u, v), &j) in physical.edges.iter().zip(&physical.j) {
        let magnitude = f64::from((j as f32).abs());
        for node in [u, v] {
            field[node] += magnitude;
            degree[node] += 1;
        }
    }
    let max_delta = field
        .iter()
        .zip(&degree)
        .map(|(&f, &d)| {
            let error = (f64::from(d) + 1.0) * f64::from(f32::EPSILON);
            if error >= 1.0 {
                f64::INFINITY
            } else {
                2.0 * f / (1.0 - error)
            }
        })
        .fold(0.0, f64::max);
    if max_delta > f64::from(f32::MAX) {
        return Err(SampleError::TooLarge(
            "a local field exceeds the finite f32 delta range after rounding".into(),
        ));
    }
    Ok(())
}

/// The one representation every graph in a batch shares, or a capacity
/// refusal. `BatchKey` keeps representations apart, so a mix is a driver bug.
/// A wide batch whose shared scale leaves a local field past the wide bound
/// is a driver bug too: the stream keeps such jobs apart ([`batch_wide_unit`]).
fn batch_representation(
    graphs: &[&IsingGraph],
    kernel: Kernel,
) -> Result<Representation, SampleError> {
    let mut shared = None;
    for graph in graphs {
        let rep = kernel_representation(graph, kernel).map_err(SampleError::TooLarge)?;
        if shared.is_some_and(|prev| prev != rep) {
            return Err(SampleError::Driver(
                "a batch mixes int8 and wide models".into(),
            ));
        }
        shared = Some(rep);
    }
    match shared {
        Some(Representation::Wide) if batch_wide_unit(graphs).is_none() => Err(
            SampleError::Driver("a batch mixes wide models of incompatible scales".into()),
        ),
        Some(rep) => Ok(rep),
        None => Err(SampleError::Driver(
            "encode_batch needs at least one graph".into(),
        )),
    }
}

/// Validate a batch's shared inputs, returning the establishing graph, `N`,
/// and coefficient representation.
///
/// Split out of [`encode_batch`] so both rejections are reachable without a
/// Metal device. It checks the one-sweep limit for the batch of `graphs`
/// with one batch in flight.
#[cfg(test)]
pub(crate) fn validate_batch<'a>(
    graphs: &[&'a IsingGraph],
    params: &SampleParams,
    kernel: Kernel,
) -> Result<(&'a IsingGraph, usize, Representation), SampleError> {
    validate_batch_within(
        graphs,
        params,
        kernel,
        host_device_limits(),
        I8Storage::NONE,
        None,
        DenseMode::Off,
        1,
    )
    .map(|batch| (batch.first, batch.n, batch.rep))
}

/// Apply batch admission to an already opened device.
pub(crate) fn validate_batch_on_device<'a>(
    device: &crate::metal_device::MetalDevice,
    graphs: &[&'a IsingGraph],
    params: &SampleParams,
    kernel: Kernel,
) -> Result<(&'a IsingGraph, usize, Representation), SampleError> {
    validate_batch_within(
        graphs,
        params,
        kernel,
        &device_limits(&device.device),
        I8Storage::NONE,
        None,
        DenseMode::Off,
        1,
    )
    .map(|batch| (batch.first, batch.n, batch.rep))
}

/// The session admission of one problem of `graph`: the tier the capacity
/// model routes it to, dense-matrix storage included, and the one-sweep
/// limit with one batch in flight, as the batch path that runs it applies
/// them. Returns the coefficient representation the batch path runs.
///
/// # Errors
///
/// [`SampleError::TooLarge`] when the capacity model or the one-sweep limit
/// refuses the model.
pub(crate) fn admit_one(
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
) -> Result<Representation, SampleError> {
    validate_batch_within(
        &[graph],
        params,
        kernel,
        host_device_limits(),
        I8Storage::batch_path(kernel, graph.num_nodes()),
        None,
        DenseMode::Auto,
        1,
    )
    .map(|batch| batch.rep)
}

/// A batch [`validate_batch_within`] admits.
#[derive(Debug)]
struct ValidBatch<'a> {
    /// The establishing graph; every graph shares its topology.
    first: &'a IsingGraph,
    n: usize,
    rep: Representation,
    /// The `int8_t` storage scale, when the batch takes that storage: the
    /// batch gcd, which is also the kernel unit, so a stored value is in
    /// kernel units.
    i8_scale: Option<i32>,
    /// The scale for dense storage, which has no CSR row restriction.
    dense_i8_scale: Option<i32>,
    /// An MSA batch with a CSR row past one chunk of [`MSA_UNIT_MAX_DEG`].
    /// A unit batch then takes `msa_unit_dense` (or its spill build); a
    /// weighted batch takes the weighted dense pipeline.
    dense_rows: bool,
    /// The storage tier the admission priced the batch on.
    storage: Storage,
    /// The footprint selected by the same admission that chose `storage`.
    footprint: crate::capacity::Footprint,
    /// The size of one model, as the admission priced it.
    shape: ModelShape,
    /// Every coupling and field is in {-1, 0, 1}. Only the multi-spin kernel
    /// holds a dense-matrix batch of such a model as a bit matrix; SA and
    /// Gibbs map it to the Int8 tier.
    unit: bool,
    /// A binary MSA batch whose CSR degree passes [`MSA_SPARSE_MAX_DEG`].
    /// It takes `msa_unit_wide`, or the spill build when the model is past `K`.
    unit_wide: bool,
    /// The acceptance arithmetic of a weighted multi-spin batch (CSR or
    /// dense-matrix), which admission priced. [`MsaLane::I32`] on every other
    /// batch.
    weighted_lane: MsaLane,
    /// Executed schedule dimensions derived once from `params`.
    schedule: ScheduleDims,
}

/// Whether a batch may take dense-matrix storage ([`Storage::Dense`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DenseMode {
    /// CSR storage only: the slot gate, whose unit lane runs no dense
    /// kernel.
    Off,
    /// The tier the capacity model routes the batch to: the batch path, the
    /// stream, and the resident fallback.
    Auto,
    /// Dense storage, refusing a model that is not a dense candidate
    /// ([`Tuning::force_dense`]).
    Forced,
}

/// Where a batch may hold wide coefficients as `int8_t` in units of the
/// batch's common divisor s ([`batch_i8_scale`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct I8Storage {
    /// On CSR storage, including the multi-spin spill and dense-rows builds.
    csr: bool,
    /// On dense-matrix storage.
    dense: bool,
}

impl I8Storage {
    /// Plain `int` storage everywhere.
    const NONE: Self = Self {
        csr: false,
        dense: false,
    };
    /// `int8_t` storage wherever the coefficients fit it.
    #[cfg(all(test, feature = "measurements"))]
    const ALL: Self = Self {
        csr: true,
        dense: true,
    };

    /// The storage the batch path ([`encode_batch`]) gives a model of
    /// `nodes` nodes: every kernel holds wide coefficients as `int8_t` on
    /// both CSR and dense-matrix storage when they fit.
    const fn batch_path(_kernel: Kernel, _nodes: usize) -> Self {
        Self {
            csr: true,
            dense: true,
        }
    }
}

/// Memory limits of this host, computed once.
pub(crate) fn host_device_limits() -> &'static DeviceLimits {
    static LIMITS: std::sync::OnceLock<DeviceLimits> = std::sync::OnceLock::new();
    LIMITS.get_or_init(host_limits)
}

/// Host memory budget with the opened device's single-buffer limit.
pub(crate) fn device_limits(device: &metal::DeviceRef) -> DeviceLimits {
    host_device_limits().with_device_buffer_limit(device.max_buffer_length())
}

/// [`validate_batch`] against explicit memory `limits`. `i8` says where a
/// wide batch that [`batch_i8_scale`] accepts is held at one byte per
/// coefficient, for the batch path that uploads it so. Each tier is priced
/// at the layout it runs ([`model_shape`]).
///
/// The footprint check comes last and runs before any buffer exists, so a
/// model that does not fit is refused without allocating. `dense` says
/// whether the batch may take dense-matrix storage, and `in_flight` how many
/// batches of its shape share the GPU ([`SweepShape::in_flight`]).
#[expect(
    clippy::too_many_arguments,
    reason = "validate_batch's inputs plus the test limits, the storage switches and the batches in flight"
)]
fn validate_batch_within<'a>(
    graphs: &[&'a IsingGraph],
    params: &SampleParams,
    kernel: Kernel,
    limits: &DeviceLimits,
    i8: I8Storage,
    node_cap: Option<usize>,
    dense: DenseMode,
    in_flight: usize,
) -> Result<ValidBatch<'a>, SampleError> {
    validate_batch_inner(
        graphs, params, kernel, limits, i8, node_cap, dense, in_flight, false, None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "validate_batch_within plus the test-only MSA lane switches and the colour source"
)]
fn validate_batch_inner<'a>(
    graphs: &[&'a IsingGraph],
    params: &SampleParams,
    kernel: Kernel,
    limits: &DeviceLimits,
    i8: I8Storage,
    node_cap: Option<usize>,
    dense: DenseMode,
    in_flight: usize,
    msa_float_lane: bool,
    msa_weighted_lane: Option<MsaLane>,
) -> Result<ValidBatch<'a>, SampleError> {
    let Some(&first) = graphs.first() else {
        // Was a `debug_assert!`, which is compiled out in release — an empty
        // batch would have indexed `graphs[0]` and panicked the miner.
        return Err(SampleError::Driver(
            "encode_batch needs at least one graph".into(),
        ));
    };
    let n = first.num_nodes();
    // The weighted multi-spin lane spills spin words past threadgroup
    // memory, the SA global build keeps each read's state in device memory
    // past its thread-private frame, and the chromatic Gibbs kernel spills
    // spins past its threadgroup array, so the capacity footprint below
    // bounds every kernel's model instead. An explicit node cap is the limit
    // itself, even below a kernel's frame.
    let cap = crate::capacity::MAX_NODES.min(node_cap.unwrap_or(usize::MAX));
    if n > cap {
        // Defense in depth: the harness rejects N > max_nodes (the identity)
        // before the sampler. This applies the memory-scale bound or an
        // explicit node cap.
        return Err(SampleError::TooLarge(format!(
            "graph N={n} exceeds {kernel:?} kernel limit {cap}"
        )));
    }
    // Guard both requested and executed sweeps (rungs * sweeps_per_beta)
    // against `MAX_SWEEPS`; `check_job_limits`, `combined::eligibility`, and
    // `capacity::check_ladders` enforce the same derived schedule dimensions.
    let schedule = schedule_dims(params)?;
    let mut rep = batch_representation(graphs, kernel)?;
    if kernel == Kernel::Msa {
        if msa_weighted_lane.is_some() {
            // A unit fixture has no wide coefficients until the override
            // asks to run a weighted lane on it.
            if rep == Representation::Binary {
                rep = Representation::Wide;
            }
        } else if msa_float_lane {
            rep = Representation::Float32;
        }
    }
    let unit = rep == Representation::Binary;
    let mut dense_rows = false;
    let mut over_budget = None;
    let mut max_deg = 0;
    if kernel == Kernel::Msa {
        // The unit kernel walks at most `msa_max_degree` neighbours. `Wide`
        // and `Float32` have no CSR cap. A denser unit node is capacity, not
        // a driver fault: the batch path runs it on dense-matrix storage when
        // the capacity model routes it there, and otherwise the coordinator
        // routes the job to a backend that walks CSR rows of any length. A
        // unit model stays `Binary` at every size the budget admits.
        max_deg = max_csr_degree(first);
        let budget = msa_max_degree(rep);
        if max_deg > budget {
            over_budget = Some(format!(
                "graph max degree {max_deg} exceeds the multi-spin kernel's \
                 {budget}-neighbour budget"
            ));
        }
        dense_rows = max_deg > MSA_UNIT_MAX_DEG;
    }
    let unit_wide = unit && max_deg > MSA_SPARSE_MAX_DEG;
    if dense == DenseMode::Off {
        if let Some(message) = over_budget.take() {
            return Err(SampleError::TooLarge(message));
        }
    }
    let scale = batch_i8_scale(graphs, rep, i8.csr || i8.dense);
    let i8_scale = scale.filter(|_| i8.csr);
    let dense_i8_scale = scale.filter(|_| i8.dense && !unit);
    // A wide multi-spin model takes the lane its largest local field in
    // coefficient steps selects, or the explicit override, on both CSR and
    // dense-matrix storage.
    let weighted_lane = if kernel == Kernel::Msa && rep == Representation::Wide {
        match msa_weighted_lane {
            Some(lane) => lane,
            None => crate::representation::batch_wide_unit(graphs).map_or(MsaLane::I32, |unit| {
                let milli = graphs
                    .iter()
                    .filter_map(|graph| crate::representation::max_field_milli(graph))
                    .max()
                    .unwrap_or(0);
                crate::capacity::msa_weighted_lane(milli / i64::from(unit))
            }),
        }
    } else {
        MsaLane::I32
    };
    let shape = model_shape(
        first,
        params,
        schedule.rungs,
        rep,
        unit,
        i8_scale.is_some(),
        dense_i8_scale.is_some(),
    );
    if dense == DenseMode::Forced
        && !crate::capacity::runnable_storages(kernel).contains(&Storage::Dense)
    {
        return Err(SampleError::TooLarge(format!(
            "the {kernel:?} kernel has no dense-matrix build"
        )));
    }
    let four_color = kernel == Kernel::Msa && msa_four_color();
    let footprint = admit_shape(
        kernel,
        &shape,
        weighted_lane,
        limits,
        dense,
        || crate::topology::dense_candidate(first),
        over_budget,
        graphs.len(),
        in_flight,
        Some((first, four_color)),
    )?;
    if dense == DenseMode::Forced && !crate::topology::dense_candidate(first) {
        return Err(SampleError::TooLarge(
            "dense-matrix storage needs a model without a repeated coupler or a self-loop".into(),
        ));
    }
    Ok(ValidBatch {
        first,
        n,
        rep,
        i8_scale,
        dense_i8_scale,
        dense_rows,
        storage: footprint.storage,
        footprint,
        shape,
        unit,
        unit_wide,
        weighted_lane,
        schedule,
    })
}

/// The admission of `problems` problems of `shape` that needs no graph: the
/// tier the capacity model routes the batch to under `dense`, the degree
/// budget of a CSR tier (`over_budget`, the refusal of a multi-spin row past
/// it), the 32-bit kernel indices, and the one-sweep limit with `in_flight`
/// batches on the GPU. `dense_candidate` says whether the model may take
/// dense-matrix storage under [`DenseMode::Auto`]; it runs only when the
/// capacity model picks that tier. `msa_lane` prices a weighted multi-spin
/// batch on both CSR and dense-matrix storage; a stated shape takes
/// [`MsaLane::I32`], the conservative price. Returns the tier.
///
/// [`validate_batch_within`] applies it to a batch, and the advertised limits
/// ([`session_admits_shape`]) to the shapes they state, so both apply one
/// rule.
#[expect(
    clippy::too_many_arguments,
    reason = "the shape, its limits, the storage switch, batch geometry, and concrete graph"
)]
fn admit_shape(
    kernel: Kernel,
    shape: &ModelShape,
    msa_lane: MsaLane,
    limits: &DeviceLimits,
    dense: DenseMode,
    dense_candidate: impl FnOnce() -> bool,
    over_budget: Option<String>,
    problems: usize,
    in_flight: usize,
    concrete_graph: Option<(&IsingGraph, bool)>,
) -> Result<crate::capacity::Footprint, SampleError> {
    let too_large = |e: crate::capacity::CapacityError| {
        SampleError::TooLarge(format!("{kernel:?} model of {} nodes: {e}", shape.nodes))
    };
    let mut dense_candidate = Some(dense_candidate);
    let footprint = match dense {
        DenseMode::Off => crate::capacity::lane_footprint_in(
            kernel,
            shape,
            msa_lane,
            limits,
            &[Storage::Threadgroup, Storage::Spill],
        ),
        DenseMode::Auto => crate::capacity::route(
            kernel,
            shape,
            msa_lane,
            limits,
            crate::capacity::runnable_storages(kernel),
            || dense_candidate.take().is_some_and(|f| f()),
        ),
        DenseMode::Forced => {
            crate::capacity::lane_footprint_in(kernel, shape, msa_lane, limits, &[Storage::Dense])
        }
    }
    .map_err(too_large)?;
    if footprint.storage != Storage::Dense {
        if let Some(message) = over_budget {
            return Err(SampleError::TooLarge(message));
        }
    }
    // The capacity model checks the indices of one problem; a batch holds
    // `problems`.
    crate::capacity::check_indices(kernel, footprint.storage, shape, problems)
        .map_err(too_large)?;
    let admit_dense_sweep = |dense_sweep: &SweepShape| -> Result<(), SampleError> {
        let Err(err) = check_one_sweep(dense_sweep) else {
            return Ok(());
        };
        let can_split_classes = matches!(kernel, Kernel::Msa | Kernel::Gibbs)
            && !(kernel == Kernel::Gibbs && shape.nodes > GIBBS_MAX_NODES);
        if can_split_classes {
            if let Some((graph, four_color)) = concrete_graph {
                let sweep_ms = one_sweep_ms(dense_sweep);
                let colors = SelfFeedingTopology::colors_only(graph, four_color).colors;
                let max_class = usize::try_from(colors.counts.iter().copied().max().unwrap_or(0))
                    .unwrap_or(shape.nodes);
                let part_ms = sweep_ms * (max_class as f64) / (shape.nodes.max(1) as f64);
                if part_ms <= ONE_PART_MAX_MS {
                    return Ok(());
                }
                return Err(SampleError::TooLarge(format!(
                    "{kernel:?} model of {} nodes: largest colour class ({max_class} nodes) of one \
                     dense-matrix sweep is estimated at {part_ms:.3} ms for {problems} problems of \
                     {} reads, past the {ONE_PART_MAX_MS:.0} ms limit of one chunk",
                    shape.nodes, dense_sweep.reads
                )));
            }
        }
        Err(err)
    };
    // One part must fit one chunk. Shape-only admission stays conservative on
    // incomplete dense colourings; for a concrete dense MSA/Gibbs job whose
    // whole-sweep estimate fails (within the dense Gibbs threadgroup cap),
    // price the largest actual colour class before rejecting.
    let sweep = SweepShape {
        kernel,
        storage: footprint.storage,
        nodes: shape.nodes,
        // The mean CSR degree, as `mean_degree` gives it for a graph.
        degree: 2.0 * shape.edges as f64 / shape.nodes.max(1) as f64,
        problems,
        reads: simd_rounded_reads(shape.reads),
        in_flight,
        cores: host_gpu_cores(),
    };
    if footprint.storage == Storage::Dense {
        if let Err(err) = admit_dense_sweep(&sweep) {
            // Symmetric automatic fallback: when dense sweep/colour-class
            // admission fails under `DenseMode::Auto`, retry eligible sparse
            // tiers before rejecting the model. `DenseMode::Forced` never falls
            // back to sparse.
            if kernel == Kernel::Msa && dense == DenseMode::Auto && over_budget.is_none() {
                if let Ok(sparse_fp) = crate::capacity::lane_footprint_in(
                    kernel,
                    shape,
                    msa_lane,
                    limits,
                    &[Storage::Threadgroup, Storage::Spill],
                ) {
                    if crate::capacity::check_indices(kernel, sparse_fp.storage, shape, problems)
                        .is_ok()
                    {
                        let sparse_sweep = SweepShape {
                            storage: sparse_fp.storage,
                            ..sweep
                        };
                        if check_one_sweep(&sparse_sweep).is_ok() {
                            return Ok(sparse_fp);
                        }
                    }
                }
            }
            return Err(err);
        }
        return Ok(footprint);
    }
    if let Err(err) = check_one_sweep(&sweep) {
        // Under automatic MSA routing, if sparse exceeds the per-chunk sweep
        // estimate, verify dense node, memory, and index eligibility before
        // calling `dense_candidate` (which allocates a quadratic pair bitset).
        if kernel == Kernel::Msa
            && dense == DenseMode::Auto
            && shape.nodes >= 2
            && shape.nodes <= crate::capacity::MSA_DENSE_MAX_NODES
            && crate::capacity::runnable_storages(kernel).contains(&Storage::Dense)
        {
            if let Ok(dense_fp) = crate::capacity::lane_footprint_in(
                kernel,
                shape,
                msa_lane,
                limits,
                &[Storage::Dense],
            ) {
                if crate::capacity::check_indices(kernel, Storage::Dense, shape, problems).is_ok()
                    && dense_candidate.take().is_some_and(|f| f())
                {
                    let dense_sweep = SweepShape {
                        storage: Storage::Dense,
                        ..sweep
                    };
                    if admit_dense_sweep(&dense_sweep).is_ok() {
                        return Ok(dense_fp);
                    }
                }
            }
        }
        return Err(err);
    }
    Ok(footprint)
}

/// Refuse slot pools of `slots` slots of `num_reads` reads on `graph` when
/// one sweep of `pools` such pools in flight together passes
/// [`ONE_PART_MAX_MS`]. The slot kernel keeps every spin word in
/// threadgroup memory, and one command steps every live slot of a pool, so
/// a pool is one batch of `slots` problems. The width follows the operator's
/// threadgroup budget, which can make it larger than any one job needs.
///
/// # Errors
///
/// [`SampleError::TooLarge`] when the sweep estimate passes the limit.
pub(crate) fn check_slot_sweep(
    graph: &IsingGraph,
    num_reads: usize,
    slots: usize,
    pools: usize,
) -> Result<(), SampleError> {
    check_one_sweep(&SweepShape {
        kernel: Kernel::Msa,
        storage: Storage::Threadgroup,
        nodes: graph.num_nodes(),
        degree: mean_degree(graph),
        problems: slots,
        reads: simd_rounded_reads(num_reads),
        in_flight: pools,
        cores: host_gpu_cores(),
    })
}

/// Whether the session admits one model of `shape` on its own.
///
/// The capacity model, the index guards, and one whole sweep must fit.
/// Colour-class and node-block parts widen [`admit_one`] and
/// [`sample_ising`] only. The advertised node and coupler counts search this
/// predicate, and they stay on models that run as whole sweeps.
pub(crate) fn session_admits_shape(
    kernel: Kernel,
    shape: &ModelShape,
    limits: &DeviceLimits,
) -> bool {
    let Ok(footprint) = admit_shape(
        kernel,
        shape,
        MsaLane::I32,
        limits,
        DenseMode::Auto,
        || true,
        None,
        1,
        1,
        None,
    ) else {
        return false;
    };
    one_sweep_ms(&SweepShape {
        kernel,
        storage: footprint.storage,
        nodes: shape.nodes,
        degree: 2.0 * shape.edges as f64 / shape.nodes.max(1) as f64,
        problems: 1,
        reads: simd_rounded_reads(shape.reads),
        in_flight: 1,
        cores: host_gpu_cores(),
    }) <= ONE_PART_MAX_MS
}

/// The scale of a wide batch stored as `int8_t` coefficients, or `None` when
/// the batch runs on plain `int` storage: `allow` is false, the batch is not
/// wide, or its coefficients do not all fit `i8` after division by their gcd.
fn batch_i8_scale(graphs: &[&IsingGraph], rep: Representation, allow: bool) -> Option<i32> {
    if allow && rep == Representation::Wide {
        batch_wide_i8_scale(graphs)
    } else {
        None
    }
}

/// The size of one model of a batch for the capacity model, at the layout
/// each tier runs. `i8_csr` is a wide model held as `int8_t` coefficients
/// with `int` deltas and fields on CSR storage, and `i8_dense` the same on
/// dense-matrix storage. A `unit` multi-spin model holds two bit planes on
/// dense-matrix storage, whatever lane its CSR rows take
/// (`encode_batch_storage`).
fn model_shape(
    graph: &IsingGraph,
    params: &SampleParams,
    rungs: usize,
    rep: Representation,
    unit: bool,
    i8_csr: bool,
    i8_dense: bool,
) -> ModelShape {
    let scaled = crate::capacity::Precision::Int8Scaled;
    ModelShape {
        nodes: graph.num_nodes(),
        edges: graph.edges.len(),
        max_degree: max_csr_degree(graph),
        precision: if i8_csr { scaled } else { rep.precision() },
        dense_precision: if unit {
            crate::capacity::Precision::Binary
        } else if i8_dense {
            scaled
        } else {
            rep.precision()
        },
        // Priced by actual executed rungs rather than raw `num_sweeps`.
        betas: rungs,
        reads: params.num_reads,
    }
}

/// The footprint `encode_batch` admits `graph` at, on the tier the capacity
/// model routes it to: a wide model whose coefficients fit `i8` after
/// division by their gcd counts one byte per coefficient.
///
/// # Errors
///
/// A capacity refusal, as [`sample_ising`] reports it.
#[doc(hidden)]
pub fn model_footprint(
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
) -> Result<crate::capacity::Footprint, SampleError> {
    batch_footprint(&[graph], params, kernel)
}

/// [`model_footprint`] of one batch of `graphs`, which share a topology and
/// `params`' reads and sweeps: the coefficient storage the batch takes
/// together, and the one-sweep limit for its problems.
///
/// # Errors
///
/// A capacity refusal, as [`encode_batch`] reports it.
pub(crate) fn batch_footprint(
    graphs: &[&IsingGraph],
    params: &SampleParams,
    kernel: Kernel,
) -> Result<crate::capacity::Footprint, SampleError> {
    let nodes = graphs.first().map_or(0, |graph| graph.num_nodes());
    validate_batch_within(
        graphs,
        params,
        kernel,
        host_device_limits(),
        I8Storage::batch_path(kernel, nodes),
        None,
        DenseMode::Auto,
        1,
    )
    .map(|batch| batch.footprint)
}

/// `buffer`, or a capacity refusal when the Objective-C allocation returned
/// nil before constructing an owned `metal::Buffer`.
pub(crate) fn checked_buffer(buffer: Option<metal::Buffer>) -> Result<metal::Buffer, SampleError> {
    buffer.ok_or_else(|| {
        SampleError::TooLarge("the device could not allocate a buffer for this model".into())
    })
}

/// Build and upload one batch's CSR structure and per-problem `h` / `J`.
///
/// The CSR structure is shared by every problem in the batch (same topology),
/// so the multi-spin kernel reads the one untiled copy in `cached`. The SA and
/// Gibbs kernels read a tiled copy through the offset arrays.
fn upload_inputs(
    device: &crate::metal_device::MetalDevice,
    cached: &CachedTopology,
    graphs: &[&IsingGraph],
    kernel: Kernel,
    rep: Representation,
    wide_unit: i32,
    i8_scale: Option<i32>,
) -> Result<InputBuffers, SampleError> {
    let topo = &cached.topo;
    let num_problems = graphs.len();
    let n = topo.n;
    let nnz_alloc = topo.nnz.max(1);
    let rp_len = topo.row_ptr.len().max(1);

    // Shared CSR structure for MSA, tiled for SA / Gibbs; per-problem J / h values.
    let (row, col) = if kernel == Kernel::Msa {
        (cached.row.clone(), cached.col.clone())
    } else {
        let zero = [0i32];
        let base_row: &[i32] = if topo.row_ptr.is_empty() {
            &zero
        } else {
            &topo.row_ptr
        };
        let base_col: &[i32] = if topo.nnz == 0 { &zero } else { &topo.col_ind };
        (
            checked_buffer(device.try_buffer_from_slice(&tile_i32(base_row, num_problems)))?,
            checked_buffer(device.try_buffer_from_slice(&tile_i32(base_col, num_problems)))?,
        )
    };
    // `capacity::check_indices` bounds these offsets before any buffer
    // exists; the conversion refuses rather than wraps if a caller skips it.
    let offsets = |len: usize| -> Result<Vec<i32>, SampleError> {
        (0..=num_problems)
            .map(|p| {
                p.checked_mul(len)
                    .and_then(|offset| i32::try_from(offset).ok())
                    .ok_or_else(|| {
                        SampleError::TooLarge(format!(
                            "{num_problems} CSR copies of {len} entries exceed int offsets"
                        ))
                    })
            })
            .collect()
    };
    let row_ptr_offsets = offsets(rp_len)?;
    let col_ind_offsets = offsets(nnz_alloc)?;
    let (j, h) = match rep {
        Representation::Wide => {
            let mut all_j = vec![0_i32; num_problems * nnz_alloc];
            let mut all_h = vec![0_i32; num_problems * n];
            for (p, graph) in graphs.iter().enumerate() {
                let (j_csr, h_units) = fill_h_j_wide(topo, graph, wide_unit);
                all_j[p * nnz_alloc..p * nnz_alloc + j_csr.len()].copy_from_slice(&j_csr);
                all_h[p * n..p * n + h_units.len()].copy_from_slice(&h_units);
            }
            if i8_scale.is_some() {
                // `batch_wide_i8_scale` checked every quotient by the batch
                // gcd, the kernel unit, against `i8`.
                let to_i8 = |units: &[i32]| -> Vec<i8> { units.iter().map(|&u| u as i8).collect() };
                let (all_j, all_h) = (to_i8(&all_j), to_i8(&all_h));
                if kernel == Kernel::Msa {
                    (
                        pooled_from_slice(&device.buffer_pool, &device.device, &all_j)?,
                        pooled_from_slice(&device.buffer_pool, &device.device, &all_h)?,
                    )
                } else {
                    (
                        checked_buffer(device.try_buffer_from_slice(&all_j))?,
                        checked_buffer(device.try_buffer_from_slice(&all_h))?,
                    )
                }
            } else if kernel == Kernel::Msa {
                (
                    pooled_from_slice(&device.buffer_pool, &device.device, &all_j)?,
                    pooled_from_slice(&device.buffer_pool, &device.device, &all_h)?,
                )
            } else {
                (
                    checked_buffer(device.try_buffer_from_slice(&all_j))?,
                    checked_buffer(device.try_buffer_from_slice(&all_h))?,
                )
            }
        }
        Representation::Float32 => {
            let mut all_j = vec![0_f32; num_problems * nnz_alloc];
            let mut all_h = vec![0_f32; num_problems * n];
            for (p, graph) in graphs.iter().enumerate() {
                let (j_csr, h_f32) = fill_h_j_float(topo, graph);
                all_j[p * nnz_alloc..p * nnz_alloc + j_csr.len()].copy_from_slice(&j_csr);
                all_h[p * n..p * n + h_f32.len()].copy_from_slice(&h_f32);
            }
            if kernel == Kernel::Msa {
                (
                    pooled_from_slice(&device.buffer_pool, &device.device, &all_j)?,
                    pooled_from_slice(&device.buffer_pool, &device.device, &all_h)?,
                )
            } else {
                (
                    checked_buffer(device.try_buffer_from_slice(&all_j))?,
                    checked_buffer(device.try_buffer_from_slice(&all_h))?,
                )
            }
        }
        Representation::Binary | Representation::Int8 => {
            let mut all_j = vec![0i8; num_problems * nnz_alloc];
            let mut all_h = vec![0i8; num_problems * n];
            for (p, graph) in graphs.iter().enumerate() {
                let (j_csr, h_i8) = fill_h_j(topo, graph);
                all_j[p * nnz_alloc..p * nnz_alloc + j_csr.len()].copy_from_slice(&j_csr);
                all_h[p * n..p * n + h_i8.len()].copy_from_slice(&h_i8);
            }
            if kernel == Kernel::Msa {
                (
                    pooled_from_slice(&device.buffer_pool, &device.device, &all_j)?,
                    pooled_from_slice(&device.buffer_pool, &device.device, &all_h)?,
                )
            } else {
                (
                    checked_buffer(device.try_buffer_from_slice(&all_j))?,
                    checked_buffer(device.try_buffer_from_slice(&all_h))?,
                )
            }
        }
    };

    Ok(InputBuffers {
        row,
        col,
        j,
        h,
        row_off: checked_buffer(device.try_buffer_from_slice(&row_ptr_offsets))?,
        col_off: checked_buffer(device.try_buffer_from_slice(&col_ind_offsets))?,
    })
}

/// The element type of a dense coupling matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatrixKind {
    /// Two bit planes per 32 columns: the negative and the nonzero
    /// couplings of a unit model.
    Bits,
    /// `int8_t` coefficients: the milli value divided by this scale.
    Int8(i32),
    /// `int` coefficients in units of this many milli.
    Int32(i32),
    /// `float` coefficients.
    Float32,
}

/// Elements of one row of an `n`-node dense matrix: `uint` words of two bit
/// planes for a unit model, else one coefficient per column.
fn dense_row_elems(n: usize, unit: bool) -> usize {
    if unit {
        2 * n.div_ceil(32)
    } else {
        n
    }
}

/// One problem's matrix and fields in the layout `kernels/msa_dense.metal`
/// reads: row `u` holds the coupling of every column `v`, both halves of
/// each edge, and a zero diagonal. The caller routed only dense candidates
/// here, so every pair appears once.
fn fill_dense<T: Copy>(
    graph: &IsingGraph,
    n: usize,
    matrix: &mut [T],
    h: &mut [T],
    value: impl Fn(f64) -> T,
) {
    for (&(u, v), &j) in graph.edges.iter().zip(graph.j.iter()) {
        if u >= n || v >= n || u == v {
            continue;
        }
        matrix[u * n + v] = value(j);
        matrix[v * n + u] = value(j);
    }
    for (slot, &field) in h.iter_mut().zip(graph.h.iter()) {
        *slot = value(field);
    }
}

/// Upload a dense-matrix batch: each problem's matrix at buffer 2 and its
/// fields at buffer 15, in pooled buffers. The CSR and offset slots get
/// four-byte stubs the kernel never reads.
fn upload_dense_inputs(
    device: &crate::metal_device::MetalDevice,
    graphs: &[&IsingGraph],
    n: usize,
    kind: MatrixKind,
) -> Result<InputBuffers, SampleError> {
    use crate::representation::to_milli;
    let pool = &device.buffer_pool;
    let cells = n * n;
    let (j, h) = match kind {
        MatrixKind::Bits => {
            let row = dense_row_elems(n, true);
            let mut matrix = vec![0_u32; graphs.len() * n * row];
            let mut fields = vec![0_i8; graphs.len() * n];
            for (p, graph) in graphs.iter().enumerate() {
                let rows = &mut matrix[p * n * row..(p + 1) * n * row];
                for (&(u, v), &value) in graph.edges.iter().zip(graph.j.iter()) {
                    if u >= n || v >= n || u == v || value == 0.0 {
                        continue;
                    }
                    for (a, b) in [(u, v), (v, u)] {
                        let word = a * row + 2 * (b / 32);
                        let bit = 1_u32 << (b % 32);
                        if value < 0.0 {
                            rows[word] |= bit;
                        }
                        rows[word + 1] |= bit;
                    }
                }
                for (slot, &field) in fields[p * n..(p + 1) * n].iter_mut().zip(graph.h.iter()) {
                    // A unit field is -1, 0, or 1.
                    *slot = field as i8;
                }
            }
            (
                pooled_from_slice(pool, &device.device, &matrix)?,
                pooled_from_slice(pool, &device.device, &fields)?,
            )
        }
        MatrixKind::Int8(scale) => {
            let mut matrix = vec![0_i8; graphs.len() * cells];
            let mut fields = vec![0_i8; graphs.len() * n];
            for (p, graph) in graphs.iter().enumerate() {
                // `batch_wide_i8_scale` checked every quotient against `i8`.
                fill_dense(
                    graph,
                    n,
                    &mut matrix[p * cells..(p + 1) * cells],
                    &mut fields[p * n..(p + 1) * n],
                    |v| (to_milli(v).unwrap_or(0) / scale) as i8,
                );
            }
            (
                pooled_from_slice(pool, &device.device, &matrix)?,
                pooled_from_slice(pool, &device.device, &fields)?,
            )
        }
        MatrixKind::Int32(unit) => {
            let mut matrix = vec![0_i32; graphs.len() * cells];
            let mut fields = vec![0_i32; graphs.len() * n];
            for (p, graph) in graphs.iter().enumerate() {
                fill_dense(
                    graph,
                    n,
                    &mut matrix[p * cells..(p + 1) * cells],
                    &mut fields[p * n..(p + 1) * n],
                    |v| to_milli(v).unwrap_or(0) / unit,
                );
            }
            (
                pooled_from_slice(pool, &device.device, &matrix)?,
                pooled_from_slice(pool, &device.device, &fields)?,
            )
        }
        MatrixKind::Float32 => {
            let mut matrix = vec![0_f32; graphs.len() * cells];
            let mut fields = vec![0_f32; graphs.len() * n];
            for (p, graph) in graphs.iter().enumerate() {
                fill_dense(
                    graph,
                    n,
                    &mut matrix[p * cells..(p + 1) * cells],
                    &mut fields[p * n..(p + 1) * n],
                    |v| v as f32,
                );
            }
            (
                pooled_from_slice(pool, &device.device, &matrix)?,
                pooled_from_slice(pool, &device.device, &fields)?,
            )
        }
    };
    let stub = || checked_buffer(device.try_zeroed_buffer(4));
    Ok(InputBuffers {
        row: stub()?,
        col: stub()?,
        j,
        h,
        row_off: stub()?,
        col_off: stub()?,
    })
}

/// Bind the shared buffer layout (indices 0..15) — identical in both kernels.
fn bind_shared_args(
    enc: &metal::ComputeCommandEncoderRef,
    inputs: &InputBuffers,
    out: &DispatchBuffers,
    dims: &BatchDims,
) {
    enc.set_buffer(0, Some(&inputs.row), 0);
    enc.set_buffer(1, Some(&inputs.col), 0);
    enc.set_buffer(2, Some(&inputs.j), 0);
    enc.set_buffer(3, Some(&inputs.row_off), 0);
    enc.set_buffer(4, Some(&inputs.col_off), 0);
    set_bytes_i32(enc, 5, dims.n as i32);
    set_bytes_i32(enc, 6, dims.num_betas);
    set_bytes_i32(enc, 7, dims.sweeps_per as i32);
    enc.set_buffer(8, Some(&out.seeds), 0);
    enc.set_buffer(9, Some(&out.beta), 0);
    enc.set_buffer(10, Some(&out.samples), 0);
    enc.set_buffer(11, Some(&out.energies), 0);
    set_bytes_i32(enc, 12, dims.num_threads as i32);
    set_bytes_i32(enc, 13, dims.num_problems as i32);
    set_bytes_i32(enc, 14, dims.num_reads as i32);
    enc.set_buffer(15, Some(&inputs.h), 0);
}

/// `uint` planes of SA buffer 20: the four xoshiro128++ words of each read's
/// stream, then the node the current sweep leaves out (`kernels/sa.metal`).
const SA_RNG_PLANES: usize = 5;

/// Bytes of SA buffer 20 for `threads` reads, one `uint` per read in each of
/// the [`SA_RNG_PLANES`] planes.
pub(crate) const fn sa_rng_buffer_bytes(threads: usize) -> usize {
    threads.saturating_mul(SA_RNG_PLANES * 4)
}

/// SA carry-over buffers (indices 18..21): packed spins, `delta_energy`,
/// the RNG stream, and the running energy of every read, rented from `pool`.
///
/// The first chunk writes every read's state before any read of it, and
/// every chunk writes all four at its end, so pooled buffers need no
/// zeroing. The global build works in the first two in place.
fn new_sa_persistent(
    pool: &BufferPool,
    device: &metal::DeviceRef,
    dims: &BatchDims,
    delta_bytes: usize,
) -> Result<[metal::Buffer; 4], SampleError> {
    Ok([
        pool.take(device, (dims.num_threads * dims.packed_size) as u64)?,
        pool.take(
            device,
            (dims.num_threads * dims.n.max(1) * delta_bytes) as u64,
        )?,
        // Four RNG word planes, then the sit-out node of the current sweep.
        // The local kernel never reads the last plane. Dense and global SA
        // write the sit-out node on part 0 and reload it on later parts.
        pool.take(device, sa_rng_buffer_bytes(dims.num_threads) as u64)?,
        pool.take(device, (dims.num_threads * 4) as u64)?, // int energy
    ])
}

/// Gibbs carry-over state: spins plus the RNG stream, rented from `pool`.
///
/// Sizes follow the two kernels' differing layouts. The chromatic kernel keeps
/// one *sample* per threadgroup and stores spins **unpacked** (one byte each,
/// mirroring its threadgroup array) to avoid the bit-packing races its own
/// comments warn about; its RNG stream is per *thread*, so the buffer scales
/// with the threadgroup width. The sequential kernel is one thread per read,
/// with bit-packed spins and one stream per thread.
///
/// Unlike SA, Gibbs persists no `delta_energy` or running energy: it recomputes
/// the effective field from the current spins on every node update, and its
/// energy is a pure function of the spins it already carries.
///
/// The first chunk writes every read's spins and every stream before any read
/// of them, and every chunk writes them at its end, so pooled buffers need no
/// zeroing. The spill build keeps the spins past its threadgroup prefix in
/// the first buffer for the whole anneal, one slice per read, and writes each
/// of them in the first chunk before any thread reads it.
fn new_gibbs_persistent(
    pool: &BufferPool,
    device: &metal::DeviceRef,
    dims: &BatchDims,
    node_parallel: bool,
    threads_per_group: usize,
) -> Result<[metal::Buffer; 2], SampleError> {
    // 4 x u32 of xoshiro128** state per stream.
    const RNG_BYTES_PER_STREAM: usize = 16;
    Ok(if node_parallel {
        [
            pool.take(device, (dims.num_threads * dims.n.max(1)) as u64)?,
            pool.take(
                device,
                (dims.num_threads * threads_per_group.max(1) * RNG_BYTES_PER_STREAM) as u64,
            )?,
        ]
    } else {
        [
            pool.take(device, (dims.num_threads * dims.packed_size) as u64)?,
            pool.take(device, (dims.num_threads * RNG_BYTES_PER_STREAM) as u64)?,
        ]
    })
}

/// Multi-spin carry-over state: one `uint` word per (threadgroup, spin) plus,
/// when `rng_streams` is `Some(threads)`, one xoshiro128** stream (four
/// `uint`) per (threadgroup, thread). Only spin words and RNG streams persist
/// across a chunk boundary, so the sizes do not depend on the coefficient
/// width: the int8, milli, and float lanes share them. The keyed weighted
/// entries, integer and float, draw from hashes and take no streams.
fn new_msa_persistent(
    pool: &BufferPool,
    device: &metal::DeviceRef,
    num_streams: usize,
    n: usize,
    rng_streams: Option<usize>,
) -> Result<(metal::Buffer, Option<metal::Buffer>), SampleError> {
    const RNG_BYTES_PER_STREAM: usize = 16;
    let state = pool.take(device, (num_streams * n.max(1) * 4) as u64)?;
    let rng = rng_streams
        .map(|threads| {
            pool.take(
                device,
                (num_streams * threads.max(1) * RNG_BYTES_PER_STREAM) as u64,
            )
        })
        .transpose()?;
    Ok((state, rng))
}

/// Dense-matrix multi-spin carry-over state: word-major `persistent_state`
/// (`[num_problems * words * N]` `uint`, bound at slot 23) and the transposed
/// `by_replica` view (`[num_problems * ceil(N / 32) * replicas]` `uint`, bound
/// at slot 24). Draws are keyed hashes, so no RNG streams persist.
fn new_msa_dense_persistent(
    pool: &BufferPool,
    device: &metal::DeviceRef,
    num_problems: usize,
    words: usize,
    n: usize,
) -> Result<(metal::Buffer, Option<metal::Buffer>), SampleError> {
    let replicas = words * MSA_LANES;
    let state = pool.take(device, (num_problems * words * n.max(1) * 4) as u64)?;
    let by_replica = pool.take(
        device,
        (num_problems * n.div_ceil(32).max(1) * replicas * 4) as u64,
    )?;
    Ok((state, Some(by_replica)))
}

/// Per-kernel encode state: the carry-over buffers every chunk binds, plus
/// what the colour-block kernels need at bind time. Replaces the pair of
/// `Option`s the loop used to match on.
enum KernelEncode {
    Sa {
        persist: [metal::Buffer; 4],
    },
    Gibbs {
        persist: [metal::Buffer; 2],
        /// `K` of the spill build, bound at slot 28 of the chromatic kernel;
        /// `None` on the threadgroup build, which takes no such argument.
        shared_spins: Option<i32>,
    },
    Msa {
        /// Spin words, bound at slot 23, and either the sparse unit RNG
        /// streams or dense MSA's transposed `by_replica` buffer at slot 24
        /// (`None` on keyed sparse weighted and float entries).
        persist: (metal::Buffer, Option<metal::Buffer>),
        /// Words per problem, bound at slot 19.
        words: i32,
        /// Bytes of threadgroup(0) memory, rounded up to Metal's 16-byte
        /// granularity: spin words (plus optional rung `kt` table) on sparse,
        /// or cooperative row/partial (plus optional `kt` table) on dense.
        state_bytes: u64,
        /// `K`, bound at slot 26 on a sparse spill build. `None` for the plain
        /// unit entry and for dense-matrix MSA.
        shared_spins: Option<i32>,
        /// `(field_max, kt_len, tg_spin_words)` bound alongside the
        /// colour-class window at slot 29 on dense-matrix MSA; `None` on CSR
        /// storage.
        dense_window: Option<(i32, i32, i32)>,
        /// The sparse weighted layout bound at slot 29
        /// ([`WeightedLayout::words`]), including the float lane. `None` on
        /// every other entry. Mutually exclusive with `dense_window`,
        /// which uses the same slot on the dense-matrix kernel.
        weighted: Option<metal::Buffer>,
    },
}

/// Bind the chunk window and carry-over state of a colour-block kernel (Gibbs
/// or multi-spin). Indices start at 21 because the colour-block bindings
/// occupy 16..20.
fn bind_color_kernel_chunk(
    enc: &metal::ComputeCommandEncoderRef,
    persist: &[metal::Buffer; 2],
    beta_start: i32,
    beta_count: i32,
) {
    set_bytes_i32(enc, 21, beta_start);
    set_bytes_i32(enc, 22, beta_count);
    enc.set_buffer(23, Some(&persist[0]), 0);
    enc.set_buffer(24, Some(&persist[1]), 0);
}

/// Bind SA's chunk window and its carry-over state.
///
/// `beta_start == 0` tells the kernel to initialize; any other value makes it
/// resume from the persistent buffers, which it rewrites at the end of every
/// chunk. The buffers are shared across a batch's chunks — that carry-over is
/// what lets one anneal span several command buffers.
fn bind_sa_chunk(
    enc: &metal::ComputeCommandEncoderRef,
    persist: &[metal::Buffer; 4],
    chunk: Chunk,
) {
    set_bytes_i32(enc, 16, chunk.beta_start);
    set_bytes_i32(enc, 17, chunk.beta_count);
    enc.set_buffer(18, Some(&persist[0]), 0);
    enc.set_buffer(19, Some(&persist[1]), 0);
    enc.set_buffer(20, Some(&persist[2]), 0);
    enc.set_buffer(21, Some(&persist[3]), 0);
    set_bytes_i32(enc, 23, chunk.sweep_start);
    set_bytes_i32(enc, 24, chunk.sweep_count);
}

/// Build one batch's device buffers and plan its chunks. Does **not** commit.
/// The batch takes the tier the capacity model routes it to, dense-matrix
/// storage included ([`DenseMode::Auto`]).
///
/// `problems` pairs each graph with its own params. It must be non-empty,
/// and its graphs must share a topology (same `N` and `edges`) and its
/// params the reads and sweeps — the caller ([`crate::streaming`])
/// guarantees this by batch key; the topology is built from the first graph.
/// Each problem runs its own beta ladder, built from its graph and params,
/// and its own seed. The kernels mix only a problem's own read, word, and
/// thread indices into its seed, so a problem's reads do not depend on its
/// neighbours or its position in the batch.
pub(crate) fn encode_batch(
    device: &crate::metal_device::MetalDevice,
    problems: &[(&IsingGraph, &SampleParams)],
    kernel: Kernel,
    in_flight: usize,
) -> Result<EncodedBatch, SampleError> {
    encode_batch_inner(device, problems, kernel, in_flight, None)
}

/// [`encode_batch`] with an optional chunk-plan override. Production passes
/// `None`.
fn encode_batch_inner(
    device: &crate::metal_device::MetalDevice,
    problems: &[(&IsingGraph, &SampleParams)],
    kernel: Kernel,
    in_flight: usize,
    plan_override: Option<&[(i32, i32)]>,
) -> Result<EncodedBatch, SampleError> {
    encode_batch_storage(
        device,
        problems,
        kernel,
        in_flight,
        plan_override,
        true,
        Tuning::default(),
        DenseMode::Auto,
    )
}

/// Sparse weighted multi-spin pipeline for one storage width, row length, and
/// acceptance lane. A spill build already walks long rows.
fn weighted_msa_pipeline(i8: bool, dense_rows: bool, past_k: bool, f32_lane: bool) -> PipelineId {
    match (past_k, dense_rows, i8, f32_lane) {
        (true, _, true, false) => PipelineId::MsaWeightedI8Spill,
        (true, _, true, true) => PipelineId::MsaWeightedI8SpillF32,
        (true, _, false, false) => PipelineId::MsaWeightedSpill,
        (true, _, false, true) => PipelineId::MsaWeightedSpillF32,
        (false, true, true, false) => PipelineId::MsaWeightedI8Dense,
        (false, true, true, true) => PipelineId::MsaWeightedI8DenseF32,
        (false, true, false, false) => PipelineId::MsaWeightedDense,
        (false, true, false, true) => PipelineId::MsaWeightedDenseF32,
        (false, false, true, false) => PipelineId::MsaWeightedI8,
        (false, false, true, true) => PipelineId::MsaWeightedI8F32,
        (false, false, false, false) => PipelineId::MsaWeighted,
        (false, false, false, true) => PipelineId::MsaWeightedF32,
    }
}

/// [`encode_batch_inner`] with `wide_i8` false forcing every wide batch onto
/// plain `int` coefficients, so tests compare the two storages, with the
/// batch kernels' test `tuning`, and with `dense` saying whether the batch
/// may take dense-matrix storage.
#[expect(
    clippy::too_many_arguments,
    reason = "encode_batch_inner's arguments plus the storage switches and tuning"
)]
fn encode_batch_storage(
    device: &crate::metal_device::MetalDevice,
    problems: &[(&IsingGraph, &SampleParams)],
    kernel: Kernel,
    in_flight: usize,
    plan_override: Option<&[(i32, i32)]>,
    wide_i8: bool,
    tuning: Tuning,
    dense: DenseMode,
) -> Result<EncodedBatch, SampleError> {
    encode_batch_storage_with_beta(
        device,
        problems,
        kernel,
        in_flight,
        plan_override,
        wide_i8,
        tuning,
        dense,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "encode_batch_storage plus an optional pre-resolved single-job beta schedule"
)]
fn encode_batch_storage_with_beta(
    device: &crate::metal_device::MetalDevice,
    problems: &[(&IsingGraph, &SampleParams)],
    kernel: Kernel,
    in_flight: usize,
    plan_override: Option<&[(i32, i32)]>,
    wide_i8: bool,
    tuning: Tuning,
    dense: DenseMode,
    resolved_beta: Option<&[f32]>,
) -> Result<EncodedBatch, SampleError> {
    let Some(&(_, params)) = problems.first() else {
        return Err(SampleError::Driver(
            "encode_batch needs at least one graph".into(),
        ));
    };
    if problems.iter().any(|(_, p)| {
        p.num_reads.max(1) != params.num_reads.max(1)
            || p.num_sweeps != params.num_sweeps
            || p.sweeps_per_beta.max(1) != params.sweeps_per_beta.max(1)
    }) {
        return Err(SampleError::Driver(
            "the problems of a batch must share reads and sweeps".into(),
        ));
    }
    let graphs: Vec<&IsingGraph> = problems.iter().map(|&(graph, _)| graph).collect();
    let graphs = &graphs[..];
    // No kernel sees a self-loop. It adds its coupling to every energy,
    // which `harvest_batch` restores from the caller's graphs. The original
    // edges and couplings pass the classifier's refusals first, since the
    // admission below sees only what remains.
    let stripped: Vec<IsingGraph>;
    let kept: Vec<&IsingGraph>;
    let graphs = if graphs.iter().any(|g| g.edges.iter().any(|(u, v)| u == v)) {
        for graph in graphs {
            kernel_representation(graph, kernel).map_err(SampleError::TooLarge)?;
        }
        stripped = graphs
            .iter()
            .map(|&g| crate::representation::without_self_loops(g).unwrap_or_else(|| g.clone()))
            .collect();
        kept = stripped.iter().collect();
        &kept[..]
    } else {
        graphs
    };
    // `K`, the spin words the multi-spin kernels keep in threadgroup memory. A
    // model past `K` runs a spill build (unit, `int8_t` weighted, `int`
    // weighted, or `float`).
    let tg_limit = device.device.max_threadgroup_memory_length() as usize;
    let k = msa_shared_spins(tg_limit, tuning.shared_spins_cap);
    let past_k = kernel == Kernel::Msa && graphs.first().is_some_and(|g| g.num_nodes() > k);
    debug_assert!(
        !(tuning.force_dense && tuning.force_sparse),
        "force_dense and force_sparse exclude each other"
    );
    let dense = match dense {
        DenseMode::Auto if tuning.force_dense => DenseMode::Forced,
        DenseMode::Auto if tuning.force_sparse => DenseMode::Off,
        other => other,
    };
    let four_color = kernel == Kernel::Msa && msa_four_color();
    let ValidBatch {
        first,
        n,
        rep,
        i8_scale,
        dense_i8_scale,
        dense_rows,
        storage,
        shape: _,
        footprint: _,
        unit,
        unit_wide,
        weighted_lane,
        schedule,
    } = validate_batch_inner(
        graphs,
        params,
        kernel,
        &device_limits(&device.device),
        I8Storage {
            csr: wide_i8,
            dense: wide_i8,
        },
        tuning.node_cap,
        dense,
        in_flight,
        tuning.msa_float_lane,
        tuning.msa_weighted_lane,
    )?;
    let matrix = storage == Storage::Dense;
    // A model past the SA thread-private frame runs the global build, which
    // keeps each read's spins and `delta_energy` in the persistent buffers.
    // The dense-matrix SA kernel always keeps its state there.
    let sa_global = kernel == Kernel::Sa && (tuning.sa_global || n > SA_MAX_NODES || matrix);
    // `K`, the spins the chromatic Gibbs kernel keeps in threadgroup memory.
    // A model past it runs the spill build, which keeps the rest in each
    // read's slice of the persistent buffer.
    let gibbs_prefix = tuning
        .gibbs_prefix_cap
        .map_or(GIBBS_MAX_NODES, |cap| cap.min(GIBBS_MAX_NODES));
    // The dense-matrix Gibbs kernel keeps every spin in the threadgroup array.
    // [`check_one_sweep`] refuses a dense model past [`GIBBS_MAX_NODES`].
    let gibbs_spill = kernel == Kernel::Gibbs && !matrix && n > gibbs_prefix;
    let wide = rep == Representation::Wide;
    let float = rep == Representation::Float32;
    // Milli per wide kernel unit. The wide kernels hold coefficients and
    // fields in these units, and the acceptance table folds the unit into
    // `beta_fixed`.
    let wide_unit = if wide {
        batch_wide_unit(graphs)
            .ok_or_else(|| SampleError::Driver("a wide batch has no shared kernel unit".into()))?
    } else {
        1
    };
    // Wide and float SA and Gibbs hold 4-byte deltas and share a dispatch
    // geometry.
    let four_byte = wide || float;

    let num_problems = graphs.len();
    let num_reads = simd_rounded_reads(params.num_reads);
    let num_samples = num_problems * num_reads;
    let packed_size = n.div_ceil(8).max(1);

    // Each problem runs its own ladder of `rungs` rungs: problem `p`'s rung
    // `r` is entry `p * rungs + r` of the beta buffer and of the wide rungs.
    let sweeps_per = schedule.sweeps_per_beta;
    let rungs = schedule.rungs;
    let budget = LadderBudget::of_device(&device.device);
    // The admission chose the lane of a weighted multi-spin batch (CSR or
    // dense-matrix) and priced it.
    let weighted_f32 = weighted_lane == MsaLane::F32;
    // Every wide pipeline binds the acceptance table except weighted F32.
    let accept_table = wide && !weighted_f32;
    crate::capacity::check_ladders(
        num_problems,
        rungs,
        accept_table,
        budget.staging_bytes,
        budget.max_buffer_bytes,
    )
    .map_err(|e| SampleError::TooLarge(format!("{num_problems} ladders of {rungs} rungs: {e}")))?;
    let mut beta = if let Some(pre) = resolved_beta {
        debug_assert_eq!(num_problems, 1);
        debug_assert_eq!(pre.len(), rungs);
        if float {
            check_float_schedule(graphs[0], pre)?;
        }
        pre.to_vec()
    } else {
        let mut beta = Vec::with_capacity(num_problems * rungs);
        for (graph, &(_, own)) in graphs.iter().zip(problems) {
            let (ladder, _) = build_beta_schedule(
                graph,
                params.num_sweeps,
                sweeps_per,
                own.beta_range,
                own.schedule,
            );
            if float {
                check_float_schedule(graph, &ladder)?;
            }
            beta.extend(ladder);
        }
        beta
    };
    // Every batch kernel maps a zero seed to 1 itself.
    let seeds: Vec<u32> = problems.iter().map(|(_, p)| kernel_seed(p.seed)).collect();
    let num_betas = i32::try_from(rungs)
        .map_err(|_| SampleError::TooLarge(format!("{rungs} rungs exceed the kernel's index")))?;
    // Float acceptance compares `exp(-beta * de)` with `de` in coefficient
    // steps, so the uploaded beta carries `scale_milli / 1000`. The physical
    // ladder still built the schedule above. Scale 1000 leaves it unchanged.
    if weighted_f32 {
        let scale = f64::from(wide_unit) / 1_000.0;
        for value in &mut beta {
            *value = (f64::from(*value) * scale) as f32;
        }
    }
    // The first problem's (beta_fixed, cut) rungs, which say where the
    // multi-spin I32 lane builds its rung threshold table.
    let mut first_rungs = Vec::new();
    let wide_accept = if accept_table {
        let (index, rule) = match kernel {
            Kernel::Sa => (22, crate::wide_tables::AcceptRule::Metropolis),
            Kernel::Gibbs => (25, crate::wide_tables::AcceptRule::HeatBath),
            Kernel::Msa => (25, crate::wide_tables::AcceptRule::Metropolis),
        };
        let table = crate::wide_tables::wide_accept_buffer(&beta, wide_unit, rule);
        if kernel == Kernel::Msa {
            let neglog_last = table[crate::wide_tables::NEGLOG_LEN - 1];
            first_rungs = table[crate::wide_tables::NEGLOG_LEN..]
                .as_chunks::<2>()
                .0
                .iter()
                .take(rungs)
                .map(|&[beta_fixed, cut]| (beta_fixed, cut, neglog_last))
                .collect();
        }
        Some((index, checked_buffer(device.try_buffer_from_slice(&table))?))
    } else {
        None
    };

    // Chromatic Gibbs uses a different pipeline but the *same* buffer layout —
    // only the dispatch geometry below differs.
    // Only the chromatic kernel has a spill build, so a model past its
    // threadgroup array runs it whatever `QUIP_METAL_GIBBS_SEQUENTIAL` says.
    // The dense-matrix build is chromatic too, so that variable does not
    // apply to it either.
    let node_parallel = kernel == Kernel::Gibbs && (gibbs_node_parallel() || gibbs_spill || matrix);
    // A unit model with a row past one chunk takes `msa_unit_dense`, and one
    // past `K` takes `msa_unit_spill` (both, when it is both). A weighted
    // model with a long row takes the weighted dense build, and one past `K`
    // takes the weighted spill build, on `int8_t` storage when `i8_scale` fits
    // and `int` otherwise. The default build keeps the one-chunk code alone.
    let sparse_id = match kernel {
        Kernel::Msa if past_k && i8_scale.is_some() => {
            weighted_msa_pipeline(true, dense_rows, true, weighted_f32)
        }
        Kernel::Msa if wide && past_k => {
            weighted_msa_pipeline(false, dense_rows, true, weighted_f32)
        }
        Kernel::Msa if float && past_k => PipelineId::MsaFloatSpill,
        Kernel::Sa if sa_global && i8_scale.is_some() => PipelineId::SaWideI8Global,
        Kernel::Sa if sa_global && wide => PipelineId::SaWideGlobal,
        Kernel::Sa if sa_global && float => PipelineId::SaFloatGlobal,
        Kernel::Sa if sa_global => PipelineId::SaGlobal,
        Kernel::Sa if i8_scale.is_some() => PipelineId::SaWideI8,
        Kernel::Msa if dense_rows && i8_scale.is_some() => {
            weighted_msa_pipeline(true, true, false, weighted_f32)
        }
        Kernel::Msa if i8_scale.is_some() => {
            weighted_msa_pipeline(true, false, false, weighted_f32)
        }
        Kernel::Gibbs if gibbs_spill && i8_scale.is_some() => PipelineId::GibbsParallelWideI8Spill,
        Kernel::Gibbs if gibbs_spill && wide => PipelineId::GibbsParallelWideSpill,
        Kernel::Gibbs if gibbs_spill && float => PipelineId::GibbsParallelFloatSpill,
        Kernel::Gibbs if gibbs_spill => PipelineId::GibbsParallelSpill,
        Kernel::Gibbs if node_parallel && i8_scale.is_some() => PipelineId::GibbsParallelWideI8,
        Kernel::Gibbs if i8_scale.is_some() => PipelineId::GibbsWideI8,
        Kernel::Sa if wide => PipelineId::SaWide,
        Kernel::Sa if float => PipelineId::SaFloat,
        Kernel::Sa => PipelineId::Sa,
        Kernel::Msa if wide && dense_rows => {
            weighted_msa_pipeline(false, true, false, weighted_f32)
        }
        Kernel::Msa if wide => weighted_msa_pipeline(false, false, false, weighted_f32),
        Kernel::Msa if float => PipelineId::MsaFloat,
        Kernel::Msa if unit_wide && past_k => PipelineId::MsaUnitWideSpill,
        Kernel::Msa if unit_wide => PipelineId::MsaUnitWide,
        Kernel::Msa if unit && past_k && dense_rows => PipelineId::MsaUnitDenseSpill,
        Kernel::Msa if unit && past_k => PipelineId::MsaUnitSpill,
        Kernel::Msa if unit && dense_rows => PipelineId::MsaUnitDense,
        Kernel::Msa => PipelineId::Msa,
        Kernel::Gibbs if node_parallel && wide => PipelineId::GibbsParallelWide,
        Kernel::Gibbs if node_parallel && float => PipelineId::GibbsParallelFloat,
        Kernel::Gibbs if node_parallel => PipelineId::GibbsParallel,
        Kernel::Gibbs if wide => PipelineId::GibbsWide,
        Kernel::Gibbs if float => PipelineId::GibbsFloat,
        Kernel::Gibbs => PipelineId::Gibbs,
    };
    // A dense-matrix multi-spin batch holds a bit matrix for a unit model.
    // Every other dense batch, and a multi-spin batch that is not a unit
    // model, holds the narrowest matrix its coefficients fit: `int8_t` storage
    // needs no CSR rule here, and weighted dense MSA selects I32 vs F32 lane
    // just like sparse MSA.
    let (pipeline_id, i8_scale) = if matrix {
        let dense_i8 = dense_i8_scale;
        let pipeline_id = match kernel {
            Kernel::Sa if dense_i8.is_some() => PipelineId::SaMatrixWideI8,
            Kernel::Sa if wide => PipelineId::SaMatrixInt,
            Kernel::Sa if float => PipelineId::SaMatrixFloat,
            Kernel::Sa => PipelineId::SaMatrixI8,
            Kernel::Gibbs if dense_i8.is_some() => PipelineId::GibbsMatrixWideI8,
            Kernel::Gibbs if wide => PipelineId::GibbsMatrixInt,
            Kernel::Gibbs if float => PipelineId::GibbsMatrixFloat,
            Kernel::Gibbs => PipelineId::GibbsMatrixI8,
            _ if unit => PipelineId::MsaMatrixBitsUnit,
            _ if dense_i8.is_some() && weighted_f32 => PipelineId::MsaMatrixI8F32,
            _ if dense_i8.is_some() => PipelineId::MsaMatrixI8,
            _ if wide && weighted_f32 => PipelineId::MsaMatrixIntF32,
            _ if wide => PipelineId::MsaMatrixInt,
            _ => PipelineId::MsaMatrixFloat,
        };
        (pipeline_id, dense_i8)
    } else {
        (sparse_id, i8_scale)
    };
    let pipeline = device.pipeline(pipeline_id)?;
    // The sparse pipeline's thread limit, read by the CSR multi-spin width and
    // by the dense-matrix Gibbs kernel that is not wide (which keeps the
    // sparse RNG streams). Cooperative dense MSA uses a fixed 256-thread width
    // with keyed draws and never compiles the sparse pipeline.
    let sparse_threads =
        if (kernel == Kernel::Msa && !matrix) || (kernel == Kernel::Gibbs && matrix && !wide) {
            device
                .pipeline(sparse_id)?
                .max_total_threads_per_threadgroup() as usize
        } else {
            0
        };

    // Dispatch geometry is constant across a batch's chunks, and must be: the
    // chromatic and multi-spin kernels' RNG stream identity is
    // `(threadgroup, thread_in_group)`, so varying the threadgroup width
    // mid-anneal would resume the wrong streams.
    //
    // Sequential kernels: one threadgroup per problem, `num_reads` threads (one
    // per read) each — `problem_id = thread_id / num_reads` = the threadgroup
    // index, so a model maps to a core and its reads are the threads inside.
    //
    // Chromatic Gibbs: one threadgroup per *sample* (`sample_id =
    // problem*num_reads + read`), and its threads split each color's nodes. The
    // group is capped at 256 by the kernel's `threadgroup int
    // partial_energies[256]` reduction array.
    //
    // Multi-spin: CSR dispatches one threadgroup per (problem, 32-replica word)
    // with up to 1,024 threads splitting each colour class; dense-matrix
    // dispatches one cooperative 256-thread threadgroup per problem across all
    // `words` (1..=32).
    let words = num_reads.div_ceil(MSA_LANES);
    let max_threads = pipeline.max_total_threads_per_threadgroup() as usize;
    let msa_width = MSA_THREADS.min(sparse_threads).max(1);
    if matrix
        && kernel == Kernel::Msa
        && (max_threads < MSA_MATRIX_THREADS
            || pipeline.thread_execution_width() as usize != MSA_LANES)
    {
        return Err(SampleError::TooLarge(format!(
            "the dense-matrix multi-spin kernel needs {MSA_MATRIX_THREADS} threads of width {MSA_LANES}; \
             this device admits {max_threads} threads of width {}",
            pipeline.thread_execution_width()
        )));
    }
    let (groups, threads_per_group) = match kernel {
        // One cooperative 256-thread group per problem on dense-matrix storage.
        Kernel::Msa if matrix => (num_problems, MSA_MATRIX_THREADS),
        Kernel::Msa => (num_problems * words, msa_width),
        Kernel::Gibbs if node_parallel && wide => {
            if max_threads < WIDE_GIBBS_GROUP {
                return Err(SampleError::TooLarge(format!(
                    "the wide Gibbs kernel needs {WIDE_GIBBS_GROUP} threads per group; this device admits {max_threads}"
                )));
            }
            (num_samples, WIDE_GIBBS_GROUP)
        }
        Kernel::Gibbs if node_parallel && matrix => {
            // The dense kernel keeps the RNG streams of the sparse chromatic
            // kernel, so it takes that kernel's group width.
            let width = 256.min(sparse_threads).max(1);
            if max_threads < width {
                return Err(SampleError::TooLarge(format!(
                    "the dense-matrix Gibbs kernel needs {width} threads per group; this device admits {max_threads}"
                )));
            }
            (num_samples, width)
        }
        Kernel::Gibbs if node_parallel => (num_samples, 256.min(max_threads).max(1)),
        Kernel::Sa | Kernel::Gibbs if four_byte => {
            let group = wide_sa_group(num_reads, max_threads);
            (num_samples.div_ceil(group), group)
        }
        Kernel::Sa | Kernel::Gibbs => (num_problems, num_reads),
    };
    if kernel == Kernel::Msa {
        tracing::debug!(threads_per_group, "msa dispatch width");
    }
    // `buffer(12)`: threads for SA / sequential Gibbs (one per read),
    // threadgroups for chromatic Gibbs and multi-spin. Also the count
    // `chunk_plan` multiplies: spin updates per thread, or word updates per
    // threadgroup.
    let num_threads = match kernel {
        Kernel::Msa => groups,
        Kernel::Sa | Kernel::Gibbs => num_samples,
    };
    let dims = BatchDims {
        n,
        num_betas,
        sweeps_per,
        num_threads,
        num_problems,
        num_reads,
        packed_size,
    };

    // The sparse multi-spin kernel's spin words live in threadgroup memory
    // sized per dispatch. Dense-matrix MSA keeps spins in device memory and
    // uses threadgroup(0) for its cooperative row/partial scratch (plus the
    // per-rung `kt` threshold table on I32 weighted builds). Refuse a job the
    // opened device cannot hold rather than let Metal fail the command buffer,
    // which would end the session as a DeviceFault for a per-job size problem.
    let weighted_msa = kernel == Kernel::Msa && (wide || float);
    let shared_spins = (!matrix && (weighted_msa || (unit && past_k))).then_some(k);
    let packed_msa = kernel == Kernel::Msa && wide && !matrix;
    let float_sparse = kernel == Kernel::Msa && float && !matrix;
    let dense_msa = kernel == Kernel::Msa && matrix;
    let dense_i32 = dense_msa && wide && !weighted_f32;
    let field_max = if packed_msa || dense_i32 {
        let milli = graphs
            .iter()
            .filter_map(|graph| crate::representation::max_field_milli(graph))
            .max()
            .unwrap_or(0);
        i32::try_from(milli / i64::from(wide_unit)).map_err(|_| {
            SampleError::Driver(format!(
                "a local field of {milli} milli passes the kernel's index"
            ))
        })?
    } else {
        0
    };
    let (state_bytes, rung_table_entries, rung_table_bytes, dense_tg_spin_words) = if dense_msa {
        // Binary dense holds `partial[256]`; weighted dense holds `row[256]`,
        // `partial[256]`, and optional `kt[kt_len]` on I32 builds. When
        // `replicas < 256` with column striping (`stride > 1`) and the
        // transposed spin table fits in <= 16 KB of remaining threadgroup
        // memory, stage `by_replica` in threadgroup(0) after `kt`.
        let replicas = words * MSA_LANES;
        let node_words = n.div_ceil(32).max(1);
        let spin_words = node_words.saturating_mul(replicas);
        let base_bytes = if unit {
            MSA_MATRIX_THREADS * 4
        } else {
            2 * MSA_MATRIX_THREADS * 4
        };
        let entries = if dense_i32 && !tuning.msa_exact_neglog {
            dense_i32_kt_entries(field_max, tg_limit)
        } else {
            0
        };
        let kt_words = entries.div_ceil(2);
        let before_spins = base_bytes + kt_words * 4;
        let wants_tg_spins = replicas < MSA_MATRIX_THREADS
            && (MSA_MATRIX_THREADS / replicas) > 1
            && (!unit || node_words >= 32);
        let spin_bytes = spin_words.saturating_mul(4);
        let tg_spin_words = if wants_tg_spins
            && spin_bytes <= 16_384
            && before_spins.saturating_add(spin_bytes) <= tg_limit
        {
            spin_words
        } else {
            0
        };
        let total_bytes = (before_spins + tg_spin_words * 4).div_ceil(16) * 16;
        (total_bytes, entries, 0, tg_spin_words)
    } else {
        let state_bytes = (shared_spins.map_or(n, |k| k.min(n)).max(1) * 4).div_ceil(16) * 16;
        let entries = if packed_msa && !weighted_f32 && !tuning.msa_exact_neglog {
            let spare = tg_limit.saturating_sub(state_bytes + MSA_STATIC_TG_BYTES) / 16 * 8;
            (usize::try_from(field_max).unwrap_or(0) + 2)
                .min(MSA_KT_LEN)
                .min(spare)
        } else {
            0
        };
        let table_bytes = (entries * 2).div_ceil(16) * 16;
        (state_bytes, entries, table_bytes, 0)
    };
    // `validate_batch_within` refused every batch whose 32-bit kernel
    // indices would pass their range (`capacity::check_indices`).
    if kernel == Kernel::Msa {
        let static_tg = if dense_msa { 0 } else { MSA_STATIC_TG_BYTES };
        let wide_cut = if unit_wide && !dense_msa {
            MSA_WIDE_CUT_TG_BYTES
        } else {
            0
        };
        let need = state_bytes + static_tg + wide_cut + rung_table_bytes;
        let have = tg_limit;
        if need > have {
            return Err(SampleError::TooLarge(format!(
                "graph N={n} needs {need} B of threadgroup memory; device offers {have} B"
            )));
        }
    }
    let (cached, inputs) = if matrix {
        let cached = if kernel == Kernel::Sa {
            device.topology_cache.get_or_build_bare(device, first)?
        } else {
            // Multi-spin and Gibbs read the colour classes. The greedy
            // colouring of a model without CSR arrays is the one the sparse
            // build gives, so Gibbs keeps the sparse update order.
            device
                .topology_cache
                .get_or_build_colors(device, first, four_color)?
        };
        let kind = if unit {
            MatrixKind::Bits
        } else if let Some(scale) = i8_scale {
            MatrixKind::Int8(scale)
        } else if rep == Representation::Int8 {
            // Whole units: the milli value divided by 1,000.
            MatrixKind::Int8(1_000)
        } else if wide {
            MatrixKind::Int32(wide_unit)
        } else {
            MatrixKind::Float32
        };
        let inputs = upload_dense_inputs(device, graphs, n, kind)?;
        (cached, inputs)
    } else {
        let cached = device
            .topology_cache
            .get_or_build(device, first, four_color)?;
        let inputs = upload_inputs(device, &cached, graphs, kernel, rep, wide_unit, i8_scale)?;
        (cached, inputs)
    };

    let simd_width = pipeline.thread_execution_width() as usize;
    let weighted_layout = if packed_msa {
        Some(WeightedLayout::new(
            field_max,
            rung_table_entries,
            &first_rungs,
            &cached.topo.colors.counts,
            threads_per_group,
            simd_width,
        ))
    } else if float_sparse {
        // The float kernel sums in `float` and reads no rung table.
        // `sum_bits` is unused there; 32 records a full-width field.
        let mut layout = WeightedLayout::new(
            0,
            0,
            &[],
            &cached.topo.colors.counts,
            threads_per_group,
            simd_width,
        );
        layout.sum_bits = 32;
        Some(layout)
    } else {
        None
    };
    let cost = match (rep, kernel) {
        // Each cooperative 256-thread problem group walks `n` columns across
        // `passes = ceil(replicas / 256)` replica passes per spin update,
        // planned at `msa_matrix_rate` column updates per second.
        (_, Kernel::Msa) if matrix => {
            let passes = words.div_ceil(MSA_MATRIX_THREADS / MSA_LANES).max(1);
            n.max(1) as f64 * passes as f64
        }
        // A flip of the SA kernel walks the `n` columns of its row, and the
        // SIMD groups of a dispatch run side by side, so one sweep of the
        // dispatch walks `n * n` columns (`num_threads * n * cost`), at
        // `sa_matrix_rate` columns per second.
        (_, Kernel::Sa) if matrix => n.max(1) as f64 / dims.num_threads.max(1) as f64,
        // The same for a Gibbs update: it walks the `n` columns of its row,
        // and the threadgroups of a dispatch run side by side, at
        // `gibbs_matrix_rate` columns per second.
        (_, Kernel::Gibbs) if matrix => n.max(1) as f64 / dims.num_threads.max(1) as f64,
        (Representation::Wide, Kernel::Sa) => WIDE_SA_COST_FACTOR,
        (Representation::Wide, Kernel::Gibbs) => WIDE_GIBBS_COST_FACTOR,
        (Representation::Float32, Kernel::Sa) => FLOAT_SA_COST_FACTOR,
        (Representation::Float32, Kernel::Gibbs) => FLOAT_GIBBS_COST_FACTOR,
        // The weighted factors are per word update of one row chunk. A
        // denser row is walked in chunks of MSA_UNIT_MAX_DEG, so the cost
        // grows with the chunk count, and a dense model of few nodes is
        // planned by its colour steps. The milli lane keeps its one-chunk
        // plan up to MSA_UNIT_MAX_DEG, so Advantage2 plans as it did. Every
        // graph of a batch shares `first`'s topology, so its degree is the
        // batch's.
        (Representation::Wide, Kernel::Msa) if dense_rows => {
            WEIGHTED_MSA_DENSE_COST_FACTOR
                * msa_row_chunks(max_csr_degree(first)) as f64
                * msa_colour_step_factor(&cached.topo.colors.counts, threads_per_group, n)
        }
        (Representation::Wide, Kernel::Msa) => WEIGHTED_MSA_COST_FACTOR,
        (Representation::Float32, Kernel::Msa) => {
            FLOAT_MSA_COST_FACTOR
                * msa_row_chunks(max_csr_degree(first)) as f64
                * msa_colour_step_factor(&cached.topo.colors.counts, threads_per_group, n)
        }
        // The unit dense build walks the same row chunks. Its rate is the
        // unit kernel's, so the chunk count is the cost, without the weighted
        // lane's factor.
        (Representation::Binary, Kernel::Msa) if dense_rows => {
            msa_row_chunks(max_csr_degree(first)) as f64
                * msa_colour_step_factor(&cached.topo.colors.counts, threads_per_group, n)
        }
        (Representation::Binary | Representation::Int8, _) => 1.0,
    } * if sa_global && !matrix {
        SA_GLOBAL_COST_FACTOR
    } else if gibbs_spill {
        GIBBS_SPILL_COST_FACTOR
    } else {
        1.0
    } * if matrix {
        1.0
    } else {
        // A CSR update walks the node's row, so its cost grows with the
        // degree past the degree 20 the rates were measured at.
        sweep_degree_factor(kernel, mean_degree(first))
    };
    let colours = usize::try_from(cached.topo.colors.num_colors).unwrap_or(0);
    // Global SA's part count follows this batch's degree and problem count.
    // [`sweep_parts`] cannot see those, so it prices a degree-20 problem.
    let parts = if matrix && (kernel == Kernel::Msa || kernel == Kernel::Gibbs) {
        colours.max(1)
    } else if kernel == Kernel::Sa && matrix {
        sweep_parts(Kernel::Sa, Storage::Dense, 0, n)
    } else if kernel == Kernel::Sa && sa_global {
        node_block_parts(
            n,
            one_sweep_ms(&SweepShape {
                kernel: Kernel::Sa,
                storage: Storage::Spill,
                nodes: n,
                degree: mean_degree(first),
                problems: num_problems,
                reads: num_reads,
                in_flight,
                cores: host_gpu_cores(),
            }),
        )
    } else {
        1
    };
    let parts_i = i32::try_from(parts).unwrap_or(i32::MAX);
    // The nodes of each part, which price the chunks of a split sweep. A
    // colour class costs its rows, so unequal classes are not averaged.
    let part_nodes: Vec<usize> = if parts <= 1 {
        Vec::new()
    } else if matrix && (kernel == Kernel::Msa || kernel == Kernel::Gibbs) {
        cached
            .topo
            .colors
            .counts
            .iter()
            .map(|&count| usize::try_from(count).unwrap_or(0))
            .collect()
    } else {
        node_block_sizes(n, parts)
    };
    debug_assert!(part_nodes.is_empty() || part_nodes.len() == parts);
    let plan = match plan_override {
        Some(p) => ChunkPlan::Explicit(
            p.iter()
                .map(|&(start, count)| {
                    let mut chunk = Chunk::rungs(start, count, sweeps_per);
                    chunk.part_count = parts_i;
                    chunk
                })
                .collect(),
        ),
        None => build_chunk_plan(
            kernel,
            &dims,
            groups,
            in_flight,
            cost,
            kernel == Kernel::Msa
                || kernel == Kernel::Sa
                || (kernel == Kernel::Gibbs && node_parallel),
            if matrix {
                Some(tuning.planning_rate.unwrap_or_else(|| match kernel {
                    Kernel::Sa => sa_matrix_rate(in_flight),
                    Kernel::Gibbs => gibbs_matrix_rate(in_flight),
                    Kernel::Msa => msa_matrix_rate(groups, in_flight),
                }))
            } else {
                tuning.planning_rate
            },
            &part_nodes,
        ),
    };
    let mut pooled = Vec::new();
    let (out, kstate) = match kernel {
        Kernel::Sa => (
            DispatchBuffers {
                beta: checked_buffer(device.try_buffer_from_slice(&beta))?,
                seeds: checked_buffer(device.try_buffer_from_slice(&seeds))?,
                samples: checked_buffer(
                    device.try_zeroed_buffer((num_samples * packed_size) as u64),
                )?,
                energies: checked_buffer(device.try_zeroed_buffer((num_samples * 4) as u64))?, // i32
            },
            KernelEncode::Sa {
                persist: {
                    let persist = new_sa_persistent(
                        &device.buffer_pool,
                        &device.device,
                        &dims,
                        if four_byte { 4 } else { 1 },
                    )?;
                    pooled.extend(persist.iter().cloned());
                    if matrix {
                        // The dense inputs are rented from the pool too.
                        pooled.extend([inputs.j.clone(), inputs.h.clone()]);
                    }
                    persist
                },
            },
        ),
        Kernel::Gibbs => (
            DispatchBuffers {
                beta: checked_buffer(device.try_buffer_from_slice(&beta))?,
                seeds: checked_buffer(device.try_buffer_from_slice(&seeds))?,
                samples: checked_buffer(
                    device.try_zeroed_buffer((num_samples * packed_size) as u64),
                )?,
                energies: checked_buffer(device.try_zeroed_buffer((num_samples * 4) as u64))?, // i32
            },
            KernelEncode::Gibbs {
                persist: {
                    let persist = new_gibbs_persistent(
                        &device.buffer_pool,
                        &device.device,
                        &dims,
                        node_parallel,
                        threads_per_group,
                    )?;
                    pooled.extend(persist.iter().cloned());
                    if matrix {
                        // The dense inputs are rented from the pool too.
                        pooled.extend([inputs.j.clone(), inputs.h.clone()]);
                    }
                    persist
                },
                shared_spins: gibbs_spill.then(|| i32::try_from(gibbs_prefix).unwrap_or(i32::MAX)),
            },
        ),
        Kernel::Msa => {
            let beta_buf = pooled_from_slice(&device.buffer_pool, &device.device, &beta)?;
            // The kernel writes `samples`, `energies`, and the persistent buffers
            // in full before any read (first chunk initializes state and RNG, and
            // every read's bytes are packed), so pooled buffers need no zeroing.
            let samples = device
                .buffer_pool
                .take(&device.device, (num_samples * packed_size) as u64)?;
            let energies = device
                .buffer_pool
                .take(&device.device, (num_samples * 4) as u64)?;
            let keyed_sparse = packed_msa || float_sparse;
            let persist = if matrix {
                new_msa_dense_persistent(
                    &device.buffer_pool,
                    &device.device,
                    num_problems,
                    words,
                    n,
                )?
            } else {
                new_msa_persistent(
                    &device.buffer_pool,
                    &device.device,
                    groups,
                    n,
                    (!keyed_sparse).then_some(threads_per_group),
                )?
            };
            pooled.extend([
                inputs.j.clone(),
                inputs.h.clone(),
                beta_buf.clone(),
                samples.clone(),
                energies.clone(),
                persist.0.clone(),
            ]);
            pooled.extend(persist.1.clone());
            (
                DispatchBuffers {
                    beta: beta_buf,
                    seeds: checked_buffer(device.try_buffer_from_slice(&seeds))?,
                    samples,
                    energies,
                },
                KernelEncode::Msa {
                    persist,
                    words: words as i32,
                    state_bytes: (state_bytes + rung_table_bytes) as u64,
                    shared_spins: shared_spins.map(|k| i32::try_from(k).unwrap_or(i32::MAX)),
                    dense_window: matrix.then(|| {
                        (
                            field_max,
                            i32::try_from(rung_table_entries).unwrap_or(i32::MAX),
                            i32::try_from(dense_tg_spin_words).unwrap_or(0),
                        )
                    }),
                    weighted: match &weighted_layout {
                        Some(layout) => {
                            let words =
                                layout.words(i32::try_from(state_bytes / 4).unwrap_or(i32::MAX));
                            Some(checked_buffer(device.try_buffer_from_slice(&words))?)
                        }
                        None => None,
                    },
                },
            )
        }
    };

    let colors = cached.colors.clone();
    let num_colors = cached.topo.colors.num_colors;
    Ok(EncodedBatch {
        // The weighted entry and its float lane leave energies to the host.
        device_energy: kernel == Kernel::Msa
            && !matrix
            && !wide
            && !float
            && !unit_wide
            && graphs.iter().all(|g| device_energy_exact(g)),
        active_cmd: None,
        committed_chunks: 0,
        retired_gpu_us: 0,
        retired_max_chunk_us: 0,
        retired_failed: None,
        chunk_timings: None,
        d_samples: out.samples.clone(),
        n,
        num_reads,
        num_problems,
        packed_size,
        queue: device.queue.clone(),
        pipeline: pipeline.clone(),
        pipeline_name: pipeline_id.name(),
        weighted_layout,
        inputs,
        out,
        dims,
        kstate,
        wide_accept,
        wide_unit,
        #[cfg(test)]
        i8_storage: i8_scale.is_some(),
        colors,
        num_colors,
        groups,
        threads_per_group,
        plan,
        num_parts: parts_i,
        cached,
        pool: std::sync::Arc::clone(&device.buffer_pool),
        pooled,
        storage: if matrix {
            Storage::Dense
        } else if (kernel == Kernel::Msa && past_k) || sa_global || gibbs_spill {
            Storage::Spill
        } else {
            Storage::Threadgroup
        },
    })
}

fn pad_i32(v: &[i32]) -> Vec<i32> {
    if v.is_empty() {
        vec![0i32]
    } else {
        v.to_vec()
    }
}

/// Harvest a batch that committed every planned chunk.
///
/// Production callers drive `commit_next` synchronously and stop on cancel
/// without calling this function; returning `SampleError::Driver` here guards
/// against harvesting partial output if a caller skips the completion check.
fn harvest_if_complete(
    batch: &EncodedBatch,
    graphs: &[&IsingGraph],
) -> Result<Vec<Vec<SamplerResult>>, SampleError> {
    if batch.committed_chunks != batch.plan.len() {
        return Err(SampleError::Driver("cancelled before the last part".into()));
    }
    harvest_batch(batch, graphs)
}

/// Read a completed batch's bit-packed samples and return results in `graphs` order.
/// Whole-unit multi-spin graphs use device energies, with one job in 1,000
/// audited on the host. SA, Gibbs, and non-integer graphs use host scoring.
///
/// `graphs` must be the exact slice passed to [`encode_batch`] (same order and
/// length) so each problem's spins are scored against its own `h`/`J`.
/// Buffer reads run on the caller's thread. Unpacking and host scoring run
/// on a rayon pool, with one task per problem.
pub(crate) fn harvest_batch(
    batch: &EncodedBatch,
    graphs: &[&IsingGraph],
) -> Result<Vec<Vec<SamplerResult>>, SampleError> {
    // Was a `debug_assert_eq!`, which is compiled out in release — a length
    // mismatch would index `packed` from `graphs` while sizing it from
    // `batch.num_problems` and panic the miner.
    if graphs.len() != batch.num_problems {
        return Err(SampleError::Driver(format!(
            "harvest_batch graphs.len()={} != batch.num_problems={}",
            graphs.len(),
            batch.num_problems
        )));
    }
    harvest_leading(batch, graphs)
}

/// [`harvest_batch`] for the leading `graphs.len()` problems of `batch`
/// only, so a caller that scores one problem reads one problem's buffers.
fn harvest_leading(
    batch: &EncodedBatch,
    graphs: &[&IsingGraph],
) -> Result<Vec<Vec<SamplerResult>>, SampleError> {
    if graphs.len() > batch.num_problems {
        return Err(SampleError::Driver(format!(
            "harvest of {} problems from a batch of {}",
            graphs.len(),
            batch.num_problems
        )));
    }
    let count = graphs.len() * batch.num_reads * batch.packed_size;
    let packed = read_i8_buffer(&batch.d_samples, count)?;
    let (num_reads, packed_size, n) = (batch.num_reads, batch.packed_size, batch.n);
    // A kernel sums its energy in milli only at a scale of 1. A scaled
    // batch never sets `device_energy`; if one did, the host scores it.
    debug_assert!(!batch.device_energy || batch.wide_unit == 1);
    let energies = if batch.device_energy && batch.wide_unit == 1 {
        Some(read_i32_buffer(
            &batch.out.energies,
            graphs.len() * num_reads,
        )?)
    } else {
        None
    };
    decode_packed_reads(
        &packed,
        energies.as_deref(),
        graphs,
        num_reads,
        packed_size,
        n,
    )
}

/// Decode dense job regions in graph order, then audit device energies.
/// Callers provide initialized storage for graphs.len() * num_reads reads.
pub(crate) fn decode_packed_reads(
    packed: &[i8],
    energies: Option<&[i32]>,
    graphs: &[&IsingGraph],
    num_reads: usize,
    packed_size: usize,
    n: usize,
) -> Result<Vec<Vec<SamplerResult>>, SampleError> {
    use rayon::prelude::*;

    let out: Vec<Vec<SamplerResult>> = graphs
        .par_iter()
        .enumerate()
        .map(|(p, graph)| {
            // The kernels never see a self-loop, so a device energy lacks its
            // constant.
            let offset = if energies.is_some() {
                crate::representation::self_loop_offset_milli(graph)
            } else {
                0
            };
            (0..num_reads)
                .map(|r| {
                    let start = (p * num_reads + r) * packed_size;
                    let spins = unpack_spins(&packed[start..start + packed_size], n);
                    match energies {
                        Some(e) => SamplerResult {
                            spins,
                            energy_milli: crate::representation::restore_device_energy(
                                e[p * num_reads + r],
                                offset,
                            ),
                        },
                        None => score_spins(&spins, graph),
                    }
                })
                .collect()
        })
        .collect();
    if energies.is_some() {
        audit_device_energies(&out, graphs)?;
    }
    Ok(out)
}

/// Rescore one job in [`ENERGY_AUDIT_EVERY`] on the host. A mismatch means the
/// kernel's reduction is wrong, which would turn into rejected proofs, so it
/// is a device fault rather than a per-job error.
pub(crate) fn audit_device_energies(
    out: &[Vec<SamplerResult>],
    graphs: &[&IsingGraph],
) -> Result<(), SampleError> {
    use std::sync::atomic::Ordering;
    let first = ENERGY_AUDIT_JOBS.fetch_add(out.len() as u64, Ordering::Relaxed);
    for (p, (reads, graph)) in out.iter().zip(graphs).enumerate() {
        if !(first + p as u64).is_multiple_of(ENERGY_AUDIT_EVERY) {
            continue;
        }
        for (r, read) in reads.iter().enumerate() {
            let want = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
            if read.energy_milli != want {
                return Err(SampleError::Driver(format!(
                    "device energy {} != host energy {want} for problem {p} read {r}",
                    read.energy_milli
                )));
            }
        }
    }
    Ok(())
}

/// Run `num_reads` independent anneals on the GPU for one explicit problem
/// (synchronous single-problem batch; used by `MetalSampler::sample`
/// and the golden-parity tests).
///
/// A zero-node graph short-circuits to `num_reads` empty results without
/// touching the GPU.
///
/// # Errors
///
/// Returns [`SampleError::TooLarge`] (harness `SampleError::Capacity`) when:
/// - the model does not fit the device's memory
///   (`capacity::routed_runnable_footprint`, which routes multi-spin by
///   calibrated density and per-instance footprint),
///   which bounds every kernel's model;
/// - `params.num_sweeps` exceeds `MAX_SWEEPS`, the sampler's guard against an
///   unbounded coordinator-supplied beta schedule.
///
/// Returns [`SampleError::Driver`] (harness `SampleError::DeviceFault`) when:
/// - the command buffer finished in a non-`Completed` state (device reset,
///   kernel fault, or GPU watchdog timeout) — the zeroed sample buffer would
///   otherwise score as a real all-`+1` solution;
/// - the samples buffer reads back null or shorter than the harvest expects.
///
/// [`SampleError::Metal`] is not produced by this path — device and pipeline
/// construction errors surface earlier, from [`crate::metal_device`].
///
/// # Examples
///
/// ```no_run
/// use quip_solver_metal::{sample_ising, Kernel, IsingGraph, SampleParams, metal_device::MetalDevice};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let device = MetalDevice::open(0)?;
/// let graph = IsingGraph::new(
///     vec![1.0, -1.0, 0.0, 1.0],
///     vec![1.0, -1.0, 1.0, -1.0],
///     vec![(0, 1), (1, 2), (2, 3), (3, 0)],
/// );
/// let params = SampleParams {
///     num_reads: 4,
///     num_sweeps: 64,
///     ..Default::default()
/// };
/// let samples = sample_ising(&device, &graph, &params, Kernel::Sa)?;
/// assert_eq!(samples.len(), 4);
/// # Ok(())
/// # }
/// ```
pub fn sample_ising(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
) -> Result<Vec<SamplerResult>, SampleError> {
    sample_planned(device, graph, params, kernel, None, true)
}

/// [`sample_ising`] carrying a pre-resolved schedule so upload reuses the
/// exact `f32` ladder resolved before sampling without rebuilding it.
pub(crate) fn sample_ising_with_schedule(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    resolved: &ResolvedMetalSchedule,
) -> Result<Vec<SamplerResult>, SampleError> {
    sample_planned_with_beta(
        device,
        graph,
        params,
        kernel,
        None,
        true,
        Some(&resolved.beta_f32),
    )
}

/// The reads of [`sample_ising_tuned`] and how its anneal was split.
#[doc(hidden)]
#[derive(Debug)]
pub struct TunedRun {
    /// The reads, as [`sample_ising`] returns them.
    pub reads: Vec<SamplerResult>,
    /// Number of command buffers in the plan, without requiring a materialized
    /// chunk vector.
    pub chunk_count: usize,
    /// The command buffers, in order.
    pub plan: Vec<Chunk>,
    /// GPU time of the longest command buffer, microseconds.
    pub max_chunk_us: u64,
    /// GPU time of each command buffer, in the order of `plan`, microseconds.
    pub chunk_us: Vec<u64>,
    /// GPU time of every command buffer together, microseconds.
    pub gpu_time_us: u64,
    /// The storage tier the anneal ran on.
    pub storage: crate::capacity::Storage,
    /// Name of the pipeline that ran the anneal. Empty when the graph has no nodes.
    pub pipeline: &'static str,
    /// How the sparse weighted integer-coefficient kernel split its work.
    /// `None` on every other pipeline.
    pub weighted_layout: Option<WeightedLayout>,
    /// Actual per-rung `kt` table entry count encoded into slot 29 on dense
    /// weighted `I32` dispatches (`0` when disabled or on other pipelines).
    pub dense_kt_len: usize,
}

/// [`sample_ising`] with the batch kernels' test `tuning`, so tests can
/// compare a spilled, global-state, or windowed anneal with a plain one of
/// the same seed.
///
/// # Errors
///
/// The same as [`sample_ising`].
#[doc(hidden)]
pub fn sample_ising_tuned(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    tuning: Tuning,
) -> Result<TunedRun, SampleError> {
    run_planned(device, graph, params, kernel, None, true, tuning)
}

/// The read cap and the sweep limit. They apply to an empty model too, as
/// the stream applies them (`resident::validate`).
fn check_job_limits(params: &SampleParams, kernel: Kernel) -> Result<(), SampleError> {
    if params.num_reads > kernel_max_reads(kernel) {
        return Err(SampleError::TooLarge(format!(
            "{} reads exceed the {} reads a {kernel:?} job gets",
            params.num_reads,
            kernel_max_reads(kernel)
        )));
    }
    let _ = schedule_dims(params)?;
    Ok(())
}

/// Preflight a single benchmark model against sweep limits and device
/// admission before allocating device buffers or opening output files.
/// Under forced dense storage, cheap sweep and device-memory checks run
/// before `topology::dense_candidate`'s quadratic pair scan.
pub(crate) fn preflight_single(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    tuning: Tuning,
) -> Result<(), SampleError> {
    check_job_limits(params, kernel)?;
    let has_loops = graph.edges.iter().any(|(u, v)| u == v);
    if has_loops {
        kernel_representation(graph, kernel).map_err(SampleError::TooLarge)?;
    }
    let physical = physical_graph(graph);
    let dense = if tuning.force_dense {
        DenseMode::Forced
    } else if tuning.force_sparse {
        DenseMode::Off
    } else {
        DenseMode::Auto
    };
    let _ = validate_batch_inner(
        &[physical.as_ref()],
        params,
        kernel,
        &device_limits(&device.device),
        I8Storage {
            csr: true,
            dense: true,
        },
        tuning.node_cap,
        dense,
        1,
        tuning.msa_float_lane,
        tuning.msa_weighted_lane,
    )?;
    Ok(())
}

/// The reads of model zero of [`sample_load_tuned`] and how the load ran.
#[doc(hidden)]
#[derive(Debug)]
pub struct LoadRun {
    /// The reads of model zero, as [`sample_ising`] returns them.
    pub reads: Vec<SamplerResult>,
    /// The command buffers of every batch together.
    pub command_buffers: usize,
    /// Time the GPU ran any command buffer of the load, microseconds: the
    /// union of their GPU spans, so batches that overlap count once.
    pub gpu_busy_us: u64,
    /// The storage tier of model zero's batch.
    pub storage: crate::capacity::Storage,
    /// Name of the pipeline of model zero's batch. Empty when the graph has
    /// no nodes.
    pub pipeline: &'static str,
    /// How the sparse weighted integer-coefficient kernel split model zero's
    /// batch. `None` on every other pipeline.
    pub weighted_layout: Option<WeightedLayout>,
    /// Problems batched per command buffer (`cap`).
    pub batch_cap: usize,
    /// Concurrent batches kept in flight (`in_flight`).
    pub in_flight: usize,
}

/// `models` copies of `graph` under load, as the stream runs a full queue:
/// batches of at most `streaming::batch_size_for_reads` problems, fewer
/// when one sweep beside a second batch would pass the chunk limit, and
/// `streaming::STREAM_IN_FLIGHT` batches on the GPU at once,
/// each with one committed chunk. A load of one model, a model the
/// admission runs only alone, and every dense-matrix model run one per
/// batch with no second batch.
/// Copy `i` takes seed `params.seed + i`, so copy zero anneals as
/// [`sample_ising_tuned`] does. Only copy zero's reads are scored.
///
/// # Errors
///
/// The same as [`sample_ising`].
#[doc(hidden)]
pub fn sample_load_tuned(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    tuning: Tuning,
    models: usize,
) -> Result<LoadRun, SampleError> {
    check_job_limits(params, kernel)?;
    if graph.num_nodes() == 0 {
        let run = run_planned(device, graph, params, kernel, None, true, tuning)?;
        return Ok(LoadRun {
            reads: run.reads,
            command_buffers: 0,
            gpu_busy_us: 0,
            storage: run.storage,
            pipeline: run.pipeline,
            weighted_layout: None,
            batch_cap: 1,
            in_flight: 1,
        });
    }
    let nominal = crate::streaming::batch_size_for_reads(kernel, params.num_reads);
    let in_flight = crate::streaming::STREAM_IN_FLIGHT;
    let dense = if tuning.force_dense {
        DenseMode::Forced
    } else if tuning.force_sparse {
        DenseMode::Off
    } else {
        DenseMode::Auto
    };
    // One model runs alone, so its plan gets the whole dispatch budget, as
    // `sample_ising_tuned` plans it.
    let (cap, in_flight) =
        match one_sweep_problem_cap_with_mode(graph, params, kernel, in_flight, nominal, dense) {
            Some(cap) if models > 1 && !tuning.force_dense => (cap, in_flight),
            _ => (1, 1),
        };
    let jobs: Vec<SampleParams> = (0..models.max(1) as u64)
        .map(|i| SampleParams {
            seed: params.seed.wrapping_add(i),
            ..params.clone()
        })
        .collect();
    let mut pending = jobs.chunks(cap).enumerate();
    let mut live = std::collections::VecDeque::new();
    let mut spans = Vec::new();
    let mut command_buffers = 0;
    let mut first = None;
    loop {
        while live.len() < in_flight {
            let Some((index, chunk)) = pending.next() else {
                break;
            };
            let problems: Vec<_> = chunk.iter().map(|p| (graph, p)).collect();
            let mut batch = encode_batch_storage(
                device,
                &problems,
                kernel,
                in_flight,
                None,
                true,
                tuning,
                DenseMode::Auto,
            )?;
            batch.commit_next(|| false);
            live.push_back((index, batch));
        }
        let Some((index, mut batch)) = live.pop_front() else {
            break;
        };
        batch.wait_until_completed();
        if let Some(span) = batch.retire_active() {
            spans.push(span);
        }
        if batch.commit_next(|| false) {
            live.push_back((index, batch));
            continue;
        }
        if let Some(status) = batch.failed_status() {
            return Err(SampleError::Driver(format!(
                "metal command buffer did not complete: status {status:?}"
            )));
        }
        if batch.committed_chunks != batch.plan.len() {
            return Err(SampleError::Driver("cancelled before the last part".into()));
        }
        command_buffers += batch.committed_chunks;
        if index == 0 {
            let mut reads = harvest_leading(&batch, &[graph])?.remove(0);
            reads.truncate(params.num_reads.max(1));
            first = Some((
                reads,
                batch.storage,
                batch.pipeline_name,
                batch.weighted_layout.clone(),
            ));
        }
    }
    let (reads, storage, pipeline, weighted_layout) =
        first.ok_or_else(|| SampleError::Driver("the load ran no batch".into()))?;
    Ok(LoadRun {
        reads,
        command_buffers,
        gpu_busy_us: busy_us(spans),
        storage,
        pipeline,
        weighted_layout,
        batch_cap: cap,
        in_flight,
    })
}

/// Microseconds covered by the union of `spans` (start and end seconds).
fn busy_us(mut spans: Vec<(f64, f64)>) -> u64 {
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut busy = 0.0;
    let mut reach = f64::NEG_INFINITY;
    for (start, end) in spans {
        let from = start.max(reach);
        if end > from {
            busy += end - from;
            reach = end;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a sum of positive GPU spans, far below u64::MAX microseconds"
    )]
    let us = (busy * 1_000_000.0) as u64;
    us
}

/// One problem through [`encode_batch_inner`], committed chunk by chunk and
/// harvested with O(1) host chunk bookkeeping (no materialized plan vector
/// and no per-chunk timing vector). A zero-node graph returns empty reads
/// without the GPU.
fn sample_planned(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    plan: Option<&[(i32, i32)]>,
    wide_i8: bool,
) -> Result<Vec<SamplerResult>, SampleError> {
    sample_planned_with_beta(device, graph, params, kernel, plan, wide_i8, None)
}

fn sample_planned_with_beta(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    plan: Option<&[(i32, i32)]>,
    wide_i8: bool,
    resolved_beta: Option<&[f32]>,
) -> Result<Vec<SamplerResult>, SampleError> {
    check_job_limits(params, kernel)?;
    if graph.num_nodes() == 0 {
        let reads = params.num_reads.max(1);
        return Ok((0..reads)
            .map(|_| SamplerResult {
                spins: vec![],
                energy_milli: 0,
            })
            .collect());
    }

    let mut batch = encode_batch_storage_with_beta(
        device,
        &[(graph, params)],
        kernel,
        1,
        plan,
        wide_i8,
        Tuning::default(),
        DenseMode::Auto,
        resolved_beta,
    )?;
    while batch.commit_next(|| false) {
        batch.wait_until_completed();
    }

    // A GPU-side failure (device reset, kernel fault, timeout) leaves d_samples
    // in its allocated-zero state; without this check the unpack would turn
    // those zeros into an all-`+1` config and score it as a real solution.
    if let Some(status) = batch.failed_status() {
        return Err(SampleError::Driver(format!(
            "metal command buffer did not complete: status {status:?}"
        )));
    }

    let mut per_problem = harvest_if_complete(&batch, &[graph])?;
    let mut samples = per_problem.remove(0);
    // The dispatch computes `simd_rounded_reads(num_reads)` samples to fill the
    // final simdgroup; the caller asked for `num_reads`. Truncate here as
    // `streaming::finish_batch` does on the batched path, so neither path can
    // return more solutions than the job requested.
    samples.truncate(params.num_reads.max(1));
    Ok(samples)
}

/// [`sample_planned`] with `tuning`, returning the chunk plan and timings.
fn run_planned(
    device: &crate::metal_device::MetalDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: Kernel,
    plan: Option<&[(i32, i32)]>,
    wide_i8: bool,
    tuning: Tuning,
) -> Result<TunedRun, SampleError> {
    check_job_limits(params, kernel)?;
    if graph.num_nodes() == 0 {
        let reads = params.num_reads.max(1);
        return Ok(TunedRun {
            reads: (0..reads)
                .map(|_| SamplerResult {
                    spins: vec![],
                    energy_milli: 0,
                })
                .collect(),
            chunk_count: 0,
            plan: Vec::new(),
            max_chunk_us: 0,
            chunk_us: Vec::new(),
            gpu_time_us: 0,
            storage: crate::capacity::Storage::Threadgroup,
            pipeline: "",
            weighted_layout: None,
            dense_kt_len: 0,
        });
    }

    let mut batch = encode_batch_storage(
        device,
        &[(graph, params)],
        kernel,
        1,
        plan,
        wide_i8,
        tuning,
        DenseMode::Auto,
    )?;
    batch.enable_chunk_timings();
    while batch.commit_next(|| false) {
        batch.wait_until_completed();
    }

    // A GPU-side failure (device reset, kernel fault, timeout) leaves d_samples
    // in its allocated-zero state; without this check the unpack would turn
    // those zeros into an all-`+1` config and score it as a real solution.
    if let Some(status) = batch.failed_status() {
        return Err(SampleError::Driver(format!(
            "metal command buffer did not complete: status {status:?}"
        )));
    }

    let mut per_problem = harvest_if_complete(&batch, &[graph])?;
    let mut samples = per_problem.remove(0);
    // The dispatch computes `simd_rounded_reads(num_reads)` samples to fill the
    // final simdgroup; the caller asked for `num_reads`. Truncate here as
    // `streaming::finish_batch` does on the batched path, so neither path can
    // return more solutions than the job requested.
    samples.truncate(params.num_reads.max(1));
    Ok(TunedRun {
        reads: samples,
        chunk_count: batch.chunk_count(),
        plan: batch.plan.to_vec(),
        max_chunk_us: batch.max_chunk_us(),
        chunk_us: batch.chunk_us(),
        gpu_time_us: batch.gpu_time_us(),
        storage: batch.storage,
        pipeline: batch.pipeline_name,
        weighted_layout: batch.weighted_layout.clone(),
        dense_kt_len: batch.dense_kt_len(),
    })
}

fn read_i8_buffer(buf: &metal::Buffer, count: usize) -> Result<Vec<i8>, SampleError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let len = buf.length() as usize;
    if len < count {
        // The `copy_nonoverlapping` below reads `count` bytes out of this
        // buffer; a short buffer would read past its allocation (UB). Sizing
        // is consistent today (allocation and harvest count share
        // `packed_size`), so this only fires on drift.
        return Err(SampleError::Driver(format!(
            "Metal buffer holds {len} bytes, need {count}"
        )));
    }
    let ptr = buf.contents() as *const i8;
    if ptr.is_null() {
        return Err(SampleError::Driver(
            "Metal buffer contents() returned null".into(),
        ));
    }
    let mut out = vec![0i8; count];
    // SAFETY: buffer is StorageModeShared; `contents()` is non-null and
    // `length() >= count` are both *checked* above (not merely assumed); `out`
    // owns `count` initialized bytes and cannot overlap the device allocation;
    // and the command buffer that wrote it completed before this call.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), count);
    }
    Ok(out)
}

fn read_i32_buffer(buf: &metal::Buffer, count: usize) -> Result<Vec<i32>, SampleError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let len = buf.length() as usize;
    if len < count * 4 {
        return Err(SampleError::Driver(format!(
            "Metal buffer holds {len} bytes, need {}",
            count * 4
        )));
    }
    let ptr = buf.contents() as *const i32;
    if ptr.is_null() {
        return Err(SampleError::Driver(
            "Metal buffer contents() returned null".into(),
        ));
    }
    let mut out = vec![0i32; count];
    // SAFETY: buffer is StorageModeShared; `contents()` is non-null and
    // `length() >= count * 4` are checked above. Metal buffers are aligned
    // for i32; `out` owns `count` initialized i32 values and cannot overlap
    // the device allocation. The writing command buffer completed before this call.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), count);
    }
    Ok(out)
}

// Host-side (GPU-free) logic only: everything under test here is `cfg(macos)`,
// so the module carries the same gate. The dispatch itself is covered by
// `tests/stream_contract.rs`, which needs a real device.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::representation::Representation;

    #[test]
    fn packed_decode_preserves_jobs_reads_and_host_scoring() {
        let a = IsingGraph::new(vec![1.0, -1.0, 0.0], vec![], vec![]);
        let b = IsingGraph::new(vec![-1.0, 1.0, 0.0], vec![], vec![]);
        let graphs = [&a, &b];
        let packed = [0, 5, 7, 2];
        let expected = [[1, 1, 1], [-1, 1, -1], [-1, -1, -1], [1, -1, 1]];
        let energies = [0, -2000, 0, -2000];
        for device_energies in [Some(energies.as_slice()), None] {
            let results = decode_packed_reads(&packed, device_energies, &graphs, 2, 1, 3).unwrap();
            assert_eq!(results.len(), 2);
            for (p, reads) in results.iter().enumerate() {
                assert_eq!(reads.len(), 2);
                for (r, read) in reads.iter().enumerate() {
                    assert_eq!(read.spins, expected[p * 2 + r]);
                    assert_eq!(read.energy_milli, i64::from(energies[p * 2 + r]));
                }
            }
        }
    }

    /// A device energy plus self-loops that pass `i64` milli together
    /// clamps once, as the consensus scorer does.
    #[test]
    fn device_energies_restore_huge_self_loops_like_the_scorer() {
        let graph = IsingGraph::new(
            vec![0.0, 0.0],
            vec![-1.0, 5e15, 5e15],
            vec![(0, 1), (0, 0), (1, 1)],
        );
        // Spins (+1, +1) score -1000 on the coupler, and (+1, -1) score +1000.
        let packed = [3, 1];
        let energies = [-1000, 1000];
        let results = decode_packed_reads(&packed, Some(&energies), &[&graph], 2, 1, 2).unwrap();
        for read in &results[0] {
            let want = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
            assert_eq!(want, i64::MAX);
            assert_eq!(read.energy_milli, want, "{:?}", read.spins);
        }
    }

    #[test]
    fn four_color_is_on_unless_disabled() {
        assert!(four_color_from(None));
        assert!(four_color_from(Some("1")));
        assert!(!four_color_from(Some("0")));
        assert!(!four_color_from(Some("false")));
        assert!(!four_color_from(Some("OFF")));
    }

    #[test]
    fn device_energy_is_exact_only_for_whole_i8_coefficients() {
        let unit = IsingGraph::new(vec![1.0, -1.0, 0.0], vec![1.0, -1.0], vec![(0, 1), (1, 2)]);
        assert!(device_energy_exact(&unit));
        let half = IsingGraph::new(vec![0.5, 0.0, 0.0], vec![1.0, 1.0], vec![(0, 1), (1, 2)]);
        assert!(!device_energy_exact(&half));
        let big = IsingGraph::new(vec![0.0; 3], vec![200.0, 1.0], vec![(0, 1), (1, 2)]);
        assert!(!device_energy_exact(&big));
        let nan = IsingGraph::new(
            vec![f64::NAN, 0.0, 0.0],
            vec![1.0, 1.0],
            vec![(0, 1), (1, 2)],
        );
        assert!(!device_energy_exact(&nan));
    }

    #[test]
    fn msa_device_energies_equal_consensus_energy() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        // 50 reads: not a whole number of 32-lane words.
        for (graph, sweeps) in [(chain(64), 32), (ring(), 256), (chain(300), 1)] {
            let mut p = params(sweeps);
            p.num_reads = 50;
            let results = sample_ising(&dev, &graph, &p, Kernel::Msa).unwrap();
            assert_eq!(results.len(), 50);
            for r in &results {
                let want = energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges);
                assert_eq!(r.energy_milli, want);
            }
        }
    }

    /// Largest command buffer of Float32 MSA batches past one row chunk.
    /// `docs/perf/2026-11-11-float-kernels.md` records a run:
    /// `cargo test --release --lib float_msa_high_degree_chunks -- --ignored --nocapture`.
    #[test]
    #[ignore = "device timing; see the doc comment"]
    #[expect(clippy::print_stdout, reason = "report the measured chunk times")]
    fn float_msa_high_degree_chunks_stay_under_the_ceiling() {
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let portfolio = crate::model_file::read_model(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/portfolio/family-b-draw000-factor.qmodel"),
        )
        .unwrap()
        .graph;
        // A circulant of degree 62 on MSA_MAX_NODES nodes: four row chunks.
        let n = MSA_MAX_NODES;
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| (1..=31).map(move |k| (u, (u + k) % n)))
            .collect();
        let circulant = |seed: usize| {
            let j = (0..edges.len())
                .map(|e| {
                    if (e * 7 + seed).is_multiple_of(3) {
                        0.0011
                    } else {
                        -0.0007
                    }
                })
                .collect();
            IsingGraph::new(vec![0.0003; n], j, edges.clone())
        };
        let circulants: Vec<IsingGraph> = (0..8).map(circulant).collect();
        let params = SampleParams {
            num_reads: 128,
            num_sweeps: 8192,
            sweeps_per_beta: 128,
            seed: 42,
            ..Default::default()
        };
        let batches: [(&str, Vec<&IsingGraph>); 3] = [
            ("portfolio x1", vec![&portfolio]),
            ("circulant x1", vec![&circulants[0]]),
            ("circulant x8", circulants.iter().collect()),
        ];
        for (name, graphs) in batches {
            let degree = max_csr_degree(graphs[0]);
            let mut batch = encode_batch_inner(
                &dev,
                &graphs.iter().map(|&g| (g, &params)).collect::<Vec<_>>(),
                Kernel::Msa,
                1,
                None,
            )
            .unwrap();
            let chunks = batch.chunk_count();
            while batch.commit_next(|| false) {
                batch.wait_until_completed();
            }
            assert!(batch.failed_status().is_none(), "{name}");
            let max_ms = batch.max_chunk_us() as f64 / 1000.0;
            let total_ms = batch.gpu_time_us() as f64 / 1000.0;
            println!(
                "{{\"batch\":\"{name}\",\"degree\":{degree},\"chunks\":{chunks},\"max_chunk_ms\":{max_ms:.1},\"total_gpu_ms\":{total_ms:.1}}}"
            );
            assert!(max_ms < TARGET_DISPATCH_MS, "{name}: {max_ms} ms");
        }
    }

    /// Largest command buffer of milli MSA batches past one row chunk: a
    /// weighted circulant of degree 62 on MSA_MAX_NODES nodes (using `int8_t`
    /// storage when scaled coefficients fit, otherwise `int`), a unit
    /// circulant of the same shape on `msa_unit_dense`, and a Float32
    /// circulant for reference. At 128 sweeps per
    /// beta the plan is one rung per chunk, its floor, so the kernel sets the
    /// chunk time; at one sweep per beta the plan groups rungs, so
    /// [`WEIGHTED_MSA_DENSE_COST_FACTOR`] sets it. Run:
    /// `cargo test --release --lib weighted_msa_high_degree_chunks -- --ignored --nocapture`.
    #[test]
    #[ignore = "device timing; see the doc comment"]
    #[expect(clippy::print_stdout, reason = "report the measured chunk times")]
    fn weighted_msa_high_degree_chunks_stay_under_the_ceiling() {
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let n = MSA_MAX_NODES;
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| (1..=31).map(move |k| (u, (u + k) % n)))
            .collect();
        let circulant = |seed: usize, values: [f64; 3]| {
            let [plus, minus, h] = values;
            let j = (0..edges.len())
                .map(|e| {
                    if (e * 7 + seed).is_multiple_of(3) {
                        plus
                    } else {
                        minus
                    }
                })
                .collect();
            IsingGraph::new(vec![h; n], j, edges.clone())
        };
        let family = |values: [f64; 3]| -> Vec<IsingGraph> {
            (0..8).map(|seed| circulant(seed, values)).collect()
        };
        let weighted = family([1.5, -0.75, 0.25]);
        let unit = family([1.0, -1.0, 0.0]);
        let float = family([0.0011, -0.0007, 0.0003]);
        let batches: [(&str, Vec<&IsingGraph>); 5] = [
            ("weighted x1", vec![&weighted[0]]),
            ("weighted x8", weighted.iter().collect()),
            ("unit x1", vec![&unit[0]]),
            ("unit x8", unit.iter().collect()),
            ("float x8", float.iter().collect()),
        ];
        for sweeps_per_beta in [128, 1] {
            let params = SampleParams {
                num_reads: 128,
                num_sweeps: 8192,
                sweeps_per_beta,
                seed: 42,
                ..Default::default()
            };
            for (name, graphs) in &batches {
                let mut batch = encode_batch_inner(
                    &dev,
                    &graphs.iter().map(|&g| (g, &params)).collect::<Vec<_>>(),
                    Kernel::Msa,
                    1,
                    None,
                )
                .unwrap();
                assert_eq!(
                    batch.i8_storage,
                    name.starts_with("weighted"),
                    "{name}: i8 storage on weighted batches"
                );
                let chunks = batch.chunk_count();
                while batch.commit_next(|| false) {
                    batch.wait_until_completed();
                }
                assert!(batch.failed_status().is_none(), "{name}");
                let max_ms = batch.max_chunk_us() as f64 / 1000.0;
                let total_ms = batch.gpu_time_us() as f64 / 1000.0;
                println!(
                    "{{\"batch\":\"{name}\",\"sweeps_per_beta\":{sweeps_per_beta},\"chunks\":{chunks},\"max_chunk_ms\":{max_ms:.1},\"total_gpu_ms\":{total_ms:.1}}}"
                );
                assert!(max_ms < TARGET_DISPATCH_MS, "{name}: {max_ms} ms");
            }
        }
    }

    /// A circulant model for the device probes: node `i` links to the next
    /// `degree / 2` nodes, with random-sign couplings of `scale` and `2 *
    /// scale`. `seed` changes the signs, so the problems of a batch differ.
    #[cfg(feature = "measurements")]
    fn probe_circulant(n: usize, degree: usize, scale: f64, seed: usize) -> IsingGraph {
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| (1..=degree / 2).map(move |k| (u, (u + k) % n)))
            .collect();
        let j = (0..edges.len())
            .map(|e| {
                let hash = (e as u64 + 1)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(seed as u64);
                let magnitude = if hash >> 63 == 0 { scale } else { 2.0 * scale };
                if (hash >> 40) & 1 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect();
        IsingGraph::new(vec![0.0; n], j, edges)
    }

    /// The time of a one-sweep chunk of a batch of several problems, for the
    /// problems and reads terms of [`one_sweep_ms`]. Every chunk is one sweep
    /// of a one-sweep rung, so the worst chunk is the worst sweep. The
    /// `QUIP_PROBE_*` variables pick the shape: `KERNEL` (`sa`, `gibbs` or
    /// `msa`), `NODES`, `DEGREE`, `PROBLEMS`, `READS`, `SWEEPS` (default 8),
    /// and `SCALE` (default 1.0; 1.5 gives `int32` coefficients). Each run
    /// prints one JSON line. Run:
    /// `QUIP_PROBE_KERNEL=sa QUIP_PROBE_NODES=4577 QUIP_PROBE_DEGREE=20
    /// QUIP_PROBE_PROBLEMS=8 QUIP_PROBE_READS=64 cargo test --release --lib
    /// batch_sweep_probe -- --ignored --nocapture`.
    #[cfg(feature = "measurements")]
    #[test]
    #[ignore = "device timing; see the doc comment"]
    #[expect(clippy::print_stdout, reason = "report the measured chunk times")]
    fn batch_sweep_probe() {
        let var = |name: &str| std::env::var(format!("QUIP_PROBE_{name}")).ok();
        let number = |name: &str, default: Option<usize>| -> usize {
            var(name).map_or_else(
                || default.unwrap_or_else(|| panic!("QUIP_PROBE_{name} is required")),
                |text| text.parse().unwrap(),
            )
        };
        let kernel = match var("KERNEL").as_deref() {
            Some("sa") => Kernel::Sa,
            Some("gibbs") => Kernel::Gibbs,
            Some("msa") => Kernel::Msa,
            other => panic!("QUIP_PROBE_KERNEL: {other:?}"),
        };
        let n = number("NODES", None);
        let degree = number("DEGREE", None);
        let problems = number("PROBLEMS", Some(1));
        let reads = number("READS", Some(MAX_READS));
        let sweeps = number("SWEEPS", Some(8));
        let scale = var("SCALE").map_or(1.0, |text| text.parse().unwrap());
        let graphs: Vec<IsingGraph> = (0..problems)
            .map(|seed| probe_circulant(n, degree, scale, seed))
            .collect();
        let refs: Vec<&IsingGraph> = graphs.iter().collect();
        let params = SampleParams {
            num_reads: reads,
            num_sweeps: sweeps,
            sweeps_per_beta: 1,
            seed: 5,
            ..Default::default()
        };
        let plan: Vec<(i32, i32)> = (0..sweeps as i32).map(|rung| (rung, 1)).collect();
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let estimate = validate_batch_within(
            &refs,
            &params,
            kernel,
            host_device_limits(),
            I8Storage::ALL,
            None,
            DenseMode::Off,
            1,
        )
        .map_or_else(|e| format!("\"{e:?}\""), |b| format!("\"{:?}\"", b.storage));
        let mut batch = encode_batch_storage(
            &dev,
            &refs.iter().map(|&g| (g, &params)).collect::<Vec<_>>(),
            kernel,
            1,
            Some(&plan),
            true,
            Tuning::default(),
            DenseMode::Off,
        )
        .unwrap();
        batch.enable_chunk_timings();
        while batch.commit_next(|| false) {
            batch.wait_until_completed();
        }
        assert!(batch.failed_status().is_none());
        let chunk_ms: Vec<f64> = batch
            .chunk_us()
            .iter()
            .map(|&us| us as f64 / 1000.0)
            .collect();
        let worst = chunk_ms.iter().copied().fold(0.0, f64::max);
        let mean = chunk_ms.iter().sum::<f64>() / chunk_ms.len() as f64;
        println!(
            "{{\"kernel\":\"{kernel:?}\",\"nodes\":{n},\"degree\":{degree},\"problems\":{problems},\"reads\":{reads},\"scale\":{scale},\"admission\":{estimate},\"mean_ms\":{mean:.3},\"worst_ms\":{worst:.3},\"chunk_ms\":{chunk_ms:.1?}}}"
        );
    }

    #[test]
    fn msa_non_unit_graph_falls_back_to_host_scoring() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let mut graph = chain(64);
        graph.h[3] = 0.5;
        let results = sample_ising(&dev, &graph, &params(32), Kernel::Msa).unwrap();
        for r in &results {
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
            );
        }
    }

    #[test]
    fn msa_chunked_run_writes_energies_on_the_last_chunk_only() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let graph = chain(64);
        let p = params(64);
        let graphs = [&graph];
        let mut batch = encode_batch_inner(
            &dev,
            &graphs.iter().map(|&g| (g, &p)).collect::<Vec<_>>(),
            Kernel::Msa,
            1,
            Some(&[(0, 20), (20, 44)]),
        )
        .unwrap();
        while batch.commit_next(|| false) {
            batch.wait_until_completed();
        }
        assert!(batch.failed_status().is_none());
        let results = harvest_batch(&batch, &graphs).unwrap();
        for r in &results[0] {
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
            );
        }
    }

    /// Small ring: 0-1-2-3-0, unit J, ternary h (same fixture as `topology`).
    fn ring() -> IsingGraph {
        IsingGraph::new(
            vec![1.0, -1.0, 0.0, 1.0],
            vec![1.0, -1.0, 1.0, -1.0],
            vec![(0, 1), (1, 2), (2, 3), (3, 0)],
        )
    }

    fn params(num_sweeps: usize) -> SampleParams {
        SampleParams {
            num_sweeps,
            ..Default::default()
        }
    }

    fn driver_msg(err: SampleError) -> String {
        match err {
            SampleError::Driver(m) => m,
            other => panic!("expected Driver, got {other:?}"),
        }
    }

    /// Message of a capacity refusal, asserting the variant on the way — the
    /// variant is what picks the harness condition (`Capacity`, not
    /// `DeviceFault`), so a size gate degrading to `Driver` is a protocol
    /// regression: `Capacity` is a per-job reject, `DeviceFault` ends the
    /// session.
    fn too_large_msg(err: SampleError) -> String {
        match err {
            SampleError::TooLarge(m) => m,
            other => panic!("expected TooLarge, got {other:?}"),
        }
    }

    /// Node `i` reads bit `i % 8` of byte `i / 8`, least significant bit
    /// first, and a set bit is spin -1. Nodes past a short buffer read +1.
    #[test]
    fn unpack_spins_is_lsb_first_and_one_means_minus() {
        // Bits 0, 2 and 7 of a negative first byte, then bit 0 of byte 1.
        let signed = i8::from_le_bytes([0b1000_0101]);
        for (packed, nodes, want) in [
            (
                &[signed, 1][..],
                12,
                vec![-1, 1, -1, 1, 1, 1, 1, -1, -1, 1, 1, 1],
            ),
            (&[-1][..], 8, vec![-1; 8]),
            (&[0b0000_0011][..], 16, [vec![-1, -1], vec![1; 14]].concat()),
            (&[][..], 0, vec![]),
        ] {
            assert_eq!(unpack_spins(packed, nodes), want, "{packed:?} {nodes}");
        }
    }

    #[test]
    fn a_linear_schedule_is_evenly_spaced() {
        let (sched, _) = build_beta_schedule(&ring(), 5, 1, Some((1.0, 5.0)), BetaSchedule::Linear);
        assert_eq!(sched, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    /// `--solve` seeds that differ only in their high 32 bits used to give the
    /// same kernel seed, and so the same samples.
    #[test]
    fn the_kernel_seed_depends_on_every_bit_of_the_host_seed() {
        let base = 0x0000_0000_dead_beef_u64;
        assert_eq!(kernel_seed(base), kernel_seed(base), "deterministic");
        for bit in 0..64 {
            assert_ne!(
                kernel_seed(base),
                kernel_seed(base ^ (1 << bit)),
                "flipping bit {bit} must change the kernel seed"
            );
        }
    }

    #[test]
    fn beta_schedule_length_is_sweeps_over_sweeps_per_beta() {
        let (sched, sweeps_per) =
            build_beta_schedule(&ring(), 100, 10, Some((0.1, 10.0)), BetaSchedule::Geometric);
        assert_eq!(sweeps_per, 10);
        assert_eq!(sched.len(), 10);
    }

    #[test]
    fn wide_gibbs_group_is_a_device_independent_constant() {
        assert_eq!(WIDE_GIBBS_GROUP, 128);
        assert_eq!(wide_sa_group(64, 1024), 64);
        assert_eq!(wide_sa_group(256, 96), 96);
        assert_eq!(wide_sa_group(256, 40), 32);
    }

    /// A self-loop adds its coupling to every energy and changes no spin:
    /// the kernels see the model without it.
    #[test]
    fn self_loops_fold_into_the_energy_offset() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 64,
            seed: 7,
            ..Default::default()
        };
        let with_loop = |graph: &IsingGraph, j: f64| {
            let mut edges = graph.edges.to_vec();
            edges.push((0, 0));
            let mut couplings = graph.j.to_vec();
            couplings.push(j);
            IsingGraph::new(graph.h.to_vec(), couplings, edges)
        };
        // A weighted model, and a unit model whose MSA energies come from
        // the device.
        let weighted = IsingGraph::new(vec![0.5, -1.0], vec![1.0], vec![(0, 1)]);
        let unit = IsingGraph::new(vec![1.0, -1.0], vec![1.0], vec![(0, 1)]);
        for (plain, j, offset) in [(&weighted, 2.5, 2_500), (&unit, -1.0, -1_000)] {
            let looped = with_loop(plain, j);
            for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
                let want = sample_ising(&dev, plain, &params, kernel).unwrap();
                let got = sample_ising(&dev, &looped, &params, kernel).unwrap();
                assert_eq!(got.len(), want.len(), "{kernel:?}");
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g.spins, w.spins, "{kernel:?}");
                    assert_eq!(g.energy_milli, w.energy_milli + offset, "{kernel:?}");
                }
            }
        }
    }

    /// No kernel checks a self-loop it never sees, so the sampler checks the
    /// original edges and couplings before it drops them.
    #[test]
    fn invalid_self_loops_are_refused_before_they_are_dropped() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 8,
            ..Default::default()
        };
        let nan = IsingGraph::new(vec![0.0], vec![f64::NAN], vec![(0, 0)]);
        let outside = IsingGraph::new(vec![0.0], vec![1.0], vec![(1, 1)]);
        for graph in [&nan, &outside] {
            for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
                let err = sample_ising(&dev, graph, &params, kernel).unwrap_err();
                assert!(
                    matches!(err, SampleError::TooLarge(_)),
                    "{kernel:?}: {err:?}"
                );
            }
        }
    }

    /// Only a batch at scale 1, whose kernel sums energies in milli, returns
    /// device energies. A scaled batch is scored on the host.
    #[test]
    fn a_scaled_batch_never_returns_a_device_energy() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        // Whole units, not unit weights: the weighted multi-spin lane at a
        // scale of 1000 milli.
        let graph = IsingGraph::new(vec![2.0, 0.0, -1.0], vec![3.0, -2.0], vec![(0, 1), (1, 2)]);
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 32,
            seed: 5,
            ..Default::default()
        };
        let mut batch = encode_batch(&dev, &[(&graph, &params)], Kernel::Msa, 1).unwrap();
        assert_eq!(batch.wide_unit, 1000);
        assert!(!batch.device_energy);
        while batch.commit_next(|| false) {
            batch.wait_until_completed();
        }
        for read in &harvest_batch(&batch, &[&graph]).unwrap()[0] {
            let want = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
            assert_eq!(read.energy_milli, want);
        }
    }

    /// Jobs whose shared scale would leave a field past the wide bound do
    /// not form one batch.
    #[test]
    fn a_batch_of_mixed_wide_scales_is_refused() {
        let whole = IsingGraph::new(vec![0.0, 0.0], vec![300_000.0], vec![(0, 1)]);
        let milli = IsingGraph::new(vec![0.0, 0.0], vec![0.001], vec![(0, 1)]);
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 8,
            ..Default::default()
        };
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            for graph in [&whole, &milli] {
                let (_, _, rep) = validate_batch(&[graph], &params, kernel).unwrap();
                assert_eq!(rep, Representation::Wide, "{kernel:?}");
            }
            let err = validate_batch(&[&whole, &milli], &params, kernel).unwrap_err();
            assert!(matches!(err, SampleError::Driver(_)), "{kernel:?}: {err:?}");
        }
    }

    /// A model whose fields pass the milli bound runs on the integer tier in
    /// units of its gcd, and its energies are those of the original model.
    #[test]
    fn a_scaled_wide_model_returns_reference_energies() {
        let graph = IsingGraph::new(
            vec![0.0; 3],
            vec![300_000.0, -300_000.0, 300_001.0],
            vec![(0, 1), (1, 2), (0, 2)],
        );
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 64,
            seed: 11,
            ..Default::default()
        };
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let (_, _, rep) = validate_batch(&[&graph], &params, kernel).unwrap();
            assert_eq!(rep, Representation::Wide, "{kernel:?}");
        }
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let reads = sample_ising(&dev, &graph, &params, kernel).unwrap();
            assert_eq!(reads.len(), 32, "{kernel:?}");
            for read in &reads {
                let want = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
                assert_eq!(read.energy_milli, want, "{kernel:?}");
            }
            // The triangle is unfrustrated: its ground state satisfies all
            // three bonds.
            let best = reads.iter().map(|r| r.energy_milli).min().unwrap();
            assert_eq!(best, -900_001_000, "{kernel:?}");
        }
    }

    #[test]
    fn beta_schedule_runs_hot_to_cold() {
        let (sched, _) =
            build_beta_schedule(&ring(), 64, 1, Some((0.1, 10.0)), BetaSchedule::Geometric);
        assert_eq!(sched.len(), 64);
        assert!((sched[0] - 0.1).abs() < 1e-6, "starts hot: {}", sched[0]);
        let last = sched[sched.len() - 1];
        assert!((last - 10.0).abs() < 1e-4, "ends cold: {last}");
        assert!(sched.windows(2).all(|w| w[1] >= w[0]), "monotonic");
    }

    #[test]
    fn beta_schedule_floors_at_one_beta() {
        // Zero sweeps and zero sweeps-per-beta must not divide by zero or
        // produce an empty ladder the kernel would read as num_betas = 0.
        let (sched, sweeps_per) =
            build_beta_schedule(&ring(), 0, 0, Some((0.1, 10.0)), BetaSchedule::Geometric);
        assert_eq!(sweeps_per, 1);
        assert_eq!(sched.len(), 1);
    }

    #[test]
    fn validate_batch_rejects_an_empty_batch() {
        // Release builds compiled the old `debug_assert!` out and panicked on
        // `graphs[0]`.
        let err = validate_batch(&[], &params(64), Kernel::Sa).unwrap_err();
        assert!(driver_msg(err).contains("at least one graph"));
    }

    /// A sweep shape of `problems` problems of `reads` reads on 40 GPU
    /// cores, the M4 Max of the calibration.
    fn sweep_shape(
        kernel: Kernel,
        storage: Storage,
        nodes: usize,
        degree: f64,
        problems: usize,
        reads: usize,
    ) -> SweepShape {
        SweepShape {
            kernel,
            storage,
            nodes,
            degree,
            problems,
            reads,
            in_flight: 1,
            cores: 40,
        }
    }

    fn close(got: f64, want: f64) -> bool {
        (got - want).abs() <= 1e-9 * want.abs().max(1.0)
    }

    #[test]
    fn the_planner_degree_factor_is_one_up_to_degree_20() {
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            for degree in [0.0, 4.0, 18.14, 20.0] {
                assert_eq!(
                    sweep_degree_factor(kernel, degree),
                    1.0,
                    "{kernel:?} {degree}"
                );
            }
        }
        // The multi-spin planner models degree in its row chunks.
        assert_eq!(sweep_degree_factor(Kernel::Msa, 62.0), 1.0);
    }

    #[test]
    fn the_planner_degree_factor_matches_the_calibration_points() {
        let points: [(Kernel, f64, f64); 10] = [
            (Kernel::Sa, 62.0, 3.0),
            (Kernel::Sa, 200.0, 10.6),
            (Kernel::Sa, 999.0, 76.0),
            (Kernel::Sa, 1413.0, 116.0),
            (Kernel::Sa, 2499.0, 290.0),
            (Kernel::Gibbs, 62.0, 4.3),
            (Kernel::Gibbs, 200.0, 29.7),
            (Kernel::Gibbs, 999.0, 570.0),
            (Kernel::Gibbs, 1413.0, 1100.0),
            (Kernel::Gibbs, 2499.0, 2500.0),
        ];
        for (kernel, degree, factor) in points {
            let got = sweep_degree_factor(kernel, degree);
            assert!(close(got, factor), "{kernel:?} {degree}: {got}");
        }
        // Linear between points, and past the last along its last segment.
        assert!(close(sweep_degree_factor(Kernel::Sa, 131.0), 6.8));
        assert!(close(
            sweep_degree_factor(Kernel::Sa, 3585.0),
            290.0 + 174.0 / 1086.0 * 1086.0
        ));
    }

    #[test]
    fn one_sweep_estimates_match_the_calibration_points() {
        // One problem of 256 reads: 256 * n updates at the table's worst
        // ns per update, with the contention margin.
        let unit = |ns: f64, n: f64| 256.0 * n * ns * 1e-6 * SPARSE_SWEEP_MARGIN;
        let points: [(Kernel, Storage, f64, f64); 8] = [
            (Kernel::Sa, Storage::Threadgroup, 200.0, 98.4),
            (Kernel::Sa, Storage::Threadgroup, 1412.0, 884.0),
            (Kernel::Sa, Storage::Spill, 62.0, 41.29),
            (Kernel::Sa, Storage::Spill, 200.0, 145.75),
            (Kernel::Gibbs, Storage::Threadgroup, 2499.0, 392.0),
            (Kernel::Gibbs, Storage::Spill, 62.0, 3.79),
            (Kernel::Gibbs, Storage::Spill, 200.0, 14.775),
            (Kernel::Msa, Storage::Spill, 62.0, 0.948),
        ];
        for (kernel, storage, degree, ns) in points {
            let got = one_sweep_ms(&sweep_shape(kernel, storage, 1000, degree, 1, 256));
            assert!(
                close(got, unit(ns, 1000.0)),
                "{kernel:?} {storage:?} {degree}: {got}"
            );
        }
        // The dense paths keep their column rates.
        let dense =
            |kernel| one_sweep_ms(&sweep_shape(kernel, Storage::Dense, 1414, 1413.0, 1, 256));
        assert!(close(dense(Kernel::Sa), 1414.0 * 1414.0 / 5.0e6 * 1000.0));
        assert!(close(
            dense(Kernel::Gibbs),
            1414.0 * 1414.0 / 7.0e6 * 1000.0
        ));
        assert!(close(dense(Kernel::Msa), 1414.0 * 1414.0 / 6.0e7 * 1000.0));
    }

    #[test]
    fn one_sweep_grows_with_the_problems_past_the_parallel_reads() {
        let ms = |kernel, storage, n, degree, problems, reads| {
            one_sweep_ms(&sweep_shape(kernel, storage, n, degree, problems, reads))
        };
        // SA runs one 256-read problem per core side by side.
        let sa = ms(Kernel::Sa, Storage::Spill, 10_000, 62.0, 1, 256);
        assert!(sa > 0.0);
        assert!(close(
            ms(Kernel::Sa, Storage::Spill, 10_000, 62.0, 1, 64),
            sa
        ));
        assert!(close(
            ms(Kernel::Sa, Storage::Spill, 10_000, 62.0, 40, 256),
            sa
        ));
        assert!(close(
            ms(Kernel::Sa, Storage::Spill, 10_000, 62.0, 120, 256),
            3.0 * sa
        ));
        // Gibbs is saturated at one problem of 256 reads, and the problems of
        // a larger batch compete for the cache.
        let gibbs = ms(Kernel::Gibbs, Storage::Spill, 100_000, 62.0, 1, 256);
        assert!(close(
            ms(Kernel::Gibbs, Storage::Spill, 100_000, 62.0, 1, 64),
            gibbs
        ));
        assert!(close(
            ms(Kernel::Gibbs, Storage::Spill, 100_000, 62.0, 2, 256),
            4.0 * gibbs
        ));
        assert!(close(
            ms(Kernel::Gibbs, Storage::Spill, 100_000, 62.0, 10, 64),
            5.0 * gibbs
        ));
        // The multi-spin kernel runs one word per core side by side.
        let msa = ms(Kernel::Msa, Storage::Spill, 100_000, 62.0, 1, 256);
        assert!(close(
            ms(Kernel::Msa, Storage::Spill, 100_000, 62.0, 5, 256),
            msa
        ));
        assert!(close(
            ms(Kernel::Msa, Storage::Spill, 100_000, 62.0, 20, 256),
            8.0 * msa
        ));
        // The dense paths run one problem.
        let dense = ms(Kernel::Sa, Storage::Dense, 1000, 999.0, 1, 256);
        assert!(close(
            ms(Kernel::Sa, Storage::Dense, 1000, 999.0, 1, 64),
            dense
        ));
    }

    /// The largest node count whose one sweep the admission accepts, for one
    /// problem of 256 reads at a regular `degree`, or at `n - 1` when
    /// `degree` is `None` (a complete model).
    fn one_sweep_limit(kernel: Kernel, storage: Storage, degree: Option<f64>) -> usize {
        let fits = |n: usize| {
            let d = degree.unwrap_or(n as f64 - 1.0);
            check_one_sweep(&sweep_shape(kernel, storage, n, d, 1, 256)).is_ok()
        };
        let (mut lo, mut hi) = (1, 100_000_000);
        assert!(!fits(hi), "{kernel:?} {storage:?} {degree:?} has no limit");
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    /// The one-sweep limits of `docs/perf/2026-11-metal-capacity.md`, one
    /// problem of 256 reads on 40 cores. Each build admits its limit and
    /// refuses one node more as `Capacity`.
    #[test]
    fn each_build_refuses_one_node_past_its_one_sweep_limit() {
        let limits: [(Kernel, Storage, Option<f64>, usize); 12] = [
            (Kernel::Sa, Storage::Threadgroup, None, 1_476),
            (Kernel::Gibbs, Storage::Threadgroup, None, 2_915),
            (Kernel::Gibbs, Storage::Spill, Some(4.0), 5_684_919),
            (Kernel::Gibbs, Storage::Spill, Some(20.0), 978_887),
            (Kernel::Gibbs, Storage::Spill, Some(62.0), 358_494),
            (Kernel::Gibbs, Storage::Spill, Some(200.0), 91_959),
            // The 1,024-read spill measurements of `MSA_SPILL_SWEEP_NS`
            // lowered this limit from 13,724,198.
            (Kernel::Msa, Storage::Spill, Some(4.0), 11_322_463),
            (Kernel::Msa, Storage::Spill, Some(20.0), 6_932_120),
            (Kernel::Msa, Storage::Spill, Some(62.0), 1_433_223),
            // One node of dense SA passes 400 ms at 2,000,001 nodes.
            (Kernel::Sa, Storage::Dense, None, 2_000_000),
            // The dense Gibbs threadgroup array binds before the part time.
            (Kernel::Gibbs, Storage::Dense, None, GIBBS_MAX_NODES),
            // One row of dense multi-spin passes 400 ms at 24,000,001 nodes.
            (Kernel::Msa, Storage::Dense, None, 24_000_000),
        ];
        for (kernel, storage, degree, limit) in limits {
            assert_eq!(
                one_sweep_limit(kernel, storage, degree),
                limit,
                "{kernel:?} {storage:?} {degree:?}"
            );
            let at = |n: usize| {
                sweep_shape(kernel, storage, n, degree.unwrap_or(n as f64 - 1.0), 1, 256)
            };
            check_one_sweep(&at(limit)).unwrap();
            let err = check_one_sweep(&at(limit + 1)).unwrap_err();
            assert_eq!(
                err.to_sample_error(),
                quip_solver_core::SampleError::Capacity
            );
            let message = too_large_msg(err);
            if kernel == Kernel::Gibbs && storage == Storage::Dense {
                assert!(message.contains("threadgroup array"), "{message}");
            } else {
                assert!(
                    message.contains("past the 400 ms limit of one chunk"),
                    "{message}"
                );
            }
        }
        // One node of global SA stays under 400 ms at every tabulated degree,
        // so the old whole-sweep node caps no longer refuse the model.
        for degree in [4.0, 20.0, 62.0, 200.0] {
            check_one_sweep(&sweep_shape(
                Kernel::Sa,
                Storage::Spill,
                1_000_000,
                degree,
                1,
                256,
            ))
            .unwrap();
        }
        // The threadgroup tiers hold too few nodes to reach the limit at a
        // regular degree up to 200, and the multi-spin threadgroup tier at
        // any degree it admits.
        for (kernel, cap) in [(Kernel::Sa, SA_MAX_NODES), (Kernel::Gibbs, GIBBS_MAX_NODES)] {
            check_one_sweep(&sweep_shape(
                kernel,
                Storage::Threadgroup,
                cap,
                200.0,
                1,
                256,
            ))
            .unwrap();
        }
        check_one_sweep(&sweep_shape(
            Kernel::Msa,
            Storage::Threadgroup,
            MSA_MAX_NODES,
            MSA_SPARSE_MAX_DEG as f64,
            1,
            256,
        ))
        .unwrap();
    }

    /// Two batches in flight count the reads of both, so one batch of a
    /// shape past the parallel reads takes the time of twice its problems.
    #[test]
    fn one_sweep_counts_the_batches_in_flight() {
        let ms = |problems, in_flight| {
            one_sweep_ms(&SweepShape {
                in_flight,
                ..sweep_shape(Kernel::Sa, Storage::Spill, 10_000, 62.0, problems, 256)
            })
        };
        assert!(close(ms(60, 2), ms(120, 1)));
        assert!(close(ms(1, 2), ms(1, 1)));
        let gibbs = |problems, in_flight| {
            one_sweep_ms(&SweepShape {
                in_flight,
                ..sweep_shape(Kernel::Gibbs, Storage::Spill, 100_000, 62.0, problems, 256)
            })
        };
        // Two one-problem batches compete for the cache as two problems do.
        assert!(close(gibbs(1, 2), gibbs(2, 1)));
    }

    #[test]
    fn a_failed_buffer_allocation_is_a_capacity_error() {
        let err = checked_buffer(None).unwrap_err();
        assert!(matches!(err, SampleError::TooLarge(_)), "{err:?}");
        assert_eq!(
            err.to_sample_error(),
            quip_solver_core::SampleError::Capacity
        );
    }

    #[test]
    fn validate_batch_accepts_a_normal_job() {
        let g = ring();
        let (first, n, _) = validate_batch(&[&g], &params(64), Kernel::Sa).unwrap();
        assert_eq!(n, 4);
        assert_eq!(first.num_nodes(), 4);
    }

    #[test]
    fn validate_batch_refuses_a_non_representable_model_as_capacity() {
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 8,
            ..Default::default()
        };
        let graph = IsingGraph::new(vec![f64::NAN, 0.0], vec![1.0], vec![(0, 1)]);
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let err = validate_batch(&[&graph], &params, kernel).unwrap_err();
            assert!(
                matches!(err, SampleError::TooLarge(_)),
                "{kernel:?}: {err:?}"
            );
        }
    }

    #[test]
    fn validate_batch_reports_the_representation() {
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 8,
            ..Default::default()
        };
        let pm1 = IsingGraph::new(vec![1.0, -1.0], vec![-1.0], vec![(0, 1)]);
        let quarter = IsingGraph::new(vec![0.25, 0.0], vec![-0.75], vec![(0, 1)]);
        let (_, _, rep) = validate_batch(&[&pm1], &params, Kernel::Sa).unwrap();
        assert_eq!(rep, Representation::Int8);
        let (_, _, rep) = validate_batch(&[&pm1], &params, Kernel::Msa).unwrap();
        assert_eq!(rep, Representation::Binary);
        let (_, _, rep) = validate_batch(&[&quarter], &params, Kernel::Sa).unwrap();
        assert_eq!(rep, Representation::Wide);
    }

    #[test]
    fn validate_batch_runs_float32_models_on_every_kernel() {
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 8,
            ..Default::default()
        };
        let off_grid = IsingGraph::new(vec![0.3001, 0.0], vec![1.0], vec![(0, 1)]);
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let (_, _, rep) = validate_batch(&[&off_grid], &params, kernel).unwrap();
            assert_eq!(rep, Representation::Float32, "{kernel:?}");
        }
    }

    fn too_large(result: Result<(), SampleError>) -> String {
        match result {
            Err(SampleError::TooLarge(m)) => m,
            other => panic!("expected TooLarge, got {other:?}"),
        }
    }

    #[test]
    fn a_large_coupling_runs_float32_under_its_default_schedule() {
        let bond = IsingGraph::new(vec![0.0; 2], vec![1e30], vec![(0, 1)]);
        let (beta, _) = build_beta_schedule(&bond, 64, 1, None, BetaSchedule::Geometric);
        check_float_schedule(&bond, &beta).unwrap();
    }

    #[test]
    fn a_large_beta_beside_a_large_coupling_is_admitted() {
        // The kernel skips a flip when `de >= 22.18 / beta`, so `de * beta`
        // stays small wherever `exp` runs. CUDA admits these models too.
        let graph = IsingGraph::new(vec![0.0, 0.0, 1e-12], vec![1e30], vec![(0, 1)]);
        let (beta, _) = build_beta_schedule(&graph, 64, 1, None, BetaSchedule::Geometric);
        check_float_schedule(&graph, &beta).unwrap();
        let bond = IsingGraph::new(vec![0.0; 2], vec![1e30], vec![(0, 1)]);
        check_float_schedule(&bond, &[1.0, 1e9]).unwrap();
    }

    #[test]
    fn a_beta_past_the_f32_range_is_refused() {
        let graph = IsingGraph::new(vec![1.2e-38; 64], vec![], vec![]);
        let (beta, _) = build_beta_schedule(&graph, 64, 1, None, BetaSchedule::Geometric);
        let message = too_large(check_float_schedule(&graph, &beta));
        assert!(message.contains("finite f32"), "{message}");
        too_large(check_float_schedule(&graph, &[1.0, f32::NAN]));
    }

    #[test]
    fn a_beta_past_half_f32_max_is_refused() {
        let graph = IsingGraph::new(vec![1.0; 2], vec![], vec![]);
        let half = f32::MAX / 2.0;
        check_float_schedule(&graph, &[half]).unwrap();
        check_float_schedule(&graph, &[-half]).unwrap();
        let above = f32::from_bits(half.to_bits() + 1);
        for beta in [above, -above] {
            let message = too_large(check_float_schedule(&graph, &[1.0, beta]));
            assert!(message.contains("half of f32::MAX"), "{message}");
        }
    }

    #[test]
    fn a_rounded_field_past_half_f32_max_is_refused() {
        // A single bond of 1e38 has a delta of 2e38, inside f32. Two at one
        // node double past f32::MAX.
        let bond = IsingGraph::new(vec![0.0; 2], vec![1e38], vec![(0, 1)]);
        check_float_schedule(&bond, &[0.0]).unwrap();
        let chain = IsingGraph::new(vec![0.0; 3], vec![1e38; 2], vec![(0, 1), (1, 2)]);
        let message = too_large(check_float_schedule(&chain, &[0.0]));
        assert!(message.contains("delta range"), "{message}");
        // CUDA's rounding case: h just under half of f32::MAX plus three
        // couplings whose exact sum is below half, but whose bound is not.
        let half_max = f32::MAX / 2.0;
        let h = f32::from_bits(half_max.to_bits() - 2);
        let coupling = f64::from((half_max - h) * 0.3);
        let star = IsingGraph::new(
            vec![f64::from(h), 0.0, 0.0, 0.0],
            vec![coupling; 3],
            vec![(0, 1), (0, 2), (0, 3)],
        );
        too_large(check_float_schedule(&star, &[0.0]));
    }

    #[test]
    fn float_field_boundary_keeps_delta_and_fma_finite() {
        let half = f32::MAX / 2.0;
        let mut low = 0_u32;
        let mut high = half.to_bits();
        while low + 1 < high {
            let middle = low + (high - low) / 2;
            let coupling = f32::from_bits(middle);
            let graph = IsingGraph::new(vec![0.0; 2], vec![f64::from(coupling)], vec![(0, 1)]);
            if check_float_schedule(&graph, &[0.0]).is_ok() {
                low = middle;
            } else {
                high = middle;
            }
        }

        let coupling = f32::from_bits(low);
        let graph = IsingGraph::new(vec![0.0; 2], vec![f64::from(coupling)], vec![(0, 1)]);
        check_float_schedule(&graph, &[0.0]).unwrap();
        let delta = -2.0 * coupling;
        let updated = 4.0_f32.mul_add(coupling, delta);
        assert!((4.0 * coupling).is_infinite());
        assert!(delta.is_finite());
        assert!(updated.is_finite());

        let above = f32::from_bits(low + 1);
        let graph = IsingGraph::new(vec![0.0; 2], vec![f64::from(above)], vec![(0, 1)]);
        too_large(check_float_schedule(&graph, &[0.0]));
    }

    #[test]
    fn validate_batch_rejects_num_sweeps_over_the_cap() {
        let g = ring();
        let err = validate_batch(&[&g], &params(MAX_SWEEPS + 1), Kernel::Sa).unwrap_err();
        let msg = too_large_msg(err);
        assert!(msg.contains("num_sweeps"), "{msg}");
        // One sweep requested with sweeps_per_beta > MAX_SWEEPS executes
        // 1 * sweeps_per_beta sweeps on the single rung and must be refused.
        let wide_rung = SampleParams {
            num_reads: 32,
            num_sweeps: 1,
            sweeps_per_beta: MAX_SWEEPS + 1,
            ..Default::default()
        };
        assert!(
            validate_batch(&[&g], &wide_rung, Kernel::Sa).is_err(),
            "executed sweeps past MAX_SWEEPS must be refused"
        );
    }

    #[test]
    fn validate_batch_rejects_the_unbounded_coordinator_value() {
        // The reported DoS: `num_sweeps = u32::MAX` sized a ~34 GB Vec<f64>.
        let g = ring();
        let sweeps = u32::MAX as usize;
        let err = validate_batch(&[&g], &params(sweeps), Kernel::Sa).unwrap_err();
        assert!(too_large_msg(err).contains("num_sweeps"));
    }

    #[test]
    fn to_sample_error_separates_capacity_refusals_from_device_faults() {
        // A capacity refusal is permanent for this backend: the coordinator
        // must re-route, not retry here.
        assert_eq!(
            SampleError::TooLarge("n".into()).to_sample_error(),
            quip_solver_core::SampleError::Capacity
        );
        // A driver failure is a state this backend cannot recover from on its
        // own — the session must end for a supervisor restart, not reject a
        // job and keep accepting more work a wedged device can never serve.
        assert_eq!(
            SampleError::Driver("device reset".into()).to_sample_error(),
            quip_solver_core::SampleError::DeviceFault("device reset".into())
        );
    }

    #[test]
    fn sweep_cap_clears_the_gibbs_doubled_adapt_maximum() {
        // `METAL_ADAPT.max_sweeps` is 2048 and quip-solver-core doubles it for
        // Gibbs, so no legitimate adapt-driven job may be rejected. Update
        // this alongside `lib.rs` if either bound moves.
        let adapt_max_sweeps = 2048usize;
        assert!(MAX_SWEEPS >= 2 * adapt_max_sweeps);
        let g = ring();
        let sweeps = 2 * adapt_max_sweeps;
        validate_batch(&[&g], &params(sweeps), Kernel::Gibbs).unwrap();
    }

    #[test]
    fn kernel_max_nodes_matches_the_kernel_arrays() {
        // `delta_energy[4593]` in sa.metal, `shared_state[4800]` and
        // `packed_state[600]` (600*8) in gibbs.metal.
        assert_eq!(kernel_max_nodes(Kernel::Sa), 4593);
        assert_eq!(kernel_max_nodes(Kernel::Gibbs), 4800);
        assert_eq!(kernel_max_nodes(Kernel::Sa), SA_MAX_NODES);
        assert_eq!(kernel_max_nodes(Kernel::Gibbs), GIBBS_MAX_NODES);
        assert_eq!(kernel_max_nodes(Kernel::Msa), MSA_MAX_NODES);
        assert_eq!(kernel_max_nodes(Kernel::Msa), 6016);
    }

    #[test]
    fn msa_shared_spins_is_at_most_the_threadgroup_cap() {
        assert_eq!(msa_shared_spins(32 * 1024, None), MSA_MAX_NODES);
        assert_eq!(msa_shared_spins(64 * 1024, None), 6016);
        assert_eq!(msa_shared_spins(32 * 1024, Some(1_000)), 1_000);
        assert_eq!(msa_shared_spins(32 * 1024, Some(0)), 0);
        // 16 KB holds (16,384 - 128) / 4 = 4,064 words, a multiple of four.
        assert_eq!(msa_shared_spins(16 * 1024, None), 4_064);
        assert_eq!(msa_shared_spins(0, None), 0);
    }

    #[test]
    fn msa_max_degree_sends_binary_to_the_wide_unit_budget() {
        assert_eq!(msa_max_degree(Representation::Binary), MSA_UNIT_MAX_DEGREE);
        assert_eq!(msa_max_degree(Representation::Int8), MSA_UNIT_MAX_DEG);
        assert_eq!(msa_max_degree(Representation::Wide), usize::MAX);
        assert_eq!(msa_max_degree(Representation::Float32), usize::MAX);
    }

    #[test]
    fn float_msa_plans_by_row_chunks_and_colour_steps() {
        assert_eq!(msa_row_chunks(0), 1);
        assert_eq!(msa_row_chunks(MSA_UNIT_MAX_DEG), 1);
        assert_eq!(msa_row_chunks(43), 3);
        assert_eq!(msa_row_chunks(62), 4);
        // The calibration shape plans by its nodes.
        let advantage2 = [573, 572, 572, 572, 572, 572, 572, 572];
        assert!((msa_colour_step_factor(&advantage2, 1024, 4577) - 1.0).abs() < 1e-3);
        // A complete graph on 44 nodes: 44 one-node classes, 44 steps.
        let factor = msa_colour_step_factor(&[1; 44], 1024, 44);
        assert!((factor - MSA_CURVE_NODES_PER_STEP).abs() < 1e-9, "{factor}");
    }

    /// Even-degree circulant of unit couplings: node `i` links to the next
    /// `degree / 2` nodes, so every node has `degree` neighbours.
    fn unit_circulant(n: usize, degree: usize) -> IsingGraph {
        assert!(degree.is_multiple_of(2) && degree < n);
        let half = degree / 2;
        let mut edges = Vec::with_capacity(n * half);
        let mut couplings = Vec::with_capacity(n * half);
        for i in 0..n {
            for d in 1..=half {
                edges.push((i, (i + d) % n));
                let sign = if (i + d).is_multiple_of(2) { 1.0 } else { -1.0 };
                couplings.push(sign);
            }
        }
        let fields = (0..n).map(|i| [-1.0, 0.0, 1.0][i % 3]).collect();
        IsingGraph::new(fields, couplings, edges)
    }

    fn msa_pipeline_name(
        dev: &crate::metal_device::MetalDevice,
        pipeline: &metal::ComputePipelineState,
    ) -> &'static str {
        use metal::foreign_types::ForeignType;
        PipelineId::ALL
            .into_iter()
            .find(|&id| {
                dev.compiled(id)
                    .is_some_and(|compiled| compiled.as_ptr() == pipeline.as_ptr())
            })
            .map_or("unknown", PipelineId::name)
    }

    fn encode_msa(
        dev: &crate::metal_device::MetalDevice,
        graph: &IsingGraph,
        params: &SampleParams,
        tuning: Tuning,
    ) -> Result<EncodedBatch, SampleError> {
        encode_batch_storage(
            dev,
            &[(graph, params)],
            Kernel::Msa,
            1,
            None,
            true,
            tuning,
            DenseMode::Auto,
        )
    }

    /// A capped unit model spills, and the spill build returns the reads of
    /// the threadgroup build.
    #[test]
    fn unit_spill_matches_unit_threadgroup() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let graph = unit_circulant(512, 20);
        let p = SampleParams {
            num_reads: 64,
            num_sweeps: 64,
            sweeps_per_beta: 4,
            seed: 7,
            ..SampleParams::default()
        };
        let plain_tuning = Tuning {
            planning_rate: Some(1e18),
            ..Tuning::default()
        };
        let spill_tuning = Tuning {
            shared_spins_cap: Some(128),
            planning_rate: Some(1e18),
            ..Tuning::default()
        };
        let plain = encode_msa(&dev, &graph, &p, plain_tuning).unwrap();
        let spilled = encode_msa(&dev, &graph, &p, spill_tuning).unwrap();
        assert_eq!(msa_pipeline_name(&dev, &plain.pipeline), "msa");
        assert_eq!(msa_pipeline_name(&dev, &spilled.pipeline), "msa_unit_spill");
        assert_eq!(plain.storage, crate::capacity::Storage::Threadgroup);
        assert_eq!(spilled.storage, crate::capacity::Storage::Spill);
        let run = |tuning| sample_ising_tuned(&dev, &graph, &p, Kernel::Msa, tuning).unwrap();
        assert_eq!(run(spill_tuning).reads, run(plain_tuning).reads);
    }

    /// Degree 40 stays on the unit kernel. Its bit-sliced Bernoulli draws are
    /// not the weighted table draw, so the mean energy over 256 reads is
    /// compared with the Metropolis reference, not the spins.
    #[test]
    fn unit_dense_rows_agree_with_metropolis() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let graph = unit_circulant(48, 40);
        let p = SampleParams {
            num_reads: 256,
            num_sweeps: 256,
            sweeps_per_beta: 8,
            seed: 1,
            ..SampleParams::default()
        };
        let tuning = Tuning {
            force_sparse: true,
            planning_rate: Some(1e18),
            ..Tuning::default()
        };
        let batch = encode_msa(&dev, &graph, &p, tuning).unwrap();
        assert_eq!(msa_pipeline_name(&dev, &batch.pipeline), "msa_unit_dense");
        assert!(batch.device_energy);
        let (_, _, rep) = validate_batch(&[&graph], &p, Kernel::Msa).unwrap();
        assert_eq!(rep, Representation::Binary);
        let run = sample_ising_tuned(&dev, &graph, &p, Kernel::Msa, tuning).unwrap();
        assert_eq!(run.reads.len(), 256);
        let gpu: i64 = run.reads.iter().map(|read| read.energy_milli).sum();
        let reference = crate::wide_reference::reference_msa(&graph, &p, batch.threads_per_group);
        let host: i64 = reference
            .iter()
            .map(|spins| energy_milli(spins, &graph.h, &graph.j, &graph.edges))
            .sum();
        let gpu = gpu as f64 / 256.0;
        let host = host as f64 / 256.0;
        let scale = host.abs().max(1.0);
        assert!(
            (gpu - host).abs() / scale < 0.02,
            "gpu mean {gpu}, metropolis mean {host}"
        );
    }

    /// Wall time of the 27,545-node degree-20 slice on the unit spill build.
    /// The comparison with the weighted spill build is recorded in the commit.
    #[test]
    #[ignore = "measures the 27545-node unit slice; run with --ignored --release"]
    #[expect(clippy::print_stderr, reason = "records the slice wall time")]
    fn unit_27545_node_slice_runs_bit_sliced() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let graph = unit_circulant(27_545, 20);
        let p = SampleParams {
            num_reads: 256,
            num_sweeps: 2_048,
            sweeps_per_beta: 32,
            seed: 1,
            ..SampleParams::default()
        };
        let tuning = Tuning::default();
        let batch = encode_msa(&dev, &graph, &p, tuning).unwrap();
        let name = msa_pipeline_name(&dev, &batch.pipeline);
        let start = std::time::Instant::now();
        let run = sample_ising_tuned(&dev, &graph, &p, Kernel::Msa, tuning).unwrap();
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "unit_27545 pipeline={name} storage={:?} wall_ms={wall_ms:.1} gpu_us={} chunks={}",
            run.storage,
            run.gpu_time_us,
            run.plan.len()
        );
        assert_eq!(name, "msa_unit_spill");
        assert_eq!(run.storage, crate::capacity::Storage::Spill);
    }

    /// A circulant weighted model of `n` nodes and even `degree` with
    /// couplings in `-19..=19` whole units and fields in `-5..=5` whole units.
    fn weighted_unit_circulant(n: usize, degree: usize) -> IsingGraph {
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| (1..=degree / 2).map(move |k| (u, (u + k) % n)))
            .collect();
        let j = (0..edges.len())
            .map(|e| {
                let v = ((e * 17 + 3) % 39) as i32 - 19;
                f64::from(if v == 0 { 1 } else { v })
            })
            .collect();
        let h = (0..n)
            .map(|i| f64::from(((i * 7) % 11) as i32 - 5))
            .collect();
        IsingGraph::new(h, j, edges)
    }

    /// A degree-40 weighted model with couplings in `-19..=19` units runs on
    /// `msa_weighted_i8_dense_f32`. Its largest flip cost is far below 2^24
    /// steps, so the lane is float. Its reads equal those of the `int` dense build.
    #[test]
    fn dense_rows_weighted_i8_matches_int() {
        let graph = weighted_unit_circulant(48, 40);
        assert_eq!(max_csr_degree(&graph), 40);
        assert_eq!(classify_msa(&graph), Ok(Representation::Wide));
        assert_eq!(batch_wide_i8_scale(&[&graph]), Some(1_000));
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let p = SampleParams {
            num_reads: 64,
            num_sweeps: 64,
            sweeps_per_beta: 4,
            seed: 7,
            ..Default::default()
        };
        let sparse = Tuning {
            force_sparse: true,
            ..Tuning::default()
        };
        let narrow = encode_batch_storage(
            &dev,
            &[(&graph, &p)],
            Kernel::Msa,
            1,
            None,
            true,
            sparse,
            DenseMode::Auto,
        )
        .unwrap();
        let plain = encode_batch_storage(
            &dev,
            &[(&graph, &p)],
            Kernel::Msa,
            1,
            None,
            false,
            sparse,
            DenseMode::Auto,
        )
        .unwrap();
        assert_eq!(
            msa_pipeline_name(&dev, &narrow.pipeline),
            "msa_weighted_i8_dense_f32"
        );
        assert_eq!(
            msa_pipeline_name(&dev, &plain.pipeline),
            "msa_weighted_dense_f32"
        );
        assert!(narrow.i8_storage);
        assert!(!plain.i8_storage);
        assert_eq!(narrow.storage, crate::capacity::Storage::Threadgroup);
        assert_eq!(plain.storage, crate::capacity::Storage::Threadgroup);

        let a = run_planned(&dev, &graph, &p, Kernel::Msa, None, true, sparse)
            .unwrap()
            .reads;
        let b = run_planned(&dev, &graph, &p, Kernel::Msa, None, false, sparse)
            .unwrap()
            .reads;
        assert_eq!(a, b);
    }

    /// Setting `Tuning::msa_float_lane` routes an integer (milli) model to
    /// the Float32 MSA pipeline (`msa_float`, or `msa_float_spill` when
    /// spilled) instead of the integer lane.
    #[test]
    fn msa_float_lane_routes_integer_model_to_float_pipeline() {
        let graph = scaled_i8_model();
        assert_eq!(classify_msa(&graph), Ok(Representation::Wide));
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let p = SampleParams {
            num_reads: 64,
            num_sweeps: 64,
            sweeps_per_beta: 4,
            seed: 7,
            ..Default::default()
        };
        let integer_lane = Tuning {
            msa_weighted_lane: Some(MsaLane::I32),
            ..Tuning::default()
        };
        let integer_batch = encode_msa(&dev, &graph, &p, integer_lane).unwrap();
        assert_eq!(
            msa_pipeline_name(&dev, &integer_batch.pipeline),
            "msa_weighted_i8"
        );
        assert!(integer_batch.i8_storage);
        assert!(integer_batch.wide_accept.is_some());

        let float_tuning = Tuning {
            msa_float_lane: true,
            ..Tuning::default()
        };
        let float_batch = encode_msa(&dev, &graph, &p, float_tuning).unwrap();
        assert_eq!(msa_pipeline_name(&dev, &float_batch.pipeline), "msa_float");
        assert!(!float_batch.i8_storage);
        assert!(float_batch.wide_accept.is_none());

        let spill_float = Tuning {
            msa_float_lane: true,
            shared_spins_cap: Some(16),
            ..Tuning::default()
        };
        let spill_batch = encode_msa(&dev, &graph, &p, spill_float).unwrap();
        assert_eq!(
            msa_pipeline_name(&dev, &spill_batch.pipeline),
            "msa_float_spill"
        );
        assert!(!spill_batch.i8_storage);
        assert!(spill_batch.wide_accept.is_none());

        let run = sample_ising_tuned(&dev, &graph, &p, Kernel::Msa, float_tuning).unwrap();
        assert_eq!(run.reads.len(), 64);
        for r in &run.reads {
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
            );
        }
    }

    /// K_40 has degree 39, two row chunks. Integer fields are exact in any
    /// order, and every carry-over resumes from the persistent buffers, so a
    /// split plan returns the reads of one whole chunk. The weighted model
    /// fits `int8_t` storage and matches plain `int` storage bit-for-bit; the
    /// unit model stays on the unit dense build without a scale.
    #[test]
    fn the_weighted_lane_resumes_rows_past_one_chunk_without_changing_reads() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let n = 40;
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| ((u + 1)..n).map(move |v| (u, v)))
            .collect();
        let weighted = IsingGraph::new(
            (0..n)
                .map(|i| f64::from((i % 3) as i32 - 1) * 0.5)
                .collect(),
            edges
                .iter()
                .map(|&(u, v)| f64::from(((u * 7 + v * 3) % 5) as i32 - 2) * 0.75)
                .collect(),
            edges.clone(),
        );
        let unit = IsingGraph::new(
            vec![0.0; n],
            edges
                .iter()
                .map(|&(u, v)| if (u + v) % 2 == 0 { 1.0 } else { -1.0 })
                .collect(),
            edges,
        );
        let p = SampleParams {
            num_reads: 64,
            num_sweeps: 256,
            seed: 7,
            ..Default::default()
        };
        // The CSR rows past one chunk are the subject, so the batch stays
        // off the dense-matrix tier, which holds this complete model in less
        // memory.
        let sparse = Tuning {
            force_sparse: true,
            ..Tuning::default()
        };
        let whole = [(0, 256)];
        let split = [(0, 100), (100, 156)];
        for (graph, want) in [
            (&weighted, Representation::Wide),
            (&unit, Representation::Binary),
        ] {
            let (_, _, rep) = validate_batch(&[graph], &p, Kernel::Msa).unwrap();
            assert_eq!(rep, want);
            assert!(batch_wide_i8_scale(&[graph]).is_some());
            let batch = encode_batch_storage(
                &dev,
                &[(graph, &p)],
                Kernel::Msa,
                1,
                None,
                true,
                sparse,
                DenseMode::Auto,
            )
            .unwrap();
            assert_eq!(
                batch.i8_storage,
                want == Representation::Wide,
                "a wide batch of CSR rows past one chunk takes int8 storage when it fits"
            );
            let mut storages = Vec::new();
            for wide_i8 in [true, false] {
                let run = |plan: &[(i32, i32)]| {
                    run_planned(&dev, graph, &p, Kernel::Msa, Some(plan), wide_i8, sparse)
                        .unwrap()
                        .reads
                };
                let (a, b) = (run(&whole), run(&split));
                assert_eq!(a, b, "wide_i8 {wide_i8}");
                for r in &a {
                    assert_eq!(
                        r.energy_milli,
                        energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
                    );
                }
                storages.push(a);
            }
            assert_eq!(storages[0], storages[1], "i8 and int storage match");
        }
    }

    #[test]
    fn max_csr_degree_follows_the_topology_builder_rules() {
        // An out-of-range endpoint skips the edge, and a self-loop, which
        // the batch path drops before the builder sees it, adds nothing.
        let g = IsingGraph::new(
            vec![0.0; 3],
            vec![1.0, 1.0, 1.0, 1.0],
            vec![(0, 1), (1, 1), (1, 2), (2, 9)],
        );
        assert_eq!(max_csr_degree(&g), 2);
        let g = crate::representation::without_self_loops(&g).unwrap();
        let t = SelfFeedingTopology::build(&g);
        let builder_max = t
            .row_ptr
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap();
        assert_eq!(max_csr_degree(&g), builder_max);
    }

    #[test]
    fn msa_node_cap_fits_apple_threadgroup_memory() {
        assert_eq!(kernel_max_nodes(Kernel::Msa), MSA_MAX_NODES);
        const {
            assert!(MSA_MAX_NODES * 4 + MSA_STATIC_TG_BYTES <= APPLE_TG_MEMORY_BYTES);
            // Larger than either existing cap: the kernel holds 4 bytes per spin
            // where SA holds a delta-energy byte plus a packed bit per spin per
            // thread.
            assert!(MSA_MAX_NODES > SA_MAX_NODES);
            assert!(MSA_MAX_NODES > GIBBS_MAX_NODES);
        }
    }

    /// A read count rounds up to whole simdgroups, which are whole multi-spin
    /// words, and never past the job cap. Zero asks for one simdgroup.
    #[test]
    fn simd_rounded_reads_are_whole_msa_words() {
        let cap = MSA_JOB_MAX_READS;
        for (reads, want) in [
            (0, 32),
            (1, 32),
            (16, 32),
            (31, 32),
            (32, 32),
            (33, 64),
            (64, 64),
            (100, 128),
            (255, 256),
            (MAX_READS, MAX_READS),
            (1000, 1024),
            (cap - 1, cap),
            (cap, cap),
            (cap + 1, cap),
            (usize::MAX, cap),
        ] {
            let rounded = simd_rounded_reads(reads);
            assert_eq!(rounded, want, "reads {reads}");
            assert_eq!(rounded % MSA_LANES, 0, "reads {reads} rounded to {rounded}");
            assert!(
                (1..=cap / MSA_LANES).contains(&(rounded / MSA_LANES)),
                "reads {reads} rounded to {rounded}"
            );
        }
    }

    /// Ferromagnetic chain of `n` spins with ternary fields, so every degree
    /// (1 at the ends, 2 inside) and every field value gets exercised.
    fn chain(n: usize) -> IsingGraph {
        let h = (0..n).map(|i| [-1.0, 0.0, 1.0][i % 3]).collect();
        let edges: Vec<(usize, usize)> = (0..n - 1).map(|i| (i, i + 1)).collect();
        let j = vec![-1.0; edges.len()];
        IsingGraph::new(h, j, edges)
    }

    /// 48 nodes on a ring with chords. Every coefficient is a multiple of 250
    /// milli with quotients up to 100, so the model is wide (not the int8
    /// tier) and `int8_t` storage takes it at scale 250.
    fn scaled_i8_model() -> IsingGraph {
        let n = 48;
        let mut edges: Vec<(usize, usize)> = (0..n).map(|v| (v, (v + 1) % n)).collect();
        edges.extend((0..n).map(|v| (v, (v + 7) % n)).filter(|&(u, v)| u < v));
        let j = (0..edges.len())
            .map(|k| f64::from(((k * 37) % 201) as i32 - 100) * 0.25)
            .collect();
        let h = (0..n)
            .map(|i| f64::from(((i * 11) % 9) as i32 - 4) * 0.25)
            .collect();
        let mut graph = IsingGraph::new(h, j, edges);
        graph.j[0] = 25.0; // 100 units of 250 milli
        graph.j[1] = -0.25;
        graph
    }

    #[test]
    fn a_scaled_i8_model_matches_the_wide_path() {
        let graph = scaled_i8_model();
        assert_eq!(classify(&graph), Ok(Representation::Wide));
        assert_eq!(
            batch_i8_scale(&[&graph], Representation::Wide, true),
            Some(250)
        );
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let p = SampleParams {
            num_reads: 64,
            num_sweeps: 256,
            seed: 7,
            ..Default::default()
        };
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            // The i8 side takes the i8 pipeline; the forced side does not.
            let narrow = encode_batch_storage(
                &dev,
                &[(&graph, &p)],
                kernel,
                1,
                None,
                true,
                Tuning::default(),
                DenseMode::Auto,
            )
            .unwrap();
            let plain = encode_batch_storage(
                &dev,
                &[(&graph, &p)],
                kernel,
                1,
                None,
                false,
                Tuning::default(),
                DenseMode::Auto,
            )
            .unwrap();
            assert!(narrow.i8_storage, "{kernel:?}");
            assert_eq!(narrow.wide_unit, 250, "{kernel:?}");
            assert!(!plain.i8_storage, "{kernel:?}");
            let plan = [(0, 100), (100, 156)];
            for plan in [None, Some(&plan[..])] {
                let i8_reads = sample_planned(&dev, &graph, &p, kernel, plan, true).unwrap();
                let wide_reads = sample_planned(&dev, &graph, &p, kernel, plan, false).unwrap();
                assert_eq!(i8_reads, wide_reads, "{kernel:?} plan {plan:?}");
            }
        }
    }

    #[test]
    fn a_multi_graph_scaled_i8_batch_matches_a_wide_batch() {
        let first = scaled_i8_model();
        let mut second = first.clone();
        second.h[0] = -0.5;
        second.j[2] = 0.75;
        let graphs = [&first, &second];
        assert_eq!(
            batch_i8_scale(&graphs, Representation::Wide, true),
            Some(250)
        );
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 32,
            seed: 7,
            ..Default::default()
        };
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let run = |wide_i8| {
                let mut batch = encode_batch_storage(
                    &dev,
                    &graphs.iter().map(|&g| (g, &params)).collect::<Vec<_>>(),
                    kernel,
                    1,
                    None,
                    wide_i8,
                    Tuning::default(),
                    DenseMode::Auto,
                )
                .unwrap();
                assert_eq!(batch.i8_storage, wide_i8, "{kernel:?}");
                assert_eq!(batch.wide_unit, 250, "{kernel:?}");
                while batch.commit_next(|| false) {
                    batch.wait_until_completed();
                }
                assert!(batch.failed_status().is_none(), "{kernel:?}");
                harvest_batch(&batch, &graphs).unwrap()
            };
            assert_eq!(run(true), run(false), "{kernel:?}");
        }
    }

    #[test]
    fn topology_cache_hits_on_the_same_edges_and_misses_on_new_ones() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let a = chain(50);
        let mut a2 = chain(50);
        a2.j[0] = -a2.j[0]; // same topology, different couplings
        let b = ring();
        let first = dev.topology_cache.get_or_build(&dev, &a, false).unwrap();
        let again = dev.topology_cache.get_or_build(&dev, &a2, false).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        // Same node count, one edge moved: the cache must rebuild.
        let mut moved = chain(50);
        let mut edges = moved.edges.to_vec();
        edges[0] = (0, 2);
        moved.edges = edges.into();
        let rewired = dev
            .topology_cache
            .get_or_build(&dev, &moved, false)
            .unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first, &rewired));
        let other = dev.topology_cache.get_or_build(&dev, &b, false).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first, &other));
        assert_eq!(other.n, b.num_nodes());
        let colored = dev.topology_cache.get_or_build(&dev, &b, true).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&other, &colored));
    }

    #[test]
    fn buffer_pool_reuses_a_returned_buffer_of_fitting_size() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let pool = BufferPool::default();
        let a = pool.take(&dev.device, 4096).unwrap();
        let ptr = a.contents();
        pool.give(a);
        let b = pool.take(&dev.device, 3000).unwrap();
        assert_eq!(b.contents(), ptr);
        let c = pool.take(&dev.device, 100_000).unwrap();
        assert!(c.length() >= 100_000);
    }

    #[test]
    fn consecutive_batches_on_one_topology_give_consensus_energies() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        for graph in [chain(80), chain(80), ring(), chain(80)] {
            let results = sample_ising(&dev, &graph, &params(32), Kernel::Msa).unwrap();
            for r in &results {
                assert_eq!(
                    r.energy_milli,
                    energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
                );
            }
        }
    }

    #[test]
    fn preparing_a_batch_does_not_submit_its_chunks() {
        let device = crate::metal_device::MetalDevice::open(0).unwrap();
        let graph = chain(32);
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 4,
            sweeps_per_beta: 1,
            schedule: quip_solver_core::BetaSchedule::Geometric,
            beta_range: Some((0.1, 1.0)),
            seed: 7,
            ..Default::default()
        };
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let batch = encode_batch_inner(
                &device,
                &[(&graph, &params)],
                kernel,
                1,
                Some(&[(0, 1), (1, 1), (2, 1), (3, 1)]),
            )
            .unwrap();
            batch.wait_until_completed();
            assert_eq!(
                batch.committed_chunks(),
                0,
                "{kernel:?} submitted work before a cancellation checkpoint"
            );
        }
    }

    #[test]
    fn cancellation_stops_after_one_committed_chunk_for_every_kernel() {
        let device = crate::metal_device::MetalDevice::open(0).unwrap();
        let graph = chain(32);
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 128,
            sweeps_per_beta: 1,
            schedule: quip_solver_core::BetaSchedule::Geometric,
            beta_range: Some((0.1, 1.0)),
            seed: 7,
            ..Default::default()
        };
        let plan: Vec<_> = (0..128).map(|start| (start, 1)).collect();
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            let mut batch =
                encode_batch_inner(&device, &[(&graph, &params)], kernel, 2, Some(&plan)).unwrap();
            let cancel = quip_solver_core::CancelToken::default();
            assert!(batch.commit_next(|| cancel.is_cancelled(Some(1))));
            cancel.cancel_through(1);
            batch.wait_until_completed();
            assert!(!batch.commit_next(|| cancel.is_cancelled(Some(1))));
            assert_eq!(
                batch.committed_chunks(),
                1,
                "{kernel:?} ran cancelled chunks"
            );
            assert!(batch.failed_status().is_none());
        }
    }

    /// Review Focus 3: cancelling after part 3 of 8 returns no energies and the
    /// sample buffer is untouched.
    #[test]
    fn cancel_between_parts_returns_no_energies() {
        let device = crate::metal_device::MetalDevice::open(0).unwrap();
        let n = 8;
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| ((u + 1)..n).map(move |v| (u, v)))
            .collect();
        let graph = IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges);
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 1,
            sweeps_per_beta: 1,
            seed: 11,
            ..SampleParams::default()
        };
        let tuning = Tuning {
            force_dense: true,
            planning_rate: Some(1.0),
            ..Tuning::default()
        };
        let mut batch = encode_batch_storage(
            &device,
            &[(&graph, &params)],
            Kernel::Msa,
            1,
            None,
            true,
            tuning,
            DenseMode::Forced,
        )
        .unwrap();
        assert_eq!(batch.plan.len(), 8, "one colour class per part");
        for (i, chunk) in batch.plan.to_vec().iter().enumerate() {
            assert_eq!(chunk.beta_count, 1);
            assert_eq!(chunk.sweep_count, 1);
            assert_eq!(chunk.part_start, i as i32);
            assert_eq!(chunk.part_count, 1);
        }
        let sample_bytes = batch.num_reads * batch.packed_size;
        // SAFETY: `d_samples` is a shared buffer of `sample_bytes` bytes. The
        // fill runs before any command buffer, so the GPU is not reading it.
        unsafe {
            std::ptr::write_bytes(batch.d_samples.contents(), 0x5A, sample_bytes);
        }
        for _ in 0..3 {
            assert!(batch.commit_next(|| false));
            batch.wait_until_completed();
        }
        assert!(!batch.commit_next(|| true));
        assert_eq!(batch.committed_chunks(), 3);
        let err = harvest_if_complete(&batch, &[&graph]).unwrap_err();
        assert!(
            driver_msg(err).contains("cancelled before the last part"),
            "partial energies must not come back"
        );
        batch.wait_until_completed();
        // SAFETY: every committed command buffer has completed, so the GPU
        // is done with `d_samples`.
        let unchanged = unsafe {
            std::slice::from_raw_parts(batch.d_samples.contents().cast::<u8>(), sample_bytes)
                .iter()
                .all(|&byte| byte == 0x5A)
        };
        assert!(unchanged, "a part wrote final samples before the last part");
    }

    #[test]
    fn cancellation_during_encoding_prevents_commit() {
        let device = crate::metal_device::MetalDevice::open(0).unwrap();
        let graph = chain(32);
        let params = SampleParams {
            num_reads: 32,
            num_sweeps: 4,
            sweeps_per_beta: 1,
            schedule: quip_solver_core::BetaSchedule::Geometric,
            beta_range: Some((0.1, 1.0)),
            seed: 7,
            ..Default::default()
        };
        let mut batch = encode_batch(&device, &[(&graph, &params)], Kernel::Msa, 2).unwrap();
        let mut checks = 0;
        assert!(!batch.commit_next(|| {
            checks += 1;
            checks > 1
        }));
        assert_eq!(batch.committed_chunks(), 0);
    }

    /// The chunk plan of one problem of [`MAX_READS`] reads of a complete
    /// `n`-node dense model at the production planning rate, as
    /// `encode_batch_storage` builds it, with `parts` colour classes.
    fn dense_plan(kernel: Kernel, n: usize, parts: usize) -> (Vec<Chunk>, BatchDims) {
        let groups = 1;
        let (num_threads, cost, rate) = match kernel {
            Kernel::Msa => (groups, n as f64, msa_matrix_rate(groups, 1)),
            Kernel::Gibbs => (MAX_READS, n as f64 / MAX_READS as f64, gibbs_matrix_rate(1)),
            Kernel::Sa => unreachable!("dense SA parts are node blocks"),
        };
        let dims = BatchDims {
            n,
            num_betas: 10,
            sweeps_per: 100,
            num_threads,
            num_problems: 1,
            num_reads: MAX_READS,
            packed_size: 0,
        };
        let part_nodes = if parts > 1 {
            node_block_sizes(n, parts)
        } else {
            Vec::new()
        };
        let plan = chunk_plan(
            kernel,
            &dims,
            groups,
            1,
            cost,
            true,
            Some(rate),
            &part_nodes,
        );
        (plan, dims)
    }

    /// A moderate complete dense model whose sweep fits the dispatch budget
    /// at the production planning rate keeps the plan it had before sweeps
    /// had parts: every chunk covers whole sweeps of every colour class. A
    /// larger model up to the old whole-sweep cap, whose sweep passes the
    /// budget, plans two or three chunks a sweep, not one chunk per class.
    #[test]
    fn chunk_plan_keeps_moderate_dense_sweeps_whole() {
        let cases: [(Kernel, usize, &[usize]); 2] = [
            (Kernel::Msa, 3_000, &[4_000, 4_898]),
            (Kernel::Gibbs, 1_000, &[1_400, 1_673]),
        ];
        for (kernel, moderate, larger) in cases {
            let (plan, _) = dense_plan(kernel, moderate, moderate);
            let (before, _) = dense_plan(kernel, moderate, 1);
            let parts = i32::try_from(moderate).unwrap();
            assert_eq!(plan.len(), before.len(), "{kernel:?}");
            for (chunk, old) in plan.iter().zip(&before) {
                assert_eq!(
                    *chunk,
                    Chunk {
                        part_count: parts,
                        ..*old
                    },
                    "{kernel:?}"
                );
            }

            for &n in larger {
                let (plan, dims) = dense_plan(kernel, n, n);
                let sweeps = usize::try_from(dims.num_betas).unwrap() * dims.sweeps_per;
                assert!(
                    (2 * sweeps..=3 * sweeps).contains(&plan.len()),
                    "{kernel:?} {n}: {} chunks for {sweeps} sweeps",
                    plan.len()
                );
                // The first chunk of a sweep takes every class that fits;
                // only the last may hold the remainder.
                let third = i32::try_from(n / 3).unwrap();
                assert!(
                    plan.iter()
                        .filter(|chunk| chunk.part_start == 0)
                        .all(|chunk| chunk.part_count >= third),
                    "{kernel:?} {n}"
                );
            }
        }
    }

    #[test]
    fn forced_dense_admission_charges_f32_without_accept_table() {
        // Wide graph (J = 3.0, h0 = 0.001 => gcd = 1, Int32) with 128 reads
        // and 64 rungs so I32's acceptance buffer (524,288 B + 64 * 16 B)
        // dominates the difference between F32 and I32 dense footprints.
        let n = 64_usize;
        let mut h = vec![0.0; n];
        h[0] = 0.001;
        let edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
        let graph = IsingGraph::new(h, vec![3.0; edges.len()], edges);
        let params = SampleParams {
            num_reads: 128,
            num_sweeps: 64,
            sweeps_per_beta: 1,
            seed: 7,
            ..SampleParams::default()
        };
        let big = DeviceLimits {
            memory_bytes: 1 << 34,
            max_buffer_bytes: 1 << 32,
        };
        let f32_valid = validate_batch_inner(
            &[&graph],
            &params,
            Kernel::Msa,
            &big,
            I8Storage::batch_path(Kernel::Msa, n),
            None,
            DenseMode::Forced,
            1,
            false,
            Some(MsaLane::F32),
        )
        .expect("F32 forced dense should fit big limits");
        let i32_valid = validate_batch_inner(
            &[&graph],
            &params,
            Kernel::Msa,
            &big,
            I8Storage::batch_path(Kernel::Msa, n),
            None,
            DenseMode::Forced,
            1,
            false,
            Some(MsaLane::I32),
        )
        .expect("I32 forced dense should fit big limits");
        let in_flight = crate::capacity::instances(Kernel::Msa, params.num_reads);
        let batches = crate::capacity::batches_in_flight(Kernel::Msa);
        let f32_bytes = f32_valid.footprint.total(in_flight, batches);
        let i32_bytes = i32_valid.footprint.total(in_flight, batches);
        assert!(
            i32_bytes >= f32_bytes + 524_288 * batches + in_flight * 64 * 16,
            "I32 ({i32_bytes} B) should exceed F32 ({f32_bytes} B) by accept table + rungs"
        );
        // Set usable_bytes() = 4/5 * memory_bytes strictly between f32_bytes
        // and i32_bytes.
        let tight = DeviceLimits {
            memory_bytes: (f32_bytes + 4_096).div_ceil(4) * 5,
            max_buffer_bytes: i32_bytes,
        };
        assert!(tight.usable_bytes() >= f32_bytes);
        assert!(tight.usable_bytes() < i32_bytes);

        let admitted = validate_batch_inner(
            &[&graph],
            &params,
            Kernel::Msa,
            &tight,
            I8Storage::batch_path(Kernel::Msa, n),
            None,
            DenseMode::Forced,
            1,
            false,
            Some(MsaLane::F32),
        )
        .expect("forced dense F32 must be admitted when usable_bytes >= f32_bytes");
        assert_eq!(admitted.storage, Storage::Dense);
        assert_eq!(admitted.weighted_lane, MsaLane::F32);

        let rejected = validate_batch_inner(
            &[&graph],
            &params,
            Kernel::Msa,
            &tight,
            I8Storage::batch_path(Kernel::Msa, n),
            None,
            DenseMode::Forced,
            1,
            false,
            Some(MsaLane::I32),
        );
        assert!(
            matches!(rejected, Err(SampleError::TooLarge(_))),
            "forced dense I32 must be rejected under F32-only budget, got {rejected:?}"
        );
    }

    #[test]
    fn repeated_coupler_k64_falls_back_auto_and_fails_forced_dense() {
        let n = 64;
        let mut edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| ((u + 1)..n).map(move |v| (u, v)))
            .collect();
        edges.push((0, 1));
        let graph = IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges);
        let params = SampleParams {
            num_reads: 128,
            num_sweeps: 64,
            sweeps_per_beta: 4,
            seed: 7,
            ..SampleParams::default()
        };
        let big = DeviceLimits {
            memory_bytes: 1 << 34,
            max_buffer_bytes: 1 << 32,
        };
        let auto = validate_batch_within(
            &[&graph],
            &params,
            Kernel::Msa,
            &big,
            I8Storage::batch_path(Kernel::Msa, n),
            None,
            DenseMode::Auto,
            1,
        )
        .expect("automatic routing should fall back to sparse CSR for K_64 + duplicate edge");
        assert_eq!(auto.storage, Storage::Threadgroup);
        assert!(auto.unit_wide);

        let forced = validate_batch_within(
            &[&graph],
            &params,
            Kernel::Msa,
            &big,
            I8Storage::batch_path(Kernel::Msa, n),
            None,
            DenseMode::Forced,
            1,
        );
        assert!(
            matches!(forced, Err(SampleError::TooLarge(_))),
            "DenseMode::Forced must reject repeated-coupler K_64 with TooLarge, got {forced:?}"
        );
    }

    #[test]
    fn auto_routing_retries_dense_when_sparse_sweep_exceeds_chunk_limit() {
        // Reviewer counterexample: simple weighted circulant with N = 4,800,
        // degree = 1,680 (density = 0.3501 < weighted crossover), 128 reads.
        // Sparse Threadgroup/Spill sweep estimate exceeds 400 ms, while Dense
        // fits (~384 ms). DenseMode::Auto must retry and admit Storage::Dense;
        // DenseMode::Off (force_sparse) must still reject with TooLarge.
        let n = 4_800;
        let degree = 1_680;
        let half = degree / 2;
        let mut edges = Vec::with_capacity(n * half);
        for u in 0..n {
            for step in 1..=half {
                let v = (u + step) % n;
                if u < v {
                    edges.push((u, v));
                } else {
                    edges.push((v, u));
                }
            }
        }
        let h = vec![0.0; n];
        let params = SampleParams {
            num_reads: 128,
            num_sweeps: 32,
            sweeps_per_beta: 4,
            seed: 11,
            ..SampleParams::default()
        };
        let big = DeviceLimits {
            memory_bytes: 32 << 30,
            max_buffer_bytes: 16 << 30,
        };
        let mut j_int32 = vec![0.300; edges.len()];
        j_int32[0] = 0.001;
        let j_float32 = vec![std::f64::consts::FRAC_1_SQRT_2; edges.len()];
        for (label, couplings, expected_precision) in [
            ("int32", j_int32, crate::capacity::Precision::Int32),
            ("float32", j_float32, crate::capacity::Precision::Float32),
        ] {
            let graph = IsingGraph::new(h.clone(), couplings, edges.clone());
            let auto = validate_batch_within(
                &[&graph],
                &params,
                Kernel::Msa,
                &big,
                I8Storage::batch_path(Kernel::Msa, n),
                None,
                DenseMode::Auto,
                1,
            )
            .unwrap_or_else(|e| panic!("{label} DenseMode::Auto should retry Dense, got {e:?}"));
            assert_eq!(
                auto.shape.precision, expected_precision,
                "{label} fixture must resolve to {expected_precision:?} on sparse storage"
            );
            assert_eq!(
                auto.shape.dense_precision, expected_precision,
                "{label} fixture must resolve to {expected_precision:?} on dense storage"
            );
            assert_eq!(
                auto.storage,
                Storage::Dense,
                "{label} DenseMode::Auto should admit Storage::Dense"
            );

            let sparse_only = validate_batch_within(
                &[&graph],
                &params,
                Kernel::Msa,
                &big,
                I8Storage::batch_path(Kernel::Msa, n),
                None,
                DenseMode::Off,
                1,
            );
            assert!(
                matches!(sparse_only, Err(SampleError::TooLarge(_))),
                "{label} DenseMode::Off (force_sparse) must reject oversized sparse sweep, got {sparse_only:?}"
            );
        }
    }

    #[test]
    fn ineligible_dense_retry_skips_dense_candidate_scan() {
        use std::cell::Cell;

        let big = DeviceLimits {
            memory_bytes: 128 << 30,
            max_buffer_bytes: 64 << 30,
        };

        // 1. 1,000,000-node Gibbs model whose sparse spill sweep exceeds 400 ms:
        //    must return TooLarge without invoking `dense_candidate` (which would
        //    allocate a ~125 GB pair bitset).
        let gibbs_shape = ModelShape {
            nodes: 1_000_000,
            edges: 10_000_000,
            max_degree: 20,
            precision: crate::capacity::Precision::Binary,
            dense_precision: crate::capacity::Precision::Binary,
            betas: 128,
            reads: 256,
        };
        let calls = Cell::new(0usize);
        let res = admit_shape(
            Kernel::Gibbs,
            &gibbs_shape,
            MsaLane::I32,
            &big,
            DenseMode::Auto,
            || {
                calls.set(calls.get() + 1);
                true
            },
            None,
            1,
            1,
            None,
        );
        assert!(
            matches!(res, Err(SampleError::TooLarge(_))),
            "1M-node Gibbs model should be rejected as TooLarge, got {res:?}"
        );
        assert_eq!(
            calls.get(),
            0,
            "Gibbs dense retry must never invoke dense_candidate"
        );

        // 2. MSA model past MSA_DENSE_MAX_NODES whose sparse sweep exceeds 400 ms:
        //    must return TooLarge without invoking `dense_candidate`.
        let msa_too_many_nodes = ModelShape {
            nodes: crate::capacity::MSA_DENSE_MAX_NODES + 1_000,
            edges: (crate::capacity::MSA_DENSE_MAX_NODES + 1_000) * 1_000,
            max_degree: 2_000,
            precision: crate::capacity::Precision::Int32,
            dense_precision: crate::capacity::Precision::Int32,
            betas: 128,
            reads: 1_024,
        };
        let calls = Cell::new(0usize);
        let res = admit_shape(
            Kernel::Msa,
            &msa_too_many_nodes,
            MsaLane::I32,
            &big,
            DenseMode::Auto,
            || {
                calls.set(calls.get() + 1);
                true
            },
            None,
            1,
            1,
            None,
        );
        assert!(
            matches!(res, Err(SampleError::TooLarge(_))),
            "oversized-node MSA model should be rejected as TooLarge, got {res:?}"
        );
        assert_eq!(
            calls.get(),
            0,
            "MSA retry past MSA_DENSE_MAX_NODES must never invoke dense_candidate"
        );

        // 3. MSA model within MSA_DENSE_MAX_NODES whose sparse sweep exceeds 400 ms
        //    but whose dense matrix exceeds max_buffer_bytes: must pass sparse
        //    memory/buffer admission, fail sparse sweep-time admission, and reject
        //    dense retry before calling `dense_candidate`.
        let msa_dense_over_limit = ModelShape {
            nodes: 4_800,
            edges: 4_800 * 840,
            max_degree: 1_680,
            precision: crate::capacity::Precision::Int32,
            dense_precision: crate::capacity::Precision::Int32,
            betas: 8,
            reads: 128,
        };
        let probe_max_buffer = |tiers: &[Storage]| match crate::capacity::lane_footprint_in(
            Kernel::Msa,
            &msa_dense_over_limit,
            MsaLane::I32,
            &DeviceLimits {
                memory_bytes: 32 << 30,
                max_buffer_bytes: 1,
            },
            tiers,
        ) {
            Err(crate::capacity::CapacityError::Buffer { needed, .. }) => needed,
            other => panic!("expected Buffer error when probing {tiers:?}, got {other:?}"),
        };
        let sparse_buf = probe_max_buffer(&[Storage::Threadgroup, Storage::Spill]);
        let dense_buf = probe_max_buffer(&[Storage::Dense]);
        assert!(
            sparse_buf < dense_buf,
            "expected tiled sparse buffer ({sparse_buf}) < dense buffer ({dense_buf})"
        );
        let tight_for_dense = DeviceLimits {
            memory_bytes: 32 << 30,
            max_buffer_bytes: sparse_buf,
        };
        let sparse_fp = crate::capacity::lane_footprint_in(
            Kernel::Msa,
            &msa_dense_over_limit,
            MsaLane::I32,
            &tight_for_dense,
            &[Storage::Threadgroup, Storage::Spill],
        )
        .expect("sparse tier must fit at its exact tiled buffer limit");
        assert!(
            crate::capacity::lane_footprint_in(
                Kernel::Msa,
                &msa_dense_over_limit,
                MsaLane::I32,
                &tight_for_dense,
                &[Storage::Dense],
            )
            .is_err(),
            "dense tier must exceed tight_for_dense.max_buffer_bytes"
        );
        assert!(
            check_one_sweep(&SweepShape {
                kernel: Kernel::Msa,
                storage: sparse_fp.storage,
                nodes: msa_dense_over_limit.nodes,
                degree: 2.0 * msa_dense_over_limit.edges as f64 / msa_dense_over_limit.nodes as f64,
                problems: 1,
                reads: simd_rounded_reads(msa_dense_over_limit.reads),
                in_flight: 1,
                cores: host_gpu_cores(),
            })
            .is_err(),
            "sparse sweep must exceed ONE_PART_MAX_MS to reach dense retry"
        );
        let calls = Cell::new(0usize);
        let res = admit_shape(
            Kernel::Msa,
            &msa_dense_over_limit,
            MsaLane::I32,
            &tight_for_dense,
            DenseMode::Auto,
            || {
                calls.set(calls.get() + 1);
                true
            },
            None,
            1,
            1,
            None,
        );
        assert!(
            matches!(res, Err(SampleError::TooLarge(ref msg)) if msg.contains("ms")),
            "MSA model should fail sparse sweep-time admission after skipping over-limit dense retry, got {res:?}"
        );
        assert_eq!(
            calls.get(),
            0,
            "MSA retry over dense footprint limit must never invoke dense_candidate"
        );
    }

    #[test]
    fn forced_dense_msa_enforces_node_bounds() {
        let roomy = DeviceLimits {
            memory_bytes: 64 << 30,
            max_buffer_bytes: 64 << 30,
        };
        let shape_at = |nodes: usize| ModelShape {
            nodes,
            edges: usize::from(nodes >= 2),
            max_degree: usize::from(nodes >= 2),
            precision: crate::capacity::Precision::Binary,
            dense_precision: crate::capacity::Precision::Binary,
            betas: 8,
            reads: 128,
        };
        for nodes in [0, 1, crate::capacity::MSA_DENSE_MAX_NODES + 1] {
            let res = admit_shape(
                Kernel::Msa,
                &shape_at(nodes),
                MsaLane::I32,
                &roomy,
                DenseMode::Forced,
                || true,
                None,
                1,
                1,
                None,
            );
            assert!(
                matches!(res, Err(SampleError::TooLarge(_))),
                "DenseMode::Forced must reject nodes={nodes}, got {res:?}"
            );
        }
        let min_admitted = admit_shape(
            Kernel::Msa,
            &shape_at(2),
            MsaLane::I32,
            &roomy,
            DenseMode::Forced,
            || true,
            None,
            1,
            1,
            None,
        )
        .expect("DenseMode::Forced must admit nodes=2");
        assert_eq!(min_admitted.storage, Storage::Dense);
    }

    #[test]
    fn automatic_msa_retries_sparse_when_dense_color_class_exceeds_chunk_limit() {
        let big = DeviceLimits {
            memory_bytes: 32 << 30,
            max_buffer_bytes: 32 << 30,
        };
        let make_bipartite = |a: usize, b: usize| {
            let n = a + b;
            let mut edges = Vec::with_capacity(a * b);
            for u in 0..a {
                for v in a..n {
                    edges.push((u, v));
                }
            }
            let j = vec![1.0; edges.len()];
            IsingGraph::new(vec![0.0; n], j, edges)
        };
        let params = SampleParams {
            num_reads: 1_024,
            num_sweeps: 32,
            sweeps_per_beta: 4,
            seed: 9,
            ..SampleParams::default()
        };

        // 1. K(1050, 3000) binary (N = 4,050, density = 0.3842 > 0.38 binary
        //    crossover) at 288 reads (2 cooperative dense passes): initial
        //    routing picks Storage::Dense, but the largest colour class
        //    (3,000 nodes -> 405 ms) exceeds the 400 ms chunk ceiling.
        //    At 288 reads, sparse Threadgroup fits within 400 ms on every
        //    Apple Silicon GPU (>= 8 cores, including the 10-core fallback),
        //    so DenseMode::Auto falls back to sparse while DenseMode::Forced
        //    rejects.
        let params_288 = SampleParams {
            num_reads: 288,
            ..params.clone()
        };
        let k1050_3000 = make_bipartite(1_050, 3_000);
        let shape_1050 = ModelShape {
            nodes: 4_050,
            edges: 1_050 * 3_000,
            max_degree: 3_000,
            precision: crate::capacity::Precision::Binary,
            dense_precision: crate::capacity::Precision::Binary,
            betas: 8,
            reads: 288,
        };
        assert_eq!(
            crate::capacity::route_msa_storage(
                &shape_1050,
                MsaLane::I32,
                &big,
                crate::capacity::runnable_storages(Kernel::Msa),
            ),
            Storage::Dense,
            "K(1050, 3000) must initially route to Dense to exercise dense->sparse fallback"
        );
        let auto_batch = validate_batch_within(
            &[&k1050_3000],
            &params_288,
            Kernel::Msa,
            &big,
            I8Storage::batch_path(Kernel::Msa, k1050_3000.num_nodes()),
            None,
            DenseMode::Auto,
            1,
        )
        .expect("DenseMode::Auto must retry sparse and admit K(1050, 3000) at 288 reads");
        assert_eq!(auto_batch.storage, Storage::Threadgroup);

        let forced_err = validate_batch_within(
            &[&k1050_3000],
            &params_288,
            Kernel::Msa,
            &big,
            I8Storage::batch_path(Kernel::Msa, k1050_3000.num_nodes()),
            None,
            DenseMode::Forced,
            1,
        )
        .unwrap_err();
        assert!(
            matches!(forced_err, SampleError::TooLarge(_)),
            "DenseMode::Forced must reject K(1050, 3000) at 288 reads, got {forced_err:?}"
        );

        // 2. K(250, 2750) binary (N = 3,000, density = 0.1528) at 1,024 reads:
        //    DenseMode::Auto admits via sparse Threadgroup (~69.1 ms < 400 ms),
        //    while DenseMode::Forced rejects (largest colour class 550 ms > 400 ms).
        let k250_2750 = make_bipartite(250, 2_750);
        let auto_250 = validate_batch_within(
            &[&k250_2750],
            &params,
            Kernel::Msa,
            &big,
            I8Storage::batch_path(Kernel::Msa, k250_2750.num_nodes()),
            None,
            DenseMode::Auto,
            1,
        )
        .expect("DenseMode::Auto must admit K(250, 2750) at 1,024 reads via sparse");
        assert_eq!(auto_250.storage, Storage::Threadgroup);

        let forced_250 = validate_batch_within(
            &[&k250_2750],
            &params,
            Kernel::Msa,
            &big,
            I8Storage::batch_path(Kernel::Msa, k250_2750.num_nodes()),
            None,
            DenseMode::Forced,
            1,
        )
        .unwrap_err();
        assert!(
            matches!(forced_250, SampleError::TooLarge(_)),
            "DenseMode::Forced must reject K(250, 2750) at 1,024 reads, got {forced_250:?}"
        );
    }

    #[test]
    fn one_sweep_problem_cap_honors_forced_sparse_mode() {
        // N = 4,000, degree = 1,600 binary (density = 0.4001 > 0.38 binary crossover):
        // DenseMode::Auto routes to Dense and returns None (solo (1, 1));
        // DenseMode::Off (force_sparse) routes to Threadgroup and returns Some(cap >= 1).
        let n = 4_000;
        let degree = 1_600;
        let half = degree / 2;
        let mut edges = Vec::with_capacity(n * half);
        for u in 0..n {
            for step in 1..=half {
                let v = (u + step) % n;
                if u < v {
                    edges.push((u, v));
                } else {
                    edges.push((v, u));
                }
            }
        }
        let graph = IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges);
        let params = SampleParams {
            num_reads: 128,
            num_sweeps: 32,
            sweeps_per_beta: 4,
            seed: 5,
            ..SampleParams::default()
        };
        assert_eq!(
            one_sweep_problem_cap_with_mode(&graph, &params, Kernel::Msa, 2, 40, DenseMode::Auto),
            None,
            "Auto routes binary N=4,000 d=1,600 to Dense (no concurrent batch cap)"
        );
        let sparse_cap =
            one_sweep_problem_cap_with_mode(&graph, &params, Kernel::Msa, 2, 40, DenseMode::Off);
        assert!(
            sparse_cap.is_some_and(|cap| cap >= 1),
            "DenseMode::Off (force_sparse) must compute a sparse batch cap, got {sparse_cap:?}"
        );
    }

    #[test]
    fn dense_msa_production_plan_scales_passes_at_320_768_1024_reads() {
        let groups = 1_usize;
        let rate = msa_matrix_rate(groups, 1);
        let budget = dispatch_budget(Kernel::Msa, groups, 1, Some(rate));
        for (reads, expected_passes) in [(320_usize, 2_usize), (768, 3), (1_024, 4)] {
            let words = simd_rounded_reads(reads) / MSA_LANES;
            let passes = words.div_ceil(MSA_MATRIX_THREADS / MSA_LANES).max(1);
            assert_eq!(passes, expected_passes, "reads={reads}");

            // Moderate dense model (N = 1,000): whole sweeps fit the budget
            // and span multiple chunks across a 64-sweep schedule.
            let n_mod = 1_000_usize;
            let dims_mod = BatchDims {
                n: n_mod,
                num_betas: 16,
                sweeps_per: 4,
                num_threads: groups,
                num_problems: 1,
                num_reads: reads,
                packed_size: 0,
            };
            let cost_mod = n_mod as f64 * passes as f64;
            let parts_mod = node_block_sizes(n_mod, n_mod);
            let plan_mod = chunk_plan(
                Kernel::Msa,
                &dims_mod,
                groups,
                1,
                cost_mod,
                true,
                Some(rate),
                &parts_mod,
            );
            assert!(
                plan_mod.len() > 1,
                "reads={reads} N={n_mod}: expected multi-chunk plan, got {}",
                plan_mod.len()
            );
            assert!(
                plan_mod
                    .iter()
                    .all(|c| c.part_start == 0 && c.part_count == n_mod as i32),
                "reads={reads} N={n_mod}: expected whole-sweep chunks"
            );

            // Large dense model (N = 3,000): one sweep exceeds the chunk
            // budget at passes >= 2, so each sweep splits into colour-class
            // parts within budget.
            let n_big = 3_000_usize;
            let dims_big = BatchDims {
                n: n_big,
                num_betas: 2,
                sweeps_per: 2,
                num_threads: groups,
                num_problems: 1,
                num_reads: reads,
                packed_size: 0,
            };
            let cost_big = n_big as f64 * passes as f64;
            let parts_big = node_block_sizes(n_big, n_big);
            let plan_big = chunk_plan(
                Kernel::Msa,
                &dims_big,
                groups,
                1,
                cost_big,
                true,
                Some(rate),
                &parts_big,
            );
            let total_sweeps = usize::try_from(dims_big.num_betas).unwrap() * dims_big.sweeps_per;
            assert!(
                plan_big.len() >= 2 * total_sweeps,
                "reads={reads} N={n_big}: expected split sweeps (>= {} chunks), got {}",
                2 * total_sweeps,
                plan_big.len()
            );
            let per_sweep = (groups * n_big) as f64 * cost_big;
            assert_part_chunks(&plan_big, &dims_big, &parts_big, budget, per_sweep);
        }
    }

    /// Checks that `plan` covers the parts of every sweep of `dims` in order,
    /// with no gap or overlap, one sweep of one rung per chunk, and that each
    /// chunk of more than one part fits `budget`, pricing each part by its
    /// share of `part_nodes` of a `per_sweep` sweep.
    fn assert_part_chunks(
        plan: &[Chunk],
        dims: &BatchDims,
        part_nodes: &[usize],
        budget: f64,
        per_sweep: f64,
    ) {
        let parts = i32::try_from(part_nodes.len()).unwrap();
        let total = part_nodes.iter().sum::<usize>() as f64;
        let mut next = (0, 0, 0);
        for chunk in plan {
            assert_eq!(
                (chunk.beta_start, chunk.sweep_start, chunk.part_start),
                next,
                "{chunk:?}"
            );
            assert_eq!(chunk.beta_count, 1, "{chunk:?}");
            assert_eq!(chunk.sweep_count, 1, "{chunk:?}");
            assert!(chunk.part_count >= 1, "{chunk:?}");
            let (beta, sweep, part) = next;
            let end = part + chunk.part_count;
            assert!(end <= parts, "{chunk:?} overruns {parts} parts");
            let first = usize::try_from(part).unwrap();
            let last = usize::try_from(end).unwrap();
            let cost = part_nodes[first..last]
                .iter()
                .map(|&nodes| per_sweep * nodes as f64 / total)
                .sum::<f64>();
            assert!(
                chunk.part_count == 1 || cost <= budget,
                "{chunk:?} costs {cost} past the budget {budget}"
            );
            next = if end < parts {
                (beta, sweep, end)
            } else if usize::try_from(sweep + 1).unwrap() < dims.sweeps_per {
                (beta, sweep + 1, 0)
            } else {
                (beta + 1, 0, 0)
            };
        }
        assert_eq!(next, (dims.num_betas, 0, 0), "the plan stops early");
    }

    /// Chunks of a split sweep are priced by the nodes of their colour
    /// classes, not by the mean class. Classes 4 and 5 each fit the budget
    /// but not together, so they land in separate chunks, although the mean
    /// class would fit four to a chunk.
    #[test]
    fn chunk_plan_prices_unequal_colour_classes_by_their_nodes() {
        let class_nodes = [1, 1, 1, 1, 10, 10, 1, 1, 1, 1, 4];
        let n: usize = class_nodes.iter().sum();
        let groups = 2usize;
        let threads = 2usize;
        let cost = n as f64;
        let rate = 1.5e3;
        let dims = BatchDims {
            n,
            num_betas: 2,
            sweeps_per: 2,
            num_threads: threads,
            num_problems: 1,
            num_reads: threads,
            packed_size: 0,
        };
        let per_sweep = threads as f64 * n as f64 * cost;
        let budget = dispatch_budget(Kernel::Msa, groups, 1, Some(rate));
        let class_cost = |class: usize| per_sweep * class_nodes[class] as f64 / n as f64;
        assert!(class_cost(4) <= budget && class_cost(5) <= budget);
        assert!(class_cost(4) + class_cost(5) > budget);
        assert!(4.0 * per_sweep / class_nodes.len() as f64 <= budget);

        let plan = chunk_plan(
            Kernel::Msa,
            &dims,
            groups,
            1,
            cost,
            true,
            Some(rate),
            &class_nodes,
        );
        assert_part_chunks(&plan, &dims, &class_nodes, budget, per_sweep);
        let sweep: Vec<(i32, i32)> = plan[..4]
            .iter()
            .map(|chunk| (chunk.part_start, chunk.part_count))
            .collect();
        assert_eq!(sweep, [(0, 4), (4, 1), (5, 2), (7, 4)]);
        assert_eq!(plan.len(), 4 * 2 * 2);
    }

    #[test]
    fn msa_shared_csr_matches_tiled_results_bit_for_bit() {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let a = chain(200);
        let mut b = chain(200);
        b.j.iter_mut().step_by(3).for_each(|v| *v = -*v);
        let mut c = chain(200);
        c.j.iter_mut().skip(1).step_by(5).for_each(|v| *v = -*v);
        let graphs = [&a, &b, &c];
        let p = params(64);
        let mut batch = encode_batch(
            &dev,
            &graphs.iter().map(|&g| (g, &p)).collect::<Vec<_>>(),
            Kernel::Msa,
            1,
        )
        .unwrap();
        while batch.commit_next(|| false) {
            batch.wait_until_completed();
        }
        batch.wait_until_completed();
        let got = harvest_batch(&batch, &graphs).unwrap();
        // Every problem has its own J, so a problem reading another's slice
        // gives reads whose energies disagree with consensus. The row and
        // column structure is one untiled copy.
        for (reads, g) in got.iter().zip(graphs) {
            for r in reads {
                assert_eq!(r.energy_milli, energy_milli(&r.spins, &g.h, &g.j, &g.edges));
            }
        }
    }

    /// The spins of every read of one batch run at `seed`: a 64-node ring with
    /// unit couplings of both signs (degree 2, so MSA takes it), two MSA words
    /// of reads, and a short anneal kept hot so each spin depends on the RNG.
    fn seeded_reads(
        dev: &crate::metal_device::MetalDevice,
        kernel: Kernel,
        seed: u64,
    ) -> Vec<Vec<i8>> {
        let n = 64;
        let h = (0..n).map(|i| [-1.0, 0.0, 1.0][i % 3]).collect();
        let edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
        let j = (0..n)
            .map(|i| if i % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        let graph = IsingGraph::new(h, j, edges);
        let params = SampleParams {
            num_reads: 64,
            num_sweeps: 8,
            sweeps_per_beta: 1,
            schedule: quip_solver_core::BetaSchedule::Geometric,
            beta_range: Some((0.1, 0.5)),
            seed,
            ..Default::default()
        };
        let mut batch = encode_batch(dev, &[(&graph, &params)], kernel, 1).unwrap();
        while batch.commit_next(|| false) {
            batch.wait_until_completed();
        }
        assert!(batch.failed_status().is_none());
        let mut problems = harvest_batch(&batch, &[&graph]).unwrap();
        let reads = problems.remove(0);
        assert_eq!(reads.len(), 64);
        reads.into_iter().map(|r| r.spins).collect()
    }

    /// The batch path feeds the kernel `kernel_seed` of the whole host seed:
    /// a repeated seed repeats every read, and flipping only the top bit,
    /// which the low 32 bits cannot see, changes them.
    fn assert_reads_follow_the_full_seed(kernel: Kernel) {
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let seed = 0x0123_4567_89ab_cdef_u64;
        let first = seeded_reads(&dev, kernel, seed);
        assert_eq!(
            first,
            seeded_reads(&dev, kernel, seed),
            "{kernel:?}: the same seed must give the same reads"
        );
        assert_ne!(
            first,
            seeded_reads(&dev, kernel, seed ^ (1 << 63)),
            "{kernel:?}: a seed differing in bit 63 must give other reads"
        );
    }

    /// The spins that differ between SA reads 0 and 255 of one run at `seed`,
    /// node 0 in bit 0. The model has 64 nodes, no field, and no coupling, and
    /// the run is one sweep at beta 0.3, so every spin flips once and the mask
    /// is the difference of the two reads' initial spins.
    fn first_and_last_sa_read_difference(dev: &crate::metal_device::MetalDevice, seed: u64) -> u64 {
        let graph = IsingGraph::new(vec![0.0; 64], Vec::new(), Vec::new());
        let params = SampleParams {
            num_reads: 256,
            num_sweeps: 1,
            sweeps_per_beta: 1,
            beta_range: Some((0.3, 0.3)),
            seed,
            ..Default::default()
        };
        let reads = sample_ising(dev, &graph, &params, Kernel::Sa).unwrap();
        assert_eq!(reads.len(), 256);
        reads[0]
            .spins
            .iter()
            .zip(&reads[255].spins)
            .enumerate()
            .fold(0, |mask, (node, (a, b))| mask | (u64::from(a != b) << node))
    }

    #[test]
    fn reads_follow_the_full_seed() {
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            assert_reads_follow_the_full_seed(kernel);
        }
        if crate::metal_device::MetalDevice::device_count() == 0 {
            return;
        }
        // A generator that is linear in its seed, seeded by XOR, gives every
        // seed the same difference between two reads.
        let dev = crate::metal_device::MetalDevice::open(0).unwrap();
        let eleven = first_and_last_sa_read_difference(&dev, 11);
        let twelve = first_and_last_sa_read_difference(&dev, 12);
        assert_ne!(
            eleven, twelve,
            "SA reads 0 and 255 differ by {eleven:#018x} at seeds 11 and 12"
        );
    }

    /// Two problems in one batch with two words each: every (problem, word)
    /// threadgroup packs into its own region and nothing overlaps.
    #[test]
    fn msa_batch_packs_each_problem_and_word_into_its_own_region() {
        let device = crate::metal_device::MetalDevice::open(0).unwrap();
        let n = 128;
        let mut a = chain(n);
        a.h.fill(1.0);
        let mut b = chain(n);
        b.h.fill(-1.0);
        let params = SampleParams {
            num_reads: 64,
            num_sweeps: 32,
            sweeps_per_beta: 1,
            schedule: quip_solver_core::BetaSchedule::Geometric,
            // Keep thermal variation so distinct words need not converge.
            beta_range: Some((0.1, 0.5)),
            seed: 3,
            ..Default::default()
        };
        let mut batch =
            encode_batch(&device, &[(&a, &params), (&b, &params)], Kernel::Msa, 1).unwrap();
        while batch.commit_next(|| false) {
            batch.wait_until_completed();
        }
        assert!(batch.failed_status().is_none());
        let per_problem = harvest_batch(&batch, &[&a, &b]).unwrap();
        assert_eq!(per_problem.len(), 2);
        for (problem, reads) in per_problem.iter().enumerate() {
            assert_eq!(reads.len(), 64);
            for r in reads {
                assert_eq!(r.spins.len(), n);
                assert!(r.spins.iter().all(|&s| s == 1 || s == -1));
                // E includes +h*s, so a spin opposite to its field lowers E.
                let preferred = if problem == 0 { -1 } else { 1 };
                assert!(
                    r.spins.iter().filter(|&&s| s == preferred).count() > n / 2,
                    "problem {problem} read must reflect its own fields"
                );
            }
            // Each problem has two words with independent random streams.
            let (w0, w1) = reads.split_at(32);
            assert!(
                w0.iter().zip(w1).any(|(x, y)| x.spins != y.spins),
                "problem {problem} words must differ"
            );
        }
    }

    #[test]
    fn tile_i32_repeats_the_slice() {
        assert_eq!(tile_i32(&[1, 2, 3], 3), vec![1, 2, 3, 1, 2, 3, 1, 2, 3]);
    }

    #[test]
    fn tile_i32_edge_cases() {
        assert!(tile_i32(&[1, 2], 0).is_empty());
        assert!(tile_i32(&[], 4).is_empty());
        assert_eq!(tile_i32(&[7], 1), vec![7]);
    }

    #[test]
    fn pad_i32_substitutes_one_zero_for_empty() {
        // Metal rejects a zero-length buffer, so empty color blocks upload a
        // single unread slot.
        assert_eq!(pad_i32(&[]), vec![0]);
        assert_eq!(pad_i32(&[4, 5]), vec![4, 5]);
    }

    // -----------------------------------------------------------------------
    // Property tests (proptest is a dev-dep; private fns are reachable here)
    // -----------------------------------------------------------------------

    use proptest::prelude::*;

    /// Reference packer for the kernel bit contract (LSB-first per byte;
    /// bit set → spin -1, bit clear → +1). Inverse of [`unpack_spins`].
    fn pack_spins(spins: &[i8]) -> Vec<i8> {
        let nbytes = spins.len().div_ceil(8);
        let mut packed = vec![0i8; nbytes];
        for (i, &s) in spins.iter().enumerate() {
            if s < 0 {
                let byte_i = i >> 3;
                let bit = (i & 7) as u8;
                packed[byte_i] = (packed[byte_i] as u8 | (1u8 << bit)) as i8;
            }
        }
        packed
    }

    /// ±1 spin vectors; n includes non-byte-aligned sizes (1, 7, 8, 9, 63, 65).
    fn arb_spins() -> impl Strategy<Value = Vec<i8>> {
        prop_oneof![
            Just(1usize),
            Just(7usize),
            Just(8usize),
            Just(9usize),
            Just(63usize),
            Just(65usize),
            0usize..=96,
        ]
        .prop_flat_map(|n| prop::collection::vec(prop_oneof![Just(-1i8), Just(1i8)], n))
    }

    /// Small graphs with consensus-range h/J for scoring properties.
    fn arb_score_input() -> impl Strategy<Value = (Vec<i8>, IsingGraph)> {
        (1usize..=24).prop_flat_map(|n| {
            let max_edges = 32.min(n.saturating_mul(2));
            let spins = prop::collection::vec(prop_oneof![Just(-1i8), Just(1i8)], n);
            let h = prop::collection::vec(prop_oneof![Just(-1.0f64), Just(0.0), Just(1.0)], n);
            let edges = prop::collection::vec((0usize..n, 0usize..n), 0..=max_edges);
            (spins, h, edges).prop_flat_map(move |(spins, h, edges)| {
                let m = edges.len();
                prop::collection::vec(prop_oneof![Just(-1.0f64), Just(1.0)], m).prop_map(move |j| {
                    let graph = IsingGraph::new(h.clone(), j, edges.clone());
                    (spins.clone(), graph)
                })
            })
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 256,
            ..ProptestConfig::default()
        })]

        /// unpack(pack(s)) == s for any ±1 configuration.
        #[test]
        fn unpack_spins_round_trips(spins in arb_spins()) {
            let packed = pack_spins(&spins);
            let got = unpack_spins(&packed, spins.len());
            prop_assert_eq!(got, spins);
        }

        /// `score_spins` is bit-identical to consensus `energy_milli` and
        /// copies the input spin vector into `SamplerResult::spins`.
        #[test]
        fn score_spins_matches_energy_milli((spins, graph) in arb_score_input()) {
            let got = score_spins(&spins, &graph);
            let want = energy_milli(&spins, &graph.h, &graph.j, &graph.edges);
            prop_assert_eq!(got.energy_milli, want);
            prop_assert_eq!(got.spins, spins);
        }

        /// `chunk_plan` covers every sweep of `0..num_betas.max(1)` in order
        /// with positive counts and no gaps; chunk sizes never under/overflow
        /// the schedule, and a window stays inside one rung.
        ///
        /// Inputs are plain Debug scalars (BatchDims has no Debug derive; we
        /// must not change non-test code).
        #[test]
        fn chunk_plan_covers_schedule_without_zero_counts(
            kernel in prop_oneof![Just(Kernel::Sa), Just(Kernel::Msa), Just(Kernel::Gibbs)],
            num_betas in 0i32..=512,
            n in 0usize..=64,
            sweeps_per in 0usize..=256,
            num_threads in 0usize..=1024,
            groups in 1usize..=512,
            in_flight in 0usize..=4,
            windows in proptest::bool::ANY,
            forced_rate in prop_oneof![Just(None), (1.0f64..1e9).prop_map(Some)],
        ) {
            let dims = BatchDims {
                n,
                num_betas,
                sweeps_per,
                num_threads,
                num_problems: 1,
                num_reads: 1,
                packed_size: 0,
            };
            let plan = chunk_plan(kernel, &dims, groups, in_flight, 1.0, windows, forced_rate, &[]);
            let cover = dims.num_betas.max(1);
            let sweeps = sweeps_per.max(1) as i32;
            prop_assert!(!plan.is_empty());
            // (rung, sweep) of the next sweep the plan must start at.
            let mut cursor = (0i32, 0i32);
            for chunk in &plan {
                let (start, count) = (chunk.beta_start, chunk.beta_count);
                prop_assert_eq!((start, chunk.sweep_start), cursor, "gap or overlap at {:?}", chunk);
                prop_assert!(count > 0, "zero-length chunk at start={}", start);
                prop_assert!(chunk.sweep_count > 0, "zero-sweep chunk {:?}", chunk);
                prop_assert!(
                    start.checked_add(count).is_some(),
                    "start+count overflows i32: start={} count={}",
                    start,
                    count
                );
                let end = chunk.sweep_start + chunk.sweep_count;
                prop_assert!(end <= sweeps, "window past its rung: {:?}", chunk);
                if end < sweeps || chunk.sweep_start > 0 {
                    prop_assert!(windows, "a window without windows: {:?}", chunk);
                    prop_assert_eq!(count, 1, "a window spans rungs: {:?}", chunk);
                }
                cursor = if end == sweeps {
                    (start + count, 0)
                } else {
                    (start, end)
                };
            }
            prop_assert_eq!(cursor, (cover, 0), "plan does not cover full schedule");
        }
    }
}

#[cfg(test)]
mod real_chunk_tests {
    use super::*;

    fn twelve_node_model() -> IsingGraph {
        let n = 12;
        let mut edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
        edges.extend((0..n / 2).map(|i| (i, i + n / 2)));
        let palette = [0.37, -1.25e-3, -0.8125, 0.0421, 1.3333, -0.5005];
        let j = (0..edges.len())
            .map(|k| palette[k % palette.len()])
            .collect();
        let h = (0..n)
            .map(|i| palette[(i * 5 + 1) % palette.len()] * 0.5)
            .collect();
        IsingGraph::new(h, j, edges)
    }

    fn complete_real_model() -> IsingGraph {
        let n = 32;
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| ((u + 1)..n).map(move |v| (u, v)))
            .collect();
        let palette = [0.37, -1.25e-3, -0.8125, 0.0421, 1.3333, -0.5005];
        let j = (0..edges.len())
            .map(|k| palette[(k * 7 + 3) % palette.len()] * 0.1)
            .collect();
        let h = (0..n).map(|i| palette[i % palette.len()]).collect();
        IsingGraph::new(h, j, edges)
    }

    fn chunked_and_unchunked_real_anneals_match(kernel: Kernel) {
        let Ok(dev) = crate::metal_device::MetalDevice::open(0) else {
            return;
        };
        let params = SampleParams {
            num_reads: 64,
            num_sweeps: 96,
            sweeps_per_beta: 1,
            beta_range: Some((0.1, 3.0)),
            seed: 9,
            ..Default::default()
        };
        // The complete model has degree 31, two row chunks in the multi-spin
        // float lane.
        for graph in [twelve_node_model(), complete_real_model()] {
            let whole = sample_ising(&dev, &graph, &params, kernel).unwrap();
            let plan: Vec<_> = (0..params.num_sweeps as i32)
                .map(|rung| (rung, 1))
                .collect();
            let split = sample_planned(&dev, &graph, &params, kernel, Some(&plan), true).unwrap();
            assert_eq!(whole, split, "{} nodes", graph.num_nodes());
            // The anneal moved: the reads are not all one state.
            assert!(whole.iter().any(|r| r.spins != whole[0].spins));
        }
    }

    #[test]
    fn chunked_and_unchunked_float_anneals_match() {
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            chunked_and_unchunked_real_anneals_match(kernel);
        }
    }
}
