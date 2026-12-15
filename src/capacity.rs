// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Byte footprints per kernel and storage tier.
//!
//! [`footprint`] answers two questions for a model: which storage tier holds
//! it, and how many bytes that tier needs. Callers refuse a model that does
//! not fit before they allocate a buffer.
//!
//! # Tiers
//!
//! - [`Storage::Threadgroup`]: spin state lives in threadgroup memory. Only
//!   models up to the kernel node cap fit. Multi-spin `Int32`, `Int8Scaled`,
//!   and `Float32` have no CSR degree cap. A binary model admits up to
//!   [`MSA_UNIT_MAX_DEGREE`]. `Int8` keeps the one-chunk cap,
//!   `MSA_UNIT_MAX_DEG`. The sizes come from the buffers that
//!   `sampler::encode_batch` allocates.
//! - [`Storage::Spill`]: spin state past the threadgroup cap lives in device
//!   memory. The weighted multi-spin kernel keeps it in the carry-over
//!   buffer the threadgroup tier already counts, so the tier allocates the
//!   same buffers. The SA global build keeps each read's packed spins and
//!   `delta_energy` in its carry-over buffers in the same way. The Gibbs
//!   spill build keeps the spins past its threadgroup prefix in each read's
//!   slice of its carry-over spin buffer, which holds one byte per spin.
//! - [`Storage::Dense`]: an `N * N` coupling matrix instead of CSR. Multi-spin
//!   routes to it by calibrated density and per-instance footprint
//!   ([`route_msa_storage`]). [`routed_runnable_footprint`] keeps a graph with
//!   a repeated coupler off this tier. Every kernel runs it (see
//!   [`runnable_storages`]).
//!
//! Every formula sits in one small function per kernel, so a later task can
//! correct one without touching the routing.

use crate::sampler::{
    max_storage_reads, sa_rng_buffer_bytes, simd_rounded_reads, Kernel, MAX_READS, MSA_LANES,
    MSA_THREADS, MSA_UNIT_MAX_DEG, MSA_UNIT_MAX_DEGREE, SIMD_WIDTH,
};
use crate::streaming::{batch_size_for_reads, STREAM_IN_FLIGHT};
use quip_solver_core::IsingGraph;

/// Largest node count the 32-bit kernel indexing can address.
pub const MAX_NODES: usize = i32::MAX as usize;

/// Minimum node count for MSA dense speed-crossover routing. Measured on an
/// idle Apple M4 Max (`quip-metal-bench`, 64 and 128 reads, `nonces = 1`): at
/// `N = 32`, dense beats sparse across all four precisions (`1.06x`–`9.61x`),
/// while at `N <= 20` weighted sparse beats dense (`0.68x`–`0.86x`).
pub const MSA_DENSE_MIN_NODES: usize = 32;

/// Largest node count whose dense `N * N` matrix index fits `i32::MAX`.
pub const MSA_DENSE_MAX_NODES: usize = 46_340;

/// Graph density (`2 * edges / (N * (N - 1))`) above which dense MSA beats
/// sparse MSA under matched full load (`nonces = 80`, `reads = 128`) on an
/// Apple M4 Max (40 GPU cores). Because sparse MSA runs concurrent batches
/// (`batch_cap = 5..9`, `in_flight = 2`) while dense MSA serializes
/// (`batch_cap = 1`, `in_flight = 1`), full-load crossovers sit substantially
/// higher than single-model (`nonces = 1`) crossovers:
/// - `Binary`: `0.38` (on `N = 4,000`, sparse beats dense through `d = 1,500`,
///   density `0.3751`, `30.496` vs `32.501` ms/sw/model = `0.938x`; dense beats
///   sparse by `d = 1,600`, density `0.4001`, `45.059` vs `32.501` ms/sw/model
///   = `1.386x`; log-log crossover `0.3792`).
/// - `Int8` / `Int8Scaled`: `0.80` (full-load sparse still beats dense by
///   `7.07x` at `N = 4,000, d = 1,900`, density `0.4751`, and `2.85x` at
///   `N = 2,000, d = 1,400`, density `0.7004`).
/// - `Float32`: `0.82` (full-load sparse still beats dense by `8.33x` at
///   `N = 4,000, d = 1,900` and `2.90x` at `N = 2,000, d = 1,400`).
/// - `Int32`: `0.85` (full-load sparse still beats dense by `7.31x` at
///   `N = 4,000, d = 1,900` and `2.91x` at `N = 2,000, d = 1,400`).
///
/// Weighted `N = 4,000` sparse sweeps cap at `d = 1,930` (`density = 0.4826`)
/// under the 400 ms per-chunk estimate, so higher-degree `N = 4,000` weighted
/// graphs still fall through to dense via automatic sweep-time retry, and
/// complete graphs (`density = 1.0`, `N >= MSA_DENSE_MIN_NODES`) route dense
/// across all precisions.
#[must_use]
pub const fn msa_dense_speed_crossover(precision: Precision) -> f64 {
    match precision {
        Precision::Binary => 0.38,
        Precision::Int8 | Precision::Int8Scaled => 0.80,
        Precision::Float32 => 0.82,
        Precision::Int32 => 0.85,
    }
}

/// Largest CSR entry count (`2 * edges`) the 32-bit kernel indexing can
/// address.
const MAX_NNZ: usize = u32::MAX as usize;
/// Bytes of one `col_ind` entry.
const COL_IND_ENTRY_BYTES: usize = 4;
/// Beta entries the advertised limits plan against: a 64-rung schedule.
const ADVERTISED_BETAS: usize = 64;

/// Memory headroom numerator, as CUDA's `MEMORY_HEADROOM_NUM`.
const HEADROOM_NUM: usize = 4;
/// Memory headroom denominator, as CUDA's `MEMORY_HEADROOM_DEN`.
const HEADROOM_DEN: usize = 5;
/// Threads per chromatic-Gibbs threadgroup (`kernels/gibbs.metal`).
const GIBBS_GROUP_THREADS: usize = 256;
/// Bytes of xoshiro128** state per random stream (four `uint`).
const RNG_BYTES_PER_STREAM: usize = 16;

/// Memory limits of the device a miner runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLimits {
    /// Memory the miner may plan against, in bytes.
    pub memory_bytes: usize,
    /// Largest single buffer, in bytes.
    pub max_buffer_bytes: usize,
}

impl DeviceLimits {
    /// Keep the host memory budget, but cap one buffer at the device limit.
    #[must_use]
    pub(crate) fn with_device_buffer_limit(mut self, max_buffer_length: u64) -> Self {
        self.max_buffer_bytes = self
            .max_buffer_bytes
            .min(usize::try_from(max_buffer_length).unwrap_or(usize::MAX));
        self
    }

    /// Bytes available to buffers after the memory headroom: 4/5 of
    /// [`Self::memory_bytes`].
    #[must_use]
    pub fn usable_bytes(&self) -> usize {
        self.memory_bytes / HEADROOM_DEN * HEADROOM_NUM
            + self.memory_bytes % HEADROOM_DEN * HEADROOM_NUM / HEADROOM_DEN
    }
}

unsafe extern "C" {
    /// `sysctlbyname(3)`: read a kernel value by name.
    fn sysctlbyname(
        name: *const std::ffi::c_char,
        oldp: *mut std::ffi::c_void,
        oldlenp: *mut usize,
        newp: *mut std::ffi::c_void,
        newlen: usize,
    ) -> std::ffi::c_int;
}

/// Total physical memory from `hw.memsize`, or `None` when the call fails.
fn physical_memory_bytes() -> Option<usize> {
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: the name is a NUL-terminated literal. `value` is a live u64
    // and `len` holds its size, so the kernel writes at most eight bytes
    // into it. A null `newp` with zero `newlen` makes the call read-only.
    let status = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            std::ptr::from_mut(&mut value).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if status == 0 && len == std::mem::size_of::<u64>() {
        usize::try_from(value).ok()
    } else {
        None
    }
}

/// Limits of this host: half of `hw.memsize` as planning memory, and a
/// buffer limit equal to the planning memory.
///
/// When `hw.memsize` cannot be read, the memory is 0, so every model is
/// refused rather than planned against a guessed size.
#[must_use]
pub fn host_limits() -> DeviceLimits {
    let memory_bytes = physical_memory_bytes().map_or_else(
        || {
            tracing::warn!("hw.memsize unreadable; the capacity model refuses every model");
            0
        },
        |bytes| bytes / 2,
    );
    DeviceLimits {
        memory_bytes,
        max_buffer_bytes: memory_bytes,
    }
}

/// Numeric type of the couplings and fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Unit coefficients: two bits per dense matrix cell, one byte in CSR.
    /// SA uses Int8 storage and requires each absolute local field to be at most 63.
    Binary,
    /// Signed 8-bit coefficients.
    Int8,
    /// Signed 32-bit integer coefficients (the wide representation, in units
    /// of the batch's common divisor s of milli values).
    Int32,
    /// The wide representation stored as `int8_t` coefficients in the same
    /// units: one byte per coefficient, while deltas and fields stay 32-bit.
    Int8Scaled,
    /// 32-bit float coefficients.
    Float32,
}

impl Precision {
    /// Bytes per coefficient in the CSR value and field buffers.
    const fn coef_bytes(self) -> usize {
        match self {
            Self::Binary | Self::Int8 | Self::Int8Scaled => 1,
            Self::Int32 | Self::Float32 => 4,
        }
    }

    /// Whether a model of this precision runs the wide kernels, which bind
    /// the fixed-point acceptance table and a `(beta_fixed, cut)` per rung.
    const fn wide(self) -> bool {
        matches!(self, Self::Int32 | Self::Int8Scaled)
    }

    /// Bytes per `delta_energy` entry (`new_sa_persistent`): one for the
    /// narrow representation, four for every other.
    const fn delta_bytes(self) -> usize {
        match self {
            Self::Binary | Self::Int8 => 1,
            Self::Int8Scaled | Self::Int32 | Self::Float32 => 4,
        }
    }

    /// Bytes of the dense coupling matrix of an `nodes`-node model: `nodes`
    /// rows of [`dense_row_elems`] elements. A unit model holds two `uint`
    /// bit planes per 32 columns (the negative and the nonzero couplings),
    /// every other precision one coefficient per cell
    /// (`sampler::upload_dense_inputs`).
    const fn dense_bytes(self, nodes: usize) -> usize {
        let elem_bytes = match self {
            Self::Binary | Self::Int32 | Self::Float32 => 4,
            Self::Int8 | Self::Int8Scaled => 1,
        };
        nodes
            .saturating_mul(dense_row_elems(self, nodes))
            .saturating_mul(elem_bytes)
    }
}

/// Where a model's spin state and couplings live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// Spin state in threadgroup memory.
    Threadgroup,
    /// Spin state past the threadgroup cap in a device buffer.
    Spill,
    /// Dense `N * N` coupling matrix.
    Dense,
}

impl Storage {
    /// The tier name in CUDA's JSON: `local`, `global`, `dense` for SA, and
    /// `shared`, `spill`, `dense` for Gibbs and MSA.
    #[must_use]
    pub const fn name(self, kernel: Kernel) -> &'static str {
        match (kernel, self) {
            (Kernel::Sa, Self::Threadgroup) => "local",
            (Kernel::Sa, Self::Spill) => "global",
            (Kernel::Gibbs | Kernel::Msa, Self::Threadgroup) => "shared",
            (Kernel::Gibbs | Kernel::Msa, Self::Spill) => "spill",
            (_, Self::Dense) => "dense",
        }
    }
}

/// The size of one model, as the footprint formulas see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelShape {
    /// Spin count.
    pub nodes: usize,
    /// Coupling count (each edge appears twice in CSR).
    pub edges: usize,
    /// Largest number of neighbours of any node.
    pub max_degree: usize,
    /// Coefficient type on CSR storage.
    pub precision: Precision,
    /// Coefficient type of the dense coupling matrix. It differs from
    /// [`Self::precision`] where the two layouts differ: a unit multi-spin
    /// model keeps one-byte CSR rows and a bit matrix, and a wide model
    /// whose CSR rows must stay `int` can hold an `int8_t` matrix. The
    /// `(Int32, Binary)` pair still prices a shape that pairs the two.
    pub dense_precision: Precision,
    /// Entries in the beta schedule.
    pub betas: usize,
    /// Reads per model, before rounding up to a whole SIMD group.
    pub reads: usize,
}

/// Bytes a model needs in one storage tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    /// The chosen tier.
    pub storage: Storage,
    /// Bytes that exist once per model.
    pub per_instance_bytes: usize,
    /// Bytes that exist once per kernel, whatever the model count.
    pub shared_bytes: usize,
}

impl Footprint {
    /// Bytes for `instances` models at once, held in `batches` batches that
    /// each allocate the shared buffers.
    #[must_use]
    pub fn total(&self, instances: usize, batches: usize) -> usize {
        self.per_instance_bytes
            .saturating_mul(instances)
            .saturating_add(self.shared_bytes.saturating_mul(batches))
    }
}

/// Threads per cluster anneal: one threadgroup of this size runs each anneal.
pub const CLUSTER_THREADS: usize = 512;

/// Bytes of per-thread state per cluster anneal (two `uint` of random state
/// per thread, as the CUDA layout counts it).
const CLUSTER_THREAD_STATE_BYTES: usize = 8;

/// Device bytes per node and anneal: the `parent` and `acc` ints (4 bytes
/// each) and one spin byte. Metal keeps all three in device buffers, one
/// region per anneal, so none counts against threadgroup memory.
const CLUSTER_ANNEAL_BYTES_PER_NODE: usize = 9;

/// Slots of one cluster ELL row of `width` couplings: whole four-slot groups,
/// one `int4` each.
#[must_use]
pub fn cluster_ell_slots(width: usize) -> usize {
    width.div_ceil(4).saturating_mul(4)
}

/// Sizes of the prepared cluster arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterShape {
    /// Number of nodes.
    pub nodes: usize,
    /// Number of four-node tiles.
    pub tiles: usize,
    /// Number of pair links.
    pub links: usize,
    /// Maximum nonzero residual degree.
    pub weak_width: usize,
    /// Maximum nonzero original degree.
    pub all_width: usize,
    /// Number of contiguous color ranges.
    pub colors: usize,
}

/// Device memory of the Otsuka cluster solver for `shape`.
///
/// `shared_bytes` counts the uploaded arrays that every anneal reads: tiles,
/// gauges, pairs, both ELL tables (rows of [`cluster_ell_slots`]), colour
/// offsets, fields, and the two weight arrays, plus the 4-byte descent flag. Each empty upload
/// reserves one element. Permutations
/// and the original graph stay on the host. `per_instance_bytes` counts the
/// device regions of one anneal: `parent`, `acc`, the spins, and the
/// per-thread random state. The tier is [`Storage::Spill`] because no anneal
/// state lives in threadgroup memory. The CUDA pool allowance, the CUDA
/// shared-memory constants, and the shared-memory refusal do not apply on
/// Metal. The caller passes `batches = 1` to [`Footprint::total`].
#[must_use]
pub fn cluster_footprint(shape: ClusterShape) -> Footprint {
    let n = shape.nodes;
    let t = shape.tiles;
    let p = shape.links;
    let int_bytes = |count: usize| count.max(1).saturating_mul(4);
    let mut uploads = 0_usize;
    for count in [
        t.saturating_mul(4),
        p.saturating_mul(2),
        n.saturating_mul(cluster_ell_slots(shape.weak_width)),
        n.saturating_mul(cluster_ell_slots(shape.all_width)),
        shape.colors.saturating_add(1),
        n,
        t,
        p,
    ] {
        uploads = uploads.saturating_add(int_bytes(count));
    }
    // One gauge byte per tile position, then the `int` flag that a final
    // descent pass sets when a spin flips.
    uploads = uploads
        .saturating_add(t.saturating_mul(4).max(1))
        .saturating_add(4);
    Footprint {
        storage: Storage::Spill,
        per_instance_bytes: n
            .saturating_mul(CLUSTER_ANNEAL_BYTES_PER_NODE)
            .saturating_add(CLUSTER_THREADS.saturating_mul(CLUSTER_THREAD_STATE_BYTES)),
        shared_bytes: uploads,
    }
}

/// Device bytes for independent constrained loop chains, as the CUDA
/// `flow_loop_footprint`. `shared_bytes` counts signed incidence, endpoints,
/// labels, costs, targets, and short cycles. `per_instance_bytes` counts one
/// replica's spins, running charges, three BFS arrays, scores, validation
/// flag, and the Metal stop flag that carries a replica across per-pass
/// command buffers. The CUDA pool allowance does not apply on Metal. The
/// caller passes the replica count and `batches = 1` to [`Footprint::total`].
/// Products saturate so an oversized launch cannot wrap into admission.
#[must_use]
pub fn flow_loop_footprint(links: usize, vertices: usize, cycles: usize) -> Footprint {
    Footprint {
        storage: Storage::Spill,
        per_instance_bytes: links
            .saturating_add(vertices.saturating_mul(16))
            .saturating_add(24),
        shared_bytes: links
            .saturating_mul(17)
            .saturating_add(vertices.saturating_mul(20))
            .saturating_add(cycles.saturating_mul(20).max(4)),
    }
}

/// Device bytes for independent dipolar string searches, as the CUDA
/// `dipolar_footprint`. `shared_bytes` counts the fields and the dense matrix
/// (`i64`) and the topology (`i32`). `per_instance_bytes` counts one replica's
/// start, best, and terminal spins, two `i64` scores, the `i32` search flag,
/// and per proposal one raw state, one `i64` score, 24 `i32` move links, and
/// the `i32` length and decision. The CUDA pool allowance does not apply on
/// Metal. The caller passes the replica count and `batches = 1` to
/// [`Footprint::total`]. Products saturate so an oversized launch cannot wrap
/// into admission.
#[must_use]
pub fn dipolar_footprint(nodes: usize, proposals: usize) -> Footprint {
    let n = nodes;
    Footprint {
        storage: Storage::Dense,
        per_instance_bytes: n
            .saturating_mul(3)
            .saturating_add(20)
            .saturating_add(proposals.max(1).saturating_mul(n.saturating_add(112))),
        shared_bytes: n
            .saturating_mul(n)
            .saturating_add(n)
            .saturating_mul(8)
            .saturating_add(n.saturating_mul(4).saturating_add(16).saturating_mul(4)),
    }
}

/// Why a model does not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CapacityError {
    /// More nodes than the 32-bit kernel indexing can address.
    #[error("{max} nodes is the most a kernel can index")]
    Nodes {
        /// Largest admitted node count.
        max: usize,
    },
    /// The models in flight need more than the usable memory.
    #[error("{needed} bytes needed; {usable} bytes usable")]
    Memory {
        /// Bytes the models in flight need.
        needed: usize,
        /// Usable bytes after the headroom.
        usable: usize,
    },
    /// One buffer exceeds the device's single-buffer limit.
    #[error("a {needed} byte buffer exceeds the {max} byte buffer limit")]
    Buffer {
        /// Size of the largest buffer.
        needed: usize,
        /// The device limit.
        max: usize,
    },
    /// An index the kernel computes in 32 bits would pass its range.
    #[error("{entries} entries exceed the {max} a 32-bit kernel index addresses")]
    Index {
        /// Entries the largest index addresses.
        entries: usize,
        /// The most the index addresses.
        max: usize,
    },
    /// The job asks for more reads than every tier that admits its degree
    /// serves (`sampler::max_storage_reads`).
    #[error("{reads} reads exceed the {max} reads this model's storage serves")]
    Reads {
        /// Reads the job asks for.
        reads: usize,
        /// The most reads an admitting tier serves.
        max: usize,
    },
    /// The degree exceeds what every admitting tier supports.
    #[error("degree above {max} is not supported")]
    Degree {
        /// Largest admitted degree.
        max: usize,
    },
}

/// Models whose buffers exist at once.
///
/// SA and Gibbs return `STREAM_IN_FLIGHT` times `batch_size_for_reads`:
/// the stream keeps that many batches in flight, and its cap on the problems
/// of one batch never passes `batch_size_for_reads`
/// (`streaming::form_and_commit` and `sampler::one_sweep_problem_cap`). The
/// footprint of one model times this count therefore bounds the stream's
/// batches in flight. MSA returns the resident runner's bound on
/// queued, preparing, and ready jobs (`PREP_BOUND`, "At most 40 jobs" in
/// `src/resident.rs`).
#[must_use]
pub fn instances(kernel: Kernel, reads: usize) -> usize {
    match kernel {
        Kernel::Sa | Kernel::Gibbs => STREAM_IN_FLIGHT * batch_size_for_reads(kernel, reads),
        Kernel::Msa => crate::resident::PREP_BOUND,
    }
}

/// Batches whose shared buffers exist at once: `STREAM_IN_FLIGHT` for the
/// SA and Gibbs streams, each with its own colour list and wide table,
/// and 1 for the multi-spin batch path, which runs one batch at a time
/// beside the resident slot pools (`resident::run_fallback`).
#[must_use]
pub fn batches_in_flight(kernel: Kernel) -> usize {
    match kernel {
        Kernel::Sa | Kernel::Gibbs => STREAM_IN_FLIGHT,
        Kernel::Msa => 1,
    }
}

/// One tier's buffers: the size of each per-model buffer and of each shared
/// buffer. Each buffer the kernel allocates appears exactly once.
struct Sizes {
    /// Each per-model buffer, in bytes.
    per_instance: Vec<usize>,
    /// Each buffer shared by all models, in bytes.
    shared: Vec<usize>,
    /// On the wide tier, one model's rung pairs in the acceptance buffer,
    /// which also holds the batch's one table: a buffer of
    /// `WIDE_TABLE_BYTES + accept_rungs * models`.
    accept_rungs: Option<usize>,
}

impl Sizes {
    /// Bytes that exist once per model.
    fn per_instance_total(&self) -> usize {
        sum(&self.per_instance).saturating_add(self.accept_rungs.unwrap_or(0))
    }

    /// Bytes that exist once per batch.
    fn shared_total(&self) -> usize {
        sum(&self.shared).saturating_add(if self.accept_rungs.is_some() {
            WIDE_TABLE_BYTES
        } else {
            0
        })
    }
}

/// Whether `storage` admits `shape` on `kernel`.
fn admits(kernel: Kernel, storage: Storage, shape: &ModelShape) -> bool {
    let msa_sparse_degree = || match shape.precision {
        Precision::Binary => MSA_UNIT_MAX_DEGREE,
        Precision::Int8 => MSA_UNIT_MAX_DEG,
        Precision::Int8Scaled | Precision::Int32 | Precision::Float32 => usize::MAX,
    };
    match storage {
        Storage::Threadgroup => {
            shape.nodes <= crate::sampler::kernel_max_nodes(kernel)
                && (kernel != Kernel::Msa || shape.max_degree <= msa_sparse_degree())
        }
        Storage::Spill => kernel != Kernel::Msa || shape.max_degree <= msa_sparse_degree(),
        // A dense matrix has no row-length limit, so it admits any degree.
        // Multi-spin dense storage requires `2..=MSA_DENSE_MAX_NODES`.
        Storage::Dense => kernel != Kernel::Msa || (2..=MSA_DENSE_MAX_NODES).contains(&shape.nodes),
    }
}

/// Largest entry index a kernel computes in `uint`.
const MAX_UINT_INDEX: usize = u32::MAX as usize;
/// Largest value of an `int` CSR offset or `row_ptr` entry.
const MAX_INT_OFFSET: usize = i32::MAX as usize;
/// `uint` words of one RNG stream.
const RNG_WORDS_PER_STREAM: usize = RNG_BYTES_PER_STREAM / 4;

/// Refuse `problems` problems of `shape` on `storage` when an index that
/// `kernel` computes in 32 bits would pass its range.
///
/// The indices, from the kernels and from `sampler::upload_inputs`:
///
/// - SA: entry `i` of thread `t` is `i * num_threads + t` in the global and
///   dense builds, and `thread * N` in the local build, so every tier bounds
///   `samples * N`.
/// - Gibbs: the chromatic builds index the RNG streams as
///   `(sample * 256 + thread) * 4`. The shared and dense builds also index
///   the spins as `sample * N`; the spill build addresses them in 64 bits.
/// - Multi-spin: each threadgroup's words are `threadgroup * N`, with one
///   threadgroup per problem and 32-read word, and the packed output is
///   `(problem * reads + read) * packed_size + byte`.
/// - Dense: a row of one problem's matrix is `row * row_elems`.
/// - CSR: `row_ptr` and the per-problem offsets are `int`. Every kernel tiles
///   the couplings per problem. SA and Gibbs also tile the structure; the
///   multi-spin kernel reads one copy of it.
///
/// # Errors
///
/// [`CapacityError::Index`] naming the largest index that does not fit.
pub(crate) fn check_indices(
    kernel: Kernel,
    storage: Storage,
    shape: &ModelShape,
    problems: usize,
) -> Result<(), CapacityError> {
    let n = shape.nodes.max(1);
    let reads = simd_rounded_reads(shape.reads);
    let samples = problems.saturating_mul(reads);
    let mut uint = vec![match kernel {
        Kernel::Sa => samples.saturating_mul(n),
        Kernel::Gibbs => samples
            .saturating_mul(GIBBS_GROUP_THREADS)
            .saturating_mul(RNG_WORDS_PER_STREAM),
        Kernel::Msa => problems.saturating_mul(reads / MSA_LANES).saturating_mul(n),
    }];
    if kernel == Kernel::Gibbs && storage != Storage::Spill {
        uint.push(samples.saturating_mul(n));
    }
    if kernel == Kernel::Msa {
        uint.push(samples.saturating_mul(n.div_ceil(8)));
    }
    let mut int = Vec::new();
    if storage == Storage::Dense {
        uint.push(n.saturating_mul(dense_row_elems(shape.dense_precision, n)));
        if kernel == Kernel::Msa {
            // `by_replica` indexes per-problem offsets in 32 bits (`node_words * replicas`);
            // the outer per-problem offset uses 64-bit `ulong` in `kernels/msa_dense.metal`.
            uint.push(n.div_ceil(32).saturating_mul(reads));
        }
    } else {
        // The couplings are tiled per problem on every kernel; the multi-spin
        // kernel shares one `row_ptr`.
        int.push(problems.saturating_mul(shape.edges.saturating_mul(2).max(1)));
        let structures = if kernel == Kernel::Msa { 1 } else { problems };
        int.push(structures.saturating_mul(n.saturating_add(1)));
    }
    let over = |entries: &[usize], max: usize| {
        entries
            .iter()
            .copied()
            .filter(|&e| e > max)
            .max()
            .map(|entries| CapacityError::Index { entries, max })
    };
    match over(&uint, MAX_UINT_INDEX).or_else(|| over(&int, MAX_INT_OFFSET)) {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Elements of one row of an `n`-node dense matrix: the two `uint` bit
/// planes per 32 columns of a unit model, else one coefficient per column
/// (`sampler::dense_row_elems`).
const fn dense_row_elems(precision: Precision, n: usize) -> usize {
    match precision {
        Precision::Binary => 2 * n.div_ceil(32),
        _ => n,
    }
}

/// Output buffers every kernel writes per model: packed samples and one
/// `i32` energy per read (`encode_batch`).
fn output_buffers(shape: &ModelShape) -> [usize; 2] {
    let reads = simd_rounded_reads(shape.reads);
    [
        reads.saturating_mul(shape.nodes.div_ceil(8).max(1)),
        reads.saturating_mul(4),
    ]
}

/// CSR buffers of one model: `row_ptr` and `col_ind` (4 bytes each entry),
/// then couplings and fields at the precision's width (`upload_inputs`).
fn csr_buffers(shape: &ModelShape) -> [usize; 4] {
    let nnz = shape.edges.saturating_mul(2).max(1);
    let width = shape.precision.coef_bytes();
    [
        shape.nodes.saturating_add(1).saturating_mul(4),
        nnz.saturating_mul(4),
        nnz.saturating_mul(width),
        shape.nodes.saturating_mul(width),
    ]
}

/// Bytes of one rung's `f32` beta.
const BETA_BYTES: usize = 4;

/// Bytes of one rung's `(beta_fixed, cut)` pair of `i64` on the wide tier
/// (`wide_tables::wide_accept_buffer`).
const RUNG_PAIR_BYTES: usize = 16;

/// Bytes of the fixed-point acceptance table one wide batch binds once.
const WIDE_TABLE_BYTES: usize = crate::wide_tables::NEGLOG_LEN * 8;

/// Bytes of the one wide acceptance buffer of `slots` ladders of `rungs`
/// rungs: the table followed by every rung's pair. `None` on overflow.
pub(crate) fn wide_accept_bytes(slots: usize, rungs: usize) -> Option<usize> {
    slots
        .checked_mul(rungs)?
        .checked_mul(RUNG_PAIR_BYTES)?
        .checked_add(WIDE_TABLE_BYTES)
}

/// Bytes of the beta buffer of `slots` ladders of `rungs` rungs. `None` on
/// overflow.
fn beta_buffer_bytes(slots: usize, rungs: usize) -> Option<usize> {
    slots.checked_mul(rungs)?.checked_mul(BETA_BYTES)
}

/// Device bytes of `slots` ladders of `rungs` rungs each: the beta buffer,
/// and, when the selected pipeline binds it, the wide acceptance buffer.
/// `None` on overflow.
pub(crate) fn ladder_bytes(slots: usize, rungs: usize, accept_table: bool) -> Option<usize> {
    let beta = beta_buffer_bytes(slots, rungs)?;
    if accept_table {
        beta.checked_add(wide_accept_bytes(slots, rungs)?)
    } else {
        Some(beta)
    }
}

/// Host bytes that building `slots` ladders of `rungs` rungs holds at once:
/// the uploaded ladders and table of [`ladder_bytes`], and the `f64` ladder
/// and its `f32` copy of the one problem under construction.
pub(crate) fn ladder_staging_bytes(
    slots: usize,
    rungs: usize,
    accept_table: bool,
) -> Option<usize> {
    ladder_bytes(slots, rungs, accept_table)?.checked_add(rungs.checked_mul(8 + 4)?)
}

/// Refuse `slots` ladders of `rungs` rungs, before any ladder is built,
/// when their host staging passes `budget_bytes` or one of their two device
/// buffers passes `max_buffer_bytes`. `accept_table` is whether the selected
/// pipeline binds the wide acceptance buffer. Every wide pipeline does
/// except the weighted multi-spin [`MsaLane::F32`] builds.
///
/// # Errors
///
/// - [`CapacityError::Memory`] with the staging bytes, saturated on
///   overflow.
/// - [`CapacityError::Buffer`] with the larger buffer: the beta buffer, or
///   with `accept_table` the table and every rung pair in one buffer.
pub(crate) fn check_ladders(
    slots: usize,
    rungs: usize,
    accept_table: bool,
    budget_bytes: usize,
    max_buffer_bytes: usize,
) -> Result<(), CapacityError> {
    // An overflowing count passes every budget.
    match ladder_staging_bytes(slots, rungs, accept_table) {
        Some(needed) if needed <= budget_bytes => {}
        needed => {
            return Err(CapacityError::Memory {
                needed: needed.unwrap_or(usize::MAX),
                usable: budget_bytes,
            })
        }
    }
    // Staging covers both buffers, so neither overflows here.
    let beta = beta_buffer_bytes(slots, rungs).unwrap_or(usize::MAX);
    let accept = if accept_table {
        wide_accept_bytes(slots, rungs).unwrap_or(usize::MAX)
    } else {
        0
    };
    let largest = beta.max(accept);
    if largest > max_buffer_bytes {
        return Err(CapacityError::Buffer {
            needed: largest,
            max: max_buffer_bytes,
        });
    }
    Ok(())
}

/// Buffers every kernel shares: the colour-class node list
/// (`build_cached_topology`). A wide batch's acceptance table shares one
/// buffer with every model's rung pairs ([`Sizes::accept_rungs`]).
fn common_shared(shape: &ModelShape) -> Vec<usize> {
    vec![shape.nodes.saturating_mul(4)]
}

/// Bytes of one model's kernel seed in the batch's seed buffer
/// (`encode_batch`): one `u32` per problem.
const SEED_BYTES: usize = 4;

/// The `f32` beta ladder of one model (`encode_batch`).
fn beta_ladder_bytes(shape: &ModelShape) -> usize {
    shape.betas.saturating_mul(BETA_BYTES)
}

/// One model's `(beta_fixed, cut)` pairs on the wide tier, which follow the
/// acceptance table in its buffer. `None` off the wide tier.
fn accept_rungs(shape: &ModelShape) -> Option<usize> {
    shape
        .precision
        .wide()
        .then(|| shape.betas.saturating_mul(RUNG_PAIR_BYTES))
}

/// Bytes of one model's ladder in the slot that holds it: the `f32` beta of
/// each rung, and on the wide tier each rung's `(beta_fixed, cut)` pair in
/// the acceptance buffer. Every tier charges them per model.
#[must_use]
pub(crate) fn rung_bytes(shape: &ModelShape) -> usize {
    beta_ladder_bytes(shape).saturating_add(accept_rungs(shape).unwrap_or(0))
}

/// Carry-over buffers of one model on CSR storage (`csr`) or the dense
/// tier. They hold the spin state of every node, so they already cover the
/// nodes past the threadgroup cap.
fn persistent_buffers(kernel: Kernel, shape: &ModelShape, csr: bool) -> Vec<usize> {
    match kernel {
        Kernel::Sa => sa_persistent(shape).to_vec(),
        Kernel::Gibbs => gibbs_persistent(shape).to_vec(),
        Kernel::Msa if csr => msa_persistent(
            shape,
            shape.precision.wide() || shape.precision == Precision::Float32,
        ),
        Kernel::Msa => msa_dense_persistent(shape).to_vec(),
    }
}

/// Dense-matrix MSA carry-over buffers of one model
/// (`new_msa_dense_persistent`): `persistent_state` (one `uint` per word and
/// spin) and the transposed `by_replica` view (one `uint` per 32-spin block
/// and replica). Draws are keyed hashes, so no RNG streams persist.
fn msa_dense_persistent(shape: &ModelShape) -> [usize; 2] {
    let reads = simd_rounded_reads(shape.reads);
    let words = reads / MSA_LANES;
    [
        words.saturating_mul(shape.nodes.max(1)).saturating_mul(4),
        shape
            .nodes
            .div_ceil(32)
            .max(1)
            .saturating_mul(reads)
            .saturating_mul(4),
    ]
}

/// SA carry-over buffers of one model (`new_sa_persistent`): packed spins,
/// `delta_energy` per spin, the RNG stream and sit-out node, and the running
/// energy, per read.
fn sa_persistent(shape: &ModelShape) -> [usize; 4] {
    let reads = simd_rounded_reads(shape.reads);
    [
        reads.saturating_mul(shape.nodes.div_ceil(8).max(1)),
        reads
            .saturating_mul(shape.nodes.max(1))
            .saturating_mul(shape.precision.delta_bytes()),
        sa_rng_buffer_bytes(reads),
        reads.saturating_mul(4),
    ]
}

/// Gibbs carry-over buffers of one model (`new_gibbs_persistent`, chromatic
/// layout): one unpacked byte per spin per sample, and one RNG stream per
/// thread of each sample's threadgroup.
fn gibbs_persistent(shape: &ModelShape) -> [usize; 2] {
    let reads = simd_rounded_reads(shape.reads);
    [
        reads.saturating_mul(shape.nodes.max(1)),
        reads
            .saturating_mul(GIBBS_GROUP_THREADS)
            .saturating_mul(RNG_BYTES_PER_STREAM),
    ]
}

/// MSA carry-over buffers of one model (`new_msa_persistent`): one `uint`
/// per word and spin, and one RNG stream per word and thread unless the
/// acceptance draws are `keyed` hashes (the sparse wide entry and the sparse
/// Float32 entry), which keep no stream past the initial spins.
fn msa_persistent(shape: &ModelShape, keyed: bool) -> Vec<usize> {
    let words = simd_rounded_reads(shape.reads) / MSA_LANES;
    let mut buffers = vec![words.saturating_mul(shape.nodes.max(1)).saturating_mul(4)];
    if !keyed {
        buffers.push(
            words
                .saturating_mul(MSA_THREADS)
                .saturating_mul(RNG_BYTES_PER_STREAM),
        );
    }
    buffers
}

/// Conservative upper bound on the weighted/float MSA layout buffer
/// (`WeightedLayout::words`, buffer 29): four header `i32`s plus one split
/// per colour class, bounded by greedy colouring's `min(max_degree + 1, nodes)`.
fn msa_weighted_layout_bytes(shape: &ModelShape) -> usize {
    let colours = shape.max_degree.saturating_add(1).min(shape.nodes).max(1);
    colours.saturating_add(4).saturating_mul(4)
}

/// Threadgroup-tier sizes. SA and Gibbs tile the CSR structure per model;
/// MSA keeps one untiled copy, which counts as shared, plus the layout buffer
/// on the weighted integer and Float32 lanes.
fn threadgroup_sizes(kernel: Kernel, shape: &ModelShape) -> Sizes {
    let csr = csr_buffers(shape);
    let mut per_instance = Vec::new();
    per_instance.extend(output_buffers(shape));
    per_instance.extend([beta_ladder_bytes(shape), SEED_BYTES]);
    let mut shared = common_shared(shape);
    if kernel == Kernel::Msa {
        // Charge the full sparse coupling bytes even if the pool reuses a
        // buffer. This bounds the job's additional allocation from above.
        per_instance.extend(&csr[2..]);
        shared.extend(&csr[..2]);
        if shape.precision.wide() || shape.precision == Precision::Float32 {
            shared.push(msa_weighted_layout_bytes(shape));
        }
    } else {
        per_instance.extend(csr);
    }
    per_instance.extend(persistent_buffers(kernel, shape, true));
    Sizes {
        per_instance,
        shared,
        accept_rungs: accept_rungs(shape),
    }
}

/// Spill-tier sizes. The weighted multi-spin kernel keeps the words of the
/// `nodes - K` nodes past its threadgroup cap `K` in their slots of the
/// carry-over buffer (`persistent_state`, one `uint` per word and spin),
/// which the threadgroup tier already counts, so the spill tier allocates
/// the same buffers and adds none (`sampler::encode_batch_storage`). The SA
/// global build likewise works in place in its carry-over buffers
/// ([`sa_persistent`]): packed spins and `delta_energy` for every node of
/// every read. The Gibbs spill build keeps the spins past its prefix in the
/// carry-over spin buffer ([`gibbs_persistent`]), one byte per spin per
/// read, so it too adds no buffer.
fn spill_sizes(kernel: Kernel, shape: &ModelShape) -> Sizes {
    threadgroup_sizes(kernel, shape)
}

/// Dense-tier sizes: the coupling matrix at [`ModelShape::dense_precision`]
/// ([`Precision::dense_bytes`]) replaces the CSR structure and couplings.
/// The fields, the outputs, and the carry-over buffers remain, at the same
/// precision. The multi-spin and Gibbs kernels also share one colour start
/// and one count per node.
fn dense_sizes(kernel: Kernel, shape: &ModelShape) -> Sizes {
    let dense = ModelShape {
        precision: shape.dense_precision,
        ..*shape
    };
    let mut per_instance = vec![
        dense.precision.dense_bytes(dense.nodes),
        dense.nodes.saturating_mul(dense.precision.coef_bytes()),
    ];
    per_instance.extend(output_buffers(&dense));
    per_instance.extend([beta_ladder_bytes(&dense), SEED_BYTES]);
    per_instance.extend(persistent_buffers(kernel, &dense, false));
    let mut shared = common_shared(&dense);
    if kernel != Kernel::Sa {
        // The colour start and count arrays: a complete model has one
        // colour per node (`sampler::encode_batch_storage`).
        shared.extend([dense.nodes.saturating_mul(4); 2]);
    }
    Sizes {
        per_instance,
        shared,
        accept_rungs: accept_rungs(&dense),
    }
}

/// Largest single buffer: each per-model buffer counted for the `tiling`
/// models one batch buffer holds, each shared buffer on its own, and the
/// wide acceptance buffer as its table plus the rung pairs of `tiling`
/// models.
fn largest_buffer(sizes: &Sizes, tiling: usize) -> usize {
    let per_instance = sizes.per_instance.iter().map(|&b| b.saturating_mul(tiling));
    let accept = sizes
        .accept_rungs
        .map(|rungs| WIDE_TABLE_BYTES.saturating_add(rungs.saturating_mul(tiling)));
    per_instance
        .chain(sizes.shared.iter().copied())
        .chain(accept)
        .max()
        .unwrap_or(0)
}

/// Models that share one `MTLBuffer` of per-model data.
///
/// All three kernels size a buffer for one batch of
/// [`batch_size_for_reads`] models: SA and Gibbs through `num_problems` in
/// `encode_batch_inner` (`src/sampler.rs`), and MSA through the slot pool
/// capacity (`SlotPool::new`, `src/slots.rs`, whose per-slot regions are
/// `capacity * size`), which `src/resident.rs` sets to `batch_size_for_reads`
/// for each of its two pools. [`instances`] counts both batches in flight.
fn models_per_buffer(kernel: Kernel, reads: usize) -> usize {
    batch_size_for_reads(kernel, reads)
}

/// Choose the cheapest tier that admits `shape` and fits `limits`.
///
/// Tiers are tried from cheapest to dearest by per-model bytes; ties go to
/// the earlier tier in the order threadgroup, spill, dense. The first tier
/// that passes both checks is returned. When none passes, the error is the
/// cheapest tier's.
///
/// # Errors
///
/// - [`CapacityError::Nodes`] when `shape.nodes` exceeds [`MAX_NODES`].
/// - [`CapacityError::Buffer`] when `2 * shape.edges` exceeds `u32::MAX`, the
///   most `col_ind` entries 32-bit indexing addresses. It reports the
///   `col_ind` bytes needed and the bytes `u32::MAX` entries occupy.
/// - [`CapacityError::Degree`] when no tier admits the degree.
/// - [`CapacityError::Reads`] when every tier that admits the degree serves
///   fewer reads than `shape.reads` (`sampler::max_storage_reads`).
/// - [`CapacityError::Index`] when one model passes a 32-bit index of the
///   tier (`check_indices`). Of the per-tier checks this runs first; the
///   node and `col_ind` bounds above run before any tier.
/// - [`CapacityError::Memory`] when `total(instances, batches_in_flight)`
///   exceeds
///   `limits.usable_bytes()`.
/// - [`CapacityError::Buffer`] when the largest buffer exceeds
///   `limits.max_buffer_bytes`. A per-model buffer counts for the
///   `models_per_buffer` models it holds; a shared buffer counts once.
pub fn footprint(
    kernel: Kernel,
    shape: &ModelShape,
    limits: &DeviceLimits,
) -> Result<Footprint, CapacityError> {
    footprint_in(
        kernel,
        shape,
        limits,
        &[Storage::Threadgroup, Storage::Spill, Storage::Dense],
    )
}

/// [`footprint`] for a graph: the tier choice of [`footprint`], except that a
/// graph that is not a dense candidate (a repeated coupler, see
/// `topology::dense_candidate`) never takes [`Storage::Dense`], and a
/// multi-spin model routes by calibrated density and per-instance footprint
/// ([`route_msa_storage`]).
///
/// The pair scan runs only when routing picks dense storage, so a sparse model
/// pays nothing for it. `shape` must describe `graph`.
///
/// # Errors
///
/// The errors of [`footprint`]. A non-candidate uses the sparse tiers and
/// returns their error, including [`CapacityError::Degree`],
/// [`CapacityError::Memory`], or [`CapacityError::Buffer`].
#[cfg(test)]
pub fn routed_footprint(
    kernel: Kernel,
    graph: &IsingGraph,
    shape: &ModelShape,
    limits: &DeviceLimits,
) -> Result<Footprint, CapacityError> {
    routed_on(
        kernel,
        graph,
        shape,
        limits,
        &[Storage::Threadgroup, Storage::Spill, Storage::Dense],
    )
}

/// [`footprint`] for a graph, over only the tiers in [`runnable_storages`]:
/// the tier and bytes the sampler's batch path allocates, which its admission
/// checks before any buffer exists. A graph that is not a dense candidate
/// (a repeated coupler, see `topology::dense_candidate`) never takes
/// [`Storage::Dense`], and a multi-spin model routes by calibrated density and
/// per-instance footprint ([`route_msa_storage`]).
///
/// # Errors
///
/// The errors of [`footprint`]. A non-candidate uses the sparse tiers and
/// returns their error, including [`CapacityError::Degree`],
/// [`CapacityError::Memory`], or [`CapacityError::Buffer`].
pub fn routed_runnable_footprint(
    kernel: Kernel,
    graph: &IsingGraph,
    shape: &ModelShape,
    limits: &DeviceLimits,
) -> Result<Footprint, CapacityError> {
    routed_on(kernel, graph, shape, limits, runnable_storages(kernel))
}

/// The routing of [`routed_runnable_footprint`] over `tiers`: the cheapest tier that
/// fits, except that a graph that is not a dense candidate takes the
/// cheapest of the other tiers.
fn routed_on(
    kernel: Kernel,
    graph: &IsingGraph,
    shape: &ModelShape,
    limits: &DeviceLimits,
    tiers: &[Storage],
) -> Result<Footprint, CapacityError> {
    route(kernel, shape, MsaLane::I32, limits, tiers, || {
        crate::topology::dense_candidate(graph)
    })
}

/// Preferred sparse MSA tier for `shape` among `sparse_tiers` (`Threadgroup`
/// then `Spill`).
fn fallback_sparse_tier(shape: &ModelShape, sparse_tiers: &[Storage]) -> Storage {
    for tier in [Storage::Threadgroup, Storage::Spill] {
        if sparse_tiers.contains(&tier) && admits(Kernel::Msa, tier, shape) {
            return tier;
        }
    }
    sparse_tiers
        .first()
        .copied()
        .unwrap_or(Storage::Threadgroup)
}

/// Storage tier selected for an MSA model by calibrated density and memory
/// footprint (`2 <= nodes <= MSA_DENSE_MAX_NODES`).
///
/// 1. Excludes [`Storage::Dense`] when `nodes < 2`, `nodes > MSA_DENSE_MAX_NODES`,
///    or `Storage::Dense` is absent from `tiers`.
/// 2. Computes `density = edges / (nodes * (nodes - 1) / 2)`.
/// 3. Prefers [`Storage::Dense`] when `nodes >= MSA_DENSE_MIN_NODES` and
///    `density >= msa_dense_speed_crossover(shape.dense_precision)` and dense
///    fits memory, buffer, and index limits (falling back to sparse when dense
///    does not fit).
/// 4. Otherwise keeps sparse (`Threadgroup` then `Spill`), falling back to
///    [`Storage::Dense`] only when dense fits and no sparse tier fits. If
///    `tiers` contains no valid tier for `shape` (for example, `tiers` is empty
///    or dense-only outside `2..=MSA_DENSE_MAX_NODES`), returns
///    [`Storage::Threadgroup`] as a default sentinel; fallible callers use
///    `route` to reject invalid tier sets.
#[must_use]
pub fn route_msa_storage(
    shape: &ModelShape,
    msa_lane: MsaLane,
    limits: &DeviceLimits,
    tiers: &[Storage],
) -> Storage {
    let has_dense = tiers.contains(&Storage::Dense);
    let dense_in_bounds = shape.nodes >= 2 && shape.nodes <= MSA_DENSE_MAX_NODES;
    let sparse_tiers: Vec<Storage> = tiers
        .iter()
        .copied()
        .filter(|&tier| tier != Storage::Dense)
        .collect();
    if sparse_tiers.is_empty() {
        return if has_dense && dense_in_bounds {
            Storage::Dense
        } else {
            Storage::Threadgroup
        };
    }
    let sparse_fp = lane_footprint_in(Kernel::Msa, shape, msa_lane, limits, &sparse_tiers);
    let sparse_choice = || {
        sparse_fp.as_ref().map_or_else(
            |_| fallback_sparse_tier(shape, &sparse_tiers),
            |fp| fp.storage,
        )
    };
    if !has_dense || !dense_in_bounds {
        return sparse_choice();
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "nodes <= MSA_DENSE_MAX_NODES (46_340), so nodes * (nodes - 1) <= 2^31 < 2^53"
    )]
    let max_pairs = (shape.nodes as f64) * ((shape.nodes - 1) as f64) * 0.5;
    #[expect(
        clippy::cast_precision_loss,
        reason = "density ratio only guides storage routing"
    )]
    let density = (shape.edges as f64) / max_pairs;
    let dense_fp = lane_footprint_in(Kernel::Msa, shape, msa_lane, limits, &[Storage::Dense]);
    if shape.nodes >= MSA_DENSE_MIN_NODES
        && density >= msa_dense_speed_crossover(shape.dense_precision)
    {
        if dense_fp.is_ok() {
            return Storage::Dense;
        }
        return sparse_choice();
    }
    if dense_fp.is_ok() && sparse_fp.is_err() {
        return Storage::Dense;
    }
    sparse_choice()
}

/// The tier of `tiers` that `kernel` routes `shape` to, except that a model for
/// which `dense_candidate` is false takes the cheapest of the sparse tiers. The
/// pair scan runs only when routing chooses [`Storage::Dense`].
///
/// Multi-spin routes by calibrated density and memory footprint
/// ([`route_msa_storage`]). SA and Gibbs take the smallest footprint.
/// `msa_lane` prices the weighted multi-spin tiers ([`lane_footprint_in`]).
///
/// # Errors
///
/// The errors of [`footprint`].
pub(crate) fn route(
    kernel: Kernel,
    shape: &ModelShape,
    msa_lane: MsaLane,
    limits: &DeviceLimits,
    tiers: &[Storage],
    dense_candidate: impl FnOnce() -> bool,
) -> Result<Footprint, CapacityError> {
    if kernel == Kernel::Msa {
        if tiers.is_empty() {
            return lane_footprint_in(kernel, shape, msa_lane, limits, tiers);
        }
        let sparse: Vec<Storage> = tiers
            .iter()
            .copied()
            .filter(|&tier| tier != Storage::Dense)
            .collect();
        let preferred = route_msa_storage(shape, msa_lane, limits, tiers);
        if preferred == Storage::Dense {
            if dense_candidate() {
                return lane_footprint_in(kernel, shape, msa_lane, limits, &[Storage::Dense]);
            }
            return lane_footprint_in(kernel, shape, msa_lane, limits, &sparse);
        }
        if sparse.is_empty() && !(2..=MSA_DENSE_MAX_NODES).contains(&shape.nodes) {
            return Err(CapacityError::Nodes {
                max: MSA_DENSE_MAX_NODES,
            });
        }
        return lane_footprint_in(kernel, shape, msa_lane, limits, &sparse);
    }
    let chosen = lane_footprint_in(kernel, shape, msa_lane, limits, tiers)?;
    if chosen.storage == Storage::Dense && !dense_candidate() {
        let sparse: Vec<Storage> = tiers
            .iter()
            .copied()
            .filter(|&tier| tier != Storage::Dense)
            .collect();
        return lane_footprint_in(kernel, shape, msa_lane, limits, &sparse);
    }
    Ok(chosen)
}

/// The tiers a kernel of this crate runs. A kernel with no dense build would
/// upload CSR whatever tier [`footprint`] prices; a dense kernel adds its tier
/// here. Every kernel runs dense storage on the batch path
/// (`kernels/msa_dense.metal`, `kernels/sa_dense.metal`,
/// `kernels/gibbs_dense.metal`).
#[must_use]
pub const fn runnable_storages(kernel: Kernel) -> &'static [Storage] {
    match kernel {
        Kernel::Sa | Kernel::Gibbs | Kernel::Msa => {
            &[Storage::Threadgroup, Storage::Spill, Storage::Dense]
        }
    }
}

/// [`footprint`] over only the tiers in [`runnable_storages`]: the bytes the
/// sampler allocates, which its admission checks before any buffer exists.
///
/// # Errors
///
/// The errors of [`footprint`].
#[cfg(test)]
pub fn runnable_footprint(
    kernel: Kernel,
    shape: &ModelShape,
    limits: &DeviceLimits,
) -> Result<Footprint, CapacityError> {
    footprint_in(kernel, shape, limits, runnable_storages(kernel))
}

/// [`footprint`] over the tiers in `tiers`, in their cost order: the
/// sampler's admission when a path allocates only some tiers, such as the
/// multi-spin gates that run CSR storage alone.
///
/// # Errors
///
/// The errors of [`footprint`].
pub(crate) fn footprint_in(
    kernel: Kernel,
    shape: &ModelShape,
    limits: &DeviceLimits,
    tiers: &[Storage],
) -> Result<Footprint, CapacityError> {
    lane_footprint_in(kernel, shape, MsaLane::I32, limits, tiers)
}

/// [`footprint_in`] for a multi-spin batch whose admission resolved its
/// weighted lane. On every multi-spin tier (threadgroup, spill, and dense),
/// [`MsaLane::F32`] binds no acceptance table and no rung pairs. The other
/// kernels ignore `msa_lane`.
///
/// # Errors
///
/// The errors of [`footprint`].
pub(crate) fn lane_footprint_in(
    kernel: Kernel,
    shape: &ModelShape,
    msa_lane: MsaLane,
    limits: &DeviceLimits,
    tiers: &[Storage],
) -> Result<Footprint, CapacityError> {
    if shape.nodes > MAX_NODES {
        return Err(CapacityError::Nodes { max: MAX_NODES });
    }
    if shape.edges.saturating_mul(2) > MAX_NNZ {
        // `col_ind` indexes its entries with 32 bits, whatever the memory.
        return Err(CapacityError::Buffer {
            needed: shape.edges.saturating_mul(2 * COL_IND_ENTRY_BYTES),
            max: MAX_NNZ * COL_IND_ENTRY_BYTES,
        });
    }
    let tiling = models_per_buffer(kernel, shape.reads);
    let degree_tiers: Vec<Storage> = [Storage::Threadgroup, Storage::Spill, Storage::Dense]
        .into_iter()
        .filter(|&storage| tiers.contains(&storage) && admits(kernel, storage, shape))
        .collect();
    // Each tier serves its own read cap (`max_storage_reads`).
    let serves = |storage: Storage| shape.reads <= max_storage_reads(kernel, storage);
    if !degree_tiers.is_empty() && !degree_tiers.iter().any(|&storage| serves(storage)) {
        return Err(CapacityError::Reads {
            reads: shape.reads,
            max: degree_tiers
                .iter()
                .map(|&storage| max_storage_reads(kernel, storage))
                .max()
                .unwrap_or(0),
        });
    }
    let float_accept = kernel == Kernel::Msa && msa_lane == MsaLane::F32;
    let apply_lane = |sizes: Sizes| Sizes {
        accept_rungs: sizes.accept_rungs.filter(|_| !float_accept),
        ..sizes
    };
    let mut admitted: Vec<(Footprint, usize)> = [
        (
            Storage::Threadgroup,
            apply_lane(threadgroup_sizes(kernel, shape)),
        ),
        (Storage::Spill, apply_lane(spill_sizes(kernel, shape))),
        (Storage::Dense, apply_lane(dense_sizes(kernel, shape))),
    ]
    .into_iter()
    .filter(|(storage, _)| degree_tiers.contains(storage) && serves(*storage))
    .map(|(storage, sizes)| {
        let footprint = Footprint {
            storage,
            per_instance_bytes: sizes.per_instance_total(),
            shared_bytes: sizes.shared_total(),
        };
        (footprint, largest_buffer(&sizes, tiling))
    })
    .collect();
    // Stable: equal costs keep the tier order.
    admitted.sort_by_key(|(footprint, _)| footprint.per_instance_bytes);
    let in_flight = instances(kernel, shape.reads);
    let mut first_error = None;
    for (footprint, largest) in admitted {
        let needed = footprint.total(in_flight, batches_in_flight(kernel));
        let error = if let Err(error) = check_indices(kernel, footprint.storage, shape, 1) {
            error
        } else if needed > limits.usable_bytes() {
            CapacityError::Memory {
                needed,
                usable: limits.usable_bytes(),
            }
        } else if largest > limits.max_buffer_bytes {
            CapacityError::Buffer {
                needed: largest,
                max: limits.max_buffer_bytes,
            }
        } else {
            return Ok(footprint);
        };
        first_error.get_or_insert(error);
    }
    if first_error.is_none()
        && kernel == Kernel::Msa
        && !tiers.is_empty()
        && tiers.iter().all(|&tier| tier == Storage::Dense)
        && !(2..=MSA_DENSE_MAX_NODES).contains(&shape.nodes)
    {
        return Err(CapacityError::Nodes {
            max: MSA_DENSE_MAX_NODES,
        });
    }
    let max_degree = match shape.precision {
        Precision::Int8 => MSA_UNIT_MAX_DEG,
        Precision::Binary => MSA_UNIT_MAX_DEGREE,
        Precision::Int8Scaled | Precision::Int32 | Precision::Float32 => usize::MAX,
    };
    Err(first_error.unwrap_or(CapacityError::Degree { max: max_degree }))
}

/// How many couplings a model has for a given node count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connectivity {
    /// Every node has this many neighbours: `nodes * degree / 2` edges,
    /// rounded down, and at most the complete count.
    Degree(usize),
    /// Every pair of nodes is coupled.
    Complete,
}

impl Connectivity {
    /// `(edges, max_degree)` of a model with `nodes` nodes.
    fn size(self, nodes: usize) -> (usize, usize) {
        let complete_degree = nodes.saturating_sub(1);
        let complete_edges = nodes.saturating_mul(complete_degree) / 2;
        match self {
            Self::Complete => (complete_edges, complete_degree),
            Self::Degree(degree) => (
                (nodes.saturating_mul(degree) / 2).min(complete_edges),
                degree.min(complete_degree),
            ),
        }
    }
}

/// The largest model of `connectivity` that `footprint` admits, with its
/// footprint, or `None` when not even one node fits.
///
/// Binary search on the node count. Fit is monotone in it: a model with
/// fewer nodes has no more edges, degree, or bytes in any tier, and every
/// tier that admits the larger model admits the smaller.
#[must_use]
pub fn max_model(
    kernel: Kernel,
    connectivity: Connectivity,
    precision: Precision,
    limits: &DeviceLimits,
    reads: usize,
) -> Option<(ModelShape, Footprint)> {
    max_model_in(
        kernel,
        connectivity,
        precision,
        limits,
        reads,
        &[Storage::Threadgroup, Storage::Spill, Storage::Dense],
    )
}

/// [`max_model`] over only the tiers in `tiers`.
#[must_use]
pub fn max_model_in(
    kernel: Kernel,
    connectivity: Connectivity,
    precision: Precision,
    limits: &DeviceLimits,
    reads: usize,
    tiers: &[Storage],
) -> Option<(ModelShape, Footprint)> {
    let probe = |nodes: usize| {
        let (edges, max_degree) = connectivity.size(nodes);
        let shape = ModelShape {
            nodes,
            edges,
            max_degree,
            precision,
            dense_precision: precision,
            betas: ADVERTISED_BETAS,
            reads,
        };
        let result = if kernel == Kernel::Msa {
            route(kernel, &shape, MsaLane::I32, limits, tiers, || true)
        } else {
            footprint_in(kernel, &shape, limits, tiers)
        };
        result.ok().map(|footprint| (shape, footprint))
    };
    let mut best = None;
    let dense_only = tiers.len() == 1 && tiers[0] == Storage::Dense;
    let mut high = if kernel == Kernel::Msa && dense_only {
        MSA_DENSE_MAX_NODES
    } else {
        MAX_NODES
    };
    let mut low = 0;
    // For fixed degree d > 0 on MSA, footprint drops when N crosses out of the
    // dense density band into sparse storage. Probe the sparse suffix first so
    // the binary search does not stop inside an oversized dense prefix.
    if kernel == Kernel::Msa && tiers.iter().any(|&tier| tier != Storage::Dense) {
        if let Connectivity::Degree(d) = connectivity {
            if d > 0 && d < high {
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "d < high <= MAX_NODES and crossover is positive finite"
                )]
                let crossover_nodes =
                    (d as f64 / msa_dense_speed_crossover(precision)).ceil() as usize;
                let first_sparse = crossover_nodes.saturating_add(2).max(d.saturating_add(1));
                if first_sparse <= high {
                    if let Some(found) = probe(first_sparse) {
                        best = Some(found);
                        low = first_sparse;
                    } else {
                        high = high.min(first_sparse - 1);
                    }
                }
            }
        }
    }
    // Invariant: `low` fits or is 0; `high + 1` does not fit or exceeds the
    // node bound.
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if let Some(found) = probe(mid) {
            best = Some(found);
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    best
}

/// Read counts the miner accepts, after the dispatch rounds each up to a
/// whole SIMD group: 32, 64, ..., [`MAX_READS`].
fn accepted_reads() -> impl Iterator<Item = usize> {
    (1..=MAX_READS / SIMD_WIDTH).map(|groups| groups * SIMD_WIDTH)
}

/// The `(CSR, dense)` coefficient layouts the batch path runs a model of
/// `kernel` on (`sampler::model_shape`). SA and Gibbs hold a unit model as
/// Int8. A multi-spin unit model keeps one-byte CSR rows and a bit matrix.
/// The `(Int32, Binary)` pair prices a shape that pairs `int` CSR rows with
/// a bit matrix. A wide model whose rows pass one chunk walks `int` rows
/// but may keep an `int8_t` matrix.
const fn layouts(kernel: Kernel) -> &'static [(Precision, Precision)] {
    match kernel {
        Kernel::Sa | Kernel::Gibbs => &[
            (Precision::Int8, Precision::Int8),
            (Precision::Int8Scaled, Precision::Int8Scaled),
            (Precision::Int32, Precision::Int32),
            (Precision::Float32, Precision::Float32),
        ],
        Kernel::Msa => &[
            (Precision::Binary, Precision::Binary),
            (Precision::Int32, Precision::Binary),
            (Precision::Int8Scaled, Precision::Int8Scaled),
            (Precision::Int32, Precision::Int8Scaled),
            (Precision::Int32, Precision::Int32),
            (Precision::Float32, Precision::Float32),
        ],
    }
}

/// Whether the session admits one model of `nodes` nodes and `edges`
/// couplers, spread as evenly as a simple graph allows, with
/// `ADVERTISED_BETAS` betas: at every read count the miner accepts, on
/// every coefficient layout, under the capacity model, the 32-bit index
/// guards, and the one-sweep limit (`sampler::session_admits_shape`).
#[must_use]
pub fn session_admits(kernel: Kernel, nodes: usize, edges: usize, limits: &DeviceLimits) -> bool {
    let complete = nodes.saturating_mul(nodes.saturating_sub(1)) / 2;
    if nodes == 0 || edges > complete {
        return false;
    }
    let max_degree = edges.saturating_mul(2).div_ceil(nodes).min(nodes - 1);
    accepted_reads().all(|reads| {
        layouts(kernel).iter().all(|&(precision, dense_precision)| {
            let shape = ModelShape {
                nodes,
                edges,
                max_degree,
                precision,
                dense_precision,
                betas: ADVERTISED_BETAS,
                reads,
            };
            crate::sampler::session_admits_shape(kernel, &shape, limits)
        })
    })
}

/// The largest `n` in `0..=high` for which `fits(n)` holds, or 0. A binary
/// search: it returns an `n` that fits and whose successor does not, which
/// is the largest when `fits` is monotone.
fn largest_fitting(high: usize, fits: impl Fn(usize) -> bool) -> usize {
    // Invariant: `low` fits or is 0; `high + 1` does not fit.
    let (mut low, mut high) = (0, high);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

/// The node count past which no dense-matrix sweep fits one chunk on any
/// kernel: the dense row index alone stops below it ([`check_indices`]).
const DENSE_SEARCH_NODES: usize = 1 << 16;

/// The most couplers a miner advertises: the couplers of the largest
/// complete model the session admits ([`session_admits`]), or 0 when none
/// fits. Admission of a complete model falls as its nodes grow, so the
/// search finds the largest.
#[must_use]
pub fn advertised_couplers(kernel: Kernel, limits: &DeviceLimits) -> usize {
    let complete = |n: usize| n * n.saturating_sub(1) / 2;
    complete(largest_fitting(DENSE_SEARCH_NODES, |n| {
        session_admits(kernel, n, complete(n), limits)
    }))
}

/// The most nodes a miner advertises: the largest node count the session
/// admits with the advertised couplers ([`advertised_couplers`]), or every
/// coupler of a complete model when it has fewer. The reference degree of
/// that model is `2 * couplers / nodes`. `cap` lowers the limit.
///
/// Admission is not monotone in the node count at a fixed coupler count: a
/// model just past the largest complete one takes dense-matrix storage and
/// fails the one-sweep limit, and a larger one takes CSR storage and fits.
/// The binary search returns a node count that the session admits and whose
/// successor it refuses.
///
/// # Errors
///
/// [`CapacityError::Nodes`] naming the limit when `cap` is 0 or exceeds it,
/// or when the limit is 0: the harness reads a zero `max_nodes` as no bound
/// at all.
pub fn advertised_nodes(
    kernel: Kernel,
    limits: &DeviceLimits,
    cap: Option<usize>,
) -> Result<usize, CapacityError> {
    advertised_nodes_for(kernel, limits, advertised_couplers(kernel, limits), cap)
}

/// The most couplers a miner advertises when its identity bounds the degree
/// at `degree`: [`advertised_couplers`], lowered so that the session admits a
/// regular model of degree `degree` with that many couplers. Inside the
/// advertised box, a model with these couplers and a mean degree up to
/// `degree` then fits.
#[must_use]
pub fn advertised_couplers_within_degree(
    kernel: Kernel,
    limits: &DeviceLimits,
    degree: usize,
) -> usize {
    let per_node = degree / 2;
    // At `degree` nodes or fewer the regular model is complete, and complete
    // models up to the advertised couplers fit.
    let regular = largest_fitting(MAX_NODES / per_node.max(1), |n| {
        n <= degree || session_admits(kernel, n, n * per_node, limits)
    });
    advertised_couplers(kernel, limits).min(regular.saturating_mul(per_node))
}

/// [`advertised_nodes`] for a miner that advertises `couplers` couplers: the
/// largest node count the session admits with `couplers` couplers, or every
/// coupler of a complete model when it has fewer.
///
/// # Errors
///
/// The errors of [`advertised_nodes`].
pub fn advertised_nodes_for(
    kernel: Kernel,
    limits: &DeviceLimits,
    couplers: usize,
    cap: Option<usize>,
) -> Result<usize, CapacityError> {
    let limit = largest_fitting(MAX_NODES, |n| {
        let complete = n * n.saturating_sub(1) / 2;
        session_admits(kernel, n, couplers.min(complete), limits)
    });
    match cap {
        _ if limit == 0 => Err(CapacityError::Nodes { max: 0 }),
        Some(cap) if cap == 0 || cap > limit => Err(CapacityError::Nodes { max: limit }),
        Some(cap) => Ok(cap),
        None => Ok(limit),
    }
}

/// Acceptance arithmetic for sparse weighted multi-spin.
///
/// [`MsaLane::F32`] keeps integer coefficients and compares a 23-bit uniform
/// with the exponential of the energy change. [`MsaLane::I32`] uses the
/// fixed-point acceptance table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsaLane {
    /// Integer table acceptance.
    I32,
    /// Float exponential acceptance on integer field sums.
    F32,
}

/// Uphill flip costs, in coefficient steps, that the F32 lane converts to
/// `float` exactly: every integer below 2^24.
const MSA_F32_EXACT_STEPS: i64 = 1 << 24;

/// Weighted acceptance lane for a batch whose largest local field
/// `|h_i| + sum_j |J_ij|` is `field_max` coefficient steps.
///
/// [`MsaLane::F32`] when the largest flip cost, `2 * field_max`, is below
/// 2^24, so the lane's `float(de)` is exact; [`MsaLane::I32`] otherwise.
/// This differs from CUDA, which takes F32 only while the largest colour
/// class times the logical words is at most 4. On Metal the F32 lane was
/// never slower than I32 at any class size or read count measured (Apple M4
/// Max, `quip-metal-bench run`, median GPU ms of 3 repeats after one warmup):
///
/// ```text
/// model                          nodes    reads  sweeps  I32 ms   F32 ms
/// complete K20, int +-1000          20       64    2000    38.1     32.0
/// complete K20, int +-1000          20     1024    2000    37.9     32.5
/// Advantage2, int +-1000         4,577       64    1024   150.3    117.3
/// Advantage2, int +-1000         4,577      256    1024   154.1    117.4
/// spx t11 (spill storage)       38,786       64    4096  3042.9   2681.1
/// spx t11 (spill storage)       38,786      256    1024   763.6    672.8
/// circulant degree 20, int32   200,000       64     256  1372.9   1020.2
/// circulant degree 40, int32     4,096       64    1024   785.4    707.6
/// circulant degree 40, int8      4,096       64    1024   751.5    730.3
/// circulant degree 62, int32    20,000       64    1024  2144.0   1901.6
/// ```
///
/// The degree-40 rows run the dense-row weighted kernels for degrees 21 to
/// 62 (`msa_weighted_dense` and `msa_weighted_i8_dense`). The degree-62 row
/// spills, and the spill kernel `msa_weighted_spill` walks rows of any
/// degree.
#[must_use]
pub fn msa_weighted_lane(field_max: i64) -> MsaLane {
    if field_max.saturating_mul(2) < MSA_F32_EXACT_STEPS {
        MsaLane::F32
    } else {
        MsaLane::I32
    }
}

/// Saturating sum of buffer sizes.
fn sum(sizes: &[usize]) -> usize {
    sizes.iter().fold(0, |total, &b| total.saturating_add(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{GIBBS_MAX_NODES, SA_MAX_NODES};

    const KERNELS: [Kernel; 3] = [Kernel::Sa, Kernel::Gibbs, Kernel::Msa];

    /// Each problem holds its own ladder: 4 bytes per rung, or 20 on the
    /// wide tier beside one 65,536-entry table per batch. The host check
    /// adds the ladder under construction and refuses one byte short. The
    /// wide table and every rung pair are one buffer, which a buffer limit
    /// one byte short of it refuses.
    #[test]
    fn each_problem_holds_its_own_ladder() {
        assert_eq!(ladder_bytes(2, 64, false), Some(512));
        assert_eq!(ladder_bytes(2, 64, true), Some(526_848));
        assert_eq!(wide_accept_bytes(2, 64), Some(526_336));
        assert_eq!(ladder_bytes(usize::MAX, 2, false), None);
        let roomy = usize::MAX;
        for (wide, required) in [(false, 512 + 64 * 12), (true, 526_848 + 64 * 12)] {
            assert_eq!(ladder_staging_bytes(2, 64, wide), Some(required));
            assert_eq!(
                check_ladders(2, 64, wide, required - 1, roomy),
                Err(CapacityError::Memory {
                    needed: required,
                    usable: required - 1
                })
            );
            assert_eq!(check_ladders(2, 64, wide, required, roomy), Ok(()));
        }
        assert!(check_ladders(usize::MAX, 2, false, roomy, roomy).is_err());
        assert_eq!(check_ladders(2, 64, true, roomy, 526_336), Ok(()));
        assert_eq!(
            check_ladders(2, 64, true, roomy, 526_335),
            Err(CapacityError::Buffer {
                needed: 526_336,
                max: 526_335
            })
        );
        assert_eq!(check_ladders(2, 64, false, roomy, 512), Ok(()));
        assert!(check_ladders(2, 64, false, roomy, 511).is_err());
        // A weighted multi-spin F32 batch binds no acceptance buffer. Its
        // ladder fits the staging budget and buffer limit that refuse the
        // I32 table one byte short.
        let f32_staging = 512 + 64 * 12;
        for (budget, max_buffer, i32_err) in [
            (
                f32_staging,
                roomy,
                CapacityError::Memory {
                    needed: 526_848 + 64 * 12,
                    usable: f32_staging,
                },
            ),
            (
                roomy,
                526_335,
                CapacityError::Buffer {
                    needed: 526_336,
                    max: 526_335,
                },
            ),
        ] {
            assert_eq!(check_ladders(2, 64, false, budget, max_buffer), Ok(()));
            assert_eq!(check_ladders(2, 64, true, budget, max_buffer), Err(i32_err));
        }
        // The footprint's largest buffer is that one acceptance buffer for
        // two models of one node, whose other buffers are smaller.
        let tiny = ModelShape {
            reads: 32,
            ..edgeless(1, Precision::Int32)
        };
        for kernel in KERNELS {
            assert_eq!(
                largest_buffer(&threadgroup_sizes(kernel, &tiny), 2),
                526_336,
                "{kernel:?}"
            );
        }
        // The footprint charges each model's rungs and its one `u32` seed,
        // and a wide batch's table once.
        for (precision, per_rung, table) in [
            (Precision::Binary, 4, 0),
            (Precision::Float32, 4, 0),
            (Precision::Int32, 20, 524_288),
            (Precision::Int8Scaled, 20, 524_288),
        ] {
            let shape = edgeless(1_000, precision);
            let longer = ModelShape {
                betas: shape.betas + 64,
                ..shape
            };
            let ordinary = ModelShape {
                precision: Precision::Float32,
                dense_precision: Precision::Float32,
                ..shape
            };
            for kernel in KERNELS {
                // Every per-model buffer of each tier: its storage, outputs,
                // carry-over, 64 rungs, and the 4-byte seed.
                let csr = csr_buffers(&shape);
                let csr_per_model = if kernel == Kernel::Msa {
                    sum(&csr[2..])
                } else {
                    sum(&csr)
                };
                let common = |csr: bool| {
                    sum(&output_buffers(&shape))
                        + sum(&persistent_buffers(kernel, &shape, csr))
                        + 64 * per_rung
                        + 4
                };
                let threadgroup = threadgroup_sizes(kernel, &shape).per_instance_total();
                assert_eq!(
                    threadgroup,
                    csr_per_model + common(true),
                    "{precision:?} {kernel:?}"
                );
                assert_eq!(
                    spill_sizes(kernel, &shape).per_instance_total(),
                    threadgroup,
                    "{precision:?} {kernel:?}"
                );
                assert_eq!(
                    dense_sizes(kernel, &shape).per_instance_total(),
                    precision.dense_bytes(1_000) + 1_000 * precision.coef_bytes() + common(false),
                    "{precision:?} {kernel:?}"
                );
                let base = runnable_footprint(kernel, &shape, &ROOMY).unwrap();
                let more = runnable_footprint(kernel, &longer, &ROOMY).unwrap();
                let plain = runnable_footprint(kernel, &ordinary, &ROOMY).unwrap();
                assert_eq!(base.storage, more.storage, "{precision:?} {kernel:?}");
                assert_eq!(
                    more.per_instance_bytes - base.per_instance_bytes,
                    64 * per_rung,
                    "{precision:?} {kernel:?}"
                );
                assert_eq!(more.shared_bytes, base.shared_bytes);
                if base.storage == plain.storage {
                    // On MSA CSR tiers, Float32 and wide precisions include the
                    // weighted layout buffer while Binary does not.
                    let layout_only_in_plain = kernel == Kernel::Msa
                        && base.storage != Storage::Dense
                        && precision == Precision::Binary;
                    if layout_only_in_plain {
                        assert_eq!(
                            plain.shared_bytes - base.shared_bytes,
                            msa_weighted_layout_bytes(&shape),
                            "{precision:?} {kernel:?}"
                        );
                    } else {
                        assert_eq!(
                            base.shared_bytes - plain.shared_bytes,
                            table,
                            "{precision:?} {kernel:?}"
                        );
                    }
                }
            }
        }
    }

    const ROOMY: DeviceLimits = DeviceLimits {
        memory_bytes: 1 << 40,
        max_buffer_bytes: 1 << 40,
    };

    fn unit_shape() -> ModelShape {
        ModelShape {
            nodes: 4_577,
            edges: 41_515,
            max_degree: 20,
            precision: Precision::Binary,
            dense_precision: Precision::Binary,
            betas: 64,
            reads: 100,
        }
    }

    fn sparse_shape() -> ModelShape {
        ModelShape {
            nodes: 200_000,
            edges: 4_000_000,
            max_degree: 40,
            precision: Precision::Int32,
            dense_precision: Precision::Int32,
            betas: 64,
            reads: 100,
        }
    }

    fn complete_shape() -> ModelShape {
        ModelShape {
            nodes: 2_000,
            edges: 1_999_000,
            max_degree: 1_999,
            precision: Precision::Int8,
            dense_precision: Precision::Int8,
            betas: 64,
            reads: 100,
        }
    }

    #[test]
    fn cluster_footprint_at_4577_nodes_counts_uploads_and_anneal_state() {
        let shape = ClusterShape {
            nodes: 4_577,
            tiles: 1_000,
            links: 800,
            weak_width: 6,
            all_width: 15,
            colors: 10,
        };
        let footprint = cluster_footprint(shape);
        // Ints, four bytes each: 4 000 tile nodes, 1 600 pair nodes,
        // 4 577 * 8 weak ELL slots, 4 577 * 16 all ELL slots (rows of whole
        // four-slot groups), 11 colour offsets, 4 577 fields, 1 000 tile
        // weights, and 800 link weights. Then 4 000 gauge bytes and the
        // 4-byte descent flag. The tile, link, width, and colour counts are
        // arbitrary.
        let int_entries = 4_000 + 1_600 + 4_577 * 8 + 4_577 * 16 + 11 + 4_577 + 1_000 + 800;
        assert_eq!(int_entries, 121_836);
        assert_eq!(footprint.shared_bytes, int_entries * 4 + 4_000 + 4);
        assert_eq!(footprint.shared_bytes, 491_348);
        // One anneal: parent and acc (8 bytes) plus one spin byte per node,
        // and 512 threads of 8 bytes of random state.
        assert_eq!(footprint.per_instance_bytes, 4_577 * 9 + 512 * 8);
        assert_eq!(footprint.per_instance_bytes, 45_289);
        assert_eq!(footprint.storage, Storage::Spill);
        assert_eq!(footprint.total(3, 1), 491_348 + 3 * 45_289);
        let huge = ClusterShape {
            nodes: usize::MAX,
            ..shape
        };
        assert_eq!(cluster_footprint(huge).total(usize::MAX, 1), usize::MAX);
    }

    #[test]
    fn usable_bytes_keeps_one_fifth_headroom() {
        let limits = DeviceLimits {
            memory_bytes: 1000,
            max_buffer_bytes: 1000,
        };
        assert_eq!(limits.usable_bytes(), 800);
    }

    #[test]
    fn usable_bytes_does_not_overflow_on_huge_memory() {
        let limits = DeviceLimits {
            memory_bytes: usize::MAX,
            max_buffer_bytes: usize::MAX,
        };
        assert!(limits.usable_bytes() > usize::MAX / 5 * 4 - 1);
    }

    #[test]
    fn device_buffer_limit_cannot_exceed_host_or_device() {
        let host = DeviceLimits {
            memory_bytes: 1000,
            max_buffer_bytes: 500,
        };
        assert_eq!(host.with_device_buffer_limit(300).max_buffer_bytes, 300);
        assert_eq!(host.with_device_buffer_limit(700).max_buffer_bytes, 500);
        assert_eq!(host.with_device_buffer_limit(300).memory_bytes, 1000);
    }

    #[test]
    fn storage_names_match_the_cuda_json() {
        assert_eq!(Storage::Threadgroup.name(Kernel::Sa), "local");
        assert_eq!(Storage::Spill.name(Kernel::Sa), "global");
        assert_eq!(Storage::Dense.name(Kernel::Sa), "dense");
        for kernel in [Kernel::Gibbs, Kernel::Msa] {
            assert_eq!(Storage::Threadgroup.name(kernel), "shared");
            assert_eq!(Storage::Spill.name(kernel), "spill");
            assert_eq!(Storage::Dense.name(kernel), "dense");
        }
    }

    #[test]
    fn advantage2_unit_models_stay_on_threadgroup_storage() {
        for kernel in KERNELS {
            let fp = footprint(kernel, &unit_shape(), &ROOMY).unwrap();
            assert_eq!(fp.storage, Storage::Threadgroup, "{kernel:?}");
        }
    }

    #[test]
    fn a_sparse_model_past_the_threadgroup_routes_to_spill() {
        for kernel in KERNELS {
            let fp = footprint(kernel, &sparse_shape(), &ROOMY).unwrap();
            assert_eq!(fp.storage, Storage::Spill, "{kernel:?}");
        }
    }

    /// The spill build keeps one byte per spin of every read in its
    /// carry-over buffer, so the footprint past the threadgroup array
    /// counts it.
    #[test]
    fn gibbs_past_the_threadgroup_array_counts_the_per_read_spill() {
        let shape = ModelShape {
            nodes: 20_000,
            edges: 200_000,
            max_degree: 20,
            precision: Precision::Int8,
            dense_precision: Precision::Int8,
            betas: 64,
            reads: 100,
        };
        let fp = footprint(Kernel::Gibbs, &shape, &ROOMY).unwrap();
        assert_eq!(fp.storage, Storage::Spill);
        assert_eq!(fp.storage.name(Kernel::Gibbs), "spill");
        let spill = simd_rounded_reads(100) * 20_000;
        assert!(fp.per_instance_bytes > spill);
        let smaller = ModelShape {
            nodes: GIBBS_MAX_NODES,
            ..shape
        };
        let local = footprint(Kernel::Gibbs, &smaller, &ROOMY).unwrap();
        assert_eq!(local.storage, Storage::Threadgroup);
    }

    /// The global build keeps packed spins and `delta_energy` for every
    /// node of every read in its carry-over buffers.
    #[test]
    fn sa_past_the_local_frame_counts_the_per_read_state() {
        for (precision, delta_bytes) in [(Precision::Binary, 1), (Precision::Int32, 4)] {
            let shape = ModelShape {
                nodes: 20_000,
                edges: 200_000,
                max_degree: 20,
                precision,
                dense_precision: precision,
                betas: 64,
                reads: 100,
            };
            let fp = footprint(Kernel::Sa, &shape, &ROOMY).unwrap();
            assert_eq!(fp.storage, Storage::Spill, "{precision:?}");
            assert_eq!(fp.storage.name(Kernel::Sa), "global");
            let reads = simd_rounded_reads(100);
            assert_eq!(reads, 128);
            let state = reads * 20_000usize.div_ceil(8) + reads * 20_000 * delta_bytes;
            assert!(fp.per_instance_bytes > state, "{precision:?}");
            // Buffer 20 holds four xoshiro128++ words and the sit-out node of
            // each padded read, the allocator's size; buffer 21 one energy.
            let carry = sa_persistent(&shape);
            assert_eq!(carry[2], 2_560, "{precision:?}");
            assert_eq!(carry[3], 512, "{precision:?}");
            let smaller = ModelShape {
                nodes: SA_MAX_NODES,
                ..shape
            };
            let local = footprint(Kernel::Sa, &smaller, &ROOMY).unwrap();
            assert_eq!(local.storage, Storage::Threadgroup, "{precision:?}");
        }
    }

    /// A complete model has one colour class per node, so the dense tier of
    /// the colour-walking kernels prices a colour start and a count per node
    /// beside the colour node list; SA walks no colours and prices none. The
    /// sampler's admission takes the dense tier for Gibbs.
    #[test]
    fn the_dense_tier_prices_the_colour_arrays_of_the_colour_kernels() {
        let shape = ModelShape {
            nodes: 1_000,
            edges: 1_000 * 999 / 2,
            max_degree: 999,
            precision: Precision::Int8,
            dense_precision: Precision::Int8,
            betas: 64,
            reads: 256,
        };
        let list = common_shared(&shape);
        let arrays = [shape.nodes * 4; 2];
        for kernel in [Kernel::Gibbs, Kernel::Msa] {
            let shared = dense_sizes(kernel, &shape).shared;
            assert_eq!(
                shared,
                [list.clone(), arrays.to_vec()].concat(),
                "{kernel:?}"
            );
        }
        assert_eq!(dense_sizes(Kernel::Sa, &shape).shared, list);
        let runnable = runnable_footprint(Kernel::Gibbs, &shape, &ROOMY).unwrap();
        assert_eq!(runnable.storage, Storage::Dense);
        assert_eq!(
            runnable.shared_bytes,
            sum(&dense_sizes(Kernel::Gibbs, &shape).shared)
        );
    }

    /// A unit model's dense matrix holds two `uint` bit planes per 32
    /// columns, 2 bits per cell (`sampler::upload_dense_inputs`), and the
    /// dense tier prices the dense layout, not the CSR one.
    #[test]
    fn the_dense_tier_prices_the_matrix_that_runs() {
        let unit = ModelShape {
            nodes: 1_000,
            edges: 1_000 * 999 / 2,
            max_degree: 999,
            precision: Precision::Int32,
            dense_precision: Precision::Binary,
            betas: 64,
            reads: 64,
        };
        // 32 words of two planes per row of 1,000 columns.
        assert_eq!(
            dense_sizes(Kernel::Msa, &unit).per_instance[0],
            1_000 * 64 * 4
        );
        let scaled = ModelShape {
            dense_precision: Precision::Int8Scaled,
            ..unit
        };
        let sizes = dense_sizes(Kernel::Sa, &scaled);
        assert_eq!(sizes.per_instance[0], 1_000 * 1_000);
        // The fields and the SA deltas follow the matrix: one byte per
        // field, four per `int` delta.
        assert_eq!(sizes.per_instance[1], 1_000);
        assert!(sizes
            .per_instance
            .contains(&(simd_rounded_reads(64) * 1_000 * 4)));
    }

    #[test]
    fn a_complete_model_routes_to_dense() {
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            let fp = footprint(kernel, &complete_shape(), &ROOMY).unwrap();
            assert_eq!(fp.storage, Storage::Dense, "{kernel:?}");
        }
    }

    #[test]
    fn the_cheaper_route_wins() {
        // Each available tier is checked against the same capacity limits.
        let shapes = [unit_shape(), sparse_shape(), complete_shape()];
        for kernel in [Kernel::Sa, Kernel::Gibbs, Kernel::Msa] {
            for shape in shapes {
                let chosen = footprint(kernel, &shape, &ROOMY).unwrap();
                for storage in [Storage::Threadgroup, Storage::Spill, Storage::Dense] {
                    let Ok(tier) = footprint_in(kernel, &shape, &ROOMY, &[storage]) else {
                        continue;
                    };
                    assert!(
                        chosen.per_instance_bytes <= tier.per_instance_bytes,
                        "{kernel:?} {storage:?}: {} > {}",
                        chosen.per_instance_bytes,
                        tier.per_instance_bytes
                    );
                }
            }
        }
    }

    /// A complete graph on `n` nodes, each pair once.
    fn complete_graph(n: usize) -> IsingGraph {
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| ((u + 1)..n).map(move |v| (u, v)))
            .collect();
        IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges)
    }

    /// `graph` plus one more coupler.
    fn with_edge(graph: &IsingGraph, edge: (usize, usize)) -> IsingGraph {
        let mut edges = graph.edges.to_vec();
        edges.push(edge);
        let mut j = graph.j.to_vec();
        j.push(1.0);
        IsingGraph::new(graph.h.to_vec(), j, edges)
    }

    fn shape_of(graph: &IsingGraph) -> ModelShape {
        let mut degree = vec![0usize; graph.num_nodes()];
        for &(u, v) in graph.edges.iter() {
            degree[u] += 1;
            degree[v] += 1;
        }
        ModelShape {
            nodes: graph.num_nodes(),
            edges: graph.edges.len(),
            max_degree: degree.into_iter().max().unwrap_or(0),
            precision: Precision::Int8,
            dense_precision: Precision::Int8,
            betas: 64,
            reads: 64,
        }
    }

    #[test]
    fn a_repeated_coupler_stays_sparse() {
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            let graph = complete_graph(64);
            let shape = shape_of(&graph);
            let clean = routed_footprint(kernel, &graph, &shape, &ROOMY).unwrap();
            assert_eq!(clean.storage, Storage::Dense, "{kernel:?}");
            // The same pair in the other orientation is still a repeat.
            let graph = with_edge(&graph, (1, 0));
            let shape = shape_of(&graph);
            let fp = routed_footprint(kernel, &graph, &shape, &ROOMY).unwrap();
            assert_ne!(fp.storage, Storage::Dense, "{kernel:?}");
        }
    }

    #[test]
    fn a_self_loop_does_not_keep_a_model_off_dense() {
        // The sampler drops self-loops before upload, so no matrix holds one.
        let graph = with_edge(&complete_graph(64), (5, 5));
        let shape = shape_of(&graph);
        let fp = routed_footprint(Kernel::Sa, &graph, &shape, &ROOMY).unwrap();
        assert_eq!(fp.storage, Storage::Dense);
        assert!(crate::topology::dense_candidate(&graph));
    }

    #[test]
    fn msa_routes_dense_complete_k61_and_keeps_low_density_sparse() {
        let graph = complete_graph(61);
        let shape = ModelShape {
            precision: Precision::Binary,
            dense_precision: Precision::Binary,
            ..shape_of(&graph)
        };
        assert_eq!(shape.max_degree, 60);
        // Complete K_61 has density 1.0 >= msa_dense_speed_crossover(Binary)
        // and N = 61 >= MSA_DENSE_MIN_NODES, so MSA routes it to Dense.
        let fp = routed_runnable_footprint(Kernel::Msa, &graph, &shape, &ROOMY).unwrap();
        assert_eq!(fp.storage, Storage::Dense, "{fp:?}");
        // SA and Gibbs keep the smallest footprint.
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            assert_eq!(
                routed_runnable_footprint(kernel, &graph, &shape, &ROOMY),
                footprint(kernel, &shape, &ROOMY),
                "{kernel:?}"
            );
        }
        // A low-density degree-60 graph stays sparse on MSA.
        let (edges, max_degree) = Connectivity::Degree(60).size(4_000);
        let sparse = ModelShape {
            nodes: 4_000,
            edges,
            max_degree,
            precision: Precision::Binary,
            dense_precision: Precision::Binary,
            betas: 64,
            reads: 64,
        };
        assert_eq!(
            route_msa_storage(
                &sparse,
                MsaLane::I32,
                &ROOMY,
                runnable_storages(Kernel::Msa)
            ),
            Storage::Threadgroup
        );
    }

    #[test]
    fn msa_dense_candidate_refuses_non_msa_int8_repeats_and_falls_back_for_msa_layouts() {
        let graph = complete_graph(80);
        let shape = shape_of(&graph);
        let fp = footprint(Kernel::Msa, &shape, &ROOMY).unwrap();
        assert_eq!(fp.storage, Storage::Dense);
        let fp = routed_footprint(Kernel::Msa, &graph, &shape, &ROOMY).unwrap();
        assert_eq!(fp.storage, Storage::Dense);
        // Non-MSA `Precision::Int8` caps CSR at `MSA_UNIT_MAX_DEG`, so a
        // repeated coupler past degree 20 is refused on sparse fallback.
        let repeated = with_edge(&graph, (1, 0));
        assert_eq!(
            routed_footprint(Kernel::Msa, &repeated, &shape_of(&repeated), &ROOMY),
            Err(CapacityError::Degree {
                max: MSA_UNIT_MAX_DEG
            })
        );
        // Real MSA layouts (`Binary`, `Int8Scaled`, `Int32`, `Float32`) fall
        // back to `Storage::Threadgroup` on a repeated coupler.
        let bin_rep = ModelShape {
            precision: Precision::Binary,
            dense_precision: Precision::Binary,
            ..shape_of(&repeated)
        };
        assert_eq!(
            routed_footprint(Kernel::Msa, &repeated, &bin_rep, &ROOMY)
                .unwrap()
                .storage,
            Storage::Threadgroup
        );
    }

    #[test]
    fn the_sampler_prices_msa_dense_and_routes_non_candidates_off_it() {
        let graph = complete_graph(80);
        let shape = shape_of(&graph);
        assert_eq!(
            runnable_footprint(Kernel::Msa, &shape, &ROOMY)
                .unwrap()
                .storage,
            Storage::Dense
        );
        assert_eq!(
            routed_runnable_footprint(Kernel::Msa, &graph, &shape, &ROOMY)
                .unwrap()
                .storage,
            Storage::Dense
        );
        let repeated = with_edge(&graph, (1, 0));
        assert_eq!(
            routed_runnable_footprint(Kernel::Msa, &repeated, &shape_of(&repeated), &ROOMY),
            Err(CapacityError::Degree {
                max: MSA_UNIT_MAX_DEG
            })
        );
        // SA and Gibbs run dense too, and a repeated coupler keeps them on
        // CSR.
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            assert_eq!(
                routed_runnable_footprint(kernel, &graph, &shape, &ROOMY)
                    .unwrap()
                    .storage,
                Storage::Dense,
                "{kernel:?}"
            );
            assert_ne!(
                routed_runnable_footprint(kernel, &repeated, &shape_of(&repeated), &ROOMY)
                    .unwrap()
                    .storage,
                Storage::Dense,
                "{kernel:?}"
            );
        }
    }

    #[test]
    fn sparse_models_pay_no_pair_scan() {
        let n = 2_000;
        let edges: Vec<(usize, usize)> = (0..n)
            .flat_map(|u| (1..=10).map(move |o| (u, (u + o) % n)))
            .collect();
        let graph = IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges);
        let shape = shape_of(&graph);
        crate::topology::reset_pair_scan_count();
        let fp = routed_footprint(Kernel::Sa, &graph, &shape, &ROOMY).unwrap();
        assert_ne!(fp.storage, Storage::Dense);
        assert_eq!(crate::topology::pair_scan_count(), 0);
        let complete = complete_graph(64);
        routed_footprint(Kernel::Sa, &complete, &shape_of(&complete), &ROOMY).unwrap();
        assert_eq!(crate::topology::pair_scan_count(), 1);
    }

    #[test]
    fn a_model_over_memory_is_refused() {
        let limits = DeviceLimits {
            memory_bytes: 1 << 20,
            max_buffer_bytes: 1 << 20,
        };
        for kernel in KERNELS {
            let err = footprint(kernel, &sparse_shape(), &limits).unwrap_err();
            assert!(matches!(err, CapacityError::Memory { .. }), "{kernel:?}");
        }
    }

    #[test]
    fn a_buffer_over_the_limit_is_refused() {
        let limits = DeviceLimits {
            memory_bytes: 1 << 40,
            max_buffer_bytes: 1 << 10,
        };
        let err = footprint(Kernel::Sa, &unit_shape(), &limits).unwrap_err();
        assert!(matches!(err, CapacityError::Buffer { .. }), "{err:?}");
    }

    #[test]
    fn more_nodes_than_the_kernel_can_index_are_refused() {
        let mut shape = unit_shape();
        shape.nodes = MAX_NODES + 1;
        let err = footprint(Kernel::Sa, &shape, &ROOMY).unwrap_err();
        assert_eq!(err, CapacityError::Nodes { max: MAX_NODES });
    }

    #[test]
    fn total_adds_shared_bytes_once_per_batch() {
        let fp = Footprint {
            storage: Storage::Threadgroup,
            per_instance_bytes: 10,
            shared_bytes: 7,
        };
        assert_eq!(fp.total(3, 1), 37);
        assert_eq!(fp.total(3, 2), 44);
    }

    #[test]
    fn dense_carries_at_least_the_persistent_buffers() {
        for kernel in KERNELS {
            for shape in [unit_shape(), complete_shape()] {
                let csr = sum(&persistent_buffers(kernel, &shape, true));
                let persistent = sum(&persistent_buffers(kernel, &shape, false));
                assert!(csr > 0, "{kernel:?}");
                let dense = sum(&dense_sizes(kernel, &shape).per_instance);
                let threadgroup = sum(&threadgroup_sizes(kernel, &shape).per_instance);
                assert!(dense >= persistent, "{kernel:?}: {dense} < {persistent}");
                assert!(threadgroup >= csr, "{kernel:?}");
            }
        }
    }

    #[test]
    fn spill_counts_each_buffer_once() {
        for kernel in KERNELS {
            let shape = sparse_shape();
            let spill = spill_sizes(kernel, &shape);
            let threadgroup = threadgroup_sizes(kernel, &shape);
            assert_eq!(spill.per_instance, threadgroup.per_instance, "{kernel:?}");
            assert_eq!(spill.shared, threadgroup.shared, "{kernel:?}");
        }
    }

    #[test]
    fn memory_is_checked_before_the_buffer_limit() {
        let limits = DeviceLimits {
            memory_bytes: 1 << 20,
            max_buffer_bytes: 1 << 10,
        };
        let err = footprint(Kernel::Sa, &sparse_shape(), &limits).unwrap_err();
        assert!(matches!(err, CapacityError::Memory { .. }), "{err:?}");
    }

    #[test]
    fn a_shared_buffer_over_the_limit_is_counted() {
        let sizes = Sizes {
            per_instance: vec![10, 20],
            shared: vec![5, 1_000],
            accept_rungs: None,
        };
        // Per-model buffers are multiplied by the tiling; shared ones are not.
        assert_eq!(largest_buffer(&sizes, 4), 1_000);
        assert_eq!(largest_buffer(&sizes, 100), 2_000);
    }

    #[test]
    fn msa_col_ind_is_in_the_shared_buffers() {
        let shape = unit_shape();
        let nnz_bytes = shape.edges * 2 * 4;
        let sizes = threadgroup_sizes(Kernel::Msa, &shape);
        assert!(sizes.shared.contains(&nnz_bytes));
    }

    #[test]
    fn msa_csr_shared_buffers_include_weighted_layout_bound() {
        let k1050 = |precision| ModelShape {
            nodes: 1_050,
            edges: 1_050 * 1_049 / 2,
            max_degree: 1_049,
            precision,
            dense_precision: precision,
            betas: 4,
            reads: 32,
        };
        let expected_k1050_layout = (1_050 + 4) * 4;
        assert_eq!(expected_k1050_layout, 4_216);

        // Degree-20 sparse model bounds colour count at 21 -> (21 + 4) * 4 = 100 bytes.
        let deg20 = ModelShape {
            nodes: 4_577,
            edges: 45_770,
            max_degree: 20,
            precision: Precision::Float32,
            dense_precision: Precision::Float32,
            betas: 64,
            reads: 64,
        };
        assert_eq!(msa_weighted_layout_bytes(&deg20), 100);
        assert!(threadgroup_sizes(Kernel::Msa, &deg20).shared.contains(&100));
        assert!(spill_sizes(Kernel::Msa, &deg20).shared.contains(&100));

        // Binary MSA, SA, Gibbs, and dense MSA do not allocate the layout buffer.
        let bin = k1050(Precision::Binary);
        assert!(!threadgroup_sizes(Kernel::Msa, &bin)
            .shared
            .contains(&expected_k1050_layout));
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            let f32_shape = k1050(Precision::Float32);
            assert!(
                !threadgroup_sizes(kernel, &f32_shape)
                    .shared
                    .contains(&expected_k1050_layout),
                "{kernel:?}"
            );
        }

        // Weighted and Float32 CSR tiers account for the layout buffer and reject
        // memory limits that would have fit without it.
        let batches = batches_in_flight(Kernel::Msa);
        for precision in [Precision::Int8Scaled, Precision::Int32, Precision::Float32] {
            let shape = k1050(precision);
            let layout = msa_weighted_layout_bytes(&shape);
            assert_eq!(layout, expected_k1050_layout, "{precision:?}");
            assert!(
                threadgroup_sizes(Kernel::Msa, &shape)
                    .shared
                    .contains(&layout),
                "{precision:?}"
            );
            assert!(
                spill_sizes(Kernel::Msa, &shape).shared.contains(&layout),
                "{precision:?}"
            );
            assert!(
                !dense_sizes(Kernel::Msa, &shape).shared.contains(&layout),
                "{precision:?}"
            );

            for tier in [Storage::Threadgroup, Storage::Spill] {
                let fp = footprint_in(Kernel::Msa, &shape, &ROOMY, &[tier])
                    .unwrap_or_else(|e| panic!("{precision:?} {tier:?}: {e:?}"));
                assert_eq!(fp.storage, tier);
                let in_flight = instances(Kernel::Msa, shape.reads);
                let needed = fp.total(in_flight, batches);

                // Smallest memory_bytes whose usable_bytes() >= needed.
                let min_mem = needed.div_ceil(HEADROOM_NUM) * HEADROOM_DEN;
                let exact = DeviceLimits {
                    memory_bytes: min_mem,
                    max_buffer_bytes: needed,
                };
                assert!(exact.usable_bytes() >= needed);
                assert!(
                    footprint_in(Kernel::Msa, &shape, &exact, &[tier]).is_ok(),
                    "{precision:?} {tier:?} should fit at exact limit"
                );

                // A budget that covers everything except the layout buffer (and one
                // just 1 byte short of `needed`) must be refused.
                for shortfall in [1_usize, layout * batches] {
                    let tight_usable = needed - shortfall;
                    let tight_mem = tight_usable / HEADROOM_NUM * HEADROOM_DEN;
                    let tight = DeviceLimits {
                        memory_bytes: tight_mem,
                        max_buffer_bytes: needed,
                    };
                    assert!(tight.usable_bytes() < needed);
                    let err = footprint_in(Kernel::Msa, &shape, &tight, &[tier]).unwrap_err();
                    assert!(
                        matches!(err, CapacityError::Memory { needed: n, usable: u } if n == needed && u == tight.usable_bytes()),
                        "{precision:?} {tier:?} shortfall {shortfall}: got {err:?}"
                    );
                }
            }
        }
    }

    /// 64 GiB of planning memory, near a large Apple Silicon host.
    const BIG: DeviceLimits = DeviceLimits {
        memory_bytes: 64 << 30,
        max_buffer_bytes: 64 << 30,
    };

    fn shape_for(connectivity: Connectivity, nodes: usize, reads: usize) -> ModelShape {
        let (edges, max_degree) = connectivity.size(nodes);
        ModelShape {
            nodes,
            edges,
            max_degree,
            precision: Precision::Binary,
            dense_precision: Precision::Binary,
            betas: 64,
            reads,
        }
    }

    /// A count with more couplers than a simple graph holds is never
    /// admitted, and neither is an empty model.
    #[test]
    fn session_admits_only_simple_graphs() {
        for kernel in KERNELS {
            assert!(session_admits(kernel, 4, 6, &BIG), "{kernel:?}");
            assert!(!session_admits(kernel, 4, 7, &BIG), "{kernel:?}");
            assert!(!session_admits(kernel, 0, 0, &BIG), "{kernel:?}");
        }
    }

    #[test]
    fn edges_past_32_bit_indexing_are_refused_whatever_the_memory() {
        let mut shape = unit_shape();
        shape.edges = u32::MAX as usize / 2 + 1;
        for kernel in KERNELS {
            let err = footprint(kernel, &shape, &ROOMY).unwrap_err();
            assert!(
                matches!(err, CapacityError::Buffer { .. }),
                "{kernel:?}: {err:?}"
            );
        }
    }

    /// Planning memory far past any model here, so only an index bound can
    /// refuse one.
    const HUGE: DeviceLimits = DeviceLimits {
        memory_bytes: 1 << 60,
        max_buffer_bytes: 1 << 60,
    };

    fn edgeless(nodes: usize, precision: Precision) -> ModelShape {
        ModelShape {
            nodes,
            edges: 0,
            max_degree: 0,
            precision,
            dense_precision: precision,
            betas: 64,
            reads: 256,
        }
    }

    /// The SA global build indexes entry `i` of thread `t` as
    /// `i * num_threads + t` in 32 bits (`sampler::encode_batch_storage`),
    /// so one problem of 256 reads holds at most `u32::MAX / 256` nodes.
    #[test]
    fn the_capacity_model_mirrors_the_sa_global_index_guard() {
        let last = u32::MAX as usize / 256;
        let fits = footprint(Kernel::Sa, &edgeless(last, Precision::Int32), &HUGE).unwrap();
        assert_eq!(fits.storage, Storage::Spill);
        assert_eq!(
            footprint(Kernel::Sa, &edgeless(last + 1, Precision::Int32), &HUGE),
            Err(CapacityError::Index {
                entries: (last + 1) * 256,
                max: u32::MAX as usize
            })
        );
    }

    /// The multi-spin kernel indexes each threadgroup's words as
    /// `threadgroup * N` in 32 bits: 8 words of 256 reads. Its packed output
    /// index, 32 bytes per node at 256 reads, binds first.
    #[test]
    fn the_capacity_model_mirrors_the_multi_spin_index_guard() {
        let last = u32::MAX as usize / 8;
        let output_last = (u32::MAX as usize / 256) * 8;
        footprint(Kernel::Msa, &edgeless(output_last, Precision::Int32), &HUGE).unwrap();
        assert!(matches!(
            footprint(Kernel::Msa, &edgeless(last + 1, Precision::Int32), &HUGE),
            Err(CapacityError::Index { .. })
        ));
    }

    /// The chromatic Gibbs builds index the RNG streams as
    /// `(sample * 256 + thread) * 4` in 32 bits; the shared and dense builds
    /// also index the spins as `sample * N`. The spill build addresses its
    /// spins in 64 bits.
    #[test]
    fn the_gibbs_index_guard_bounds_the_rng_streams_and_the_shared_spins() {
        let shape = edgeless(4_000, Precision::Int8);
        let samples = u32::MAX as usize / (256 * 4);
        let problems = samples / 256;
        assert_eq!(
            check_indices(Kernel::Gibbs, Storage::Spill, &shape, problems),
            Ok(())
        );
        assert!(check_indices(Kernel::Gibbs, Storage::Spill, &shape, problems + 1).is_err());
        // `sample * N` binds first on the shared build.
        let shared = u32::MAX as usize / (256 * 4_000);
        assert_eq!(
            check_indices(Kernel::Gibbs, Storage::Threadgroup, &shape, shared),
            Ok(())
        );
        assert!(check_indices(Kernel::Gibbs, Storage::Threadgroup, &shape, shared + 1).is_err());
    }

    /// The SA and Gibbs kernels read their tiled CSR copies through `int`
    /// offsets (`sampler::upload_inputs`); the multi-spin kernel reads one
    /// untiled copy.
    #[test]
    fn the_tiled_csr_offsets_stay_in_int_range() {
        let shape = ModelShape {
            edges: 1_000_000,
            max_degree: 1_000,
            reads: 32,
            ..edgeless(2_000, Precision::Int8)
        };
        let copies = i32::MAX as usize / 2_000_000;
        for kernel in [Kernel::Sa, Kernel::Gibbs] {
            assert_eq!(
                check_indices(kernel, Storage::Spill, &shape, copies),
                Ok(()),
                "{kernel:?}"
            );
            assert!(
                check_indices(kernel, Storage::Spill, &shape, copies + 1).is_err(),
                "{kernel:?}"
            );
        }
    }

    /// The multi-spin kernel reads one shared CSR structure but tiles the
    /// couplings per problem through `int` offsets, and indexes its packed
    /// output as `(problem * reads + read) * packed_size + byte` in 32 bits.
    #[test]
    fn the_multi_spin_coupling_offsets_and_output_index_are_32_bit() {
        let shape = ModelShape {
            edges: 1_000_000,
            max_degree: 1_000,
            reads: 32,
            ..edgeless(2_000, Precision::Int32)
        };
        let copies = i32::MAX as usize / 2_000_000;
        assert_eq!(
            check_indices(Kernel::Msa, Storage::Spill, &shape, copies),
            Ok(())
        );
        assert!(check_indices(Kernel::Msa, Storage::Spill, &shape, copies + 1).is_err());
        // One problem of 256 reads: the output index binds before the
        // per-word state at `256 * ceil(N / 8)` entries.
        let packed = |nodes: usize| 256 * nodes.div_ceil(8);
        let last = (u32::MAX as usize / 256) * 8;
        assert!(packed(last) <= u32::MAX as usize);
        assert!(packed(last + 8) > u32::MAX as usize);
        let at = |nodes| {
            check_indices(
                Kernel::Msa,
                Storage::Spill,
                &edgeless(nodes, Precision::Int32),
                1,
            )
        };
        assert_eq!(at(last), Ok(()));
        assert!(at(last + 8).is_err());
    }

    /// A dense row of an `n`-node model is indexed in 32 bits: `n` cells,
    /// or the `2 * ceil(n / 32)` words of a bit matrix.
    #[test]
    fn the_dense_row_index_is_32_bit() {
        let at = |nodes, precision| {
            check_indices(Kernel::Msa, Storage::Dense, &edgeless(nodes, precision), 1)
        };
        assert_eq!(at(65_535, Precision::Int32), Ok(()));
        assert!(at(65_536, Precision::Int32).is_err());
        assert_eq!(at(65_536, Precision::Binary), Ok(()));
    }

    #[test]
    fn fit_is_monotone_in_the_node_count() {
        let limits = DeviceLimits {
            memory_bytes: 1 << 25,
            max_buffer_bytes: 1 << 25,
        };
        for kernel in KERNELS {
            let reads = MAX_READS;
            for connectivity in [Connectivity::Degree(20), Connectivity::Complete] {
                let mut failed = false;
                for nodes in (1..40_000).step_by(97) {
                    let fits =
                        footprint(kernel, &shape_for(connectivity, nodes, reads), &limits).is_ok();
                    assert!(!(failed && fits), "{kernel:?} {connectivity:?} {nodes}");
                    failed |= !fits;
                }
                assert!(
                    failed,
                    "{kernel:?} {connectivity:?} never reached the limit"
                );
            }
        }
    }

    #[test]
    fn max_model_is_none_when_one_node_does_not_fit() {
        let tiny = DeviceLimits {
            memory_bytes: 16,
            max_buffer_bytes: 16,
        };
        for kernel in KERNELS {
            let reads = MAX_READS;
            for connectivity in [Connectivity::Degree(20), Connectivity::Complete] {
                assert!(
                    max_model(kernel, connectivity, Precision::Binary, &tiny, reads).is_none(),
                    "{kernel:?} {connectivity:?}"
                );
            }
            // A zero `max_nodes` would advertise no bound, so the limit is
            // an error.
            assert_eq!(
                advertised_nodes(kernel, &tiny, None),
                Err(CapacityError::Nodes { max: 0 })
            );
            assert_eq!(advertised_couplers(kernel, &tiny), 0);
        }
    }

    #[test]
    fn weighted_lane_takes_f32_while_flip_costs_are_exact_in_float() {
        // (largest local field in coefficient steps, lane)
        for (field_max, lane) in [
            (0, MsaLane::F32),
            (14_642, MsaLane::F32),
            ((1 << 23) - 1, MsaLane::F32),
            (1 << 23, MsaLane::I32),
            (
                i64::from(crate::representation::WIDE_MAX_FIELD),
                MsaLane::I32,
            ),
        ] {
            assert_eq!(msa_weighted_lane(field_max), lane, "field {field_max}");
        }
    }

    #[test]
    fn msa_routes_by_density_and_footprint() {
        let tiers = runnable_storages(Kernel::Msa);
        let at_shape = |shape: &ModelShape| {
            let direct = route_msa_storage(shape, MsaLane::I32, &ROOMY, tiers);
            let routed = route(Kernel::Msa, shape, MsaLane::I32, &ROOMY, tiers, || true)
                .unwrap()
                .storage;
            assert_eq!(direct, routed);
            routed
        };
        let shape_for_prec = |conn: Connectivity, nodes: usize, prec: Precision| {
            let (edges, max_degree) = conn.size(nodes);
            ModelShape {
                nodes,
                edges,
                max_degree,
                precision: prec,
                dense_precision: prec,
                betas: 64,
                reads: 128,
            }
        };

        // Low-density sparse graphs past degree 62 route to Spill.
        for d in [62, 63, 128, 256] {
            for prec in [
                Precision::Binary,
                Precision::Int8Scaled,
                Precision::Int32,
                Precision::Float32,
            ] {
                let shape = shape_for_prec(Connectivity::Degree(d), 10_000, prec);
                assert_eq!(
                    at_shape(&shape),
                    Storage::Spill,
                    "N=10,000 deg={d} {prec:?} should route to Spill"
                );
            }
        }

        // Hub-heavy sparse graph (N=20,000, E=20,000, max_degree=200, density ~0.0001).
        for prec in [
            Precision::Binary,
            Precision::Int8Scaled,
            Precision::Int32,
            Precision::Float32,
        ] {
            let hub = ModelShape {
                nodes: 20_000,
                edges: 20_000,
                max_degree: 200,
                precision: prec,
                dense_precision: prec,
                betas: 64,
                reads: 128,
            };
            assert_eq!(
                at_shape(&hub),
                Storage::Spill,
                "hub graph {prec:?} should route to Spill"
            );
        }

        // High-density graph past speed crossover (N=5,000, deg=4,300, density=0.8602 > 0.85).
        for prec in [
            Precision::Binary,
            Precision::Int8Scaled,
            Precision::Int32,
            Precision::Float32,
        ] {
            let dense_shape = shape_for_prec(Connectivity::Degree(4_300), 5_000, prec);
            assert_eq!(
                at_shape(&dense_shape),
                Storage::Dense,
                "N=5,000 deg=4,300 {prec:?} should route to Dense"
            );
        }

        // Measured N=4,000 deg=1,900 (density=0.4751): below weighted full-load
        // speed crossovers (0.80/0.82/0.85) and dense per_instance_bytes exceeds
        // CSR per_instance_bytes (`col_ind` is shared across the batch), so all
        // three weighted precisions stay sparse (`Threadgroup`), matching the
        // measured M4 Max full-load data where sparse beats dense by 7.1x-8.3x.
        // Binary takes Dense via the 0.38 full-load speed crossover.
        assert_eq!(
            at_shape(&shape_for_prec(
                Connectivity::Degree(1_900),
                4_000,
                Precision::Binary
            )),
            Storage::Dense
        );
        for prec in [Precision::Int8Scaled, Precision::Int32, Precision::Float32] {
            assert_eq!(
                at_shape(&shape_for_prec(Connectivity::Degree(1_900), 4_000, prec)),
                Storage::Threadgroup,
                "N=4,000 deg=1,900 {prec:?} stays sparse (density 0.4751 < crossover and CSR < dense per-instance bytes)"
            );
        }

        // Measured N=2,000 deg=1,400 (density=0.7004): below weighted full-load
        // speed crossovers (0.80/0.82/0.85), so weighted precisions stay sparse
        // (`Threadgroup`) where full-load sparse beats dense by 2.85x-2.91x;
        // Binary takes Dense via the 0.38 speed crossover.
        assert_eq!(
            at_shape(&shape_for_prec(
                Connectivity::Degree(1_400),
                2_000,
                Precision::Binary
            )),
            Storage::Dense
        );
        for prec in [Precision::Int8Scaled, Precision::Int32, Precision::Float32] {
            assert_eq!(
                at_shape(&shape_for_prec(Connectivity::Degree(1_400), 2_000, prec)),
                Storage::Threadgroup,
                "N=2,000 deg=1,400 {prec:?} stays sparse (Threadgroup)"
            );
        }

        // Intermediate density (N=4,000, deg=600, density=0.15): below Binary
        // full-load speed crossover (0.38) and below dense-vs-sparse footprint
        // parity (~0.254), so all four precisions stay sparse (`Threadgroup`),
        // where full-load sparse binary beats dense by 10.16x.
        for prec in [
            Precision::Binary,
            Precision::Int8Scaled,
            Precision::Int32,
            Precision::Float32,
        ] {
            assert_eq!(
                at_shape(&shape_for_prec(Connectivity::Degree(600), 4_000, prec)),
                Storage::Threadgroup,
                "N=4,000 deg=600 {prec:?} should stay sparse (Threadgroup)"
            );
        }

        // N=4,000 deg=1,600 (density=0.4001 > 0.38 binary full-load crossover):
        // Binary routes to Dense while weighted precisions stay sparse.
        assert_eq!(
            at_shape(&shape_for_prec(
                Connectivity::Degree(1_600),
                4_000,
                Precision::Binary
            )),
            Storage::Dense
        );
        for prec in [Precision::Int8Scaled, Precision::Int32, Precision::Float32] {
            assert_eq!(
                at_shape(&shape_for_prec(Connectivity::Degree(1_600), 4_000, prec)),
                Storage::Threadgroup,
                "N=4,000 deg=1,600 {prec:?} should stay sparse (Threadgroup)"
            );
        }

        // Measured N=4,000 binary below the 0.38 full-load speed crossover
        // (deg=1,024 density=0.2561 and deg=1,500 density=0.3751) must stay
        // sparse (`Threadgroup`) even though dense per-instance bytes are
        // smaller, because full-load sparse beats serialized dense by 1.90x at
        // deg=1,024. Small rings (N=16, N=32) also stay sparse so stream
        // batching stays enabled.
        for deg in [1_024, 1_500] {
            assert_eq!(
                at_shape(&shape_for_prec(
                    Connectivity::Degree(deg),
                    4_000,
                    Precision::Binary
                )),
                Storage::Threadgroup,
                "N=4,000 deg={deg} Binary must stay sparse below 0.38 crossover"
            );
        }
        for n in [16, 32] {
            assert_eq!(
                at_shape(&shape_for_prec(
                    Connectivity::Degree(2),
                    n,
                    Precision::Binary
                )),
                Storage::Threadgroup,
                "N={n} ring must stay sparse for multi-job stream batching"
            );
        }

        // Below the speed crossover, when sparse CSR exceeds memory limits but
        // dense fits, routing still falls back to Dense.
        let mixed_i8 = ModelShape {
            precision: Precision::Int32,
            dense_precision: Precision::Int8Scaled,
            ..shape_for_prec(Connectivity::Degree(600), 2_000, Precision::Int32)
        };
        let in_flight = instances(Kernel::Msa, mixed_i8.reads);
        let batches = batches_in_flight(Kernel::Msa);
        let dense_bytes = lane_footprint_in(
            Kernel::Msa,
            &mixed_i8,
            MsaLane::I32,
            &ROOMY,
            &[Storage::Dense],
        )
        .unwrap()
        .total(in_flight, batches);
        let sparse_bytes = lane_footprint_in(
            Kernel::Msa,
            &mixed_i8,
            MsaLane::I32,
            &ROOMY,
            &[Storage::Threadgroup],
        )
        .unwrap()
        .total(in_flight, batches);
        assert!(dense_bytes < sparse_bytes);
        // `usable_bytes` reserves 20% headroom, so place the usable budget
        // strictly between `dense_bytes` and `sparse_bytes`.
        let tight_sparse = DeviceLimits {
            memory_bytes: (dense_bytes + (sparse_bytes - dense_bytes) / 2) * 5 / 4,
            max_buffer_bytes: ROOMY.max_buffer_bytes,
        };
        assert_eq!(
            route_msa_storage(&mixed_i8, MsaLane::I32, &tight_sparse, tiers),
            Storage::Dense
        );

        // Complete graph at N = MSA_DENSE_MIN_NODES routes to Dense for all precisions;
        // N = 20 weighted stays Threadgroup; N = 50,000 (> MSA_DENSE_MAX_NODES) routes to Spill.
        for prec in [
            Precision::Binary,
            Precision::Int8Scaled,
            Precision::Int32,
            Precision::Float32,
        ] {
            assert_eq!(
                at_shape(&shape_for_prec(
                    Connectivity::Complete,
                    MSA_DENSE_MIN_NODES,
                    prec
                )),
                Storage::Dense,
                "K_{MSA_DENSE_MIN_NODES} {prec:?}"
            );
            assert_eq!(
                route_msa_storage(
                    &shape_for_prec(Connectivity::Complete, 50_000, prec),
                    MsaLane::I32,
                    &ROOMY,
                    tiers
                ),
                Storage::Spill,
                "K_50000 {prec:?} exceeds MSA_DENSE_MAX_NODES"
            );
            assert_eq!(
                at_shape(&shape_for_prec(Connectivity::Degree(30_000), 50_000, prec)),
                Storage::Spill,
                "N=50,000 deg=30,000 (density 0.60) {prec:?} exceeds MSA_DENSE_MAX_NODES"
            );
        }
        for prec in [Precision::Int8Scaled, Precision::Int32, Precision::Float32] {
            assert_eq!(
                at_shape(&shape_for_prec(Connectivity::Complete, 20, prec)),
                Storage::Threadgroup,
                "K_20 {prec:?} below MSA_DENSE_MIN_NODES should stay sparse"
            );
        }

        // Repeated-coupler graph past the density crossover (K_64 + (0, 1))
        // falls back to Threadgroup under routed_runnable_footprint.
        let k64 = complete_graph(64);
        let k64_dup = with_edge(&k64, (0, 1));
        for prec in [
            Precision::Binary,
            Precision::Int8Scaled,
            Precision::Int32,
            Precision::Float32,
        ] {
            let clean_shape = ModelShape {
                precision: prec,
                dense_precision: prec,
                ..shape_of(&k64)
            };
            let dup_shape = ModelShape {
                precision: prec,
                dense_precision: prec,
                ..shape_of(&k64_dup)
            };
            assert_eq!(
                routed_runnable_footprint(Kernel::Msa, &k64, &clean_shape, &ROOMY)
                    .unwrap()
                    .storage,
                Storage::Dense,
                "clean K_64 {prec:?}"
            );
            assert_eq!(
                routed_runnable_footprint(Kernel::Msa, &k64_dup, &dup_shape, &ROOMY)
                    .unwrap()
                    .storage,
                Storage::Threadgroup,
                "duplicate-edge K_64 {prec:?}"
            );
        }

        // max_model with Connectivity::Degree(64) finds sparse models far larger
        // than MSA_DENSE_MAX_NODES (46,340).
        for prec in [
            Precision::Binary,
            Precision::Int8Scaled,
            Precision::Int32,
            Precision::Float32,
        ] {
            let (shape, fp) = max_model(Kernel::Msa, Connectivity::Degree(64), prec, &ROOMY, 128)
                .unwrap_or_else(|| panic!("max_model deg 64 {prec:?} returned None"));
            assert!(
                shape.nodes > MSA_DENSE_MAX_NODES,
                "deg 64 {prec:?}: expected nodes > {MSA_DENSE_MAX_NODES}, got {}",
                shape.nodes
            );
            assert_eq!(fp.storage, Storage::Spill, "deg 64 {prec:?}");
        }
    }

    #[test]
    fn dense_msa_charges_by_replica_drops_rng_and_admits_1024_reads() {
        let shape = ModelShape {
            nodes: 1_000,
            edges: 1_000 * 999 / 2,
            max_degree: 999,
            precision: Precision::Int32,
            dense_precision: Precision::Int32,
            betas: 64,
            reads: 1_024,
        };
        let persist = persistent_buffers(Kernel::Msa, &shape, false);
        let words = 1_024 / MSA_LANES;
        let expected_state = words * 1_000 * 4;
        let expected_by_replica = 1_000usize.div_ceil(32) * 1_024 * 4;
        assert_eq!(persist, vec![expected_state, expected_by_replica]);

        let i32_fp =
            lane_footprint_in(Kernel::Msa, &shape, MsaLane::I32, &ROOMY, &[Storage::Dense])
                .expect("1,024-read dense MSA I32 admits");
        let f32_fp =
            lane_footprint_in(Kernel::Msa, &shape, MsaLane::F32, &ROOMY, &[Storage::Dense])
                .expect("1,024-read dense MSA F32 admits");
        assert_eq!(i32_fp.storage, Storage::Dense);
        assert_eq!(f32_fp.storage, Storage::Dense);
        // F32 omits the 64 rung pairs per instance and the 512 KB shared neglog table.
        assert_eq!(
            i32_fp.per_instance_bytes - f32_fp.per_instance_bytes,
            64 * RUNG_PAIR_BYTES
        );
        assert_eq!(i32_fp.shared_bytes - f32_fp.shared_bytes, WIDE_TABLE_BYTES);

        let too_many = ModelShape {
            reads: 1_025,
            ..shape
        };
        assert_eq!(
            lane_footprint_in(
                Kernel::Msa,
                &too_many,
                MsaLane::F32,
                &ROOMY,
                &[Storage::Dense]
            ),
            Err(CapacityError::Reads {
                reads: 1_025,
                max: 1_024,
            })
        );
    }

    #[test]
    fn route_msa_enforces_tier_and_node_bounds_and_saturates_huge_degree() {
        let shape_at = |nodes: usize, edges: usize, max_degree: usize| ModelShape {
            nodes,
            edges,
            max_degree,
            precision: Precision::Int32,
            dense_precision: Precision::Int32,
            betas: 64,
            reads: 128,
        };

        // Empty tiers must fail in `route` and must not select `Storage::Dense`.
        let normal = shape_at(64, 64 * 63 / 2, 63);
        assert_ne!(
            route_msa_storage(&normal, MsaLane::I32, &ROOMY, &[]),
            Storage::Dense
        );
        let _ = route(Kernel::Msa, &normal, MsaLane::I32, &ROOMY, &[], || true).unwrap_err();

        // Dense-only tier slices must reject `nodes < 2` and `nodes > MSA_DENSE_MAX_NODES`
        // in both `route` and shared `lane_footprint_in` (used by `DenseMode::Forced`).
        for nodes in [0, 1, MSA_DENSE_MAX_NODES + 1] {
            let edges = usize::from(nodes > MSA_DENSE_MAX_NODES) * 100;
            let max_degree = usize::from(nodes > MSA_DENSE_MAX_NODES) * 2;
            let out_of_bounds = shape_at(nodes, edges, max_degree);
            assert_ne!(
                route_msa_storage(&out_of_bounds, MsaLane::I32, &ROOMY, &[Storage::Dense]),
                Storage::Dense,
                "nodes={nodes} must not route to Dense"
            );
            assert_eq!(
                route(
                    Kernel::Msa,
                    &out_of_bounds,
                    MsaLane::I32,
                    &ROOMY,
                    &[Storage::Dense],
                    || true,
                ),
                Err(CapacityError::Nodes {
                    max: MSA_DENSE_MAX_NODES,
                }),
                "route dense-only must reject nodes={nodes}"
            );
            assert_eq!(
                lane_footprint_in(
                    Kernel::Msa,
                    &out_of_bounds,
                    MsaLane::I32,
                    &ROOMY,
                    &[Storage::Dense],
                ),
                Err(CapacityError::Nodes {
                    max: MSA_DENSE_MAX_NODES,
                }),
                "lane_footprint_in dense-only must reject nodes={nodes}"
            );
        }
        // Both inclusive boundaries (`2` and `MSA_DENSE_MAX_NODES`) admit under roomy limits.
        let roomy_dense = DeviceLimits {
            memory_bytes: 64 << 30,
            max_buffer_bytes: 64 << 30,
        };
        let min_bound = shape_at(2, 1, 1);
        assert_eq!(
            lane_footprint_in(
                Kernel::Msa,
                &min_bound,
                MsaLane::I32,
                &roomy_dense,
                &[Storage::Dense],
            )
            .expect("nodes=2 must admit dense MSA")
            .storage,
            Storage::Dense
        );
        let max_bound = ModelShape {
            nodes: MSA_DENSE_MAX_NODES,
            edges: MSA_DENSE_MAX_NODES,
            max_degree: 2,
            precision: Precision::Binary,
            dense_precision: Precision::Binary,
            betas: 8,
            reads: 128,
        };
        assert_eq!(
            lane_footprint_in(
                Kernel::Msa,
                &max_bound,
                MsaLane::I32,
                &roomy_dense,
                &[Storage::Dense],
            )
            .expect("nodes=MSA_DENSE_MAX_NODES must admit dense MSA")
            .storage,
            Storage::Dense
        );

        // `Connectivity::Degree(usize::MAX)` must not overflow in `max_model_in`.
        let found = max_model_in(
            Kernel::Msa,
            Connectivity::Degree(usize::MAX),
            Precision::Int32,
            &ROOMY,
            128,
            runnable_storages(Kernel::Msa),
        )
        .expect("max_model_in with Degree(usize::MAX) should find a model without overflow");
        assert!(found.0.nodes >= 2);
        let dense_found = max_model_in(
            Kernel::Msa,
            Connectivity::Degree(usize::MAX),
            Precision::Int32,
            &ROOMY,
            128,
            &[Storage::Dense],
        )
        .expect("dense-only max_model_in with Degree(usize::MAX) should fit");
        assert!(dense_found.0.nodes <= MSA_DENSE_MAX_NODES);
    }
}
