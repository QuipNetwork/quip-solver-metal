// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Metal Torus solver (Collective Switched Motion; Zick, Shukla, Marakov,
//! arXiv:2605.30355): the sampler behind `quip-metal-torus`.
//!
//! Each spin relaxes to a continuous angle in `[0, 360)` degrees. A sweep
//! applies fixed-size sign steps one proper edge-colour class at a time so
//! every edge in a class updates in parallel without races. Local fields
//! couple each node to a per-trial moving ghost angle that steps against the
//! net field torque. Every [`DWT_PERIOD`] sweeps a dual-window twist rotates
//! angles near a random axis. After annealing, [`BISECTORS`] circle bisectors
//! are scored on the GPU and the host scores the winning spin vector with
//! [`quip_solver_core::quip_protocol::scoring::energy_milli`].
//!
//! When one trial's angle row (`n * 4` bytes) fits in Apple Silicon's dynamic
//! threadgroup memory budget (`32,768 - 256 = 32,512` bytes, up to 8,128
//! nodes), `torus_anneal_tg` keeps the angles on chip across every sweep in a
//! command buffer chunk. Larger graphs fall back to `torus_anneal_global`.
//! `beta_range`, `sweeps_per_beta`, and `schedule` are ignored because this
//! dynamics has no inverse temperature.

use crate::capacity::{CapacityError, DeviceLimits};
use crate::metal_device::{MetalDevice, PipelineId};
use metal::{MTLCommandBufferStatus, MTLSize};
use quip_solver_core::quip_proto::v1::{Algorithm, Backend};
use quip_solver_core::quip_protocol::scoring::energy_milli;
use quip_solver_core::{
    BackendIdentity, IsingGraph, ModelLimits, OpenError, SampleError, SampleParams, Sampler,
    SamplerResult, EXACT_COEFFICIENTS_FEATURE,
};
use std::collections::HashSet;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, PoisonError};

/// Circle bisectors evaluated per trial (angles `k * 180 / BISECTORS`).
pub const BISECTORS: u32 = 100;
/// Edge and node updates per command-buffer chunk to stay well below the
/// macOS GPU watchdog ceiling (< 400 ms per command buffer) while keeping
/// submission overhead low.
///
/// Calibrated on Apple M4 Max (40 GPU cores) on the 4,577-node, 41,515-edge
/// Advantage2 graph (1,000-sweep warmed probes + 20,000-sweep validation):
/// - `Shared`, 64 reads: 27.43 ms/1k sweeps (~150 ms per 5,423-sweep chunk)
/// - `Shared`, 256 reads: 83.05–96.53 ms/1k sweeps (~131 ms per 1,355-sweep chunk)
/// - `Global`, 64 reads: 39.29–42.87 ms/1k sweeps (~232 ms per chunk)
/// - `Global`, 256 reads: 131.43–135.19 ms/1k sweeps (~183 ms per chunk)
pub const WORK_PER_LAUNCH: usize = 16_000_000_000;
/// Maximum estimated work units permitted in a single anneal sweep or in one
/// trial of bisector scoring. `WORK_PER_LAUNCH` targets ~130–230 ms on Apple
/// M4 Max (strictly below the 400 ms macOS GPU watchdog ceiling); capping one
/// sweep or one bisector trial at `2 * WORK_PER_LAUNCH` rejects oversized
/// single-launch workloads before allocating GPU buffers.
pub const MAX_SINGLE_SWEEP_WORK: usize = WORK_PER_LAUNCH * 2;
/// Equivalent edge/node work units charged per edge-colour class barrier
/// (`threadgroup_barrier` inside the colour loop) when sizing launch chunks.
///
/// Calibrated on Apple M4 Max on a 4,577-node star (4,576 colours) and the
/// 4,577-node Advantage2 graph (26 colours) so both stay in the ~150–250 ms
/// target band (strictly below the 400 ms macOS GPU watchdog ceiling) across
/// `Shared` and `Global` storage.
const COLOUR_BARRIER_WORK: usize = 384;
/// Required Metal SIMD execution width for both annealing kernels.
const TORUS_SIMD_WIDTH: usize = 32;
/// Dual-window twist period in sweeps.
pub const DWT_PERIOD: u32 = 3;
/// Sweeps at or below which [`schedule`] holds the short-trial parameters.
pub const SCHEDULE_SHORT_SWEEPS: usize = 100_000;
/// Sweeps at or above which [`schedule`] reaches the long-trial parameters.
pub const SCHEDULE_LONG_SWEEPS: usize = 2_000_000;
/// Apple Silicon maximum threadgroup memory per threadgroup (32 KiB).
const APPLE_TG_MEMORY_BYTES: usize = 32 * 1024;
/// Static threadgroup memory reserved by `torus_anneal_tg` (`partial[32]` +
/// `ref_angle`, padded to 256 bytes for alignment headroom).
const SMEM_STATIC_RESERVE: usize = 256;
/// Maximum threads per threadgroup for global-memory launches.
const GLOBAL_MAX_THREADS: usize = 1024;
/// Maximum trials packed into one global-memory threadgroup (matches
/// `partial[32]` and `refs[32]` in `kernels/torus.metal`).
const MAX_TRIALS_PER_GROUP: usize = 32;

/// Adapt envelope for `quip-metal-torus`: continuous-angle sweeps are cheaper
/// per sweep than discrete Metropolis and target thousands of sweeps per trial.
pub const TORUS_ADAPT: quip_solver_core::adapt::AdaptBounds =
    quip_solver_core::adapt::AdaptBounds {
        min_sweeps: 1_000,
        max_sweeps: 100_000,
        min_reads: 64,
        max_reads: 256,
        reads_solution_min_factor: 0,
        reads_solution_max_factor: 0,
        reads_solution_floor_factor: 0,
    };

/// Model limits for `quip-metal-torus`: arbitrary degree and normalized `f32`
/// dynamics with exact host scoring.
pub const TORUS_LIMITS: ModelLimits = ModelLimits {
    max_degree: Some(0),
    max_local_field_milli: None,
    exact_resolution_milli: Some(1),
};

/// Worst-case padded trial count across all valid global-memory
/// trials-per-threadgroup packings (`1..=MAX_TRIALS_PER_GROUP`).
const fn max_padded_trials(reads: usize) -> usize {
    let mut best = reads;
    let mut tpt = 1;
    while tpt <= MAX_TRIALS_PER_GROUP {
        let padded = reads.next_multiple_of(tpt);
        if padded > best {
            best = padded;
        }
        tpt += 1;
    }
    best
}

/// Checked Metal buffer footprint for one Torus solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TorusFootprint {
    x_bytes: usize,
    ghost_bytes: usize,
    e_bytes: usize,
}

/// Compute the exact Metal buffer footprint for `(n, m, reads, padded_trials,
/// colours)` and check every individual buffer against `limits.max_buffer_bytes`
/// and the aggregate against `limits.usable_bytes()`.
fn torus_footprint(
    n: usize,
    m: usize,
    reads: usize,
    padded_trials: usize,
    colours: usize,
    limits: &DeviceLimits,
) -> Option<TorusFootprint> {
    let src_bytes = m.max(1).checked_mul(4)?;
    let dst_bytes = m.max(1).checked_mul(4)?;
    let weight_bytes = m.max(1).checked_mul(4)?;
    let cstart_bytes = colours.checked_add(1)?.checked_mul(4)?;
    let h_bytes = n.checked_mul(4)?;
    let x_bytes = padded_trials.checked_mul(n)?.checked_mul(4)?;
    let ghost_bytes = padded_trials.checked_mul(4)?;
    let e_bytes = reads.checked_mul(BISECTORS as usize)?.checked_mul(4)?;

    let all = [
        src_bytes,
        dst_bytes,
        weight_bytes,
        cstart_bytes,
        h_bytes,
        x_bytes,
        ghost_bytes,
        e_bytes,
    ];
    if all.into_iter().any(|b| b > limits.max_buffer_bytes) {
        return None;
    }
    let total_bytes = all.into_iter().try_fold(0usize, usize::checked_add)?;
    if total_bytes > limits.usable_bytes() {
        return None;
    }
    Some(TorusFootprint {
        x_bytes,
        ghost_bytes,
        e_bytes,
    })
}

/// Backend identity for `quip-metal-torus` on a device with `limits`,
/// optionally capped by `--max-nodes`.
///
/// `max_nodes` and `max_edges` are derived from the same checked
/// `torus_footprint` model used by runtime admission at
/// `TORUS_ADAPT.max_reads` (256) and `max_padded_trials(TORUS_ADAPT.max_reads)`
/// (280), accounting for every buffer (`angles`, `ghost`, `bisector_energies`,
/// `colour_offsets`, `h`, and edge arrays) and all valid global-memory
/// `force_width` packings so every model within `(max_nodes, max_edges)` fits
/// both `limits.usable_bytes()` and `limits.max_buffer_bytes`.
///
/// # Errors
///
/// [`CapacityError::Nodes`] naming the limit when `max_nodes` is 0 or exceeds
/// what fits `limits`, or when no model fits `limits`.
pub fn metal_torus_identity(
    limits: &DeviceLimits,
    max_nodes: Option<usize>,
) -> Result<BackendIdentity, CapacityError> {
    let usable = limits.usable_bytes();
    let max_reads = TORUS_ADAPT.max_reads as usize;
    let max_padded = max_padded_trials(max_reads);
    let angle_per_node = max_padded
        .checked_mul(4)
        .ok_or(CapacityError::Nodes { max: 0 })?;
    let per_node = angle_per_node
        .checked_add(4)
        .ok_or(CapacityError::Nodes { max: 0 })?;
    // Worst-case per-edge footprint: eu (4 B) + ev (4 B) + ej (4 B) + up to
    // one cstart entry per edge (4 B) = 16 B/edge.
    let per_edge = 16usize;

    let ghost_bytes = max_padded
        .checked_mul(4)
        .ok_or(CapacityError::Nodes { max: 0 })?;
    let e_bytes = max_reads
        .checked_mul(BISECTORS as usize)
        .and_then(|v| v.checked_mul(4))
        .ok_or(CapacityError::Nodes { max: 0 })?;
    let fixed_bytes = ghost_bytes
        .checked_add(e_bytes)
        .and_then(|v| v.checked_add(4))
        .ok_or(CapacityError::Nodes { max: 0 })?;

    if ghost_bytes > limits.max_buffer_bytes
        || e_bytes > limits.max_buffer_bytes
        || 4 > limits.max_buffer_bytes
        || usable < fixed_bytes
    {
        return Err(CapacityError::Nodes { max: 0 });
    }
    let rem = usable - fixed_bytes;
    if rem < per_node.saturating_add(per_edge) {
        return Err(CapacityError::Nodes { max: 0 });
    }

    // Split remaining memory between node buffers and edge/colour buffers so
    // any combined (max_nodes, max_edges) model fits at max_reads.
    let node_budget = (rem / 2).max(per_node).min(rem - per_edge);
    let fit_nodes = (node_budget / per_node)
        .min(limits.max_buffer_bytes / angle_per_node)
        .min(u32::MAX as usize);
    if fit_nodes == 0 {
        return Err(CapacityError::Nodes { max: 0 });
    }
    let nodes = match max_nodes {
        Some(cap) if cap == 0 || cap > fit_nodes => {
            return Err(CapacityError::Nodes { max: fit_nodes });
        }
        Some(cap) => cap,
        None => fit_nodes,
    };

    let edge_budget = rem.saturating_sub(nodes.saturating_mul(per_node));
    // cstart has (colours + 1) entries <= (m + 1) entries, so (m + 1) * 4 <= max_buffer_bytes.
    let fit_edges = (edge_budget / per_edge)
        .min((limits.max_buffer_bytes / 4).saturating_sub(1))
        .min(u32::MAX as usize);
    if fit_edges == 0 {
        return Err(CapacityError::Nodes { max: 0 });
    }

    // Verify both advertised corners against the exact runtime footprint check.
    if torus_footprint(nodes, fit_edges, max_reads, max_padded, fit_edges, limits).is_none()
        || torus_footprint(nodes, 0, max_reads, max_padded, 0, limits).is_none()
    {
        return Err(CapacityError::Nodes { max: 0 });
    }

    Ok(BackendIdentity {
        backend: Backend::Metal,
        algorithm: Algorithm::External,
        max_nodes: u32::try_from(nodes).unwrap_or(u32::MAX),
        max_edges: u32::try_from(fit_edges).unwrap_or(u32::MAX),
        features: &[EXACT_COEFFICIENTS_FEATURE],
        adapt: TORUS_ADAPT,
        limits: TORUS_LIMITS,
    })
}

/// [`metal_torus_identity`] on this host with `max_nodes` lowered to `cap`,
/// reporting `quip-metal-torus` in `--max-nodes` errors.
///
/// # Errors
///
/// [`quip_solver_core::quip_protocol::session::ExitCode::ConfigInvalid`] (64)
/// when the identity is an error.
pub fn host_torus_identity(cap: Option<usize>) -> Result<BackendIdentity, ExitCode> {
    crate::config_exit(
        metal_torus_identity(&crate::capacity::host_limits(), cap),
        "quip-metal-torus",
        cap,
    )
}

/// Sweeps per command-buffer launch for `reads` trials on a graph with `n`
/// nodes and `m` edges: at least 1 and at most 10,000.
#[must_use]
pub fn chunk_sweeps(reads: usize, n: usize, m: usize) -> usize {
    chunk_sweeps_for_colours(reads, n, m, 0)
}

/// Estimated work units of one anneal sweep across `padded_trials` trials on a
/// graph with `n` nodes, `m` edges, and `colours` sequential colour-class
/// barriers.
#[must_use]
pub const fn sweep_work(padded_trials: usize, n: usize, m: usize, colours: usize) -> usize {
    let work = n
        .saturating_add(m)
        .saturating_add(colours.saturating_mul(COLOUR_BARRIER_WORK));
    let trials = if padded_trials == 0 { 1 } else { padded_trials };
    trials.saturating_mul(work)
}

/// Estimated work units of bisector readout for one trial (`BISECTORS` circle
/// bisectors scanning `n` nodes and `m` edges).
#[must_use]
pub const fn bisect_trial_work(n: usize, m: usize) -> usize {
    (BISECTORS as usize).saturating_mul(n.saturating_add(m))
}

/// Trials per bisector command-buffer launch so each bisector dispatch stays
/// within [`WORK_PER_LAUNCH`].
#[must_use]
pub const fn bisect_chunk_trials(reads: usize, n: usize, m: usize) -> usize {
    if reads == 0 {
        return 0;
    }
    let per_trial = bisect_trial_work(n, m);
    let per_trial = if per_trial == 0 { 1 } else { per_trial };
    let chunk = WORK_PER_LAUNCH / per_trial;
    let chunk = if chunk == 0 { 1 } else { chunk };
    if chunk > reads {
        reads
    } else {
        chunk
    }
}

/// Reject single-sweep or single-trial bisector workloads whose estimated work
/// exceeds [`MAX_SINGLE_SWEEP_WORK`].
pub(crate) const fn check_watchdog_budget(
    padded_trials: usize,
    n: usize,
    m: usize,
    colours: usize,
) -> Result<(), SampleError> {
    if sweep_work(padded_trials, n, m, colours) > MAX_SINGLE_SWEEP_WORK {
        return Err(SampleError::Capacity);
    }
    if bisect_trial_work(n, m) > MAX_SINGLE_SWEEP_WORK {
        return Err(SampleError::Capacity);
    }
    Ok(())
}

/// Sweeps per command-buffer launch accounting for `colours` sequential
/// colour-class barriers per sweep.
#[doc(hidden)]
#[must_use]
pub fn chunk_sweeps_for_colours(reads: usize, n: usize, m: usize, colours: usize) -> usize {
    let per_sweep = sweep_work(reads, n, m, colours).max(1);
    (WORK_PER_LAUNCH / per_sweep).clamp(1, 10_000)
}

/// Initial step (degrees) and dual-window twist ratio for a trial of `sweeps`
/// sweeps.
///
/// Holds `(25.0, 1.0)` through [`SCHEDULE_SHORT_SWEEPS`] and interpolates
/// log-linearly down to `(14.0, 0.5)` at [`SCHEDULE_LONG_SWEEPS`], staying
/// continuous and monotone non-increasing in `sweeps`.
#[must_use]
pub fn schedule(sweeps: usize) -> (f32, f32) {
    let clamped = sweeps.max(1);
    let f = ((clamped as f64 / SCHEDULE_SHORT_SWEEPS as f64).ln()
        / (SCHEDULE_LONG_SWEEPS as f64 / SCHEDULE_SHORT_SWEEPS as f64).ln())
    .clamp(0.0, 1.0);
    let lerp = |short: f64, long: f64| (short + f * (long - short)) as f32;
    (lerp(25.0, 14.0), lerp(1.0, 0.5))
}

/// Threads per trial for a model of `n` nodes whose largest edge-colour class
/// has `max_class` edges, capped at `max_threads` (a power-of-two multiple of
/// 32).
///
/// `QUIP_TORUS_WIDTH` (a multiple of 32 in `[32, max_threads]` dividing
/// `max_threads`) overrides the automatic choice when valid.
#[must_use]
pub fn trial_width(n: usize, max_class: usize, max_threads: usize) -> usize {
    let cap = max_threads.max(32);
    if let Some(w) = std::env::var("QUIP_TORUS_WIDTH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        if w.is_multiple_of(32) && (32..=cap).contains(&w) && cap.is_multiple_of(w) {
            return w;
        }
    }
    let want = max_class.max(n.div_ceil(8)).max(1);
    want.div_ceil(32)
        .next_power_of_two()
        .saturating_mul(32)
        .min(cap)
}

/// Degree-proportional per-node set of assigned edge colours (`O(deg[v])`
/// memory, zero heap allocation for degree-1 leaves).
enum UsedColours {
    Empty,
    One(usize),
    Small(Vec<usize>),
    Set(HashSet<usize>),
}

impl UsedColours {
    fn contains(&self, c: usize) -> bool {
        match self {
            Self::Empty => false,
            Self::One(x) => *x == c,
            Self::Small(v) => v.contains(&c),
            Self::Set(s) => s.contains(&c),
        }
    }

    fn insert(&mut self, c: usize) {
        match self {
            Self::Empty => *self = Self::One(c),
            Self::One(x) => {
                let first = *x;
                *self = Self::Small(vec![first, c]);
            }
            Self::Small(v) => {
                if v.len() >= 16 {
                    let mut set: HashSet<usize> = v.iter().copied().collect();
                    set.insert(c);
                    *self = Self::Set(set);
                } else {
                    v.push(c);
                }
            }
            Self::Set(s) => {
                s.insert(c);
            }
        }
    }
}

/// Greedy proper edge colouring for arbitrary node degree in `O(n + m)` space.
///
/// Returns `(order, starts)` where `order[starts[c]..starts[c + 1]]` lists the
/// original edge indices belonging to colour class `c` (a matching: no two
/// edges in a class share an endpoint). Returns `None` if any edge endpoint is
/// out of range `0..n` or is a self-loop.
#[must_use]
pub fn edge_colouring(n: usize, edges: &[(usize, usize)]) -> Option<(Vec<usize>, Vec<usize>)> {
    for &(a, b) in edges {
        if a >= n || b >= n || a == b {
            return None;
        }
    }
    let mut used: Vec<UsedColours> = (0..n).map(|_| UsedColours::Empty).collect();
    let mut first_free = vec![0usize; n];
    let mut colour = Vec::with_capacity(edges.len());
    for &(a, b) in edges {
        let mut c = first_free[a].max(first_free[b]);
        while used[a].contains(c) || used[b].contains(c) {
            c += 1;
        }
        used[a].insert(c);
        used[b].insert(c);
        if c == first_free[a] {
            while used[a].contains(first_free[a]) {
                first_free[a] += 1;
            }
        }
        if c == first_free[b] {
            while used[b].contains(first_free[b]) {
                first_free[b] += 1;
            }
        }
        colour.push(c);
    }
    let classes = colour.iter().max().map_or(0, |c| c + 1);
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by_key(|&k| colour[k]);
    let mut starts = vec![0usize; classes + 1];
    for &c in &colour {
        starts[c + 1] += 1;
    }
    for c in 0..classes {
        starts[c + 1] += starts[c];
    }
    Some((order, starts))
}

/// Annealing storage path selected for a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TorusStorage {
    /// Angles `x[0..n]` live in on-chip dynamic threadgroup memory (1 trial/TG).
    Shared,
    /// Angles live in global device memory (for graphs exceeding threadgroup memory).
    Global,
}

/// Per-command-buffer GPU execution timings from one Torus solve.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct TorusChunkTimings {
    /// GPU milliseconds of each annealing chunk command buffer, in order.
    pub anneal_gpu_ms: Vec<f64>,
    /// Total GPU milliseconds across all bisector-scoring command buffers.
    pub bisect_gpu_ms: f64,
    /// GPU milliseconds of each bisector-scoring command buffer, in order.
    pub bisect_chunk_gpu_ms: Vec<f64>,
}

/// Scalar parameters passed at `buffer(7)` to `torus_anneal_tg` and
/// `torus_anneal_global` (`kernels/torus.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TorusAnnealParams {
    n: u32,
    colours: u32,
    sweeps_total: u32,
    sweep_begin: u32,
    sweep_end: u32,
    dwt_period: u32,
    a0: f32,
    dwt_ratio: f32,
    seed_lo: u32,
    seed_hi: u32,
    has_fields: u32,
    width: u32,
}

/// Scalar parameters passed at `buffer(8)` to `torus_bisect_global`
/// (`kernels/torus.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TorusBisectParams {
    n: u32,
    colours: u32,
    has_fields: u32,
    bisectors: u32,
    trials: u32,
    trial_offset: u32,
}

/// Metal Torus sampler bound to one Apple GPU ordinal.
pub struct TorusSampler {
    device: Arc<MetalDevice>,
    queue: metal::CommandQueue,
    max_dyn_smem: usize,
    /// Optional forced storage mode for parity tests. `None` picks threadgroup
    /// memory whenever `n * 4 <= max_dyn_smem`.
    pub force_storage: Option<TorusStorage>,
    /// Optional thread-width override for tests (power of two `< 32` or
    /// multiple of 32 up to the pipeline threadgroup limit).
    pub force_width: Option<usize>,
    /// Serializes device launches on the owned command queue.
    launch_lock: Mutex<()>,
    /// Device limits queried at open.
    pub limits: DeviceLimits,
}

impl std::fmt::Debug for TorusSampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TorusSampler")
            .field("device_index", &self.device.device_index)
            .field("max_dyn_smem", &self.max_dyn_smem)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

fn to_u32(value: usize) -> Result<u32, SampleError> {
    u32::try_from(value).map_err(|_| SampleError::Capacity)
}

fn set_value<T>(encoder: &metal::ComputeCommandEncoderRef, index: u64, value: &T) {
    encoder.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        std::ptr::from_ref(value).cast(),
    );
}

fn read_slice_f32(buffer: &metal::Buffer, len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    // SAFETY: `buffer` is `StorageModeShared` of at least `len * 4` bytes, and
    // every command buffer that wrote it has completed (`wait_until_completed`).
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), len) }.to_vec()
}

fn valid_trial_width(w: usize, max_threads: usize) -> bool {
    w >= 1
        && w <= max_threads
        && if w < 32 {
            w.is_power_of_two()
        } else {
            w.is_multiple_of(32)
        }
}

impl TorusSampler {
    /// Open Metal device `device_index` and compile (or load cached) Torus
    /// kernels.
    ///
    /// # Errors
    ///
    /// Returns [`OpenError`] if the device ordinal is invalid or Metal shader
    /// compilation / pipeline creation fails.
    pub fn open(device_index: usize) -> Result<Self, OpenError> {
        let device =
            crate::metal_device::shared(device_index).map_err(|e| OpenError(e.to_string()))?;
        let tg = device
            .pipeline(PipelineId::TorusAnnealTg)
            .map_err(|e| OpenError(e.to_string()))?;
        let global = device
            .pipeline(PipelineId::TorusAnnealGlobal)
            .map_err(|e| OpenError(e.to_string()))?;
        let _ = device
            .pipeline(PipelineId::TorusBisectGlobal)
            .map_err(|e| OpenError(e.to_string()))?;

        for (name, pipe) in [("torus_anneal_tg", tg), ("torus_anneal_global", global)] {
            let simd_width = pipe.thread_execution_width() as usize;
            if simd_width != TORUS_SIMD_WIDTH {
                return Err(OpenError(format!(
                    "{name} requires SIMD width {TORUS_SIMD_WIDTH}; device reported {simd_width}"
                )));
            }
        }

        let static_tg =
            usize::try_from(tg.static_threadgroup_memory_length()).unwrap_or(SMEM_STATIC_RESERVE);
        let max_dyn_smem = APPLE_TG_MEMORY_BYTES.saturating_sub(static_tg.max(SMEM_STATIC_RESERVE));
        let queue = device.device.new_command_queue();
        let limits = crate::capacity::host_limits()
            .with_device_buffer_limit(device.device.max_buffer_length());

        Ok(Self {
            device,
            queue,
            max_dyn_smem,
            force_storage: None,
            force_width: None,
            launch_lock: Mutex::new(()),
            limits,
        })
    }

    /// Name of the underlying Metal device.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.device.device.name()
    }

    /// Maximum dynamic threadgroup memory (bytes) available for on-chip angle
    /// rows (`32,512` bytes = 8,128 `float` nodes on Apple Silicon).
    #[must_use]
    pub fn max_dyn_smem(&self) -> usize {
        self.max_dyn_smem
    }

    /// Storage path that will be chosen for a graph with `n` nodes.
    #[must_use]
    pub fn storage_for(&self, n: usize) -> TorusStorage {
        match self.force_storage {
            Some(TorusStorage::Global) => TorusStorage::Global,
            Some(TorusStorage::Shared) | None => {
                if n.saturating_mul(4) <= self.max_dyn_smem {
                    TorusStorage::Shared
                } else {
                    TorusStorage::Global
                }
            }
        }
    }

    /// Run a job with an explicit per-launch sweep chunk override (used in
    /// tests to verify multi-chunk equivalence).
    ///
    /// # Errors
    ///
    /// Returns [`SampleError::Capacity`] when the graph or buffers do not fit
    /// device memory or kernel limits, or [`SampleError::DeviceFault`] on a
    /// Metal driver error.
    pub fn sample_with_chunk(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        chunk_override: Option<usize>,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        self.sample_with_chunk_timings(graph, params, chunk_override)
            .map(|(results, _)| results)
    }

    /// Like [`Self::sample_with_chunk`], also returning per-command-buffer GPU
    /// milliseconds for calibration and watchdog ceiling verification.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::sample_with_chunk`].
    #[doc(hidden)]
    pub fn sample_with_chunk_timings(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        chunk_override: Option<usize>,
    ) -> Result<(Vec<SamplerResult>, TorusChunkTimings), SampleError> {
        self.sample_with_chunks_timings(graph, params, chunk_override, None)
    }

    /// Like [`Self::sample_with_chunk_timings`], allowing tests to also
    /// override the per-launch bisector trial chunk size.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::sample_with_chunk`].
    #[doc(hidden)]
    pub fn sample_with_chunks_timings(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        chunk_override: Option<usize>,
        bisect_chunk_override: Option<usize>,
    ) -> Result<(Vec<SamplerResult>, TorusChunkTimings), SampleError> {
        let n = graph.num_nodes();
        let m = graph.edges.len();
        let reads = params.num_reads;

        // Enforce declared read cap before any allocation or empty-graph shortcut.
        if reads > TORUS_ADAPT.max_reads as usize {
            return Err(SampleError::Capacity);
        }

        // Validate graph shape, coefficient finiteness, and edge endpoints
        // before any empty-graph or zero-read shortcut (zero heap allocations).
        if graph.j.len() != m {
            return Err(SampleError::Declined(format!(
                "coupling count {} does not match edge count {m}",
                graph.j.len()
            )));
        }
        for (i, &v) in graph.h.iter().enumerate() {
            if !v.is_finite() {
                return Err(SampleError::Declined(format!(
                    "non-finite local field at node {i}"
                )));
            }
        }
        for (i, &v) in graph.j.iter().enumerate() {
            if !v.is_finite() {
                return Err(SampleError::Declined(format!(
                    "non-finite coupling at edge {i}"
                )));
            }
        }
        for (i, &(u, v)) in graph.edges.iter().enumerate() {
            if u >= n || v >= n {
                return Err(SampleError::Declined(format!(
                    "edge {i} ({u}, {v}) out of range for {n} nodes"
                )));
            }
            if u == v {
                return Err(SampleError::Declined(format!(
                    "edge {i} ({u}, {v}) is a self-loop"
                )));
            }
        }

        // Preliminary admission before allocating colouring workspaces so
        // oversized graphs are rejected before colouring.
        if reads > 0 && n > 0 {
            let min_colours = usize::from(m > 0);
            let _ = torus_footprint(n, m, reads, reads, min_colours, &self.limits)
                .ok_or(SampleError::Capacity)?;
            check_watchdog_budget(reads, n, m, min_colours)?;
            if m > 0 {
                // Any proper edge colouring requires at least `max_deg` colour classes.
                let mut deg = vec![0usize; n];
                let mut max_deg = 0usize;
                for &(u, v) in graph.edges.iter() {
                    deg[u] += 1;
                    deg[v] += 1;
                    max_deg = max_deg.max(deg[u]).max(deg[v]);
                }
                check_watchdog_budget(reads, n, m, max_deg)?;
            }
        }

        if reads == 0 {
            return Ok((Vec::new(), TorusChunkTimings::default()));
        }
        if n == 0 {
            return Ok((
                vec![
                    SamplerResult {
                        spins: Vec::new(),
                        energy_milli: 0,
                    };
                    reads
                ],
                TorusChunkTimings::default(),
            ));
        }
        let sweeps = params.num_sweeps.max(1);
        // Guard `s + 1u` in the DWT modulo check from wrapping `u32`.
        let _ = to_u32(sweeps.checked_add(1).ok_or(SampleError::Capacity)?)?;
        let (order, starts) = edge_colouring(n, &graph.edges).ok_or(SampleError::Capacity)?;

        let scale = graph
            .h
            .iter()
            .chain(graph.j.iter())
            .fold(0.0f64, |m, c| m.max(c.abs()));
        let scale = if scale > 0.0 && scale.is_finite() {
            scale
        } else {
            1.0
        };

        let mut eu = Vec::with_capacity(order.len());
        let mut ev = Vec::with_capacity(order.len());
        let mut ej = Vec::with_capacity(order.len());
        for &k in &order {
            let (a, b) = graph.edges[k];
            eu.push(to_u32(a)?);
            ev.push(to_u32(b)?);
            ej.push((graph.j[k] / scale) as f32);
        }
        let h: Vec<f32> = graph.h.iter().map(|&v| (v / scale) as f32).collect();
        let cstart: Vec<u32> = starts
            .iter()
            .map(|&s| to_u32(s))
            .collect::<Result<_, _>>()?;
        let colours = starts.len() - 1;
        let max_class = (0..colours)
            .map(|c| starts[c + 1] - starts[c])
            .max()
            .unwrap_or(0);
        let has_fields = u32::from(h.iter().any(|&v| v != 0.0));
        let (a0, dwt_ratio) = schedule(sweeps);

        let storage = self.storage_for(n);
        let use_smem = storage == TorusStorage::Shared;
        let smem_bytes = if use_smem {
            let raw = n.checked_mul(4).ok_or(SampleError::Capacity)?;
            let aligned = raw
                .checked_next_multiple_of(16)
                .ok_or(SampleError::Capacity)?;
            if aligned > self.max_dyn_smem {
                return Err(SampleError::Capacity);
            }
            aligned
        } else {
            0
        };

        let anneal_pipeline = self
            .device
            .pipeline(if use_smem {
                PipelineId::TorusAnnealTg
            } else {
                PipelineId::TorusAnnealGlobal
            })
            .map_err(|e| SampleError::DeviceFault(e.to_string()))?;
        let bisect_pipeline = self
            .device
            .pipeline(PipelineId::TorusBisectGlobal)
            .map_err(|e| SampleError::DeviceFault(e.to_string()))?;

        if anneal_pipeline.thread_execution_width() as usize != TORUS_SIMD_WIDTH {
            return Err(SampleError::Capacity);
        }
        let pipe_max =
            (anneal_pipeline.max_total_threads_per_threadgroup() as usize).min(GLOBAL_MAX_THREADS);
        let aligned_cap = (pipe_max / 32) * 32;
        if aligned_cap == 0 {
            return Err(SampleError::Capacity);
        }

        let (grid_blocks, block_threads, width_param, padded_trials) = if use_smem {
            let smem_cap = 512.min(aligned_cap);
            let smem_min = 128.min(smem_cap);
            let w = self
                .force_width
                .unwrap_or_else(|| trial_width(n, max_class, smem_cap).clamp(smem_min, smem_cap));
            if !valid_trial_width(w, pipe_max) {
                return Err(SampleError::Capacity);
            }
            (to_u32(reads)?, to_u32(w)?, to_u32(w)?, reads)
        } else {
            let w = self
                .force_width
                .unwrap_or_else(|| trial_width(n, max_class, aligned_cap));
            if !valid_trial_width(w, pipe_max) {
                return Err(SampleError::Capacity);
            }
            let tpt = (pipe_max / w).clamp(1, MAX_TRIALS_PER_GROUP);
            let tg_threads = w.checked_mul(tpt).ok_or(SampleError::Capacity)?;
            if tg_threads > pipe_max {
                return Err(SampleError::Capacity);
            }
            let groups = reads.div_ceil(tpt);
            let padded = groups.checked_mul(tpt).ok_or(SampleError::Capacity)?;
            (to_u32(groups)?, to_u32(tg_threads)?, to_u32(w)?, padded)
        };

        let _ = padded_trials.checked_mul(n).ok_or(SampleError::Capacity)?;
        let pairs = reads
            .checked_mul(BISECTORS as usize)
            .ok_or(SampleError::Capacity)?;

        let n_u32 = to_u32(n)?;
        let colours_u32 = to_u32(colours)?;
        let sweeps_u32 = to_u32(sweeps)?;
        let _ = to_u32(reads)?;
        let _ = to_u32(pairs)?;

        // Enforce the single-sweep and single-trial bisector watchdog ceilings
        // before allocating any Metal buffer.
        check_watchdog_budget(padded_trials, n, m, colours)?;

        // Check every individual buffer size and total footprint via the
        // shared admission helper before allocating any Metal buffer.
        let footprint = torus_footprint(n, m, reads, padded_trials, colours, &self.limits)
            .ok_or(SampleError::Capacity)?;
        let x_bytes = footprint.x_bytes;
        let ghost_bytes = footprint.ghost_bytes;
        let e_bytes = footprint.e_bytes;

        let guard = self
            .launch_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        // Metal disallows zero-length buffers; empty edge arrays get a 1-element
        // zeroed dummy buffer (never indexed because `colours == 0`).
        let d_src = if eu.is_empty() {
            self.device.try_buffer_from_slice(&[0u32])
        } else {
            self.device.try_buffer_from_slice(&eu)
        }
        .ok_or(SampleError::Capacity)?;
        let d_dst = if ev.is_empty() {
            self.device.try_buffer_from_slice(&[0u32])
        } else {
            self.device.try_buffer_from_slice(&ev)
        }
        .ok_or(SampleError::Capacity)?;
        let d_weight = if ej.is_empty() {
            self.device.try_buffer_from_slice(&[0.0f32])
        } else {
            self.device.try_buffer_from_slice(&ej)
        }
        .ok_or(SampleError::Capacity)?;
        let d_cstart = self
            .device
            .try_buffer_from_slice(&cstart)
            .ok_or(SampleError::Capacity)?;
        let d_h = self
            .device
            .try_buffer_from_slice(&h)
            .ok_or(SampleError::Capacity)?;
        let d_x = self
            .device
            .try_zeroed_buffer(x_bytes as u64)
            .ok_or(SampleError::Capacity)?;
        let d_ghost = self
            .device
            .try_zeroed_buffer(ghost_bytes as u64)
            .ok_or(SampleError::Capacity)?;
        let d_e = self
            .device
            .try_zeroed_buffer(e_bytes as u64)
            .ok_or(SampleError::Capacity)?;

        let seed_lo = params.seed as u32;
        let seed_hi = (params.seed >> 32) as u32;

        let chunk = chunk_override
            .unwrap_or_else(|| chunk_sweeps_for_colours(padded_trials, n, m, colours))
            .max(1);

        let mut timings = TorusChunkTimings::default();
        let mut begin = 0usize;
        while begin < sweeps {
            let end = (begin + chunk).min(sweeps);
            let anneal_params = TorusAnnealParams {
                n: n_u32,
                colours: colours_u32,
                sweeps_total: sweeps_u32,
                sweep_begin: to_u32(begin)?,
                sweep_end: to_u32(end)?,
                dwt_period: DWT_PERIOD,
                a0,
                dwt_ratio,
                seed_lo,
                seed_hi,
                has_fields,
                width: width_param,
            };

            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(anneal_pipeline);
            enc.set_buffer(0, Some(&d_x), 0);
            enc.set_buffer(1, Some(&d_src), 0);
            enc.set_buffer(2, Some(&d_dst), 0);
            enc.set_buffer(3, Some(&d_weight), 0);
            enc.set_buffer(4, Some(&d_cstart), 0);
            enc.set_buffer(5, Some(&d_h), 0);
            enc.set_buffer(6, Some(&d_ghost), 0);
            set_value(enc, 7, &anneal_params);
            if use_smem {
                enc.set_threadgroup_memory_length(0, smem_bytes as u64);
            }
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(grid_blocks), 1, 1),
                MTLSize::new(u64::from(block_threads), 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            let status = cmd.status();
            if status != MTLCommandBufferStatus::Completed {
                return Err(SampleError::DeviceFault(format!(
                    "torus anneal command buffer ended with status {status:?}"
                )));
            }
            let gpu_ms = crate::sampler::gpu_time_us(cmd) as f64 / 1000.0;
            timings.anneal_gpu_ms.push(gpu_ms);
            begin = end;
        }

        let bisect_threads =
            (bisect_pipeline.max_total_threads_per_threadgroup() as usize).clamp(1, 256);
        let bisect_chunk = bisect_chunk_override
            .unwrap_or_else(|| bisect_chunk_trials(reads, n, m))
            .clamp(1, reads);
        let mut trial_offset = 0usize;
        while trial_offset < reads {
            let chunk_trials = (reads - trial_offset).min(bisect_chunk);
            let chunk_pairs = chunk_trials
                .checked_mul(BISECTORS as usize)
                .ok_or(SampleError::Capacity)?;
            let bisect_groups = chunk_pairs.div_ceil(bisect_threads);
            let bisect_params = TorusBisectParams {
                n: n_u32,
                colours: colours_u32,
                has_fields,
                bisectors: BISECTORS,
                trials: to_u32(chunk_trials)?,
                trial_offset: to_u32(trial_offset)?,
            };
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(bisect_pipeline);
            enc.set_buffer(0, Some(&d_x), 0);
            enc.set_buffer(1, Some(&d_src), 0);
            enc.set_buffer(2, Some(&d_dst), 0);
            enc.set_buffer(3, Some(&d_weight), 0);
            enc.set_buffer(4, Some(&d_cstart), 0);
            enc.set_buffer(5, Some(&d_h), 0);
            enc.set_buffer(6, Some(&d_e), 0);
            enc.set_buffer(7, Some(&d_ghost), 0);
            set_value(enc, 8, &bisect_params);
            enc.dispatch_thread_groups(
                MTLSize::new(bisect_groups as u64, 1, 1),
                MTLSize::new(bisect_threads as u64, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            let status = cmd.status();
            if status != MTLCommandBufferStatus::Completed {
                return Err(SampleError::DeviceFault(format!(
                    "torus bisect command buffer ended with status {status:?}"
                )));
            }
            let gpu_ms = crate::sampler::gpu_time_us(cmd) as f64 / 1000.0;
            timings.bisect_gpu_ms += gpu_ms;
            timings.bisect_chunk_gpu_ms.push(gpu_ms);
            trial_offset += chunk_trials;
        }

        let xs = read_slice_f32(&d_x, reads * n);
        let es = read_slice_f32(&d_e, pairs);
        let gs = read_slice_f32(&d_ghost, reads);
        drop(guard);

        let b_cnt = BISECTORS as usize;
        let side = |angle: f32, phi: f32| (angle - phi).rem_euclid(360.0) < 180.0;
        let results = (0..reads)
            .map(|t| {
                let row = &es[t * b_cnt..(t + 1) * b_cnt];
                let k = (0..b_cnt)
                    .min_by(|&i, &j| row[i].total_cmp(&row[j]))
                    .unwrap_or(0);
                let phi = k as f32 * (180.0 / BISECTORS as f32);
                let reference = side(gs[t], phi);
                let spins: Vec<i8> = xs[t * n..(t + 1) * n]
                    .iter()
                    .map(|&a| if side(a, phi) == reference { 1 } else { -1 })
                    .collect();
                let energy = energy_milli(&spins, &graph.h, &graph.j, &graph.edges);
                if has_fields != 0 {
                    let flipped: Vec<i8> = spins.iter().map(|&v| -v).collect();
                    let flipped_energy = energy_milli(&flipped, &graph.h, &graph.j, &graph.edges);
                    if flipped_energy < energy {
                        return SamplerResult {
                            spins: flipped,
                            energy_milli: flipped_energy,
                        };
                    }
                }
                SamplerResult {
                    spins,
                    energy_milli: energy,
                }
            })
            .collect();
        Ok((results, timings))
    }
}

impl Sampler for TorusSampler {
    fn sample(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        self.sample_with_chunk(graph, params, None)
    }

    fn max_reads(&self) -> u32 {
        TORUS_ADAPT.max_reads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_limits() -> DeviceLimits {
        DeviceLimits {
            memory_bytes: 8usize << 30,
            max_buffer_bytes: 4usize << 30,
        }
    }

    #[test]
    fn colouring_is_proper_and_complete() {
        let l = 6;
        let idx = |i: usize, j: usize| (i % l) * l + (j % l);
        let mut edges = Vec::new();
        for i in 0..l {
            for j in 0..l {
                edges.push((idx(i, j), idx(i, j + 1)));
                edges.push((idx(i, j), idx(i + 1, j)));
            }
        }
        let (order, starts) = edge_colouring(l * l, &edges).unwrap();
        assert_eq!(order.len(), edges.len());
        for c in 0..starts.len() - 1 {
            let mut seen = std::collections::HashSet::new();
            for &k in &order[starts[c]..starts[c + 1]] {
                assert!(
                    seen.insert(edges[k].0) && seen.insert(edges[k].1),
                    "class {c} is not a matching"
                );
            }
        }
        assert!(
            starts.len() <= 2 * 4,
            "a degree-4 graph needs at most 7 colours"
        );
    }

    #[test]
    fn colouring_handles_degree_above_64() {
        let n = 80;
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                edges.push((i, j));
            }
        }
        let (order, starts) = edge_colouring(n, &edges).unwrap();
        assert_eq!(order.len(), edges.len());
        for c in 0..starts.len() - 1 {
            let mut seen = std::collections::HashSet::new();
            for &k in &order[starts[c]..starts[c + 1]] {
                assert!(seen.insert(edges[k].0) && seen.insert(edges[k].1));
            }
        }
    }

    #[test]
    fn colouring_rejects_self_loops_and_out_of_range() {
        assert!(edge_colouring(4, &[(1, 1)]).is_none());
        assert!(edge_colouring(4, &[(0, 4)]).is_none());
    }

    #[test]
    fn colouring_handles_high_degree_star_in_linear_space() {
        let n = 50_000usize;
        let edges: Vec<(usize, usize)> = (1..n).map(|v| (0, v)).collect();
        let (order, starts) = edge_colouring(n, &edges).unwrap();
        assert_eq!(order.len(), edges.len());
        assert_eq!(starts.len(), n);
        for c in 0..starts.len() - 1 {
            assert_eq!(
                starts[c + 1] - starts[c],
                1,
                "each star edge must occupy its own colour class"
            );
        }
        let mut seen = vec![false; edges.len()];
        for &k in &order {
            assert!(!seen[k], "duplicate edge index {k}");
            seen[k] = true;
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn schedule_is_continuous_and_monotone_in_sweeps() {
        assert_eq!(schedule(1_000), (25.0, 1.0));
        assert_eq!(schedule(SCHEDULE_SHORT_SWEEPS), (25.0, 1.0));
        assert_eq!(schedule(SCHEDULE_LONG_SWEEPS), (14.0, 0.5));
        assert_eq!(schedule(10 * SCHEDULE_LONG_SWEEPS), (14.0, 0.5));
        let (mut a_prev, mut r_prev) = (f32::INFINITY, f32::INFINITY);
        let mut s = 1_000usize;
        while s <= 4 * SCHEDULE_LONG_SWEEPS {
            let (a, r) = schedule(s);
            assert!(a <= a_prev && r <= r_prev, "not monotone at {s} sweeps");
            assert!((14.0..=25.0).contains(&a) && (0.5..=1.0).contains(&r));
            (a_prev, r_prev) = (a, r);
            s = s * 21 / 20 + 1;
        }
        let (a_lo, _) = schedule(SCHEDULE_SHORT_SWEEPS - 1);
        let (a_hi, _) = schedule(SCHEDULE_SHORT_SWEEPS + 1);
        assert!((a_lo - a_hi).abs() < 0.1);
    }

    #[test]
    fn trial_width_covers_largest_class() {
        for (n, max_class, want) in [
            (500, 229, 256),
            (500, 1, 64),
            (6, 2, 32),
            (20_000, 10_000, 1024),
            (1, 0, 32),
        ] {
            let w = trial_width(n, max_class, GLOBAL_MAX_THREADS);
            assert_eq!(w % 32, 0);
            assert_eq!(GLOBAL_MAX_THREADS % w, 0);
            assert!(w >= max_class.min(GLOBAL_MAX_THREADS));
            assert_eq!(w, want);
        }
    }

    #[test]
    fn chunk_sweeps_clamps_into_range() {
        assert_eq!(chunk_sweeps(1, 1, 0), 10_000);
        assert_eq!(chunk_sweeps(1_000_000, 1_000_000, 1_000_000), 1);
        let star_without_barriers = chunk_sweeps(64, 4_577, 4_576);
        let star_with_barriers = chunk_sweeps_for_colours(64, 4_577, 4_576, 4_576);
        assert!(
            star_with_barriers < star_without_barriers,
            "high colour count must reduce chunk sweeps ({star_with_barriers} vs {star_without_barriers})"
        );
    }

    #[test]
    fn watchdog_budget_rejects_oversized_star_dense_and_bisector_shapes() {
        // 1,000,000-edge star at 256 reads (~98.8B work units vs 32B cap).
        assert_eq!(
            check_watchdog_budget(256, 1_000_001, 1_000_000, 1_000_000),
            Err(SampleError::Capacity)
        );
        // Oversized dense graph (K_16000 at 256 reads: ~34.3B work units > 32B cap).
        assert_eq!(
            check_watchdog_budget(256, 16_000, 16_000 * 15_999 / 2, 15_999),
            Err(SampleError::Capacity)
        );
        // Single-trial bisector exceeding MAX_SINGLE_SWEEP_WORK.
        assert_eq!(
            check_watchdog_budget(1, 1_000_000, 320_000_000, 1),
            Err(SampleError::Capacity)
        );
        // Calibrated Advantage2 (4,577 nodes, 41,515 edges, 26 colours) and
        // 4,577-node star (64 reads) remain well within the watchdog budget.
        assert_eq!(check_watchdog_budget(256, 4_577, 41_515, 26), Ok(()));
        assert_eq!(check_watchdog_budget(64, 4_577, 4_576, 4_576), Ok(()));
        // Bisector chunking keeps normal graphs in one launch and subdivides large graphs.
        assert_eq!(bisect_chunk_trials(256, 4_577, 41_515), 256);
        let chunk = bisect_chunk_trials(256, 10_000, 10_000_000);
        assert!(
            (1..256).contains(&chunk),
            "expected chunked bisector, got {chunk}"
        );
        assert!(chunk.saturating_mul(bisect_trial_work(10_000, 10_000_000)) <= WORK_PER_LAUNCH);
    }

    #[test]
    fn advertised_identity_corners_pass_runtime_footprint_admission() {
        let max_reads = TORUS_ADAPT.max_reads as usize;
        let max_padded = max_padded_trials(max_reads);
        assert_eq!(max_padded, 280);
        let tight = DeviceLimits {
            memory_bytes: 1_310_720,
            max_buffer_bytes: 1_310_720,
        };
        let buffer_capped = DeviceLimits {
            memory_bytes: 8usize << 30,
            max_buffer_bytes: 2usize << 20,
        };
        for limits in [tight, test_limits(), buffer_capped] {
            let id = metal_torus_identity(&limits, None).unwrap();
            let max_n = id.max_nodes as usize;
            let max_m = id.max_edges as usize;
            assert!(
                torus_footprint(max_n, 0, max_reads, max_padded, 0, &limits).is_some(),
                "edgeless corner (max_nodes={max_n}, 0) failed admission under {limits:?}"
            );
            assert!(
                torus_footprint(max_n, max_m, max_reads, max_padded, max_m, &limits).is_some(),
                "combined corner (max_nodes={max_n}, max_edges={max_m}) failed admission under {limits:?}"
            );
        }
    }

    #[test]
    fn advertised_identity_fits_forced_width_96_padding_under_16mib_buffer_limit() {
        let limits = DeviceLimits {
            memory_bytes: 8usize << 30,
            max_buffer_bytes: 16usize << 20,
        };
        let reads = TORUS_ADAPT.max_reads as usize;
        assert_eq!(reads, 256);
        let force_width = 96usize;
        assert!(valid_trial_width(force_width, GLOBAL_MAX_THREADS));
        let tpt = (GLOBAL_MAX_THREADS / force_width).clamp(1, MAX_TRIALS_PER_GROUP);
        assert_eq!(tpt, 10);
        let padded_trials = reads.div_ceil(tpt) * tpt;
        assert_eq!(padded_trials, 260);
        assert!(padded_trials <= max_padded_trials(reads));

        let id = metal_torus_identity(&limits, None).unwrap();
        let max_n = id.max_nodes as usize;
        let max_m = id.max_edges as usize;
        assert!(
            torus_footprint(max_n, 0, reads, padded_trials, 0, &limits).is_some(),
            "edgeless corner (max_nodes={max_n}, 0) failed admission at width={force_width}, padded_trials={padded_trials}"
        );
        assert!(
            torus_footprint(max_n, max_m, reads, padded_trials, max_m, &limits).is_some(),
            "combined corner (max_nodes={max_n}, max_edges={max_m}) failed admission at width={force_width}, padded_trials={padded_trials}"
        );
    }

    #[test]
    fn metal_torus_identity_caps_nodes_by_memory() {
        let limits = test_limits();
        let id = metal_torus_identity(&limits, None).unwrap();
        assert_eq!(id.backend, Backend::Metal);
        assert_eq!(id.algorithm, Algorithm::External);
        assert!(
            id.max_nodes >= 10_000,
            "unexpectedly small node cap: {}",
            id.max_nodes
        );
        assert!(
            id.max_edges >= 100_000,
            "unexpectedly small edge cap: {}",
            id.max_edges
        );

        let capped = metal_torus_identity(&limits, Some(1024)).unwrap();
        assert_eq!(capped.max_nodes, 1024);

        assert_eq!(
            metal_torus_identity(&limits, Some(0)).unwrap_err(),
            CapacityError::Nodes {
                max: id.max_nodes as usize
            }
        );
        assert_eq!(
            metal_torus_identity(&limits, Some(id.max_nodes as usize + 1)).unwrap_err(),
            CapacityError::Nodes {
                max: id.max_nodes as usize
            }
        );
        let zero = DeviceLimits {
            memory_bytes: 0,
            max_buffer_bytes: 0,
        };
        assert_eq!(
            metal_torus_identity(&zero, None).unwrap_err(),
            CapacityError::Nodes { max: 0 }
        );
    }
}
