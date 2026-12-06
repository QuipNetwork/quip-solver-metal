// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The Otsuka cluster anneal on one Metal device. Component updates are a
//! heuristic. Port of the CUDA `src/cluster/device.rs`; the kernel is
//! `kernels/cluster.metal`.
//!
//! Each call uploads the prepared arrays, runs the sweeps in command buffers
//! that `sampler::cluster_plan` sizes, then repeats single greedy
//! passes, one command buffer each, until no spin flips. `stop` is checked
//! before every command buffer.

use super::{PrepareError, PreparedGraph, SpinError};
use crate::capacity::{cluster_ell_slots, CapacityError, DeviceLimits, CLUSTER_THREADS};
use crate::metal_device::{compile_precise_pipeline, MetalError};
use metal::{ComputePipelineState, Device, MTLResourceOptions, MTLSize};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

const SOURCE: &str = include_str!("../../kernels/cluster.metal");

/// Cluster work per node update, as a multiple of the SA spin-update rate,
/// for chunk sizing. Measured at 4,577 nodes and 1 to 256 anneals on an
/// M4 Max under load in `docs/perf/2026-11-12-otsuka-metal.md`: at 1.0 a
/// chunk ran 3.1 times its plan at 256 anneals. At 7.0 the longest of three
/// runs measured 305 ms.
const CLUSTER_COST_FACTOR: f64 = 7.0;

/// Greedy passes of the final descent at most, as the CUDA mode-1 descent.
const MAX_DESCENT_PASSES: usize = 256;

/// Largest index the kernel computes in `uint`.
const MAX_UINT_INDEX: usize = u32::MAX as usize;

/// A cluster schedule and launch. The research defaults follow
/// `run_cluster.py:39-46`; weights belong to the prepared graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterParams {
    /// Total cluster sweeps, in `1..=i32::MAX`.
    pub sweeps: usize,
    /// Period of colored single-spin sweeps. Zero disables these sweeps.
    pub single_every: usize,
    /// Random groups for parallel component decisions. Must be positive.
    pub rounds: usize,
    /// Positive starting beta.
    pub beta_min: f32,
    /// Optional intermediate beta. Zero disables the knee.
    pub beta_knee: f32,
    /// Fraction of the schedule at the knee, in `[0, 1)`. Zero disables the
    /// knee.
    pub knee_frac: f32,
    /// Positive final beta.
    pub beta_max: f32,
    /// Concurrent anneals, one threadgroup each. Must be positive.
    pub anneals: usize,
    /// Seed of the initial spins and of every thread's random state.
    pub seed: u64,
    /// A host beta ladder, as the CUDA cluster sampler runs a job. When set,
    /// it replaces `beta_min`, `beta_knee`, `knee_frac`, and `beta_max`:
    /// each command buffer stays inside one rung and runs at that rung's
    /// constant beta. `sweeps` must equal the ladder's sweeps.
    pub ladder: Option<BetaLadder>,
}

/// `sweeps_per_beta` sweeps at each beta in turn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BetaLadder {
    /// Positive, finite betas, in order.
    pub betas: Vec<f32>,
    /// Sweeps at each beta. Must be positive.
    pub sweeps_per_beta: usize,
}

impl BetaLadder {
    /// Total sweeps, or `None` on overflow.
    #[must_use]
    pub fn sweeps(&self) -> Option<usize> {
        self.betas.len().checked_mul(self.sweeps_per_beta)
    }
}

impl Default for ClusterParams {
    fn default() -> Self {
        Self {
            sweeps: 65536,
            single_every: 1,
            rounds: 2,
            beta_min: 1.0,
            beta_knee: 0.0,
            knee_frac: 0.0,
            beta_max: 12.0,
            anneals: 1,
            seed: 1,
            ladder: None,
        }
    }
}

/// A refusal or failure of a cluster anneal.
#[derive(Debug, thiserror::Error)]
pub enum ClusterDeviceError {
    /// `stop` returned true before a command buffer.
    #[error("cluster job cancelled")]
    Cancelled,
    /// A schedule value is invalid.
    #[error("invalid cluster parameter: {0}")]
    Parameter(&'static str),
    /// Preparation rejected the launch.
    #[error(transparent)]
    Prepare(#[from] PrepareError),
    /// The launch does not fit the device, refused before any allocation.
    #[error(transparent)]
    Capacity(#[from] CapacityError),
    /// One sweep of every anneal is planned past the one-chunk limit.
    #[error("one cluster sweep is planned at {planned_ms:.1} ms, past the {max_ms:.0} ms limit of one command buffer")]
    SweepTooLong {
        /// Planned milliseconds of one sweep.
        planned_ms: f64,
        /// The limit.
        max_ms: f64,
    },
    /// Opening the device or compiling the kernel failed.
    #[error(transparent)]
    Metal(#[from] MetalError),
    /// A command buffer did not complete.
    #[error("cluster command buffer ended with status {0}")]
    CommandBuffer(String),
    /// The device returned a spin that is not a sign.
    #[error(transparent)]
    Spin(#[from] SpinError),
}

/// The kernel's `Params`, passed by value. Nine `int` then six `float`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ClusterArgs {
    n: i32,
    tiles: i32,
    pairs: i32,
    colors: i32,
    sweeps: i32,
    single_every: i32,
    rounds: i32,
    /// Four-slot groups per row of the residual ELL table.
    weak_groups: i32,
    /// Four-slot groups per row of the original ELL table.
    all_groups: i32,
    beta_min: f32,
    beta_knee: f32,
    knee_frac: f32,
    beta_max: f32,
    tile_w: f32,
    dimer_w: f32,
}

/// The kernel's `Window`: sweeps `sweep0..sweep0 + nsweeps`, or one greedy
/// pass when `final_pass` is nonzero.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Window {
    sweep0: i32,
    nsweeps: i32,
    final_pass: i32,
}

impl ClusterParams {
    /// Check the schedule and the kernel integer widths.
    ///
    /// # Errors
    /// A parameter error for an invalid count or beta, or
    /// [`PrepareError::EmptyLaunch`] for zero anneals.
    pub fn validate(&self) -> Result<(), ClusterDeviceError> {
        let int =
            |v| i32::try_from(v).map_err(|_| ClusterDeviceError::Parameter("count exceeds i32"));
        if self.anneals == 0 {
            return Err(PrepareError::EmptyLaunch.into());
        }
        if self.sweeps == 0 || self.rounds == 0 {
            return Err(ClusterDeviceError::Parameter(
                "sweeps and rounds must be positive",
            ));
        }
        int(self.sweeps)?;
        int(self.single_every)?;
        int(self.rounds)?;
        if let Some(ladder) = &self.ladder {
            if ladder.sweeps_per_beta == 0
                || ladder.sweeps() != Some(self.sweeps)
                || ladder.betas.iter().any(|b| !b.is_finite() || *b <= 0.0)
            {
                return Err(ClusterDeviceError::Parameter(
                    "a ladder needs positive finite betas and must cover the sweeps",
                ));
            }
        }
        if ![self.beta_min, self.beta_knee, self.knee_frac, self.beta_max]
            .iter()
            .all(|v| v.is_finite())
            || self.beta_min <= 0.0
            || self.beta_max <= 0.0
            || self.beta_knee < 0.0
            || !(0.0..1.0).contains(&self.knee_frac)
        {
            return Err(ClusterDeviceError::Parameter(
                "betas must be finite and positive; knee fraction must be in [0, 1)",
            ));
        }
        Ok(())
    }

    /// Node passes of one sweep: the cluster draw, one residual pass per
    /// round, and the share of sweeps that run a single-spin pass.
    fn sweep_work(&self) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "rounds and single_every are at most i32::MAX"
        )]
        let single = if self.single_every > 0 {
            1.0 / self.single_every as f64
        } else {
            0.0
        };
        #[expect(clippy::cast_precision_loss, reason = "rounds is at most i32::MAX")]
        let rounds = self.rounds as f64;
        1.0 + rounds + single
    }

    /// The chunk cost of this schedule: [`CLUSTER_COST_FACTOR`], measured at
    /// the default schedule, times the schedule's [`Self::sweep_work`]
    /// relative to the default, at least 1.0. The default schedule plans
    /// exactly at the measured factor.
    fn chunk_cost(&self) -> f64 {
        let measured = Self::default().sweep_work();
        CLUSTER_COST_FACTOR * (self.sweep_work() / measured).max(1.0)
    }

    fn args(&self, prepared: &PreparedGraph) -> Result<ClusterArgs, ClusterDeviceError> {
        self.validate()?;
        let int =
            |v| i32::try_from(v).map_err(|_| ClusterDeviceError::Parameter("count exceeds i32"));
        let layout = prepared.layout();
        // The kernel's shared-weight fast path: every prepared tile and pair
        // carries the graph's one weight.
        #[expect(
            clippy::cast_precision_loss,
            reason = "milli weights are at most 1000, exact in f32"
        )]
        let weight = |w: Option<&i32>| w.copied().unwrap_or(1000) as f32;
        let groups = |width: i32| {
            usize::try_from(width)
                .ok()
                .and_then(|w| i32::try_from(cluster_ell_slots(w) / 4).ok())
                .ok_or(ClusterDeviceError::Parameter("ELL width exceeds i32"))
        };
        Ok(ClusterArgs {
            n: layout.header[0],
            tiles: layout.header[1],
            pairs: layout.header[2],
            colors: layout.header[5],
            sweeps: int(self.sweeps)?,
            single_every: int(self.single_every)?,
            rounds: int(self.rounds)?,
            weak_groups: groups(layout.header[3])?,
            all_groups: groups(layout.header[4])?,
            beta_min: self.beta_min,
            beta_knee: self.beta_knee,
            knee_frac: self.knee_frac,
            beta_max: self.beta_max,
            tile_w: weight(layout.tile_w.first()),
            dimer_w: weight(layout.link_w.first()),
        })
    }
}

/// Timing of one command buffer.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct ChunkTiming {
    /// Cluster sweeps of this command buffer; zero for a greedy pass.
    pub sweeps: usize,
    /// Planned milliseconds: the sweeps at the planned rate, or one sweep
    /// for a greedy pass.
    pub planned_ms: f64,
    /// Measured GPU milliseconds.
    pub gpu_ms: f64,
}

/// The state after an anneal, for tests and measurements.
#[doc(hidden)]
#[derive(Debug)]
pub struct ClusterTrace {
    /// Spins in original node order, one vector per anneal.
    pub spins: Vec<Vec<i8>>,
    /// Both random words of every thread, anneal-major.
    pub rng: Vec<u32>,
    /// Every command buffer, in order.
    pub chunks: Vec<ChunkTiming>,
}

/// The cluster pipeline and a command queue on one Metal device. Opening it
/// compiles only the cluster kernel.
pub struct ClusterDevice {
    device: Device,
    queue: metal::CommandQueue,
    pipeline: ComputePipelineState,
    /// `cluster_anneal_tg`: spins, parents, and sums in threadgroup memory, for
    /// graphs of at most [`CLUSTER_TG_NODES`] nodes.
    pipeline_tg: Option<ComputePipelineState>,
    limits: DeviceLimits,
}

/// The node bound of `cluster_anneal_tg`, `TG_NODES` in kernels/cluster.metal.
pub const CLUSTER_TG_NODES: usize = 4608;

impl std::fmt::Debug for ClusterDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterDevice")
            .field("device", &self.device.name())
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl ClusterDevice {
    pub(crate) fn hardware_id(&self) -> String {
        format!(
            "{}:{}:{}:{}",
            self.device.name(),
            self.device.registry_id(),
            self.limits.memory_bytes,
            self.limits.max_buffer_bytes
        )
    }
    pub(crate) fn limits(&self) -> DeviceLimits {
        self.limits
    }

    /// Open device `device_index` in `Device::all()` order and compile the
    /// cluster kernels. Memory budget comes from the host's unified memory;
    /// the single-buffer limit comes from the opened device.
    ///
    /// # Errors
    /// [`MetalError::NoDevice`], a compile or pipeline error, or a parameter
    /// error when the pipeline admits fewer than 512 threads.
    pub fn open(device_index: usize) -> Result<Self, ClusterDeviceError> {
        Self::open_with(device_index, true)
    }

    /// [`Self::open`], with `threadgroup` false keeping every graph on the
    /// device-memory kernel (for comparing the two kernels).
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_with(device_index: usize, threadgroup: bool) -> Result<Self, ClusterDeviceError> {
        let device = Device::all()
            .into_iter()
            .nth(device_index)
            .ok_or(MetalError::NoDevice(device_index))?;
        let pipeline = compile_precise_pipeline(&device, SOURCE, "cluster_anneal")?;
        if usize::try_from(pipeline.max_total_threads_per_threadgroup())
            .is_ok_and(|max| max < CLUSTER_THREADS)
        {
            return Err(ClusterDeviceError::Parameter(
                "the cluster pipeline admits fewer than 512 threads",
            ));
        }
        // A device that cannot run the threadgroup kernel at 512 threads keeps
        // the device-memory kernel for every graph.
        let pipeline_tg = if threadgroup {
            compile_precise_pipeline(&device, SOURCE, "cluster_anneal_tg")
                .ok()
                .filter(|p| {
                    usize::try_from(p.max_total_threads_per_threadgroup())
                        .is_ok_and(|max| max >= CLUSTER_THREADS)
                })
        } else {
            None
        };
        let queue = device.new_command_queue();
        let limits = crate::sampler::device_limits(&device);
        Ok(Self {
            device,
            queue,
            pipeline,
            pipeline_tg,
            limits,
        })
    }

    /// Anneal `params.anneals` copies of `prepared` and descend each to a
    /// single-flip local minimum. Every call starts from `params.seed`.
    ///
    /// # Errors
    /// Refuses invalid parameters and launches that do not fit before any
    /// allocation. Returns [`ClusterDeviceError::Cancelled`] when `stop`
    /// returns true before a command buffer, and every device failure.
    pub fn anneal(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<i8>>, ClusterDeviceError> {
        self.anneal_reporting(prepared, params, stop, &|_| {}, None)
    }

    /// [`Self::anneal`] that passes the GPU microseconds of each completed
    /// command buffer to `busy_us`, for the utilization governor, and checks
    /// a long anneal at the checkpoints of `watch`.
    ///
    /// # Errors
    /// The errors of [`Self::anneal`].
    pub fn anneal_reporting(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
        stop: &dyn Fn() -> bool,
        busy_us: &dyn Fn(u64),
        watch: Option<&Watch<'_>>,
    ) -> Result<Vec<Vec<i8>>, ClusterDeviceError> {
        self.run(prepared, params, stop, busy_us, true, None, watch)
            .map(|trace| trace.spins)
    }

    /// [`Self::anneal`] with the random state and every command buffer's
    /// timing. `final_descent` false stops before the greedy passes.
    /// `planning_rate` plans command buffers at that many updates per second
    /// instead of the measured rate; the one-sweep ceiling then does not
    /// apply. Production calls [`Self::anneal`], which always plans at the
    /// measured rate.
    ///
    /// # Errors
    /// The errors of [`Self::anneal`], and a parameter error for a rate that
    /// is not finite and positive.
    #[doc(hidden)]
    pub fn trace_for_test(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
        final_descent: bool,
        planning_rate: Option<f64>,
        stop: &dyn Fn() -> bool,
    ) -> Result<ClusterTrace, ClusterDeviceError> {
        if planning_rate.is_some_and(|rate| !rate.is_finite() || rate <= 0.0) {
            return Err(ClusterDeviceError::Parameter(
                "the planning rate must be finite and positive",
            ));
        }
        self.run(
            prepared,
            params,
            stop,
            &|_| {},
            final_descent,
            planning_rate,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the private body of the public entry points"
    )]
    fn run(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
        stop: &dyn Fn() -> bool,
        busy_us: &dyn Fn(u64),
        final_descent: bool,
        planning_rate: Option<f64>,
        watch: Option<&Watch<'_>>,
    ) -> Result<ClusterTrace, ClusterDeviceError> {
        let args = params.args(prepared)?;
        let n = prepared.original_graph().num_nodes();
        check_capacity(prepared, params.anneals, &self.limits)?;
        let plan = crate::sampler::cluster_plan(
            params.anneals,
            n,
            params.sweeps,
            params.chunk_cost(),
            planning_rate,
        );
        if planning_rate.is_none() && plan.sweep_ms > crate::sampler::ONE_SWEEP_MAX_MS {
            return Err(ClusterDeviceError::SweepTooLong {
                planned_ms: plan.sweep_ms,
                max_ms: crate::sampler::ONE_SWEEP_MAX_MS,
            });
        }
        if stop() {
            return Err(ClusterDeviceError::Cancelled);
        }
        let saved = watch
            .and_then(|w| w.resume)
            .and_then(|slot| slot.lock().unwrap_or_else(|p| p.into_inner()).take());
        if let Some(saved) = &saved {
            saved.validate(prepared, params)?;
        }
        let buffers = self.upload(prepared, params)?;
        if let Some(saved) = &saved {
            write_slice(&buffers.spins, &saved.spins);
            write_slice(&buffers.rng, &saved.rng);
        }
        let windows = match &params.ladder {
            Some(ladder) => ladder_windows(&plan.windows, ladder),
            None => plan
                .windows
                .iter()
                .map(|&(start, count)| (start, count, None))
                .collect(),
        };
        let cross = saved.as_ref().map_or_else(Crossover::from_env, |s| s.cross);
        let mut population = if let Some(saved) = &saved {
            saved.population.clone()
        } else if params.ladder.is_none() {
            Population::from_env(params.sweeps, args.beta_min, params.seed)
        } else {
            None
        };
        // The population step replaces the copy-the-best resampling.
        let resample = if let Some(saved) = &saved {
            saved.resample
        } else if population.is_some() {
            None
        } else {
            Resample::from_env()
        };
        let adj = if cross.is_some() || population.is_some() {
            adjacency(prepared)
        } else {
            Vec::new()
        };
        // A window never crosses a resampling or population step: split the
        // plan so that each step falls on the end of a window.
        let mut boundaries = Vec::new();
        if let Some(r) = resample {
            boundaries.push((r.every, (r.from * params.sweeps as f64).ceil() as usize));
        }
        if let Some(pop) = &population {
            boundaries.push((pop.every, 0));
        }
        let mut windows = split_windows(&windows, &boundaries);
        if let Some(watch) = watch {
            windows = split_checkpoints(&windows, watch.fracs, params.sweeps);
        }
        if let Some(saved) = &saved {
            windows.clone_from(&saved.windows);
        }
        let resumed_at = saved.as_ref().map_or(0, |s| s.sweep);
        let mut incumbent = saved.as_ref().and_then(|s| s.best.clone());
        resample_log(&format!("start {} {}", params.anneals, params.sweeps));
        let mut chunks = Vec::with_capacity(windows.len());
        for &(start, count, beta) in &windows {
            if start < resumed_at {
                continue;
            }
            if stop() {
                return Err(ClusterDeviceError::Cancelled);
            }
            let window = Window {
                sweep0: window_int(start)?,
                nsweeps: window_int(count)?,
                final_pass: 0,
            };
            // A ladder rung is a constant beta: `beta_at` returns `beta_min`
            // when it equals `beta_max` and the knee is off.
            let window_args = match beta {
                Some(beta) => ClusterArgs {
                    beta_min: beta,
                    beta_knee: 0.0,
                    knee_frac: 0.0,
                    beta_max: beta,
                    ..args
                },
                None => args,
            };
            let gpu_ms = self.dispatch(&buffers, &window_args, window, params.anneals, busy_us)?;
            #[expect(
                clippy::cast_precision_loss,
                reason = "a sweep count is at most i32::MAX"
            )]
            let planned_ms = plan.sweep_ms * count as f64;
            chunks.push(ChunkTiming {
                sweeps: count,
                planned_ms,
                gpu_ms,
            });
            let end = start + count;
            if let Some(r) = resample {
                if end as f64 >= r.from * params.sweeps as f64 && end % r.every == 0 {
                    if cross.is_some_and(|c| end as f64 >= c.from * params.sweeps as f64) {
                        cross_into_best(prepared, &adj, &buffers.spins, params.anneals, n, end)?;
                    }
                    resample_population(prepared, &buffers.spins, params.anneals, n, r.frac, end)?;
                }
            }
            if let Some(pop) = population.as_mut() {
                if end % pop.every == 0 && end / pop.every <= pop.resamples {
                    if cross.is_some_and(|c| end as f64 >= c.from * params.sweeps as f64) {
                        cross_into_best(prepared, &adj, &buffers.spins, params.anneals, n, end)?;
                    }
                    let beta = host_beta(&window_args, end - 1);
                    pop.step(prepared, &adj, &buffers.spins, params.anneals, beta)?;
                }
            }
            if let Some(watch) = watch {
                let reads = checkpoint_reads(
                    prepared,
                    &buffers.spins,
                    params.anneals,
                    &population,
                    &mut incumbent,
                )?;
                if let Some(report) = watch.report {
                    report(end, params.sweeps, &reads);
                }
                let best = incumbent.as_ref().map_or(i64::MAX, |b| b.0);
                let mut stop_at_gate = false;
                for (index, &frac) in watch.fracs.iter().enumerate() {
                    if crossed(frac, start, count, params.sweeps) && (watch.stop)(index, best) {
                        stop_at_gate = true;
                    }
                }
                if stop_at_gate {
                    break;
                }
                if end < params.sweeps && watch.pause.is_some_and(|pause| pause()) {
                    let Some(slot) = watch.resume else {
                        return Err(ClusterDeviceError::Parameter(
                            "pause requires a resume slot",
                        ));
                    };
                    let state = AnnealState {
                        params: params.clone(),
                        identity: state_identity(prepared),
                        sweep: end,
                        spins: read_slice::<i8>(&buffers.spins, params.anneals * n),
                        rng: read_slice::<u32>(&buffers.rng, params.anneals * CLUSTER_THREADS * 2),
                        population,
                        resample,
                        cross,
                        best: incumbent,
                        windows,
                    };
                    let rng = state.rng.clone();
                    *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(state);
                    return Ok(ClusterTrace {
                        spins: reads,
                        rng,
                        chunks,
                    });
                }
            }
        }
        if final_descent && cross.is_some() {
            cross_into_best(
                prepared,
                &adj,
                &buffers.spins,
                params.anneals,
                n,
                params.sweeps,
            )?;
        }
        if final_descent {
            for _ in 0..MAX_DESCENT_PASSES {
                if stop() {
                    return Err(ClusterDeviceError::Cancelled);
                }
                write_slice(&buffers.changed, &[0_i32]);
                let window = Window {
                    sweep0: 0,
                    nsweeps: 0,
                    final_pass: 1,
                };
                let gpu_ms = self.dispatch(&buffers, &args, window, params.anneals, busy_us)?;
                if let Some(report) = watch.and_then(|w| w.report) {
                    let reads = checkpoint_reads(
                        prepared,
                        &buffers.spins,
                        params.anneals,
                        &population,
                        &mut incumbent,
                    )?;
                    report(params.sweeps, params.sweeps, &reads);
                }
                chunks.push(ChunkTiming {
                    sweeps: 0,
                    planned_ms: plan.sweep_ms,
                    gpu_ms,
                });
                // A pass without a flip leaves every later pass unchanged.
                if read_slice::<i32>(&buffers.changed, 1).first() == Some(&0) {
                    break;
                }
            }
        }
        let spins = checkpoint_reads(
            prepared,
            &buffers.spins,
            params.anneals,
            &population,
            &mut incumbent,
        )?;
        let rng = read_slice::<u32>(&buffers.rng, params.anneals * CLUSTER_THREADS * 2);
        Ok(ClusterTrace { spins, rng, chunks })
    }

    fn upload(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
    ) -> Result<Buffers, ClusterDeviceError> {
        let d = prepared.layout();
        let n = prepared.original_graph().num_nodes();
        let (spins, rng) = initial_state(prepared, params.anneals, params.seed)?;
        let zeros = |bytes: usize| self.zeroed(bytes);
        Ok(Buffers {
            uploads: [
                self.upload_slice(&d.tiles)?,
                self.upload_slice(&d.gauges)?,
                self.upload_slice(&d.pairs)?,
                self.upload_slice(&d.weak_ell)?,
                self.upload_slice(&d.all_ell)?,
                self.upload_slice(&d.color_off)?,
                self.upload_slice(&d.h)?,
                self.upload_slice(&d.tile_w)?,
                self.upload_slice(&d.link_w)?,
            ],
            spins: self.upload_slice(&spins)?,
            rng: self.upload_slice(&rng)?,
            parent: zeros(params.anneals * n * 4)?,
            acc: zeros(params.anneals * n * 4)?,
            changed: zeros(4)?,
        })
    }

    /// A shared buffer holding `data`, or one zeroed element when it is empty.
    /// A failed allocation is a capacity refusal.
    fn upload_slice<T: Copy>(&self, data: &[T]) -> Result<metal::Buffer, ClusterDeviceError> {
        if data.is_empty() {
            return self.zeroed(std::mem::size_of::<T>());
        }
        let bytes = std::mem::size_of_val(data);
        self.checked(
            self.device.new_buffer_with_data(
                data.as_ptr().cast(),
                bytes as u64,
                MTLResourceOptions::StorageModeShared,
            ),
            bytes,
        )
    }

    fn zeroed(&self, bytes: usize) -> Result<metal::Buffer, ClusterDeviceError> {
        let buffer = self.checked(
            self.device
                .new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared),
            bytes,
        )?;
        // SAFETY: `contents` points at `bytes` writable bytes of a new, nonnull
        // shared buffer that no command buffer uses yet.
        unsafe { std::ptr::write_bytes(buffer.contents().cast::<u8>(), 0, bytes) };
        Ok(buffer)
    }

    /// `buffer`, or a capacity refusal when the allocation returned nil.
    fn checked(
        &self,
        buffer: metal::Buffer,
        bytes: usize,
    ) -> Result<metal::Buffer, ClusterDeviceError> {
        // A nil handle is a failed allocation; `checked_buffer` detects it.
        let buffer = crate::sampler::checked_buffer(buffer).ok();
        require_buffer(buffer, bytes, self.device.max_buffer_length() as usize)
    }

    /// Encode, commit, and wait for one command buffer. Passes its GPU
    /// microseconds to `busy_us` and returns its GPU milliseconds.
    fn dispatch(
        &self,
        buffers: &Buffers,
        args: &ClusterArgs,
        window: Window,
        anneals: usize,
        busy_us: &dyn Fn(u64),
    ) -> Result<f64, ClusterDeviceError> {
        let cmd = self.queue.new_command_buffer();
        let encoder = cmd.new_compute_command_encoder();
        let small = usize::try_from(args.n).is_ok_and(|n| n <= CLUSTER_TG_NODES);
        let pipeline = match &self.pipeline_tg {
            Some(tg) if small => tg,
            _ => &self.pipeline,
        };
        encoder.set_compute_pipeline_state(pipeline);
        for (index, buffer) in buffers.uploads.iter().enumerate() {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        set_value(encoder, 9, args);
        set_value(encoder, 10, &window);
        encoder.set_buffer(11, Some(&buffers.spins), 0);
        encoder.set_buffer(12, Some(&buffers.rng), 0);
        encoder.set_buffer(13, Some(&buffers.parent), 0);
        encoder.set_buffer(14, Some(&buffers.acc), 0);
        encoder.set_buffer(15, Some(&buffers.changed), 0);
        encoder.dispatch_thread_groups(
            MTLSize::new(anneals as u64, 1, 1),
            MTLSize::new(CLUSTER_THREADS as u64, 1, 1),
        );
        encoder.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        let status = cmd.status();
        if status != metal::MTLCommandBufferStatus::Completed {
            return Err(ClusterDeviceError::CommandBuffer(format!("{status:?}")));
        }
        let gpu_us = crate::sampler::gpu_time_us(cmd);
        busy_us(gpu_us);
        #[expect(
            clippy::cast_precision_loss,
            reason = "GPU microseconds of one command buffer are far below 2^52"
        )]
        let gpu_ms = gpu_us as f64 / 1000.0;
        Ok(gpu_ms)
    }
}

/// The buffers of one anneal call, bound at the kernel's indices.
struct Buffers {
    /// Buffers 0 through 8: the prepared arrays in `DeviceLayout` order.
    uploads: [metal::Buffer; 9],
    /// Buffer 11: `n` spins per anneal.
    spins: metal::Buffer,
    /// Buffer 12: two words per thread.
    rng: metal::Buffer,
    /// Buffer 13: `n` union-find parents per anneal.
    parent: metal::Buffer,
    /// Buffer 14: `n` component sums per anneal.
    acc: metal::Buffer,
    /// Buffer 15: set when a greedy pass flips a spin.
    changed: metal::Buffer,
}

fn window_int(value: usize) -> Result<i32, ClusterDeviceError> {
    i32::try_from(value).map_err(|_| ClusterDeviceError::Parameter("sweep exceeds i32"))
}

fn set_value<T>(encoder: &metal::ComputeCommandEncoderRef, index: u64, value: &T) {
    encoder.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        std::ptr::from_ref(value).cast(),
    );
}

/// `buffer`, or [`CapacityError::Buffer`] when `None`: the allocation of
/// `bytes` against a `max` byte buffer limit failed.
fn require_buffer(
    buffer: Option<metal::Buffer>,
    bytes: usize,
    max: usize,
) -> Result<metal::Buffer, ClusterDeviceError> {
    buffer.ok_or_else(|| CapacityError::Buffer { needed: bytes, max }.into())
}

fn write_slice<T: Copy>(buffer: &metal::Buffer, values: &[T]) {
    // SAFETY: the buffer is shared storage of at least `values.len()`
    // elements of `T`, and no command buffer uses it now.
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), buffer.contents().cast(), values.len());
    }
}

fn read_slice<T: Copy>(buffer: &metal::Buffer, len: usize) -> Vec<T> {
    // SAFETY: the buffer is shared storage of at least `len` initialized
    // elements of `T`, and every command buffer that wrote it has completed.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<T>(), len) }.to_vec()
}

/// The bytes of every buffer one call allocates, in allocation order: the
/// nine uploads (one element at least), then spins, random state,
/// `parent`, `acc`, and the descent flag. Saturates on overflow.
fn buffer_bytes(prepared: &PreparedGraph, anneals: usize) -> [usize; 14] {
    let d = prepared.layout();
    let n = prepared.original_graph().num_nodes();
    let ints = |len: usize| len.max(1).saturating_mul(4);
    let per_anneal = anneals.saturating_mul(n);
    [
        ints(d.tiles.len()),
        d.gauges.len().max(1),
        ints(d.pairs.len()),
        ints(d.weak_ell.len()),
        ints(d.all_ell.len()),
        ints(d.color_off.len()),
        ints(d.h.len()),
        ints(d.tile_w.len()),
        ints(d.link_w.len()),
        per_anneal,
        anneals.saturating_mul(CLUSTER_THREADS).saturating_mul(8),
        per_anneal.saturating_mul(4),
        per_anneal.saturating_mul(4),
        4,
    ]
}

/// The command buffers of a ladder run: `(first sweep, sweeps, beta)`. Each
/// rung splits into windows no longer than the longest window of `plan`,
/// so no command buffer crosses a rung or runs longer than planned.
fn ladder_windows(
    plan: &[(usize, usize)],
    ladder: &BetaLadder,
) -> Vec<(usize, usize, Option<f32>)> {
    let longest = plan
        .iter()
        .map(|&(_, count)| count)
        .max()
        .unwrap_or(1)
        .max(1);
    let per = ladder.sweeps_per_beta;
    let mut windows = Vec::new();
    for (rung, &beta) in ladder.betas.iter().enumerate() {
        let mut done = 0;
        while done < per {
            let count = longest.min(per - done);
            windows.push((rung * per + done, count, Some(beta)));
            done += count;
        }
    }
    windows
}

/// Refuse a launch of `anneals` anneals of `prepared` before any buffer
/// exists: a `uint` index of the kernel past its range, the total past the
/// usable memory, or one buffer past the single-buffer limit.
///
/// The kernel's `uint` indices: each anneal's region starts at
/// `anneal * n` in the spins, `parent`, and `acc`; each thread's random
/// state is `anneal * 512 + thread`; an ELL group is `group * n + node`.
/// Preparation bounds the `int` tile, pair, colour, and ELL counts.
fn check_capacity(
    prepared: &PreparedGraph,
    anneals: usize,
    limits: &DeviceLimits,
) -> Result<(), ClusterDeviceError> {
    if anneals == 0 {
        return Err(PrepareError::EmptyLaunch.into());
    }
    let d = prepared.layout();
    let n = prepared.original_graph().num_nodes();
    if let Some(entries) = [
        anneals.saturating_mul(n),
        anneals.saturating_mul(CLUSTER_THREADS),
        d.weak_ell.len(),
        d.all_ell.len(),
    ]
    .into_iter()
    .filter(|&e| e > MAX_UINT_INDEX)
    .max()
    {
        return Err(CapacityError::Index {
            entries,
            max: MAX_UINT_INDEX,
        }
        .into());
    }
    let needed = prepared.footprint().total(anneals, 1);
    if needed > limits.usable_bytes() {
        return Err(CapacityError::Memory {
            needed,
            usable: limits.usable_bytes(),
        }
        .into());
    }
    let largest = buffer_bytes(prepared, anneals)
        .into_iter()
        .max()
        .unwrap_or(0);
    if largest > limits.max_buffer_bytes {
        return Err(CapacityError::Buffer {
            needed: largest,
            max: limits.max_buffer_bytes,
        }
        .into());
    }
    Ok(())
}

/// Initial device-order spins and two random words per thread
/// (`gpucluster.cu:311-319`). Each splitmix64 value, made odd, splits into
/// its low and high words, so the low word, and the state, is never zero.
/// Wrapping arithmetic preserves the unsigned C++ operations.
fn initial_state(
    prepared: &PreparedGraph,
    anneals: usize,
    seed: u64,
) -> Result<(Vec<i8>, Vec<u32>), ClusterDeviceError> {
    let count = |width: usize| {
        anneals
            .checked_mul(width)
            .ok_or(ClusterDeviceError::Parameter("allocation size overflow"))
    };
    let spins = count(prepared.original_graph().num_nodes())?;
    let threads = count(CLUSTER_THREADS)?;
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x0123_4567);
    let mut rng = Vec::with_capacity(threads * 2);
    for _ in 0..threads {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let z = (z ^ (z >> 31)) | 1;
        rng.push(u32::try_from(z & 0xFFFF_FFFF).unwrap_or(1));
        rng.push(u32::try_from(z >> 32).unwrap_or(0));
    }
    let mut y = seed ^ 0xD1B5_4A32_D192_ED03;
    let spins = (0..spins)
        .map(|_| {
            y ^= y << 13;
            y ^= y >> 7;
            y ^= y << 17;
            if (y >> 33) & 1 == 1 {
                1
            } else {
                -1
            }
        })
        .collect();
    Ok((spins, rng))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::{Model, Motifs, Weights};

    mod corner_sharing_data {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/corner_sharing.rs"
        ));
    }

    fn limits() -> DeviceLimits {
        DeviceLimits {
            memory_bytes: 1 << 30,
            max_buffer_bytes: 1 << 30,
        }
    }

    #[test]
    fn ladder_windows_stay_inside_rungs() {
        let ladder = BetaLadder {
            betas: vec![0.5, 1.0],
            sweeps_per_beta: 5,
        };
        assert_eq!(
            ladder_windows(&[(0, 2), (2, 2), (4, 2), (6, 2), (8, 2)], &ladder),
            [
                (0, 2, Some(0.5)),
                (2, 2, Some(0.5)),
                (4, 1, Some(0.5)),
                (5, 2, Some(1.0)),
                (7, 2, Some(1.0)),
                (9, 1, Some(1.0)),
            ]
        );
        // A plan longer than a rung runs each rung in one command buffer.
        assert_eq!(
            ladder_windows(&[(0, 10)], &ladder),
            [(0, 5, Some(0.5)), (5, 5, Some(1.0))]
        );
    }

    #[test]
    fn a_ladder_must_cover_the_sweeps_with_positive_betas() {
        let with = |betas: Vec<f32>, sweeps_per_beta, sweeps| ClusterParams {
            sweeps,
            ladder: Some(BetaLadder {
                betas,
                sweeps_per_beta,
            }),
            ..ClusterParams::default()
        };
        with(vec![0.5, 1.0], 3, 6).validate().unwrap();
        for bad in [
            with(vec![0.5, 1.0], 3, 7),
            with(vec![0.5, 1.0], 0, 6),
            with(vec![0.5, 0.0], 3, 6),
            with(vec![0.5, f32::NAN], 3, 6),
            with(vec![], 3, 6),
        ] {
            assert!(
                matches!(bad.validate(), Err(ClusterDeviceError::Parameter(_))),
                "{bad:?}"
            );
        }
    }

    /// A family job at the corner of the `quip-metal-otsuka` box fits the
    /// cluster budgets on this host: `maxNodes` nodes, a node of degree 128,
    /// so both ELL tables are 128 slots wide, and 256 anneals. The model is a
    /// ring with one hub. It passes `check_capacity`, and the default
    /// schedule plans one sweep within the one-sweep limit.
    #[test]
    fn a_family_job_at_the_advertised_corner_fits_the_cluster_budgets() {
        let limits = crate::sampler::host_device_limits();
        let identity = crate::metal_otsuka_identity(limits, None).unwrap();
        let n = identity.max_nodes as usize;
        let degree = identity.limits.max_degree.unwrap() as usize;
        let anneals = crate::cluster::sampler::MAX_READS;
        let mut edges: Vec<(u32, u32)> = (0..n).map(|u| (u as u32, ((u + 1) % n) as u32)).collect();
        edges.extend((0..degree - 2).map(|k| (0, (2 + 2 * k) as u32)));
        let j: Vec<i32> = (0..edges.len())
            .map(|k| if k % 2 == 0 { 500 } else { -500 })
            .collect();
        let prepared = PreparedGraph::new(
            &Model {
                h_milli: &vec![0; n],
                edges: &edges,
                j_milli: &j,
            },
            &Motifs {
                tiles: &[],
                gauges: &[],
                pairs: &[],
            },
            Weights::FULL,
            limits,
            anneals,
        )
        .unwrap();
        assert_eq!(prepared.layout().header[3], degree as i32, "weak width");
        assert_eq!(prepared.layout().header[4], degree as i32, "all width");
        check_capacity(&prepared, anneals, limits).unwrap();
        let params = ClusterParams {
            anneals,
            ..ClusterParams::default()
        };
        let plan =
            crate::sampler::cluster_plan(anneals, n, params.sweeps, params.chunk_cost(), None);
        assert!(
            plan.sweep_ms <= crate::sampler::ONE_SWEEP_MAX_MS,
            "{} ms per sweep",
            plan.sweep_ms
        );
        assert!(!plan.windows.is_empty());
        // The CUDA shape bound: half as many tiles and pairs as nodes, every
        // node its own color, at full width.
        let shape = crate::capacity::ClusterShape {
            nodes: n,
            tiles: n / 2,
            links: n / 2,
            weak_width: degree,
            all_width: degree,
            colors: n,
        };
        let needed = crate::capacity::cluster_footprint(shape).total(anneals, 1);
        assert!(needed <= limits.usable_bytes(), "{needed} bytes");
    }

    /// The shared corner-sharing fixture at 250 milli weights.
    fn corner_sharing() -> PreparedGraph {
        let fixture = corner_sharing_data::corner_sharing();
        PreparedGraph::new(
            &Model {
                h_milli: &fixture.h,
                edges: &fixture.edges,
                j_milli: &fixture.j,
            },
            &Motifs {
                tiles: &fixture.tiles,
                gauges: &fixture.gauges,
                pairs: &fixture.pairs,
            },
            Weights {
                tile_milli: 250,
                pair_milli: 250,
            },
            &limits(),
            1,
        )
        .unwrap()
    }

    fn single_node() -> PreparedGraph {
        PreparedGraph::new(
            &Model {
                h_milli: &[0],
                edges: &[],
                j_milli: &[],
            },
            &Motifs {
                tiles: &[],
                gauges: &[],
                pairs: &[],
            },
            Weights::FULL,
            &limits(),
            1,
        )
        .unwrap()
    }

    #[test]
    fn pause_snapshot_round_trip_keeps_population_rng_and_schedule() {
        let prepared = single_node();
        let params = ClusterParams {
            sweeps: 20,
            ..ClusterParams::default()
        };
        let (spins, rng) = initial_state(&prepared, 1, params.seed).unwrap();
        let state = AnnealState {
            params: params.clone(),
            identity: state_identity(&prepared),
            sweep: 10,
            spins,
            rng,
            population: Some(Population {
                every: 5,
                resamples: 4,
                houdayer: 1,
                last_beta: 3.25,
                rng: 0x1234_5678_90ab_cdef,
                best: Some((0, vec![-1])),
            }),
            resample: None,
            cross: None,
            best: Some((0, vec![-1])),
            windows: vec![(0, 5, None), (5, 5, None), (10, 5, None), (15, 5, None)],
        };
        let bytes = serde_json::to_vec(&state).unwrap();
        let restored: AnnealState = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored, state);
        restored.validate(&prepared, &params).unwrap();
        let mut corrupt = restored.clone();
        corrupt.windows[1].0 = 6;
        assert!(corrupt.validate(&prepared, &params).is_err());
        corrupt = restored.clone();
        corrupt.population.as_mut().unwrap().every = 0;
        assert!(corrupt.validate(&prepared, &params).is_err());
        let different = ClusterParams { seed: 9, ..params };
        assert!(restored.validate(&prepared, &different).is_err());
    }

    #[test]
    fn command_windows_stop_at_every_gate_even_on_short_schedules() {
        let windows = split_checkpoints(&[(0, 16, None)], &[0.5, 0.625, 0.75, 0.875], 16);
        assert_eq!(
            windows,
            [
                (0, 8, None),
                (8, 2, None),
                (10, 2, None),
                (12, 2, None),
                (14, 2, None)
            ]
        );
    }

    #[test]
    #[ignore = "GPU measurement of exact population pause/resume"]
    #[expect(
        clippy::print_stderr,
        reason = "ignored measurement reports its elapsed time"
    )]
    fn paused_population_matches_uninterrupted_spins_and_rng() {
        let device = ClusterDevice::open(0).unwrap();
        let prepared = corner_sharing();
        let params = ClusterParams {
            sweeps: 262_144,
            anneals: 4,
            seed: 71,
            ..ClusterParams::default()
        };
        let full = device
            .run(&prepared, &params, &|| false, &|_| {}, true, None, None)
            .unwrap();
        let resume = Mutex::new(None);
        let paused = std::sync::atomic::AtomicBool::new(false);
        let report = |done: usize, total: usize, _: &[Vec<i8>]| {
            if done >= total / 2 {
                paused.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        };
        let pause = || paused.load(std::sync::atomic::Ordering::Relaxed);
        let watch = Watch {
            fracs: &super::super::learn::GATES,
            stop: &|_, _| false,
            report: Some(&report),
            pause: Some(&pause),
            resume: Some(&resume),
        };
        let before = std::time::Instant::now();
        device
            .run(
                &prepared,
                &params,
                &|| false,
                &|_| {},
                true,
                None,
                Some(&watch),
            )
            .unwrap();
        let state = resume.lock().unwrap().take().unwrap();
        assert!(state.sweep >= params.sweeps / 2 && state.sweep < params.sweeps);
        let serialized = serde_json::to_vec(&state).unwrap();
        *resume.lock().unwrap() = Some(serde_json::from_slice(&serialized).unwrap());
        let watch = Watch {
            pause: Some(&|| false),
            report: None,
            ..watch
        };
        let resumed = device
            .run(
                &prepared,
                &params,
                &|| false,
                &|_| {},
                true,
                None,
                Some(&watch),
            )
            .unwrap();
        assert_eq!(resumed.spins, full.spins);
        assert_eq!(resumed.rng, full.rng);
        assert!(resume.lock().unwrap().is_none());
        eprintln!(
            "pause/resume measurement: {:.3} s, {} snapshot bytes",
            before.elapsed().as_secs_f64(),
            serialized.len()
        );
    }

    #[test]
    #[ignore = "GPU checkpoint reporting and cancellation measurement"]
    fn checkpoint_reads_are_delivered_before_cancellation() {
        let device = ClusterDevice::open(0).unwrap();
        let prepared = corner_sharing();
        let params = ClusterParams {
            sweeps: 64,
            anneals: 4,
            ..ClusterParams::default()
        };
        let delivered = Mutex::new(Vec::new());
        let report = |_done, _total, reads: &[Vec<i8>]| {
            *delivered.lock().unwrap() = reads.to_vec();
        };
        let stop = || !delivered.lock().unwrap().is_empty();
        let watch = Watch {
            report: Some(&report),
            ..Watch::gates(&[0.5], &|_, _| false)
        };
        assert!(matches!(
            device.anneal_reporting(&prepared, &params, &stop, &|_| {}, Some(&watch)),
            Err(ClusterDeviceError::Cancelled)
        ));
        let reads = delivered.into_inner().unwrap();
        assert_eq!(reads.len(), 4);
        for read in reads {
            prepared.energy(&read).unwrap();
        }
    }

    #[test]
    fn args_match_the_kernel_layout() {
        assert_eq!(std::mem::size_of::<ClusterArgs>(), 60);
        assert_eq!(std::mem::align_of::<ClusterArgs>(), 4);
        assert_eq!(std::mem::offset_of!(ClusterArgs, rounds), 24);
        assert_eq!(std::mem::offset_of!(ClusterArgs, all_groups), 32);
        assert_eq!(std::mem::offset_of!(ClusterArgs, beta_min), 36);
        assert_eq!(std::mem::offset_of!(ClusterArgs, dimer_w), 56);
        assert_eq!(std::mem::size_of::<Window>(), 12);
        assert!(SOURCE.contains("#define CLUSTER_THREADS 512"));
        assert_eq!(CLUSTER_THREADS, 512);
    }

    #[test]
    fn initialization_matches_the_research_seed_split_into_words() {
        let (spins, rng) = initial_state(&single_node(), 2, 1).unwrap();
        assert_eq!(spins, [-1, -1]);
        // The CUDA 64-bit states of seed 1, low word first.
        assert_eq!(
            &rng[..4],
            [0x50dc_981b, 0xc05a_6778, 0x9483_70bd, 0x9e32_cdf7]
        );
        assert_eq!(rng.len(), 2 * 512 * 2);
    }

    #[test]
    fn schedule_defaults_and_validation() {
        let q = ClusterParams::default();
        assert_eq!((q.sweeps, q.single_every, q.rounds), (65536, 1, 2));
        assert_eq!(
            (q.beta_min, q.beta_knee, q.knee_frac, q.beta_max),
            (1.0, 0.0, 0.0, 12.0)
        );
        q.validate().unwrap();
        for bad in [
            ClusterParams {
                sweeps: 0,
                ..q.clone()
            },
            ClusterParams {
                rounds: 0,
                ..q.clone()
            },
            ClusterParams {
                anneals: 0,
                ..q.clone()
            },
            ClusterParams {
                beta_min: f32::NAN,
                ..q.clone()
            },
            ClusterParams {
                beta_max: f32::INFINITY,
                ..q.clone()
            },
            ClusterParams {
                sweeps: usize::MAX,
                ..q.clone()
            },
            ClusterParams {
                single_every: usize::MAX,
                ..q.clone()
            },
            ClusterParams {
                rounds: usize::MAX,
                ..q.clone()
            },
            ClusterParams {
                knee_frac: 1.0,
                ..q.clone()
            },
            ClusterParams { beta_min: 0.0, ..q },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_failed_buffer_allocation_is_a_capacity_error() {
        let err = require_buffer(None, 64, 32).unwrap_err();
        assert!(
            matches!(
                err,
                ClusterDeviceError::Capacity(CapacityError::Buffer {
                    needed: 64,
                    max: 32
                })
            ),
            "{err:?}"
        );
    }

    #[test]
    fn allocations_match_the_footprint() {
        let empty = single_node();
        let full = corner_sharing();
        // Tiles, gauges, pairs, and residual edges in both ELL tables.
        let d = full.layout();
        assert!(!d.tiles.is_empty() && !d.pairs.is_empty());
        assert!(d.weak_ell.iter().any(|&word| word != 0));
        assert!(!d.all_ell.is_empty());
        for p in [&empty, &full] {
            for anneals in [1, 3, 64] {
                let total: usize = buffer_bytes(p, anneals).iter().sum();
                assert_eq!(total, p.footprint().total(anneals, 1));
            }
        }
    }

    #[test]
    fn more_rounds_give_proportionally_smaller_windows() {
        // At 1,000 nodes, one anneal, and 1.4e6 updates per second, a
        // 500 ms budget holds 100 sweeps at the measured factor of 7.0.
        let windows = |q: &ClusterParams| {
            crate::sampler::cluster_plan(1, 1000, 1000, q.chunk_cost(), Some(1.4e6)).windows
        };
        let default = ClusterParams::default();
        assert_eq!(default.chunk_cost(), CLUSTER_COST_FACTOR);
        assert_eq!(windows(&default)[0], (0, 100));
        // Four node passes at the default; 8 and 10 with 6 and 8 rounds.
        let six = ClusterParams {
            rounds: 6,
            ..default.clone()
        };
        let eight = ClusterParams {
            rounds: 8,
            ..default.clone()
        };
        assert_eq!(windows(&six)[0], (0, 50));
        assert_eq!(windows(&eight)[0], (0, 40));
        // A lighter schedule keeps the measured factor.
        let light = ClusterParams {
            rounds: 1,
            single_every: 0,
            ..default
        };
        assert_eq!(light.chunk_cost(), CLUSTER_COST_FACTOR);
    }

    #[test]
    fn a_buffer_past_the_single_buffer_limit_is_refused() {
        let p = single_node();
        // The random state, 512 threads of 8 bytes per anneal, is the largest.
        let largest = 3 * 512 * 8;
        assert_eq!(buffer_bytes(&p, 3).into_iter().max(), Some(largest));
        let fits = DeviceLimits {
            max_buffer_bytes: largest,
            ..limits()
        };
        check_capacity(&p, 3, &fits).unwrap();
        let over = DeviceLimits {
            max_buffer_bytes: largest - 1,
            ..limits()
        };
        assert!(matches!(
            check_capacity(&p, 3, &over),
            Err(ClusterDeviceError::Capacity(CapacityError::Buffer {
                needed,
                max
            })) if needed == largest && max == largest - 1
        ));
    }

    #[test]
    fn memory_and_index_limits_are_refused() {
        let p = single_node();
        let total = p.footprint().total(2, 1);
        let tight = DeviceLimits {
            memory_bytes: total.div_ceil(4) * 5,
            max_buffer_bytes: 1 << 30,
        };
        check_capacity(&p, 2, &tight).unwrap();
        assert!(matches!(
            check_capacity(&p, 3, &tight),
            Err(ClusterDeviceError::Capacity(CapacityError::Memory { .. }))
        ));
        let anneals = MAX_UINT_INDEX / CLUSTER_THREADS + 1;
        assert!(matches!(
            check_capacity(&p, anneals, &limits()),
            Err(ClusterDeviceError::Capacity(CapacityError::Index { entries, .. }))
                if entries == anneals * CLUSTER_THREADS
        ));
        assert!(matches!(
            check_capacity(&p, 0, &limits()),
            Err(ClusterDeviceError::Prepare(PrepareError::EmptyLaunch))
        ));
    }
}

/// Population resampling: overwrite the worst `frac` of the anneals with
/// copies of the best every `every` sweeps, from the fraction `from` of the
/// schedule on. It runs only without the population step, by default at
/// 1024,0.05,0; `QUIP_RESAMPLE=every,frac,from` overrides it and
/// `QUIP_RESAMPLE=off` disables it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Resample {
    every: usize,
    frac: f64,
    from: f64,
}

impl Resample {
    // 1024/0.05 on winners q605 and q604 at 1,048,576 sweeps: -5,083.6k and
    // -5,086.1k, against -5,080.2k and -5,080.1k for 4096/0.1 (2026-11-16).
    const DEFAULT: Self = Self {
        every: 1024,
        frac: 0.05,
        from: 0.0,
    };

    fn from_env() -> Option<Self> {
        let Ok(v) = std::env::var("QUIP_RESAMPLE") else {
            return Some(Self::DEFAULT);
        };
        if v == "off" {
            return None;
        }
        let f: Vec<&str> = v.split(',').collect();
        Some(Self {
            every: f.first()?.trim().parse().ok()?,
            frac: f.get(1)?.trim().parse().ok()?,
            from: f.get(2)?.trim().parse().ok()?,
        })
    }
}

fn resample_population(
    prepared: &PreparedGraph,
    spins: &metal::Buffer,
    anneals: usize,
    n: usize,
    frac: f64,
    sweep: usize,
) -> Result<(), ClusterDeviceError> {
    let mut states = read_slice::<i8>(spins, anneals * n);
    // Rank by total energy. `QUIP_RESAMPLE_KEY=strong` ranks by strong
    // energy (the defect count) first: on the qblock 338 and 337 replays at
    // 1,048,576 sweeps it averaged -5,075.2k against -5,082.1k.
    let by_strong = std::env::var("QUIP_RESAMPLE_KEY").is_ok_and(|v| v == "strong");
    let mut order: Vec<(i64, i64, usize)> = Vec::with_capacity(anneals);
    for (i, s) in states.chunks_exact(n).enumerate() {
        let spins = prepared.unpermute(s)?;
        let e = prepared.original_graph().energy(&spins);
        let key = if by_strong {
            prepared.original_graph().strong_energy(&spins)
        } else {
            e
        };
        order.push((key, e, i));
    }
    order.sort_unstable();
    if std::env::var_os("QUIP_RESAMPLE_LOG").is_some() {
        let mut line = format!("r {sweep}");
        let mut by_strong: Vec<(i64, i64)> = Vec::with_capacity(anneals);
        for (i, s) in states.chunks_exact(n).enumerate() {
            let spins = prepared.unpermute(s)?;
            by_strong.push((
                prepared.original_graph().strong_energy(&spins),
                order.iter().find(|o| o.2 == i).map_or(0, |o| o.1),
            ));
        }
        by_strong.sort_unstable();
        for (strong, e) in by_strong.iter().take(10) {
            line.push_str(&format!(" {strong}:{e}"));
        }
        let best = by_strong.iter().map(|x| x.1).min().unwrap_or(0);
        line.push_str(&format!(" best {best}"));
        resample_log(&line);
    }
    let k = ((anneals as f64) * frac) as usize;
    for i in 0..k.min(anneals / 2) {
        let (best, worst) = (order[i].2, order[anneals - 1 - i].2);
        states.copy_within(best * n..(best + 1) * n, worst * n);
    }
    write_slice(spins, &states);
    Ok(())
}

/// Original-order reads and completed/total sweeps at a command-buffer boundary.
pub type CheckpointReport<'a> = dyn Fn(usize, usize, &[Vec<i8>]) + 'a;

/// Report each window before checking the gate or pause request. Gate stops run
/// final descent. Pauses save the state without descent and resume that state.
pub struct Watch<'a> {
    pub fracs: &'a [f64],
    pub stop: &'a dyn Fn(usize, i64) -> bool,
    /// Original-order reads, delivered before a gate or pause decision.
    pub report: Option<&'a CheckpointReport<'a>>,
    /// A pause retains the exact state without descent or reinitialization.
    pub pause: Option<&'a dyn Fn() -> bool>,
    pub resume: Option<&'a Mutex<Option<AnnealState>>>,
}

impl<'a> Watch<'a> {
    #[must_use]
    pub fn gates(fracs: &'a [f64], stop: &'a dyn Fn(usize, i64) -> bool) -> Self {
        Self {
            fracs,
            stop,
            report: None,
            pause: None,
            resume: None,
        }
    }
}

/// A host snapshot at a command-buffer boundary. Parent and accumulator arrays
/// are scratch: the kernel resets them at the start of each sweep.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnnealState {
    params: ClusterParams,
    identity: u64,
    sweep: usize,
    spins: Vec<i8>,
    rng: Vec<u32>,
    population: Option<Population>,
    resample: Option<Resample>,
    cross: Option<Crossover>,
    best: Option<(i64, Vec<i8>)>,
    windows: Vec<(usize, usize, Option<f32>)>,
}

impl AnnealState {
    #[must_use]
    pub fn completed_sweeps(&self) -> usize {
        self.sweep
    }

    fn validate(
        &self,
        prepared: &PreparedGraph,
        params: &ClusterParams,
    ) -> Result<(), ClusterDeviceError> {
        let n = prepared.original_graph().num_nodes();
        let valid_best = |best: &Option<(i64, Vec<i8>)>| {
            best.as_ref().is_none_or(|(_, spins)| {
                spins.len() == n && spins.iter().all(|&s| s == -1 || s == 1)
            })
        };
        let mut end = 0;
        let valid_windows = self.windows.iter().all(|&(at, len, beta)| {
            let contiguous = at == end && len > 0;
            end = at.saturating_add(len);
            contiguous && end <= params.sweeps && beta.is_none_or(|b| b.is_finite() && b > 0.0)
        }) && end == params.sweeps;
        if &self.params != params
            || self.identity != state_identity(prepared)
            || self.sweep >= params.sweeps
            || self.spins.len() != n * params.anneals
            || self.rng.len() != params.anneals * CLUSTER_THREADS * 2
            || self.spins.iter().any(|&s| s != -1 && s != 1)
            || !valid_windows
            || !valid_best(&self.best)
            || self.population.as_ref().is_some_and(|p| {
                p.every == 0 || p.resamples == 0 || !p.last_beta.is_finite() || !valid_best(&p.best)
            })
            || self.resample.is_some_and(|r| {
                r.every == 0 || !(0.0..=1.0).contains(&r.frac) || !(0.0..=1.0).contains(&r.from)
            })
            || self.cross.is_some_and(|c| !(0.0..=1.0).contains(&c.from))
            || !self.windows.iter().any(|&(at, _, _)| at == self.sweep)
        {
            return Err(ClusterDeviceError::Parameter(
                "resume state does not match this job",
            ));
        }
        Ok(())
    }
}

fn state_identity(prepared: &PreparedGraph) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    let d = prepared.layout();
    d.header.hash(&mut hash);
    for v in [
        &d.tiles,
        &d.pairs,
        &d.weak_ell,
        &d.all_ell,
        &d.color_off,
        &d.h,
        &d.tile_w,
        &d.link_w,
    ] {
        v.hash(&mut hash);
    }
    d.gauges.hash(&mut hash);
    prepared.device_to_original().hash(&mut hash);
    hash.finish()
}

fn checkpoint_reads(
    prepared: &PreparedGraph,
    spins: &metal::Buffer,
    anneals: usize,
    population: &Option<Population>,
    incumbent: &mut Option<(i64, Vec<i8>)>,
) -> Result<Vec<Vec<i8>>, ClusterDeviceError> {
    let n = prepared.original_graph().num_nodes();
    let mut reads = host_states(prepared, spins, anneals, n)?;
    if let Some(best) = population.as_ref().and_then(|p| p.best.as_ref()) {
        if incumbent.as_ref().is_none_or(|held| best.0 < held.0) {
            *incumbent = Some(best.clone());
        }
    }
    let energies: Vec<i64> = reads
        .iter()
        .map(|s| prepared.original_graph().energy(s))
        .collect();
    if let Some((at, &energy)) = energies.iter().enumerate().min_by_key(|(_, e)| **e) {
        if incumbent.as_ref().is_none_or(|held| energy < held.0) {
            *incumbent = Some((energy, reads[at].clone()));
        }
    }
    if let Some((energy, best)) = incumbent {
        if energies.iter().all(|e| e > energy) {
            if let Some((worst, _)) = energies.iter().enumerate().max_by_key(|(_, e)| **e) {
                reads[worst].clone_from(best);
            }
        }
    }
    Ok(reads)
}

fn split_checkpoints(
    windows: &[(usize, usize, Option<f32>)],
    fractions: &[f64],
    sweeps: usize,
) -> Vec<(usize, usize, Option<f32>)> {
    let mut cuts: Vec<usize> = fractions
        .iter()
        .filter(|f| f.is_finite() && **f > 0.0 && **f <= 1.0)
        .map(|f| (*f * sweeps as f64).ceil() as usize)
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut result = Vec::new();
    for &(start, count, beta) in windows {
        let mut at = start;
        for &cut in &cuts {
            if cut > at && cut < start + count {
                result.push((at, cut - at, beta));
                at = cut;
            }
        }
        result.push((at, start + count - at, beta));
    }
    result
}

/// The window `[start, start + count)` reaches `frac` of `sweeps`.
fn crossed(frac: f64, start: usize, count: usize, sweeps: usize) -> bool {
    #[expect(clippy::cast_precision_loss, reason = "sweep counts fit f64")]
    let at = frac * sweeps as f64;
    #[expect(clippy::cast_precision_loss, reason = "sweep counts fit f64")]
    let (start, end) = (start as f64, (start + count) as f64);
    start < at && end >= at
}

/// Shorter schedules are screens, which no checkpoint stops.
const DEEP_MIN_SWEEPS: usize = 262_144;

/// Experiment: append one line to the file `QUIP_RESAMPLE_LOG` names.
fn resample_log(line: &str) {
    use std::io::Write as _;
    let Some(path) = std::env::var_os("QUIP_RESAMPLE_LOG") else {
        return;
    };
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

/// Experiment: crossover into the best read. `QUIP_CROSS=from` turns it on
/// for anneals from the fraction `from` of the schedule; it runs at each
/// resampling or population step and once before the final descent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Crossover {
    from: f64,
}

impl Crossover {
    fn from_env() -> Option<Self> {
        let v = std::env::var("QUIP_CROSS").ok()?;
        Some(Self {
            from: v.trim().parse().ok()?,
        })
    }
}

/// Exact original couplings by node, `(neighbor, J milli)`.
fn adjacency(prepared: &PreparedGraph) -> Vec<Vec<(u32, i32)>> {
    let g = prepared.original_graph();
    let mut adj = vec![Vec::new(); g.num_nodes()];
    for (&(u, v), &j) in g.topology.ends().iter().zip(&g.j) {
        if j != 0 {
            adj[u].push((v as u32, j));
            adj[v].push((u as u32, j));
        }
    }
    adj
}

/// The original-order states of every anneal.
fn host_states(
    prepared: &PreparedGraph,
    spins: &metal::Buffer,
    anneals: usize,
    n: usize,
) -> Result<Vec<Vec<i8>>, ClusterDeviceError> {
    read_slice::<i8>(spins, anneals * n)
        .chunks_exact(n)
        .map(|s| prepared.unpermute(s).map_err(Into::into))
        .collect()
}

fn store_states(
    prepared: &PreparedGraph,
    spins: &metal::Buffer,
    states: &[Vec<i8>],
) -> Result<(), ClusterDeviceError> {
    let mut out = Vec::with_capacity(states.len() * states.first().map_or(0, Vec::len));
    for s in states {
        out.extend(prepared.permute(s)?);
    }
    write_slice(spins, &out);
    Ok(())
}

/// Give `best` every component of its difference with each of `others` that
/// lowers its energy. The components are connected over all couplings, so no
/// coupling joins two of them and their energy changes add. The model has no
/// fields, so each other read is first aligned to the best by a global flip
/// when that brings it closer. Returns the components taken.
fn cross_into(adj: &[Vec<(u32, i32)>], best: &mut [i8], others: &[&[i8]]) -> usize {
    let n = best.len();
    let mut taken = 0_usize;
    let mut in_d = vec![false; n];
    let mut seen = vec![false; n];
    let mut stack = Vec::new();
    let mut comp = Vec::new();
    for other in others {
        let diff = best
            .iter()
            .zip(other.iter())
            .filter(|(a, b)| a != b)
            .count();
        let sign: i8 = if 2 * diff > n { -1 } else { 1 };
        for u in 0..n {
            in_d[u] = best[u] != sign * other[u];
            seen[u] = false;
        }
        for root in 0..n {
            if !in_d[root] || seen[root] {
                continue;
            }
            seen[root] = true;
            stack.push(root);
            comp.clear();
            let mut delta = 0_i64;
            while let Some(u) = stack.pop() {
                comp.push(u);
                for &(v, j) in &adj[u] {
                    let v = v as usize;
                    if in_d[v] {
                        if !seen[v] {
                            seen[v] = true;
                            stack.push(v);
                        }
                    } else {
                        delta -= 2 * i64::from(j) * i64::from(best[u]) * i64::from(best[v]);
                    }
                }
            }
            if delta < 0 {
                for &u in &comp {
                    best[u] = -best[u];
                }
                taken += 1;
            }
        }
    }
    taken
}

/// Crossover of every other read into the lowest-energy read, on the device
/// buffer.
fn cross_into_best(
    prepared: &PreparedGraph,
    adj: &[Vec<(u32, i32)>],
    spins: &metal::Buffer,
    anneals: usize,
    n: usize,
    sweep: usize,
) -> Result<(), ClusterDeviceError> {
    let g = prepared.original_graph();
    let mut states = host_states(prepared, spins, anneals, n)?;
    let mut order: Vec<(i64, usize)> = states.iter().map(|s| g.energy(s)).zip(0..).collect();
    order.sort_unstable();
    let b = order[0].1;
    let mut best = states[b].clone();
    let others: Vec<&[i8]> = order[1..]
        .iter()
        .map(|&(_, r)| states[r].as_slice())
        .collect();
    let taken = cross_into(adj, &mut best, &others);
    if taken > 0 {
        resample_log(&format!(
            "x {sweep} {taken} {} {}",
            order[0].0,
            g.energy(&best)
        ));
        states[b] = best;
        store_states(prepared, spins, &states)?;
    }
    Ok(())
}

/// Experiment: the population step of the CPU Otsuka sampler and the CUDA
/// miner. `QUIP_POP=resamples,houdayer` runs `resamples` steps per schedule
/// (`QUIP_POP=off` disables them; unset gives [`POPULATION_DEFAULT`] on a
/// full anneal):
/// systematic resampling with weights `exp(-(beta - last) (E - E_min))` on
/// the exact energies, then `houdayer` rounds of Houdayer cluster swaps
/// between random replica pairs from beta 3. The best state seen replaces
/// the worst final read when it is lower than every final read.
/// Population steps and Houdayer rounds of a full anneal (at least
/// [`DEEP_MIN_SWEEPS`]) when `QUIP_POP` is unset, as the CUDA miner runs.
/// Measured 2026-11-17 on Apple M4 Max with 256 reads x 262,144 sweeps,
/// weak scale 1.5, on winning qblocks 748 and 745: -5,089.3k and -5,085.9k
/// at beta 1 to 12, against -5,084.3k and -5,080.7k for the copy-the-best
/// resampling at 40 x 1,048,576, beta 1 to 40 with the knee.
const POPULATION_DEFAULT: (usize, usize) = (256, 1);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Population {
    every: usize,
    resamples: usize,
    houdayer: usize,
    last_beta: f32,
    rng: u64,
    best: Option<(i64, Vec<i8>)>,
}

impl Population {
    fn from_env(sweeps: usize, beta_min: f32, seed: u64) -> Option<Self> {
        let (resamples, houdayer) = match std::env::var("QUIP_POP").ok().as_deref() {
            Some("off") => return None,
            Some(v) => {
                let f: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (*f.first()?, f.get(1).copied().unwrap_or(1))
            }
            None if sweeps >= DEEP_MIN_SWEEPS => POPULATION_DEFAULT,
            None => return None,
        };
        Some(Self {
            every: (sweeps / resamples.max(1)).max(1),
            resamples: resamples.max(1),
            houdayer,
            last_beta: beta_min,
            rng: seed ^ 0x9e37_79b9_7f4a_7c15 | 1,
            best: None,
        })
    }

    fn next(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn step(
        &mut self,
        prepared: &PreparedGraph,
        adj: &[Vec<(u32, i32)>],
        spins: &metal::Buffer,
        anneals: usize,
        beta: f32,
    ) -> Result<(), ClusterDeviceError> {
        let g = prepared.original_graph();
        let n = g.num_nodes();
        let mut states = host_states(prepared, spins, anneals, n)?;
        let r = states.len();
        let energy: Vec<i64> = states.iter().map(|s| g.energy(s)).collect();
        let (low_at, low) = energy
            .iter()
            .copied()
            .enumerate()
            .min_by_key(|&(_, e)| e)
            .unwrap_or((0, 0));
        if self.best.as_ref().is_none_or(|b| low < b.0) {
            self.best = Some((low, states[low_at].clone()));
        }
        let step = f64::from(beta - self.last_beta);
        if step > 0.0 {
            let weights: Vec<f64> = energy
                .iter()
                .map(|&e| (-step * (e - low) as f64 / 1000.0).exp())
                .collect();
            let stride = weights.iter().sum::<f64>() / r as f64;
            let mut mark = self.unit() * stride;
            let mut picks = Vec::with_capacity(r);
            let mut reach = 0.0;
            for (i, &w) in weights.iter().enumerate() {
                reach += w;
                while mark < reach && picks.len() < r {
                    picks.push(i);
                    mark += stride;
                }
            }
            picks.resize(r, r - 1);
            states = picks.iter().map(|&i| states[i].clone()).collect();
        }
        if self.houdayer > 0 && beta >= 3.0 {
            let mut order: Vec<usize> = (0..r).collect();
            let mut seen = vec![false; n];
            let mut cluster: Vec<usize> = Vec::new();
            for _ in 0..self.houdayer {
                for i in (1..r).rev() {
                    let j = (self.next() % (i as u64 + 1)) as usize;
                    order.swap(i, j);
                }
                for pair in order.as_chunks::<2>().0 {
                    let (a, b) = (pair[0].min(pair[1]), pair[0].max(pair[1]));
                    let (left, right) = states.split_at_mut(b);
                    let (sa, sb) = (&mut left[a], &mut right[0]);
                    let differ: Vec<usize> = (0..n).filter(|&u| sa[u] != sb[u]).collect();
                    if differ.is_empty() {
                        continue;
                    }
                    let root = differ[(self.next() % differ.len() as u64) as usize];
                    cluster.clear();
                    cluster.push(root);
                    seen[root] = true;
                    let mut at = 0;
                    while at < cluster.len() {
                        let u = cluster[at];
                        at += 1;
                        for &(v, _) in &adj[u] {
                            let v = v as usize;
                            if !seen[v] && sa[v] != sb[v] {
                                seen[v] = true;
                                cluster.push(v);
                            }
                        }
                    }
                    for &u in &cluster {
                        seen[u] = false;
                        sa[u] = -sa[u];
                        sb[u] = -sb[u];
                    }
                }
            }
        }
        store_states(prepared, spins, &states)?;
        self.last_beta = beta;
        resample_log(&format!("p {beta} {low}"));
        Ok(())
    }
}

/// The kernel's `beta_at` on the host, for curve schedules.
fn host_beta(args: &ClusterArgs, sweep: usize) -> f32 {
    let f = if args.sweeps > 1 {
        sweep as f32 / (args.sweeps - 1) as f32
    } else {
        1.0
    };
    if args.beta_knee > 0.0 && args.knee_frac > 0.0 && args.knee_frac < 1.0 {
        if f < args.knee_frac {
            return args.beta_min * (args.beta_knee / args.beta_min).powf(f / args.knee_frac);
        }
        return args.beta_knee
            * (args.beta_max / args.beta_knee).powf((f - args.knee_frac) / (1.0 - args.knee_frac));
    }
    args.beta_min * (args.beta_max / args.beta_min).powf(f)
}

/// Split `windows` so that none crosses a multiple of `every` that is at or
/// after `from`, for each `(every, from)` in `boundaries`.
fn split_windows(
    windows: &[(usize, usize, Option<f32>)],
    boundaries: &[(usize, usize)],
) -> Vec<(usize, usize, Option<f32>)> {
    let mut out = Vec::with_capacity(windows.len());
    for &(start, count, beta) in windows {
        let end = start + count;
        let mut at = start;
        while at < end {
            let mut next = end;
            for &(every, from) in boundaries {
                let boundary = at.max(from.saturating_sub(1)).div_euclid(every) * every + every;
                if boundary < next {
                    next = boundary;
                }
            }
            out.push((at, next - at, beta));
            at = next;
        }
    }
    out
}
