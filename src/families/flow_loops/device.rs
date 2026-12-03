// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Compilation on first use and checked dispatches of the constrained chain
//! kernel. Port of the CUDA `src/families/flow_loops/device.rs`: one
//! threadgroup of [`THREADS`] threads per replica, as one CUDA block each.
//!
//! CUDA runs every pass in one launch. Metal runs one command buffer per
//! pass, so no command buffer holds more than one pass of work under the
//! macOS GPU watchdog. Replica state stays in device buffers between passes,
//! and the kernel's per-replica `done` flag ends a replica exactly where the
//! single launch would, so the result equals one launch of every pass.

use super::{score, FlowProblem, FlowRun, LoopError};
use crate::metal_device::{check_threadgroup_width, compile_pipeline, MetalError};
use metal::{ComputePipelineState, Device, MTLResourceOptions, MTLSize};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const SOURCE: &str = include_str!("../../../kernels/flow_loops.metal");

/// Threads per replica, the kernel's `THREADS`.
const THREADS: usize = 128;

/// A device with the compiled `flow_loops` pipeline.
struct FlowDevice {
    index: usize,
    device: Device,
    queue: metal::CommandQueue,
    pipeline: ComputePipelineState,
}

impl FlowDevice {
    fn open(index: usize) -> Result<Self, LoopError> {
        let device = Device::all()
            .into_iter()
            .nth(index)
            .ok_or(MetalError::NoDevice(index))?;
        let pipeline = compile_pipeline(&device, SOURCE, "flow_loops")?;
        let maximum =
            usize::try_from(pipeline.max_total_threads_per_threadgroup()).unwrap_or(usize::MAX);
        check_threadgroup_width("flow_loops", maximum, THREADS)?;
        let queue = device.new_command_queue();
        Ok(Self {
            index,
            device,
            queue,
            pipeline,
        })
    }

    /// A shared buffer holding `data`. A nil allocation is a memory refusal.
    fn upload<T: Copy>(&self, data: &[T]) -> Result<metal::Buffer, LoopError> {
        let bytes = std::mem::size_of_val(data);
        let buffer = self.device.new_buffer_with_data(
            data.as_ptr().cast(),
            bytes as u64,
            MTLResourceOptions::StorageModeShared,
        );
        crate::sampler::checked_buffer(buffer).map_err(|_| LoopError::Memory {
            requested: bytes,
            budget: usize::try_from(self.device.max_buffer_length()).unwrap_or(usize::MAX),
        })
    }
}

/// The device of the first run, compiled once per process. A run on another
/// device index opens and compiles that device for the run alone.
static OPENED: OnceLock<FlowDevice> = OnceLock::new();

fn with_device<R>(
    index: usize,
    f: impl FnOnce(&FlowDevice) -> Result<R, LoopError>,
) -> Result<R, LoopError> {
    if OPENED.get().is_none() {
        // A racing first run may set the cell first; either device is valid.
        let _ = OPENED.set(FlowDevice::open(index)?);
    }
    match OPENED.get() {
        Some(cached) if cached.index == index => f(cached),
        _ => f(&FlowDevice::open(index)?),
    }
}

/// How the passes of one run are split into command buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Dispatch {
    /// One command buffer per pass, the production path.
    PerPass,
    /// Every pass in one command buffer, as the CUDA launch. Test builds
    /// only: the reference for [`Dispatch::PerPass`].
    #[cfg(test)]
    Single,
}

pub(super) fn run(
    problem: &FlowProblem,
    device: usize,
    starts: &[Vec<i8>],
    passes: u32,
    dispatch: Dispatch,
) -> Result<FlowRun, LoopError> {
    with_device(device, |dev| launch(dev, problem, starts, passes, dispatch))
}

#[expect(
    clippy::expect_used,
    reason = "admission checked every start's length, spins, and score range"
)]
fn launch(
    dev: &FlowDevice,
    problem: &FlowProblem,
    starts: &[Vec<i8>],
    passes: u32,
    dispatch: Dispatch,
) -> Result<FlowRun, LoopError> {
    problem.admit(
        starts,
        passes,
        crate::sampler::device_limits(&dev.device).memory_bytes,
    )?;
    let n = problem.task.positions().len();
    let v = problem.task.labels().len();
    let links: Vec<Vec<i8>> = starts
        .iter()
        .map(|s| problem.task.link_spins(s).expect("admitted start"))
        .collect();
    let flat: Vec<i8> = links.iter().flatten().copied().collect();
    let charges: Vec<i32> = links
        .iter()
        .flat_map(|s| {
            problem
                .task
                .check(s)
                .expect("admitted start")
                .charges
                .into_iter()
                .map(i32::from)
        })
        .collect();
    let scores: Vec<i64> = links
        .iter()
        .flat_map(|s| {
            let s = score(&problem.task, s).expect("admitted score");
            [
                i64::try_from(s.gap_squares).expect("admitted gap"),
                i64::try_from(s.objective).expect("admitted objective"),
            ]
        })
        .collect();
    let n_i = i32::try_from(n).map_err(|_| LoopError::Parameter("link count exceeds i32"))?;
    let v_i = i32::try_from(v).map_err(|_| LoopError::Parameter("vertex count exceeds i32"))?;
    let d = &problem.layout;
    let c_i = i32::try_from(d.cycles.len() / 5)
        .map_err(|_| LoopError::Parameter("cycle count exceeds i32"))?;
    let passes = i32::try_from(passes).map_err(|_| LoopError::Parameter("passes exceed i32"))?;
    let t = Instant::now();
    // Metal rejects a zero-length buffer, so an empty array uploads one zero,
    // as CUDA does for the cycles.
    let cycle_data: &[i32] = if d.cycles.is_empty() { &[0] } else { &d.cycles };
    let uploads = [
        dev.upload(&d.ends)?,
        dev.upload(&d.incidence)?,
        dev.upload(&d.labels)?,
        dev.upload(&d.costs)?,
        dev.upload(&d.targets)?,
        dev.upload(cycle_data)?,
    ];
    let spins = dev.upload(&flat)?;
    let charges = dev.upload(&charges)?;
    let scores = dev.upload(&scores)?;
    let scratch = dev.upload(&vec![0_i32; v * 3 * starts.len()])?;
    let status = dev.upload(&vec![0_i32; starts.len()])?;
    let done = dev.upload(&vec![0_i32; starts.len()])?;
    let mut transfer_time = t.elapsed();
    let t = Instant::now();
    let (commands, per_command) = match dispatch {
        Dispatch::PerPass => (passes, 1),
        #[cfg(test)]
        Dispatch::Single => (1, passes),
    };
    let mut pass_times = Vec::new();
    for _ in 0..commands {
        let cmd = dev.queue.new_command_buffer();
        let encoder = cmd.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&dev.pipeline);
        for (index, value) in [n_i, v_i, c_i, per_command].iter().enumerate() {
            encoder.set_bytes(
                index as u64,
                std::mem::size_of::<i32>() as u64,
                std::ptr::from_ref(value).cast(),
            );
        }
        // Buffers 4 through 14 in the argument order of CUDA
        // `quip_flow_loops`, then the stop flags at 15.
        for (index, buffer) in uploads
            .iter()
            .chain([&spins, &charges, &scores, &scratch, &status, &done])
            .enumerate()
        {
            encoder.set_buffer(4 + index as u64, Some(buffer), 0);
        }
        // Each threadgroup owns one replica's slices, as each CUDA block does.
        encoder.dispatch_thread_groups(
            MTLSize::new(starts.len() as u64, 1, 1),
            MTLSize::new(THREADS as u64, 1, 1),
        );
        encoder.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        let state = cmd.status();
        if state != metal::MTLCommandBufferStatus::Completed {
            return Err(LoopError::CommandBuffer(format!("{state:?}")));
        }
        pass_times.push(Duration::from_micros(crate::sampler::gpu_time_us(cmd)));
        // A replica sets `done` when it stops; later passes leave it unchanged.
        if read_slice::<i32>(&done, starts.len())
            .iter()
            .all(|&d| d != 0)
        {
            break;
        }
    }
    let launch_time = t.elapsed();
    let t = Instant::now();
    let spins = read_slice::<i8>(&spins, starts.len() * n);
    let charges = read_slice::<i32>(&charges, starts.len() * v);
    let scores = read_slice::<i64>(&scores, starts.len() * 2);
    let status = read_slice::<i32>(&status, starts.len());
    transfer_time += t.elapsed();
    let t = Instant::now();
    let mut result = FlowRun {
        spins: Vec::with_capacity(starts.len()),
        scores: Vec::with_capacity(starts.len()),
        energies: Vec::with_capacity(starts.len()),
        launch_time,
        pass_times,
        transfer_time,
        validation_time: Duration::ZERO,
    };
    for (k, start) in links.iter().enumerate() {
        let (state, score, energy) = problem.validate(
            k,
            start,
            &spins[k * n..(k + 1) * n],
            &charges[k * v..(k + 1) * v],
            &scores[k * 2..k * 2 + 2],
            status[k],
        )?;
        result.spins.push(state);
        result.scores.push(score);
        result.energies.push(energy);
    }
    result.validation_time = t.elapsed();
    Ok(result)
}

fn read_slice<T: Copy>(buffer: &metal::Buffer, len: usize) -> Vec<T> {
    // SAFETY: the buffer is shared storage of at least `len` initialized
    // elements of `T`, and the command buffer that wrote it has completed.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<T>(), len) }.to_vec()
}
