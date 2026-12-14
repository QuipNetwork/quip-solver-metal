// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! `quip-metal-bench run`: Metal timing over a sweep grid.
//!
//! A port of the `run` action of CUDA's `bench` subcommand. Each grid cell
//! runs `--nonces` copies of one model at once through [`sample_load_tuned`]
//! `warmup + repeats` times, by default the device's stream width, and
//! writes one JSON line per measured repeat to
//! `<out>/<backend>_n<nodes>_s<sweeps>.jsonl`. The lines use CUDA's bench
//! record schema, so one reader takes the output of both backends. The device
//! `launch` part is the time the GPU ran any command buffer of the load, from
//! the `GPUStartTime` and `GPUEndTime` timestamps.

use crate::capacity::MsaLane;
use crate::metal_device::MetalDevice;
use crate::sampler::{kernel_max_reads, sample_load_tuned, Kernel, Tuning};
use crate::torus::{TorusSampler, TorusStorage, TORUS_ADAPT};
use crate::{IsingGraph, SampleParams};
use clap::{Args, Subcommand, ValueEnum};
use quip_solver_core::ising_generators::rng::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;
use thiserror::Error;

/// `bench` actions. CUDA's `fold` action parses Nsight output and has no
/// Metal counterpart.
#[derive(Subcommand, Debug, Clone)]
pub enum BenchAction {
    /// Run the timed bench grid and write one JSONL file per sweep count.
    Run(RunArgs),
}

/// Kernel a bench run drives.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchKernel {
    /// Metropolis simulated annealing.
    Sa,
    /// Multi-spin coded annealing.
    Msa,
    /// Heat-bath Gibbs.
    Gibbs,
    /// Continuous-angle Collective Switched Motion (Torus).
    Torus,
}

impl BenchKernel {
    const fn kernel(self) -> Option<Kernel> {
        match self {
            Self::Sa => Some(Kernel::Sa),
            Self::Msa => Some(Kernel::Msa),
            Self::Gibbs => Some(Kernel::Gibbs),
            Self::Torus => None,
        }
    }

    const fn backend(self) -> &'static str {
        match self {
            Self::Sa => "metal-sa",
            Self::Msa => "metal-msa",
            Self::Gibbs => "metal-gibbs",
            Self::Torus => "metal-torus",
        }
    }
}

/// MSA path selected for an isolated benchmark.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsaPath {
    /// Plan normally, using the default lane for weighted jobs.
    Auto,
    /// Force sparse CSR storage (`Threadgroup` or `Spill`).
    Sparse,
    /// Force the weighted integer lane, including for unit models.
    WeightedI32,
    /// Force the weighted floating-point lane, including for unit models.
    WeightedF32,
    /// Force real coefficients and floating-point lane arithmetic.
    F32,
    /// Force dense-matrix storage.
    Dense,
}

impl MsaPath {
    const fn cli_name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Sparse => "sparse",
            Self::WeightedI32 => "weighted-i32",
            Self::WeightedF32 => "weighted-f32",
            Self::F32 => "f32",
            Self::Dense => "dense",
        }
    }

    fn tuning(self, shared_spins_cap: Option<usize>) -> Tuning {
        let mut tuning = Tuning {
            shared_spins_cap,
            ..Tuning::default()
        };
        match self {
            Self::Auto => {}
            Self::Sparse => tuning.force_sparse = true,
            Self::WeightedI32 => {
                tuning.msa_weighted_lane = Some(MsaLane::I32);
                tuning.force_sparse = true;
            }
            Self::WeightedF32 => {
                tuning.msa_weighted_lane = Some(MsaLane::F32);
                tuning.force_sparse = true;
            }
            Self::F32 => tuning.msa_float_lane = true,
            Self::Dense => tuning.force_dense = true,
        }
        tuning
    }

    /// Refuse an incompatible forced `--msa-path` with cheap linear checks
    /// before opening output or running the GPU. Forced dense pair scanning
    /// runs later inside device preflight after sweep and memory admission.
    fn check_compatible(self, graph: &IsingGraph) -> Result<(), BenchError> {
        match self {
            Self::Auto | Self::Sparse | Self::F32 | Self::Dense => Ok(()),
            Self::WeightedI32 | Self::WeightedF32 => {
                let name = self.cli_name();
                let rep = crate::sampler::kernel_representation(graph, Kernel::Msa)
                    .map_err(BenchError::Args)?;
                if rep == crate::representation::Representation::Float32 {
                    return Err(BenchError::Args(format!(
                        "--msa-path {name} requires exact milli or unit coefficients; \
                         this model uses Float32"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Confirm the resolved pipeline matches a forced `--msa-path`.
    fn matches_resolved(self, storage: crate::capacity::Storage, pipeline: &str) -> bool {
        if pipeline.is_empty() {
            return false;
        }
        match self {
            Self::Auto => true,
            Self::Sparse => storage != crate::capacity::Storage::Dense,
            Self::WeightedI32 => {
                storage != crate::capacity::Storage::Dense
                    && pipeline.starts_with("msa_weighted")
                    && !pipeline.ends_with("_f32")
            }
            Self::WeightedF32 => {
                storage != crate::capacity::Storage::Dense
                    && pipeline.starts_with("msa_weighted")
                    && pipeline.ends_with("_f32")
            }
            Self::F32 => matches!(
                pipeline,
                "msa_float" | "msa_float_spill" | "msa_matrix_float"
            ),
            Self::Dense => storage == crate::capacity::Storage::Dense,
        }
    }
}

/// Coefficient tier of a redrawn benchmark graph.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchPrecision {
    /// Preserve the original graph.
    Binary,
    /// Integer fields in -127..=127 and nonzero coupling magnitudes up to 127.
    Int8,
    /// Integer fields in -1000..=1000 and nonzero coupling magnitudes up to 1000.
    Int32,
    /// Normal real fields and coupling magnitudes, with original coupling signs.
    Float,
}

/// Arguments for `bench run`.
#[derive(Args, Debug, Clone)]
pub struct RunArgs {
    /// Kernel to bench.
    #[arg(long, value_enum, default_value = "msa")]
    pub kernel: BenchKernel,
    /// Metal device index.
    #[arg(long, default_value_t = 0)]
    pub device: usize,
    /// MSA path (default: auto). Accepted only by the MSA kernel.
    #[arg(long, value_enum)]
    pub msa_path: Option<MsaPath>,
    /// Coefficient tier (default: binary). Redraws fields and couplings at the selected precision.
    #[arg(long, value_enum)]
    pub precision: Option<BenchPrecision>,
    /// Real-valued `.qmodel` file to bench instead of the synthetic graph.
    #[arg(long, conflicts_with_all = ["degree", "precision"])]
    pub model: Option<PathBuf>,
    /// Reads per model: 1..=1024 for msa, 1..=256 for sa, gibbs, and torus.
    #[arg(long, default_value_t = 8)]
    pub reads: u64,
    /// `num_sweeps` to bench at; repeat the flag for a multi-point grid.
    /// Defaults to a single 1024-sweep point.
    #[arg(long = "sweeps")]
    pub sweeps: Vec<u64>,
    /// Sweeps per beta rung.
    #[arg(long, default_value_t = 4)]
    pub sweeps_per_beta: u64,
    /// Node count of the synthetic circulant graph (zero fields and unit couplings by default).
    #[arg(long, default_value_t = 64)]
    pub nodes: u64,
    /// Neighbours per node of the synthetic circulant graph (even, at least 2, below --nodes).
    /// Node i links to i+1 ..= i+degree/2 (mod n). The default 2 is a ring.
    #[arg(long, default_value_t = 2)]
    pub degree: u64,
    /// msa only: hold at most this many spin words in threadgroup memory.
    #[arg(long)]
    pub msa_shared_spins: Option<usize>,
    /// Models annealed at once, one per nonce, at most the device's stream
    /// width. The default is the stream width: a full device, the load a
    /// miner runs. One model measures latency, and it ranks kernel variants
    /// differently from a full device.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub nonces: Option<u64>,
    /// Measured repeats per grid cell.
    #[arg(long, default_value_t = 5)]
    pub repeats: u64,
    /// Warm-up runs per grid cell, discarded before measurement.
    #[arg(long, default_value_t = 1)]
    pub warmup: u64,
    /// Output directory; one `<backend>_n<N>_s<sweeps>.jsonl` file per cell.
    #[arg(long)]
    pub out: PathBuf,
    /// Metadata passthrough for the record's `nonce`. A 64-hex value also
    /// seeds `--precision`.
    #[arg(long)]
    pub nonce: Option<String>,
    /// Metadata passthrough for the record's `topology_hash`.
    #[arg(long = "topology-hash")]
    pub topology_hash: Option<String>,
}

/// Errors from a bench run.
#[derive(Debug, Error)]
pub enum BenchError {
    /// Device open or sampling failure.
    #[error("bench device: {0}")]
    Device(String),
    /// Output file, directory, or model file failure.
    #[error("bench io: {0}")]
    Io(String),
    /// A `bench run` argument outside what the kernel can execute.
    #[error("bench args: {0}")]
    Args(String),
}

/// Whether a part ran on the host or the device.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// Host work.
    Host,
    /// Device work.
    Device,
}

/// How a part or metric was measured.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Source {
    /// A setting of the run, as CUDA records its host spans and settings.
    Tracing,
    /// Derived from a count and another measurement.
    CounterDerived,
    /// Device timestamps around the work, CUDA's `cuda-event`. On Metal these
    /// are the command buffers' `GPUStartTime` and `GPUEndTime`, which time
    /// the GPU work as CUDA events do, so records share the one source value
    /// CUDA's reader accepts for device time.
    #[serde(rename = "cuda-event")]
    DeviceTimestamp,
}

/// One timed part of a bench record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    /// Part name.
    pub part: String,
    /// Host or device.
    pub scope: Scope,
    /// Total time over `count` calls, nanoseconds.
    pub total_ns: u64,
    /// Calls the total covers.
    pub count: u64,
    /// `total_ns / count`.
    pub per_call_ns: f64,
    /// How the part was measured.
    pub source: Source,
}

impl Part {
    fn new(part: &str, scope: Scope, total_ns: u64, count: u64, source: Source) -> Self {
        #[expect(
            clippy::cast_precision_loss,
            reason = "ns totals stay far below 2^53 for one bench run"
        )]
        let per_call_ns = total_ns as f64 / count.max(1) as f64;
        Self {
            part: part.to_owned(),
            scope,
            total_ns,
            count,
            per_call_ns,
            source,
        }
    }
}

/// One named value of a bench record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metric {
    /// Metric name.
    pub name: String,
    /// Value.
    pub value: f64,
    /// Unit of `value`.
    pub unit: String,
    /// How the value was measured.
    pub source: Source,
}

impl Metric {
    fn new(name: &str, value: f64, unit: &str, source: Source) -> Self {
        Self {
            name: name.to_owned(),
            value,
            unit: unit.to_owned(),
            source,
        }
    }
}

/// One measured repeat of one grid cell (CUDA's `BenchRecord`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchRecord {
    /// Backend name, such as `metal-msa`.
    pub backend: String,
    /// Device name.
    pub device: String,
    /// Metadata passthrough.
    pub nonce: String,
    /// Metadata passthrough.
    pub topology_hash: String,
    /// Reads requested.
    pub reads: u64,
    /// `num_sweeps` requested.
    pub sweeps: u64,
    /// Sweeps per beta rung.
    pub sweeps_per_beta: u64,
    /// Node count.
    pub nodes: u64,
    /// Edge count.
    pub edges: u64,
    /// Wall time of the whole sample call, nanoseconds.
    pub model_total_ns: u64,
    /// Timed parts.
    pub parts: Vec<Part>,
    /// Named values.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<Metric>,
    /// `model_total_ns` less the host parts.
    pub residual_ns: u64,
}

impl BenchRecord {
    fn finalize(&mut self) {
        let host_sum: u64 = self
            .parts
            .iter()
            .filter(|p| p.scope == Scope::Host)
            .map(|p| p.total_ns)
            .sum();
        self.residual_ns = self.model_total_ns.saturating_sub(host_sum);
    }
}

/// One point in the bench config grid.
pub struct CellConfig {
    /// Reads per model.
    pub reads: u64,
    /// `num_sweeps` requested.
    pub num_sweeps: u64,
    /// Sweeps per beta rung, as used (at least 1).
    pub sweeps_per_beta: u64,
    /// Rungs of the beta schedule; `S_total = num_betas * sweeps_per_beta`.
    pub num_betas: u64,
    /// Node count `N`.
    pub nodes: u64,
    /// Edge count `E`.
    pub edges: u64,
}

/// One graph to bench, with the record metadata it carries.
struct BenchModel {
    graph: IsingGraph,
    /// Constant energy term from a model file, zero for generated graphs.
    offset: f64,
    nonce: String,
    topology_hash: String,
}

/// A synthetic circulant Ising problem (`h=0`, `j=1`): node i links to
/// i+1 ..= i+degree/2 (mod n). Degree 2 is a ring.
fn circulant_graph(n: usize, degree: usize) -> IsingGraph {
    let half = degree / 2;
    let edges: Vec<_> = (0..n)
        .flat_map(|i| (1..=half).map(move |d| (i, (i + d) % n)))
        .collect();
    IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges)
}

/// Refuse a synthetic `degree` the circulant cannot build on `nodes` nodes:
/// it must be even, at least 2, and below `nodes`.
fn check_degree(degree: u64, nodes: u64) -> Result<(), BenchError> {
    if degree < 2 || !degree.is_multiple_of(2) {
        return Err(BenchError::Args(format!(
            "--degree {degree} must be even and at least 2"
        )));
    }
    if degree >= nodes {
        return Err(BenchError::Args(format!(
            "--degree {degree} must be below --nodes {nodes}"
        )));
    }
    Ok(())
}

/// Refuse a `--reads` outside what one job of `kernel` gets. Zero reads is
/// refused too: a bench of no reads measures nothing.
fn check_reads(kernel: Kernel, reads: u64) -> Result<(), BenchError> {
    let max_reads = kernel_max_reads(kernel);
    if usize::try_from(reads).is_ok_and(|reads| (1..=max_reads).contains(&reads)) {
        return Ok(());
    }
    Err(BenchError::Args(format!(
        "--reads {reads} is outside 1..={max_reads} for the {kernel:?} kernel"
    )))
}

/// Decode a 64-hex nonce as a `ChaCha8` seed, or the all-zero seed for any
/// other string.
fn nonce_seed(nonce: &str) -> [u8; 32] {
    let bytes: Option<Vec<u8>> = nonce
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[high, low]| {
            let high = char::from(high).to_digit(16)?;
            let low = char::from(low).to_digit(16)?;
            u8::try_from(high * 16 + low).ok()
        })
        .collect();
    bytes
        .filter(|_| nonce.len() == 64)
        .and_then(|bytes| bytes.try_into().ok())
        .unwrap_or([0; 32])
}

/// Redraw the fields and couplings at `precision`, seeded from the model's
/// nonce. Fields are drawn before couplings, as CUDA draws them, so both
/// backends bench the same graph.
fn reweight_model(model: &mut BenchModel, precision: BenchPrecision) {
    let mut rng = ChaCha8Rng::from_seed(nonce_seed(&model.nonce));
    let weights = match precision {
        BenchPrecision::Binary => return,
        BenchPrecision::Int8 => 127,
        BenchPrecision::Int32 => 1000,
        BenchPrecision::Float => {
            // Box-Muller uses open-interval uniforms, so ln never sees zero.
            let mut normal = || {
                let u = (f64::from(rng.next_u32()) + 0.5) / 4_294_967_296.0;
                let v = (f64::from(rng.next_u32()) + 0.5) / 4_294_967_296.0;
                (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
            };
            for h in &mut model.graph.h {
                *h = normal();
            }
            for j in &mut model.graph.j {
                *j = if *j == 0.0 {
                    0.0
                } else {
                    j.signum() * normal().abs()
                };
            }
            return;
        }
    };
    for h in &mut model.graph.h {
        *h = f64::from(rng.next_u32() % (2 * weights + 1)) - f64::from(weights);
    }
    for j in &mut model.graph.j {
        let magnitude = f64::from(rng.next_u32() % weights + 1);
        *j = if *j == 0.0 {
            0.0
        } else {
            j.signum() * magnitude
        };
    }
}

/// The model file, or the synthetic circulant graph at `--precision`.
fn load_model(args: &RunArgs) -> Result<BenchModel, BenchError> {
    let nonce = args.nonce.clone().unwrap_or_else(|| "0x0".to_owned());
    let topology_hash = args
        .topology_hash
        .clone()
        .unwrap_or_else(|| "0x0".to_owned());
    if let Some(path) = &args.model {
        let model =
            crate::model_file::read_model(path).map_err(|e| BenchError::Io(e.to_string()))?;
        return Ok(BenchModel {
            graph: model.graph,
            offset: model.offset,
            nonce,
            topology_hash,
        });
    }
    check_degree(args.degree, args.nodes)?;
    let nodes = usize::try_from(args.nodes)
        .map_err(|_| BenchError::Args(format!("--nodes {} is too large", args.nodes)))?;
    let degree = usize::try_from(args.degree).unwrap_or(usize::MAX);
    let mut model = BenchModel {
        graph: circulant_graph(nodes, degree),
        offset: 0.0,
        nonce,
        topology_hash,
    };
    reweight_model(&mut model, args.precision.unwrap_or(BenchPrecision::Binary));
    Ok(model)
}

/// Fold one measured repeat into a record. The GPU time seeds both the
/// device `launch` part (one per command buffer of the load) and the device
/// `sweep` part (`count = S_total`).
fn assemble_record(
    backend: &str,
    device: &str,
    model: &BenchModel,
    cfg: &CellConfig,
    gpu_ns: u64,
    command_buffers: u64,
    model_total_ns: u64,
) -> BenchRecord {
    let s_total = (cfg.num_betas * cfg.sweeps_per_beta).max(1);
    let mut record = BenchRecord {
        backend: backend.to_owned(),
        device: device.to_owned(),
        nonce: model.nonce.clone(),
        topology_hash: model.topology_hash.clone(),
        reads: cfg.reads,
        sweeps: cfg.num_sweeps,
        sweeps_per_beta: cfg.sweeps_per_beta,
        nodes: cfg.nodes,
        edges: cfg.edges,
        model_total_ns,
        parts: vec![
            Part::new(
                "launch",
                Scope::Device,
                gpu_ns,
                command_buffers.max(1),
                Source::DeviceTimestamp,
            ),
            Part::new(
                "sweep",
                Scope::Device,
                gpu_ns,
                s_total,
                Source::CounterDerived,
            ),
        ],
        metrics: vec![],
        residual_ns: 0,
    };
    record.finalize();
    record
}

/// `bench` entry point. Returns the JSONL files written, one per sweep count.
///
/// # Errors
///
/// [`BenchError::Args`] for an argument the kernel cannot run,
/// [`BenchError::Device`] if the device fails to open or a sample fails, and
/// [`BenchError::Io`] for a model file or output failure.
pub fn run_bench(action: &BenchAction) -> Result<Vec<PathBuf>, BenchError> {
    match action {
        BenchAction::Run(args) => run_run(args),
    }
}

fn run_run(args: &RunArgs) -> Result<Vec<PathBuf>, BenchError> {
    if args.kernel != BenchKernel::Msa
        && (args.msa_path.is_some() || args.msa_shared_spins.is_some())
    {
        return Err(BenchError::Args(
            "--msa-path and --msa-shared-spins require the msa kernel".into(),
        ));
    }
    if args.repeats == 0 {
        return Err(BenchError::Args("--repeats must be at least 1".into()));
    }
    let total_runs = args
        .warmup
        .checked_add(args.repeats)
        .ok_or_else(|| BenchError::Args("--warmup + --repeats overflows u64".into()))?;
    let sweeps = if args.sweeps.is_empty() {
        vec![1024]
    } else {
        args.sweeps.clone()
    };
    let Some(kernel) = args.kernel.kernel() else {
        return run_torus(args, &sweeps, total_runs);
    };
    check_reads(kernel, args.reads)?;
    let sweeps_per_beta = usize::try_from(args.sweeps_per_beta.max(1)).unwrap_or(1);
    let num_reads = usize::try_from(args.reads).unwrap_or(usize::MAX);
    for &num_sweeps in &sweeps {
        let params = SampleParams {
            num_reads,
            num_sweeps: usize::try_from(num_sweeps).unwrap_or(usize::MAX),
            sweeps_per_beta,
            ..SampleParams::default()
        };
        crate::sampler::schedule_dims(&params).map_err(|e| BenchError::Args(e.to_string()))?;
    }
    let model = load_model(args)?;
    if model.graph.num_nodes() == 0 {
        return Err(BenchError::Args(
            "benchmark model must have at least 1 node".into(),
        ));
    }
    let msa_path = args.msa_path.unwrap_or(MsaPath::Auto);
    if kernel == Kernel::Msa {
        msa_path.check_compatible(&model.graph)?;
    }
    let device = MetalDevice::open(args.device).map_err(|e| BenchError::Device(e.to_string()))?;
    let device_name = device.device.name().to_owned();
    let width = crate::streaming::stream_width(&device, kernel);
    let nonces = args
        .nonces
        .map_or(width, |n| usize::try_from(n).unwrap_or(usize::MAX));
    if nonces > width {
        return Err(BenchError::Args(format!(
            "--nonces {nonces} exceeds the device's stream width of {width}"
        )));
    }
    let tuning = msa_path.tuning(args.msa_shared_spins);
    for &num_sweeps in &sweeps {
        let params = SampleParams {
            num_reads,
            num_sweeps: usize::try_from(num_sweeps).unwrap_or(usize::MAX),
            sweeps_per_beta,
            ..SampleParams::default()
        };
        crate::sampler::preflight_single(&device, &model.graph, &params, kernel, tuning).map_err(
            |e| match e {
                crate::sampler::SampleError::TooLarge(m) => BenchError::Args(m),
                other => BenchError::Device(other.to_string()),
            },
        )?;
    }
    std::fs::create_dir_all(&args.out).map_err(|e| BenchError::Io(e.to_string()))?;
    let load = Load {
        kernel,
        tuning,
        nonces,
        msa_path,
        total_runs,
    };
    sweeps
        .iter()
        .map(|&num_sweeps| run_cell(&device, &device_name, args, load, &model, num_sweeps))
        .collect()
}

/// Run the Torus bench grid, timing one model at a time through [`TorusSampler`].
fn run_torus(args: &RunArgs, sweeps: &[u64], total_runs: u64) -> Result<Vec<PathBuf>, BenchError> {
    let max_reads = TORUS_ADAPT.max_reads as usize;
    if !usize::try_from(args.reads).is_ok_and(|reads| (1..=max_reads).contains(&reads)) {
        return Err(BenchError::Args(format!(
            "--reads {} is outside 1..={max_reads} for the Torus kernel",
            args.reads
        )));
    }
    if let Some(nonces) = args.nonces {
        if nonces == 0 {
            return Err(BenchError::Args(
                "--nonces must be 1 for the Torus kernel".into(),
            ));
        }
        if nonces > 1 {
            return Err(BenchError::Args(format!(
                "--nonces {nonces} exceeds the Torus bench concurrency of 1"
            )));
        }
    }
    for &num_sweeps in sweeps {
        if num_sweeps == 0 || usize::try_from(num_sweeps).is_err() {
            return Err(BenchError::Args(format!(
                "--sweeps {num_sweeps} must be at least 1"
            )));
        }
    }
    let model = load_model(args)?;
    if model.graph.num_nodes() == 0 {
        return Err(BenchError::Args(
            "benchmark model must have at least 1 node".into(),
        ));
    }
    let sampler = TorusSampler::open(args.device).map_err(|e| BenchError::Device(e.0))?;
    let device_name = sampler.device_name().to_owned();
    std::fs::create_dir_all(&args.out).map_err(|e| BenchError::Io(e.to_string()))?;
    sweeps
        .iter()
        .map(|&num_sweeps| {
            run_torus_cell(&sampler, &device_name, args, &model, num_sweeps, total_runs)
        })
        .collect()
}

/// Warm up, then measure `args.repeats` Torus runs of `model` at `num_sweeps`.
fn run_torus_cell(
    sampler: &TorusSampler,
    device_name: &str,
    args: &RunArgs,
    model: &BenchModel,
    num_sweeps: u64,
    total_runs: u64,
) -> Result<PathBuf, BenchError> {
    let graph = &model.graph;
    let params = SampleParams {
        num_reads: usize::try_from(args.reads).unwrap_or(usize::MAX),
        num_sweeps: usize::try_from(num_sweeps).unwrap_or(usize::MAX),
        sweeps_per_beta: 1,
        ..SampleParams::default()
    };
    let cfg = CellConfig {
        reads: args.reads,
        num_sweeps,
        sweeps_per_beta: 1,
        num_betas: num_sweeps.max(1),
        nodes: u64::try_from(graph.num_nodes()).unwrap_or(u64::MAX),
        edges: u64::try_from(graph.edges.len()).unwrap_or(u64::MAX),
    };
    let backend = args.kernel.backend();
    let pipeline = match sampler.storage_for(graph.num_nodes()) {
        TorusStorage::Shared => "torus_anneal_tg",
        TorusStorage::Global => "torus_anneal_global",
    };
    let path = args
        .out
        .join(format!("{backend}_n{}_s{num_sweeps}.jsonl", cfg.nodes));
    let io = |e: std::io::Error| BenchError::Io(e.to_string());
    let prefix = format!(".{backend}_n{}_s{num_sweeps}.", cfg.nodes);
    let mut builder = tempfile::Builder::new();
    builder.prefix(&prefix).suffix(".jsonl.partial");
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    let mut file = builder.tempfile_in(&args.out).map_err(io)?;
    for i in 0..total_runs {
        let start = Instant::now();
        let (reads, timings) = sampler
            .sample_with_chunk_timings(graph, &params, None)
            .map_err(|e| BenchError::Device(e.to_string()))?;
        let model_total_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if i < args.warmup {
            continue;
        }
        let gpu_ms: f64 = timings.anneal_gpu_ms.iter().sum::<f64>() + timings.bisect_gpu_ms;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "gpu_ms is non-negative and bounded far below u64::MAX ns"
        )]
        let gpu_ns = (gpu_ms.max(0.0) * 1_000_000.0).round() as u64;
        let command_buffers = u64::try_from(timings.anneal_gpu_ms.len() + 1).unwrap_or(u64::MAX);
        tracing::info!(
            pipeline,
            num_sweeps,
            nonces = 1usize,
            command_buffers,
            gpu_us = gpu_ns / 1000,
            "bench repeat"
        );
        let mut record = assemble_record(
            backend,
            device_name,
            model,
            &cfg,
            gpu_ns,
            command_buffers,
            model_total_ns,
        );
        #[expect(
            clippy::cast_precision_loss,
            reason = "milli energies and sample counts stay far below 2^53"
        )]
        {
            if let Some(best) = reads.iter().map(|r| r.energy_milli).min() {
                record.metrics.push(Metric::new(
                    "best_energy",
                    best as f64 / 1000.0 + model.offset,
                    "energy",
                    Source::CounterDerived,
                ));
            }
            record.metrics.push(Metric::new(
                "samples",
                reads.len() as f64,
                "count",
                Source::CounterDerived,
            ));
            record.metrics.push(Metric::new(
                "concurrent_models",
                1.0,
                "count",
                Source::Tracing,
            ));
            record
                .metrics
                .push(Metric::new("pipeline", 1.0, pipeline, Source::Tracing));
        }
        let line = serde_json::to_string(&record).map_err(|e| BenchError::Io(e.to_string()))?;
        writeln!(file, "{line}").map_err(io)?;
    }
    file.persist(&path).map_err(|e| io(e.error))?;
    Ok(path)
}

/// How a cell runs its model: the batch kernels' tuning and the copies
/// annealed at once.
#[derive(Clone, Copy)]
struct Load {
    kernel: Kernel,
    tuning: Tuning,
    nonces: usize,
    msa_path: MsaPath,
    total_runs: u64,
}

/// Warm up, then measure `args.repeats` loads of `model` at `num_sweeps`,
/// writing one JSON line per measured repeat.
fn run_cell(
    device: &MetalDevice,
    device_name: &str,
    args: &RunArgs,
    load: Load,
    model: &BenchModel,
    num_sweeps: u64,
) -> Result<PathBuf, BenchError> {
    let graph = &model.graph;
    let params = SampleParams {
        num_reads: usize::try_from(args.reads).unwrap_or(usize::MAX),
        num_sweeps: usize::try_from(num_sweeps).unwrap_or(usize::MAX),
        sweeps_per_beta: usize::try_from(args.sweeps_per_beta.max(1)).unwrap_or(1),
        ..SampleParams::default()
    };
    let num_betas = (params.num_sweeps / params.sweeps_per_beta).max(1);
    let cfg = CellConfig {
        reads: args.reads,
        num_sweeps,
        sweeps_per_beta: u64::try_from(params.sweeps_per_beta).unwrap_or(1),
        num_betas: u64::try_from(num_betas).unwrap_or(u64::MAX),
        nodes: u64::try_from(graph.num_nodes()).unwrap_or(u64::MAX),
        edges: u64::try_from(graph.edges.len()).unwrap_or(u64::MAX),
    };
    let backend = args.kernel.backend();
    let path = args
        .out
        .join(format!("{backend}_n{}_s{num_sweeps}.jsonl", cfg.nodes));
    // Each writer streams its repeats into its own temporary file beside the
    // cell with mode 0666 (subject to the process umask) and publishes it
    // atomically only once every repeat succeeded, so a failed or interrupted
    // run leaves an earlier file of the cell intact, and concurrent runs of
    // one cell never share a file.
    let io = |e: std::io::Error| BenchError::Io(e.to_string());
    let prefix = format!(".{backend}_n{}_s{num_sweeps}.", cfg.nodes);
    let mut builder = tempfile::Builder::new();
    builder.prefix(&prefix).suffix(".jsonl.partial");
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    let mut file = builder.tempfile_in(&args.out).map_err(io)?;
    for i in 0..load.total_runs {
        let start = Instant::now();
        let run = sample_load_tuned(
            device,
            graph,
            &params,
            load.kernel,
            load.tuning,
            load.nonces,
        )
        .map_err(|e| BenchError::Device(e.to_string()))?;
        if run.pipeline.is_empty() {
            return Err(BenchError::Device(
                "benchmark measurement produced no resolved pipeline".into(),
            ));
        }
        if args.kernel == BenchKernel::Msa
            && !load.msa_path.matches_resolved(run.storage, run.pipeline)
        {
            return Err(BenchError::Device(format!(
                "--msa-path {} resolved to incompatible pipeline {} ({:?})",
                load.msa_path.cli_name(),
                run.pipeline,
                run.storage
            )));
        }
        let model_total_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if i < args.warmup {
            continue;
        }
        tracing::info!(
            pipeline = run.pipeline,
            storage = ?run.storage,
            layout = ?run.weighted_layout,
            num_sweeps,
            nonces = load.nonces,
            batch_cap = run.batch_cap,
            in_flight = run.in_flight,
            gpu_us = run.gpu_busy_us,
            "bench repeat"
        );
        let mut record = assemble_record(
            backend,
            device_name,
            model,
            &cfg,
            run.gpu_busy_us.saturating_mul(1000),
            u64::try_from(run.command_buffers).unwrap_or(u64::MAX),
            model_total_ns,
        );
        #[expect(
            clippy::cast_precision_loss,
            reason = "milli energies and sample counts stay far below 2^53"
        )]
        {
            if let Some(best) = run.reads.iter().map(|r| r.energy_milli).min() {
                record.metrics.push(Metric::new(
                    "best_energy",
                    best as f64 / 1000.0 + model.offset,
                    "energy",
                    Source::CounterDerived,
                ));
            }
            record.metrics.push(Metric::new(
                "samples",
                run.reads.len() as f64,
                "count",
                Source::CounterDerived,
            ));
            record.metrics.push(Metric::new(
                "concurrent_models",
                load.nonces as f64,
                "count",
                Source::Tracing,
            ));
            record.metrics.push(Metric::new(
                "batch_cap",
                run.batch_cap as f64,
                "count",
                Source::Tracing,
            ));
            record.metrics.push(Metric::new(
                "in_flight",
                run.in_flight as f64,
                "count",
                Source::Tracing,
            ));
            record
                .metrics
                .push(Metric::new("pipeline", 1.0, run.pipeline, Source::Tracing));
        }
        let line = serde_json::to_string(&record).map_err(|e| BenchError::Io(e.to_string()))?;
        writeln!(file, "{line}").map_err(io)?;
    }
    file.persist(&path).map_err(|e| io(e.error))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::Storage;

    #[test]
    fn msa_path_sparse_forces_sparse_and_matches_non_dense_pipelines() {
        assert_eq!(MsaPath::Sparse.cli_name(), "sparse");
        let tuning = MsaPath::Sparse.tuning(None);
        assert!(tuning.force_sparse);
        assert!(!tuning.force_dense);
        assert!(MsaPath::Sparse.matches_resolved(Storage::Threadgroup, "msa_unit_wide"));
        assert!(MsaPath::Sparse.matches_resolved(Storage::Spill, "msa_weighted_spill_f32"));
        assert!(!MsaPath::Sparse.matches_resolved(Storage::Dense, "msa_matrix_bits_unit"));
        assert!(!MsaPath::Sparse.matches_resolved(Storage::Threadgroup, ""));
    }

    fn torus_test_args() -> RunArgs {
        RunArgs {
            kernel: BenchKernel::Torus,
            device: 0,
            msa_path: None,
            precision: None,
            model: None,
            reads: 32,
            sweeps: vec![100],
            sweeps_per_beta: 1,
            nodes: 64,
            degree: 4,
            msa_shared_spins: None,
            nonces: None,
            repeats: 1,
            warmup: 0,
            out: PathBuf::from("."),
            nonce: None,
            topology_hash: None,
        }
    }

    #[test]
    fn torus_bench_rejects_invalid_args() {
        assert_eq!(BenchKernel::Torus.backend(), "metal-torus");

        let msa_path_err = run_bench(&BenchAction::Run(RunArgs {
            msa_path: Some(MsaPath::Dense),
            ..torus_test_args()
        }))
        .unwrap_err();
        assert!(
            matches!(msa_path_err, BenchError::Args(ref m) if m.contains("--msa-path")),
            "expected --msa-path rejection, got {msa_path_err:?}"
        );

        let shared_spins_err = run_bench(&BenchAction::Run(RunArgs {
            msa_shared_spins: Some(64),
            ..torus_test_args()
        }))
        .unwrap_err();
        assert!(
            matches!(shared_spins_err, BenchError::Args(ref m) if m.contains("--msa-shared-spins")),
            "expected --msa-shared-spins rejection, got {shared_spins_err:?}"
        );

        for reads in [0, 257] {
            let err = run_bench(&BenchAction::Run(RunArgs {
                reads,
                ..torus_test_args()
            }))
            .unwrap_err();
            assert!(
                matches!(err, BenchError::Args(ref m) if m.contains("--reads")),
                "expected --reads {reads} rejection, got {err:?}"
            );
        }

        for nonces in [0, 2] {
            let err = run_bench(&BenchAction::Run(RunArgs {
                nonces: Some(nonces),
                ..torus_test_args()
            }))
            .unwrap_err();
            assert!(
                matches!(err, BenchError::Args(ref m) if m.contains("--nonces")),
                "expected --nonces {nonces} rejection, got {err:?}"
            );
        }
    }
}
