//! Metal device + runtime-compiled SA / Gibbs / multi-spin pipelines for one Apple GPU.
//!
//! One process owns one device (`[metal.N]` → device N / miner id `metal-N`).
//! Kernels are JIT-compiled from `.metal` source via
//! `new_library_with_source` (analogous to NVRTC in the CUDA crate), each on
//! first use. A per-device binary archive on disk keeps the driver's compiled
//! pipelines between processes (`crate::pipeline_cache`).
//!
//! # Send / Sync
//!
//! The `metal` crate's owned wrapper types (`Device`, `CommandQueue`,
//! `ComputePipelineState`, `Buffer`, ...) are declared `Send + Sync`. This
//! crate compiles pipelines lazily behind `OnceLock`, guards its disk binary
//! archive and topology/buffer caches with `Mutex`es, and keeps device command
//! submission serial per sampler stream or resident runner (using separate
//! command queues for the fallback lane and watchdog recovery).

use crate::pipeline_cache::{self, PipelineCache};
use metal::{CompileOptions, ComputePipelineState, Device, MTLResourceOptions};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use thiserror::Error;

const SA_SRC: &str = include_str!("../kernels/sa.metal");
const GIBBS_SRC: &str = include_str!("../kernels/gibbs.metal");

/// Prepended to a kernel source to build its wide variant.
const WIDE_DEFINE: &str = "#define QUIP_WIDE 1\n";

/// Prepended to a kernel source to build its Float32 variant.
const FLOAT_DEFINE: &str = "#define QUIP_FLOAT 1\n";

/// Prepended to a wide variant for `int8_t` coefficient storage in scale units.
const WIDE_I8_DEFINE: &str = "#define QUIP_WIDE_I8 1\n";

/// Prepended to a weighted multi-spin variant whose rows may pass one chunk.
const MSA_DENSE_DEFINE: &str = "#define QUIP_MSA_DENSE 1\n";

/// Prepended to a weighted multi-spin variant whose spin words spill past
/// threadgroup memory.
const MSA_SPILL_DEFINE: &str = "#define QUIP_MSA_SPILL 1\n";

/// Prepended to an SA variant that keeps each read's spins and
/// `delta_energy` in device memory instead of the thread-private frame.
const SA_GLOBAL_DEFINE: &str = "#define QUIP_SA_GLOBAL 1\n";

fn global_state(source: &str) -> String {
    format!("{SA_GLOBAL_DEFINE}{source}")
}

/// Prepended to a chromatic Gibbs variant that keeps the spins past its
/// threadgroup prefix in each read's slice of the persistent buffer.
const GIBBS_SPILL_DEFINE: &str = "#define QUIP_GIBBS_SPILL 1\n";

fn gibbs_spill(source: &str) -> String {
    format!("{GIBBS_SPILL_DEFINE}{source}")
}

fn msa_dense(source: &str) -> String {
    format!("{MSA_DENSE_DEFINE}{source}")
}

/// The weighted spill build walks rows of any length, as the dense build does.
fn msa_spill(source: &str) -> String {
    format!("{MSA_SPILL_DEFINE}{MSA_DENSE_DEFINE}{source}")
}

/// The unit spill build keeps the one-chunk row code and spills spin words.
fn msa_spill_only(source: &str) -> String {
    format!("{MSA_SPILL_DEFINE}{source}")
}

fn float_spill(source: &str) -> String {
    format!("{MSA_SPILL_DEFINE}{FLOAT_DEFINE}{source}")
}

fn wide_i8(source: &str) -> String {
    format!("{WIDE_DEFINE}{WIDE_I8_DEFINE}{source}")
}

fn wide(source: &str) -> String {
    format!("{WIDE_DEFINE}{source}")
}

fn float(source: &str) -> String {
    format!("{FLOAT_DEFINE}{source}")
}

/// Prepended to an integer weighted multi-spin variant that accepts with a
/// 23-bit uniform and `exp` instead of the fixed-point table.
const MSA_LANE_F32_DEFINE: &str = "#define QUIP_MSA_LANE_F32 1\n";

fn msa_lane_f32(source: &str) -> String {
    format!("{MSA_LANE_F32_DEFINE}{source}")
}

/// The dense-matrix SA kernel, appended to [`SA_SRC`] for its typedefs, RNG,
/// and spin helpers; see `kernels/sa_dense.metal`.
const SA_DENSE_SRC: &str = include_str!("../kernels/sa_dense.metal");

/// The dense-matrix SA kernel source after the `defines` of its variant. The
/// kernel keeps each read's state in the persistent buffers, so every
/// variant is a global build.
fn sa_matrix(defines: &str) -> String {
    format!("{SA_GLOBAL_DEFINE}{defines}{SA_SRC}\n{SA_DENSE_SRC}")
}

/// The dense-matrix Gibbs kernel, appended to [`GIBBS_SRC`] for its typedefs,
/// RNG, and heat-bath helper; see `kernels/gibbs_dense.metal`.
const GIBBS_DENSE_SRC: &str = include_str!("../kernels/gibbs_dense.metal");

/// The dense-matrix Gibbs kernel source after the `defines` of its variant.
fn gibbs_matrix(defines: &str) -> String {
    format!("{defines}{GIBBS_SRC}\n{GIBBS_DENSE_SRC}")
}

/// Multi-spin coded SA, see `kernels/msa.metal`.
const MSA_SRC: &str = include_str!("../kernels/msa.metal");

/// The dense-matrix multi-spin kernel, appended to [`MSA_SRC`] for its RNG,
/// spin stores, and coefficient types; see `kernels/msa_dense.metal`.
const MSA_DENSE_SRC: &str = include_str!("../kernels/msa_dense.metal");

/// Prepended to the dense-matrix multi-spin variant whose matrix holds two bit
/// planes per 32 columns (a unit model, accepting with a per-lane geometric
/// threshold capped at the node's bond count).
const MSA_MATRIX_BITS_DEFINE: &str = "#define QUIP_MSA_MATRIX_BITS 1\n";

/// The dense-matrix kernel source after the `defines` of its variant.
fn msa_matrix(defines: &str) -> String {
    format!("{defines}{MSA_SRC}\n{MSA_DENSE_SRC}")
}

/// The constrained chain kernel of the flow-loop family.
const FLOW_LOOPS_SRC: &str = include_str!("../kernels/flow_loops.metal");

/// The dipolar family kernel.
const DIPOLAR_SRC: &str = include_str!("../kernels/dipolar.metal");

/// The Otsuka cluster anneal kernel.
const CLUSTER_SRC: &str = include_str!("../kernels/cluster.metal");

/// Every compute pipeline a [`MetalDevice`] builds, one per kernel build.
/// [`MetalDevice::pipeline`] compiles each on first use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PipelineId {
    Sa,
    SaWide,
    /// `Sa` for Float32 models: `float` coefficients and delta.
    SaFloat,
    /// `SaWide` with `int8_t` coefficients in scale units.
    SaWideI8,
    /// `Sa` with each read's spins and `delta_energy` in device memory (the
    /// `QUIP_SA_GLOBAL` build), for a model past the thread-private frame of
    /// `sampler::SA_MAX_NODES` nodes.
    SaGlobal,
    /// `SaWide` on the global build.
    SaWideGlobal,
    /// `SaFloat` on the global build.
    SaFloatGlobal,
    /// `SaWideI8` on the global build.
    SaWideI8Global,
    Gibbs,
    GibbsWide,
    /// `Gibbs` for Float32 models: `float` coefficients and heat-bath.
    GibbsFloat,
    /// `GibbsWide` with `int8_t` coefficients in scale units.
    GibbsWideI8,
    /// Chromatic (node-parallel) Gibbs: one threadgroup per sample, threads
    /// split the nodes of each color, `threadgroup`-shared state. Same buffer
    /// layout as `Gibbs`, different dispatch geometry.
    GibbsParallel,
    GibbsParallelWide,
    /// `GibbsParallel` for Float32 models.
    GibbsParallelFloat,
    /// `GibbsParallelWide` with `int8_t` coefficients in scale units.
    GibbsParallelWideI8,
    /// `GibbsParallel` on the spill build (`QUIP_GIBBS_SPILL`), for a model
    /// past the threadgroup array of `sampler::GIBBS_MAX_NODES` spins.
    GibbsParallelSpill,
    /// `GibbsParallelWide` on the spill build.
    GibbsParallelWideSpill,
    /// `GibbsParallelFloat` on the spill build.
    GibbsParallelFloatSpill,
    /// `GibbsParallelWideI8` on the spill build.
    GibbsParallelWideI8Spill,
    /// Multi-spin coded SA: one threadgroup per (problem, 32-replica word),
    /// threads split each colour class, spin words in `threadgroup` memory.
    /// Same buffer layout as `GibbsParallel` with `words` at slot 19.
    Msa,
    /// `Msa` for weighted models: `int` coefficients in scale units (the
    /// milli value divided by the batch's common divisor s) and host-built
    /// fixed-point Metropolis acceptance table at slot 25.
    MsaWeighted,
    /// `MsaWeighted` with float acceptance on the integer field sums
    /// (`QUIP_MSA_LANE_F32`). No acceptance table.
    MsaWeightedF32,
    /// `MsaWeighted` for Float32 models: `float` coefficients and a
    /// per-lane `float` Metropolis test, no acceptance table.
    MsaFloat,
    /// `MsaWeighted` with `int8_t` coefficients in scale units.
    MsaWeightedI8,
    /// `MsaWeightedI8` with float acceptance (`QUIP_MSA_LANE_F32`).
    MsaWeightedI8F32,
    /// `MsaWeighted` for a model with a row past one chunk of
    /// `sampler::MSA_UNIT_MAX_DEG` neighbours (the `QUIP_MSA_DENSE` build).
    MsaWeightedDense,
    /// `MsaWeightedDense` with float acceptance (`QUIP_MSA_LANE_F32`).
    MsaWeightedDenseF32,
    /// `MsaWeightedDense` with `int8_t` coefficients in scale units.
    MsaWeightedI8Dense,
    /// `MsaWeightedI8Dense` with float acceptance (`QUIP_MSA_LANE_F32`).
    MsaWeightedI8DenseF32,
    /// `MsaWeightedDense` for a model of more nodes than threadgroup memory
    /// holds (the `QUIP_MSA_SPILL` build): words past `shared_spins` live in
    /// device memory.
    MsaWeightedSpill,
    /// `MsaWeightedSpill` with float acceptance (`QUIP_MSA_LANE_F32`).
    MsaWeightedSpillF32,
    /// `MsaWeightedSpill` with `int8_t` coefficients in scale units.
    MsaWeightedI8Spill,
    /// `MsaWeightedI8Spill` with float acceptance (`QUIP_MSA_LANE_F32`).
    MsaWeightedI8SpillF32,
    /// `MsaFloat` with spin words past `shared_spins` in device memory.
    MsaFloatSpill,
    /// `Msa` for a unit model with a row past one chunk of
    /// `sampler::MSA_UNIT_MAX_DEG` neighbours (the `QUIP_MSA_DENSE` build).
    /// Couplings stay `int8_t` signs. Each lane draws its own acceptance.
    MsaUnitDense,
    /// `Msa` for a unit model of more nodes than threadgroup memory holds
    /// (the `QUIP_MSA_SPILL` build). Rows stay within one chunk.
    MsaUnitSpill,
    /// `Msa` for a unit model that is both past one chunk and past
    /// threadgroup memory.
    MsaUnitDenseSpill,
    /// Dense-matrix multi-spin (`kernels/msa_dense.metal`) for a unit model:
    /// a bit matrix and a per-lane geometric threshold capped at the node's
    /// bond count.
    MsaMatrixBitsUnit,
    /// Dense-matrix multi-spin with an `int8_t` matrix in scale units.
    MsaMatrixI8,
    /// Dense-matrix multi-spin with an `int` matrix in scale units.
    MsaMatrixInt,
    /// Dense-matrix multi-spin with a `float` matrix and the float lane's
    /// acceptance.
    MsaMatrixFloat,
    /// Dense-matrix SA (`kernels/sa_dense.metal`) with an `int8_t` matrix and
    /// `int8_t` deltas. A unit model runs here too.
    SaMatrixI8,
    /// Dense-matrix SA with an `int8_t` matrix and `int` deltas in scale
    /// units.
    SaMatrixWideI8,
    /// Dense-matrix SA with an `int` matrix in scale units.
    SaMatrixInt,
    /// Dense-matrix SA with a `float` matrix.
    SaMatrixFloat,
    /// Dense-matrix Gibbs (`kernels/gibbs_dense.metal`) with an `int8_t`
    /// matrix of whole units. A unit model runs here too.
    GibbsMatrixI8,
    /// Dense-matrix Gibbs with an `int8_t` matrix in scale units and the
    /// wide build's integer field.
    GibbsMatrixWideI8,
    /// Dense-matrix Gibbs with an `int` matrix in scale units.
    GibbsMatrixInt,
    /// Dense-matrix Gibbs with a `float` matrix.
    GibbsMatrixFloat,
    /// Multi-spin slot-table dispatch with per-slot state and schedules.
    MsaSlots,
    /// Nonce-parallel screen: eight models of four reads per word.
    MsaScreen,
    /// Lease draw of 32 models per threadgroup into bit-sliced edge signs.
    MsaFrustrationDraw,
    /// Frustrated-cycle counts of each drawn 32-model group.
    MsaFrustrationCount,
    /// The flow-loop family's constrained chain kernel.
    FlowLoops,
    /// The dipolar family kernel, fast math off.
    Dipolar,
    /// The Otsuka cluster anneal, fast math off.
    Cluster,
}

/// The source, entry point, and fast-math setting of one pipeline.
struct Build {
    source: String,
    entry: &'static str,
    /// Fast math off, for a kernel whose `exp` and `pow` must round as a host
    /// reference does.
    precise: bool,
}

impl PipelineId {
    /// Every pipeline, in discriminant order.
    pub(crate) const ALL: [Self; 57] = [
        Self::Sa,
        Self::SaWide,
        Self::SaFloat,
        Self::SaWideI8,
        Self::SaGlobal,
        Self::SaWideGlobal,
        Self::SaFloatGlobal,
        Self::SaWideI8Global,
        Self::Gibbs,
        Self::GibbsWide,
        Self::GibbsFloat,
        Self::GibbsWideI8,
        Self::GibbsParallel,
        Self::GibbsParallelWide,
        Self::GibbsParallelFloat,
        Self::GibbsParallelWideI8,
        Self::GibbsParallelSpill,
        Self::GibbsParallelWideSpill,
        Self::GibbsParallelFloatSpill,
        Self::GibbsParallelWideI8Spill,
        Self::Msa,
        Self::MsaWeighted,
        Self::MsaWeightedF32,
        Self::MsaFloat,
        Self::MsaWeightedI8,
        Self::MsaWeightedI8F32,
        Self::MsaWeightedDense,
        Self::MsaWeightedDenseF32,
        Self::MsaWeightedI8Dense,
        Self::MsaWeightedI8DenseF32,
        Self::MsaWeightedSpill,
        Self::MsaWeightedSpillF32,
        Self::MsaWeightedI8Spill,
        Self::MsaWeightedI8SpillF32,
        Self::MsaFloatSpill,
        Self::MsaUnitDense,
        Self::MsaUnitSpill,
        Self::MsaUnitDenseSpill,
        Self::MsaMatrixBitsUnit,
        Self::MsaMatrixI8,
        Self::MsaMatrixInt,
        Self::MsaMatrixFloat,
        Self::SaMatrixI8,
        Self::SaMatrixWideI8,
        Self::SaMatrixInt,
        Self::SaMatrixFloat,
        Self::GibbsMatrixI8,
        Self::GibbsMatrixWideI8,
        Self::GibbsMatrixInt,
        Self::GibbsMatrixFloat,
        Self::MsaSlots,
        Self::MsaScreen,
        Self::MsaFrustrationDraw,
        Self::MsaFrustrationCount,
        Self::FlowLoops,
        Self::Dipolar,
        Self::Cluster,
    ];

    /// Number of pipelines.
    pub(crate) const COUNT: usize = Self::ALL.len();

    /// The pipeline's name in logs and errors.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Sa => "sa",
            Self::SaWide => "sa_wide",
            Self::SaFloat => "sa_float",
            Self::SaWideI8 => "sa_wide_i8",
            Self::SaGlobal => "sa_global",
            Self::SaWideGlobal => "sa_wide_global",
            Self::SaFloatGlobal => "sa_float_global",
            Self::SaWideI8Global => "sa_wide_i8_global",
            Self::Gibbs => "gibbs",
            Self::GibbsWide => "gibbs_wide",
            Self::GibbsFloat => "gibbs_float",
            Self::GibbsWideI8 => "gibbs_wide_i8",
            Self::GibbsParallel => "gibbs_parallel",
            Self::GibbsParallelWide => "gibbs_parallel_wide",
            Self::GibbsParallelFloat => "gibbs_parallel_float",
            Self::GibbsParallelWideI8 => "gibbs_parallel_wide_i8",
            Self::GibbsParallelSpill => "gibbs_parallel_spill",
            Self::GibbsParallelWideSpill => "gibbs_parallel_wide_spill",
            Self::GibbsParallelFloatSpill => "gibbs_parallel_float_spill",
            Self::GibbsParallelWideI8Spill => "gibbs_parallel_wide_i8_spill",
            Self::Msa => "msa",
            Self::MsaWeighted => "msa_weighted",
            Self::MsaWeightedF32 => "msa_weighted_f32",
            Self::MsaFloat => "msa_float",
            Self::MsaWeightedI8 => "msa_weighted_i8",
            Self::MsaWeightedI8F32 => "msa_weighted_i8_f32",
            Self::MsaWeightedDense => "msa_weighted_dense",
            Self::MsaWeightedDenseF32 => "msa_weighted_dense_f32",
            Self::MsaWeightedI8Dense => "msa_weighted_i8_dense",
            Self::MsaWeightedI8DenseF32 => "msa_weighted_i8_dense_f32",
            Self::MsaWeightedSpill => "msa_weighted_spill",
            Self::MsaWeightedSpillF32 => "msa_weighted_spill_f32",
            Self::MsaWeightedI8Spill => "msa_weighted_i8_spill",
            Self::MsaWeightedI8SpillF32 => "msa_weighted_i8_spill_f32",
            Self::MsaFloatSpill => "msa_float_spill",
            Self::MsaUnitDense => "msa_unit_dense",
            Self::MsaUnitSpill => "msa_unit_spill",
            Self::MsaUnitDenseSpill => "msa_unit_dense_spill",
            Self::MsaMatrixBitsUnit => "msa_matrix_bits_unit",
            Self::MsaMatrixI8 => "msa_matrix_i8",
            Self::MsaMatrixInt => "msa_matrix_int",
            Self::MsaMatrixFloat => "msa_matrix_float",
            Self::SaMatrixI8 => "sa_matrix_i8",
            Self::SaMatrixWideI8 => "sa_matrix_wide_i8",
            Self::SaMatrixInt => "sa_matrix_int",
            Self::SaMatrixFloat => "sa_matrix_float",
            Self::GibbsMatrixI8 => "gibbs_matrix_i8",
            Self::GibbsMatrixWideI8 => "gibbs_matrix_wide_i8",
            Self::GibbsMatrixInt => "gibbs_matrix_int",
            Self::GibbsMatrixFloat => "gibbs_matrix_float",
            Self::MsaSlots => "msa_slots",
            Self::MsaScreen => "msa_screen",
            Self::MsaFrustrationDraw => "msa_frustration_draw",
            Self::MsaFrustrationCount => "msa_frustration_count",
            Self::FlowLoops => "flow_loops",
            Self::Dipolar => "dipolar",
            Self::Cluster => "cluster",
        }
    }

    fn build(self) -> Build {
        const SA: &str = "pure_simulated_annealing";
        const GIBBS: &str = "block_gibbs_sampler";
        const GIBBS_PARALLEL: &str = "block_gibbs_parallel";
        const MSA: &str = "msa_anneal";
        const MSA_WEIGHTED: &str = "msa_anneal_weighted";
        const MSA_MATRIX: &str = "msa_matrix_anneal";
        const SA_MATRIX: &str = "sa_matrix_anneal";
        const GIBBS_MATRIX: &str = "block_gibbs_matrix";
        let wide_i8_defines = format!("{WIDE_DEFINE}{WIDE_I8_DEFINE}");
        let (source, entry) = match self {
            Self::Sa => (SA_SRC.to_owned(), SA),
            Self::SaWide => (wide(SA_SRC), SA),
            Self::SaFloat => (float(SA_SRC), SA),
            Self::SaWideI8 => (wide_i8(SA_SRC), SA),
            Self::SaGlobal => (global_state(SA_SRC), SA),
            Self::SaWideGlobal => (global_state(&wide(SA_SRC)), SA),
            Self::SaFloatGlobal => (global_state(&float(SA_SRC)), SA),
            Self::SaWideI8Global => (global_state(&wide_i8(SA_SRC)), SA),
            Self::Gibbs => (GIBBS_SRC.to_owned(), GIBBS),
            Self::GibbsWide => (wide(GIBBS_SRC), GIBBS),
            Self::GibbsFloat => (float(GIBBS_SRC), GIBBS),
            Self::GibbsWideI8 => (wide_i8(GIBBS_SRC), GIBBS),
            Self::GibbsParallel => (GIBBS_SRC.to_owned(), GIBBS_PARALLEL),
            Self::GibbsParallelWide => (wide(GIBBS_SRC), GIBBS_PARALLEL),
            Self::GibbsParallelFloat => (float(GIBBS_SRC), GIBBS_PARALLEL),
            Self::GibbsParallelWideI8 => (wide_i8(GIBBS_SRC), GIBBS_PARALLEL),
            Self::GibbsParallelSpill => (gibbs_spill(GIBBS_SRC), GIBBS_PARALLEL),
            Self::GibbsParallelWideSpill => (gibbs_spill(&wide(GIBBS_SRC)), GIBBS_PARALLEL),
            Self::GibbsParallelFloatSpill => (gibbs_spill(&float(GIBBS_SRC)), GIBBS_PARALLEL),
            Self::GibbsParallelWideI8Spill => (gibbs_spill(&wide_i8(GIBBS_SRC)), GIBBS_PARALLEL),
            Self::Msa => (MSA_SRC.to_owned(), MSA),
            Self::MsaWeighted => (MSA_SRC.to_owned(), MSA_WEIGHTED),
            Self::MsaWeightedF32 => (msa_lane_f32(MSA_SRC), MSA_WEIGHTED),
            Self::MsaFloat => (float(MSA_SRC), MSA_WEIGHTED),
            Self::MsaWeightedI8 => (wide_i8(MSA_SRC), MSA_WEIGHTED),
            Self::MsaWeightedI8F32 => (msa_lane_f32(&wide_i8(MSA_SRC)), MSA_WEIGHTED),
            Self::MsaWeightedDense => (msa_dense(MSA_SRC), MSA_WEIGHTED),
            Self::MsaWeightedDenseF32 => (msa_lane_f32(&msa_dense(MSA_SRC)), MSA_WEIGHTED),
            Self::MsaWeightedI8Dense => (wide_i8(&msa_dense(MSA_SRC)), MSA_WEIGHTED),
            Self::MsaWeightedI8DenseF32 => {
                (msa_lane_f32(&wide_i8(&msa_dense(MSA_SRC))), MSA_WEIGHTED)
            }
            Self::MsaWeightedSpill => (msa_spill(MSA_SRC), MSA_WEIGHTED),
            Self::MsaWeightedSpillF32 => (msa_lane_f32(&msa_spill(MSA_SRC)), MSA_WEIGHTED),
            Self::MsaWeightedI8Spill => (wide_i8(&msa_spill(MSA_SRC)), MSA_WEIGHTED),
            Self::MsaWeightedI8SpillF32 => {
                (msa_lane_f32(&wide_i8(&msa_spill(MSA_SRC))), MSA_WEIGHTED)
            }
            Self::MsaFloatSpill => (float_spill(MSA_SRC), MSA_WEIGHTED),
            Self::MsaUnitDense => (msa_dense(MSA_SRC), MSA),
            Self::MsaUnitSpill => (msa_spill_only(MSA_SRC), MSA),
            Self::MsaUnitDenseSpill => (msa_spill(MSA_SRC), MSA),
            Self::MsaMatrixBitsUnit => (msa_matrix(MSA_MATRIX_BITS_DEFINE), MSA_MATRIX),
            Self::MsaMatrixI8 => (msa_matrix(&wide_i8_defines), MSA_MATRIX),
            Self::MsaMatrixInt => (msa_matrix(""), MSA_MATRIX),
            Self::MsaMatrixFloat => (msa_matrix(FLOAT_DEFINE), MSA_MATRIX),
            Self::SaMatrixI8 => (sa_matrix(""), SA_MATRIX),
            Self::SaMatrixWideI8 => (sa_matrix(&wide_i8_defines), SA_MATRIX),
            Self::SaMatrixInt => (sa_matrix(WIDE_DEFINE), SA_MATRIX),
            Self::SaMatrixFloat => (sa_matrix(FLOAT_DEFINE), SA_MATRIX),
            Self::GibbsMatrixI8 => (gibbs_matrix(""), GIBBS_MATRIX),
            Self::GibbsMatrixWideI8 => (gibbs_matrix(&wide_i8_defines), GIBBS_MATRIX),
            Self::GibbsMatrixInt => (gibbs_matrix(WIDE_DEFINE), GIBBS_MATRIX),
            Self::GibbsMatrixFloat => (gibbs_matrix(FLOAT_DEFINE), GIBBS_MATRIX),
            Self::MsaSlots => (MSA_SRC.to_owned(), "msa_anneal_slots"),
            Self::MsaScreen => (MSA_SRC.to_owned(), "msa_screen"),
            Self::MsaFrustrationDraw => (MSA_SRC.to_owned(), "msa_frustration_draw"),
            Self::MsaFrustrationCount => (MSA_SRC.to_owned(), "msa_frustration_count"),
            Self::FlowLoops => (FLOW_LOOPS_SRC.to_owned(), "flow_loops"),
            Self::Dipolar => (DIPOLAR_SRC.to_owned(), "dipolar"),
            Self::Cluster => (CLUSTER_SRC.to_owned(), "cluster_anneal"),
        };
        Build {
            source,
            entry,
            precise: matches!(self, Self::Dipolar | Self::Cluster),
        }
    }
}

/// Failure opening a Metal device or compiling its SA, Gibbs, or multi-spin pipelines.
#[derive(Debug, Error)]
pub enum MetalError {
    /// Driver refused pipeline-state creation for a compiled entry point.
    #[error("Metal driver: {0}")]
    Driver(String),
    /// Kernel source or entry point failed to compile.
    #[error("Metal compile: {0}")]
    Compile(String),
    /// No Metal device at the requested `Device::all()` index.
    #[error("no Metal device at index {0}")]
    NoDevice(usize),
}

/// Pipelines + queue bound to a single device.
///
/// Kept on one OS thread by convention, not by type constraint — see the
/// module-level Send / Sync note above.
///
/// Fields are `pub(crate)`, not `pub`: the pipelines must belong to the
/// device opened at `device_index`, which only [`MetalDevice::open`] can
/// guarantee. Every reader is in-crate (`crate::sampler`, `crate::streaming`).
#[derive(Debug)]
pub struct MetalDevice {
    /// Which `Device::all()` slot this came from (the `N` in miner id
    /// `metal-N`). [`shared`] finds a device by it.
    pub(crate) device_index: usize,
    pub(crate) device: Device,
    pub(crate) queue: metal::CommandQueue,
    /// Each [`PipelineId`]'s pipeline, set on first use.
    pipelines: [OnceLock<ComputePipelineState>; PipelineId::COUNT],
    /// The disk cache, or `None` without one. The lock also serializes
    /// compiles, so racing first callers compile a pipeline once.
    cache: Mutex<Option<PipelineCache>>,
    /// Save the cache after each compile: a [`shared`] device never drops.
    save_on_compile: bool,
    /// One CSR topology, replaced when `n`, edges, or the colouring flag change.
    pub(crate) topology_cache: crate::sampler::TopologyCache,
    /// Multi-spin and SA batch buffers returned after their command buffers retire.
    pub(crate) buffer_pool: std::sync::Arc<crate::sampler::BufferPool>,
}

/// The process-wide device at `device_index` for the family kernels, which
/// run one job per call. Opening it compiles nothing; each family compiles
/// its own pipeline on first use, once per device for the process.
pub(crate) fn shared(device_index: usize) -> Result<Arc<MetalDevice>, MetalError> {
    static SHARED: Mutex<Vec<Arc<MetalDevice>>> = Mutex::new(Vec::new());
    let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(device) = shared.iter().find(|d| d.device_index == device_index) {
        return Ok(Arc::clone(device));
    }
    let mut device = MetalDevice::lazy(device_index, pipeline_cache::default_root())?;
    device.save_on_compile = true;
    let device = Arc::new(device);
    shared.push(Arc::clone(&device));
    Ok(device)
}

impl MetalDevice {
    /// Open device `device_index` and compile the pipelines it dispatches at
    /// a fixed width. Every other pipeline compiles on first use. Compiled
    /// pipelines are cached on disk under
    /// `~/Library/Caches/network.quip.miner-metal`, or `QUIP_METAL_CACHE_DIR`
    /// when set.
    ///
    /// Indexing: `Device::all()` order. Index 0 is typically the system
    /// default (Apple Silicon integrated GPU). Higher indices map into
    /// `all()` when multiple Metal devices are present.
    ///
    /// # Errors
    ///
    /// - [`MetalError::NoDevice`] — no Metal devices are visible to this
    ///   process, or `device_index` is past the end of `Device::all()`.
    /// - [`MetalError::Compile`] — a kernel source in `kernels/` failed to
    ///   compile, or the compiled library has no such entry point.
    /// - [`MetalError::Driver`] — the driver refused to build a compute
    ///   pipeline state for an entry point that did compile, or a fixed
    ///   dispatch width exceeds its pipeline's thread limit.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use quip_solver_metal::metal_device::MetalDevice;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let device = MetalDevice::open(0)?;
    /// let _ = device;
    /// # Ok(())
    /// # }
    /// ```
    pub fn open(device_index: usize) -> Result<Self, MetalError> {
        Self::open_in(device_index, pipeline_cache::default_root())
    }

    /// [`Self::open`] with the disk cache under `cache_root`, or none.
    pub(crate) fn open_in(
        device_index: usize,
        cache_root: Option<PathBuf>,
    ) -> Result<Self, MetalError> {
        let device = Self::lazy(device_index, cache_root)?;
        let threads = |id: PipelineId| -> Result<usize, MetalError> {
            Ok(device.pipeline(id)?.max_total_threads_per_threadgroup() as usize)
        };
        // Fixed dispatch widths must fit before any job reaches the device.
        // Other pipelines cap their dispatch width to the compiled limit.
        for (id, width) in [
            (PipelineId::Sa, crate::sampler::MAX_READS),
            (PipelineId::SaGlobal, crate::sampler::MAX_READS),
            (PipelineId::SaMatrixI8, crate::sampler::MAX_READS),
            (PipelineId::Gibbs, crate::sampler::MAX_READS),
            (PipelineId::GibbsParallelWide, 128),
            (PipelineId::GibbsParallelWideI8, 128),
            (PipelineId::GibbsParallelWideSpill, 128),
            (PipelineId::GibbsParallelWideI8Spill, 128),
            (PipelineId::GibbsMatrixWideI8, 128),
            (PipelineId::GibbsMatrixInt, 128),
            (PipelineId::MsaMatrixBitsUnit, crate::sampler::MSA_LANES),
            (PipelineId::MsaMatrixI8, crate::sampler::MSA_LANES),
            (PipelineId::MsaMatrixInt, crate::sampler::MSA_LANES),
            (PipelineId::MsaMatrixFloat, crate::sampler::MSA_LANES),
            (
                PipelineId::GibbsMatrixI8,
                threads(PipelineId::GibbsParallel)?.clamp(1, 256),
            ),
            (
                PipelineId::GibbsMatrixFloat,
                threads(PipelineId::GibbsParallelFloat)?.clamp(1, 256),
            ),
            (PipelineId::MsaFrustrationDraw, 64),
            (PipelineId::MsaFrustrationCount, 256),
        ] {
            check_threadgroup_width(id.name(), threads(id)?, width)?;
        }
        device.save_cache();
        Ok(device)
    }

    /// The device at `device_index` with its disk cache and no pipelines.
    fn lazy(device_index: usize, cache_root: Option<PathBuf>) -> Result<Self, MetalError> {
        let device = Device::all()
            .into_iter()
            .nth(device_index)
            .ok_or(MetalError::NoDevice(device_index))?;
        let cache = cache_root.and_then(|root| PipelineCache::open(&device, &root));
        let queue = device.new_command_queue();
        Ok(Self {
            device_index,
            device,
            queue,
            pipelines: [const { OnceLock::new() }; PipelineId::COUNT],
            cache: Mutex::new(cache),
            save_on_compile: false,
            topology_cache: crate::sampler::TopologyCache::default(),
            buffer_pool: std::sync::Arc::new(crate::sampler::BufferPool::default()),
        })
    }

    /// The pipeline `id`, compiled on first use.
    ///
    /// # Errors
    ///
    /// [`MetalError::Compile`] when its source or entry point fails to
    /// compile, and [`MetalError::Driver`] when the driver refuses the
    /// pipeline. A failed compile is not cached: the next call retries.
    pub(crate) fn pipeline(&self, id: PipelineId) -> Result<&ComputePipelineState, MetalError> {
        let cell = &self.pipelines[id as usize];
        if let Some(pipeline) = cell.get() {
            return Ok(pipeline);
        }
        let cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pipeline) = cell.get() {
            return Ok(pipeline);
        }
        let pipeline = compile(&self.device, id, cache.as_ref())?;
        if self.save_on_compile {
            if let Some(cache) = cache.as_ref() {
                cache.save();
            }
        }
        Ok(cell.get_or_init(|| pipeline))
    }

    /// The pipeline `id` when it has compiled.
    #[cfg(test)]
    pub(crate) fn compiled(&self, id: PipelineId) -> Option<&ComputePipelineState> {
        self.pipelines[id as usize].get()
    }

    /// Whether the disk cache holds pipelines its file does not, or `None`
    /// without a cache.
    #[cfg(test)]
    fn cache_dirty(&self) -> Option<bool> {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(PipelineCache::dirty)
    }

    /// Write pipelines compiled since the last save to the disk cache.
    fn save_cache(&self) {
        if let Some(cache) = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
        {
            cache.save();
        }
    }

    /// Number of Metal devices visible to this process.
    ///
    /// Enumeration cannot fail — `Device::all()` yields an empty list rather
    /// than an error when no device is present — so this returns a plain
    /// count. Callers that need a *usable* device want [`Self::check`], which
    /// also compiles the kernels.
    ///
    /// # Examples
    ///
    /// ```
    /// use quip_solver_metal::metal_device::MetalDevice;
    ///
    /// let a = MetalDevice::device_count();
    /// let b = MetalDevice::device_count();
    /// assert_eq!(a, b);
    /// ```
    #[must_use]
    pub fn device_count() -> usize {
        Device::all().len()
    }

    /// Probe that a device can open and compile kernels (`--check`).
    ///
    /// # Errors
    ///
    /// Propagates [`Self::open`] verbatim: [`MetalError::NoDevice`] when
    /// `device_index` names no device, [`MetalError::Compile`] on a kernel
    /// source or entry-point failure, and [`MetalError::Driver`] when
    /// pipeline-state creation is refused.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use quip_solver_metal::metal_device::MetalDevice;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// MetalDevice::check(0)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn check(device_index: usize) -> Result<(), MetalError> {
        let _ = Self::open(device_index)?;
        Ok(())
    }

    /// Shared-storage buffer of `len` zeroed bytes.
    pub fn new_zeroed_buffer(&self, len: u64) -> metal::Buffer {
        self.device
            .new_buffer(len, MTLResourceOptions::StorageModeShared)
    }

    /// Shared-storage buffer filled from host slice bytes.
    pub fn new_buffer_from_slice<T: Copy>(&self, data: &[T]) -> metal::Buffer {
        let byte_len = std::mem::size_of_val(data) as u64;
        if byte_len == 0 {
            // Metal rejects zero-length buffers; allocate a tiny stub.
            return self.new_zeroed_buffer(4);
        }
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            byte_len,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// Fallible shared-storage buffer of `len` zeroed bytes, checking nil at
    /// the Objective-C allocation boundary before constructing `metal::Buffer`.
    pub(crate) fn try_zeroed_buffer(&self, len: u64) -> Option<metal::Buffer> {
        try_new_buffer(&self.device, len, MTLResourceOptions::StorageModeShared)
    }

    /// Fallible shared-storage buffer filled from host slice bytes, checking
    /// nil at the Objective-C allocation boundary before constructing
    /// `metal::Buffer`.
    pub(crate) fn try_buffer_from_slice<T: Copy>(&self, data: &[T]) -> Option<metal::Buffer> {
        let byte_len = std::mem::size_of_val(data) as u64;
        if byte_len == 0 {
            return self.try_zeroed_buffer(4);
        }
        try_new_buffer_with_data(&self.device, data, MTLResourceOptions::StorageModeShared)
    }
}

/// Allocate an `MTLBuffer` of `len` zeroed bytes, returning `None` when Metal
/// returns `nil` instead of constructing a null `metal::Buffer` wrapper.
#[expect(
    unexpected_cfgs,
    reason = "objc 0.2 msg_send! expands to cfg(cargo-clippy) the compiler no longer recognizes"
)]
pub(crate) fn try_new_buffer(
    device: &metal::DeviceRef,
    len: u64,
    options: MTLResourceOptions,
) -> Option<metal::Buffer> {
    use metal::foreign_types::ForeignType;
    use objc::{msg_send, sel, sel_impl};
    // SAFETY: `newBufferWithLength:options:` takes an `NSUInteger` byte count
    // and `MTLResourceOptions` bitmask, and returns a +1 `id<MTLBuffer>` or nil.
    let raw: *mut metal::MTLBuffer = unsafe {
        msg_send![device, newBufferWithLength: len as metal::NSUInteger
                                      options: options.bits()]
    };
    // SAFETY: a non-nil result is a +1 reference that `metal::Buffer` owns.
    (!raw.is_null()).then(|| unsafe { metal::Buffer::from_ptr(raw) })
}

/// Allocate an `MTLBuffer` initialized from `data`, returning `None` when
/// `data` has zero byte length or Metal returns `nil` instead of constructing
/// a null `metal::Buffer` wrapper.
#[expect(
    unexpected_cfgs,
    reason = "objc 0.2 msg_send! expands to cfg(cargo-clippy) the compiler no longer recognizes"
)]
pub(crate) fn try_new_buffer_with_data<T: Copy>(
    device: &metal::DeviceRef,
    data: &[T],
    options: MTLResourceOptions,
) -> Option<metal::Buffer> {
    let len = std::mem::size_of_val(data);
    if len == 0 {
        return None;
    }
    use metal::foreign_types::ForeignType;
    use objc::{msg_send, sel, sel_impl};
    // SAFETY: `data` is a valid non-empty slice of `Copy` elements with exact
    // byte length `len`, and `newBufferWithBytes:length:options:` reads `len`
    // bytes from `data.as_ptr()` and returns a +1 `id<MTLBuffer>` or nil.
    let raw: *mut metal::MTLBuffer = unsafe {
        msg_send![device, newBufferWithBytes: data.as_ptr().cast::<std::ffi::c_void>()
                                      length: len as metal::NSUInteger
                                     options: options.bits()]
    };
    // SAFETY: a non-nil result is a +1 reference that `metal::Buffer` owns.
    (!raw.is_null()).then(|| unsafe { metal::Buffer::from_ptr(raw) })
}

/// Saves pipelines compiled since the last save to the disk cache.
impl Drop for MetalDevice {
    fn drop(&mut self) {
        self.save_cache();
    }
}

pub(crate) fn check_threadgroup_width(
    entry: &str,
    maximum: usize,
    dispatch: usize,
) -> Result<(), MetalError> {
    if dispatch > maximum {
        return Err(MetalError::Driver(format!(
            "{entry} dispatch needs {dispatch} threads per threadgroup, but the pipeline admits {maximum}"
        )));
    }
    Ok(())
}

/// Compile `id` from source, taking the driver's pipeline from `cache` when
/// it holds one.
fn compile(
    device: &Device,
    id: PipelineId,
    cache: Option<&PipelineCache>,
) -> Result<ComputePipelineState, MetalError> {
    let Build {
        source,
        entry,
        precise,
    } = id.build();
    let options = CompileOptions::new();
    if precise {
        options.set_fast_math_enabled(false);
    }
    let library = device
        .new_library_with_source(&source, &options)
        .map_err(|e| MetalError::Compile(format!("{entry}: {e}")))?;
    let function = library
        .get_function(entry, None)
        .map_err(|e| MetalError::Compile(format!("{entry} function: {e}")))?;
    match cache {
        Some(cache) => cache.pipeline(device, &function),
        None => device.new_compute_pipeline_state_with_function(&function),
    }
    .map_err(|e| MetalError::Driver(format!("{entry} pipeline: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_rejects_a_dispatch_past_its_thread_limit() {
        check_threadgroup_width("test", 256, 256).unwrap();
        let error = check_threadgroup_width("test", 255, 256).unwrap_err();
        assert!(
            matches!(error, MetalError::Driver(message) if message.contains("256") && message.contains("255"))
        );
    }

    #[test]
    fn neglog_len_matches_metal_sources() {
        assert_eq!(crate::wide_tables::NEGLOG_LEN, 65536);
        assert!(SA_SRC.contains("#define NEGLOG_LEN 65536"));
        assert!(GIBBS_SRC.contains("#define NEGLOG_LEN 65536"));
        assert!(MSA_SRC.contains("#define NEGLOG_LEN     65536"));
    }

    #[test]
    #[expect(clippy::print_stderr, reason = "report GPU pipeline thread maxima")]
    fn wide_and_float_pipelines_compile_and_admit_a_simd_group() {
        if MetalDevice::device_count() == 0 {
            return;
        }
        let dev = MetalDevice::open(0).unwrap();
        for (name, pipeline) in [
            ("sa_wide", dev.pipeline(PipelineId::SaWide).unwrap()),
            ("sa_float", dev.pipeline(PipelineId::SaFloat).unwrap()),
            ("gibbs_wide", dev.pipeline(PipelineId::GibbsWide).unwrap()),
            ("gibbs_float", dev.pipeline(PipelineId::GibbsFloat).unwrap()),
            (
                "gibbs_parallel_wide",
                dev.pipeline(PipelineId::GibbsParallelWide).unwrap(),
            ),
            (
                "gibbs_parallel_float",
                dev.pipeline(PipelineId::GibbsParallelFloat).unwrap(),
            ),
            (
                "msa_weighted",
                dev.pipeline(PipelineId::MsaWeighted).unwrap(),
            ),
            ("msa_float", dev.pipeline(PipelineId::MsaFloat).unwrap()),
            ("sa_wide_i8", dev.pipeline(PipelineId::SaWideI8).unwrap()),
            (
                "gibbs_wide_i8",
                dev.pipeline(PipelineId::GibbsWideI8).unwrap(),
            ),
            (
                "gibbs_parallel_wide_i8",
                dev.pipeline(PipelineId::GibbsParallelWideI8).unwrap(),
            ),
            (
                "gibbs_parallel_wide_spill",
                dev.pipeline(PipelineId::GibbsParallelWideSpill).unwrap(),
            ),
            (
                "gibbs_parallel_float_spill",
                dev.pipeline(PipelineId::GibbsParallelFloatSpill).unwrap(),
            ),
            (
                "gibbs_parallel_wide_i8_spill",
                dev.pipeline(PipelineId::GibbsParallelWideI8Spill).unwrap(),
            ),
            (
                "msa_weighted_i8",
                dev.pipeline(PipelineId::MsaWeightedI8).unwrap(),
            ),
            (
                "msa_weighted_dense",
                dev.pipeline(PipelineId::MsaWeightedDense).unwrap(),
            ),
            (
                "msa_weighted_i8_dense",
                dev.pipeline(PipelineId::MsaWeightedI8Dense).unwrap(),
            ),
            (
                "msa_weighted_spill",
                dev.pipeline(PipelineId::MsaWeightedSpill).unwrap(),
            ),
            (
                "msa_weighted_i8_spill",
                dev.pipeline(PipelineId::MsaWeightedI8Spill).unwrap(),
            ),
            (
                "msa_weighted_f32",
                dev.pipeline(PipelineId::MsaWeightedF32).unwrap(),
            ),
            (
                "msa_weighted_i8_f32",
                dev.pipeline(PipelineId::MsaWeightedI8F32).unwrap(),
            ),
            (
                "msa_weighted_dense_f32",
                dev.pipeline(PipelineId::MsaWeightedDenseF32).unwrap(),
            ),
            (
                "msa_weighted_i8_dense_f32",
                dev.pipeline(PipelineId::MsaWeightedI8DenseF32).unwrap(),
            ),
            (
                "msa_weighted_spill_f32",
                dev.pipeline(PipelineId::MsaWeightedSpillF32).unwrap(),
            ),
            (
                "msa_weighted_i8_spill_f32",
                dev.pipeline(PipelineId::MsaWeightedI8SpillF32).unwrap(),
            ),
            (
                "msa_float_spill",
                dev.pipeline(PipelineId::MsaFloatSpill).unwrap(),
            ),
            (
                "msa_unit_dense",
                dev.pipeline(PipelineId::MsaUnitDense).unwrap(),
            ),
            (
                "msa_unit_spill",
                dev.pipeline(PipelineId::MsaUnitSpill).unwrap(),
            ),
            (
                "msa_unit_dense_spill",
                dev.pipeline(PipelineId::MsaUnitDenseSpill).unwrap(),
            ),
            (
                "msa_matrix_bits_unit",
                dev.pipeline(PipelineId::MsaMatrixBitsUnit).unwrap(),
            ),
            (
                "msa_matrix_i8",
                dev.pipeline(PipelineId::MsaMatrixI8).unwrap(),
            ),
            (
                "msa_matrix_int",
                dev.pipeline(PipelineId::MsaMatrixInt).unwrap(),
            ),
            (
                "msa_matrix_float",
                dev.pipeline(PipelineId::MsaMatrixFloat).unwrap(),
            ),
            (
                "sa_matrix_i8",
                dev.pipeline(PipelineId::SaMatrixI8).unwrap(),
            ),
            (
                "sa_matrix_wide_i8",
                dev.pipeline(PipelineId::SaMatrixWideI8).unwrap(),
            ),
            (
                "sa_matrix_int",
                dev.pipeline(PipelineId::SaMatrixInt).unwrap(),
            ),
            (
                "sa_matrix_float",
                dev.pipeline(PipelineId::SaMatrixFloat).unwrap(),
            ),
            (
                "gibbs_matrix_i8",
                dev.pipeline(PipelineId::GibbsMatrixI8).unwrap(),
            ),
            (
                "gibbs_matrix_wide_i8",
                dev.pipeline(PipelineId::GibbsMatrixWideI8).unwrap(),
            ),
            (
                "gibbs_matrix_int",
                dev.pipeline(PipelineId::GibbsMatrixInt).unwrap(),
            ),
            (
                "gibbs_matrix_float",
                dev.pipeline(PipelineId::GibbsMatrixFloat).unwrap(),
            ),
        ] {
            let max = pipeline.max_total_threads_per_threadgroup();
            eprintln!("{name}: max threads per threadgroup {max}");
            assert!(max >= 32, "{name} admits only {max} threads");
        }
        assert!(
            dev.pipeline(PipelineId::GibbsParallelWide)
                .unwrap()
                .max_total_threads_per_threadgroup()
                >= 128
        );
        assert!(
            dev.pipeline(PipelineId::GibbsParallelWideI8)
                .unwrap()
                .max_total_threads_per_threadgroup()
                >= 128
        );
    }

    /// A fresh cache root under the build tree, never the user cache.
    fn scratch_cache() -> tempfile::TempDir {
        let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
        std::fs::create_dir_all(&parent).unwrap();
        tempfile::tempdir_in(parent).unwrap()
    }

    /// The pipelines `open` reads for a fixed dispatch width.
    const FIXED_WIDTH: [PipelineId; 20] = [
        PipelineId::Sa,
        PipelineId::SaGlobal,
        PipelineId::SaMatrixI8,
        PipelineId::Gibbs,
        PipelineId::GibbsParallel,
        PipelineId::GibbsParallelFloat,
        PipelineId::GibbsParallelWide,
        PipelineId::GibbsParallelWideI8,
        PipelineId::GibbsParallelWideSpill,
        PipelineId::GibbsParallelWideI8Spill,
        PipelineId::GibbsMatrixI8,
        PipelineId::GibbsMatrixWideI8,
        PipelineId::GibbsMatrixInt,
        PipelineId::GibbsMatrixFloat,
        PipelineId::MsaMatrixBitsUnit,
        PipelineId::MsaMatrixI8,
        PipelineId::MsaMatrixInt,
        PipelineId::MsaMatrixFloat,
        PipelineId::MsaFrustrationDraw,
        PipelineId::MsaFrustrationCount,
    ];

    #[test]
    fn open_compiles_only_fixed_width_pipelines() {
        if MetalDevice::device_count() == 0 {
            return;
        }
        let root = scratch_cache();
        let dev = MetalDevice::open_in(0, Some(root.path().to_path_buf())).unwrap();
        for id in PipelineId::ALL {
            if dev.compiled(id).is_some() {
                assert!(FIXED_WIDTH.contains(&id), "open compiled {}", id.name());
            }
        }
    }

    #[test]
    fn every_pipeline_compiles() {
        if MetalDevice::device_count() == 0 {
            return;
        }
        for (index, id) in PipelineId::ALL.into_iter().enumerate() {
            assert_eq!(id as usize, index, "{} is out of order", id.name());
        }
        let root = scratch_cache();
        let dev = MetalDevice::open_in(0, Some(root.path().to_path_buf())).unwrap();
        for id in PipelineId::ALL {
            dev.pipeline(id)
                .unwrap_or_else(|e| panic!("{}: {e}", id.name()));
        }
    }

    #[test]
    fn a_second_open_loads_the_saved_archive() {
        if MetalDevice::device_count() == 0 {
            return;
        }
        let root = scratch_cache();
        let open = || MetalDevice::open_in(0, Some(root.path().to_path_buf())).unwrap();
        // Two overlapping handles add different pipelines; neither save may
        // drop the other's addition.
        let (first, second) = (open(), open());
        first.pipeline(PipelineId::MsaScreen).unwrap();
        second.pipeline(PipelineId::MsaSlots).unwrap();
        drop(second);
        drop(first);
        let reopened = open();
        assert_eq!(
            reopened.cache_dirty(),
            Some(false),
            "open missed the archive"
        );
        for id in [PipelineId::MsaScreen, PipelineId::MsaSlots] {
            reopened.pipeline(id).unwrap();
            assert_eq!(
                reopened.cache_dirty(),
                Some(false),
                "{} missed the archive",
                id.name()
            );
        }
    }

    #[test]
    fn open_past_the_end_is_no_device() {
        let n = MetalDevice::device_count();
        let err = MetalDevice::open(n).unwrap_err();
        match err {
            MetalError::NoDevice(i) => assert_eq!(i, n),
            other => panic!("expected NoDevice({n}), got {other:?}"),
        }
    }

    #[test]
    fn check_succeeds_on_a_valid_index() {
        // Apple Silicon always exposes at least one Metal device; if this
        // host somehow has none, open(0) must still report NoDevice cleanly.
        let n = MetalDevice::device_count();
        if n == 0 {
            let err = MetalDevice::check(0).unwrap_err();
            assert!(
                matches!(err, MetalError::NoDevice(0)),
                "expected NoDevice(0), got {err:?}"
            );
            return;
        }
        MetalDevice::check(0).unwrap();
        // A buffer allocation past `max_buffer_length` returns `None` at the
        // Objective-C boundary without constructing a null `metal::Buffer`,
        // and `checked_buffer` maps it to `TooLarge` (capacity, not a fault).
        let dev = MetalDevice::open(0).unwrap();
        let over = dev.device.max_buffer_length().saturating_add(4096);
        assert!(dev.try_zeroed_buffer(over).is_none());
        assert!(matches!(
            crate::sampler::checked_buffer(dev.try_zeroed_buffer(over)),
            Err(crate::sampler::SampleError::TooLarge(_))
        ));
        assert!(try_new_buffer_with_data::<u32>(
            &dev.device,
            &[],
            MTLResourceOptions::StorageModeShared
        )
        .is_none());
        let copied = try_new_buffer_with_data(
            &dev.device,
            &[1u32, 2, 3, 4],
            MTLResourceOptions::StorageModeShared,
        )
        .expect("small slice copy succeeds");
        assert_eq!(copied.length(), 16);
    }

    #[test]
    fn msa_static_threadgroup_memory_is_the_lane_totals_only() {
        if MetalDevice::device_count() == 0 {
            return;
        }
        let dev = MetalDevice::open(0).unwrap();
        for pipeline in [
            dev.pipeline(PipelineId::Msa).unwrap(),
            dev.pipeline(PipelineId::MsaWeighted).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedDense).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8Dense).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedSpill).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8Spill).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedF32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8F32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedDenseF32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8DenseF32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedSpillF32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8SpillF32).unwrap(),
            dev.pipeline(PipelineId::MsaFloatSpill).unwrap(),
            dev.pipeline(PipelineId::MsaFloat).unwrap(),
            dev.pipeline(PipelineId::MsaUnitDense).unwrap(),
            dev.pipeline(PipelineId::MsaUnitSpill).unwrap(),
            dev.pipeline(PipelineId::MsaUnitDenseSpill).unwrap(),
            dev.pipeline(PipelineId::MsaSlots).unwrap(),
            dev.pipeline(PipelineId::MsaScreen).unwrap(),
        ] {
            assert!(pipeline.static_threadgroup_memory_length() as usize <= 32 * 4 + 16);
        }
    }

    #[test]
    #[expect(clippy::print_stderr, reason = "report multi-spin pipeline limits")]
    fn msa_pipeline_compiles_and_admits_at_least_256_threads() {
        if MetalDevice::device_count() == 0 {
            return;
        }
        let dev = MetalDevice::open(0).unwrap();
        // The host requests 1,024 threads per multi-spin threadgroup and clamps
        // to the pipeline maximum. Require support for at least 256 threads.
        for pipeline in [
            dev.pipeline(PipelineId::Msa).unwrap(),
            dev.pipeline(PipelineId::MsaWeighted).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedDense).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8Dense).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedSpill).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8Spill).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedF32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8F32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedDenseF32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8DenseF32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedSpillF32).unwrap(),
            dev.pipeline(PipelineId::MsaWeightedI8SpillF32).unwrap(),
            dev.pipeline(PipelineId::MsaFloatSpill).unwrap(),
            dev.pipeline(PipelineId::MsaFloat).unwrap(),
            dev.pipeline(PipelineId::MsaUnitDense).unwrap(),
            dev.pipeline(PipelineId::MsaUnitSpill).unwrap(),
            dev.pipeline(PipelineId::MsaUnitDenseSpill).unwrap(),
            dev.pipeline(PipelineId::MsaSlots).unwrap(),
            dev.pipeline(PipelineId::MsaScreen).unwrap(),
        ] {
            eprintln!(
                "msa pipeline: max threads {}, static tg bytes {}",
                pipeline.max_total_threads_per_threadgroup(),
                pipeline.static_threadgroup_memory_length()
            );
            assert!(pipeline.max_total_threads_per_threadgroup() >= 256);
            // Static threadgroup lane totals must leave room for the
            // largest advertised N at 4 bytes per spin under the 32 KB cap.
            let static_bytes = pipeline.static_threadgroup_memory_length() as usize;
            assert!(static_bytes <= 144, "static tg bytes {static_bytes}");
            assert!(
                static_bytes + 6016 * 4 <= dev.device.max_threadgroup_memory_length() as usize,
                "6016 spins do not fit beside {static_bytes} static bytes"
            );
        }
    }
}
