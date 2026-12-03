// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Which coefficient path can run a model exactly, decided before any
//! quantization.
//!
//! The int8 kernels hold `h` and `J` as whole units in `int8_t`, and the SA
//! delta `2·s·field` is an `int8_t`. A model qualifies when every coefficient
//! is a whole number and every local field `|h_i| + Σ_j |J_ij|` is at most 63.
//! The wide kernels hold `int` coefficients in units of the batch scale: the
//! batch's common divisor s, the greatest common divisor of the milli
//! coefficients of every model in the batch. A model qualifies
//! when every coefficient is a whole number of milli units and every local
//! field, in scale units, is at most [`WIDE_MAX_FIELD`]. Any other
//! finite model needs `float` coefficients. Only a model that no tier can
//! hold is refused.
//!
//! A self-loop `(u, u)` adds the constant `J` to every energy. No kernel sees
//! it: the sampler checks the original edges and couplings, then drops the
//! self-loops before upload, so the classifiers ignore their values.
//!
//! # Energies
//!
//! A device energy is returned only when the kernel sums it in milli, which
//! means a kernel scale of 1. The unit multi-spin kernel is the only such
//! path: it returns the energy in milli, the host adds the self-loop offset
//! ([`restore_device_energy`]), and it audits one job in 1,000 against the
//! consensus scorer. Every other path, the wide tier at any scale included,
//! scores the original graph on the host.

use quip_solver_core::IsingGraph;

use crate::capacity::Precision;

/// Largest local field the int8 path takes, in milli: 63 whole units.
pub(crate) const INT8_MAX_FIELD_MILLI: u32 = 63_000;

/// Largest local field the wide path takes, in scale units: the milli field
/// divided by the batch's common divisor s (milli at scale 1, the worst case the
/// identities advertise). CUDA's `WIDE_MAX_FIELD` has the same meaning at
/// 536,870,911. The SA neighbour update adds `4·J`, which stays inside `int`
/// because `|J| ≤ field ≤ 268_435_000`.
pub(crate) const WIDE_MAX_FIELD: u32 = 268_435_000;

/// Relative bound on the rounding error of `v * 1000` against its nearest
/// integer, scaled by that integer's magnitude with a floor of one.
const MILLI_TOLERANCE: f64 = 4.0 * f64::EPSILON;

/// The smallest coefficient tier that represents a model exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Representation {
    /// Every `h` and `J` is -1, 0 or 1. MSA uses the unit kernel.
    /// SA and Gibbs require each absolute local field to be at most 63.
    /// Both use Int8 storage.
    Binary,
    /// Whole units in `int8_t` with a local field of at most
    /// [`INT8_MAX_FIELD_MILLI`], and not [`Representation::Binary`]. SA and
    /// Gibbs only: MSA has no int8 kernel.
    Int8,
    /// `int` coefficients in units of the batch scale
    /// ([`batch_wide_unit`]): the `QUIP_WIDE` SA and Gibbs builds, or
    /// `msa_anneal_weighted`.
    Wide,
    /// Every other finite model: a value off the milli grid, or a local field
    /// past [`WIDE_MAX_FIELD`] scale units. All three kernels have a
    /// Float32 build.
    Float32,
}

impl Representation {
    /// The capacity-model precision of this tier.
    pub(crate) fn precision(self) -> Precision {
        match self {
            Self::Binary => Precision::Binary,
            Self::Int8 => Precision::Int8,
            Self::Wide => Precision::Int32,
            Self::Float32 => Precision::Float32,
        }
    }
}

/// `v` in milli units, when `v * 1000` lies within
/// `4 * f64::EPSILON * max(|m|, 1)` of an integer `m` in the `i32` range, as
/// CUDA's `coefficients::to_milli` rules. A value such as `0.1 + 0.2` takes
/// its milli step, and a nonzero value that rounds to zero does not.
pub(crate) fn to_milli(v: f64) -> Option<i32> {
    let x = v * 1000.0;
    let m = x.round();
    if !m.is_finite()
        || (v != 0.0 && m == 0.0)
        || (x - m).abs() > MILLI_TOLERANCE * m.abs().max(1.0)
        || m.abs() > f64::from(i32::MAX)
    {
        return None;
    }
    // In range by the check above.
    Some(m as i32)
}

/// The couplings a kernel sees: every edge except a self-loop.
fn kernel_couplings(graph: &IsingGraph) -> impl Iterator<Item = (&(usize, usize), &f64)> {
    graph
        .edges
        .iter()
        .zip(&graph.j)
        .filter(|((u, v), _)| u != v)
}

/// The coefficients a kernel sees: every `h`, and every `J` except that of a
/// self-loop.
fn kernel_coefficients(graph: &IsingGraph) -> impl Iterator<Item = f64> + '_ {
    graph
        .h
        .iter()
        .copied()
        .chain(kernel_couplings(graph).map(|(_, &j)| j))
}

/// The gcd of the absolute milli values of every coefficient a kernel sees
/// in `graph`, 0 when all are zero, or `None` when a coefficient is off the
/// milli grid.
fn milli_gcd(graph: &IsingGraph) -> Option<i32> {
    kernel_coefficients(graph).try_fold(0, |scale, v| Some(gcd(scale, to_milli(v)?.abs())))
}

/// The milli value of one wide kernel unit of `graph` alone.
#[cfg(test)]
pub(crate) fn wide_scale(graph: &IsingGraph) -> Option<i32> {
    WideScale::of(graph).map(WideScale::scale)
}

/// The sum of the couplings of `graph`'s self-loops in milli: the constant
/// by which every energy of the model exceeds the energy of the model
/// without them. A self-loop scores `J * s_u * s_u = J` whatever the spins.
/// Each term is the consensus scorer's milli value of one loop, scored as
/// the equivalent one-spin graph with the loop `(0, 0)` and no field, and the
/// sum stays in `i128`, as the scorer's own sum does, so it never clamps
/// early. The caller validated every loop.
pub(crate) fn self_loop_offset_milli(graph: &IsingGraph) -> i128 {
    graph
        .edges
        .iter()
        .zip(&graph.j)
        .filter(|((u, v), _)| u == v)
        .map(|(_, &j)| {
            i128::from(quip_solver_core::quip_protocol::scoring::energy_milli(
                &[1],
                &[],
                &[j],
                &[(0, 0)],
            ))
        })
        .sum()
}

/// A device energy in milli plus the self-loop `offset`, clamped once to
/// `i64` as the consensus scorer clamps its sum.
pub(crate) fn restore_device_energy(device: i32, offset: i128) -> i64 {
    let total = i128::from(device) + offset;
    i64::try_from(total).unwrap_or(if total < 0 { i64::MIN } else { i64::MAX })
}

/// `graph` without its self-loops, or `None` when it has none.
pub(crate) fn without_self_loops(graph: &IsingGraph) -> Option<IsingGraph> {
    if graph.edges.iter().all(|(u, v)| u != v) {
        return None;
    }
    let (edges, j): (Vec<(usize, usize)>, Vec<f64>) =
        kernel_couplings(graph).map(|(&e, &j)| (e, j)).unzip();
    Some(IsingGraph::new(graph.h.to_vec(), j, edges))
}

/// The milli value one `int8_t` unit stands for when `graph` is a wide model
/// whose coefficients all fit `i8` after division by their greatest common
/// divisor, or `None`. The scale is the gcd of the absolute nonzero milli
/// values of `h` and `J`, self-loops aside. A coefficient off the milli grid,
/// a model with no nonzero coefficient, and a quotient outside `-128..=127`
/// give `None`.
#[cfg(test)]
pub(crate) fn wide_i8_scale(graph: &IsingGraph) -> Option<i32> {
    batch_wide_i8_scale(&[graph])
}

/// The scale for the graphs of one batch, which share one scale: the gcd over
/// every graph, and every quotient must fit `i8`. A one-element slice gives
/// the scale of one graph.
pub(crate) fn batch_wide_i8_scale(graphs: &[&IsingGraph]) -> Option<i32> {
    let mut milli = Vec::new();
    for graph in graphs {
        for v in kernel_coefficients(graph) {
            milli.push(to_milli(v)?);
        }
    }
    let scale = milli.iter().fold(0_i32, |g, &m| gcd(g, m.abs()));
    if scale == 0 {
        return None;
    }
    milli
        .iter()
        .all(|&m| i8::try_from(m / scale).is_ok())
        .then_some(scale)
}

fn gcd(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// What the shared checks learn about a model. Both facts leave self-loops
/// out, since no kernel sees them.
struct Survey {
    /// The largest local field in milli, when every value is on the milli
    /// grid and the field, in units of the model's own scale, fits the wide
    /// bound. `None` means Float32. A batch runs at the common divisor of its
    /// models, and the stream forms one only while that scale still holds
    /// every field ([`WideScale::join`]).
    max_field_milli: Option<i64>,
    /// Every `h` and `J` is -1, 0 or 1. `-0.0 == 0.0`, so a negative zero
    /// counts as zero.
    unit: bool,
}

/// The largest local field `|h_i| + Σ_j |J_ij|` of the couplings a kernel
/// sees, in milli, or `None` when a coefficient is off the milli grid. The
/// caller checked every endpoint.
pub(crate) fn max_field_milli(graph: &IsingGraph) -> Option<i64> {
    let mut field = vec![0_i64; graph.h.len()];
    for (i, &h) in graph.h.iter().enumerate() {
        field[i] = i64::from(to_milli(h)?).abs();
    }
    for (&(u, v), &j) in kernel_couplings(graph) {
        let m = i64::from(to_milli(j)?).abs();
        field[u] += m;
        field[v] += m;
    }
    Some(field.into_iter().max().unwrap_or(0))
}

/// The kernel scale of a set of wide models, and their largest local field
/// in milli. Models share one batch only while that scale holds every field
/// within [`WIDE_MAX_FIELD`] units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WideScale {
    scale: i32,
    max_field: i64,
}

impl WideScale {
    /// The scale of one model, or `None` when it is not wide: a coefficient
    /// off the milli grid, or a field past the bound at its own scale.
    pub(crate) fn of(graph: &IsingGraph) -> Option<Self> {
        Self {
            scale: milli_gcd(graph)?,
            max_field: max_field_milli(graph)?,
        }
        .fits()
    }

    /// The scale of both sets together, or `None` when their shared scale,
    /// finer than either alone, leaves a field past the bound.
    pub(crate) fn join(self, other: Self) -> Option<Self> {
        Self {
            scale: gcd(self.scale, other.scale),
            max_field: self.max_field.max(other.max_field),
        }
        .fits()
    }

    /// Milli per kernel unit: the gcd, or 1000 for models whose kernel
    /// coefficients are all zero.
    pub(crate) fn scale(self) -> i32 {
        if self.scale == 0 {
            1000
        } else {
            self.scale
        }
    }

    /// Largest local field in kernel scale units.
    pub(crate) fn max_field_steps(self) -> i64 {
        self.max_field / i64::from(self.scale())
    }

    /// Every field is a whole multiple of the gcd, and 0 when the gcd is 0.
    fn fits(self) -> Option<Self> {
        (self.max_field_steps() <= i64::from(WIDE_MAX_FIELD)).then_some(self)
    }
}

/// The milli value of one wide kernel unit for a batch of wide models, or
/// `None` when the batch's shared scale leaves a local field past the wide
/// bound ([`WideScale::join`]). The stream never forms such a batch.
pub(crate) fn batch_wide_unit(graphs: &[&IsingGraph]) -> Option<i32> {
    let (first, rest) = graphs.split_first()?;
    rest.iter()
        .try_fold(WideScale::of(first)?, |joined, graph| {
            joined.join(WideScale::of(graph)?)
        })
        .map(WideScale::scale)
}

/// The refusals both classifiers share, and the facts they sort on.
fn survey(graph: &IsingGraph) -> Result<Survey, String> {
    let n = graph.h.len();
    if graph.j.len() != graph.edges.len() {
        return Err(format!(
            "{} couplings for {} edges",
            graph.j.len(),
            graph.edges.len()
        ));
    }
    for (k, &(u, v)) in graph.edges.iter().enumerate() {
        if u >= n || v >= n {
            return Err(format!("edge {k} has an endpoint outside 0..{n}"));
        }
    }
    let float_max = f64::from(f32::MAX);
    for (name, values) in [("h", &graph.h), ("J", &graph.j)] {
        for (i, &v) in values.iter().enumerate() {
            if !v.is_finite() || v.abs() > float_max {
                return Err(format!("{name}[{i}] = {v} is not a finite float32 value"));
            }
        }
    }
    let unit = kernel_coefficients(graph).all(|v| v == -1.0 || v == 0.0 || v == 1.0);
    let max_field_milli = WideScale::of(graph).map(|wide| wide.max_field);
    Ok(Survey {
        max_field_milli,
        unit,
    })
}

/// Sort `graph` onto the smallest SA or Gibbs tier that runs it exactly.
///
/// # Errors
///
/// A message naming the first node, edge or coefficient that no tier
/// represents: a non-finite value, a value past `f32::MAX`, a coupling count
/// that differs from the edge count, or an endpoint outside the node range. The caller reports it as a capacity refusal.
pub(crate) fn classify(graph: &IsingGraph) -> Result<Representation, String> {
    let survey = survey(graph)?;
    let Some(max_field) = survey.max_field_milli else {
        return Ok(Representation::Float32);
    };
    let whole_units = kernel_coefficients(graph).all(|v| v.fract() == 0.0);
    let fits_int8 = whole_units && max_field <= i64::from(INT8_MAX_FIELD_MILLI);
    Ok(match (fits_int8, survey.unit) {
        (true, true) => Representation::Binary,
        (true, false) => Representation::Int8,
        (false, _) => Representation::Wide,
    })
}

/// Sort `graph` onto the smallest MSA tier that runs it exactly.
///
/// [`Representation::Binary`] selects the unit kernel, which reads every `h`
/// and `J` by sign and never sees its magnitude. [`Representation::Wide`]
/// selects `msa_anneal_weighted`, which holds `int` coefficients in scale
/// units under the same local-field bound as the wide SA kernel. MSA has no int8 kernel,
/// so this never returns [`Representation::Int8`]. The degree bound is
/// checked separately, on the CSR, by `sampler::validate_batch`.
///
/// # Errors
///
/// The same refusals as [`classify`].
pub(crate) fn classify_msa(graph: &IsingGraph) -> Result<Representation, String> {
    let survey = survey(graph)?;
    Ok(match (survey.max_field_milli, survey.unit) {
        (None, _) => Representation::Float32,
        (Some(_), true) => Representation::Binary,
        (Some(_), false) => Representation::Wide,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use quip_solver_core::IsingGraph;

    fn pair(h: [f64; 2], j: f64) -> IsingGraph {
        IsingGraph::new(h.to_vec(), vec![j], vec![(0, 1)])
    }

    fn star(j: f64, leaves: usize) -> IsingGraph {
        IsingGraph::new(
            vec![0.0; leaves + 1],
            vec![j; leaves],
            (1..=leaves).map(|v| (0, v)).collect(),
        )
    }

    #[test]
    fn unit_models_classify_as_binary() {
        assert_eq!(
            classify(&pair([1.0, -1.0], -1.0)),
            Ok(Representation::Binary)
        );
        assert_eq!(classify(&pair([0.0, 0.0], 0.0)), Ok(Representation::Binary));
        assert_eq!(
            classify(&pair([-0.0, 0.0], -0.0)),
            Ok(Representation::Binary)
        );
        assert_eq!(
            classify_msa(&pair([1.0, -1.0], -1.0)),
            Ok(Representation::Binary)
        );
        // A unit star past the int8 field bound still runs wide today.
        assert_eq!(classify(&star(1.0, 63)), Ok(Representation::Binary));
        assert_eq!(classify(&star(1.0, 64)), Ok(Representation::Wide));
        assert_eq!(classify_msa(&star(1.0, 64)), Ok(Representation::Binary));
    }

    #[test]
    fn whole_unit_models_in_i8_range_classify_as_int8() {
        assert_eq!(classify(&pair([2.0, 0.0], 3.0)), Ok(Representation::Int8));
        assert_eq!(classify(&star(21.0, 3)), Ok(Representation::Int8));
        assert_eq!(classify(&star(22.0, 3)), Ok(Representation::Wide));
    }

    #[test]
    fn msa_never_returns_int8() {
        let graph = pair([2.0, 0.0], 3.0);
        assert_eq!(classify_msa(&graph), Ok(Representation::Wide));
        assert_eq!(classify(&graph), Ok(Representation::Int8));
    }

    #[test]
    fn whole_milli_models_classify_as_wide() {
        assert_eq!(
            classify(&pair([0.25, -0.5], 0.001)),
            Ok(Representation::Wide)
        );
        assert_eq!(
            classify(&pair([1000.0, 0.0], 1.0)),
            Ok(Representation::Wide)
        );
        assert_eq!(
            classify_msa(&pair([0.25, -0.5], 0.001)),
            Ok(Representation::Wide)
        );
        assert_eq!(
            classify_msa(&pair([0.0, 0.0], 1000.0)),
            Ok(Representation::Wide)
        );
    }

    #[test]
    fn off_grid_models_classify_as_float32() {
        assert_eq!(
            classify(&pair([0.3001, 0.0], 1.0)),
            Ok(Representation::Float32)
        );
        assert_eq!(
            classify(&pair([0.0005, 0.0], 1.0)),
            Ok(Representation::Float32)
        );
        // A nonzero value that rounds to zero milli is off the grid.
        assert_eq!(
            classify(&pair([0.0001, 0.0], 1.0)),
            Ok(Representation::Float32)
        );
        assert_eq!(
            classify_msa(&pair([0.3001, 0.0], 1.0)),
            Ok(Representation::Float32)
        );
    }

    #[test]
    fn a_field_past_the_wide_bound_is_float32() {
        // At scale 1 milli the bound is 268,435,000 milli.
        let limit_units = f64::from(WIDE_MAX_FIELD) / 1000.0;
        assert_eq!(
            classify(&pair([limit_units - 1.001, 0.0], 1.0)),
            Ok(Representation::Wide)
        );
        assert_eq!(
            classify(&pair([limit_units - 1.0, 0.0], 1.001)),
            Ok(Representation::Float32)
        );
        assert_eq!(
            classify_msa(&pair([limit_units - 1.0, 0.0], 1.001)),
            Ok(Representation::Float32)
        );
        // At scale 1000 milli the same field is 268,436 units.
        assert_eq!(
            classify(&pair([limit_units, 0.0], 1.0)),
            Ok(Representation::Wide)
        );
        // A coefficient near the `i32` milli range runs at its own scale.
        assert_eq!(
            classify_msa(&pair([2_000_000.0, 0.0], 1_000_000.0)),
            Ok(Representation::Wide)
        );
    }

    #[test]
    fn non_finite_coefficients_are_refused() {
        classify(&pair([f64::NAN, 0.0], 1.0)).unwrap_err();
        classify(&pair([0.0, 0.0], f64::INFINITY)).unwrap_err();
        classify(&pair([0.0, f64::NEG_INFINITY], 1.0)).unwrap_err();
        classify_msa(&pair([f64::NAN, 0.0], 1.0)).unwrap_err();
        classify(&pair([1e300, 0.0], 1.0)).unwrap_err();
    }

    #[test]
    fn wide_bound_matches_the_advertised_milli_limit() {
        assert_eq!(WIDE_MAX_FIELD, 268_435_000);
        assert_eq!(to_milli(268_435.001), Some(268_435_001));
        assert_eq!(to_milli(2_147_483.647), Some(i32::MAX));
        assert_eq!(to_milli(2_147_483.648), None);
        assert_eq!(to_milli(f64::NAN), None);
    }

    #[test]
    fn a_coupling_list_shorter_than_the_edges_is_refused() {
        let graph = IsingGraph::new(vec![0.0; 3], vec![1.0], vec![(0, 1), (1, 2)]);
        classify(&graph).unwrap_err();
        classify_msa(&graph).unwrap_err();
    }

    #[test]
    fn an_endpoint_outside_the_nodes_is_refused() {
        let graph = IsingGraph::new(vec![0.0; 2], vec![0.0005], vec![(0, 5)]);
        let err = classify(&graph).unwrap_err();
        assert!(err.contains("endpoint"), "{err}");
    }

    #[test]
    fn self_loops_leave_the_tier_to_the_other_coefficients() {
        // An off-grid self-loop on a unit model: no kernel sees it.
        let graph = IsingGraph::new(vec![1.0, 0.0], vec![-1.0, 2.5004], vec![(0, 1), (0, 0)]);
        assert_eq!(classify(&graph), Ok(Representation::Binary));
        assert_eq!(classify_msa(&graph), Ok(Representation::Binary));
        assert_eq!(wide_scale(&graph), Some(1000));
        assert_eq!(self_loop_offset_milli(&graph), 2_500);
        let stripped = without_self_loops(&graph).unwrap();
        assert_eq!(stripped.edges.to_vec(), vec![(0, 1)]);
        assert_eq!(stripped.j.to_vec(), vec![-1.0]);
        assert!(without_self_loops(&stripped).is_none());
        assert_eq!(self_loop_offset_milli(&stripped), 0);
        // A non-finite self-loop is still refused.
        let graph = IsingGraph::new(vec![0.0], vec![f64::NAN], vec![(0, 0)]);
        classify(&graph).unwrap_err();
    }

    #[test]
    fn a_wide_model_of_small_multiples_has_a_scale() {
        // 250 milli times {-2, 3}, and a zero.
        let graph = IsingGraph::new(
            vec![0.5, 0.0, -0.75],
            vec![0.25, -0.5],
            vec![(0, 1), (1, 2)],
        );
        assert_eq!(wide_i8_scale(&graph), Some(250));
        // The scale is the gcd, not the smallest value.
        let graph = pair([0.6, 0.0], 0.4);
        assert_eq!(wide_i8_scale(&graph), Some(200));
    }

    #[test]
    fn a_quotient_outside_i8_has_no_scale() {
        // 127 and -128 units fit; 128 does not.
        assert_eq!(wide_i8_scale(&pair([0.127, -0.128], 0.001)), Some(1));
        assert_eq!(wide_i8_scale(&pair([0.128, 0.0], 0.001)), None);
        assert_eq!(wide_i8_scale(&pair([-0.129, 0.0], 0.001)), None);
        assert_eq!(wide_i8_scale(&pair([0.0, 0.0], 300.0)), Some(300_000));
    }

    #[test]
    fn mixed_signs_share_one_scale() {
        let graph = pair([-0.25, 0.5], -0.75);
        assert_eq!(wide_i8_scale(&graph), Some(250));
    }

    #[test]
    fn whole_unit_wide_models_scale_by_1000() {
        // 64 unit bonds exceed the int8 field bound, so the model is Wide, and
        // every coefficient is one multiple of 1000 milli.
        let graph = star(1.0, 64);
        assert_eq!(classify(&graph), Ok(Representation::Wide));
        assert_eq!(wide_i8_scale(&graph), Some(1000));
    }

    #[test]
    fn a_model_without_nonzero_coefficients_or_off_grid_has_no_scale() {
        assert_eq!(wide_i8_scale(&pair([0.0, 0.0], 0.0)), None);
        assert_eq!(wide_i8_scale(&pair([0.3001, 0.0], 1.0)), None);
        assert_eq!(wide_i8_scale(&pair([f64::NAN, 0.0], 1.0)), None);
    }

    #[test]
    fn a_batch_runs_wide_while_its_shared_scale_holds_every_field() {
        let whole = pair([0.0, 0.0], 300_000.0);
        let milli = pair([0.0, 0.0], 0.001);
        assert_eq!(batch_wide_unit(&[&whole]), Some(300_000_000));
        assert_eq!(batch_wide_unit(&[&milli]), Some(1));
        // At the shared scale of 1 milli, 300,000 units pass the bound.
        assert_eq!(batch_wide_unit(&[&whole, &milli]), None);
        assert_eq!(batch_wide_unit(&[&pair([0.3001, 0.0], 1.0)]), None);
        assert_eq!(batch_wide_unit(&[&pair([0.0, 0.0], 0.0)]), Some(1000));
    }

    #[test]
    fn a_batch_shares_the_gcd_and_the_i8_bound() {
        let a = pair([0.5, 0.0], 0.5);
        let b = pair([0.75, 0.0], 0.25);
        assert_eq!(batch_wide_i8_scale(&[&a, &b]), Some(250));
        // Alone, `c` has scale 10; with `d` the shared scale is 1 and 1270 does not fit.
        let c = pair([1.27, 0.0], 0.01);
        let d = pair([0.001, 0.0], 0.0);
        assert_eq!(wide_i8_scale(&c), Some(10));
        assert_eq!(batch_wide_i8_scale(&[&c, &d]), None);
    }

    #[test]
    fn near_milli_values_take_the_exact_tier() {
        assert_eq!(to_milli(0.1 + 0.2), Some(300));
        assert_eq!(
            classify(&pair([0.1 + 0.2, 0.0], 1.0)),
            Ok(Representation::Wide)
        );
        assert_eq!(
            classify_msa(&pair([0.1 + 0.2, 0.0], 1.0)),
            Ok(Representation::Wide)
        );
    }

    #[test]
    fn to_milli_matches_cuda_at_the_tolerance_boundary() {
        // The error is compared in milli: 1e-11 milli past the step is
        // more than 4 * EPSILON * 300.
        assert_eq!(to_milli(0.300_000_000_000_01), None);
        assert_eq!(to_milli(0.1 + 0.2), Some(300));
        assert_eq!(to_milli(-0.0001), None);
        assert_eq!(to_milli(2_147_483.648), None);
    }

    #[test]
    fn wide_scales_join_while_one_scale_holds_every_field() {
        let whole = pair([0.0, 0.0], 300_000.0);
        let milli = pair([0.0, 0.0], 0.001);
        let a = WideScale::of(&whole).unwrap();
        let b = WideScale::of(&milli).unwrap();
        assert_eq!(a.scale(), 300_000_000);
        assert_eq!(b.scale(), 1);
        // Joined, the scale is 1 milli and 300,000 units pass the bound.
        assert_eq!(a.join(b), None);
        assert_eq!(a.join(a), Some(a));
        let half = pair([0.0, 0.0], 150_000.0);
        assert_eq!(
            a.join(WideScale::of(&half).unwrap()).map(WideScale::scale),
            Some(150_000_000)
        );
        assert_eq!(WideScale::of(&pair([0.3001, 0.0], 1.0)), None);
    }

    #[test]
    fn huge_self_loops_sum_without_clamping() {
        let graph = IsingGraph::new(vec![0.0, 0.0], vec![5e15, 5e15], vec![(0, 0), (1, 1)]);
        assert_eq!(
            self_loop_offset_milli(&graph),
            10_000_000_000_000_000_000_i128
        );
        assert_eq!(
            restore_device_energy(-1000, 10_000_000_000_000_000_000),
            i64::MAX
        );
        assert_eq!(restore_device_energy(-1000, -2_500), -3_500);
    }

    #[test]
    fn one_loop_per_vertex_sums_in_linear_time() {
        let n = 20_000;
        let graph = IsingGraph::new(vec![0.0; n], vec![1.5; n], (0..n).map(|v| (v, v)).collect());
        let start = std::time::Instant::now();
        assert_eq!(self_loop_offset_milli(&graph), 30_000_000);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(1),
            "{:?}",
            start.elapsed()
        );
    }

    #[test]
    fn whole_unit_models_past_268435_units_stay_integer() {
        // Node 0 holds 600,001 units, past the 268,435 units of the milli
        // bound, and the gcd of the couplings is 1000 milli.
        let graph = IsingGraph::new(
            vec![0.0; 3],
            vec![300_000.0, -300_000.0, 300_001.0],
            vec![(0, 1), (1, 2), (0, 2)],
        );
        assert_eq!(classify(&graph), Ok(Representation::Wide));
        assert_eq!(classify_msa(&graph), Ok(Representation::Wide));
        assert_eq!(wide_scale(&graph), Some(1000));
    }

    #[test]
    fn precision_maps_each_tier() {
        assert_eq!(Representation::Binary.precision(), Precision::Binary);
        assert_eq!(Representation::Int8.precision(), Precision::Int8);
        assert_eq!(Representation::Wide.precision(), Precision::Int32);
        assert_eq!(Representation::Float32.precision(), Precision::Float32);
    }
}
