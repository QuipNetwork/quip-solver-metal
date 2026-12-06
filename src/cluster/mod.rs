// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Host preparation and bounded admission for the Otsuka cluster device layout.
//!
//! Validation and the strong/weak split follow the CPU Otsuka graph contract.
//! Family contexts come from the session after canonical metadata validation.
//! Preparation performs no Metal calls; `device` runs the anneal, and
//! `sampler` routes session jobs to it.

pub mod calibrate;
pub mod device;
mod learn;
mod pick;
mod prepare;
pub mod sampler;
/// Structural score of a twisted-ice-dimer instance, for the lease pre-screen.
pub mod structure;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

pub use prepare::{
    ell_slot, DeviceLayout, PrepareError, PreparedGraph, SpinError, MAX_ELL_ENTRIES,
    MAX_PACKED_NODES,
};

/// The strong tile coupling, in milli. A tile edge between positions `a` and
/// `b` carries `STRONG_MILLI * g[a] * g[b]`.
pub const STRONG_MILLI: i32 = 1000;

/// The pair coupling, in milli.
pub const PAIR_MILLI: i32 = -1000;

/// The explicit Ising model, in milli. Energy is `sum h s + sum J s s`.
#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    /// One field per node. The kernel supports only zero fields.
    pub h_milli: &'a [i32],
    /// Each edge once, in either orientation.
    pub edges: &'a [(u32, u32)],
    /// One coupling per edge.
    pub j_milli: &'a [i32],
}

/// The motifs of a gauged-ice instance.
#[derive(Clone, Copy, Debug)]
pub struct Motifs<'a> {
    /// Four distinct nodes per tile. Tiles may share nodes but not edges.
    pub tiles: &'a [[u32; 4]],
    /// The local gauge of each tile, one sign per tile position.
    pub gauges: &'a [[i8; 4]],
    /// Node-disjoint pair edges with coupling [`PAIR_MILLI`].
    pub pairs: &'a [(u32, u32)],
}

/// How much of each strong coupling the cluster draw handles, in milli. The
/// remainder joins the weak layer, so the energy does not change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weights {
    /// The pair bond weight, `0..=1000`.
    pub pair_milli: i32,
    /// The tile bond weight, `1..=1000`.
    pub tile_milli: i32,
}

impl Weights {
    /// Every strong coupling in the cluster draw.
    pub const FULL: Self = Self {
        pair_milli: 1000,
        tile_milli: 1000,
    };

    fn is_valid(self) -> bool {
        (0..=1000).contains(&self.pair_milli) && (1..=1000).contains(&self.tile_milli)
    }
}

/// Why a model and its motifs cannot run on the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// The model has no nodes.
    Empty,
    /// A weight is outside its range.
    Weights,
    /// A field is not zero.
    Fields,
    /// The edge and coupling counts, or the tile and gauge counts, differ.
    Lengths,
    /// An edge end is out of range, the edge is a loop, or `|J| > 1000`.
    Edge {
        /// The edge position.
        index: usize,
    },
    /// The edge repeats an earlier edge.
    DuplicateEdge {
        /// The position of the repeat.
        index: usize,
    },
    /// A tile node is out of range or repeated.
    Tile {
        /// The tile position.
        tile: usize,
    },
    /// A gauge entry is not `1` or `-1`.
    Gauge {
        /// The tile position.
        tile: usize,
    },
    /// A tile edge is missing or its coupling disagrees with the gauge.
    TileCoupling {
        /// The tile position.
        tile: usize,
    },
    /// A tile edge already belongs to an earlier tile.
    TileOverlap {
        /// The tile position.
        tile: usize,
    },
    /// A pair node is out of range or taken, the pair coupling is not
    /// [`PAIR_MILLI`], or the pair edge is a tile edge.
    Pair {
        /// The pair position.
        pair: usize,
    },
    /// An edge with `|J| = 1000` belongs to no motif.
    StrongEdge {
        /// The edge position.
        index: usize,
    },
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "the model has no nodes"),
            Self::Weights => write!(
                f,
                "the pair weight must be in 0..=1000 and the tile weight in 1..=1000 milli"
            ),
            Self::Fields => write!(f, "the cluster kernel supports only zero fields"),
            Self::Lengths => write!(f, "edge, coupling, tile, or gauge counts differ"),
            Self::Edge { index } => write!(f, "edge {index} is out of range or above 1000 milli"),
            Self::DuplicateEdge { index } => write!(f, "edge {index} repeats an earlier edge"),
            Self::Tile { tile } => write!(f, "tile {tile} has an invalid or repeated node"),
            Self::Gauge { tile } => write!(f, "tile {tile} has a gauge entry that is not a sign"),
            Self::TileCoupling { tile } => {
                write!(f, "tile {tile} has an edge that does not match its gauge")
            }
            Self::TileOverlap { tile } => write!(f, "tile {tile} shares an edge with a tile"),
            Self::Pair { pair } => write!(f, "pair {pair} is not a disjoint -1000 milli edge"),
            Self::StrongEdge { index } => write!(f, "edge {index} is strong but in no motif"),
        }
    }
}

impl std::error::Error for GraphError {}

#[derive(Clone, Copy, Debug)]
struct Tile {
    nodes: [usize; 4],
    gauge: [i8; 4],
}

/// A validated gauged-ice graph split into strong and weak layers.
#[derive(Debug)]
pub struct OtsukaGraph {
    topology: Arc<Topology>,
    tiles: Vec<Tile>,
    pairs: Vec<(usize, usize)>,
    weights: Weights,
    /// The coupling of each edge of the topology.
    j: Vec<i32>,
    /// The weak layer, by edge: the coupling of a non-motif edge, or the
    /// residual of a motif edge under soft weights.
    weak: Vec<i32>,
}

/// The edge position of each unordered node pair.
type EdgeIndex = HashMap<(usize, usize), usize>;

fn key(u: usize, v: usize) -> (usize, usize) {
    (u.min(v), u.max(v))
}

fn node(id: u32, n: usize) -> Option<usize> {
    usize::try_from(id).ok().filter(|&u| u < n)
}

/// The colors of a topology and the node order they give the device.
#[derive(Debug)]
pub(crate) struct Coloring {
    /// Contiguous color offsets, including zero and the final node count.
    pub(crate) offsets: Vec<usize>,
    /// Device position to original position.
    pub(crate) device_to_original: Vec<usize>,
    /// Original position to device position.
    pub(crate) original_to_device: Vec<usize>,
}

/// The part of a model that its couplings do not change: the node count,
/// the checked edges, the edge of each node pair, and the coloring. Every
/// salt of a lease has the same topology, so [`Topology::shared`] builds it
/// once. On dimer1200 on the live Zephyr z(12, 4) graph (Apple M4 Max,
/// 2026-11-16) that took the preparation of one salt from 11.6 ms to 1.5 ms.
#[derive(Debug)]
pub struct Topology {
    n: usize,
    /// The edges as the model gives them, to recognise the topology again.
    given: Vec<(u32, u32)>,
    ends: Vec<(usize, usize)>,
    index: EdgeIndex,
    coloring: OnceLock<Coloring>,
}

impl Topology {
    /// Check the edges of an `n`-node model.
    ///
    /// # Errors
    /// The first edge that is out of range or a loop, or that repeats an
    /// earlier edge.
    pub fn new(n: usize, edges: &[(u32, u32)]) -> Result<Self, GraphError> {
        let mut ends = Vec::with_capacity(edges.len());
        let mut index = EdgeIndex::with_capacity(edges.len());
        for (at, &(u, v)) in edges.iter().enumerate() {
            let (Some(u), Some(v)) = (node(u, n), node(v, n)) else {
                return Err(GraphError::Edge { index: at });
            };
            if u == v {
                return Err(GraphError::Edge { index: at });
            }
            if index.insert(key(u, v), at).is_some() {
                return Err(GraphError::DuplicateEdge { index: at });
            }
            ends.push((u, v));
        }
        Ok(Self {
            n,
            given: edges.to_vec(),
            ends,
            index,
            coloring: OnceLock::new(),
        })
    }

    /// The topology of an `n`-node model with `edges`, from the last call
    /// when that one had the same nodes and edges.
    ///
    /// # Errors
    /// The errors of [`Self::new`].
    pub fn shared(n: usize, edges: &[(u32, u32)]) -> Result<Arc<Self>, GraphError> {
        static LAST: Mutex<Option<Arc<Topology>>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|poison| poison.into_inner());
        if let Some(topology) = last.as_ref().filter(|t| t.n == n && t.given == edges) {
            return Ok(Arc::clone(topology));
        }
        let topology = Arc::new(Self::new(n, edges)?);
        *last = Some(Arc::clone(&topology));
        Ok(topology)
    }

    /// The number of nodes.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.n
    }

    /// Both ends of each edge, in the model's edge order.
    pub(crate) fn ends(&self) -> &[(usize, usize)] {
        &self.ends
    }

    /// The greedy coloring in order of falling degree, computed on first
    /// use. It counts zero-coupling edges, as `prep.py` does.
    pub(crate) fn coloring(&self) -> &Coloring {
        self.coloring.get_or_init(|| {
            let n = self.n;
            let mut adj = vec![Vec::new(); n];
            for &(u, v) in &self.ends {
                adj[u].push(v);
                adj[v].push(u);
            }
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by_key(|&u| std::cmp::Reverse(adj[u].len()));
            let mut color = vec![usize::MAX; n];
            let mut seen = vec![usize::MAX; n];
            for u in order {
                for &v in &adj[u] {
                    if color[v] != usize::MAX {
                        seen[color[v]] = u;
                    }
                }
                color[u] = seen.iter().position(|&mark| mark != u).unwrap_or(0);
            }
            let mut device_to_original: Vec<_> = (0..n).collect();
            device_to_original.sort_by_key(|&u| color[u]);
            let mut offsets = vec![0; color.iter().max().copied().unwrap_or(0) + 2];
            let mut original_to_device = vec![0; n];
            for (new, &old) in device_to_original.iter().enumerate() {
                original_to_device[old] = new;
                offsets[color[old] + 1] += 1;
            }
            for c in 1..offsets.len() {
                offsets[c] += offsets[c - 1];
            }
            Coloring {
                offsets,
                device_to_original,
                original_to_device,
            }
        })
    }
}

/// The first coupling above [`STRONG_MILLI`] in size.
fn coupling_fault(j_milli: &[i32]) -> Option<usize> {
    j_milli
        .iter()
        .position(|j| !(-STRONG_MILLI..=STRONG_MILLI).contains(j))
}

/// Check each tile and mark its edges in `strong`.
fn check_tiles(
    motifs: &Motifs<'_>,
    n: usize,
    j: &[i32],
    index: &EdgeIndex,
    strong: &mut [bool],
) -> Result<Vec<Tile>, GraphError> {
    let mut tiles = Vec::with_capacity(motifs.tiles.len());
    for (tile, (ids, &gauge)) in motifs.tiles.iter().zip(motifs.gauges).enumerate() {
        let mut nodes = [0; 4];
        for (slot, &id) in nodes.iter_mut().zip(ids) {
            *slot = node(id, n).ok_or(GraphError::Tile { tile })?;
        }
        if (0..4).any(|a| (a + 1..4).any(|b| nodes[a] == nodes[b])) {
            return Err(GraphError::Tile { tile });
        }
        if gauge.iter().any(|&g| g != 1 && g != -1) {
            return Err(GraphError::Gauge { tile });
        }
        for a in 0..4 {
            for b in a + 1..4 {
                let want = STRONG_MILLI * i32::from(gauge[a] * gauge[b]);
                let at = *index
                    .get(&key(nodes[a], nodes[b]))
                    .ok_or(GraphError::TileCoupling { tile })?;
                if j[at] != want {
                    return Err(GraphError::TileCoupling { tile });
                }
                if std::mem::replace(&mut strong[at], true) {
                    return Err(GraphError::TileOverlap { tile });
                }
            }
        }
        tiles.push(Tile { nodes, gauge });
    }
    Ok(tiles)
}

/// Check each pair and mark its edge in `strong`.
fn check_pairs(
    motifs: &Motifs<'_>,
    n: usize,
    j: &[i32],
    index: &EdgeIndex,
    strong: &mut [bool],
) -> Result<Vec<(usize, usize)>, GraphError> {
    let mut taken = vec![false; n];
    let mut pairs = Vec::with_capacity(motifs.pairs.len());
    for (pair, &(u, v)) in motifs.pairs.iter().enumerate() {
        let bad = GraphError::Pair { pair };
        let (Some(u), Some(v)) = (node(u, n), node(v, n)) else {
            return Err(bad);
        };
        if u == v || taken[u] || taken[v] {
            return Err(bad);
        }
        let at = *index.get(&key(u, v)).ok_or(bad)?;
        if j[at] != PAIR_MILLI || std::mem::replace(&mut strong[at], true) {
            return Err(bad);
        }
        taken[u] = true;
        taken[v] = true;
        pairs.push((u, v));
    }
    Ok(pairs)
}

impl OtsukaGraph {
    /// Validate `model` against `motifs` and split its couplings.
    ///
    /// # Errors
    ///
    /// Returns the first validation error before any sampling work.
    pub fn new(
        model: &Model<'_>,
        motifs: &Motifs<'_>,
        weights: Weights,
    ) -> Result<Self, GraphError> {
        let n = model.h_milli.len();
        Self::check_shape(
            n,
            model.h_milli,
            model.edges.len(),
            model.j_milli,
            motifs,
            weights,
        )?;
        // An edge fault and a coupling fault are reported in edge order, and
        // the coupling fault first on the same edge.
        let coupling = coupling_fault(model.j_milli);
        let topology = Topology::new(n, model.edges).map_err(|error| {
            let at = match error {
                GraphError::Edge { index } | GraphError::DuplicateEdge { index } => index,
                _ => usize::MAX,
            };
            match coupling {
                Some(index) if index <= at => GraphError::Edge { index },
                _ => error,
            }
        })?;
        Self::on(
            Arc::new(topology),
            model.h_milli,
            model.j_milli,
            motifs,
            weights,
        )
    }

    /// The checks that come before the edges: nodes, weights, fields, and
    /// array lengths.
    fn check_shape(
        n: usize,
        h_milli: &[i32],
        edges: usize,
        j_milli: &[i32],
        motifs: &Motifs<'_>,
        weights: Weights,
    ) -> Result<(), GraphError> {
        if n == 0 {
            return Err(GraphError::Empty);
        }
        if !weights.is_valid() {
            return Err(GraphError::Weights);
        }
        if h_milli.iter().any(|&h| h != 0) {
            return Err(GraphError::Fields);
        }
        if edges != j_milli.len() || motifs.tiles.len() != motifs.gauges.len() {
            return Err(GraphError::Lengths);
        }
        Ok(())
    }

    /// [`Self::new`] on a checked topology: `h_milli` has one field per node
    /// of `topology` and `j_milli` one coupling per edge.
    ///
    /// # Errors
    ///
    /// Returns the first validation error before any sampling work, and
    /// [`GraphError::Lengths`] when `h_milli` does not match the topology.
    pub fn on(
        topology: Arc<Topology>,
        h_milli: &[i32],
        j_milli: &[i32],
        motifs: &Motifs<'_>,
        weights: Weights,
    ) -> Result<Self, GraphError> {
        let n = topology.n;
        Self::check_shape(n, h_milli, topology.ends.len(), j_milli, motifs, weights)?;
        if h_milli.len() != n {
            return Err(GraphError::Lengths);
        }
        if let Some(index) = coupling_fault(j_milli) {
            return Err(GraphError::Edge { index });
        }
        let mut strong = vec![false; j_milli.len()];
        let tiles = check_tiles(motifs, n, j_milli, &topology.index, &mut strong)?;
        let pairs = check_pairs(motifs, n, j_milli, &topology.index, &mut strong)?;
        let mut weak = vec![0; j_milli.len()];
        for (at, (&j, &is_strong)) in j_milli.iter().zip(&strong).enumerate() {
            if is_strong {
                continue;
            }
            if j.abs() >= STRONG_MILLI {
                return Err(GraphError::StrongEdge { index: at });
            }
            weak[at] = j;
        }
        // The edge lookups below succeeded in the checks above.
        let pair_residual = weights.pair_milli - 1000;
        if pair_residual != 0 {
            for &(u, v) in &pairs {
                if let Some(&at) = topology.index.get(&key(u, v)) {
                    weak[at] = pair_residual;
                }
            }
        }
        let tile_residual = 1000 - weights.tile_milli;
        if tile_residual != 0 {
            for tile in &tiles {
                for a in 0..4 {
                    for b in a + 1..4 {
                        if let Some(&at) = topology.index.get(&key(tile.nodes[a], tile.nodes[b])) {
                            weak[at] = tile_residual * i32::from(tile.gauge[a] * tile.gauge[b]);
                        }
                    }
                }
            }
        }
        Ok(Self {
            topology,
            tiles,
            pairs,
            weights,
            j: j_milli.to_vec(),
            weak,
        })
    }

    /// The number of nodes.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.topology.n
    }

    /// The model energy of `s`, in milli.
    #[must_use]
    pub fn energy(&self, s: &[i8]) -> i64 {
        self.topology
            .ends
            .iter()
            .zip(&self.j)
            .map(|(&(u, v), &j)| i64::from(j) * i64::from(s[u] * s[v]))
            .sum()
    }

    /// The energy of the strong layer at the graph's weights, in milli.
    #[must_use]
    pub fn strong_energy(&self, s: &[i8]) -> i64 {
        let tile_milli = i64::from(self.weights.tile_milli);
        let tiles: i64 = self
            .tiles
            .iter()
            .map(|tile| {
                let q: i64 = (0..4)
                    .map(|k| i64::from(tile.gauge[k] * s[tile.nodes[k]]))
                    .sum();
                tile_milli * (q * q - 4) / 2
            })
            .sum();
        let pairs: i64 = self
            .pairs
            .iter()
            .map(|&(u, v)| i64::from(self.weights.pair_milli) * i64::from(s[u] * s[v]))
            .sum();
        tiles - pairs
    }

    /// The energy of the weak layer, in milli: the model energy less the
    /// strong layer.
    #[must_use]
    pub fn weak_energy(&self, s: &[i8]) -> i64 {
        self.energy(s) - self.strong_energy(s)
    }
}
