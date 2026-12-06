// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! A structural score of a twisted-ice-dimer instance, from its canonical
//! couplings alone, with no anneal. Port of `score` in the CUDA
//! `src/cluster/screen_lease.rs` (quip-solver-cuda PR 3).
//!
//! The score is a weighted sum of four parts, and lower is better:
//!
//! - `free`: nodes in no tile and no dimer pair.
//! - `tiled_pairs`: dimer pairs whose two ends are both tiled.
//! - `f_mean`: the sum over tiles of the mean weak energy inside the tile
//!   over its six ice states, in units.
//! - `m2`: the same mean for weak couplings between two tiles that share a
//!   variable, in units.
//!
//! The CUDA weights [`DEFAULT_WEIGHTS`] were fitted on 304 winning Aglais
//! twisted-ice instances against 2,000 random salts.

use quip_solver_metal::cluster::Model;

/// Frozen copy of the sampler's running statistics for the funnel benchmark.
/// Both scorer variants use the same update, mutex, warmup and cutoff.
#[cfg(feature = "measurements")]
#[derive(Default)]
pub(crate) struct ScreenStats {
    key: (usize, usize, usize),
    seen: u64,
    mean: f64,
    var: f64,
}

#[cfg(feature = "measurements")]
impl ScreenStats {
    pub(crate) fn score(&mut self, key: (usize, usize, usize), median: i64) -> (f64, u64) {
        if key != self.key {
            *self = Self {
                key,
                ..Self::default()
            };
        }
        let x = median as f64;
        let sd = self.var.sqrt();
        let z = if self.seen > 1 && sd > 0.0 {
            (x - self.mean) / sd
        } else {
            0.0
        };
        let seen = self.seen;
        self.seen += 1;
        let rate = 1.0 / (self.seen as f64).min(4096.0);
        let d = x - self.mean;
        self.mean += rate * d;
        self.var = (1.0 - rate) * (self.var + rate * d * d);
        (z, seen)
    }
}

/// Score weights of `free`, `tiled_pairs`, `f_mean` and `m2`, fitted by the
/// CUDA miner.
#[cfg(feature = "measurements")]
pub(crate) const DEFAULT_WEIGHTS: [f64; 4] = [1.0, 0.773, 20.8, 22.2];

/// A strong (tile or pair) coupling in milli.
const fn strong(w: i32) -> bool {
    w == 1000 || w == -1000
}

/// Compressed symmetric adjacency: the neighbours of `u`, with the
/// coupling to each, are `adj[off[u]..off[u + 1]]`.
fn adjacency(
    n: usize,
    edges: impl Iterator<Item = (usize, usize, i32)> + Clone,
) -> (Vec<usize>, Vec<(usize, i32)>) {
    let mut off = vec![0usize; n + 1];
    for (u, v, _) in edges.clone() {
        off[u + 1] += 1;
        off[v + 1] += 1;
    }
    for u in 0..n {
        off[u + 1] += off[u];
    }
    let mut pos: Vec<usize> = off[..n].to_vec();
    let mut adj = vec![(0usize, 0i32); off[n]];
    for (u, v, w) in edges {
        adj[pos[u]] = (v, w);
        pos[u] += 1;
        adj[pos[v]] = (u, w);
        pos[v] += 1;
    }
    (off, adj)
}

/// The four structural parts of one instance, and its all-up energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Structure {
    /// Nodes in no tile and no dimer pair.
    pub free: usize,
    /// Dimer pairs between two tiled nodes.
    pub tiled_pairs: usize,
    /// Sum over tiles of the mean weak energy inside the tile over its six
    /// ice states, in units.
    pub f_mean: f64,
    /// Sum of the mean weak energy between tiles that share a variable, in
    /// units.
    pub m2: f64,
    /// Energy of the state with every spin up, in milli: the sum of every
    /// field and coupling. A screened-out salt reports it.
    pub all_up_milli: i64,
}

impl Structure {
    /// The weighted sum of the four parts; lower is better.
    #[cfg(feature = "measurements")]
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "node counts are far below 2^52")]
    pub(crate) fn score(&self, weights: &[f64; 4]) -> f64 {
        weights[0] * self.free as f64
            + weights[1] * self.tiled_pairs as f64
            + weights[2] * self.f_mean
            + weights[3] * self.m2
    }

    /// Find the tiles and pairs of `model` and sum its weak couplings
    /// against them. A strong edge is a tile edge when it lies in a K4 of
    /// strong edges; every other strong edge is a dimer pair.
    #[must_use]
    pub(crate) fn of(model: Model<'_>) -> Self {
        Self::calculate::<false>(model).0
    }

    #[cfg(feature = "measurements")]
    pub(crate) fn profiled(model: Model<'_>) -> (Self, [u128; 5]) {
        Self::calculate::<true>(model)
    }

    fn calculate<const PROFILE: bool>(model: Model<'_>) -> (Self, [u128; 5]) {
        let clock = || PROFILE.then(std::time::Instant::now);
        let elapsed =
            |start: Option<std::time::Instant>| start.map_or(0, |t| t.elapsed().as_nanos());
        let start = clock();
        let n = model.h_milli.len();
        let edges = model.edges;
        let j = model.j_milli;
        let (off, adj) = adjacency(
            n,
            edges
                .iter()
                .zip(j)
                .filter(|&(_, &w)| strong(w))
                .map(|(&(u, v), &w)| (u as usize, v as usize, w)),
        );
        let around = |u: usize| adj[off[u]..off[u + 1]].iter().copied();
        // The strong coupling between `a` and `b`, or 0.
        let strong_j =
            |a: usize, b: usize| -> i32 { around(a).find(|&(x, _)| x == b).map_or(0, |(_, w)| w) };

        let mut partner = vec![usize::MAX; n];
        let adjacency_ns = elapsed(start);
        let start = clock();
        let mut tiled = vec![false; n];
        let mut mark = vec![usize::MAX; n];
        let mut common: Vec<usize> = Vec::with_capacity(16);
        for u in 0..n {
            for (v, _) in around(u) {
                mark[v] = u;
            }
            for (v, _) in around(u) {
                if v < u {
                    continue;
                }
                common.clear();
                common.extend(around(v).map(|(x, _)| x).filter(|&x| mark[x] == u));
                let in_tile = common
                    .iter()
                    .enumerate()
                    .any(|(a, &x)| common[a + 1..].iter().any(|&y| strong_j(x, y) != 0));
                if in_tile {
                    tiled[u] = true;
                    tiled[v] = true;
                } else {
                    partner[u] = v;
                    partner[v] = u;
                }
            }
        }
        let paired = |u: usize| partner[u] != usize::MAX;
        let free = (0..n).filter(|&u| !tiled[u] && !paired(u)).count();
        let tiled_pairs = (0..n)
            .filter(|&u| paired(u) && partner[u] > u && tiled[u] && tiled[partner[u]])
            .count();

        // Pair partners are one variable: `rep` maps a node to the lower end
        let pairs_ns = elapsed(start);
        let start = clock();
        // of its pair.
        let rep = |u: usize| {
            if paired(u) && partner[u] < u {
                partner[u]
            } else {
                u
            }
        };
        // Each tile as its four variables and the sign of each in the tile's
        // gauge: an ice state has two of the four gauge-signed spins up.
        let mut tiles: Vec<([usize; 4], [f64; 4])> = Vec::with_capacity(n / 2);
        let mut up: Vec<usize> = Vec::with_capacity(16);
        for u in (0..n).filter(|&u| tiled[u]) {
            up.clear();
            up.extend(around(u).map(|(x, _)| x).filter(|&x| x > u));
            for a in 0..up.len() {
                for b in a + 1..up.len() {
                    if strong_j(up[a], up[b]) == 0 {
                        continue;
                    }
                    for c in b + 1..up.len() {
                        if strong_j(up[a], up[c]) != 0 && strong_j(up[b], up[c]) != 0 {
                            let g = |k: usize| if strong_j(u, k) > 0 { 1.0 } else { -1.0 };
                            tiles.push((
                                [rep(u), rep(up[a]), rep(up[b]), rep(up[c])],
                                [1.0, g(up[a]), g(up[b]), g(up[c])],
                            ));
                        }
                    }
                }
            }
        }
        // Weak couplings between variables; pair partners are one variable,
        let tiles_ns = elapsed(start);
        let start = clock();
        // so two couplings between the same variables add up.
        let (weak_off, weak) = adjacency(
            n,
            edges
                .iter()
                .zip(j)
                .filter(|&(_, &w)| !strong(w))
                .map(|(&(u, v), &w)| (rep(u as usize), rep(v as usize), w))
                .filter(|&(a, b, _)| a != b),
        );
        let wget = |a: usize, b: usize| -> f64 {
            weak[weak_off[a]..weak_off[a + 1]]
                .iter()
                .filter(|&&(x, _)| x == b)
                .map(|&(_, w)| f64::from(w))
                .sum()
        };

        // Over the six ice states of a tile, the product of two of its
        // gauge-signed spins averages -1/3.
        let mut f_mean = 0.0;
        // Up to four tile memberships per variable: (tile, position).
        let mut count = vec![0u8; n];
        let mut member = vec![[(0u32, 0u8); 4]; n];
        for (t, (r, g)) in tiles.iter().enumerate() {
            for a in 0..4 {
                let c = usize::from(count[r[a]]);
                if c < 4 {
                    member[r[a]][c] = (t as u32, a as u8);
                    count[r[a]] += 1;
                }
                for b in a + 1..4 {
                    f_mean -= wget(r[a], r[b]) * g[a] * g[b] / 3.0;
                }
            }
        }
        // Between two tiles that share a variable, a spin of each other than
        let weak_ns = elapsed(start);
        let start = clock();
        // the shared one correlates as (-1/3)^2 = 1/9 through it.
        let mut m2 = 0.0;
        for w in 0..n {
            let c = usize::from(count[w]);
            for i1 in 0..c {
                for i2 in i1 + 1..c {
                    let (t1, a1) = member[w][i1];
                    let (t2, a2) = member[w][i2];
                    if t1 == t2 {
                        continue;
                    }
                    let (r1, g1) = &tiles[t1 as usize];
                    let (r2, g2) = &tiles[t2 as usize];
                    let gw = g1[usize::from(a1)] * g2[usize::from(a2)];
                    for x in (0..4).filter(|&x| x != usize::from(a1)) {
                        for y in (0..4).filter(|&y| y != usize::from(a2)) {
                            m2 += wget(r1[x], r2[y]) * g1[x] * gw * g2[y] / 9.0;
                        }
                    }
                }
            }
        }
        let all_up_milli = model.h_milli.iter().chain(j).map(|&w| i64::from(w)).sum();
        (
            Self {
                free,
                tiled_pairs,
                f_mean: f_mean / 1000.0,
                m2: m2 / 1000.0,
                all_up_milli,
            },
            [adjacency_ns, pairs_ns, tiles_ns, weak_ns, elapsed(start)],
        )
    }
}
