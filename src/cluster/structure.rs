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
//! The CUDA weights [`DEFAULT_WEIGHTS`](crate::cluster::structure::DEFAULT_WEIGHTS) were fitted on 304 winning Aglais
//! twisted-ice instances against 2,000 random salts.

use super::Model;
use std::sync::{Arc, Mutex};

/// Score weights of `free`, `tiled_pairs`, `f_mean` and `m2`, fitted by the
/// CUDA miner.
pub const DEFAULT_WEIGHTS: [f64; 4] = [1.0, 0.773, 20.8, 22.2];

/// A strong (tile or pair) coupling in milli.
const fn strong(w: i32) -> bool {
    w == 1000 || w == -1000
}

// Each worker retains only its last topology and scratch buffers. Comparing
// every edge also handles a new lease with the same dimensions.
std::thread_local! {
    static SCORER: std::cell::RefCell<Option<Scorer>> = const { std::cell::RefCell::new(None) };
}

struct Clique {
    nodes: [usize; 4],
    edges: [usize; 6],
}

/// A reusable, symmetric sparse matrix of collapsed weak couplings.
struct WeakTable {
    keys: Vec<u64>,
    values: Vec<f64>,
    shift: u32,
}

impl WeakTable {
    fn new(edges: usize) -> Self {
        let capacity = edges.saturating_mul(2).max(2).next_power_of_two();
        Self {
            keys: vec![u64::MAX; capacity],
            values: vec![0.0; capacity],
            shift: 64 - capacity.trailing_zeros(),
        }
    }

    fn key(a: usize, b: usize) -> u64 {
        ((a.min(b) as u64) << 32) | b.max(a) as u64
    }

    fn bucket(&self, key: u64) -> usize {
        let mixed = (key >> 32).wrapping_mul(0x9e37_79b9) ^ (key & 0xffff_ffff);
        (mixed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift) as usize
    }

    fn add(&mut self, a: usize, b: usize, weight: i32) {
        let key = Self::key(a, b);
        let mut at = self.bucket(key);
        loop {
            if self.keys[at] == u64::MAX {
                self.keys[at] = key;
                self.values[at] = f64::from(weight);
                return;
            }
            if self.keys[at] == key {
                self.values[at] += f64::from(weight);
                return;
            }
            at = (at + 1) & (self.keys.len() - 1);
        }
    }

    fn get(&self, a: usize, b: usize) -> f64 {
        let key = Self::key(a, b);
        let mut at = self.bucket(key);
        loop {
            if self.keys[at] == key {
                return self.values[at];
            }
            if self.keys[at] == u64::MAX {
                return 0.0;
            }
            at = (at + 1) & (self.keys.len() - 1);
        }
    }
}

#[derive(Clone)]
struct Topology {
    nodes: usize,
    edges: Arc<[(u32, u32)]>,
    cliques: Arc<[Clique]>,
    pair_order: Arc<[usize]>,
}

impl Topology {
    fn cached(nodes: usize, edges: &[(u32, u32)]) -> Self {
        // Retain one topology across leases. Existing workers keep their own
        // Arc references if a different topology replaces the shared entry.
        static LAST: Mutex<Option<Topology>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|poison| poison.into_inner());
        let topology = last.get_or_insert_with(|| Self::new(nodes, edges));
        if topology.nodes != nodes || topology.edges.as_ref() != edges {
            *topology = Self::new(nodes, edges);
        }
        topology.clone()
    }

    fn new(nodes: usize, edges: &[(u32, u32)]) -> Self {
        let mut adj = vec![Vec::new(); nodes];
        for (at, &(u, v)) in edges.iter().enumerate() {
            adj[u as usize].push((v as usize, at));
            adj[v as usize].push((u as usize, at));
        }
        let edge = |a: usize, b: usize| adj[a].iter().find(|&&(v, _)| v == b).map(|&(_, at)| at);
        let mut cliques = Vec::new();
        let mut pair_order = Vec::with_capacity(edges.len());
        for (u, around) in adj.iter().enumerate() {
            let up: Vec<_> = around.iter().copied().filter(|&(v, _)| v > u).collect();
            pair_order.extend(up.iter().map(|&(_, at)| at));
            for (a, &(v, uv)) in up.iter().enumerate() {
                for (b, &(w, uw)) in up.iter().enumerate().skip(a + 1) {
                    let Some(vw) = edge(v, w) else { continue };
                    for &(x, ux) in &up[b + 1..] {
                        if let (Some(vx), Some(wx)) = (edge(v, x), edge(w, x)) {
                            cliques.push(Clique {
                                nodes: [u, v, w, x],
                                edges: [uv, uw, ux, vw, vx, wx],
                            });
                        }
                    }
                }
            }
        }
        Self {
            nodes,
            edges: edges.into(),
            cliques: cliques.into(),
            pair_order: pair_order.into(),
        }
    }
}

struct Scorer {
    nodes: usize,
    edges: Arc<[(u32, u32)]>,
    cliques: Arc<[Clique]>,
    pair_order: Arc<[usize]>,
    tile_edge: Vec<bool>,
    tiled: Vec<bool>,
    partner: Vec<usize>,
    tiles: Vec<([usize; 4], [f64; 4])>,
    count: Vec<usize>,
    member: Vec<[(usize, usize); 4]>,
    weak: Option<WeakTable>,
    correlation: Vec<[(u32, i32); 12]>,
    row: Vec<i32>,
    weak_start: Vec<usize>,
    weak_cursor: Vec<usize>,
    weak_edges: Vec<(u32, i32)>,
}

impl Scorer {
    fn new(nodes: usize, edges: &[(u32, u32)]) -> Self {
        let topology = Topology::cached(nodes, edges);
        Self {
            nodes,
            edges: topology.edges,
            cliques: topology.cliques,
            pair_order: topology.pair_order,
            tile_edge: vec![false; edges.len()],
            tiled: vec![false; nodes],
            partner: vec![usize::MAX; nodes],
            tiles: Vec::with_capacity(nodes / 2),
            count: vec![0; nodes],
            member: vec![[(0, 0); 4]; nodes],
            weak: None,
            correlation: vec![[(0, 0); 12]; nodes],
            row: vec![0; nodes],
            weak_start: vec![0; nodes + 1],
            weak_cursor: vec![0; nodes],
            weak_edges: vec![(0, 0); edges.len()],
        }
    }

    /// C[a,b] sums the gauge products of tiles containing a and b. The
    /// intra-tile fit is -J.C/3. The cross-tile fit is J.(C*C - 2C)/9:
    /// the two other vertices of each tile contribute the removed 2C.
    /// With weak weights divisible by nine, every original term is an exact
    /// integer, so regrouping preserves even cancellation to zero.
    fn integer_fits(&mut self, j: &[i32]) -> Option<(f64, f64)> {
        // Four memberships give at most 12 entries per row and 48 in a row
        // product. This bound keeps every partial sum below 2^53 as well as
        // i64::MAX, including the original floating-point partial sums.
        if self.edges.len() > u32::MAX as usize
            || j.iter()
                .any(|&w| !strong(w) && (w % 9 != 0 || w.unsigned_abs() > 1000))
        {
            return None;
        }
        for (r, g) in &self.tiles {
            for a in 0..4 {
                if r[a + 1..].contains(&r[a]) {
                    return None;
                }
                let count = self.count[r[a]];
                if count == 4 {
                    return None;
                }
                self.count[r[a]] += 1;
                for (at, b) in (3 * count..).zip((0..4).filter(|&b| b != a)) {
                    self.correlation[r[a]][at] = (r[b] as u32, if g[a] == g[b] { 1 } else { -1 });
                }
            }
        }
        self.weak_start.fill(0);
        let pair = |u: u32, v: u32| {
            let a = self.partner[u as usize].min(u as usize);
            let b = self.partner[v as usize].min(v as usize);
            (a.min(b), a.max(b))
        };
        for (&(u, v), &weight) in self.edges.iter().zip(j) {
            if !strong(weight) {
                let (a, b) = pair(u, v);
                if a != b {
                    self.weak_start[a + 1] += 1;
                }
            }
        }
        for a in 0..self.nodes {
            self.weak_start[a + 1] += self.weak_start[a];
        }
        self.weak_cursor
            .copy_from_slice(&self.weak_start[..self.nodes]);
        for (&(u, v), &weight) in self.edges.iter().zip(j) {
            if !strong(weight) {
                let (a, b) = pair(u, v);
                if a != b {
                    self.weak_edges[self.weak_cursor[a]] = (b as u32, weight);
                    self.weak_cursor[a] += 1;
                }
            }
        }
        let (mut f, mut m) = (0i64, 0i64);
        for a in 0..self.nodes {
            if self.count[a] == 0 {
                continue;
            }
            for &(w, sign) in &self.correlation[a][..3 * self.count[a]] {
                self.row[w as usize] += sign;
            }
            for &(b, weight) in &self.weak_edges[self.weak_start[a]..self.weak_start[a + 1]] {
                let b = b as usize;
                let direct = self.row[b];
                let mut through = 0;
                for &(w, sign) in &self.correlation[b][..3 * self.count[b]] {
                    through += self.row[w as usize] * sign;
                }
                f -= i64::from(weight) * i64::from(direct);
                m += i64::from(weight) * i64::from(through - 2 * direct);
            }
            for &(w, _) in &self.correlation[a][..3 * self.count[a]] {
                self.row[w as usize] = 0;
            }
        }
        Some(((f / 3) as f64 / 1000.0, (m / 9) as f64 / 1000.0))
    }

    fn score(&mut self, model: Model<'_>) -> Structure {
        let j = model.j_milli;
        self.tile_edge.fill(false);
        self.tiled.fill(false);
        self.partner.fill(usize::MAX);
        self.count.fill(0);
        self.tiles.clear();
        // Enumerate in the same order as the original strong-adjacency walk:
        // root node, then neighbours in input edge order.
        for clique in self.cliques.iter() {
            if clique.edges.iter().all(|&at| strong(j[at])) {
                for &at in &clique.edges {
                    self.tile_edge[at] = true;
                }
                for &u in &clique.nodes {
                    self.tiled[u] = true;
                }
                let sign = |at: usize| if j[at] > 0 { 1.0 } else { -1.0 };
                self.tiles.push((
                    clique.nodes,
                    [
                        1.0,
                        sign(clique.edges[0]),
                        sign(clique.edges[1]),
                        sign(clique.edges[2]),
                    ],
                ));
            }
        }
        for &at in self.pair_order.iter() {
            if strong(j[at]) && !self.tile_edge[at] {
                let (u, v) = self.edges[at];
                self.partner[u as usize] = v as usize;
                self.partner[v as usize] = u as usize;
            }
        }
        self.finish(model)
    }

    fn finish(&mut self, model: Model<'_>) -> Structure {
        let j = model.j_milli;
        let free = (0..self.nodes)
            .filter(|&u| !self.tiled[u] && self.partner[u] == usize::MAX)
            .count();
        let tiled_pairs = (0..self.nodes)
            .filter(|&u| {
                let v = self.partner[u];
                v != usize::MAX && v > u && self.tiled[u] && self.tiled[v]
            })
            .count();
        let rep = |u: usize| self.partner[u].min(u);
        for (r, _) in &mut self.tiles {
            *r = r.map(rep);
        }
        let all_up_milli = model.h_milli.iter().chain(j).map(|&w| i64::from(w)).sum();
        if let Some((f_mean, m2)) = self.integer_fits(j) {
            return Structure {
                free,
                tiled_pairs,
                f_mean,
                m2,
                all_up_milli,
            };
        }
        self.count.fill(0);
        let weak = self
            .weak
            .get_or_insert_with(|| WeakTable::new(self.edges.len()));
        weak.keys.fill(u64::MAX);
        let rep = |u: usize| self.partner[u].min(u);
        for (&(u, v), &weight) in self.edges.iter().zip(j) {
            if !strong(weight) {
                let (a, b) = (rep(u as usize), rep(v as usize));
                if a != b {
                    weak.add(a, b, weight);
                }
            }
        }
        let mut f_mean = 0.0;
        for (t, (r, g)) in self.tiles.iter().enumerate() {
            for a in 0..4 {
                let c = self.count[r[a]];
                if c < 4 {
                    self.member[r[a]][c] = (t, a);
                    self.count[r[a]] += 1;
                }
                for b in a + 1..4 {
                    f_mean -= weak.get(r[a], r[b]) * g[a] * g[b] / 3.0;
                }
            }
        }
        let mut m2 = 0.0;
        for w in 0..self.nodes {
            let c = self.count[w];
            for i1 in 0..c {
                for i2 in i1 + 1..c {
                    let (t1, a1) = self.member[w][i1];
                    let (t2, a2) = self.member[w][i2];
                    if t1 == t2 {
                        continue;
                    }
                    let (r1, g1) = &self.tiles[t1];
                    let (r2, g2) = &self.tiles[t2];
                    let gw = g1[a1] * g2[a2];
                    for x in (0..4).filter(|&x| x != a1) {
                        for y in (0..4).filter(|&y| y != a2) {
                            m2 += weak.get(r1[x], r2[y]) * g1[x] * gw * g2[y] / 9.0;
                        }
                    }
                }
            }
        }
        Structure {
            free,
            tiled_pairs,
            f_mean: f_mean / 1000.0,
            m2: m2 / 1000.0,
            all_up_milli,
        }
    }
}

/// The four structural parts of one instance, and its all-up energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Structure {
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
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "node counts are far below 2^52")]
    pub fn score(&self, weights: &[f64; 4]) -> f64 {
        weights[0] * self.free as f64
            + weights[1] * self.tiled_pairs as f64
            + weights[2] * self.f_mean
            + weights[3] * self.m2
    }

    /// Find strong-edge cliques and pairs, then sum the weak fits.
    /// Workers share the last topology and retain private scratch storage.
    #[must_use]
    pub fn of(model: Model<'_>) -> Self {
        SCORER.with_borrow_mut(|cache| {
            let scorer = cache.get_or_insert_with(|| Scorer::new(model.h_milli.len(), model.edges));
            if scorer.nodes != model.h_milli.len() || scorer.edges.as_ref() != model.edges {
                *scorer = Scorer::new(model.h_milli.len(), model.edges);
            }
            scorer.score(model)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Structure, DEFAULT_WEIGHTS};
    use crate::cluster::Model;

    #[test]
    #[ignore = "inspect the scorer cache and integer path on a replay"]
    #[expect(clippy::print_stderr, reason = "requested performance measurements")]
    fn profile_cached_score() {
        use quip_solver_core::ising_generators::ice::TWISTED_DIMER_V1;
        use std::time::Instant;
        let path = std::env::var("SCREENPERF_REPLAY").unwrap();
        let replay =
            crate::cluster::calibrate::Replay::parse(&std::fs::read_to_string(path).unwrap())
                .unwrap();
        let nonces: Vec<_> = replay.winners.iter().map(|w| w.nonce).collect();
        let instances = quip_solver_conformance::families::export_instances(
            &TWISTED_DIMER_V1,
            &replay.params,
            &replay.topology,
            &nonces,
        )
        .unwrap();
        for inst in instances.into_iter().take(4) {
            let inst = inst.unwrap();
            let model = Model {
                h_milli: inst.h(),
                edges: inst.edges(),
                j_milli: inst.j(),
            };
            let start = Instant::now();
            let mut scorer = super::Scorer::new(inst.h().len(), inst.edges());
            let cold = start.elapsed();
            let start = Instant::now();
            let score = scorer.score(model);
            let full = start.elapsed();
            scorer.count.fill(0);
            let start = Instant::now();
            let fits = scorer.integer_fits(inst.j());
            eprintln!("cliques={} tiles={} cold_ms={:.4} score_ms={:.4} integer_ms={:.4} integer={fits:?} score={score:?}", scorer.cliques.len(), scorer.tiles.len(), cold.as_secs_f64()*1000.0, full.as_secs_f64()*1000.0, start.elapsed().as_secs_f64()*1000.0);
        }
    }

    /// One K4 tile on nodes 0..4 with gauge `[1, 1, -1, 1]`, a dimer pair
    /// 4-5 off the tile, one free node 6, and weak couplings 1-4 and 2-6.
    fn small() -> (Vec<i32>, Vec<(u32, u32)>, Vec<i32>) {
        let g = [1, 1, -1, 1];
        let mut edges = Vec::new();
        let mut j = Vec::new();
        for a in 0..4_u32 {
            for b in a + 1..4 {
                edges.push((a, b));
                j.push(1000 * g[a as usize] * g[b as usize]);
            }
        }
        edges.push((4, 5));
        j.push(-1000);
        edges.push((1, 4));
        j.push(30);
        edges.push((2, 6));
        j.push(-20);
        (vec![0; 7], edges, j)
    }

    fn of(h: &[i32], edges: &[(u32, u32)], j: &[i32]) -> Structure {
        Structure::of(Model {
            h_milli: h,
            edges,
            j_milli: j,
        })
    }

    #[test]
    fn finds_tiles_pairs_and_free_nodes() {
        let (h, edges, j) = small();
        let s = of(&h, &edges, &j);
        assert_eq!(s.free, 1, "node 6 is in no tile and no pair");
        assert_eq!(s.tiled_pairs, 0, "the 4-5 pair has no tiled end");
        assert_eq!(s.all_up_milli, j.iter().map(|&w| i64::from(w)).sum::<i64>());
        // No weak coupling joins two variables of one tile.
        assert!(s.f_mean.abs() < 1e-12);
        assert!(s.m2.abs() < 1e-12);
    }

    /// Two K4 tiles that share variable 3 through the pair 3-4, with a weak
    /// coupling inside the first tile (0-2, through a pair end) and one
    /// across the tiles (1-5).
    #[test]
    fn sums_weak_couplings_inside_and_across_tiles() {
        let mut edges = Vec::new();
        let mut j = Vec::new();
        let tile = |nodes: [u32; 4], edges: &mut Vec<(u32, u32)>, j: &mut Vec<i32>| {
            for a in 0..4 {
                for b in a + 1..4 {
                    edges.push((nodes[a], nodes[b]));
                    j.push(1000);
                }
            }
        };
        tile([0, 1, 2, 3], &mut edges, &mut j);
        tile([4, 5, 6, 7], &mut edges, &mut j);
        // Node 8 pairs with tiled node 2, so 0-8 is a weak coupling inside
        // tile one between variables 0 and 2.
        edges.push((2, 8));
        j.push(-1000);
        edges.push((0, 8));
        j.push(300);
        // Pair 3-4 merges a variable of each tile.
        edges.push((3, 4));
        j.push(-1000);
        edges.push((1, 5));
        j.push(90);
        let h = vec![0; 9];
        let s = of(&h, &edges, &j);
        assert_eq!(s.free, 0);
        assert_eq!(s.tiled_pairs, 1, "pair 3-4 joins two tiled nodes");
        // Gauge +1 everywhere: f_mean = -w/3 for the 0-2 coupling.
        assert!((s.f_mean - (-0.3 / 3.0)).abs() < 1e-12, "{}", s.f_mean);
        // Tiles share variable 3; 1-5 couples a spin of each: +w/9.
        assert!((s.m2 - 0.09 / 9.0).abs() < 1e-12, "{}", s.m2);
        let expected =
            DEFAULT_WEIGHTS[1] + DEFAULT_WEIGHTS[2] * s.f_mean + DEFAULT_WEIGHTS[3] * s.m2;
        assert!((s.score(&DEFAULT_WEIGHTS) - expected).abs() < 1e-12);
    }
}
