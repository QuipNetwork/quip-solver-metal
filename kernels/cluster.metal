// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

// Otsuka heuristic cluster optimizer for prepared zero-field models, ported
// from the CUDA kernels/cluster.cu (gpucluster.cu:63-257). Parallel component
// decisions are a heuristic. Union-find:86-97; colored moves:113-136;
// cluster/residual:160-252; final descent:150-158; per-anneal state:145-148.
//
// Metal mapping:
// - One threadgroup of CLUSTER_THREADS threads runs each anneal.
// - `cluster_anneal` keeps `parent`, `acc`, and the spins in device buffers,
//   one region of `n` entries per anneal, so the node count is not bound by
//   the 32 KB of threadgroup memory. Barriers order device memory.
// - `cluster_anneal_tg` runs the same body with the spins, the parents, and
//   `acc` in threadgroup memory (n <= TG_NODES, 32,256 bytes), loading the
//   spins at entry and storing them at exit. Its parents are 16-bit, two to
//   a 32-bit word: a link is a compare-and-swap on the word, and every other
//   change is an exclusive or on the node's half.
// - After the compression pass each parent entry holds the node's root and,
//   in the SIGN bit, whether its spin is -1. The residual pass reads one
//   entry per neighbor, and a flipped node toggles its own SIGN bit.
// - A root records its flip decision in `acc` as round + 1, so the flip pass
//   needs no selection test. The sweep's first pass zeroes `acc`.
// - Each SIMD group packs the nodes selected in a round into full SIMD
//   groups before the residual pass, so a round reads each selected node's
//   adjacency once without idle lanes.
// - The ELL tables group four slots of a node into one `int4`; padded slots
//   are zero words. The kernel loads the first HOISTED_GROUPS groups of a row
//   before it uses any, and reads every row to the table's group count, so
//   it reads no degree table.
// - `atomicCAS` is `atomic_compare_exchange_weak_explicit` in a retry loop;
//   `atomicAdd(&p[x], 0)` is `atomic_load_explicit`.
// - The generator is the two-word 32-bit xorshift (Marsaglia 2003, triple
//   10, 13, 10, period 2^64 - 1), not the 64-bit xorshift of the CUDA kernel.
// - LANES is 1, so no SIMD shuffle reduces a field.
// - A final pass is one greedy sweep; the host repeats it, one command
//   buffer each, until no spin flips.
// The host compiles this library with fast math off, so `exp` and `pow`
// round as the host reference expects.
#include <metal_stdlib>
using namespace metal;

#define CLUSTER_THREADS 512
// Node bound of `cluster_anneal_tg`, `CLUSTER_TG_NODES` in src/cluster/device.rs.
#define TG_NODES 4608
// ELL groups that a row loads before it uses any.
#define HOISTED_GROUPS 6

// The layout of `ClusterArgs` in src/cluster/device.rs.
struct Params {
    int n, tiles, pairs, colors;
    int sweeps, single_every, rounds;
    int weak_groups, all_groups;
    float beta_min, beta_knee, knee_frac, beta_max, tile_w, dimer_w;
};

// The window of one command buffer, `Window` in src/cluster/device.rs.
struct Window {
    int sweep0, nsweeps, final_pass;
};

struct Rng {
    uint x, y;
};

inline uint next(thread Rng& r) {
    uint t = r.x ^ (r.x << 10);
    r.x = r.y;
    r.y = (r.y ^ (r.y >> 10)) ^ (t ^ (t >> 13));
    return r.y;
}

inline float urand(thread Rng& r) {
    return float(next(r) >> 8) * (1.0f / 16777216.0f);
}

inline uint mix32(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}

// Union-find parents in device memory, one int per node.
struct DeviceParents {
    device atomic_int* p;
    static constant constexpr int SIGN = 1 << 30;
    int load(int i) const { return atomic_load_explicit(&p[i], memory_order_relaxed) & (SIGN - 1); }
    // A plain read, for phases in which no thread links parents: the
    // barriers before and after the phase order every link.
    int plain(int i) const { return reinterpret_cast<device const int*>(p)[i]; }
    int root(int x) const { return x & (SIGN - 1); }
    void reset(int n, uint tid) const {
        for (int i = int(tid); i < n; i += CLUSTER_THREADS) {
            atomic_store_explicit(&p[i], i, memory_order_relaxed);
        }
    }
    // Replace entry `old` of node `i`, which only this thread writes, by `x`.
    void set(int i, int old, int x) const { atomic_store_explicit(&p[i], x, memory_order_relaxed); }
    void toggle_sign(int i) const { atomic_fetch_xor_explicit(&p[i], SIGN, memory_order_relaxed); }
    // Point root `a` at `b`; false when `a` is no longer a root.
    bool link(int a, int b) const {
        int expected = a;
        return atomic_compare_exchange_weak_explicit(&p[a], &expected, b,
                                                     memory_order_relaxed, memory_order_relaxed);
    }
};

// Union-find parents in threadgroup memory, two 16-bit entries per word.
struct PackedParents {
    threadgroup atomic_uint* w;
    static constant constexpr int SIGN = 0x8000;
    int load(int i) const {
        uint x = atomic_load_explicit(&w[i >> 1], memory_order_relaxed);
        return int((x >> ((uint(i) & 1u) << 4)) & uint(SIGN - 1));
    }
    int plain(int i) const { return int(reinterpret_cast<threadgroup const ushort*>(w)[i]); }
    int root(int x) const { return x & (SIGN - 1); }
    void reset(int n, uint tid) const {
        for (int k = int(tid); 2 * k < n; k += CLUSTER_THREADS) {
            atomic_store_explicit(&w[k], uint(2 * k) | (uint(2 * k + 1) << 16), memory_order_relaxed);
        }
    }
    // An exclusive or changes only this node's half of the word.
    void set(int i, int old, int x) const {
        if (x != old) {
            atomic_fetch_xor_explicit(&w[i >> 1], uint(old ^ x) << ((uint(i) & 1u) << 4),
                                      memory_order_relaxed);
        }
    }
    void toggle_sign(int i) const {
        atomic_fetch_xor_explicit(&w[i >> 1], uint(SIGN) << ((uint(i) & 1u) << 4),
                                  memory_order_relaxed);
    }
    bool link(int a, int b) const {
        uint sh = (uint(a) & 1u) << 4;
        uint x = atomic_load_explicit(&w[a >> 1], memory_order_relaxed);
        if (((x >> sh) & 0xffffu) != uint(a)) return false;
        uint y = (x & ~(0xffffu << sh)) | (uint(b) << sh);
        return atomic_compare_exchange_weak_explicit(&w[a >> 1], &x, y,
                                                     memory_order_relaxed, memory_order_relaxed);
    }
};

template <typename P>
inline int find_root(P p, int x) {
    while (true) {
        int y = p.load(x);
        if (y == x) return x;
        x = y;
    }
}

template <typename P>
inline void unite(P p, int a, int b) {
    while (true) {
        a = find_root(p, a);
        b = find_root(p, b);
        if (a == b) return;
        if (a < b) { int t = a; a = b; b = t; }
        if (p.link(a, b)) return;
    }
}

inline float beta_at(constant Params& q, int sweep) {
    float f = q.sweeps > 1 ? float(sweep) / float(q.sweeps - 1) : 1.0f;
    if (q.beta_knee > 0.0f && q.knee_frac > 0.0f && q.knee_frac < 1.0f) {
        if (f < q.knee_frac) return q.beta_min * pow(q.beta_knee / q.beta_min, f / q.knee_frac);
        return q.beta_knee * pow(q.beta_max / q.beta_knee, (f - q.knee_frac) / (1.0f - q.knee_frac));
    }
    return q.beta_min * pow(q.beta_max / q.beta_min, f);
}

inline bool selected(int root, uint salt, int rounds, int round) {
    return mix32(uint(root) ^ salt) % uint(rounds) == uint(round);
}

// The position of set bit `r` (from zero) of `m`, for `r` below popcount(m).
inline uint nth_bit(uint m, uint r) {
    uint p = 0;
    for (uint step = 16; step > 0; step >>= 1) {
        if (uint(popcount(m & ((1u << (p + step)) - 1u))) <= r) p += step;
    }
    return p;
}

// Group `k` of node u's ELL row, or zero words past the table's groups.
inline int4 ell_group(device const int4* ell, int groups, int n, int u, int k) {
    return k < groups ? ell[uint(k) * uint(n) + uint(u)] : int4(0);
}

inline int coupling(int w) { return int(short(w & 0xffff)); }
inline int neighbor(int w) { return int(uint(w) >> 16); }

// Four slots' couplings times their neighbors' spins. A zero word adds zero.
template <typename S>
inline int field_terms(int4 w, S s) {
    return coupling(w.x) * int(s[neighbor(w.x)]) + coupling(w.y) * int(s[neighbor(w.y)])
         + coupling(w.z) * int(s[neighbor(w.z)]) + coupling(w.w) * int(s[neighbor(w.w)]);
}

// The local field of node u from all couplings.
template <typename S>
inline int local_field(device const int4* ell, int groups, int n, int u, S s) {
    int4 g[HOISTED_GROUPS];
    for (int k = 0; k < HOISTED_GROUPS; ++k) g[k] = ell_group(ell, groups, n, u, k);
    int field = 0;
    for (int k = 0; k < HOISTED_GROUPS; ++k) field += field_terms(g[k], s);
    for (int k = HOISTED_GROUPS; k < groups; ++k) {
        field += field_terms(ell[uint(k) * uint(n) + uint(u)], s);
    }
    return field;
}

// The residual coupling of word `w` times its neighbor's spin, or zero when
// the neighbor's root is `lu`. Parent entries carry the spin sign here.
template <typename P>
inline int residual(P parent, int lu, int w) {
    int x = parent.plain(neighbor(w));
    int j = coupling(w);
    return parent.root(x) == lu ? 0 : ((x & P::SIGN) ? -j : j);
}

template <typename P>
inline int residual_terms(P parent, int lu, int4 w) {
    return residual(parent, lu, w.x) + residual(parent, lu, w.y) + residual(parent, lu, w.z)
         + residual(parent, lu, w.w);
}

// Add node u's residual boundary field, times its spin, to the sum of its
// root `lu`. Every lane of the SIMD group calls this; `valid` marks the
// lanes that hold a node.
template <typename S, typename P, typename A>
inline void boundary(int u, int lu, bool valid, device const int4* ell, int groups, int n,
                     device const int* h, S s, P parent, A acc) {
    if (!valid) groups = 0;
    int4 g[HOISTED_GROUPS];
    for (int k = 0; k < HOISTED_GROUPS; ++k) g[k] = ell_group(ell, groups, n, u, k);
    int a = valid ? h[u] : 0;
    for (int k = 0; k < HOISTED_GROUPS; ++k) a += residual_terms(parent, lu, g[k]);
    for (int k = HOISTED_GROUPS; k < groups; ++k) {
        a += residual_terms(parent, lu, ell[uint(k) * uint(n) + uint(u)]);
    }
    if (valid && a != 0) atomic_fetch_add_explicit(&acc[lu], int(s[u]) * a, memory_order_relaxed);
}

// One colored single-spin sweep. Nodes of one color are not adjacent, so
// their moves commute. `changed` is set when a greedy move flips a spin.
template <typename S, mem_flags SF>
inline void metropolis(constant Params& q, device const int* color_off, device const int* h,
                       device const int4* all_ell, S s, float beta, thread Rng& rng,
                       bool greedy, device atomic_int* changed, uint tid) {
    for (int c = 0; c < q.colors; ++c) {
        int end = color_off[c + 1];
        for (int base = color_off[c]; base < end; base += CLUSTER_THREADS) {
            int u = base + int(tid);
            if (u < end) {
                int field = h[u] + local_field(all_ell, q.all_groups, q.n, u, s);
                int delta = -2 * int(s[u]) * field;  // milli
                bool accept = greedy
                    ? (delta < 0)
                    : (delta <= 0 || urand(rng) < exp(-beta * float(delta) * 0.001f));
                if (accept) {
                    s[u] = -s[u];
                    if (greedy) atomic_store_explicit(changed, 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(SF);
    }
}

template <typename S, typename P, typename A, mem_flags SF, mem_flags AF>
inline void anneal_body(
    device const int4* tiles, device const char4* gauges, device const int2* pairs,
    device const int4* weak_ell, device const int4* all_ell, device const int* color_off,
    device const int* h, device const int* tile_w, device const int* link_w,
    constant Params& q, constant Window& win, S s, P parent, A acc,
    device atomic_int* changed, thread Rng& rng, uint anneal, uint tid) {
    int n = q.n;
    if (win.final_pass) {
        metropolis<S, SF>(q, color_off, h, all_ell, s, 0.0f, rng, true, changed, tid);
        return;
    }
    uint lane = tid & 31u;
    for (int sweep = win.sweep0; sweep < win.sweep0 + win.nsweeps; ++sweep) {
        float beta = beta_at(q, sweep);
        float bt = beta * q.tile_w * 0.001f;
        float z = exp(-2.0f * bt);
        float w0 = z * z * z * z;
        float zero_ice = w0, single_ice = w0 + 4.0f * (z - w0) / 3.0f;
        float zero_defect = exp(-6.0f * bt);
        float dimer_link = 1.0f - exp(-2.0f * beta * q.dimer_w * 0.001f);

        parent.reset(n, tid);
        for (int i = int(tid); i < n; i += CLUSTER_THREADS) {
            atomic_store_explicit(&acc[i], 0, memory_order_relaxed);
        }
        threadgroup_barrier(AF);
        for (int t = int(tid); t < q.tiles; t += CLUSTER_THREADS) {
            int4 nd = tiles[t];
            char4 ga = gauges[t];
            int node[4] = {nd.x, nd.y, nd.z, nd.w};
            int gg[4] = {ga.x, ga.y, ga.z, ga.w};
            int pos[4], neg[4], np = 0, nn = 0;
            for (int k = 0; k < 4; ++k) {
                if (int(s[node[k]]) * gg[k] > 0) pos[np++] = node[k]; else neg[nn++] = node[k];
            }
            if (np == 0 || np == 4) continue;
            float r = urand(rng);
            float tz0 = zero_ice, tsi = single_ice, tzd = zero_defect;
            // The per-tile and per-link weight branches mirror CUDA's
            // nullable weight arrays. The prepared graph gives every tile
            // and every pair the same weight today, and the host passes
            // that weight as q.tile_w and q.dimer_w, so the shared values
            // above apply.
            if (float(tile_w[t]) != q.tile_w) {
                float tbt = beta * float(tile_w[t]) * 0.001f;
                float tz = exp(-2.0f * tbt);
                tz0 = tz * tz * tz * tz;
                tsi = tz0 + 4.0f * (tz - tz0) / 3.0f;
                tzd = exp(-6.0f * tbt);
            }
            if (np == 2) {
                if (r < tz0) continue;
                if (r < tsi) {
                    uint b = next(rng);
                    unite(parent, pos[b & 1], neg[(b >> 1) & 1]);
                } else {
                    int ch = int(next(rng) & 1);
                    unite(parent, pos[0], neg[ch]);
                    unite(parent, pos[1], neg[1 - ch]);
                }
            } else if (r >= tzd) {
                uint b = next(rng);
                unite(parent, pos[(b & 0xffffu) % uint(np)], neg[(b >> 16) % uint(nn)]);
            }
        }
        for (int p = int(tid); p < q.pairs; p += CLUSTER_THREADS) {
            int2 pr = pairs[p];
            int lw = link_w[p];
            float bond = (abs(lw) == int(q.dimer_w))
                ? dimer_link
                : 1.0f - exp(-2.0f * beta * fabs(float(lw)) * 0.001f);
            bool satisfied = lw > 0 ? s[pr.x] == s[pr.y] : s[pr.x] != s[pr.y];
            if (satisfied && urand(rng) < bond) unite(parent, pr.x, pr.y);
        }
        threadgroup_barrier(SF);
        for (int i = int(tid); i < n; i += CLUSTER_THREADS) {
            int p0 = parent.load(i);
            parent.set(i, p0, find_root(parent, p0) | (s[i] < 0 ? P::SIGN : 0));
        }
        threadgroup_barrier(SF);
        uint salt = mix32(uint(sweep) * 0x9e3779b9u + anneal * 0x85ebca6bu);
        for (int round = 0; round < q.rounds; ++round) {
            // Pack the selected nodes of this SIMD group into `pend`, lane
            // order by rank, and run the residual pass on each full group.
            int pend = 0, pend_root = 0, held = 0;
            for (int base = 0; base < n; base += CLUSTER_THREADS) {
                int u = base + int(tid);
                int lu = u < n ? parent.root(parent.plain(u)) : 0;
                bool sel = u < n && selected(lu, salt, q.rounds, round);
                uint m = uint(static_cast<simd_vote::vote_t>(simd_ballot(sel)));
                int count = popcount(m);
                // Lane j takes rank (j - held) mod 32: lanes at or past
                // `held` fill the current group, the others the next one.
                ushort src = ushort(nth_bit(m, (lane - uint(held)) & 31u));
                int got = simd_shuffle(u, src);
                int got_root = simd_shuffle(lu, src);
                if (held + count >= 32) {
                    bool kept = lane < uint(held);
                    boundary(kept ? pend : got, kept ? pend_root : got_root, true, weak_ell,
                             q.weak_groups, n, h, s, parent, acc);
                    pend = got;
                    pend_root = got_root;
                    held += count - 32;
                } else {
                    if (lane >= uint(held)) {
                        pend = got;
                        pend_root = got_root;
                    }
                    held += count;
                }
            }
            if (held > 0) {
                boundary(pend, pend_root, lane < uint(held), weak_ell, q.weak_groups, n, h, s,
                         parent, acc);
            }
            threadgroup_barrier(AF);
            // Decide on roots; acc[root] = round + 1 marks a flip.
            for (int r = int(tid); r < n; r += CLUSTER_THREADS) {
                if (parent.root(parent.plain(r)) != r) continue;
                if (!selected(r, salt, q.rounds, round)) continue;
                float delta = -2.0f * float(atomic_load_explicit(&acc[r], memory_order_relaxed));
                bool flip = urand(rng) < 1.0f / (1.0f + exp(beta * delta * 0.001f));
                atomic_store_explicit(&acc[r], flip ? round + 1 : 0, memory_order_relaxed);
            }
            threadgroup_barrier(AF);
            // A root of an earlier round holds its own tag or zero, and a
            // root of a later round still holds zero.
            for (int u = int(tid); u < n; u += CLUSTER_THREADS) {
                int lu = parent.root(parent.plain(u));
                if (atomic_load_explicit(&acc[lu], memory_order_relaxed) == round + 1) {
                    s[u] = -s[u];
                    parent.toggle_sign(u);
                }
            }
            threadgroup_barrier(AF);
        }
        if (q.single_every > 0 && (sweep + 1) % q.single_every == 0) {
            metropolis<S, SF>(q, color_off, h, all_ell, s, beta, rng, false, changed, tid);
        }
    }
}

kernel void cluster_anneal(
    device const int4* tiles      [[buffer(0)]],
    device const char4* gauges    [[buffer(1)]],
    device const int2* pairs      [[buffer(2)]],
    device const int4* weak_ell   [[buffer(3)]],
    device const int4* all_ell    [[buffer(4)]],
    device const int* color_off   [[buffer(5)]],
    device const int* h           [[buffer(6)]],
    device const int* tile_w      [[buffer(7)]],
    device const int* link_w      [[buffer(8)]],
    constant Params& q            [[buffer(9)]],
    constant Window& win          [[buffer(10)]],
    device char* gspins           [[buffer(11)]],
    device uint2* grng            [[buffer(12)]],
    device atomic_int* gparent    [[buffer(13)]],
    device atomic_int* gacc       [[buffer(14)]],
    device atomic_int* changed    [[buffer(15)]],
    uint anneal                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]]) {
    int n = q.n;
    // The host bounds anneals * n and anneals * CLUSTER_THREADS to uint.
    uint region = anneal * uint(n);
    device char* s = gspins + region;
    DeviceParents parent = {gparent + region};
    device atomic_int* acc = gacc + region;
    uint slot = anneal * CLUSTER_THREADS + tid;
    Rng rng = {grng[slot].x, grng[slot].y};
    anneal_body<device char*, DeviceParents, device atomic_int*, mem_flags::mem_device,
                mem_flags::mem_device>(
        tiles, gauges, pairs, weak_ell, all_ell, color_off, h, tile_w, link_w, q, win, s,
        parent, acc, changed, rng, anneal, tid);
    grng[slot] = uint2(rng.x, rng.y);
}

kernel void cluster_anneal_tg(
    device const int4* tiles      [[buffer(0)]],
    device const char4* gauges    [[buffer(1)]],
    device const int2* pairs      [[buffer(2)]],
    device const int4* weak_ell   [[buffer(3)]],
    device const int4* all_ell    [[buffer(4)]],
    device const int* color_off   [[buffer(5)]],
    device const int* h           [[buffer(6)]],
    device const int* tile_w      [[buffer(7)]],
    device const int* link_w      [[buffer(8)]],
    constant Params& q            [[buffer(9)]],
    constant Window& win          [[buffer(10)]],
    device char* gspins           [[buffer(11)]],
    device uint2* grng            [[buffer(12)]],
    device atomic_int* changed    [[buffer(15)]],
    uint anneal                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]]) {
    int n = q.n;
    // The host runs this kernel only when n <= TG_NODES.
    threadgroup char s[TG_NODES];
    threadgroup atomic_uint parent_words[TG_NODES / 2];
    threadgroup atomic_int acc[TG_NODES];
    PackedParents parent = {parent_words};
    device char* gs = gspins + anneal * uint(n);
    uint slot = anneal * CLUSTER_THREADS + tid;
    Rng rng = {grng[slot].x, grng[slot].y};
    for (int i = int(tid); i < n; i += CLUSTER_THREADS) s[i] = gs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    anneal_body<threadgroup char*, PackedParents, threadgroup atomic_int*,
                mem_flags::mem_threadgroup, mem_flags::mem_threadgroup>(
        tiles, gauges, pairs, weak_ell, all_ell, color_off, h, tile_w, link_w, q, win, s,
        parent, acc, changed, rng, anneal, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n; i += CLUSTER_THREADS) gs[i] = s[i];
    grng[slot] = uint2(rng.x, rng.y);
}
