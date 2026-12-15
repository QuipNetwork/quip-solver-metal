// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors
//
// Torus (Collective Switched Motion; Zick, Shukla, Marakov, arXiv:2605.30355)
// on one Metal GPU.
//
// Variables are continuous angles x_i in [0, 360) degrees, one row of `n`
// angles per trial (read). Energy follows the protocol convention:
//   E = sum_i h_i s_i + sum_(i,j) J_ij s_i s_j  (minimize).
//
// Each sweep walks the proper edge-colour classes in order. Edges in one class
// share no endpoint, so every edge in the class updates in parallel without
// races:
//   d = wrap180(x_i - x_j);
//   step = a * J_ij * (d >= 0 ? +1 : -1);
//   x_i = wrap360(x_i + step);
//   x_j = wrap360(x_j - step);
//
// When local fields are present, every node couples to a per-trial moving
// ghost angle r:
//   hs = h_i * (wrap180(x_i - r) >= 0 ? +1 : -1);
//   x_i = wrap360(x_i + a * hs);
//   r   = wrap360(r - a * sign(sum_i hs));
//
// The step `a` ramps linearly from `a0` to 0 over `sweeps_total`. Every
// `dwt_period` sweeps, a dual-window twist rotates angles within 45 degrees of
// `theta` or `theta + 180` (random per trial and twist) by `dwt_ratio * a`.
// Coefficients arrive normalized by max(|h|, |J|).
//
// Two annealing entry points share identical arithmetic (compiled with
// fast-math disabled for deterministic IEEE-754 floor and angle wrapping):
// - `torus_anneal_tg`: one trial per threadgroup with x[0..n] resident in
//   dynamic threadgroup memory (up to 32,512 bytes = 8,128 float nodes on
//   Apple Silicon).
// - `torus_anneal_global`: global-memory fallback for larger graphs, packing
//   `tsz / width` trials per threadgroup (at most 32).
//
// `torus_bisect_global` scores `bisectors` circle bisectors per trial so the
// host reads out the lowest-energy spin vector.

#include <metal_stdlib>
using namespace metal;

struct TorusAnnealParams {
    uint n;
    uint colours;
    uint sweeps_total;
    uint sweep_begin;
    uint sweep_end;
    uint dwt_period;
    float a0;
    float dwt_ratio;
    uint seed_lo;
    uint seed_hi;
    uint has_fields;
    uint width;
};

struct TorusBisectParams {
    uint n;
    uint colours;
    uint has_fields;
    uint bisectors;
    uint trials;
    uint trial_offset;
};

static inline uint torus_mix_lowbias32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static inline float torus_u01(uint a, uint b, uint c, uint d) {
    return float(torus_mix_lowbias32(
        a ^ torus_mix_lowbias32(b ^ torus_mix_lowbias32(c ^ torus_mix_lowbias32(d)))) >> 8)
        * (1.0f / 16777216.0f);
}

static inline float torus_wrap180(float d) {
    return d - 360.0f * floor((d + 180.0f) * (1.0f / 360.0f));
}

static inline float torus_wrap360(float x) {
    return x - 360.0f * floor(x * (1.0f / 360.0f));
}

static inline float torus_fsign(float v) {
    return (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
}

// Global-memory fallback for graphs whose angle row exceeds threadgroup memory.
// `width` threads (either a power-of-two < 32 or a multiple of 32 dividing
// `tsz`) advance one trial; `tsz / width` (at most 32) trials share one
// threadgroup.
kernel void torus_anneal_global(
    device float* X [[buffer(0)]],
    device const uint* eu [[buffer(1)]],
    device const uint* ev [[buffer(2)]],
    device const float* ej [[buffer(3)]],
    device const uint* cstart [[buffer(4)]],
    device const float* h [[buffer(5)]],
    device float* ghost [[buffer(6)]],
    constant TorusAnnealParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tsz [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint width = p.width;
    const uint tpt = tsz / width;
    const uint lt = tid / width;
    const uint ltid = tid % width;
    const uint trial = tg_id * tpt + lt;

    device float* x = X + ulong(trial) * ulong(p.n);
    threadgroup float partial[32];
    threadgroup float refs[32];

    if (p.sweep_begin == 0u) {
        for (uint i = ltid; i < p.n; i += width) {
            x[i] = 360.0f * torus_u01(p.seed_lo, p.seed_hi, trial, i);
        }
        if (ltid == 0u) {
            ghost[trial] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (ltid == 0u) {
        refs[lt] = ghost[trial];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = p.sweep_begin; s < p.sweep_end; ++s) {
        const float a = p.a0 * (1.0f - float(s) / float(p.sweeps_total));
        for (uint c = 0u; c < p.colours; ++c) {
            const uint k0 = cstart[c];
            const uint k1 = cstart[c + 1u];
            for (uint k = k0 + ltid; k < k1; k += width) {
                const uint i = eu[k];
                const uint j = ev[k];
                const float xi = x[i];
                const float xj = x[j];
                const float d = torus_wrap180(xi - xj);
                const float st = a * ej[k] * (d >= 0.0f ? 1.0f : -1.0f);
                x[i] = torus_wrap360(xi + st);
                x[j] = torus_wrap360(xj - st);
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        if (p.has_fields != 0u) {
            const float r = refs[lt];
            float torque = 0.0f;
            for (uint i = ltid; i < p.n; i += width) {
                const float xi = x[i];
                const float hs = h[i] * (torus_wrap180(xi - r) >= 0.0f ? 1.0f : -1.0f);
                x[i] = torus_wrap360(xi + a * hs);
                torque += hs;
            }
            if (width < 32u) {
                // Sub-SIMD reduction: each trial owns `width` contiguous lanes
                // within one 32-lane SIMD group, so never reduce across trials.
                for (uint offset = width >> 1; offset > 0u; offset >>= 1) {
                    torque += simd_shuffle_down(torque, offset);
                }
                if (ltid == 0u) {
                    refs[lt] = torus_wrap360(r - a * torus_fsign(torque));
                }
            } else {
                // `width` is a multiple of 32, so each SIMD group belongs to one trial.
                torque = simd_sum(torque);
                if (lane == 0u) {
                    partial[sg] = torque;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ltid == 0u) {
                    float t = 0.0f;
                    const uint sg0 = lt * (width >> 5);
                    const uint sg1 = (lt + 1u) * (width >> 5);
                    for (uint k = sg0; k < sg1; ++k) {
                        t += partial[k];
                    }
                    refs[lt] = torus_wrap360(r - a * torus_fsign(t));
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        if (p.dwt_period != 0u && (s + 1u) % p.dwt_period == 0u) {
            const float theta = 360.0f * torus_u01(
                p.seed_lo ^ 0x9e3779b9U, p.seed_hi, trial, (s + 1u) / p.dwt_period);
            const float rot = p.dwt_ratio * a;
            for (uint i = ltid; i < p.n; i += width) {
                const float xi = x[i];
                float dd = xi - theta + 45.0f;
                dd -= 180.0f * floor(dd * (1.0f / 180.0f));
                if (dd < 90.0f) {
                    x[i] = torus_wrap360(xi + rot);
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
    if (ltid == 0u) {
        ghost[trial] = refs[lt];
    }
}

// Threadgroup-memory-resident kernel: one trial per threadgroup, x[0..n] stays
// in dynamic threadgroup memory across all sweeps in [sweep_begin, sweep_end).
kernel void torus_anneal_tg(
    device float* X [[buffer(0)]],
    device const uint* eu [[buffer(1)]],
    device const uint* ev [[buffer(2)]],
    device const float* ej [[buffer(3)]],
    device const uint* cstart [[buffer(4)]],
    device const float* h [[buffer(5)]],
    device float* ghost [[buffer(6)]],
    constant TorusAnnealParams& p [[buffer(7)]],
    threadgroup float* sx [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tsz [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    threadgroup float ref_angle;

    const uint width = tsz;
    const uint trial = tg_id;

    device float* x_global = X + ulong(trial) * ulong(p.n);

    if (p.sweep_begin == 0u) {
        for (uint i = tid; i < p.n; i += width) {
            sx[i] = 360.0f * torus_u01(p.seed_lo, p.seed_hi, trial, i);
        }
        if (tid == 0u) {
            ref_angle = 0.0f;
        }
    } else {
        for (uint i = tid; i < p.n; i += width) {
            sx[i] = x_global[i];
        }
        if (tid == 0u) {
            ref_angle = ghost[trial];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = p.sweep_begin; s < p.sweep_end; ++s) {
        const float a = p.a0 * (1.0f - float(s) / float(p.sweeps_total));
        for (uint c = 0u; c < p.colours; ++c) {
            const uint k0 = cstart[c];
            const uint k1 = cstart[c + 1u];
            for (uint k = k0 + tid; k < k1; k += width) {
                const uint i = eu[k];
                const uint j = ev[k];
                const float xi = sx[i];
                const float xj = sx[j];
                const float d = torus_wrap180(xi - xj);
                const float st = a * ej[k] * (d >= 0.0f ? 1.0f : -1.0f);
                sx[i] = torus_wrap360(xi + st);
                sx[j] = torus_wrap360(xj - st);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.has_fields != 0u) {
            const float r = ref_angle;
            float torque = 0.0f;
            for (uint i = tid; i < p.n; i += width) {
                const float xi = sx[i];
                const float hs = h[i] * (torus_wrap180(xi - r) >= 0.0f ? 1.0f : -1.0f);
                sx[i] = torus_wrap360(xi + a * hs);
                torque += hs;
            }
            if (width < 32u) {
                for (uint offset = width >> 1; offset > 0u; offset >>= 1) {
                    torque += simd_shuffle_down(torque, offset);
                }
                if (tid == 0u) {
                    ref_angle = torus_wrap360(r - a * torus_fsign(torque));
                }
            } else {
                torque = simd_sum(torque);
                if (lane == 0u) {
                    partial[sg] = torque;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float t = 0.0f;
                    const uint num_warps = width >> 5;
                    for (uint k = 0u; k < num_warps; ++k) {
                        t += partial[k];
                    }
                    ref_angle = torus_wrap360(r - a * torus_fsign(t));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.dwt_period != 0u && (s + 1u) % p.dwt_period == 0u) {
            const float theta = 360.0f * torus_u01(
                p.seed_lo ^ 0x9e3779b9U, p.seed_hi, trial, (s + 1u) / p.dwt_period);
            const float rot = p.dwt_ratio * a;
            for (uint i = tid; i < p.n; i += width) {
                const float xi = sx[i];
                float dd = xi - theta + 45.0f;
                dd -= 180.0f * floor(dd * (1.0f / 180.0f));
                if (dd < 90.0f) {
                    sx[i] = torus_wrap360(xi + rot);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < p.n; i += width) {
        x_global[i] = sx[i];
    }
    if (tid == 0u) {
        ghost[trial] = ref_angle;
    }
}

// One thread per (trial, bisector): scores the better of the two spin
// orientations produced by bisector `k` (`k * 180 / bisectors`) on trial `t`.
kernel void torus_bisect_global(
    device const float* X [[buffer(0)]],
    device const uint* eu [[buffer(1)]],
    device const uint* ev [[buffer(2)]],
    device const float* ej [[buffer(3)]],
    device const uint* cstart [[buffer(4)]],
    device const float* h [[buffer(5)]],
    device float* E [[buffer(6)]],
    device const float* ghost [[buffer(7)]],
    constant TorusBisectParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.trials * p.bisectors) {
        return;
    }
    const uint t = p.trial_offset + (gid / p.bisectors);
    const uint k = gid % p.bisectors;
    const float phi = float(k) * (180.0f / float(p.bisectors));
    const bool ref = torus_wrap360(ghost[t] - phi) < 180.0f;
    device const float* x = X + ulong(t) * ulong(p.n);
    float e = 0.0f;
    const uint m = cstart[p.colours];
    for (uint q = 0u; q < m; ++q) {
        const bool si = (torus_wrap360(x[eu[q]] - phi) < 180.0f) == ref;
        const bool sj = (torus_wrap360(x[ev[q]] - phi) < 180.0f) == ref;
        e += (si == sj) ? ej[q] : -ej[q];
    }
    float f = 0.0f;
    if (p.has_fields != 0u) {
        for (uint i = 0u; i < p.n; ++i) {
            const bool si = (torus_wrap360(x[i] - phi) < 180.0f) == ref;
            f += si ? h[i] : -h[i];
        }
    }
    E[ulong(t) * ulong(p.bisectors) + ulong(k)] = e - fabs(f);
}
