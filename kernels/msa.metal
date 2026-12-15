// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// METAL MULTI-SPIN CODED SIMULATED ANNEALING
// ==============================================================================
// Port of quip-solver-cuda's kernels/msc.cu, itself a port of quip-solver-cpu's
// sa_msc.rs (Isakov, Zintchenko, Ronnow, Troyer 2015). 32 replicas share the
// bits of one 32-bit word per spin: bit r of state[i] is spin i of replica r,
// 0 meaning +1 and 1 meaning -1 (the same convention as the packed output of
// every kernel in this crate).
//
// Differences from msc.cu, all forced by Apple GPUs:
// - 32-bit words, not 64-bit. Threadgroup memory is capped at 32 KB per
//   threadgroup with no opt-in, so N * 8 bytes does not fit Advantage2's
//   4577 spins, and Apple ALUs are 32-bit (64-bit integer ops are emulated).
// - One threadgroup per (problem, word). A job of R reads dispatches R / 32
//   independent threadgroups per problem; there is no `words` loop in-kernel.
// - The host dispatches batches or slot steps and chunks the beta ladder
//   across command buffers (macOS GPU watchdog). Both entries resume from
//   persistent spin and RNG buffers.
// - Each replica draws its own acceptance (CUDA faa3846e): bit-sliced
//   Bernoulli masks compare one fresh 32-bit plane of the thread's
//   xoshiro128** stream per cutoff bit (`metropolis_lanes`).
//
// The host checks CSR degree <= MSA_SPARSE_MAX_DEG for the unit entry.
// QUIP_MSA_UNIT_WIDE admits a binary row of up to 2^24 - 2 neighbours. The
// weighted integer lanes and the QUIP_FLOAT lane walk a CSR row of any
// length. The default route still sends a row past MSA_SPARSE_MAX_DEG to
// the dense-matrix kernel. The unit entries read each J and h by sign, and
// the host sends them unit models only (J and h in {-1, 0, 1}). A row of at
// most MSA_UNIT_MAX_DEG neighbours takes the unrolled prefetch. The
// QUIP_MSA_DENSE build of `msa_anneal` walks a longer row in chunks of that
// many. The QUIP_MSA_SPILL build keeps spin words past `shared_spins` in
// device memory.
// `msa_anneal_weighted` reads `int` coefficients in scale units (the milli
// value divided by the batch's common divisor s) and accepts each flip
// against a host-built fixed -ln(u) table and per-rung fixed-point beta
// (`wide_tables::wide_accept_buffer`), so it holds any model whose local fields
// fit `WIDE_MAX_FIELD`; the host scores its energies. The integer lane visits
// every node. It accepts `de < 0`, accepts a flat move when `k < MSA_ZERO_ACCEPT`
// of 65,536, and keeps the Metropolis test for a positive cost. `k` is the
// high 16 bits of `lane_hash(base, replica)`, and `base` mixes the word seed,
// the anneal-relative rung, the sweep, and the spin. The host splits each
// colour class's word updates by its size (`update_class`): one thread per
// lane, or 1, 2, or 4 bytes of a word per thread. Below a field bound of 256
// a thread sums the bond weights of its lanes in packed 8-bit fields
// (`packed_flips`, after quip-solver-cuda 62b6dc6a). The row is walked once
// whatever its length. Where it fits, the I32 lane reads a rung threshold
// table in threadgroup memory instead of the -ln(u) table (`rung_test`);
// both take the same decision.
// The QUIP_MSA_LANE_F32 build keeps those integer coefficients and sums and
// still visits every node. It draws the same `lane_hash`. A lane accepts when
// its 23-bit midpoint uniform `((h >> 9) + 0.5) / 8388608` is below
// `exp(-beta * de)`, where `de` is `2 * g` in coefficient steps and the
// schedule beta is already `beta * scale_milli / 1000`. A flat move accepts
// `u < 0.9375`. The host sends no acceptance table on that build.
// The QUIP_FLOAT build of `msa_anneal_weighted` reads `float` coefficients
// and uses the same `WeightedLayout` and `update_class` split as the integer
// lane. It sums each lane's local field in `float`, visits every node, and
// draws `lane_hash(msa_draw_base(...), lane)` with no xoshiro stream. A lane
// accepts `g < 0`, a flat move when `u < 0.9375`, and otherwise
// `u < exp(-beta * 2 * g)`. It has no threshold rows, and the host scores
// its energies. Only the batch path sends it models; the slot entry runs
// unit models only.
// The QUIP_MSA_SPILL build of `msa_anneal` and of `msa_anneal_weighted`
// (after quip-solver-cuda ffb9cc6) keeps spin words [0, shared_spins) in
// threadgroup memory and the rest in the threadgroup's slice of
// `persistent_state` (`SplitSpins`); the host selects it for a model of more
// nodes than threadgroup memory holds. Both entries also run a window of
// sweeps of a rung (buffers 27 and 28), so the host can split a rung that
// would pass the dispatch budget. The weighted spill build includes the
// dense-row code; the unit spill build includes it only when QUIP_MSA_DENSE
// is set as well.
// The batch entry writes each read's energy on the last chunk;
// slot steps write it at flagged checkpoints, in milli units to final_energies.
// The value equals energy_milli whenever every
// coefficient is a whole number in int8 range; the host checks that and
// rescores otherwise.

#define MSA_LANES      32
// Six planes so a multi-chunk sum can carry into plane 5. The host bounds
// every count at MSA_MAX_COUNT, so that carry is zero. Every build keeps six
// planes: shrinking the default build would change `le_constant` in the slot
// kernels.
#define MSA_PLANES     6
#define MSA_MAX_COUNT  63
#define MSA_MAX_FIELD  63
// Neighbours in one unrolled unit prefetch, and one chunk of a longer row.
// A field is the 21st `popcount21` input of the first chunk.
#define MSA_UNIT_MAX_DEG   20
// Default-route CSR degree of every multi-spin entry except
// QUIP_MSA_UNIT_WIDE (CUDA's MSA_MAX_DEG). The weighted lanes and QUIP_FLOAT
// walk a longer row when the host forces sparse storage. The QUIP_MSA_DENSE
// build of the unit entry walks a longer row in chunks of MSA_CHUNK.
#define MSA_SPARSE_MAX_DEG 62
// 25 planes hold a satisfied-bond count through 2^24 - 1. One input is the
// field, so the host admits degree 2^24 - 2. Only the wide unit build
// declares the planes or the 49-entry cutoff, so every other pipeline keeps
// its register file.
#ifdef QUIP_MSA_UNIT_WIDE
#define MSA_WIDE_PLANES 25
#define MSA_WIDE_BITS   24
#endif
// Neighbours the unit dense walk prefetches per chunk.
#define MSA_CHUNK      MSA_UNIT_MAX_DEG
// Neighbours one weighted tile loads. The row walk steps by this, so a long
// row keeps a short live set (quip-solver-cuda MSA_WEIGHTED_TILE).
#define MSA_WEIGHTED_TILE 4
// Fixed -ln(u) table length for the weighted entry. Must equal
// `wide_tables::NEGLOG_LEN`.
#define NEGLOG_LEN     65536

typedef unsigned int uint;
typedef unsigned char uchar;

// ==============================================================================
// RNG - xoshiro128** (same generator and seeding as kernels/gibbs.metal)
// ==============================================================================

struct RngState {
    uint s0, s1, s2, s3;
};

inline uint rotl(uint x, int k) {
    return (x << k) | (x >> (32 - k));
}

inline uint xoshiro128starstar(thread RngState &state) {
    uint result = rotl(state.s1 * 5, 7) * 9;
    uint t = state.s1 << 9;
    state.s2 ^= state.s0;
    state.s3 ^= state.s1;
    state.s1 ^= state.s2;
    state.s0 ^= state.s3;
    state.s2 ^= t;
    state.s3 = rotl(state.s3, 11);
    return result;
}

inline uint splitmix32(thread uint &z) {
    z += 0x9e3779b9u;
    uint r = z;
    r = (r ^ (r >> 16)) * 0x85ebca6bu;
    r = (r ^ (r >> 13)) * 0xc2b2ae35u;
    return r ^ (r >> 16);
}

inline RngState seed_rng(uint seed) {
    uint z = seed;
    RngState state;
    state.s0 = splitmix32(z);
    state.s1 = splitmix32(z);
    state.s2 = splitmix32(z);
    state.s3 = splitmix32(z);
    return state;
}

// "No node": the value that makes a sweep leave no node out.
#define MSA_NO_SIT_OUT 0xFFFFFFFFu

// The node in [0, n) that one word leaves out of one sweep.
//
// Flat moves are always accepted and the colour order is fixed, so with every
// node updated the domain walls of a zero-field chain all advance two sites
// per sweep and walls on the same sublattice never meet. A wall that reaches
// the node left out waits one step, changes sublattice and meets the rest.
// Same rule as quip-solver-cpu's sa_msc.rs (QUI-1980).
//
// A pure hash of the word's seed and the sweep position, so every thread of
// the threadgroup computes the same node and no RNG stream moves. A model of
// fewer than two nodes leaves none out.
inline uint sit_out_node(uint word_seed, int beta_idx, int sweep, int n) {
    if (n < 2) {
        return MSA_NO_SIT_OUT;
    }
    uint z = word_seed ^ (uint(beta_idx) * 0x9e3779b9u) ^ (uint(sweep) * 0x85ebca6bu);
    return mulhi(splitmix32(z), uint(n));
}

// One geometric draw M approximating P(M >= m) = exp(-2 beta m) from a 32-bit
// uniform and single-precision `log`, capped at `max_field`: the threshold of
// one lane of the dense-matrix unit kernel (`kernels/msa_dense.metal`), drawn
// from that lane's own hash.
inline int geometric_draw(uint u, float two_beta, int max_field) {
    if (two_beta <= 0.0f) {
        return max_field;
    }
    float x = min((float(u) + 1.0f) * 2.3283064365386963e-10f, 1.0f);
    float m = floor(-log(x) / two_beta);
    return int(clamp(m, 0.0f, float(max_field)));
}

// ==============================================================================
// Bit-sliced arithmetic (32 lanes)
// ==============================================================================

// Carry-save adder: (h, l) = a + b + c per lane.
inline void csa(thread uint &h, thread uint &l, uint a, uint b, uint c) {
    uint u = a ^ b;
    h = (a & b) | (u & c);
    l = u ^ c;
}

// Per-lane popcount of 21 one-bit inputs (missing inputs are zero words)
// into planes[0..5] = ones, twos, fours, eights, sixteens, 0. Harley-Seal
// tree: about 100 ops instead of 21 x 18 for a ripple add.
inline void popcount21(thread const uint* x, thread uint* planes) {
    uint ones = 0, twos = 0, fours = 0, eights = 0;
    uint tA, tB, fA, fB, eA, eB, sA, sB;
    csa(tA, ones, ones, x[0], x[1]);   csa(tB, ones, ones, x[2], x[3]);   csa(fA, twos, twos, tA, tB);
    csa(tA, ones, ones, x[4], x[5]);   csa(tB, ones, ones, x[6], x[7]);   csa(fB, twos, twos, tA, tB);
    csa(eA, fours, fours, fA, fB);
    csa(tA, ones, ones, x[8], x[9]);   csa(tB, ones, ones, x[10], x[11]); csa(fA, twos, twos, tA, tB);
    csa(tA, ones, ones, x[12], x[13]); csa(tB, ones, ones, x[14], x[15]); csa(fB, twos, twos, tA, tB);
    csa(eB, fours, fours, fA, fB);
    csa(sA, eights, eights, eA, eB);
    csa(tA, ones, ones, x[16], x[17]); csa(tB, ones, ones, x[18], x[19]); csa(fA, twos, twos, tA, tB);
    tA = ones & x[20]; ones ^= x[20];
    fB = twos & tA;    twos ^= tA;
    csa(eA, fours, fours, fA, fB);
    sB = eights & eA;  eights ^= eA;
    planes[0] = ones;
    planes[1] = twos;
    planes[2] = fours;
    planes[3] = eights;
    planes[4] = sA | sB;
    planes[5] = 0u;
}

// acc += add per lane, an MSA_PLANES-bit ripple add. The host bounds every
// count at MSA_MAX_COUNT, so the final carry is always zero. Only the
// QUIP_MSA_DENSE build sums more than one popcount21.
#ifdef QUIP_MSA_DENSE
inline void add_planes(thread uint* acc, thread const uint* add) {
    uint carry = 0u;
    #pragma unroll
    for (int k = 0; k < MSA_PLANES; ++k) {
        uint a = acc[k];
        uint b = add[k];
        uint t = a ^ b;
        acc[k] = t ^ carry;
        carry = (a & b) | (t & carry);
    }
}
#endif

// Lanes whose 6-bit counter is <= limit (bit-serial compare, LSB first).
// Branchless: the constant changes on every word update.
inline uint le_constant(thread const uint* planes, int limit) {
    int bound = limit + 1;
    if (bound > MSA_MAX_COUNT) return 0xFFFFFFFFu;
    uint ge = 0xFFFFFFFFu;
    for (int k = 0; k < MSA_PLANES; ++k) {
        uint set = 0u - uint((bound >> k) & 1);
        uint p = planes[k];
        uint both = p & ge;
        uint either = p ^ ge;
        ge = both | (either & ~set);
    }
    return ~ge;
}

// Most random planes one Bernoulli mask reads. A lane still open after the
// last bit of the cutoff equals the cutoff and is rejected, so each test has
// probability exactly cut / 2^32.
#define MSA_BERNOULLI_BITS 32

// Lanes of `care` whose own uniform falls below p. Each lane compares a
// 32-bit uniform of its own with cut = floor(p 2^32) bit by bit from the top,
// one fresh random plane per bit (bit r of the plane is lane r's bit): a lane
// whose bit is below the cutoff's bit succeeds, one above it fails, and an
// equal lane stays open. Each plane settles about half of the open lanes.
// The walk stops when no lane is open or no set bit of the cutoff is left,
// since an open lane then fails. p >= 1 and p <= 0 decide without a draw.
inline uint bernoulli_lanes(float p, uint care, thread RngState& rng) {
    if (p >= 1.0f) {
        return care;
    }
    // p < 1, so p * 2^32 rounds to at most 2^32 - 256 and fits a uint.
    uint cut = (p > 0.0f) ? uint(p * 4294967296.0f) : 0u;
    if (cut == 0u) {
        return 0u;
    }
    int last = int(ctz(cut));
    uint below = 0u;
    uint open = care;
    for (int b = MSA_BERNOULLI_BITS - 1; b >= last && open != 0u; --b) {
        uint r = xoshiro128starstar(rng);
        if ((cut >> uint(b)) & 1u) {
            below |= open & ~r;
            open &= r;
        } else {
            open &= ~r;
        }
    }
    return below;
}

// MANDATORY: every lane draws for itself. Lanes that share a draw make the
// same move in the same state, so replicas merge and a job returns a few
// distinct reads (CUDA faa3846e, QUI-2590).
//
// Lanes that flip. `planes` holds the satisfied count L of each lane and d
// is the bond count, field included. A flip costs c = 2L - d steps of
// 2 beta: lanes with c <= 0 flip, and a lane with c > 0 flips with
// probability exp(-2 beta c), that is after a run of Bernoulli successes:
// q1 = exp(-2 beta) for the first step of an odd d, q2 = exp(-4 beta) for
// the first step of an even d and for every later step, since the costs of
// one spin step by two. The walk stops when no lane is left.
inline uint metropolis_lanes(thread const uint* planes, int d, float q1, float q2,
                             thread RngState& rng) {
    int flat = d >> 1;  // the largest L of cost c <= 0
    uint accept = le_constant(planes, flat);
    uint alive = bernoulli_lanes((d & 1) ? q1 : q2, ~accept, rng);
    for (int j = 1; alive != 0u; ++j) {
        // le_constant admits every lane once flat + j reaches d.
        uint upto = le_constant(planes, flat + j);
        accept |= upto & alive;
        alive = bernoulli_lanes(q2, alive & ~upto, rng);
    }
    return accept;
}

// Wide bit-plane helpers for a binary row past MSA_SPARSE_MAX_DEG. A 32-bit
// port of CUDA fe2a9fd: each plane is one bit of the 32 lanes.
#ifdef QUIP_MSA_UNIT_WIDE
inline void add_planes_wide(thread uint* acc, thread const uint* add5) {
    uint carry = 0u;
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        uint a = acc[k];
        uint b = (k < 5) ? add5[k] : 0u;
        uint t = a ^ b;
        acc[k] = t ^ carry;
        carry = (a & b) | (t & carry);
    }
}

inline uint le_constant_wide(thread const uint* planes, int limit) {
    int bound = limit + 1;
    if (bound >= (1 << MSA_WIDE_PLANES)) {
        return 0xFFFFFFFFu;
    }
    uint ge = 0xFFFFFFFFu;
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        uint set = 0u - uint((bound >> k) & 1);
        uint p = planes[k];
        uint both = p & ge;
        uint either = p ^ ge;
        ge = both | (either & ~set);
    }
    return ~ge;
}

inline void add_const_wide(thread uint* dst, thread const uint* src, int c) {
    uint carry = 0u;
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        uint a = src[k];
        uint b = 0u - uint((c >> k) & 1);
        uint t = a ^ b;
        dst[k] = t ^ carry;
        carry = (a & b) | (t & carry);
    }
}

inline uint le_planes_wide(thread const uint* a, thread const uint* b) {
    uint le = 0xFFFFFFFFu;
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        uint ak = a[k];
        uint bk = b[k];
        le = (~ak & bk) | (~(ak ^ bk) & le);
    }
    return le;
}
#endif

// ==============================================================================
// Coupling sources
// ==============================================================================
// The sweep and the energy read couplings through one of these. `bond(p)`
// gives the lanes where CSR slot p's coupling is negative and whether it is
// nonzero; `coupling(p, r)` gives lane r's coupling value.

struct Bond {
    uint neg;
    bool nonzero;
};

// One model per word: every lane shares an int8 coupling per slot.
struct ModelCouplings {
    device const int8_t* j;
    device const int8_t* h;
    inline Bond bond(int p) const {
        int J = int(j[p]);
        return Bond{(J < 0) ? 0xFFFFFFFFu : 0u, J != 0};
    }
    inline int field(int var) const { return int(h[var]); }
    inline int coupling(int p, int r) const { return int(j[p]); }
    inline bool visits_every_node() const { return false; }
};

// Eight models per word, couplings +-1 and no fields. Lane r belongs to
// model r % 8, and bit g of masks[p] is set where model g's coupling at
// slot p is -1, so the byte repeated four times is the lane mask.
struct ScreenCouplings {
    device const uchar* masks;
    inline Bond bond(int p) const {
        return Bond{uint(masks[p]) * 0x01010101u, true};
    }
    inline int field(int var) const { return 0; }
    inline int coupling(int p, int r) const {
        return ((uint(masks[p]) >> uint(r & 7)) & 1u) ? -1 : 1;
    }
    inline bool visits_every_node() const { return false; }
};

// Entries of buffer 29, the host's layout of a weighted dispatch
// (`sampler::WeightedLayout`): the largest `|h_i| + sum_j |J_ij|` in
// coefficient steps, the bits of one packed partial sum (8, 16, or 32), the
// entries of the I32 rung threshold table (zero for none, and zero on the
// float lane), the word of the threadgroup(0) allocation where the table
// starts, past the spin words, then one entry per colour class: the bytes of
// a word one thread updates (1, 2, or 4), or zero for one thread per lane.
// The buffer is device memory, so a colouring past 4 KB still fits.
#define MSA_LAYOUT_FIELD_MAX 0
#define MSA_LAYOUT_SUM_BITS  1
#define MSA_LAYOUT_KT_LEN    2
#define MSA_LAYOUT_KT_OFFSET 3
#define MSA_LAYOUT_SPLITS    4

// The layout and this thread's place in its SIMD group. The I32 lane also
// holds the rung threshold table in threadgroup memory, after the spin words.
struct WeightedLayout {
    device const int* words;
    uint simd_lane;
    uint simd_group;
#if !defined(QUIP_FLOAT) && !defined(QUIP_MSA_LANE_F32)
    threadgroup ushort* kt;
#endif
};

#ifdef QUIP_FLOAT
// One model per word with `float` couplings and fields (the float lane).
// The layout is the integer lane's: every node is visited, and a colour
// class runs one thread per lane or 1, 2, or 4 bytes of a word per thread.
struct WeightedCouplings {
    device const float* j;
    device const float* h;
    WeightedLayout layout;
    inline float field(int var) const { return h[var]; }
    inline float coupling(int p) const { return j[p]; }
    inline bool visits_every_node() const { return true; }
};
typedef float weighted_coef_t;
typedef float weighted_field_t;
#else
// One model per word with `int` couplings and fields in scale units. The
// integer lane also carries the batch's fixed -ln(u) acceptance table
// (NEGLOG_LEN entries) and the problem's own (beta_fixed, cut) per rung,
// which follow the table in the same buffer. Metropolis accepts when
// de < 0, or de == 0 and k < MSA_ZERO_ACCEPT, or
// de <= cut && long(de) * beta_fixed < table[k]. QUIP_MSA_LANE_F32 keeps the
// integer coefficients and omits the table.

#ifdef QUIP_WIDE_I8
// The QUIP_WIDE_I8 build holds `h` and `J` as `int8_t` in scale units and
// widens them to `int` on every read, so the fields and the acceptance test
// equal the plain build's.
struct WeightedCouplings {
    device const int8_t* j;
    device const int8_t* h;
#ifndef QUIP_MSA_LANE_F32
    device const long* wide_accept;
    device const long* rungs;   // this problem's (beta_fixed, cut) pairs
#endif
    WeightedLayout layout;
    inline int field(int var) const { return int(h[var]); }
    inline int coupling(int p) const { return int(j[p]); }
    inline bool visits_every_node() const { return true; }
};
typedef int8_t weighted_coef_t;
typedef int weighted_field_t;
#else
struct WeightedCouplings {
    device const int* j;
    device const int* h;
#ifndef QUIP_MSA_LANE_F32
    device const long* wide_accept;
    device const long* rungs;   // this problem's (beta_fixed, cut) pairs
#endif
    WeightedLayout layout;
    inline int field(int var) const { return h[var]; }
    inline int coupling(int p) const { return j[p]; }
    inline bool visits_every_node() const { return true; }
};
typedef int weighted_coef_t;
typedef int weighted_field_t;
#endif
#endif

// ==============================================================================
// Spin stores
// ==============================================================================
// Where a threadgroup's spin words live. `TgSpins` keeps every word in
// threadgroup memory (every unit entry, and the weighted entry when the
// model fits). `SplitSpins` keeps words [0, k) in threadgroup memory and
// words [k, N) in this threadgroup's slice of `persistent_state`, which the
// kernel already holds for every node, so a spilled word needs no copy at a
// chunk boundary. Placement changes neither the RNG stream nor the update
// order, so a spilled run returns the reads of an all-threadgroup run.

// The `bytes` bytes (1, 2, or 4) of a word from byte `chunk * bytes`, in
// the low bits. Apple GPUs are little-endian, so byte b holds lanes
// 8b..8b+7. Each store writes only those bytes.
inline uint part_get(threadgroup uint* word, int chunk, int bytes) {
    if (bytes == 4) {
        return *word;
    }
    if (bytes == 2) {
        return uint(reinterpret_cast<threadgroup ushort*>(word)[chunk]);
    }
    return uint(reinterpret_cast<threadgroup uchar*>(word)[chunk]);
}

inline uint part_get(device uint* word, int chunk, int bytes) {
    if (bytes == 4) {
        return *word;
    }
    if (bytes == 2) {
        return uint(reinterpret_cast<device ushort*>(word)[chunk]);
    }
    return uint(reinterpret_cast<device uchar*>(word)[chunk]);
}

inline void part_set(threadgroup uint* word, int chunk, int bytes, uint value) {
    if (bytes == 4) {
        *word = value;
    } else if (bytes == 2) {
        reinterpret_cast<threadgroup ushort*>(word)[chunk] = ushort(value);
    } else {
        reinterpret_cast<threadgroup uchar*>(word)[chunk] = uchar(value);
    }
}

inline void part_set(device uint* word, int chunk, int bytes, uint value) {
    if (bytes == 4) {
        *word = value;
    } else if (bytes == 2) {
        reinterpret_cast<device ushort*>(word)[chunk] = ushort(value);
    } else {
        reinterpret_cast<device uchar*>(word)[chunk] = uchar(value);
    }
}

struct TgSpins {
    threadgroup uint* tg;
    inline uint get(int var) const { return tg[var]; }
    inline void set(int var, uint word) const { tg[var] = word; }
    // Byte `chunk * bytes` onward of `var`'s word, `bytes` of 1, 2, or 4, in
    // the low bits. A thread that owns those bytes reads and writes only
    // them, while other threads write the other bytes of the word.
    inline uint get_bytes(int var, int chunk, int bytes) const {
        return part_get(tg + var, chunk, bytes);
    }
    inline void set_bytes(int var, int chunk, int bytes, uint value) const {
        part_set(tg + var, chunk, bytes, value);
    }
    // Words that live in threadgroup memory: every word.
    inline int shared(int n) const { return n; }
    inline void barrier() const { threadgroup_barrier(mem_flags::mem_threadgroup); }
};

struct SplitSpins {
    threadgroup uint* tg;
    device uint* spill;  // this threadgroup's persistent slice, indexed by node
    int k;
    inline uint get(int var) const { return (var < k) ? tg[var] : spill[var]; }
    inline void set(int var, uint word) const {
        if (var < k) {
            tg[var] = word;
        } else {
            spill[var] = word;
        }
    }
    inline uint get_bytes(int var, int chunk, int bytes) const {
        return (var < k) ? part_get(tg + var, chunk, bytes)
                         : part_get(spill + var, chunk, bytes);
    }
    inline void set_bytes(int var, int chunk, int bytes, uint value) const {
        if (var < k) {
            part_set(tg + var, chunk, bytes, value);
        } else {
            part_set(spill + var, chunk, bytes, value);
        }
    }
    inline int shared(int n) const { return min(k, n); }
    // A spilled word another thread of this threadgroup wrote must be visible
    // after the barrier, so the barrier orders device memory too.
    inline void barrier() const {
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
};

// Per-lane energy in milli of the spin words in `state` for the nodes this
// thread owns (var = tid, tid + gsz, ...). h*spin*1000 per node plus one
// directed CSR half-edge J*si*sj*500 per slot; a self-loop is stored once,
// so it uses 1000.
template <typename Couplings, typename Spins>
inline void lane_energies(
    thread int* ener,
    Spins state,
    device const int* row_ptr,
    device const int* col_ind,
    Couplings couplings,
    int n, uint tid, uint gsz
) {
    for (int r = 0; r < MSA_LANES; ++r) {
        ener[r] = 0;
    }
    for (uint var = tid; var < uint(n); var += gsz) {
        int bi = int(state.get(int(var)));
        int pstart = row_ptr[var];
        int pend = row_ptr[var + 1];
        int h = couplings.field(int(var));
        for (int r = 0; r < MSA_LANES; ++r) {
            int spin = ((bi >> r) & 1) ? -1 : 1;
            ener[r] += h * spin * 1000;
        }
#ifdef QUIP_MSA_DENSE
        // The same terms as the unrolled loop, over the whole row. A short
        // row visits the same slots in the same order.
        for (int p = pstart; p < pend; ++p) {
            if (couplings.bond(p).nonzero) {
                int nb = col_ind[p];
                int nbword = int(state.get(nb));
                int coeff = (nb == int(var)) ? 1000 : 500;
                for (int r = 0; r < MSA_LANES; ++r) {
                    int spin = ((bi >> r) & 1) ? -1 : 1;
                    int sj = ((nbword >> r) & 1) ? -1 : 1;
                    ener[r] += couplings.coupling(p, r) * spin * sj * coeff;
                }
            }
        }
#else
        for (int q = 0; q < MSA_UNIT_MAX_DEG; ++q) {
            int p = pstart + q;
            if (p < pend && couplings.bond(p).nonzero) {
                int nb = col_ind[p];
                int nbword = int(state.get(nb));
                int coeff = (nb == int(var)) ? 1000 : 500;
                for (int r = 0; r < MSA_LANES; ++r) {
                    int spin = ((bi >> r) & 1) ? -1 : 1;
                    int sj = ((nbword >> r) & 1) ? -1 : 1;
                    ener[r] += couplings.coupling(p, r) * spin * sj * coeff;
                }
            }
        }
#endif
    }
}

// The screen's couplings are all +-1 with no fields, so a lane's energy is
// 500 * (slots - 2 * satisfied) over this thread's directed CSR slots.
// Count satisfied bonds bit-sliced: popcount21 gives each node's per-lane
// count, and a 16-plane ripple add sums them, about 80 operations a node
// instead of a loop over 32 lanes per slot.
template <typename Spins>
inline void lane_energies(
    thread int* ener,
    Spins state,
    device const int* row_ptr,
    device const int* col_ind,
    ScreenCouplings couplings,
    int n, uint tid, uint gsz
) {
    uint acc[16];
    for (int k = 0; k < 16; ++k) {
        acc[k] = 0u;
    }
    int slots = 0;
    for (uint var = tid; var < uint(n); var += gsz) {
        uint bi = state.get(var);
        int pstart = row_ptr[var];
        int pend = row_ptr[var + 1];
        uint x[MSA_UNIT_MAX_DEG + 1];
        for (int q = 0; q < MSA_UNIT_MAX_DEG; ++q) {
            int p = pstart + q;
            x[q] = (p < pend) ? (couplings.bond(p).neg ^ bi ^ state.get(col_ind[p])) : 0u;
        }
        x[MSA_UNIT_MAX_DEG] = 0u;
        slots += pend - pstart;
        uint planes[MSA_PLANES];
        popcount21(x, planes);
        uint carry = 0u;
        for (int k = 0; k < 16; ++k) {
            uint b = (k < MSA_PLANES) ? planes[k] : 0u;
            uint a = acc[k];
            acc[k] = a ^ b ^ carry;
            carry = (a & b) | (carry & (a ^ b));
        }
    }
    for (int r = 0; r < MSA_LANES; ++r) {
        int satisfied = 0;
        for (int k = 0; k < 16; ++k) {
            satisfied |= int((acc[k] >> uint(r)) & 1u) << k;
        }
        ener[r] = 500 * (slots - 2 * satisfied);
    }
}

// Weighted energies can pass `int` range (fields reach WIDE_MAX_FIELD
// per node), so the host scores every weighted read and never reads these.
template <typename Spins>
inline void lane_energies(
    thread int* ener,
    Spins state,
    device const int* row_ptr,
    device const int* col_ind,
    WeightedCouplings couplings,
    int n, uint tid, uint gsz
) {
    for (int r = 0; r < MSA_LANES; ++r) {
        ener[r] = 0;
    }
}

// Satisfied-bond count of `var` across the 32 lanes, into `planes`, and the
// bond count (field included). The field rides in input 21 of the first
// chunk. Later chunks leave that input zero and add their planes. The
// caller decides the flips with `metropolis_lanes`.
#ifdef QUIP_MSA_DENSE
template <typename Couplings, typename Spins>
inline int count_satisfied(
    Couplings couplings,
    device const int* col_ind,
    Spins state,
    int var, int pstart, int pend, int h,
    thread uint* planes
) {
    int d = 0;
    bool first = true;
    uint bi = 0u;
    for (int base = pstart; first || base < pend; base += MSA_UNIT_MAX_DEG) {
        int nb[MSA_UNIT_MAX_DEG];
        uint neg[MSA_UNIT_MAX_DEG];
        bool nz[MSA_UNIT_MAX_DEG];
        #pragma unroll
        for (int q = 0; q < MSA_UNIT_MAX_DEG; ++q) {
            int p = base + q;
            bool ok = p < pend;
            Bond bond = ok ? couplings.bond(p) : Bond{0u, false};
            nb[q] = ok ? col_ind[p] : 0;
            neg[q] = bond.neg;
            nz[q] = bond.nonzero;
        }
        if (first) {
            bi = state.get(var);
        }
        uint x[MSA_UNIT_MAX_DEG + 1];
        #pragma unroll
        for (int q = 0; q < MSA_UNIT_MAX_DEG; ++q) {
            if (nz[q]) {
                uint sj = state.get(nb[q]);
                x[q] = neg[q] ^ bi ^ sj;
                d += 1;
            } else {
                x[q] = 0u;
            }
        }
        if (first) {
            x[MSA_UNIT_MAX_DEG] = (h != 0) ? ((h < 0) ? ~bi : bi) : 0u;
            d += (h != 0);
            popcount21(x, planes);
            first = false;
        } else {
            x[MSA_UNIT_MAX_DEG] = 0u;
            uint part[MSA_PLANES];
            popcount21(x, part);
            add_planes(planes, part);
        }
    }
    return d;
}
#endif

// Exact O(log d) bit-sliced Metropolis for a binary row past
// MSA_SPARSE_MAX_DEG. `wide_cut[0..23]` holds the bit probabilities and
// `wide_cut[24..48]` the overflow probability, both filled once per rung.
// Each thread stops on its own mask. A SIMD-group ballot would pull every
// thread in the group down the longest row, and that regressed mixed-degree
// graphs on Apple M4 Max.
#ifdef QUIP_MSA_UNIT_WIDE
template <typename Couplings, typename Spins>
inline uint unit_accept_wide(
    Couplings couplings,
    device const int* col_ind,
    Spins state,
    int var, int pstart, int pend, int h,
    float q1, float q2,
    threadgroup const float* wide_cut,
    thread RngState& rng
) {
    uint planes[MSA_WIDE_PLANES];
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        planes[k] = 0u;
    }
    int d = 0;
    bool first_chunk = true;
    uint bi = state.get(var);
    for (int base = pstart; first_chunk || base < pend; base += MSA_UNIT_MAX_DEG) {
        int nb[MSA_UNIT_MAX_DEG];
        uint neg[MSA_UNIT_MAX_DEG];
        bool nz[MSA_UNIT_MAX_DEG];
        #pragma unroll
        for (int q = 0; q < MSA_UNIT_MAX_DEG; ++q) {
            int p = base + q;
            bool ok = p < pend;
            Bond bond = ok ? couplings.bond(p) : Bond{0u, false};
            nb[q] = ok ? col_ind[p] : 0;
            neg[q] = bond.neg;
            nz[q] = bond.nonzero;
        }
        uint x[MSA_UNIT_MAX_DEG + 1];
        #pragma unroll
        for (int q = 0; q < MSA_UNIT_MAX_DEG; ++q) {
            if (nz[q]) {
                uint sj = state.get(nb[q]);
                x[q] = neg[q] ^ bi ^ sj;
                d += 1;
            } else {
                x[q] = 0u;
            }
        }
        if (first_chunk) {
            x[MSA_UNIT_MAX_DEG] = (h != 0) ? ((h < 0) ? ~bi : bi) : 0u;
            d += (h != 0);
            first_chunk = false;
        } else {
            x[MSA_UNIT_MAX_DEG] = 0u;
        }
        uint part[MSA_PLANES];
        popcount21(x, part);
        add_planes_wide(planes, part);
    }

    int flat = d >> 1;
    uint settled = le_constant_wide(planes, flat);
    uint alive = ~settled;
    if (alive == 0u) {
        return settled;
    }
    uint first = bernoulli_lanes((d & 1) ? q1 : q2, alive, rng);
    int max_k = d - flat - 1;
    int B = (max_k > 0) ? (32 - int(clz(uint(max_k)))) : 0;
    uint overflow = (B > 0)
        ? bernoulli_lanes(wide_cut[MSA_WIDE_BITS + B], first, rng)
        : 0u;
    uint care = first & ~overflow;
    if (care == 0u) {
        return settled | overflow;
    }

    uint g_planes[MSA_WIDE_PLANES];
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        g_planes[k] = 0u;
    }
    for (int b = 0; b < B && care != 0u; ++b) {
        float pb = wide_cut[b];
        if (pb == 0.0f) {
            break;
        }
        g_planes[b] = bernoulli_lanes(pb, (b < B) ? care : 0u, rng);
    }
    uint thresh[MSA_WIDE_PLANES];
    add_const_wide(thresh, g_planes, flat + 1);
    return settled | overflow | (care & le_planes_wide(planes, thresh));
}
#endif

// Lanes of `var`'s word that flip this update. `q1` and `q2` are
// exp(-2 beta) and exp(-4 beta) of the rung. The unit overload counts
// satisfied bonds bit-sliced and draws each lane's flip with
// `metropolis_lanes`. A row past MSA_SPARSE_MAX_DEG takes `unit_accept_wide`.
template <typename Couplings, typename Spins>
inline uint flip_mask(
    Couplings couplings,
    device const int* my_csr_row_ptr,
    device const int* my_csr_col_ind,
    Spins state,
    int var, int beta_idx, float two_beta, float q1, float q2,
    thread RngState& rng, uint word_seed, int rung, int sweep
#ifdef QUIP_MSA_UNIT_WIDE
    , threadgroup const float* wide_cut
#endif
) {
    int pstart = my_csr_row_ptr[var];
    int pend = my_csr_row_ptr[var + 1];
    int h = couplings.field(var);

#ifdef QUIP_MSA_UNIT_WIDE
    if (pend - pstart > MSA_SPARSE_MAX_DEG) {
        return unit_accept_wide(couplings, my_csr_col_ind, state, var, pstart, pend, h,
                                q1, q2, wide_cut, rng);
    }
#endif
#ifdef QUIP_MSA_DENSE
    // A row past one chunk. The unrolled body below stays the path for every
    // shorter row, including every leaf of a dense model and the slot kernels.
    if (pend - pstart > MSA_UNIT_MAX_DEG) {
        uint planes[MSA_PLANES];
        int d = count_satisfied(couplings, my_csr_col_ind, state, var, pstart, pend, h, planes);
        return metropolis_lanes(planes, d, q1, q2, rng);
    }
#endif

    // Prefetch every neighbour index and coupling before touching threadgroup
    // memory. Padded and zero-bond slots skip the spin load, since node 0 may
    // be in this colour class.
    int nb[MSA_UNIT_MAX_DEG];
    uint neg[MSA_UNIT_MAX_DEG];
    bool nz[MSA_UNIT_MAX_DEG];
    #pragma unroll
    for (int q = 0; q < MSA_UNIT_MAX_DEG; ++q) {
        int p = pstart + q;
        bool ok = p < pend;
        Bond bond = ok ? couplings.bond(p) : Bond{0u, false};
        nb[q] = ok ? my_csr_col_ind[p] : 0;
        neg[q] = bond.neg;
        nz[q] = bond.nonzero;
    }

    uint bi = state.get(var);
    uint x[MSA_UNIT_MAX_DEG + 1];
    int d = 0;
    #pragma unroll
    for (int q = 0; q < MSA_UNIT_MAX_DEG; ++q) {
        if (nz[q]) {
            // Set on the replicas where bond q is satisfied.
            uint sj = state.get(nb[q]);
            x[q] = neg[q] ^ bi ^ sj;
            d += 1;
        } else {
            x[q] = 0u;
        }
    }
    // A field is one more bond to a spin pinned at +1.
    x[MSA_UNIT_MAX_DEG] = (h != 0) ? ((h < 0) ? ~bi : bi) : 0u;
    d += (h != 0);

    uint planes[MSA_PLANES];
    popcount21(x, planes);
    return metropolis_lanes(planes, d, q1, q2, rng);
}

inline uint msa_mix32(uint z) {
    return splitmix32(z);
}

// Per-lane hash of a word update's keyed base: a splitmix32 finaliser of
// `(draw, lane)`, so the 32 lanes draw independently (CUDA 66d4b30: shared
// draws let replicas collapse into one minimum). `lane` is mixed with an odd
// multiplier and addition rather than XOR so it cannot cancel linear terms in
// `draw`. The weighted integer and float lanes pass `msa_draw_base` and keep
// no RNG stream. The unit and dense paths advance an xoshiro128** stream once
// per word update.
inline uint lane_hash(uint draw, int lane) {
    return msa_mix32(draw + uint(lane) * 0x27d4eb2du);
}

// The dense-matrix float lane's uniform. 23 bits keep `k + 0.5f` exact, so
// u lies in (0, 1) (CUDA 02b5ac7).
inline float lane_uniform(uint draw, int lane) {
    return (float(lane_hash(draw, lane) >> 9) + 0.5f) * 1.1920929e-7f;
}

// Flat moves accept k < MSA_ZERO_ACCEPT of 65,536, which is u < 0.9375.
// CUDA spells this MSA_ZERO_ACCEPT (quip-solver-cuda 24e46eca).
#define MSA_ZERO_ACCEPT 61440u

// Keyed hash of the word seed, anneal-relative rung, sweep, and spin.
// Each coordinate is mixed nonlinearly with `msa_mix32` before folding in the
// next, so no linear XOR relation across `(word, rung, sweep, spin, lane)`
// can collide (in particular, `word_seed`'s `0x9e3779b1` stride cannot cancel
// the rung's `0x9e3779b9` stride and `lane`). `lane_hash` then mixes the
// replica.
inline uint msa_draw_base(uint word_seed, int rung, int sweep, int spin) {
    uint h = msa_mix32(word_seed);
    h = msa_mix32(h + uint(rung) * 0x9e3779b9u);
    h = msa_mix32(h + uint(sweep) * 0x85ebca6bu);
    return msa_mix32(h + uint(spin) * 0xc2b2ae35u);
}

// 23-bit midpoint uniform. Division by 2^23 is exact in float, and 0.9375
// is 61440/65536, so index 7,864,319 accepts a flat move and 7,864,320 rejects.
inline float lane_uniform_23(uint h) {
    return (float(h >> 9) + 0.5f) / 8388608.0f;
}

#ifdef QUIP_FLOAT
// `g` is `-s * field` for spin s. The uphill cost is `2 * g`. A negative
// cost accepts, a flat move accepts `u < 0.9375`, and a positive cost
// accepts `u < exp(-beta * 2 * g)`. The exponent is never positive here, so
// `exp` underflows to zero instead of overflowing.
inline bool float_metropolis(float g, float beta, uint h) {
    float u = lane_uniform_23(h);
    if (g < 0.0f) {
        return true;
    }
    if (g == 0.0f) {
        return u < 0.9375f;
    }
    return u < precise::exp(-beta * (2.0f * g));
}

// Accepted flips of `NL` lanes (8, 16, or 32) of `var` from lane `shift`, as
// bits 0..NL-1. Each lane's field starts at `h` and adds the CSR row in tiles
// of MSA_WEIGHTED_TILE. A padded slot has J = 0 and reads the tile's first
// neighbour, which is in another colour class, so no slot loads a word this
// class writes. `bi` holds this thread's lanes in place.
template <int NL, typename Spins>
inline uint float_flips(
    WeightedCouplings couplings,
    device const int* my_csr_col_ind,
    Spins state,
    int var, int pstart, int pend, uint bi, int shift,
    uint draw_base, float beta
) {
    float acc[NL];
    float h = couplings.field(var);
    #pragma unroll
    for (int l = 0; l < NL; ++l) {
        acc[l] = h;
    }
    for (int base = pstart; base < pend; base += MSA_WEIGHTED_TILE) {
        int nb[MSA_WEIGHTED_TILE];
        float jj[MSA_WEIGHTED_TILE];
        #pragma unroll
        for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
            int p = base + q;
            bool has = p < pend;
            nb[q] = my_csr_col_ind[has ? p : base];
            jj[q] = has ? couplings.coupling(p) : 0.0f;
        }
        uint sw[MSA_WEIGHTED_TILE];
        #pragma unroll
        for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
            sw[q] = state.get(nb[q]) >> uint(shift);
        }
        #pragma unroll
        for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
            uint s = sw[q];
            float jv = jj[q];
            #pragma unroll
            for (int l = 0; l < NL; ++l) {
                // Spin bit 1 is -1. A padded slot has J = 0.
                acc[l] += ((s >> uint(l)) & 1u) ? -jv : jv;
            }
        }
    }
    uint accept = 0u;
    #pragma unroll
    for (int l = 0; l < NL; ++l) {
        float g = ((bi >> uint(shift + l)) & 1u) ? acc[l] : -acc[l];
        bool ok = float_metropolis(g, beta, lane_hash(draw_base, shift + l));
        accept |= uint(ok) << uint(l);
    }
    return accept;
}

template <int SPLIT, typename Spins>
inline void update_class_float_bytes(
    WeightedCouplings couplings,
    device const int* my_csr_row_ptr,
    device const int* my_csr_col_ind,
    Spins state,
    device const int* nodes, int count, float beta,
    uint word_seed, int rung, int sweep, uint tid, uint gsz
) {
    constexpr int CHUNK_SHIFT = SPLIT == 4 ? 0 : SPLIT == 2 ? 1 : 2;
    constexpr int CHUNKS = 1 << CHUNK_SHIFT;
    constexpr int NL = 8 * SPLIT;
    for (int item = int(tid); item < count * CHUNKS; item += int(gsz)) {
        int chunk = item & (CHUNKS - 1);
        int var = nodes[item >> CHUNK_SHIFT];
        int pstart = my_csr_row_ptr[var];
        int pend = my_csr_row_ptr[var + 1];
        int shift = chunk * NL;
        uint own = state.get_bytes(var, chunk, SPLIT);
        uint bi = own << uint(shift);
        uint draw_base = msa_draw_base(word_seed, rung, sweep, var);
        uint accept = float_flips<NL>(couplings, my_csr_col_ind, state, var, pstart, pend, bi,
                                      shift, draw_base, beta);
        state.set_bytes(var, chunk, SPLIT, own ^ accept);
    }
}

// The float lane has no rung table. `two_beta` is `2 * beta`, so the test
// the call site already built is this rung's beta.
inline float rung_test(WeightedCouplings couplings, int beta_idx, float two_beta,
                       uint tid, uint gsz) {
    (void)couplings;
    (void)beta_idx;
    (void)tid;
    (void)gsz;
    return two_beta * 0.5f;
}

// One colour class of the float lane. The host sets the work of each class
// (`MSA_LAYOUT_SPLITS`): a class of at most one node per SIMD group runs one
// thread per lane, and a SIMD group's ballot gives its first thread the word
// to write. A larger class gives each thread 1, 2, or 4 bytes of a word.
// Every lane draws `lane_hash(msa_draw_base(...), lane)` and every node is
// visited, so the split does not change which replicas draw.
template <typename Spins>
inline void update_class(
    WeightedCouplings couplings,
    device const int* my_csr_row_ptr,
    device const int* my_csr_col_ind,
    Spins state,
    device const int* nodes, int count, int color, float beta,
    int beta_idx, float two_beta, float q1, float q2,
    thread RngState& rng, uint word_seed, int rung, int sweep, uint skip,
    uint tid, uint gsz, thread ulong& accept_count
#ifdef QUIP_MSA_UNIT_WIDE
    , threadgroup const float* wide_cut
#endif
) {
#ifdef QUIP_MSA_UNIT_WIDE
    (void)wide_cut;
#endif
    (void)beta_idx;
    (void)two_beta;
    (void)q1;
    (void)q2;
    (void)rng;
    (void)skip;
    (void)accept_count;
    int split = couplings.layout.words[MSA_LAYOUT_SPLITS + color];
    if (split == 0) {
        uint group = couplings.layout.simd_group;
        if (group < uint(count)) {
            int var = nodes[group];
            int lane = int(couplings.layout.simd_lane);
            int pstart = my_csr_row_ptr[var];
            int pend = my_csr_row_ptr[var + 1];
            float field = couplings.field(var);
            for (int base = pstart; base < pend; base += MSA_WEIGHTED_TILE) {
                int nb[MSA_WEIGHTED_TILE];
                float jj[MSA_WEIGHTED_TILE];
                // A padded slot has J = 0 and reads the tile's first
                // neighbour, which is in another colour class.
                #pragma unroll
                for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                    int p = base + q;
                    bool ok = p < pend;
                    nb[q] = my_csr_col_ind[ok ? p : base];
                    jj[q] = ok ? couplings.coupling(p) : 0.0f;
                }
                #pragma unroll
                for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                    // Spin bit 1 is -1.
                    field += ((state.get(nb[q]) >> uint(lane)) & 1u) ? -jj[q] : jj[q];
                }
            }
            uint bi = state.get(var);
            // g = -s * field for spin s, with s = -1 where bit 1 is set.
            float g = ((bi >> uint(lane)) & 1u) ? field : -field;
            bool ok = float_metropolis(
                g, beta, lane_hash(msa_draw_base(word_seed, rung, sweep, var), lane));
            uint flips = uint(static_cast<simd_vote::vote_t>(simd_ballot(ok)));
            if (lane == 0) {
                state.set(var, bi ^ flips);
            }
        }
        return;
    }
    if (split == 1) {
        update_class_float_bytes<1>(couplings, my_csr_row_ptr, my_csr_col_ind, state, nodes, count,
                                    beta, word_seed, rung, sweep, tid, gsz);
    } else if (split == 2) {
        update_class_float_bytes<2>(couplings, my_csr_row_ptr, my_csr_col_ind, state, nodes, count,
                                    beta, word_seed, rung, sweep, tid, gsz);
    } else {
        update_class_float_bytes<4>(couplings, my_csr_row_ptr, my_csr_col_ind, state, nodes, count,
                                    beta, word_seed, rung, sweep, tid, gsz);
    }
}
#else
#ifdef QUIP_MSA_LANE_F32
// `beta` is the schedule value, already scaled by scale_milli/1000. `de` is
// the uphill cost in coefficient steps.
//
// Rounding boundary: the integer field sum is exact, but float(de) is exact
// only up to 2^24. The admitted fields reach WIDE_MAX_FIELD (268,435,000),
// so 2*g stays below 2^29, where adjacent floats are 32 steps apart. It
// rounds to that spacing, and precise::exp rounds again. Where u lies within that error of the exact probability, an
// uphill decision can differ from exact arithmetic. Example: g = 16,777,231
// at beta 2^-25 rounds 2*g to 33,554,464, and midpoint index 3,085,993
// (u = 0.36787909) then rejects where the exact cost accepts. CUDA casts
// the same way. The admitted field range stays as it is.
inline bool weighted_f32_accept(int de, float beta, uint h) {
    float u = lane_uniform_23(h);
    if (de < 0) {
        return true;
    }
    if (de == 0) {
        return u < 0.9375f;
    }
    return u < precise::exp(-beta * float(de));
}
#else
// Accept de < 0. A flat move accepts when k < MSA_ZERO_ACCEPT. A positive
// cost keeps the fixed-point Metropolis test. k = h >> 16 is the I32 table
// index. cut keeps long(de) * beta_fixed inside the table's range
// (Metal has no 64-bit multiply overflow trap).
inline bool weighted_metropolis(int de, long beta_fixed, int cut, device const long* table, uint h) {
    uint k = h >> 16;
    if (de < 0) {
        return true;
    }
    if (de == 0) {
        return k < MSA_ZERO_ACCEPT;
    }
    return de <= cut && long(de) * beta_fixed < table[k];
}
#endif

#ifndef QUIP_MSA_LANE_F32
// Count of -ln(u) table entries above x: the draws k that accept a scaled
// cost x (quip-solver-cuda's msa_threshold). The table falls strictly, so
// this is the first entry at or below x. Entry k is -ln((k + 0.5) / 65536)
// in 32.32 fixed point, which puts the answer near 65536 * exp(-x / 2^32).
// The two loops move that guess to the exact entry, so the result does not
// depend on the float arithmetic.
inline int msa_threshold(long x, device const long* neglog_table) {
    int k = clamp(int(65536.0f * exp(float(x) * -2.3283064e-10f)), 0, NEGLOG_LEN - 1);
    while (k > 0 && neglog_table[k - 1] <= x) {
        --k;
    }
    while (k < NEGLOG_LEN && neglog_table[k] > x) {
        ++k;
    }
    return k;
}
#endif

// The acceptance test of one rung. A lane whose flip costs 2 * g, with
// g = 2 * Q - A for the weight Q of its satisfied bonds and A = |h| +
// sum |J|, passes `ok(g, h)` for its draw h.
struct RungTest {
#ifdef QUIP_MSA_LANE_F32
    float beta;
#else
    long beta_fixed;
    int cut;
    // Entry g of the rung threshold table counts the draws k that accept a
    // flip of cost 2 * g: MSA_ZERO_ACCEPT at g = 0, the -ln(u) thresholds up
    // to g_lim = min(field_max, cut >> 1), then a zero at kt_last = g_lim + 1,
    // which every cost past the cut reads. kt_last is zero when the rung has
    // no table.
    uint kt_last;
    threadgroup const ushort* kt;
    device const long* neglog_table;
#endif

    inline bool ok(int g, uint h) const {
#ifdef QUIP_MSA_LANE_F32
        return weighted_f32_accept(2 * g, beta, h);
#else
        if (kt_last != 0u) {
            // A cost below zero wraps past kt_last, whose entry rejects,
            // and the first term accepts. kt_last is the same in every
            // thread, so no branch depends on the lane.
            return (g < 0) | ((h >> 16) < uint(kt[min(uint(g), kt_last)]));
        }
        return weighted_metropolis(2 * g, beta_fixed, cut, neglog_table, h);
#endif
    }
};

// The rung's test. The I32 lane builds the rung threshold table when it
// fits the host's `MSA_LAYOUT_KT_LEN` entries and every threshold fits 16
// bits: with beta_fixed at least (neglog[65535] + 1) / 2, a cost of 2 or
// more passes entry 65535, so no threshold reaches 65536. Otherwise it keeps
// the exact -ln(u) comparison. The table and the comparison take the same
// decision for every draw. The barrier closing the last colour class of the
// previous rung keeps the table from changing under a reader.
inline RungTest rung_test(WeightedCouplings couplings, int beta_idx, float two_beta,
                          uint tid, uint gsz) {
    RungTest test;
#ifdef QUIP_MSA_LANE_F32
    test.beta = two_beta * 0.5f;
#else
    ulong rung_off = ulong(beta_idx) * 2ul;
    test.beta_fixed = couplings.rungs[rung_off];
    test.cut = int(couplings.rungs[rung_off + 1ul]);
    test.neglog_table = couplings.wide_accept;
    test.kt = couplings.layout.kt;
    long kt_min_beta = (couplings.wide_accept[NEGLOG_LEN - 1] + 1) / 2;
    int g_lim = min(couplings.layout.words[MSA_LAYOUT_FIELD_MAX], test.cut >> 1);
    bool table = g_lim + 2 <= couplings.layout.words[MSA_LAYOUT_KT_LEN]
        && test.beta_fixed >= kt_min_beta;
    test.kt_last = table ? uint(g_lim + 1) : 0u;
    if (table) {
        for (int g = int(tid); g <= g_lim + 1; g += int(gsz)) {
            ushort entry = 0;
            if (g == 0) {
                entry = ushort(MSA_ZERO_ACCEPT);
            } else if (g <= g_lim) {
                entry = ushort(msa_threshold(2l * long(g) * test.beta_fixed, test.neglog_table));
            }
            couplings.layout.kt[g] = entry;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
    return test;
}

// Adds a bond of weight w to the lanes of `acc` where bit l of `u` is set.
// Register r holds lanes r, r + W, r + 2W, ... in fields of W bits, and
// `ones` has the low bit of every field.
template <int W, int REGS>
inline void msa_add_bond(thread uint* acc, uint u, int w) {
    const uint ones = W == 8 ? 0x01010101u : W == 16 ? 0x00010001u : 1u;
    #pragma unroll
    for (int r = 0; r < REGS; ++r) {
        acc[r] += uint(w) * ((u >> uint(r)) & ones);
    }
}

// Accepted flips of `NL` lanes (8, 16, or 32) of `var`'s word from lane
// `shift`, as bits 0..NL-1. Each lane sums its own field from the prefetched
// couplings and neighbour words. The row is walked once, in tiles of
// MSA_WEIGHTED_TILE, so a row past one unit chunk is complete for every
// `sum_bits`. Keeping `NL` a template constant keeps `field[NL]` in scalar
// registers without thread-private stack spills.
template <int NL, typename Spins>
inline uint lane_flips(
    WeightedCouplings couplings,
    device const int* my_csr_col_ind,
    Spins state,
    int var, int pstart, int pend, uint bi, int shift,
    uint draw_base, RungTest test
) {
    int h = couplings.field(var);
    int field[NL];
    #pragma unroll
    for (int l = 0; l < NL; ++l) {
        field[l] = h;
    }
    // Every index and coupling of a tile is loaded before any spin word. A
    // padded slot has J = 0 and reads the tile's first neighbour, which is in
    // another colour class, so no slot loads a word this class writes.
    for (int base = pstart; base < pend; base += MSA_WEIGHTED_TILE) {
        int nb[MSA_WEIGHTED_TILE];
        int jj[MSA_WEIGHTED_TILE];
        #pragma unroll
        for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
            int p = base + q;
            bool ok = p < pend;
            nb[q] = my_csr_col_ind[ok ? p : base];
            jj[q] = ok ? couplings.coupling(p) : 0;
        }
        uint sw[MSA_WEIGHTED_TILE];
        #pragma unroll
        for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
            sw[q] = state.get(nb[q]) >> uint(shift);
        }
        #pragma unroll
        for (int l = 0; l < NL; ++l) {
            int f = field[l];
            #pragma unroll
            for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                // Spin bit 1 is -1. Missing neighbours have J = 0.
                f += ((sw[q] >> uint(l)) & 1u) ? -jj[q] : jj[q];
            }
            field[l] = f;
        }
    }
    uint accept = 0u;
    #pragma unroll
    for (int l = 0; l < NL; ++l) {
        int lane = shift + l;
        // g = -s * field for spin s, with s = -1 where bit 1 is set.
        int g = ((bi >> uint(lane)) & 1u) ? field[l] : -field[l];
        accept |= uint(test.ok(g, lane_hash(draw_base, lane))) << uint(l);
    }
    return accept;
}

// Accepted flips of `NL` lanes (8, 16, or 32) of `var`'s word from lane
// `shift`, as bits 0..NL-1. `bi` holds this thread's lanes of the word in
// place and zero elsewhere. A neighbour is in another colour class, so no
// thread writes its word during this step.
//
// In lane l the flip costs 2 * g, g = 2 * Q - A (`RungTest`). Bond j is
// satisfied where sign(J) ^ b_i ^ b_j is set, and the field is a bond to a
// spin pinned at +1. Q is at most A, so W-bit fields hold it while the
// host's field bound is below 2^W, and 32 / W lanes share a register: one
// shift, one mask and one multiply-add add a bond to every lane of the
// register (quip-solver-cuda 62b6dc6a). Lanes past `NL` collect at most A
// too, so no field carries into the next. The row is walked once in tiles
// of MSA_WEIGHTED_TILE: each tile loads its indexes and couplings before the
// neighbour words that need the indexes. Integer sums are exact in any
// order, so the packing and the tiling do not change a decision.
template <int W, int NL, typename Spins>
inline uint packed_flips(
    WeightedCouplings couplings,
    device const int* my_csr_col_ind,
    Spins state,
    int var, int pstart, int pend, uint bi, int shift,
    uint draw_base, RungTest test
) {
    const uint field_mask = W == 8 ? 0xffu : W == 16 ? 0xffffu : 0xffffffffu;
    constexpr int REGS = W < NL ? W : NL;
    uint acc[REGS];
    #pragma unroll
    for (int r = 0; r < REGS; ++r) {
        acc[r] = 0u;
    }
    int h = couplings.field(var);
    int a = abs(h);
    msa_add_bond<W, REGS>(acc, (bi ^ (h < 0 ? ~0u : 0u)) >> uint(shift), a);
    for (int base = pstart; base < pend; base += MSA_WEIGHTED_TILE) {
        int nb[MSA_WEIGHTED_TILE];
        int jj[MSA_WEIGHTED_TILE];
        // A padded slot has J = 0 and reads the tile's first neighbour,
        // which is in another colour class, so no slot loads a word this
        // class writes.
        #pragma unroll
        for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
            int p = base + q;
            bool ok = p < pend;
            nb[q] = my_csr_col_ind[ok ? p : base];
            jj[q] = ok ? couplings.coupling(p) : 0;
        }
        uint su[MSA_WEIGHTED_TILE];
        #pragma unroll
        for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
            // Spin bit 1 is -1.
            su[q] = (state.get(nb[q]) ^ bi ^ (jj[q] < 0 ? ~0u : 0u)) >> uint(shift);
            jj[q] = abs(jj[q]);
            a += jj[q];
        }
        #pragma unroll
        for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
            msa_add_bond<W, REGS>(acc, su[q], jj[q]);
        }
    }
    uint accept = 0u;
    #pragma unroll
    for (int m = 0; W * m < NL; ++m) {
        #pragma unroll
        for (int r = 0; r < REGS; ++r) {
            int lane = W * m + r;
            int q = int((acc[r] >> uint(W * m)) & field_mask);
            bool ok = test.ok(2 * q - a, lane_hash(draw_base, shift + lane));
            accept |= uint(ok) << uint(lane);
        }
    }
    return accept;
}

template <int SPLIT, typename Spins>
inline void update_class_weighted_bytes(
    WeightedCouplings couplings,
    device const int* my_csr_row_ptr,
    device const int* my_csr_col_ind,
    Spins state,
    device const int* nodes, int count, int sum_bits, RungTest test,
    uint word_seed, int rung, int sweep, uint tid, uint gsz
) {
    constexpr int CHUNK_SHIFT = SPLIT == 4 ? 0 : SPLIT == 2 ? 1 : 2;
    constexpr int CHUNKS = 1 << CHUNK_SHIFT;
    constexpr int NL = 8 * SPLIT;
    for (int item = int(tid); item < count * CHUNKS; item += int(gsz)) {
        int chunk = item & (CHUNKS - 1);
        int var = nodes[item >> CHUNK_SHIFT];
        int pstart = my_csr_row_ptr[var];
        int pend = my_csr_row_ptr[var + 1];
        int shift = chunk * NL;
        uint own = state.get_bytes(var, chunk, SPLIT);
        uint bi = own << uint(shift);
        uint draw_base = msa_draw_base(word_seed, rung, sweep, var);
        uint accept;
        if (sum_bits == 8 && NL > 8) {
            accept = packed_flips<8, NL>(couplings, my_csr_col_ind, state, var, pstart, pend,
                                         bi, shift, draw_base, test);
        } else if (sum_bits == 16 && NL > 16) {
            accept = packed_flips<16, NL>(couplings, my_csr_col_ind, state, var, pstart, pend,
                                          bi, shift, draw_base, test);
        } else {
            accept = lane_flips<NL>(couplings, my_csr_col_ind, state, var, pstart, pend,
                                    bi, shift, draw_base, test);
        }
        state.set_bytes(var, chunk, SPLIT, own ^ accept);
    }
}

// One colour class of the integer weighted build (quip-solver-cuda
// 62b6dc6a, 40a51947). The host sets the work of each class
// (`MSA_LAYOUT_SPLITS`): a class of at most one node per SIMD group runs one
// thread per lane, and a SIMD group's ballot gives its first thread the
// word to write. A larger class gives each thread 1, 2, or 4 bytes of a
// word, the fewest whose work items fit in the threads, and each thread
// reads and writes only its own bytes. When multiple lanes pack into one
// 32-bit register (`sum_bits < NL`: 8-bit fields at 16 or 32 lanes, or
// 16-bit fields at 32 lanes), the thread uses `packed_flips`. Otherwise
// `lane_flips` sums one scalar register per lane across the whole row in
// tiles of `MSA_WEIGHTED_TILE`. Every lane draws
// `lane_hash(msa_draw_base(word_seed, rung, sweep, var), lane)`, so the
// split and the sums do not change a decision. Every node is visited.
template <typename Spins>
inline void update_class(
    WeightedCouplings couplings,
    device const int* my_csr_row_ptr,
    device const int* my_csr_col_ind,
    Spins state,
    device const int* nodes, int count, int color, RungTest test,
    int beta_idx, float two_beta, float q1, float q2,
    thread RngState& rng, uint word_seed, int rung, int sweep, uint skip,
    uint tid, uint gsz, thread ulong& accept_count
#ifdef QUIP_MSA_UNIT_WIDE
    , threadgroup const float* wide_cut
#endif
) {
#ifdef QUIP_MSA_UNIT_WIDE
    // The generic overload reads the table. This one only shares its signature.
    (void)wide_cut;
#endif
    int split = couplings.layout.words[MSA_LAYOUT_SPLITS + color];
    if (split == 0) {
        uint group = couplings.layout.simd_group;
        if (group < uint(count)) {
            int var = nodes[group];
            int lane = int(couplings.layout.simd_lane);
            int pstart = my_csr_row_ptr[var];
            int pend = my_csr_row_ptr[var + 1];
            int field = couplings.field(var);
            for (int base = pstart; base < pend; base += MSA_WEIGHTED_TILE) {
                int nb[MSA_WEIGHTED_TILE];
                int jj[MSA_WEIGHTED_TILE];
                // A padded slot has J = 0 and reads the tile's first
                // neighbour, which is in another colour class.
                #pragma unroll
                for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                    int p = base + q;
                    bool ok = p < pend;
                    nb[q] = my_csr_col_ind[ok ? p : base];
                    jj[q] = ok ? couplings.coupling(p) : 0;
                }
                #pragma unroll
                for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                    // Spin bit 1 is -1.
                    field += ((state.get(nb[q]) >> uint(lane)) & 1u) ? -jj[q] : jj[q];
                }
            }
            uint bi = state.get(var);
            // g = -s * field for spin s, with s = -1 where bit 1 is set.
            int g = ((bi >> uint(lane)) & 1u) ? field : -field;
            bool ok = test.ok(g, lane_hash(msa_draw_base(word_seed, rung, sweep, var), lane));
            uint flips = uint(static_cast<simd_vote::vote_t>(simd_ballot(ok)));
            if (lane == 0) {
                state.set(var, bi ^ flips);
            }
        }
        return;
    }
    int sum_bits = couplings.layout.words[MSA_LAYOUT_SUM_BITS];
    if (split == 1) {
        update_class_weighted_bytes<1>(couplings, my_csr_row_ptr, my_csr_col_ind, state, nodes,
                                       count, sum_bits, test, word_seed, rung, sweep, tid, gsz);
    } else if (split == 2) {
        update_class_weighted_bytes<2>(couplings, my_csr_row_ptr, my_csr_col_ind, state, nodes,
                                       count, sum_bits, test, word_seed, rung, sweep, tid, gsz);
    } else {
        update_class_weighted_bytes<4>(couplings, my_csr_row_ptr, my_csr_col_ind, state, nodes,
                                       count, sum_bits, test, word_seed, rung, sweep, tid, gsz);
    }
}
#endif

// The unit and screen builds have no rung table. The float lane returns its
// beta from its own `rung_test`.
template <typename Couplings>
inline int rung_test(Couplings couplings, int beta_idx, float two_beta, uint tid, uint gsz) {
    return 0;
}

// Whether the acceptance draws are keyed hashes, which need no RNG stream
// past the initial spins: the weighted integer and float builds. Every other
// build carries its xoshiro128** streams across dispatches.
template <typename Couplings>
inline bool keyed_draws(Couplings couplings) {
    return false;
}

inline bool keyed_draws(WeightedCouplings couplings) {
    (void)couplings;
    return true;
}

// One colour class of the unit and screen builds: the threads split the
// class one node at a time, and each updates the 32 lanes of its node's
// word. `skip` is the node this sweep leaves out.
template <typename Couplings, typename Spins, typename Test>
inline void update_class(
    Couplings couplings,
    device const int* my_csr_row_ptr,
    device const int* my_csr_col_ind,
    Spins state,
    device const int* nodes, int count, int color, Test test,
    int beta_idx, float two_beta, float q1, float q2,
    thread RngState& rng, uint word_seed, int rung, int sweep, uint skip,
    uint tid, uint gsz, thread ulong& accept_count
#ifdef QUIP_MSA_UNIT_WIDE
    , threadgroup const float* wide_cut
#endif
) {
    for (uint k = tid; k < uint(count); k += gsz) {
        int var = nodes[k];
        if (uint(var) == skip) {
            continue;
        }
        uint accept = flip_mask(couplings, my_csr_row_ptr, my_csr_col_ind,
                                state, var, beta_idx, two_beta, q1, q2, rng,
                                word_seed, rung, sweep
#ifdef QUIP_MSA_UNIT_WIDE
                                , wide_cut
#endif
                                );
        state.set(var, state.get(var) ^ accept);
#ifdef QUIP_MSA_DIAGNOSTICS
        accept_count += ulong(popcount(accept));
#endif
    }
}

// ==============================================================================
// Kernel
// ==============================================================================
// One threadgroup per (problem, word): threadgroup_position_in_grid.x =
// problem_id * words + word. Threads split each colour class; a barrier
// closes every class so no thread reads a neighbour mid-update. Buffer
// indices 0..15 match every other kernel in this crate, 16..18 and 20 match
// the Gibbs colour-block bindings, 19 carries `words`, and 21..24 match the
// Gibbs chunk bindings. The batch entries add 27..29: `shared_spins` on a
// spill or dense-matrix build, and the sweep window on every batch entry.

template <typename Couplings, typename Spins>
static inline void msa_body(
    device const int* my_csr_row_ptr,
    device const int* my_csr_col_ind,
    Couplings couplings,
    device const float* beta_schedule,
    device const uint* src_state,
    device uint* dst_state,
    device const uint* src_rng,
    device uint* dst_rng,
    device int* final_energies,
    device int8_t* final_samples,
    device const int* color_block_starts,
    device const int* color_block_counts,
    device const int* color_node_indices,
    int N, int num_reads, int num_colors, int sweeps_per_beta, int sweep_start, int sweep_end,
    int beta_start, int beta_end, uint init_seed,
    // The anneal these rungs belong to: the seed its words share, its first
    // rung and its last. They place a sweep within the anneal however the
    // host splits the anneal into dispatches and sweep windows.
    uint word_seed, int first_beta, int last_beta,
    bool fresh, bool persist,
    bool write_output, bool write_samples,
    uint w, uint tid, uint gsz,
#ifdef QUIP_MSA_DIAGNOSTICS
    device ulong* diag_accept_counts,
    device int* diag_energy_partials,
#endif
    Spins state,
    threadgroup atomic_int* lane_total
#ifdef QUIP_MSA_UNIT_WIDE
    , threadgroup float* wide_cut
#endif
) {
    // Per-thread flips across this chunk's sweeps, kept by the diagnostic build.
    ulong accept_count = 0;

    if (tid < uint(MSA_LANES)) {
        atomic_store_explicit(&lane_total[tid], 0, memory_order_relaxed);
    }

    int n = N;
    int packed_size = (n + 7) / 8;

    RngState rng = {0u, 0u, 0u, 0u};
    if (fresh) {
        // A new anneal: seed per (threadgroup, thread) and draw random words.
        rng = seed_rng(init_seed);
        for (uint var = tid; var < uint(n); var += gsz) {
            state.set(int(var), xoshiro128starstar(rng));
        }
    } else {
        // Continuation chunk: threadgroup memory does not survive dispatches,
        // so rebuild the threadgroup words and the RNG stream from device
        // memory. Spilled words already live there. A keyed build has no
        // stream to rebuild.
        if (!keyed_draws(couplings)) {
            rng.s0 = src_rng[0];
            rng.s1 = src_rng[1];
            rng.s2 = src_rng[2];
            rng.s3 = src_rng[3];
        }
        for (uint var = tid; var < uint(state.shared(n)); var += gsz) {
            state.set(int(var), src_state[var]);
        }
    }
    state.barrier();

    for (int beta_idx = beta_start; beta_idx < beta_end; beta_idx++) {
        float beta = beta_schedule[beta_idx];

        float two_beta = 2.0f * beta;
        // Acceptance of one and two steps of unit cost at this rung.
        float q1 = precise::exp(-two_beta);
        float q2 = precise::exp(-2.0f * two_beta);
        auto test = rung_test(couplings, beta_idx, two_beta, tid, gsz);
#ifdef QUIP_MSA_UNIT_WIDE
        // Bit probabilities in wide_cut[0..23], overflow probabilities in
        // wide_cut[24..48]. Threads 0..23 write both slots; thread 24 writes
        // wide_cut[48] only. Dispatch width is MSA_THREADS (1024).
        if (tid < uint(MSA_WIDE_BITS)) {
            float x = ldexp(-4.0f * beta, int(tid));
            if (x < -45.0f) {
                wide_cut[tid] = 0.0f;
            } else {
                float rb = precise::exp(x);
                wide_cut[tid] = rb / (1.0f + rb);
            }
        }
        if (tid <= uint(MSA_WIDE_BITS)) {
            float ox = ldexp(-4.0f * beta, int(tid));
            int slot = MSA_WIDE_BITS + int(tid);
            if (ox >= 0.0f) {
                wide_cut[slot] = 1.0f;
            } else if (ox < -45.0f) {
                wide_cut[slot] = 0.0f;
            } else {
                wide_cut[slot] = precise::exp(ox);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

        for (int sweep = sweep_start; sweep < sweep_end; sweep++) {
            // The last sweep of the anneal leaves no node out, so every node
            // is settled at the coldest rung. `sweep` counts from the start
            // of the rung, whatever window this dispatch runs.
            bool last_sweep = beta_idx == last_beta && sweep == sweeps_per_beta - 1;
            // Weighted integer and float lanes visit every node. Unit and screen
            // still leave one node out, except on the last sweep.
            int rung = beta_idx - first_beta;
            uint skip = (last_sweep || couplings.visits_every_node())
                ? MSA_NO_SIT_OUT
                : sit_out_node(word_seed, rung, sweep, n);
            for (int color = 0; color < num_colors; color++) {
                int block_start = color_block_starts[color];
                int block_count = color_block_counts[color];

                update_class(couplings, my_csr_row_ptr, my_csr_col_ind, state,
                             &color_node_indices[block_start], block_count, color, test,
                             beta_idx, two_beta, q1, q2, rng, word_seed, rung, sweep, skip,
                             tid, gsz, accept_count
#ifdef QUIP_MSA_UNIT_WIDE
                             , wide_cut
#endif
                             );
                state.barrier();
            }
        }
    }

    // Persist for the next chunk (the host decides whether one follows).
    // The barrier closing the last colour class already synchronised
    // `state`, and each thread writes a disjoint stride. Spilled words are
    // already in `dst_state`, so only the threadgroup words are copied.
    if (persist) {
        if (!keyed_draws(couplings)) {
            dst_rng[0] = rng.s0;
            dst_rng[1] = rng.s1;
            dst_rng[2] = rng.s2;
            dst_rng[3] = rng.s3;
        }
        for (uint var = tid; var < uint(state.shared(n)); var += gsz) {
            dst_state[var] = state.get(int(var));
        }
    }

    // Energies. The diagnostic build keeps its per-(thread, lane) partials on
    // every chunk; the production build reduces them only when requested.
#ifdef QUIP_MSA_DIAGNOSTICS
    bool need_energy = true;
#else
    bool need_energy = write_output;
#endif
    if (need_energy) {
        int ener[MSA_LANES];
        lane_energies(ener, state, my_csr_row_ptr, my_csr_col_ind, couplings,
                      n, tid, gsz);
#ifdef QUIP_MSA_DIAGNOSTICS
        device int* dst = diag_energy_partials;
        for (int r = 0; r < MSA_LANES; ++r) {
            dst[r] = ener[r];
        }
#endif
        if (write_output) {
            for (int r = 0; r < MSA_LANES; ++r) {
                int s = simd_sum(ener[r]);
                if (simd_is_first()) {
                    atomic_fetch_add_explicit(&lane_total[r], s, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (write_output && tid < uint(MSA_LANES)) {
        int read = int(w) * MSA_LANES + int(tid);
        if (read < num_reads) {
            final_energies[read] =
                atomic_load_explicit(&lane_total[tid], memory_order_relaxed);
        }
    }

#ifdef QUIP_MSA_DIAGNOSTICS
    // Per-thread accepted-flip counter for this chunk (overwritten per chunk;
    // no atomics, one disjoint write per thread).
    diag_accept_counts[0] = accept_count;
#endif

    // Pack lane r of this word as read w * 32 + r (bit 1 == spin -1, LSB
    // first per byte). (lane, byte) pairs are spread over the threadgroup;
    // each pair owns one output byte, so there are no write races.
    if (!write_samples) {
        return;
    }
    int total = MSA_LANES * packed_size;
    for (int idx = int(tid); idx < total; idx += int(gsz)) {
        int lane = idx / packed_size;
        int b = idx - lane * packed_size;
        int read = int(w) * MSA_LANES + lane;
        if (read >= num_reads) {
            continue;
        }
        uint byte = 0u;
        int base = b * 8;
        for (int bit = 0; bit < 8; ++bit) {
            int var = base + bit;
            if (var < n) {
                byte |= ((state.get(var) >> uint(lane)) & 1u) << uint(bit);
            }
        }
        uint out = uint(read) * uint(packed_size) + uint(b);
        final_samples[out] = as_type<int8_t>(uchar(byte));
    }
}

#ifdef QUIP_MSA_DIAGNOSTICS
kernel void msa_anneal_diag(
#else
kernel void msa_anneal(
#endif
    device const int* csr_row_ptr [[buffer(0)]],
    device const int* csr_col_ind [[buffer(1)]],
    device const int8_t* csr_J_vals [[buffer(2)]],
    device const int* row_ptr_offsets [[buffer(3)]], // unused by msa: the CSR structure is shared
    device const int* col_ind_offsets [[buffer(4)]],

    constant int& N [[buffer(5)]],
    constant int& num_betas [[buffer(6)]],
    constant int& sweeps_per_beta [[buffer(7)]],
    device const uint* seeds [[buffer(8)]],                // [num_problems] RNG seed of each problem

    device const float* beta_schedule [[buffer(9)]],

    device int8_t* final_samples [[buffer(10)]],           // [num_problems * num_reads * packed_size]
    device int* final_energies [[buffer(11)]],             // [num_problems * num_reads] milli, last chunk only

    constant int& num_threadgroups [[buffer(12)]],         // num_problems * words
    constant int& num_problems [[buffer(13)]],
    constant int& num_reads [[buffer(14)]],

    device const int8_t* csr_h_vals [[buffer(15)]],

    device const int* color_block_starts [[buffer(16)]],
    device const int* color_block_counts [[buffer(17)]],
    device const int* color_node_indices [[buffer(18)]],

    constant int& words [[buffer(19)]],                    // words per problem = num_reads / 32
    constant int& num_colors [[buffer(20)]],

    constant int& beta_start [[buffer(21)]],               // first beta index this chunk (0 = init)
    constant int& beta_count [[buffer(22)]],               // betas to process this chunk
    device uint* persistent_state [[buffer(23)]],          // [num_threadgroups * N] spin words
    device uint* persistent_rng [[buffer(24)]],            // [num_threadgroups * group_size * 4]
#ifdef QUIP_MSA_DIAGNOSTICS
    device ulong* diag_accept_counts [[buffer(25)]],       // [num_threadgroups * group_size] per-thread flips
    device int* diag_energy_partials [[buffer(29)]],       // [num_threadgroups * group_size * 32] per-(thread, lane)
#endif
#ifdef QUIP_MSA_SPILL
    constant int& shared_spins [[buffer(26)]],             // K: words kept in threadgroup memory
#endif
    constant int& sweep_start [[buffer(27)]],              // first sweep of each rung this chunk
    constant int& sweep_count [[buffer(28)]],              // sweeps of each rung this chunk
    threadgroup uint* state [[threadgroup(0)]],            // [N], or [K] when spilled; sized by the host

    uint3 threadgroup_pos [[threadgroup_position_in_grid]],
    uint3 thread_pos_in_group [[thread_position_in_threadgroup]],
    uint3 threads_per_group [[threads_per_threadgroup]]
) {
    threadgroup atomic_int lane_total[MSA_LANES];
#ifdef QUIP_MSA_UNIT_WIDE
    threadgroup float wide_cut[2 * MSA_WIDE_BITS + 1];
#endif
    uint tg = threadgroup_pos.x;
    if (tg >= uint(num_threadgroups)) {
        return;
    }
    uint tid = thread_pos_in_group.x;
    uint gsz = threads_per_group.x;
    uint problem_id = tg / uint(words);
    uint w = tg - problem_id * uint(words);
    int beta_end = min(beta_start + beta_count, num_betas);
    // This problem's own seed, mixed with the word's index within the
    // problem: a job's reads do not depend on its neighbours or its slot.
    uint base_seed = seeds[problem_id];
    uint word_seed = (base_seed ? base_seed : 1u) ^ (w * 2654435761u);
    uint init_seed = word_seed ^ (tid * 2246822519u);
    ModelCouplings couplings{&csr_J_vals[col_ind_offsets[problem_id]],
                             &csr_h_vals[problem_id * uint(N)]};
    // A window [sweep_start, sweep_end) of every rung in [beta_start,
    // beta_end). Whole rungs send 0 and sweeps_per_beta, which is the range
    // the slot entries hard-code.
    int sweep_end = min(sweep_start + sweep_count, sweeps_per_beta);
    bool fresh = beta_start == 0 && sweep_start == 0;
    bool last = beta_end >= num_betas && sweep_end >= sweeps_per_beta;
    device uint* my_state = &persistent_state[tg * uint(N)];
#ifdef QUIP_MSA_SPILL
    SplitSpins spins{state, my_state, shared_spins};
#else
    TgSpins spins{state};
#endif
    msa_body(csr_row_ptr, csr_col_ind, couplings,
             &beta_schedule[ulong(problem_id) * ulong(num_betas)],
             my_state, my_state,
             &persistent_rng[(tg * gsz + tid) * 4], &persistent_rng[(tg * gsz + tid) * 4],
             &final_energies[problem_id * uint(num_reads)],
             &final_samples[problem_id * uint(num_reads) * uint((N + 7) / 8)],
             color_block_starts, color_block_counts, color_node_indices,
             N, num_reads, num_colors, sweeps_per_beta, sweep_start, sweep_end, beta_start, beta_end,
             init_seed, word_seed, 0, num_betas - 1, fresh, true, last,
             true, w, tid, gsz,
#ifdef QUIP_MSA_DIAGNOSTICS
             &diag_accept_counts[tg * gsz + tid],
             &diag_energy_partials[(tg * gsz + tid) * MSA_LANES],
#endif
             spins, lane_total
#ifdef QUIP_MSA_UNIT_WIDE
             , wide_cut
#endif
             );
}

#ifndef QUIP_MSA_DIAGNOSTICS
// `msa_anneal` for weighted models: buffers 2 and 15 hold `int` coefficients
// in scale units (the milli value divided by the batch's common divisor s)
// and buffer 25 the fixed -ln(u) table plus (beta_fixed, cut) per problem
// and rung. Buffer 9 holds num_betas betas per problem.
// The QUIP_FLOAT build reads `float` coefficients and binds no buffer 25.
// The QUIP_MSA_LANE_F32 build keeps integer coefficients and binds no buffer 25.
// Both keyed lanes bind the layout at buffer 29 and keep no RNG stream.
// Energies are left to the host.
kernel void msa_anneal_weighted(
    device const int* csr_row_ptr [[buffer(0)]],
    device const int* csr_col_ind [[buffer(1)]],
    device const weighted_coef_t* csr_J_vals [[buffer(2)]],
    device const int* row_ptr_offsets [[buffer(3)]], // unused: the CSR structure is shared
    device const int* col_ind_offsets [[buffer(4)]],

    constant int& N [[buffer(5)]],
    constant int& num_betas [[buffer(6)]],
    constant int& sweeps_per_beta [[buffer(7)]],
    device const uint* seeds [[buffer(8)]],                // [num_problems] RNG seed of each problem

    device const float* beta_schedule [[buffer(9)]],

    device int8_t* final_samples [[buffer(10)]],
    device int* final_energies [[buffer(11)]],

    constant int& num_threadgroups [[buffer(12)]],
    constant int& num_problems [[buffer(13)]],
    constant int& num_reads [[buffer(14)]],

    device const weighted_coef_t* csr_h_vals [[buffer(15)]],

    device const int* color_block_starts [[buffer(16)]],
    device const int* color_block_counts [[buffer(17)]],
    device const int* color_node_indices [[buffer(18)]],

    constant int& words [[buffer(19)]],
    constant int& num_colors [[buffer(20)]],

    constant int& beta_start [[buffer(21)]],
    constant int& beta_count [[buffer(22)]],
    device uint* persistent_state [[buffer(23)]],
#if !defined(QUIP_FLOAT) && !defined(QUIP_MSA_LANE_F32)
    device const long* wide_accept [[buffer(25)]],
#endif
    constant int& shared_spins [[buffer(26)]],             // K, read by the QUIP_MSA_SPILL build
    constant int& sweep_start [[buffer(27)]],              // first sweep of each rung this chunk
    constant int& sweep_count [[buffer(28)]],              // sweeps of each rung this chunk
    device const int* weighted_layout [[buffer(29)]],      // MSA_LAYOUT_* entries
    // [N], or [K] when spilled, then the I32 lane's rung threshold table
    // from word MSA_LAYOUT_KT_OFFSET when it has entries; sized by the host.
    threadgroup uint* state [[threadgroup(0)]],

    uint3 threadgroup_pos [[threadgroup_position_in_grid]],
    uint3 thread_pos_in_group [[thread_position_in_threadgroup]],
    uint3 threads_per_group [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    threadgroup atomic_int lane_total[MSA_LANES];
#ifdef QUIP_MSA_UNIT_WIDE
    threadgroup float wide_cut[2 * MSA_WIDE_BITS + 1];
#endif
    uint tg = threadgroup_pos.x;
    if (tg >= uint(num_threadgroups)) {
        return;
    }
    uint tid = thread_pos_in_group.x;
    uint gsz = threads_per_group.x;
    uint problem_id = tg / uint(words);
    uint w = tg - problem_id * uint(words);
    int beta_end = min(beta_start + beta_count, num_betas);
    // This problem's own seed, mixed with the word's index within the
    // problem: a job's reads do not depend on its neighbours or its slot.
    uint base_seed = seeds[problem_id];
    uint word_seed = (base_seed ? base_seed : 1u) ^ (w * 2654435761u);
    uint init_seed = word_seed ^ (tid * 2246822519u);
#if defined(QUIP_FLOAT)
    WeightedCouplings couplings{&csr_J_vals[col_ind_offsets[problem_id]],
                                &csr_h_vals[problem_id * uint(N)],
                                WeightedLayout{weighted_layout, simd_lane, simd_group}};
#elif defined(QUIP_MSA_LANE_F32)
    WeightedCouplings couplings{&csr_J_vals[col_ind_offsets[problem_id]],
                                &csr_h_vals[problem_id * uint(N)],
                                WeightedLayout{weighted_layout, simd_lane, simd_group}};
#else
    // This problem's rungs follow the table: rung r is pair
    // problem_id * num_betas + r.
    WeightedCouplings couplings{
        &csr_J_vals[col_ind_offsets[problem_id]], &csr_h_vals[problem_id * uint(N)], wide_accept,
        wide_accept + ulong(NEGLOG_LEN) + 2ul * ulong(problem_id) * ulong(num_betas),
        WeightedLayout{weighted_layout, simd_lane, simd_group,
                       reinterpret_cast<threadgroup ushort*>(
                           state + weighted_layout[MSA_LAYOUT_KT_OFFSET])}};
#endif
    // A window [sweep_start, sweep_end) of every rung in [beta_start,
    // beta_end): the host sends either whole rungs or one rung's window.
    int sweep_end = min(sweep_start + sweep_count, sweeps_per_beta);
    bool fresh = beta_start == 0 && sweep_start == 0;
    bool last = beta_end >= num_betas && sweep_end >= sweeps_per_beta;
    device uint* my_state = &persistent_state[tg * uint(N)];
    // The QUIP_MSA_SPILL build keeps words [shared_spins, N) in device
    // memory; every other build keeps all N in threadgroup memory. A runtime
    // choice between the two cost about 0.4% of the Advantage2 rate
    // (docs/perf/2026-11-12-msa-spill.md), so the host picks the build.
#ifdef QUIP_MSA_SPILL
    SplitSpins spins{state, my_state, shared_spins};
#else
    TgSpins spins{state};
#endif
    msa_body(csr_row_ptr, csr_col_ind, couplings,
             &beta_schedule[ulong(problem_id) * ulong(num_betas)], my_state, my_state,
             nullptr, nullptr,
             &final_energies[problem_id * uint(num_reads)],
             &final_samples[problem_id * uint(num_reads) * uint((N + 7) / 8)],
             color_block_starts, color_block_counts, color_node_indices,
             N, num_reads, num_colors, sweeps_per_beta, sweep_start, sweep_end, beta_start,
             beta_end, init_seed, word_seed, 0, num_betas - 1, fresh, true, last, true, w, tid,
             gsz, spins, lane_total
#ifdef QUIP_MSA_UNIT_WIDE
             , wide_cut
#endif
             );
}

struct SlotStep {
    uint slot;        // storage index for h, J, schedule, state, rng, outputs
    int  beta_start;  // 0 = initialise spins and RNG from seed
    int  beta_count;  // rungs this step
    int  num_betas;   // this slot's schedule length
    uint seed;        // this anneal's seed folded to 32 bits, never 0
    uint flags;       // bit 0: write energies and packed samples
                      // bit 2: start a fresh anneal at beta_start
    int  anneal_start; // schedule position where this step's anneal started
    int  anneal_end;   // schedule position where it ends
};

kernel void msa_anneal_slots(
    device const int* csr_row_ptr [[buffer(0)]],
    device const int* csr_col_ind [[buffer(1)]],
    device const int8_t* csr_J_vals [[buffer(2)]],
    device const int* row_ptr_offsets [[buffer(3)]], // unused by msa: the CSR structure is shared
    constant int& j_stride [[buffer(4)]],

    constant int& N [[buffer(5)]],
    constant int& sched_stride [[buffer(6)]],
    constant int& sweeps_per_beta [[buffer(7)]],
    constant uint& base_seed [[buffer(8)]],

    device const float* beta_schedule [[buffer(9)]],

    device int8_t* final_samples [[buffer(10)]],           // [num_slots * num_reads * packed_size]
    device int* final_energies [[buffer(11)]],             // [num_slots * num_reads] milli, output flag only

    constant int& num_threadgroups [[buffer(12)]],         // num_steps * words
    constant int& num_problems [[buffer(13)]],
    constant int& num_reads [[buffer(14)]],

    device const int8_t* csr_h_vals [[buffer(15)]],

    device const int* color_block_starts [[buffer(16)]],
    device const int* color_block_counts [[buffer(17)]],
    device const int* color_node_indices [[buffer(18)]],

    constant int& words [[buffer(19)]],                    // words per slot = num_reads / 32
    constant int& num_colors [[buffer(20)]],

    constant int& beta_start [[buffer(21)]],               // unused: supplied by the step
    constant int& beta_count [[buffer(22)]],               // unused: supplied by the step
    device uint* persistent_state [[buffer(23)]],          // [num_slots * words * N] spin words
    device uint* persistent_rng [[buffer(24)]],            // [num_slots * words * group_size * 4]
    device const SlotStep* steps [[buffer(25)]],
    threadgroup uint* state [[threadgroup(0)]],            // [N] spin words, sized by the host

    uint3 threadgroup_pos [[threadgroup_position_in_grid]],
    uint3 thread_pos_in_group [[thread_position_in_threadgroup]],
    uint3 threads_per_group [[threads_per_threadgroup]]
) {
    threadgroup atomic_int lane_total[MSA_LANES];
#ifdef QUIP_MSA_UNIT_WIDE
    threadgroup float wide_cut[2 * MSA_WIDE_BITS + 1];
#endif
    uint tg = threadgroup_pos.x;
    if (tg >= uint(num_threadgroups)) {
        return;
    }
    uint tid = thread_pos_in_group.x;
    uint gsz = threads_per_group.x;
    SlotStep st = steps[tg / uint(words)];
    uint w = tg % uint(words);
    uint g = st.slot * uint(words) + w;
    int beta_end = min(st.beta_start + st.beta_count, st.num_betas);
    uint word_seed = st.seed ^ (w * 2654435761u);
    uint init_seed = word_seed ^ (tid * 2246822519u);
    bool write_output = (st.flags & 1u) != 0;
    bool fresh = st.beta_start == 0 || (st.flags & 4u) != 0;
    ModelCouplings couplings{&csr_J_vals[st.slot * uint(j_stride)], &csr_h_vals[st.slot * uint(N)]};
    msa_body(csr_row_ptr, csr_col_ind, couplings, &beta_schedule[st.slot * uint(sched_stride)],
             &persistent_state[g * uint(N)], &persistent_state[g * uint(N)],
             &persistent_rng[(g * gsz + tid) * 4], &persistent_rng[(g * gsz + tid) * 4],
             &final_energies[st.slot * uint(num_reads)],
             &final_samples[st.slot * uint(num_reads) * uint((N + 7) / 8)],
             color_block_starts, color_block_counts, color_node_indices,
             N, num_reads, num_colors, 1, 0, 1, st.beta_start, beta_end, init_seed,
             word_seed, st.anneal_start, st.anneal_end - 1, fresh, true,
             write_output, write_output, w, tid, gsz, TgSpins{state}, lane_total
#ifdef QUIP_MSA_UNIT_WIDE
             , wide_cut
#endif
             );
}

// ==============================================================================
// Nonce-parallel screen
// ==============================================================================
// One threadgroup anneals one word of eight models with four reads each:
// lane r is read r / 8 of model r % 8. Every word runs a complete anneal in
// one dispatch and nothing persists. The prologue builds the word's mask
// bytes in device memory; threadgroup memory cannot hold them beside the
// spin words. A model's row is either its edge sign bits (bit e set where
// edge e has coupling -1) or, in draw mode, its ChaCha8 key: the lease draw
// of quip-protocol's chacha8, where keystream word first_word + e picks
// allowed_j[word % allowed_len] for edge e.

// The draw mode of a dispatch. mode 0 reads sign bits.
struct ScreenDraw {
    uint mode;         // 1: rows are ChaCha8 keys
    uint first_word;   // keystream word of edge 0
    uint allowed_len;  // allowed coupling values, 1..32
    uint neg_table;    // bit k set where allowed_j[k] < 0
};

// Whether keystream word `w` draws a negative coupling. A power-of-two
// value count selects with a mask instead of an integer division.
inline bool draw_negative(constant ScreenDraw& draw, uint w) {
    uint len = draw.allowed_len;
    uint k = (len & (len - 1u)) == 0u ? (w & (len - 1u)) : (w % len);
    return ((draw.neg_table >> k) & 1u) != 0u;
}

// One ChaCha8 block (four double rounds) at block `counter`, stream 0.
template <typename Key>
inline void chacha8_block(Key key, uint counter, thread uint* out) {
    uint s[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
                  key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
                  counter, 0u, 0u, 0u};
    uint x[16];
    for (int i = 0; i < 16; ++i) {
        x[i] = s[i];
    }
#define QR(a, b, c, d)                                   \
    x[a] += x[b]; x[d] ^= x[a]; x[d] = rotate(x[d], 16u); \
    x[c] += x[d]; x[b] ^= x[c]; x[b] = rotate(x[b], 12u); \
    x[a] += x[b]; x[d] ^= x[a]; x[d] = rotate(x[d], 8u);  \
    x[c] += x[d]; x[b] ^= x[c]; x[b] = rotate(x[b], 7u);
    for (int round = 0; round < 4; ++round) {
        QR(0, 4, 8, 12) QR(1, 5, 9, 13) QR(2, 6, 10, 14) QR(3, 7, 11, 15)
        QR(0, 5, 10, 15) QR(1, 6, 11, 12) QR(2, 7, 8, 13) QR(3, 4, 9, 14)
    }
#undef QR
    for (int i = 0; i < 16; ++i) {
        out[i] = x[i] + s[i];
    }
}

struct ScreenWord {
    uint sched;      // offset of this word's betas in beta_schedule
    int  num_betas;  // sweeps, one per beta
    uint seed;       // never 0
    uint pad;
};

kernel void msa_screen(
    device const int* csr_row_ptr [[buffer(0)]],
    device const int* csr_col_ind [[buffer(1)]],
    device uchar* masks [[buffer(2)]],                     // [words * nnz]
    device const uint* rows [[buffer(3)]],                 // [words * 8 * row_words]
    device const uint2* edge_pos [[buffer(4)]],            // [num_edges] CSR slots (ij, ji)
    constant int& N [[buffer(5)]],
    constant int& nnz [[buffer(6)]],
    constant int& num_edges [[buffer(7)]],
    constant int& row_words [[buffer(8)]],                 // edge_words, or 8 in draw mode
    device const float* beta_schedule [[buffer(9)]],
    device int8_t* final_samples [[buffer(10)]],           // [words * 32 * packed_size]
    device int* final_energies [[buffer(11)]],             // [words * 32] milli
    constant int& num_threadgroups [[buffer(12)]],         // words this dispatch
    constant ScreenDraw& draw [[buffer(13)]],
    device const int* color_block_starts [[buffer(16)]],
    device const int* color_block_counts [[buffer(17)]],
    device const int* color_node_indices [[buffer(18)]],
    constant int& num_colors [[buffer(20)]],
    device const ScreenWord* words [[buffer(25)]],
    threadgroup uint* state [[threadgroup(0)]],            // [N] spin words, sized by the host

    uint3 threadgroup_pos [[threadgroup_position_in_grid]],
    uint3 thread_pos_in_group [[thread_position_in_threadgroup]],
    uint3 threads_per_group [[threads_per_threadgroup]]
) {
    threadgroup atomic_int lane_total[MSA_LANES];
#ifdef QUIP_MSA_UNIT_WIDE
    threadgroup float wide_cut[2 * MSA_WIDE_BITS + 1];
#endif
    uint tg = threadgroup_pos.x;
    if (tg >= uint(num_threadgroups)) {
        return;
    }
    uint tid = thread_pos_in_group.x;
    uint gsz = threads_per_group.x;
    ScreenWord word = words[tg];
    device uchar* my_masks = &masks[tg * uint(nnz)];
    device const uint* my_rows = &rows[tg * 8u * uint(row_words)];
    if (draw.mode == 1u) {
        // One thread owns a keystream block for all eight models, so it owns
        // every mask byte of the block's edges.
        uint first = draw.first_word;
        uint end = first + uint(num_edges);
        for (uint b = first / 16u + tid; b * 16u < end; b += gsz) {
            uint bytes[16];
            for (int i = 0; i < 16; ++i) {
                bytes[i] = 0u;
            }
            for (uint g = 0; g < 8u; ++g) {
                uint block[16];
                chacha8_block(&my_rows[g * uint(row_words)], b, block);
                for (int i = 0; i < 16; ++i) {
                    bytes[i] |= uint(draw_negative(draw, block[i])) << g;
                }
            }
            for (uint i = 0; i < 16u; ++i) {
                uint w = b * 16u + i;
                if (w >= first && w < end) {
                    uint2 pos = edge_pos[w - first];
                    my_masks[pos.x] = uchar(bytes[i]);
                    my_masks[pos.y] = uchar(bytes[i]);
                }
            }
        }
    } else {
        for (uint e = tid; e < uint(num_edges); e += gsz) {
            uint shift = e & 31u;
            uint at = e >> 5;
            uint byte = 0u;
            for (uint g = 0; g < 8u; ++g) {
                byte |= ((my_rows[g * uint(row_words) + at] >> shift) & 1u) << g;
            }
            uint2 pos = edge_pos[e];
            my_masks[pos.x] = uchar(byte);
            my_masks[pos.y] = uchar(byte);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    ScreenCouplings couplings{my_masks};
    uint init_seed = word.seed ^ (tid * 2246822519u);
    msa_body(csr_row_ptr, csr_col_ind, couplings, &beta_schedule[word.sched],
             nullptr, nullptr, nullptr, nullptr,
             &final_energies[tg * uint(MSA_LANES)],
             &final_samples[tg * uint(MSA_LANES) * uint((N + 7) / 8)],
             color_block_starts, color_block_counts, color_node_indices,
             N, MSA_LANES, num_colors, 1, 0, 1, 0, word.num_betas, init_seed,
             word.seed, 0, word.num_betas - 1, true, false,
             true, true, 0, tid, gsz, TgSpins{state}, lane_total
#ifdef QUIP_MSA_UNIT_WIDE
             , wide_cut
#endif
             );
}

// Frustration counts of 32 lease models per threadgroup: how many triangles
// and 4-cycles of each model have an odd number of negative couplings. Each
// SIMD group draws keystream blocks with one lane per model, and a ballot
// turns each edge's 32 signs into one word of `signs`, bit m set where model
// m's coupling is negative. Every thread then XORs the words of its share of
// the cycles, so bit m of the result marks a frustrated cycle of model m, and
// counts the marks per model in bit-sliced planes.
#define FRUSTRATION_PLANES 13
#define FRUSTRATION_MAX_PATHS 16
// Diagonals of at least this many paths count by product; 5 count planes
// hold up to 31 paths.
#define FRUSTRATION_PRODUCT_PATHS 7
#define FRUSTRATION_COUNT_PLANES 5
#define FRUSTRATION_TRI_PLANES 11
// Groups of 32 models a count threadgroup takes together. `signs` holds
// their words side by side, so each load serves every group.
#define FRUSTRATION_WIDTH 4
#if FRUSTRATION_WIDTH == 1
typedef uint fword;
#elif FRUSTRATION_WIDTH == 2
typedef uint2 fword;
#else
typedef uint4 fword;
#endif

inline bool marked(fword marks) {
    return any(marks != fword(0u));
}

inline uint lane_word(fword marks, int c) {
#if FRUSTRATION_WIDTH == 1
    return marks;
#else
    return marks[c];
#endif
}

// A bit-sliced counter of 32 models' marks. Plane k holds bit k of each
// model's count. Each level keeps one pending input, so a carry-save add
// combines it with the plane and a second input in five operations, and only
// half of the inputs carry to the next level.
struct MarkCounter {
    fword planes[FRUSTRATION_PLANES];
    fword pending[FRUSTRATION_PLANES];
    uint held;  // bit k set while level k holds a pending input

    void clear() {
        for (int k = 0; k < FRUSTRATION_PLANES; ++k) {
            planes[k] = fword(0u);
            pending[k] = fword(0u);
        }
        held = 0u;
    }

    void add(fword marks) {
        add_at(0, marks);
    }

    // Add each marked model's 2^level.
    void add_at(int level, fword marks) {
        for (int k = level; k < FRUSTRATION_PLANES; ++k) {
            uint bit = 1u << k;
            if ((held & bit) == 0u) {
                pending[k] = marks;
                held |= bit;
                return;
            }
            held &= ~bit;
            fword a = planes[k], b = pending[k];
            fword ab = a ^ b;
            planes[k] = ab ^ marks;
            marks = (a & b) | (marks & ab);
        }
    }

    // Fold the pending inputs into the planes.
    void settle() {
        for (int k = 0; k < FRUSTRATION_PLANES; ++k) {
            if ((held & (1u << k)) != 0u) {
                fword marks = pending[k];
                for (int j = k; j < FRUSTRATION_PLANES && marked(marks); ++j) {
                    fword carry = planes[j] & marks;
                    planes[j] ^= marks;
                    marks = carry;
                }
            }
        }
        held = 0u;
    }
};

// Sum one counter per model over the threadgroup into `total`.
inline void counter_total(thread MarkCounter& counter, uint lane,
                          threadgroup atomic_uint* total) {
    counter.settle();
    for (int c = 0; c < FRUSTRATION_WIDTH; ++c) {
        for (uint m = 0; m < 32u; ++m) {
            uint count = 0u;
            for (int k = 0; k < FRUSTRATION_PLANES; ++k) {
                count |= ((lane_word(counter.planes[k], c) >> m) & 1u) << k;
            }
            count = simd_sum(count);
            if (lane == 0u) {
                atomic_fetch_add_explicit(&total[uint(c) * 32u + m], count, memory_order_relaxed);
            }
        }
    }
}

// Draw 32 models a threadgroup into `signs`: word e of a group holds edge
// e's sign for each of its models, bit m set where model m's coupling is
// negative.
kernel void msa_frustration_draw(
    device const uint* keys [[buffer(0)]],               // [groups * 32 * 8]
    device uint* signs [[buffer(1)]],                    // [groups * num_edges]
    constant ScreenDraw& draw [[buffer(7)]],
    constant uint& num_edges [[buffer(10)]],
    constant uint& num_groups [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]]
) {
    if (group >= num_groups) {
        return;
    }
    // Word e of group g sits at component g % WIDTH of its block's word e.
    uint block_of = group / uint(FRUSTRATION_WIDTH);
    uint component = group % uint(FRUSTRATION_WIDTH);
    device uint* my_signs = &signs[block_of * num_edges * uint(FRUSTRATION_WIDTH) + component];
    uint key[8];
    for (int i = 0; i < 8; ++i) {
        key[i] = keys[(group * 32u + lane) * 8u + uint(i)];
    }
    uint first = draw.first_word;
    uint end = first + num_edges;
    for (uint b = first / 16u + simd; b * 16u < end; b += simds) {
        uint block[16];
        chacha8_block((thread const uint*)key, b, block);
        // Lane i keeps word i's ballot, so the block takes one store.
        uint mine = 0u;
        for (uint i = 0; i < 16u; ++i) {
            uint marks = uint(uint64_t(simd_ballot(draw_negative(draw, block[i]))));
            mine = lane == i ? marks : mine;
        }
        uint w = b * 16u + lane;
        if (lane < 16u && w >= first && w < end) {
            my_signs[(w - first) * uint(FRUSTRATION_WIDTH)] = mine;
        }
    }
}

// Count the frustrated cycles of the drawn models of each group.
kernel void msa_frustration_count(
    device const fword* signs [[buffer(1)]],             // [blocks * num_edges]
    constant uint& num_diagonals [[buffer(2)]],
    constant uint& num_triangles [[buffer(3)]],
    device const uint* diagonal_starts [[buffer(4)]],    // [diagonals + 1] into paths
    device const ushort2* paths [[buffer(5)]],           // (ab, bc) edges of each path
    device const ushort4* triangles [[buffer(6)]],       // edges, w unused
    device uint2* counts [[buffer(8)]],                  // [groups * 32] (triangles, quads)
    constant uint& num_edges [[buffer(10)]],
    constant uint& num_groups [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tri_total[32 * FRUSTRATION_WIDTH];
    threadgroup atomic_uint quad_total[32 * FRUSTRATION_WIDTH];
    if (group * uint(FRUSTRATION_WIDTH) >= num_groups) {
        return;
    }
    if (tid < 32u * uint(FRUSTRATION_WIDTH)) {
        atomic_store_explicit(&tri_total[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&quad_total[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const fword* my_signs = &signs[group * num_edges];

    MarkCounter quads;
    quads.clear();
    for (uint d = tid; d < num_diagonals; d += threads) {
        uint start = diagonal_starts[d];
        uint k = diagonal_starts[d + 1] - start;
        if (k < FRUSTRATION_PRODUCT_PATHS) {
            for (uint i = 0; i + 1u < k; ++i) {
                ushort2 a = paths[start + i];
                fword parity = my_signs[a.x] ^ my_signs[a.y];
                for (uint j = i + 1u; j < k; ++j) {
                    ushort2 b = paths[start + j];
                    quads.add(parity ^ my_signs[b.x] ^ my_signs[b.y]);
                }
            }
            continue;
        }
        // p odd paths of k close p * (k - p) frustrated 4-cycles: count p
        // bit-sliced, subtract it from k, and add the product plane by plane.
        int planes = 32 - int(clz(k));
        fword odd[FRUSTRATION_COUNT_PLANES];
        for (int b = 0; b < FRUSTRATION_COUNT_PLANES; ++b) {
            odd[b] = fword(0u);
        }
        for (uint i = 0; i < k; ++i) {
            ushort2 a = paths[start + i];
            fword carry = my_signs[a.x] ^ my_signs[a.y];
            for (int b = 0; b < planes; ++b) {
                fword next = odd[b] & carry;
                odd[b] ^= carry;
                carry = next;
            }
        }
        fword even[FRUSTRATION_COUNT_PLANES];
        fword borrow = fword(0u);
        for (int b = 0; b < planes; ++b) {
            fword kb = fword(((k >> uint(b)) & 1u) != 0u ? ~0u : 0u);
            even[b] = kb ^ odd[b] ^ borrow;
            borrow = (~kb & (odd[b] | borrow)) | (odd[b] & borrow);
        }
        for (int i = 0; i < planes; ++i) {
            for (int j = 0; j < planes; ++j) {
                fword marks = odd[i] & even[j];
                if (marked(marks)) {
                    quads.add_at(i + j, marks);
                }
            }
        }
    }
    counter_total(quads, lane, quad_total);
    fword tri_planes[FRUSTRATION_TRI_PLANES];
    for (int k = 0; k < FRUSTRATION_TRI_PLANES; ++k) {
        tri_planes[k] = fword(0u);
    }
    for (uint r = tid; r < num_triangles; r += threads) {
        ushort4 e = triangles[r];
        fword marks = my_signs[e.x] ^ my_signs[e.y] ^ my_signs[e.z];
        for (int k = 0; k < FRUSTRATION_TRI_PLANES && marked(marks); ++k) {
            fword carry = tri_planes[k] & marks;
            tri_planes[k] ^= marks;
            marks = carry;
        }
    }
    for (int c = 0; c < FRUSTRATION_WIDTH; ++c) {
        for (uint m = 0; m < 32u; ++m) {
            uint count = 0u;
            for (int k = 0; k < FRUSTRATION_TRI_PLANES; ++k) {
                count |= ((lane_word(tri_planes[k], c) >> m) & 1u) << k;
            }
            count = simd_sum(count);
            if (lane == 0u) {
                atomic_fetch_add_explicit(&tri_total[uint(c) * 32u + m], count, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u * uint(FRUSTRATION_WIDTH)) {
        counts[group * 32u * uint(FRUSTRATION_WIDTH) + tid] = uint2(atomic_load_explicit(&tri_total[tid], memory_order_relaxed),
                                          atomic_load_explicit(&quad_total[tid], memory_order_relaxed));
    }
}
#endif
