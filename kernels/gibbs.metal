// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// METAL BLOCK GIBBS SAMPLER
// ==============================================================================
// Implements block Gibbs sampling based on dwave-pytorch-plugin BlockSampler:
// 1. Graph coloring partitions nodes into independent blocks (4 colors for Zephyr)
// 2. All nodes in a color block can be updated simultaneously (no edges between them)
// 3. Gibbs update: P(spin=+1) = 1 / (1 + exp(2 * beta * h_eff))
// 4. Metropolis update: P(flip) = min(1, exp(-beta * delta))
// 5. Effective field: h_eff = h_i + sum_j(J_ij * x_j)

typedef unsigned int uint;

#if defined(QUIP_WIDE)
typedef int coef_t;
typedef int field_t;
#define NEGLOG_LEN 65536
#elif defined(QUIP_FLOAT)
// Real-valued models: float coefficients, float field, float heat-bath.
// The host scores float samples from the original f64 graph.
typedef float coef_t;
typedef float field_t;
#else
typedef int8_t coef_t;
typedef float field_t;
#define QUIP_DEVICE_ENERGY 1
#endif

// Storage type of the `h` and `J` buffers. The QUIP_WIDE_I8 build (always with
// QUIP_WIDE) holds each as `int8_t` in scale units (the milli value divided
// by the batch's common divisor s) and widens it to `int` as it reads, so
// every field stays an `int` in scale units and the reads equal the plain
// wide build's.
#if defined(QUIP_WIDE_I8)
typedef int8_t stored_t;
#define COEF(v) (int(v))
#else
typedef coef_t stored_t;
#define COEF(v) (v)
#endif

// QUIP_GIBBS_SPILL (the chromatic kernel only) keeps the first `shared_spins`
// spins of each read in the threadgroup array and the rest in the read's slice
// of `persistent_state`, so a model past the array runs. The host scores every
// Gibbs read, so this build skips the device energy.
#if defined(QUIP_GIBBS_SPILL)
#undef QUIP_DEVICE_ENERGY
// Spins past the threadgroup prefix live in device memory, so a barrier that
// orders one color block's updates before the next must order those too.
#define COLOR_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)
#else
#define COLOR_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#endif

// ==============================================================================
// RNG - xoshiro128** (128-bit state, passes BigCrush)
// ==============================================================================
// Upgraded from xorshift32 for better statistical quality in Gibbs sampling.
// Reference: Blackman & Vigna, "Scrambled Linear Pseudorandom Number Generators"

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

// SplitMix32 for seeding xoshiro state from a single uint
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

// ==============================================================================
// Bit-packing helpers (same as metal_kernels.metal)
// Pack 8 spins into 1 byte: bit i stores spin i (0=+1, 1=-1)
// ==============================================================================

inline int8_t get_spin_packed(int var, thread const int8_t* packed_state) {
    int byte_idx = var >> 3;  // var / 8
    int bit_idx = var & 7;    // var % 8
    int bit = (packed_state[byte_idx] >> bit_idx) & 1;
    return bit ? -1 : 1;  // 0 -> +1, 1 -> -1
}

inline void set_spin_packed(int var, int8_t spin, thread int8_t* packed_state) {
    int byte_idx = var >> 3;
    int bit_idx = var & 7;
    int8_t bit = (spin < 0) ? 1 : 0;  // -1 -> 1, +1 -> 0
    int8_t mask = 1 << bit_idx;

    if (bit) {
        packed_state[byte_idx] |= mask;   // Set bit
    } else {
        packed_state[byte_idx] &= ~mask;  // Clear bit
    }
}

// ==============================================================================
// Effective field computation (thread-local state version)
// h_eff = h_i + sum_j(J_ij * x_j)
// ==============================================================================

inline field_t compute_effective_field(
    int var,
    thread const int8_t* packed_state,
    device const int* csr_row_ptr,
    device const int* csr_col_ind,
    device const stored_t* csr_J_vals,
    device const stored_t* h_vals
) {
    int start = csr_row_ptr[var];
    int end = csr_row_ptr[var + 1];

    // Start with linear bias
    field_t h_eff = field_t(COEF(h_vals[var]));

    // Sum over neighbors: h_eff += sum_j(J_ij * x_j)
    #pragma unroll 20
    for (int p = start; p < end; ++p) {
        int neighbor = csr_col_ind[p];
        coef_t Jij = COEF(csr_J_vals[p]);
        int8_t neighbor_spin = get_spin_packed(neighbor, packed_state);
        h_eff += field_t(Jij) * field_t(neighbor_spin);
    }

    return h_eff;
}

// ==============================================================================
// Threadgroup memory helpers for parallel kernel
// ==============================================================================

inline int8_t get_spin_shared(int var, threadgroup const int8_t* shared_state) {
    int byte_idx = var >> 3;
    int bit_idx = var & 7;
    int bit = (shared_state[byte_idx] >> bit_idx) & 1;
    return bit ? -1 : 1;
}

inline void set_spin_shared(int var, int8_t spin, threadgroup int8_t* shared_state) {
    int byte_idx = var >> 3;
    int bit_idx = var & 7;
    int8_t bit = (spin < 0) ? 1 : 0;
    int8_t mask = 1 << bit_idx;

    if (bit) {
        shared_state[byte_idx] |= mask;
    } else {
        shared_state[byte_idx] &= ~mask;
    }
}

inline field_t compute_effective_field_shared(
    int var,
    threadgroup const int8_t* shared_state,
    device const int* csr_row_ptr,
    device const int* csr_col_ind,
    device const stored_t* csr_J_vals,
    device const stored_t* h_vals
) {
    int start = csr_row_ptr[var];
    int end = csr_row_ptr[var + 1];

    field_t h_eff = field_t(COEF(h_vals[var]));

    #pragma unroll 20
    for (int p = start; p < end; ++p) {
        int neighbor = csr_col_ind[p];
        coef_t Jij = COEF(csr_J_vals[p]);
        int8_t neighbor_spin = get_spin_shared(neighbor, shared_state);
        h_eff += field_t(Jij) * field_t(neighbor_spin);
    }

    return h_eff;
}

// ==============================================================================
// Gibbs update: Sample new spin from conditional distribution
// P(spin = +1) = 1 / (1 + exp(2 * beta * h_eff))
// ==============================================================================

inline int8_t gibbs_sample(float h_eff, float beta, thread RngState &rng_state) {
    // Compute probability of spin = +1
    // P(+1) = 1 / (1 + exp(2 * beta * h_eff))
#ifdef QUIP_FLOAT
    // The host admits only |beta| <= f32::MAX / 2 and fields whose double is
    // finite, so no order of 2 * h_eff * beta meets inf * 0 under fast math.
    float prob_plus = 1.0f / (1.0f + exp((2.0f * h_eff) * beta));
#else
    float prob_plus = 1.0f / (1.0f + exp(2.0f * beta * h_eff));
#endif

    // Sample from Bernoulli
    uint rand_val = xoshiro128starstar(rng_state);
    float rand_normalized = float(rand_val) / 4294967295.0f;

    return (rand_normalized < prob_plus) ? 1 : -1;
}

// ==============================================================================
// Metropolis update: Accept flip with probability min(1, exp(-beta * delta))
// delta = -2 * spin * h_eff (energy change from flipping)
// ==============================================================================

inline int8_t metropolis_update(
    int8_t current_spin,
    float h_eff,
    float beta,
    thread RngState &rng_state
) {
    // Energy change from flipping: delta = E_new - E_old = -2 * spin * h_eff
    float delta = -2.0f * float(current_spin) * h_eff;

    if (delta <= 0) {
        // Always accept energy-lowering flip
        return -current_spin;
    }

    // Accept with probability exp(-beta * delta)
    float prob = exp(-delta * beta);
    uint rand_val = xoshiro128starstar(rng_state);
    float rand_normalized = float(rand_val) / 4294967295.0f;

    return (rand_normalized < prob) ? -current_spin : current_spin;
}

#ifdef QUIP_WIDE
// Heat-bath rule: set +1 when f < -cut, set -1 when f > cut, and otherwise
// set +1 when 2 * long(f) * beta_fixed < -table[r] with r = rng & (NEGLOG_LEN - 1).
// |f| <= cut guarantees |2 * long(f) * beta_fixed| <= |table[0]|, far below i64::MAX
// (Metal has no 64-bit multiply overflow trap).
// The host binds update_mode 0 (heat-bath) for every Gibbs dispatch, so the
// wide build has no Metropolis arm.
inline int8_t gibbs_sample_wide(
    int h_eff,
    long beta_fixed,
    int cut,
    device const long* table,
    thread RngState &rng_state
) {
    if (h_eff < -cut) {
        return 1;
    }
    if (h_eff > cut) {
        return -1;
    }
    uint rand_val = xoshiro128starstar(rng_state);
    return (2L * long(h_eff) * beta_fixed < -table[rand_val & uint(NEGLOG_LEN - 1)]) ? 1 : -1;
}
#endif

// ==============================================================================
// Main Block Gibbs Kernel
// ==============================================================================

kernel void block_gibbs_sampler(
    // CSR graph structure (concatenated for all problems)
    device const int* csr_row_ptr [[buffer(0)]],
    device const int* csr_col_ind [[buffer(1)]],
    device const stored_t* csr_J_vals [[buffer(2)]],
    device const int* row_ptr_offsets [[buffer(3)]],
    device const int* col_ind_offsets [[buffer(4)]],

    // Scalar parameters
    constant int& N [[buffer(5)]],
    constant int& num_betas [[buffer(6)]],
    constant int& sweeps_per_beta [[buffer(7)]],
    device const uint* seeds [[buffer(8)]],                 // [num_problems] RNG seed of each problem

    // Beta schedule
    device const float* beta_schedule [[buffer(9)]],

    // Output buffers
    device int8_t* final_samples [[buffer(10)]],
    device int* final_energies [[buffer(11)]],

    // Batch parameters
    constant int& num_threads [[buffer(12)]],
    constant int& num_problems [[buffer(13)]],
    constant int& num_reads [[buffer(14)]],

    // h field values (concatenated for all problems)
    device const stored_t* csr_h_vals [[buffer(15)]],

    // Color block arrays
    device const int* color_block_starts [[buffer(16)]],   // [4] start indices into color_node_indices
    device const int* color_block_counts [[buffer(17)]],   // [4] node counts per color
    device const int* color_node_indices [[buffer(18)]],   // [N] nodes sorted by color

    // Update mode and num_colors
    constant int& update_mode [[buffer(19)]],              // 0=Gibbs, 1=Metropolis
    constant int& num_colors [[buffer(20)]],               // typically 4 for Zephyr

    // Chunked dispatch parameters for GPU yielding (see kernels/sa.metal).
    // 16..20 are taken by the color-block bindings above, so chunking
    // starts at 21 here instead of SA's 16.
    constant int& beta_start [[buffer(21)]],               // first beta index this chunk (0 = init)
    constant int& beta_count [[buffer(22)]],               // betas to process this chunk
    device int8_t* persistent_state [[buffer(23)]],        // [num_threads * packed_size] packed spins
    device uint* persistent_rng [[buffer(24)]],            // [num_threads * 4] xoshiro128** state

#ifdef QUIP_WIDE
    device const long* wide_accept [[buffer(25)]],         // [NEGLOG_LEN + 2 * num_problems * num_betas] logit(u) table and (beta_fixed, cut) per problem and rung
#endif

    // Thread info
    uint3 threadgroup_pos [[threadgroup_position_in_grid]],
    uint3 thread_pos_in_group [[thread_position_in_threadgroup]],
    uint3 threads_per_group [[threads_per_threadgroup]]
) {
    // Compute global thread ID
    uint thread_id = threadgroup_pos.x * threads_per_group.x + thread_pos_in_group.x;

    if (thread_id >= num_threads) {
        return;
    }

    // Determine which problem this thread is working on
    uint problem_id = thread_id / num_reads;
    // This problem's own seed: a job's reads do not depend on its neighbours.
    uint base_seed = seeds[problem_id];
    // This problem's ladder: its rung r is entry problem_id * num_betas + r
    // of beta_schedule and of the (beta_fixed, cut) pairs after the table.
    ulong ladder = ulong(problem_id) * ulong(num_betas);

    // Get CSR offsets for this specific problem
    int row_ptr_start = row_ptr_offsets[problem_id];
    int col_ind_start = col_ind_offsets[problem_id];

    // Point to this problem's CSR data
    device const int* my_csr_row_ptr = &csr_row_ptr[row_ptr_start];
    device const int* my_csr_col_ind = &csr_col_ind[col_ind_start];
    device const stored_t* my_csr_J_vals = &csr_J_vals[col_ind_start];
    device const stored_t* my_h_vals = &csr_h_vals[ulong(problem_id) * ulong(N)];

    int n = N;
    int num_beta_values = num_betas;
    int sweeps_per_beta_val = sweeps_per_beta;
    int packed_size = (n + 7) / 8;

    // Thread-local memory for state
    // Support up to ~4800 nodes (600 bytes packed)
    thread int8_t packed_state[600];

    RngState rng_state;

    if (beta_start == 0) {
        // ── First chunk: random initialization ──────────────
        // Initialize RNG with unique seed per thread (xoshiro128** with splitmix32 seeding)
        // The read's index within its problem, so the problem's slot in
        // the batch does not change its stream.
        uint read = thread_id - problem_id * uint(num_reads);
        rng_state = seed_rng((base_seed ? base_seed : 1u) ^ (read * 2654435761u));

        // Generate random initial state (bit-packed)
        for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
            packed_state[byte_idx] = 0;
        }
        for (int var = 0; var < n; var++) {
            uint rand_val = xoshiro128starstar(rng_state);
            int8_t spin = (rand_val & 1) ? -1 : 1;
            set_spin_packed(var, spin, packed_state);
        }
    } else {
        // ── Continuation chunk: load from persistent buffers ──
        // Gibbs recomputes h_eff on every update, so only the spins and
        // the RNG stream need to survive between chunks (no delta_energy
        // array like SA carries).
        device const int8_t* src_state = &persistent_state[thread_id * packed_size];
        for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
            packed_state[byte_idx] = src_state[byte_idx];
        }

        device const uint* src_rng = &persistent_rng[thread_id * 4];
        rng_state.s0 = src_rng[0];
        rng_state.s1 = src_rng[1];
        rng_state.s2 = src_rng[2];
        rng_state.s3 = src_rng[3];
    }

    // Block Gibbs annealing over this chunk's beta range
    int chunk_end = min(beta_start + beta_count, num_beta_values);
    for (int beta_idx = beta_start; beta_idx < chunk_end; beta_idx++) {
#ifdef QUIP_WIDE
        ulong rung_off = ulong(NEGLOG_LEN) + (ladder + ulong(beta_idx)) * 2ul;
        long beta_fixed = wide_accept[rung_off];
        int cut = int(wide_accept[rung_off + 1ul]);
#else
        float beta = beta_schedule[ladder + ulong(beta_idx)];
#endif

        for (int sweep = 0; sweep < sweeps_per_beta_val; sweep++) {
            // Process each color block
            // Key insight: All nodes in a color block are independent
            // (no edges between them due to valid graph coloring)
            for (int color = 0; color < num_colors; color++) {
                int block_start = color_block_starts[color];
                int block_count = color_block_counts[color];

                // Update all nodes in this color block
                for (int i = 0; i < block_count; i++) {
                    int var = color_node_indices[block_start + i];

                    // Compute effective field: h_eff = h[var] + sum_j(J[var,j] * x[j])
                    field_t h_eff = compute_effective_field(
                        var, packed_state,
                        my_csr_row_ptr, my_csr_col_ind, my_csr_J_vals, my_h_vals
                    );

                    // Update spin based on mode
                    int8_t new_spin;
#ifdef QUIP_WIDE
                    new_spin = gibbs_sample_wide(h_eff, beta_fixed, cut, wide_accept, rng_state);
#else
                    if (update_mode == 0) {
                        // Gibbs: Sample from conditional distribution
                        new_spin = gibbs_sample(h_eff, beta, rng_state);
                    } else {
                        // Metropolis: Accept/reject flip
                        int8_t current_spin = get_spin_packed(var, packed_state);
                        new_spin = metropolis_update(current_spin, h_eff, beta, rng_state);
                    }
#endif

                    set_spin_packed(var, new_spin, packed_state);
                }
            }
        }
    }

#ifndef QUIP_DEVICE_ENERGY
    // The host scores wide and float samples; their energy can exceed int.
#else
    // Compute final energy: E = sum_i(h_i * x_i) + sum_{i<j}(J_ij * x_i * x_j)
    int current_energy = 0;
    for (int i = 0; i < n; i++) {
        int8_t spin_i = get_spin_packed(i, packed_state);

        // Add h field contribution
        current_energy += my_h_vals[i] * spin_i;

        // Add J coupling contribution (count each edge once: j > i)
        int start = my_csr_row_ptr[i];
        int end = my_csr_row_ptr[i + 1];
        for (int p = start; p < end; ++p) {
            int j = my_csr_col_ind[p];
            if (j > i) {
                coef_t Jij = my_csr_J_vals[p];
                int8_t spin_j = get_spin_packed(j, packed_state);
                current_energy += Jij * spin_i * spin_j;
            }
        }
    }
#endif

    // Persist state for next chunk (always write — the host decides
    // whether there will be a next chunk or not)
    {
        device int8_t* dst_state = &persistent_state[thread_id * packed_size];
        for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
            dst_state[byte_idx] = packed_state[byte_idx];
        }

        device uint* dst_rng = &persistent_rng[thread_id * 4];
        dst_rng[0] = rng_state.s0;
        dst_rng[1] = rng_state.s1;
        dst_rng[2] = rng_state.s2;
        dst_rng[3] = rng_state.s3;
    }

    // Write final state to output (bit-packed)
    device int8_t* output = &final_samples[ulong(thread_id) * ulong(packed_size)];
    for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
        output[byte_idx] = packed_state[byte_idx];
    }

#ifndef QUIP_DEVICE_ENERGY
    // No device energy is needed for wide or float samples.
#else
    final_energies[thread_id] = current_energy;
#endif
}

// ==============================================================================
// PARALLEL Block Gibbs Kernel
// ==============================================================================
// Uses threadgroup memory and barriers to parallelize within color blocks.
// One threadgroup per sample, threads divide nodes within each color.
// This enables TRUE parallel updates within each color block.
//
// IMPORTANT: Uses UNPACKED state (1 byte per spin) to avoid race conditions.
// Bit-packing would cause data races when multiple threads update spins
// that share the same byte.
//
// Architecture:
//   - threadgroup_id = sample_id (which sample we're working on)
//   - thread_in_group divides work within each color block
//   - threadgroup_barrier synchronizes between color blocks
//
// For Z(9,2) with ~1368 nodes and 4 colors (~342 nodes/color):
//   - With 256 threads/group: each thread handles ~1-2 nodes per color
//   - All 342 nodes in a color updated truly in parallel

// Helper functions for unpacked state (1 byte per spin, no bit packing)
inline int8_t get_spin_unpacked(int var, threadgroup const int8_t* state) {
    return state[var];
}

inline void set_spin_unpacked(int var, int8_t spin, threadgroup int8_t* state) {
    state[var] = spin;
}

inline field_t compute_effective_field_unpacked(
    int var,
    threadgroup const int8_t* state,
    device const int* csr_row_ptr,
    device const int* csr_col_ind,
    device const stored_t* csr_J_vals,
    device const stored_t* h_vals
) {
    int start = csr_row_ptr[var];
    int end = csr_row_ptr[var + 1];

    field_t h_eff = field_t(COEF(h_vals[var]));

    #pragma unroll 20
    for (int p = start; p < end; ++p) {
        int neighbor = csr_col_ind[p];
        coef_t Jij = COEF(csr_J_vals[p]);
        int8_t neighbor_spin = state[neighbor];
        h_eff += field_t(Jij) * field_t(neighbor_spin);
    }

    return h_eff;
}

#ifdef QUIP_GIBBS_SPILL
// Spin `var` of one read: the threadgroup prefix below `shared_spins`, else
// the read's slice of the persistent buffer.
inline int8_t get_spin_spill(
    int var,
    threadgroup const int8_t* state,
    device const int8_t* spill,
    int shared_spins
) {
    return var < shared_spins ? state[var] : spill[var];
}

inline void set_spin_spill(
    int var,
    int8_t spin,
    threadgroup int8_t* state,
    device int8_t* spill,
    int shared_spins
) {
    if (var < shared_spins) {
        state[var] = spin;
    } else {
        spill[var] = spin;
    }
}

inline field_t compute_effective_field_spill(
    int var,
    threadgroup const int8_t* state,
    device const int8_t* spill,
    int shared_spins,
    device const int* csr_row_ptr,
    device const int* csr_col_ind,
    device const stored_t* csr_J_vals,
    device const stored_t* h_vals
) {
    int start = csr_row_ptr[var];
    int end = csr_row_ptr[var + 1];

    field_t h_eff = field_t(COEF(h_vals[var]));

    #pragma unroll 20
    for (int p = start; p < end; ++p) {
        int neighbor = csr_col_ind[p];
        coef_t Jij = COEF(csr_J_vals[p]);
        int8_t neighbor_spin = get_spin_spill(neighbor, state, spill, shared_spins);
        h_eff += field_t(Jij) * field_t(neighbor_spin);
    }

    return h_eff;
}
#endif

kernel void block_gibbs_parallel(
    // CSR graph structure (concatenated for all problems)
    device const int* csr_row_ptr [[buffer(0)]],
    device const int* csr_col_ind [[buffer(1)]],
    device const stored_t* csr_J_vals [[buffer(2)]],
    device const int* row_ptr_offsets [[buffer(3)]],
    device const int* col_ind_offsets [[buffer(4)]],

    // Scalar parameters
    constant int& N [[buffer(5)]],
    constant int& num_betas [[buffer(6)]],
    constant int& sweeps_per_beta [[buffer(7)]],
    device const uint* seeds [[buffer(8)]],                 // [num_problems] RNG seed of each problem

    // Beta schedule
    device const float* beta_schedule [[buffer(9)]],

    // Output buffers
    device int8_t* final_samples [[buffer(10)]],
    device int* final_energies [[buffer(11)]],

    // Batch parameters
    constant int& num_threadgroups [[buffer(12)]],
    constant int& num_problems [[buffer(13)]],
    constant int& num_reads [[buffer(14)]],

    // h field values (concatenated for all problems)
    device const stored_t* csr_h_vals [[buffer(15)]],

    // Color block arrays
    device const int* color_block_starts [[buffer(16)]],
    device const int* color_block_counts [[buffer(17)]],
    device const int* color_node_indices [[buffer(18)]],

    // Update mode and num_colors
    constant int& update_mode [[buffer(19)]],
    constant int& num_colors [[buffer(20)]],

    // Chunked dispatch parameters for GPU yielding (same indices as the
    // sequential kernel above). State is per-sample here, RNG per-thread:
    // each thread owns an independent xoshiro stream, so the host must
    // dispatch the same threads-per-group for every chunk of an anneal.
    constant int& beta_start [[buffer(21)]],               // first beta index this chunk (0 = init)
    constant int& beta_count [[buffer(22)]],               // betas to process this chunk
    device int8_t* persistent_state [[buffer(23)]],        // [num_threadgroups * N] unpacked spins
    device uint* persistent_rng [[buffer(24)]],            // [num_threadgroups * group_size * 4]

#ifdef QUIP_WIDE
    device const long* wide_accept [[buffer(25)]],         // [NEGLOG_LEN + 2 * num_problems * num_betas] logit(u) table and (beta_fixed, cut) per problem and rung
#endif

    // A window [sweep_start, sweep_start + sweep_count) of every rung in this
    // chunk, so a rung too long for one dispatch splits across several.
    constant int& sweep_start [[buffer(26)]],
    constant int& sweep_count [[buffer(27)]],
#ifdef QUIP_GIBBS_SPILL
    constant int& shared_spins [[buffer(28)]],             // spins kept in threadgroup memory
#endif

    // Thread info
    uint3 threadgroup_pos [[threadgroup_position_in_grid]],
    uint3 thread_pos_in_group [[thread_position_in_threadgroup]],
    uint3 threads_per_group [[threads_per_threadgroup]]
) {
    // Each threadgroup handles one sample
    uint sample_id = threadgroup_pos.x;
    uint thread_in_group = thread_pos_in_group.x;
    uint group_size = threads_per_group.x;

    if (sample_id >= num_threadgroups) {
        return;
    }

    // Determine which problem this sample belongs to
    uint problem_id = sample_id / num_reads;
    // This problem's own seed: a job's reads do not depend on its neighbours.
    uint base_seed = seeds[problem_id];
    // This problem's ladder: its rung r is entry problem_id * num_betas + r
    // of beta_schedule and of the (beta_fixed, cut) pairs after the table.
    ulong ladder = ulong(problem_id) * ulong(num_betas);

    // Get CSR offsets for this problem
    int row_ptr_start = row_ptr_offsets[problem_id];
    int col_ind_start = col_ind_offsets[problem_id];

    device const int* my_csr_row_ptr = &csr_row_ptr[row_ptr_start];
    device const int* my_csr_col_ind = &csr_col_ind[col_ind_start];
    device const stored_t* my_csr_J_vals = &csr_J_vals[col_ind_start];
    device const stored_t* my_h_vals = &csr_h_vals[ulong(problem_id) * ulong(N)];

    int n = N;
    int packed_size = (n + 7) / 8;

    // Threadgroup shared memory for spin state - UNPACKED (1 byte per spin)
    // Support up to ~4800 nodes
    threadgroup int8_t shared_state[4800];

#ifdef QUIP_GIBBS_SPILL
    // This read's slice of the persistent buffer. It holds the spins past the
    // prefix for the whole anneal. The first chunk writes every one of them
    // before any read, so a pooled buffer needs no zeroing.
    device int8_t* spill = persistent_state + ulong(sample_id) * ulong(n);
#endif

    // A window of every rung; the whole rung when sweep_count == sweeps_per_beta.
    int sweep_end = min(sweep_start + sweep_count, sweeps_per_beta);

    RngState rng_state;

    if (beta_start == 0 && sweep_start == 0) {
        // ── First chunk: random initialization ──────────────
        // Initialize RNG with unique seed per thread (xoshiro128** with splitmix32 seeding)
        rng_state = seed_rng(
            (base_seed ? base_seed : 1u) ^ ((sample_id - problem_id * uint(num_reads)) * 2654435761u)
            ^ (thread_in_group * 2246822519u)
        );

        // Collaboratively generate random initial state (unpacked)
        for (uint var = thread_in_group; var < n; var += group_size) {
            uint rand_val = xoshiro128starstar(rng_state);
#ifdef QUIP_GIBBS_SPILL
            set_spin_spill(var, (rand_val & 1) ? -1 : 1, shared_state, spill, shared_spins);
#else
            shared_state[var] = (rand_val & 1) ? -1 : 1;
#endif
        }
    } else {
        // ── Continuation chunk: load from persistent buffers ──
        // Threadgroup memory does not survive dispatches, so the shared
        // spin state is rebuilt here from device memory every chunk.
        device const uint* src_rng = &persistent_rng[(sample_id * group_size + thread_in_group) * 4];
        rng_state.s0 = src_rng[0];
        rng_state.s1 = src_rng[1];
        rng_state.s2 = src_rng[2];
        rng_state.s3 = src_rng[3];

#ifdef QUIP_GIBBS_SPILL
        // Only the prefix is rebuilt; the rest never left device memory.
        for (uint var = thread_in_group; var < shared_spins; var += group_size) {
            shared_state[var] = spill[var];
        }
#else
        device const int8_t* src_state = &persistent_state[sample_id * uint(n)];
        for (uint var = thread_in_group; var < n; var += group_size) {
            shared_state[var] = src_state[var];
        }
#endif
    }
    COLOR_BARRIER();

    // Block Gibbs annealing with TRUE parallel updates over this chunk
    int chunk_end = min(beta_start + beta_count, num_betas);
    for (int beta_idx = beta_start; beta_idx < chunk_end; beta_idx++) {
#ifdef QUIP_WIDE
        ulong rung_off = ulong(NEGLOG_LEN) + (ladder + ulong(beta_idx)) * 2ul;
        long beta_fixed = wide_accept[rung_off];
        int cut = int(wide_accept[rung_off + 1ul]);
#else
        float beta = beta_schedule[ladder + ulong(beta_idx)];
#endif

        for (int sweep = sweep_start; sweep < sweep_end; sweep++) {
            // Process each color block
            for (int color = 0; color < num_colors; color++) {
                int block_start = color_block_starts[color];
                int block_count = color_block_counts[color];

                // PARALLEL: Each thread handles multiple nodes in this color
                // All nodes in a color are independent - no data races with unpacked state!
                for (uint i = thread_in_group; i < block_count; i += group_size) {
                    int var = color_node_indices[block_start + i];

                    // Compute effective field from shared state
#ifdef QUIP_GIBBS_SPILL
                    field_t h_eff = compute_effective_field_spill(
                        var, shared_state, spill, shared_spins,
                        my_csr_row_ptr, my_csr_col_ind, my_csr_J_vals, my_h_vals
                    );
#else
                    field_t h_eff = compute_effective_field_unpacked(
                        var, shared_state,
                        my_csr_row_ptr, my_csr_col_ind, my_csr_J_vals, my_h_vals
                    );
#endif

                    // Update spin based on mode
                    int8_t new_spin;
#ifdef QUIP_WIDE
                    new_spin = gibbs_sample_wide(h_eff, beta_fixed, cut, wide_accept, rng_state);
#else
                    if (update_mode == 0) {
                        // Gibbs sampling
#ifdef QUIP_FLOAT
                        float prob_plus = 1.0f / (1.0f + exp((2.0f * h_eff) * beta));
#else
                        float prob_plus = 1.0f / (1.0f + exp(2.0f * beta * h_eff));
#endif
                        uint rand_val = xoshiro128starstar(rng_state);
                        float rand_normalized = float(rand_val) / 4294967295.0f;
                        new_spin = (rand_normalized < prob_plus) ? 1 : -1;
                    } else {
                        // Metropolis update
#ifdef QUIP_GIBBS_SPILL
                        int8_t current_spin = get_spin_spill(var, shared_state, spill, shared_spins);
#else
                        int8_t current_spin = shared_state[var];
#endif
                        float delta = -2.0f * float(current_spin) * h_eff;
                        if (delta <= 0) {
                            new_spin = -current_spin;
                        } else {
                            float prob = exp(-delta * beta);
                            uint rand_val = xoshiro128starstar(rng_state);
                            float rand_normalized = float(rand_val) / 4294967295.0f;
                            new_spin = (rand_normalized < prob) ? -current_spin : current_spin;
                        }
                    }
#endif

#ifdef QUIP_GIBBS_SPILL
                    set_spin_spill(var, new_spin, shared_state, spill, shared_spins);
#else
                    shared_state[var] = new_spin;
#endif
                }

                // CRITICAL: Barrier between colors to ensure all updates complete
                // before next color reads the state
                COLOR_BARRIER();
            }
        }
    }

    // Persist state for next chunk (always write — the host decides
    // whether there will be a next chunk or not). The barrier closing the
    // last color block already synchronized shared_state, and each thread
    // writes a disjoint stride, so no further barrier is needed here.
    {
        device uint* dst_rng = &persistent_rng[(sample_id * group_size + thread_in_group) * 4];
        dst_rng[0] = rng_state.s0;
        dst_rng[1] = rng_state.s1;
        dst_rng[2] = rng_state.s2;
        dst_rng[3] = rng_state.s3;

#ifdef QUIP_GIBBS_SPILL
        // The spins past the prefix are already in place.
        for (uint var = thread_in_group; var < shared_spins; var += group_size) {
            spill[var] = shared_state[var];
        }
#else
        device int8_t* dst_state = &persistent_state[sample_id * uint(n)];
        for (uint var = thread_in_group; var < n; var += group_size) {
            dst_state[var] = shared_state[var];
        }
#endif
    }

#ifndef QUIP_DEVICE_ENERGY
    // The host scores wide and float samples; their energy can exceed int.
#else
    // Compute final energy collaboratively
    // Each thread computes partial energy for its subset of nodes
    int partial_energy = 0;
    for (uint i = thread_in_group; i < n; i += group_size) {
        int8_t spin_i = shared_state[i];

        // h field contribution
        partial_energy += my_h_vals[i] * spin_i;

        // J coupling contribution (count each edge once: j > i)
        int start = my_csr_row_ptr[i];
        int end = my_csr_row_ptr[i + 1];
        for (int p = start; p < end; ++p) {
            int j = my_csr_col_ind[p];
            if (j > i) {
                coef_t Jij = my_csr_J_vals[p];
                int8_t spin_j = shared_state[j];
                partial_energy += Jij * spin_i * spin_j;
            }
        }
    }

    // Reduce partial energies via shared array
    threadgroup int partial_energies[256];  // Max threadgroup size
    partial_energies[thread_in_group] = partial_energy;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 sums all partial energies
    if (thread_in_group == 0) {
        int total_energy = 0;
        for (uint t = 0; t < group_size; t++) {
            total_energy += partial_energies[t];
        }
        final_energies[sample_id] = total_energy;
    }
#endif

    // Write final state to output - convert unpacked to packed format
    device int8_t* output = &final_samples[ulong(sample_id) * ulong(packed_size)];

#ifdef QUIP_GIBBS_SPILL
    // Each thread packs whole bytes: a model past the prefix has far more
    // bytes than one thread should walk. The barrier closing the last color
    // block orders every thread's spin updates, device ones included.
    for (uint byte_idx = thread_in_group; byte_idx < packed_size; byte_idx += group_size) {
        uchar bits = 0;
        for (uint bit_idx = 0; bit_idx < 8; bit_idx++) {
            uint var = byte_idx * 8 + bit_idx;
            if (var < n && get_spin_spill(var, shared_state, spill, shared_spins) < 0) {
                bits |= uchar(1 << bit_idx);
            }
        }
        output[byte_idx] = int8_t(bits);
    }
#else

    // First, collaboratively zero out the output
    for (uint i = thread_in_group; i < packed_size; i += group_size) {
        output[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each thread packs its variables - use atomic OR to avoid races
    // Since we're writing to device memory (not threadgroup), this is safe
    // as long as each thread handles different bits
    for (uint var = thread_in_group; var < n; var += group_size) {
        int byte_idx = var >> 3;
        int bit_idx = var & 7;
        int8_t spin = shared_state[var];
        if (spin < 0) {
            // Set bit (spin = -1)
            // Note: This could race if two threads write to same byte
            // But since we stride by group_size, threads handle vars
            // that are group_size apart, so multiple vars may share a byte
            // To be safe, we use thread 0 to do all packing
        }
    }

    // Thread 0 does all the bit packing to avoid races
    if (thread_in_group == 0) {
        for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
            output[byte_idx] = 0;
        }
        for (int var = 0; var < n; var++) {
            int byte_idx = var >> 3;
            int bit_idx = var & 7;
            if (shared_state[var] < 0) {
                output[byte_idx] |= (1 << bit_idx);
            }
        }
    }
#endif
}
