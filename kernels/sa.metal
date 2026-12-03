#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// METAL SIMULATED ANNEALING - Based on the D-Wave Implementation
// ==============================================================================
// This kernel mimics D-Wave's cpu_sa.cpp implementation:
// 1. Delta energy array optimization (pre-compute, update incrementally)
// 2. xoshiro128++ RNG, one stream per read
// 3. Sequential variable ordering (spins 0..N-1)
// 4. Metropolis criterion with threshold optimization (skip if delta_E > 22.18/beta)
// 5. Efficient neighbor update after each flip

typedef unsigned int uint;

// Coefficient and delta types. The wide build prepends `#define QUIP_WIDE 1`:
// `int` coefficients in scale units (the milli value divided by the batch's
// common divisor s), an `int` delta, and integer acceptance against a
// fixed -ln(u) table and per-rung fixed-point beta, so no floating point
// decides a flip. The float
// build prepends `#define QUIP_FLOAT 1`: `float` coefficients and delta, and
// the same `float` Metropolis test as the int8 build. Only the local int8
// build keeps a device energy; the host scores every SA read.
#if defined(QUIP_WIDE)
typedef int coef_t;
typedef int delta_t;
typedef int field_t;
#define NEGLOG_LEN 65536
#elif defined(QUIP_FLOAT)
typedef float coef_t;
typedef float delta_t;
typedef float field_t;
#else
typedef int8_t coef_t;
typedef int8_t delta_t;
typedef int field_t;
// The host scores every SA read, so the global build, whose models are past
// the thread-private frame, skips the device energy and its O(edges) setup.
#ifndef QUIP_SA_GLOBAL
#define QUIP_DEVICE_ENERGY 1
#endif
#endif

// Storage type of the `h` and `J` buffers. The QUIP_WIDE_I8 build (always with
// QUIP_WIDE) holds each as `int8_t` in scale units (the milli value divided
// by the batch's common divisor s) and widens it to `int` as it reads, so
// every field and delta stays an `int` in scale units and the reads equal the
// plain wide build's.
#if defined(QUIP_WIDE_I8)
typedef int8_t stored_t;
#define COEF(v) (int(v))
#else
typedef coef_t stored_t;
#define COEF(v) (v)
#endif

// Address space of each read's packed spins and `delta_energy`. The local
// build keeps them in thread-private arrays of a fixed frame. The
// QUIP_SA_GLOBAL build keeps them in the persistent buffers, interleaved by
// thread: entry `i` of thread `t` is at `i * num_threads + t`, so the threads
// of a SIMD group, which visit the same spin together, touch adjacent bytes.
// Every helper takes that stride; the local build passes 1.
#if defined(QUIP_SA_GLOBAL)
#define SA_STATE device
#else
#define SA_STATE thread
#endif

// splitmix64 finaliser: seeds each read's stream from the problem seed and
// the read index within its problem.
inline ulong sa_splitmix64(ulong x) {
    x += 0x9E3779B97F4A7C15ul;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
    return x ^ (x >> 31);
}

// The carry-over RNG buffer (buffer 20) holds five planes of `num_threads`
// words: the four words of each read's stream (`SaRng::load`), then the node
// the current sweep leaves out.
#define SA_SIT_OUT_PLANE 4

// Entry of `thread_id` in `plane` of the carry-over RNG buffer, in 64 bits.
inline ulong sa_plane_index(uint plane, uint num_threads, uint thread_id) {
    return ulong(plane) * ulong(num_threads) + ulong(thread_id);
}

// MANDATORY: every read draws from its own stream. Reads that share draws
// make the same moves once their states match.
//
// xoshiro128++ (Blackman and Vigna, 2019): four 32-bit words of state per
// read, period 2^128 - 1. Same generator as CUDA's sa.cu.
struct SaRng {
    uint a, b, c, d;

    // splitmix64 is a bijection that maps zero to a value that is not zero,
    // so the four words are never all zero.
    void seed(ulong x) {
        const ulong s0 = sa_splitmix64(x);
        const ulong s1 = sa_splitmix64(s0);
        a = uint(s0);
        b = uint(s0 >> 32);
        c = uint(s1);
        d = uint(s1 >> 32);
    }

    uint next() {
        const uint sum = a + d;
        const uint r = ((sum << 7) | (sum >> 25)) + a;
        const uint t = b << 9;
        c ^= a;
        d ^= b;
        b ^= c;
        a ^= d;
        c ^= t;
        d = (d << 11) | (d >> 21);
        return r;
    }

    void load(device const uint* planes, uint num_threads, uint thread_id) {
        a = planes[sa_plane_index(0, num_threads, thread_id)];
        b = planes[sa_plane_index(1, num_threads, thread_id)];
        c = planes[sa_plane_index(2, num_threads, thread_id)];
        d = planes[sa_plane_index(3, num_threads, thread_id)];
    }

    void store(device uint* planes, uint num_threads, uint thread_id) const {
        planes[sa_plane_index(0, num_threads, thread_id)] = a;
        planes[sa_plane_index(1, num_threads, thread_id)] = b;
        planes[sa_plane_index(2, num_threads, thread_id)] = c;
        planes[sa_plane_index(3, num_threads, thread_id)] = d;
    }
};

// One stream per read. `read` is the index within its problem, so the
// problem's slot in the batch does not change its stream.
inline SaRng sa_read_rng(uint base_seed, uint read) {
    SaRng rng;
    rng.seed((ulong(base_seed) << 32) | ulong(read));
    return rng;
}

// Bit-packing helpers for per-read state
// Pack 8 spins into 1 byte: bit i stores spin i (0=+1, 1=-1)
inline int8_t get_spin_packed(int var, SA_STATE const int8_t* packed_state, uint stride) {
    int byte_idx = var >> 3;  // var / 8
    int bit_idx = var & 7;    // var % 8
    int bit = (packed_state[uint(byte_idx) * stride] >> bit_idx) & 1;
    return bit ? -1 : 1;  // 0 -> +1, 1 -> -1
}

inline void set_spin_packed(int var, int8_t spin, SA_STATE int8_t* packed_state, uint stride) {
    int byte_idx = var >> 3;  // var / 8
    int bit_idx = var & 7;    // var % 8
    int8_t bit = (spin < 0) ? 1 : 0;  // -1 -> 1, +1 -> 0
    int8_t mask = 1 << bit_idx;

    if (bit) {
        packed_state[uint(byte_idx) * stride] |= mask;   // Set bit
    } else {
        packed_state[uint(byte_idx) * stride] &= ~mask;  // Clear bit
    }
}

// "No node": the value that makes a sweep leave no node out.
#define SA_NO_SIT_OUT 0xFFFFFFFFu

// The node in [0, n) that one sweep leaves out, from one uniform draw.
//
// Flat moves are always accepted and a sweep visits the nodes in index order.
// If every sweep visited every node, each sweep would shift every domain wall
// of a zero-field chain one site the same way and no two walls would ever
// meet. A wall that reaches the node left out stays where it is for that
// sweep, and the wall behind it catches up. Same rule as quip-solver-cpu's
// sampler_core.rs (QUI-1980). A model of fewer than two nodes leaves none out.
inline uint sit_out_node(uint draw, int n) {
    if (n < 2) {
        return SA_NO_SIT_OUT;
    }
    return mulhi(draw, uint(n));
}

inline void flip_spin_packed(int var, SA_STATE int8_t* packed_state, uint stride) {
    int byte_idx = var >> 3;  // var / 8
    int bit_idx = var & 7;    // var % 8
    packed_state[uint(byte_idx) * stride] ^= (1 << bit_idx);  // Toggle bit
}

// Compute delta energy for flipping a single variable
// using the bit-packed per-read state
inline delta_t get_flip_energy(
    int var,
    SA_STATE const int8_t* packed_state,
    uint stride,
    device const int* csr_row_ptr,
    device const int* csr_col_ind,
    device const stored_t* csr_J_vals,
    device const stored_t* h_vals
) {
    int start = csr_row_ptr[var];
    int end = csr_row_ptr[var + 1];

    // The field starts at h, then adds the row's couplings in CSR order. The
    // host bounds the float build's rounded field for any summation order
    // (sampler::check_float_schedule in src/), so 2 * field stays finite.
    field_t energy = COEF(h_vals[var]);

    // Aggressive unrolling for typical Zephyr degrees (18-20)
    #pragma unroll 20
    for (int p = start; p < end; ++p) {
        int neighbor = csr_col_ind[p];
        coef_t Jij = COEF(csr_J_vals[p]);
        int8_t neighbor_spin = get_spin_packed(neighbor, packed_state, stride);
        energy += field_t(neighbor_spin) * field_t(Jij);
    }

    // Delta energy = -2 * state[var] * energy. In the int8 build the host
    // admits a local field |h| + sum |J| of at most 63 units
    // (representation::classify in src/), so |delta_E| = 2 * |energy| <= 126,
    // inside int8_t. The wide build holds the delta in int, the float build
    // in float.
    int8_t var_spin = get_spin_packed(var, packed_state, stride);
    return (delta_t)(field_t(-2 * var_spin) * energy);
}

// Pure SA kernel with delta energy optimization
// Batched multi-problem evaluation for reduced kernel overhead
// Each problem gets its own CSR structure, threads process different problems in parallel
//
// Supports chunked dispatch for GPU yielding: when beta_start > 0,
// state is loaded from persistent buffers instead of random init.
// This lets the Python side break the full beta schedule into small
// chunks (~10 betas each) with duty-cycle sleeps between dispatches,
// keeping the GPU responsive on Apple Silicon's shared architecture.
kernel void pure_simulated_annealing(
    device const int* csr_row_ptr [[buffer(0)]],          // Concatenated [N+1] for all problems
    device const int* csr_col_ind [[buffer(1)]],          // Concatenated [nnz] for all problems
    device const stored_t* csr_J_vals [[buffer(2)]],        // Concatenated [nnz] for all problems
    device const int* row_ptr_offsets [[buffer(3)]],      // [num_problems+1] offset into csr_row_ptr
    device const int* col_ind_offsets [[buffer(4)]],      // [num_problems+1] offset into csr_col_ind

    constant int& N [[buffer(5)]],                         // number of spins (same for all problems)
    constant int& num_betas [[buffer(6)]],                 // number of beta values in full schedule
    constant int& sweeps_per_beta [[buffer(7)]],           // sweeps per beta
    device const uint* seeds [[buffer(8)]],                // [num_problems] RNG seed of each problem

    constant int& num_threads [[buffer(12)]],              // total number of threads
    constant int& num_problems [[buffer(13)]],             // number of batched problems
    constant int& num_reads [[buffer(14)]],                // reads per individual problem

    device const float* beta_schedule [[buffer(9)]],       // [num_problems * num_betas]
    device const stored_t* csr_h_vals [[buffer(15)]],        // Concatenated [N] for all problems - h field values

    // Outputs only (no working memory needed - using thread-local)
    device int8_t* final_samples [[buffer(10)]],           // [num_threads * (N+7)/8] - bit-packed
    device int* final_energies [[buffer(11)]],             // [num_threads]

    // Chunked dispatch parameters for GPU yielding
    constant int& beta_start [[buffer(16)]],               // first beta index this chunk (0 = init)
    constant int& beta_count [[buffer(17)]],               // betas to process this chunk
    device int8_t* persistent_state [[buffer(18)]],        // [num_threads * packed_size] persisted packed state
    device delta_t* persistent_delta_energy [[buffer(19)]], // [num_threads * N] persisted delta_energy
    constant int& sweep_start [[buffer(23)]],              // first sweep of each rung this chunk
    constant int& sweep_count [[buffer(24)]],              // sweeps of each rung this chunk
    device uint* persistent_rng [[buffer(20)]],            // [5 * num_threads]: four rng word planes, then the global sit-out node
    device int* persistent_energy [[buffer(21)]],          // [num_threads] persisted current_energy

#ifdef QUIP_WIDE
    device const long* wide_accept [[buffer(22)]],         // [NEGLOG_LEN + 2 * num_problems * num_betas] -ln(u) table and (beta_fixed, cut) per problem and rung
#endif
#ifdef QUIP_SA_GLOBAL
    constant int& part_start [[buffer(25)]],               // first node block of this dispatch
    constant int& part_count [[buffer(26)]],               // node blocks in this dispatch
    constant int& num_parts [[buffer(27)]],                // node blocks in one sweep
#endif

    // Thread info
    uint3 threadgroup_pos [[threadgroup_position_in_grid]],
    uint3 thread_pos_in_group [[thread_position_in_threadgroup]],
    uint3 threads_per_group [[threads_per_threadgroup]]
) {
    // Compute global thread ID
    uint thread_id = threadgroup_pos.x * threads_per_group.x + thread_pos_in_group.x;

    // Early exit if thread_id is out of bounds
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
    device const stored_t* my_h_vals = &csr_h_vals[ulong(problem_id) * ulong(N)];  // h values for this problem

    int n = N;
    int sweeps_per_beta_val = sweeps_per_beta;
    int packed_size = (n + 7) / 8;  // bytes needed for bit-packed state

    // Per-read state: bit-packed spins, (N+7)/8 bytes, and delta_energy, N
    // bytes in the int8 build and 4*N bytes in the wide and float builds.
#ifdef QUIP_SA_GLOBAL
    // Interleaved in the persistent buffers, which every chunk updates in
    // place. The host bounds num_threads * N to 32-bit indexing.
    const uint stride = uint(num_threads);
    device int8_t* packed_state = &persistent_state[thread_id];
    device delta_t* delta_energy = &persistent_delta_energy[thread_id];
#else
    // Thread-local frame, copied from and to the persistent buffers.
    const uint stride = 1;
    thread int8_t packed_state[4593 / 8 + 1];  // Bit-packed state
    thread delta_t delta_energy[4593];           // Delta energy
#endif

    SaRng rng;
    int current_energy;

    // A window [sweep_start, sweep_end) of every rung in this chunk. Only the
    // first window of the first rung initializes.
    int sweep_end = min(sweep_start + sweep_count, sweeps_per_beta_val);
#ifdef QUIP_SA_GLOBAL
    if (beta_start == 0 && sweep_start == 0 && part_start == 0) {
#else
    if (beta_start == 0 && sweep_start == 0) {
#endif
        // ── First chunk: random initialization ──────────────
        rng = sa_read_rng(base_seed, thread_id - problem_id * uint(num_reads));

        // Generate random initial state (bit-packed)
        for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
            packed_state[uint(byte_idx) * stride] = 0;
        }
        for (int var = 0; var < n; var++) {
            uint rand_val = rng.next();
            int8_t spin = (rand_val & 1) ? -1 : 1;
            set_spin_packed(var, spin, packed_state, stride);
        }

        // Build initial delta_energy array
        for (int var = 0; var < n; var++) {
            delta_energy[uint(var) * stride] = get_flip_energy(var, packed_state, stride, my_csr_row_ptr, my_csr_col_ind, my_csr_J_vals, my_h_vals);
        }

        // Compute initial energy
        current_energy = 0;
#ifdef QUIP_DEVICE_ENERGY
        for (int i = 0; i < n; i++) {
            int8_t spin_i = get_spin_packed(i, packed_state, stride);
            current_energy += my_h_vals[i] * spin_i;
            int start = my_csr_row_ptr[i];
            int end = my_csr_row_ptr[i + 1];
            for (int p = start; p < end; ++p) {
                int j = my_csr_col_ind[p];
                if (j > i) {
                    coef_t Jij = my_csr_J_vals[p];
                    int8_t spin_j = get_spin_packed(j, packed_state, stride);
                    current_energy += Jij * spin_i * spin_j;
                }
            }
        }
#endif
    } else {
        // ── Continuation chunk: load from persistent buffers ──
#ifndef QUIP_SA_GLOBAL
        device const int8_t* src_state = &persistent_state[thread_id * packed_size];
        for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
            packed_state[byte_idx] = src_state[byte_idx];
        }

        device const delta_t* src_de = &persistent_delta_energy[thread_id * n];
        for (int var = 0; var < n; var++) {
            delta_energy[var] = src_de[var];
        }
#endif

        rng.load(persistent_rng, uint(num_threads), thread_id);
        current_energy = persistent_energy[thread_id];
    }

    // Perform sweeps for this chunk's beta range
    int chunk_end = min(beta_start + beta_count, num_betas);
    for (int beta_idx = beta_start; beta_idx < chunk_end; beta_idx++) {
#ifdef QUIP_WIDE
        ulong rung_off = ulong(NEGLOG_LEN) + (ladder + ulong(beta_idx)) * 2ul;
        long beta_fixed = wide_accept[rung_off];
        int cut = int(wide_accept[rung_off + 1ul]);
#else
        float beta = beta_schedule[ladder + ulong(beta_idx)];

        // D-Wave optimization: threshold to skip impossible flips
        // log(1/2^32) ≈ -22.18, so if delta_E > 22.18/beta, probability is < 2^-32
        float threshold = 22.18f / beta;
#endif

        for (int sweep = sweep_start; sweep < sweep_end; sweep++) {
            // One draw per sweep picks the node that sits it out. The last
            // sweep of the anneal leaves none out, so every node is settled
            // at the coldest rung; the draw is made either way. The draw
            // comes from the persisted stream and `sweep` counts from the
            // start of the rung, so sweep windows leave out the same nodes.
            // The global build draws on part 0 only and reloads the node on
            // later parts, so the stream advances once per sweep.
            uint skip;
#ifdef QUIP_SA_GLOBAL
            ulong sit_out_slot = sa_plane_index(SA_SIT_OUT_PLANE, uint(num_threads), thread_id);
            if (part_start == 0) {
                uint sit_out_draw = rng.next();
                bool last_sweep = beta_idx == num_betas - 1 && sweep == sweeps_per_beta_val - 1;
                skip = last_sweep ? SA_NO_SIT_OUT : sit_out_node(sit_out_draw, n);
                persistent_rng[sit_out_slot] = skip;
            } else {
                skip = persistent_rng[sit_out_slot];
            }
            int block = (n + num_parts - 1) / num_parts;
            int var_begin = part_start * block;
            int var_end = min((part_start + part_count) * block, n);
#else
            uint sit_out_draw = rng.next();
            bool last_sweep = beta_idx == num_betas - 1 && sweep == sweeps_per_beta_val - 1;
            skip = last_sweep ? SA_NO_SIT_OUT : sit_out_node(sit_out_draw, n);
            int var_begin = 0;
            int var_end = n;
#endif

            // Sequential variable ordering (matching D-Wave default)
            for (int var = var_begin; var < var_end; var++) {
                if (uint(var) == skip) {
                    continue;
                }
                delta_t de = delta_energy[uint(var) * stride];

#ifdef QUIP_WIDE
                // Metropolis rule: accept when de <= 0 || (de <= cut && long(de) * beta_fixed < table[r]),
                // with r = rng & (NEGLOG_LEN - 1). cut guarantees long(de) * beta_fixed <= table[0], far below i64::MAX
                // (Metal has no 64-bit multiply overflow trap).
                bool flip_spin = de <= 0;
                if (!flip_spin && de <= cut) {
                    uint rand_val = rng.next();
                    flip_spin = long(de) * beta_fixed < wide_accept[rand_val & uint(NEGLOG_LEN - 1)];
                }
#else
                // Skip if delta energy too large (D-Wave optimization)
                if (de >= threshold) continue;

                bool flip_spin = false;

                // Metropolis-Hastings acceptance rule
                if (de <= 0) {
                    // Always accept energy-lowering flips
                    flip_spin = true;
                } else {
                    // Get random number
                    uint rand_val = rng.next();

                    // Accept with probability exp(-delta_energy * beta)
                    float prob = exp(-float(de) * beta);
                    float rand_normalized = float(rand_val) / 4294967295.0f;  // 2^32 - 1

                    if (prob > rand_normalized) {
                        flip_spin = true;
                    }
                }
#endif

                if (flip_spin) {
#ifdef QUIP_DEVICE_ENERGY
                    current_energy += de;
#endif

                    // Get current spin value
                    int8_t var_spin = get_spin_packed(var, packed_state, stride);

                    // Update delta energies of all neighbors
#ifdef QUIP_DEVICE_ENERGY
                    int8_t multiplier = 4 * var_spin;
#else
                    int multiplier = 4 * var_spin;
#endif
                    int start = my_csr_row_ptr[var];
                    int end = my_csr_row_ptr[var + 1];

                    // Aggressive unrolling for typical Zephyr degrees (18-20)
                    #pragma unroll 20
                    for (int p = start; p < end; ++p) {
                        int neighbor = my_csr_col_ind[p];
                        coef_t Jij = COEF(my_csr_J_vals[p]);
                        int8_t neighbor_spin = get_spin_packed(neighbor, packed_state, stride);
                        SA_STATE delta_t& neighbor_de = delta_energy[uint(neighbor) * stride];
#ifdef QUIP_FLOAT
                        // 4*J may overflow even when the updated delta fits,
                        // so the update rounds once, as CUDA's sa.cu does.
                        neighbor_de = fma(float(multiplier * neighbor_spin), Jij, neighbor_de);
#else
                        neighbor_de += (delta_t)(multiplier * Jij * neighbor_spin);
#endif
                    }

                    // Flip the spin and negate its delta energy
                    flip_spin_packed(var, packed_state, stride);
                    delta_energy[uint(var) * stride] = -de;
                }
            }
        }
    }

    // Persist state for next chunk (always write — the Python side
    // decides whether there will be a next chunk or not). The global build
    // already holds spins and delta_energy in the persistent buffers.
    {
#ifndef QUIP_SA_GLOBAL
        device int8_t* dst_state = &persistent_state[thread_id * packed_size];
        for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
            dst_state[byte_idx] = packed_state[byte_idx];
        }

        device delta_t* dst_de = &persistent_delta_energy[thread_id * n];
        for (int var = 0; var < n; var++) {
            dst_de[var] = delta_energy[var];
        }
#endif

        rng.store(persistent_rng, uint(num_threads), thread_id);
        persistent_energy[thread_id] = current_energy;
    }

    // The local build writes every chunk; the host reads only the last.
    // The global build writes the final sample and energy only on the last
    // part of the last sweep.
#ifdef QUIP_SA_GLOBAL
    if (!(part_start + part_count >= num_parts
            && chunk_end >= num_betas
            && sweep_end >= sweeps_per_beta_val)) {
        return;
    }
#endif
    device int8_t* output = &final_samples[ulong(thread_id) * ulong(packed_size)];
    for (int byte_idx = 0; byte_idx < packed_size; byte_idx++) {
        output[byte_idx] = packed_state[uint(byte_idx) * stride];
    }

    final_energies[thread_id] = current_energy;
}
