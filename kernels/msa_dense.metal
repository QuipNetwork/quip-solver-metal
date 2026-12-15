// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

// ==============================================================================
// COOPERATIVE 256-THREAD DENSE-MATRIX MULTI-SPIN SIMULATED ANNEALING
// ==============================================================================
// The host appends this file to kernels/msa.metal, so it reuses that file's
// RNG (`seed_rng`, `xoshiro128starstar`), `sit_out_node`, nonlinear keyed hash
// (`msa_draw_base`, `lane_hash`, `lane_uniform_23`), `msa_threshold`, and
// coefficient typedefs. Each update reads one row of an N * N coupling matrix
// instead of a CSR row, so the kernel holds a complete or near-complete model
// of any degree.
//
// Matrix element per build, row-major, one row per node:
// - QUIP_MSA_MATRIX_BITS: two bit planes per 32 columns, the words
//   (negative, nonzero) for columns 32b .. 32b + 31, so a row is
//   2 * ceil(N / 32) contiguous `uint`. A unit model only.
// - QUIP_WIDE_I8: `int8_t` in scale units (the milli value divided by the
//   batch's common divisor s).
// - QUIP_FLOAT: `float`.
// - otherwise: `int` in scale units.
// The diagonal is zero: the host drops self-loops before upload and routes
// a model with a repeated coupler to CSR storage.
//
// Execution model (256-thread cooperative dense MSA, CUDA b2babed port):
// - One 256-thread threadgroup per problem across `words` in 1..=32
//   (`replicas = words * 32` in 32..=1,024).
// - Two device spin views per problem so threadgroup memory stays <= 32 KB:
//   - `persistent_state` (`[num_problems * words * N]` `uint`), initialized on
//     `fresh` chunks with `word_seed ^ (var * 2246822519u)` to match the host
//     `initial_words` convention.
//   - Transposed `by_replica` (`[num_problems * ceil(N / 32) * replicas]`
//     `uint`, 32 nodes per `uint`, contiguous along the replica axis so column
//     reads coalesce across all 256 threads). Retained in `buffer(24)` across
//     multi-chunk and parted sweeps.
// - When `replicas < 256` and `stride = 256 / replicas > 1`, threads stripe
//   columns and reduce through `partial[256]`. When `node_words * replicas * 4`
//   fits in the threadgroup scratch budget (`window.tg_spin_words > 0`), the
//   active transposed view is staged in threadgroup memory across the chunk so
//   the inner loop uses only `mem_threadgroup` barriers (no device cache flush).
// - When `replicas >= 256`, `PASSES = ceil(replicas / 256)` in `1..=4`
//   (templated on `PASSES` to keep accumulators in scalar registers): each
//   thread exclusively owns its `PASSES` replicas in `by_replica` (no
//   cross-thread device barrier needed in the inner loop).
// - Binary (`QUIP_MSA_MATRIX_BITS`) reads uniform `J_row` bit-plane words
//   directly from Apple Silicon's uniform cache without row staging. Weighted
//   (`!QUIP_MSA_MATRIX_BITS`) cooperatively loads 256-element tiles of `J_row`
//   into threadgroup `row[256]` once per tile.
// - Acceptance draws are keyed hashes `lane_hash(msa_draw_base(word_seed,
//   beta_idx, sweep, var), lane)` with `word = rep >> 5`, `lane = rep & 31`,
//   and `word_seed = base ^ (word * 2654435761u)`, eliminating
//   `persistent_rng` and keeping parted sweeps bit-identical to whole sweeps.
// - Integer weighted I32 builds (`QUIP_MSA_MATRIX_I32`) populate a per-rung
//   `kt` threshold table in threadgroup memory once per rung via
//   `msa_threshold`, matching the exact `-ln(u)` comparison bit for bit.
// - Integer weighted F32 (`QUIP_MSA_LANE_F32`), binary (`QUIP_MSA_MATRIX_BITS`),
//   and real (`QUIP_FLOAT`) builds compare `lane_uniform_23` against
//   `precise::exp(-beta * 2 * g)` and accept flat moves unconditionally since
//   dense visits nodes sequentially with `sit_out_node`.

#define MSA_MATRIX_THREADS 256

#ifdef QUIP_MSA_MATRIX_BITS
typedef uint matrix_elem_t;
#else
typedef weighted_coef_t matrix_elem_t;
#endif

#if !defined(QUIP_FLOAT) && !defined(QUIP_MSA_MATRIX_BITS) && !defined(QUIP_MSA_LANE_F32)
#define QUIP_MSA_MATRIX_I32 1
#endif

// The elements a row of the matrix occupies.
inline uint matrix_row_elems(int n) {
#ifdef QUIP_MSA_MATRIX_BITS
    return 2u * uint((n + 31) / 32);
#else
    return uint(n);
#endif
}

// One slot: a kernel buffer index stops at 30, and 0..29 are already assigned.
struct MsaWindow {
    int part_start;
    int part_count;
    int num_parts;
    int field_max;
    int kt_len;
    int tg_spin_words;
};

// Keyed per-replica acceptance draw matching the sparse MSA per-word key:
// `word = rep >> 5`, `lane = rep & 31`, `word_seed = base ^ (word * 2654435761u)`.
// `msa_draw_base` applies `msa_mix32` nonlinearly to `word_seed` before folding
// in `(beta_idx, sweep, var)`, so words and lanes do not cancel linearly.
inline uint dense_replica_draw(uint base, int beta_idx, int sweep, int var, int rep) {
    uint word = uint(rep) >> 5;
    int lane = rep & 31;
    uint word_seed = base ^ (word * 2654435761u);
    return lane_hash(msa_draw_base(word_seed, beta_idx, sweep, var), lane);
}

#ifdef QUIP_MSA_MATRIX_BITS

// Metropolis test of one binary dense replica lane with its own draw.
// Accepts flat moves (g == 0) unconditionally because dense MSA updates nodes
// sequentially with `sit_out_node`.
inline bool dense_binary_ok(int field, uint mine, float two_beta, uint h) {
    int g = mine ? field : -field;
    if (g <= 0) {
        return true;
    }
    return lane_uniform_23(h) < precise::exp(-two_beta * float(g));
}

template <int PASSES>
inline void dense_binary_tile_step(
    int node, int node_words, int replicas, int num_reads, int tid,
    int h_node, float two_beta, uint base, int beta_idx, int sweep,
    device const uint* J_row,
    device uint* by_replica
) {
    if (PASSES == 1 && tid >= replicas) {
        return;
    }
    bool last_active = (PASSES - 1) * MSA_MATRIX_THREADS + tid < replicas;
    int fields[PASSES];
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        fields[p] = h_node;
    }
    for (int w = 0; w < node_words; ++w) {
        uint neg = J_row[2u * uint(w)];
        uint nz = J_row[2u * uint(w) + 1u];
        int base_pop = int(popcount(nz));
        device const uint* br = by_replica + uint(w) * uint(replicas) + uint(tid);
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            if (p < PASSES - 1 || last_active) {
                uint disagree = (br[p * MSA_MATRIX_THREADS] ^ neg) & nz;
                fields[p] += base_pop - 2 * int(popcount(disagree));
            }
        }
    }
    uint node_row = uint(node >> 5) * uint(replicas);
    uint node_bit = 1u << uint(node & 31);
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        int rep = p * MSA_MATRIX_THREADS + tid;
        if (p < PASSES - 1 || last_active) {
            if (rep < num_reads) {
                uint cur = by_replica[node_row + uint(rep)];
                uint mine = (cur & node_bit) ? 1u : 0u;
                uint h = dense_replica_draw(base, beta_idx, sweep, node, rep);
                if (dense_binary_ok(fields[p], mine, two_beta, h)) {
                    by_replica[node_row + uint(rep)] = cur ^ node_bit;
                }
            }
        }
    }
}

template <typename SpinPtr>
inline void dense_binary_striped_step(
    int node, int node_words, int replicas, int num_reads, int tid,
    int h_node, float two_beta, uint base, int beta_idx, int sweep,
    device const uint* J_row,
    SpinPtr spins_view,
    threadgroup int* partial
) {
    int stride = MSA_MATRIX_THREADS / replicas;
    int active = stride * replicas;
    int sub = tid / replicas;
    int rep = tid - sub * replicas;
    int acc = 0;
    if (tid < active) {
        for (int w = sub; w < node_words; w += stride) {
            uint neg = J_row[2u * uint(w)];
            uint nz = J_row[2u * uint(w) + 1u];
            uint disagree = (spins_view[uint(w) * uint(replicas) + uint(rep)] ^ neg) & nz;
            acc += int(popcount(nz)) - 2 * int(popcount(disagree));
        }
        partial[sub * replicas + rep] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < num_reads) {
        int field = h_node;
        for (int s = 0; s < stride; ++s) {
            field += partial[s * replicas + tid];
        }
        uint node_row = uint(node >> 5) * uint(replicas);
        uint node_bit = 1u << uint(node & 31);
        uint cur = spins_view[node_row + uint(tid)];
        uint mine = (cur & node_bit) ? 1u : 0u;
        uint h = dense_replica_draw(base, beta_idx, sweep, node, tid);
        if (dense_binary_ok(field, mine, two_beta, h)) {
            spins_view[node_row + uint(tid)] = cur ^ node_bit;
        }
    }
}

#else

// Metropolis test of one weighted dense replica lane with its own draw.
// Accepts flat moves (g == 0) unconditionally because dense MSA updates nodes
// sequentially with `sit_out_node`.
inline bool dense_weighted_ok(
    weighted_field_t field, uint mine, uint h,
#ifdef QUIP_MSA_MATRIX_I32
    uint kt_last, threadgroup const ushort* kt,
    long beta_fixed, int cut, device const long* wide_accept
#else
    float beta
#endif
) {
    weighted_field_t g = mine ? field : -field;
#ifdef QUIP_MSA_MATRIX_I32
    if (g <= 0) {
        return true;
    }
    uint k = h >> 16;
    if (kt_last != 0u) {
        return k < uint(kt[min(uint(g), kt_last)]);
    }
    int de = 2 * g;
    return de <= cut && long(de) * beta_fixed < wide_accept[k];
#else
    if (g <= weighted_field_t(0)) {
        return true;
    }
    return lane_uniform_23(h) < precise::exp(-beta * (2.0f * float(g)));
#endif
}

template <int PASSES>
inline void dense_weighted_tile_step(
    int node, int n, int replicas, int num_reads, int tid,
    device const matrix_elem_t* J_row, weighted_field_t h_node,
    uint base, int beta_idx, int sweep,
    threadgroup weighted_field_t* row,
    device uint* by_replica,
#ifdef QUIP_MSA_MATRIX_I32
    uint kt_last, threadgroup const ushort* kt,
    long beta_fixed, int cut, device const long* wide_accept
#else
    float beta
#endif
) {
    weighted_field_t fields[PASSES];
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        fields[p] = h_node;
    }
    bool last_active = (PASSES - 1) * MSA_MATRIX_THREADS + tid < replicas;
    for (int base = 0; base < n; base += MSA_MATRIX_THREADS) {
        int j = base + tid;
        row[tid] = (j < n && j != node)
            ? weighted_field_t(J_row[j])
            : weighted_field_t(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int offset = 0; offset < MSA_MATRIX_THREADS && base + offset < n; offset += 32) {
            uint spins[PASSES];
            device const uint* br =
                by_replica + uint((base + offset) >> 5) * uint(replicas) + uint(tid);
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                spins[p] = (p < PASSES - 1 || last_active) ? br[p * MSA_MATRIX_THREADS] : 0u;
            }
            #pragma unroll
            for (int bit = 0; bit < 32; ++bit) {
                weighted_field_t coef = row[offset + bit];
                weighted_field_t neg_coef = -coef;
                #pragma unroll
                for (int p = 0; p < PASSES; ++p) {
                    fields[p] += ((spins[p] >> uint(bit)) & 1u) ? neg_coef : coef;
                }
            }
        }
        if (base + MSA_MATRIX_THREADS < n) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint node_row = uint(node >> 5) * uint(replicas);
    uint node_bit = 1u << uint(node & 31);
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        int rep = p * MSA_MATRIX_THREADS + tid;
        if (p < PASSES - 1 || last_active) {
            if (rep < num_reads) {
                uint cur = by_replica[node_row + uint(rep)];
                uint mine = (cur & node_bit) ? 1u : 0u;
                uint h = dense_replica_draw(base, beta_idx, sweep, node, rep);
                if (dense_weighted_ok(
                        fields[p], mine, h,
#ifdef QUIP_MSA_MATRIX_I32
                        kt_last, kt, beta_fixed, cut, wide_accept
#else
                        beta
#endif
                    )) {
                    by_replica[node_row + uint(rep)] = cur ^ node_bit;
                }
            }
        }
    }
}

template <typename SpinPtr>
inline void dense_weighted_striped_step(
    int node, int n, int replicas, int num_reads, int tid,
    device const matrix_elem_t* J_row, weighted_field_t h_node,
    uint base, int beta_idx, int sweep,
    threadgroup weighted_field_t* row,
    threadgroup weighted_field_t* partial,
    SpinPtr spins_view,
#ifdef QUIP_MSA_MATRIX_I32
    uint kt_last, threadgroup const ushort* kt,
    long beta_fixed, int cut, device const long* wide_accept
#else
    float beta
#endif
) {
    int stride = MSA_MATRIX_THREADS / replicas;
    int active = stride * replicas;
    int sub = tid / replicas;
    int rep = tid - sub * replicas;
    weighted_field_t acc = weighted_field_t(0);
    for (int col_base = 0; col_base < n; col_base += MSA_MATRIX_THREADS) {
        int j = col_base + tid;
        row[tid] = (j < n && j != node)
            ? weighted_field_t(J_row[j])
            : weighted_field_t(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < active) {
            for (int c = sub; c < 8 && col_base + c * 32 < n; c += stride) {
                int offset = c * 32;
                uint spins = spins_view[uint((col_base + offset) >> 5) * uint(replicas) + uint(rep)];
                #pragma unroll
                for (int bit = 0; bit < 32; ++bit) {
                    weighted_field_t coef = row[offset + bit];
                    acc += ((spins >> uint(bit)) & 1u) ? -coef : coef;
                }
            }
        }
        if (col_base + MSA_MATRIX_THREADS < n) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    weighted_field_t field = h_node;
    if (stride > 1) {
        if (tid < active) {
            partial[sub * replicas + rep] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < replicas) {
            for (int s = 0; s < stride; ++s) {
                field += partial[s * replicas + tid];
            }
        }
    } else if (tid < replicas) {
        field += acc;
    }
    if (tid < num_reads) {
        uint node_row = uint(node >> 5) * uint(replicas);
        uint node_bit = 1u << uint(node & 31);
        uint cur = spins_view[node_row + uint(tid)];
        uint mine = (cur & node_bit) ? 1u : 0u;
        uint h = dense_replica_draw(base, beta_idx, sweep, node, tid);
        if (dense_weighted_ok(
                field, mine, h,
#ifdef QUIP_MSA_MATRIX_I32
                kt_last, kt, beta_fixed, cut, wide_accept
#else
                beta
#endif
            )) {
            spins_view[node_row + uint(tid)] = cur ^ node_bit;
        }
    }
}

#endif

kernel void msa_matrix_anneal(
    device const int* unused_row_ptr [[buffer(0)]],
    device const int* unused_col_ind [[buffer(1)]],
    device const matrix_elem_t* matrix [[buffer(2)]],      // [num_problems * N * row_elems]
    device const int* unused_row_off [[buffer(3)]],
    device const int* unused_col_off [[buffer(4)]],

    constant int& N [[buffer(5)]],
    constant int& num_betas [[buffer(6)]],
    constant int& sweeps_per_beta [[buffer(7)]],
    device const uint* seeds [[buffer(8)]],                 // [num_problems] RNG seed of each problem

    device const float* beta_schedule [[buffer(9)]],

    device int8_t* final_samples [[buffer(10)]],           // [num_problems * num_reads * packed_size]
    device int* unused_energies [[buffer(11)]],            // the host scores every read

    constant int& num_threadgroups [[buffer(12)]],         // num_problems
    constant int& num_problems [[buffer(13)]],
    constant int& num_reads [[buffer(14)]],

#ifdef QUIP_MSA_MATRIX_BITS
    device const int8_t* h_vals [[buffer(15)]],            // unit fields
#else
    device const weighted_coef_t* h_vals [[buffer(15)]],
#endif

    device const int* color_block_starts [[buffer(16)]],
    device const int* color_block_counts [[buffer(17)]],
    device const int* color_node_indices [[buffer(18)]],

    constant int& words [[buffer(19)]],
    constant int& num_colors [[buffer(20)]],

    constant int& beta_start [[buffer(21)]],
    constant int& beta_count [[buffer(22)]],
    device uint* persistent_state [[buffer(23)]],          // [num_problems * words * N] spin words
    device uint* by_replica [[buffer(24)]],                // [num_problems * ceil(N / 32) * replicas]
#ifdef QUIP_MSA_MATRIX_I32
    device const long* wide_accept [[buffer(25)]],         // [NEGLOG_LEN + 2 * num_problems * num_betas]
#endif
    constant int& sweep_start [[buffer(27)]],
    constant int& sweep_count [[buffer(28)]],
    constant MsaWindow& window [[buffer(29)]],             // colour-class window, field_max, kt_len, tg_spin_words
    threadgroup uint* scratch [[threadgroup(0)]],

    uint3 threadgroup_pos [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]]
) {
    uint problem_id = threadgroup_pos.x;
    if (problem_id >= uint(num_threadgroups) || problem_id >= uint(num_problems)) {
        return;
    }
    int tid = int(tid_u);
    int n = N;
    int node_words = (n + 31) / 32;
    int replicas = words * MSA_LANES;
    uint base_seed = seeds[problem_id];
    uint base = base_seed ? base_seed : 1u;
    ulong ladder = ulong(problem_id) * ulong(num_betas);

    int part_start = window.part_start;
    int part_count = window.part_count;
    int num_parts = window.num_parts;
    int beta_end = min(beta_start + beta_count, num_betas);
    int sweep_end = min(sweep_start + sweep_count, sweeps_per_beta);
    bool fresh = beta_start == 0 && sweep_start == 0 && part_start == 0;
    bool last = beta_end >= num_betas && sweep_end >= sweeps_per_beta
        && part_start + part_count >= num_parts;
    bool use_tg_spins = window.tg_spin_words > 0;

    // Outer per-problem offsets in 64 bits; inner offsets stay 32-bit.
    uint row_elems = matrix_row_elems(n);
    device const matrix_elem_t* my_matrix =
        matrix + ulong(problem_id) * ulong(n) * ulong(row_elems);
#ifdef QUIP_MSA_MATRIX_BITS
    device const int8_t* my_h = h_vals + ulong(problem_id) * ulong(n);
#else
    device const weighted_coef_t* my_h = h_vals + ulong(problem_id) * ulong(n);
#endif
    device uint* my_state =
        persistent_state + ulong(problem_id) * ulong(words) * ulong(n);
    device uint* my_by_replica =
        by_replica + ulong(problem_id) * ulong(node_words) * ulong(replicas);

#ifdef QUIP_MSA_MATRIX_BITS
    threadgroup int* partial = reinterpret_cast<threadgroup int*>(scratch);
    threadgroup uint* tg_spins = scratch + MSA_MATRIX_THREADS;
#else
    threadgroup weighted_field_t* row = reinterpret_cast<threadgroup weighted_field_t*>(scratch);
    threadgroup weighted_field_t* partial = row + MSA_MATRIX_THREADS;
    uint kt_words = uint((window.kt_len + 1) / 2);
#ifdef QUIP_MSA_MATRIX_I32
    threadgroup ushort* kt = reinterpret_cast<threadgroup ushort*>(partial + MSA_MATRIX_THREADS);
    threadgroup uint* tg_spins = scratch + 2 * MSA_MATRIX_THREADS + kt_words;
#else
    (void)kt_words;
    threadgroup uint* tg_spins = scratch + 2 * MSA_MATRIX_THREADS;
#endif
#endif

    uint spin_words_total = uint(node_words) * uint(replicas);
    if (fresh) {
        // Word-major spin initialization matching the host's `initial_words`
        // convention (`word_seed ^ (var * 2246822519u)` for each word `w`).
        uint total_words = uint(words) * uint(n);
        for (uint idx = tid_u; idx < total_words; idx += uint(MSA_MATRIX_THREADS)) {
            uint w = idx / uint(n);
            uint var = idx - w * uint(n);
            uint word_seed = base ^ (w * 2654435761u);
            RngState rng = seed_rng(word_seed ^ (var * 2246822519u));
            my_state[idx] = xoshiro128starstar(rng);
        }
        threadgroup_barrier(mem_flags::mem_device);
        // Transpose into `tg_spins` (when staged in threadgroup memory) or
        // directly into `my_by_replica`.
        for (int w = 0; w < node_words; ++w) {
            int base_node = w * 32;
            for (int rep = tid; rep < replicas; rep += MSA_MATRIX_THREADS) {
                uint rw = uint(rep) >> 5;
                uint rb = uint(rep) & 31u;
                uint bits = 0u;
                for (int bit = 0; bit < 32; ++bit) {
                    int node = base_node + bit;
                    if (node < n) {
                        bits |= ((my_state[rw * uint(n) + uint(node)] >> rb) & 1u) << uint(bit);
                    }
                }
                uint slot = uint(w) * uint(replicas) + uint(rep);
                if (use_tg_spins) {
                    tg_spins[slot] = bits;
                } else {
                    my_by_replica[slot] = bits;
                }
            }
        }
        if (use_tg_spins) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_device);
        }
    } else if (use_tg_spins) {
        for (uint idx = tid_u; idx < spin_words_total; idx += uint(MSA_MATRIX_THREADS)) {
            tg_spins[idx] = my_by_replica[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int color_end = min(part_start + part_count, num_colors);
    for (int beta_idx = beta_start; beta_idx < beta_end; ++beta_idx) {
#ifdef QUIP_MSA_MATRIX_I32
        ulong rung_off = ulong(NEGLOG_LEN) + (ladder + ulong(beta_idx)) * 2ul;
        long beta_fixed = wide_accept[rung_off];
        int cut = int(wide_accept[rung_off + 1ul]);
        long kt_min_beta = (wide_accept[NEGLOG_LEN - 1] + 1) / 2;
        int g_lim = max(0, min(window.field_max, cut >> 1));
        uint kt_last = (window.kt_len > 0 && g_lim + 2 <= window.kt_len && beta_fixed >= kt_min_beta)
            ? uint(g_lim + 1)
            : 0u;
        if (kt_last != 0u) {
            if (beta_idx > beta_start) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int g = tid; g <= g_lim + 1; g += MSA_MATRIX_THREADS) {
                ushort entry = 0;
                if (g >= 1 && g <= g_lim) {
                    entry = ushort(msa_threshold(2l * long(g) * beta_fixed, wide_accept));
                }
                kt[g] = entry;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#else
        float beta = beta_schedule[ladder + ulong(beta_idx)];
#ifdef QUIP_MSA_MATRIX_BITS
        float two_beta = 2.0f * beta;
#endif
#endif
        for (int sweep = sweep_start; sweep < sweep_end; ++sweep) {
            // One node sits each sweep out for every replica; the last sweep
            // visits every node.
            bool last_sweep = beta_idx == num_betas - 1 && sweep == sweeps_per_beta - 1;
            uint skip = last_sweep ? MSA_NO_SIT_OUT : sit_out_node(base, beta_idx, sweep, n);
            for (int color = part_start; color < color_end; ++color) {
                int block_start = color_block_starts[color];
                int block_count = color_block_counts[color];
                for (int k = 0; k < block_count; ++k) {
                    int var = color_node_indices[block_start + k];
                    if (uint(var) == skip) {
                        continue;
                    }
                    device const matrix_elem_t* J_row = my_matrix + uint(var) * row_elems;
#ifdef QUIP_MSA_MATRIX_BITS
                    int h_node = int(my_h[var]);
                    if (replicas < MSA_MATRIX_THREADS && (MSA_MATRIX_THREADS / replicas) > 1 && node_words >= 32) {
                        if (use_tg_spins) {
                            dense_binary_striped_step(
                                var, node_words, replicas, num_reads, tid,
                                h_node, two_beta, base, beta_idx, sweep, J_row, tg_spins, partial);
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        } else {
                            dense_binary_striped_step(
                                var, node_words, replicas, num_reads, tid,
                                h_node, two_beta, base, beta_idx, sweep, J_row, my_by_replica, partial);
                            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                        }
                    } else if (replicas <= MSA_MATRIX_THREADS) {
                        dense_binary_tile_step<1>(
                            var, node_words, replicas, num_reads, tid,
                            h_node, two_beta, base, beta_idx, sweep, J_row, my_by_replica);
                    } else if (replicas <= 2 * MSA_MATRIX_THREADS) {
                        dense_binary_tile_step<2>(
                            var, node_words, replicas, num_reads, tid,
                            h_node, two_beta, base, beta_idx, sweep, J_row, my_by_replica);
                    } else if (replicas <= 3 * MSA_MATRIX_THREADS) {
                        dense_binary_tile_step<3>(
                            var, node_words, replicas, num_reads, tid,
                            h_node, two_beta, base, beta_idx, sweep, J_row, my_by_replica);
                    } else {
                        dense_binary_tile_step<4>(
                            var, node_words, replicas, num_reads, tid,
                            h_node, two_beta, base, beta_idx, sweep, J_row, my_by_replica);
                    }
#else
                    weighted_field_t h_node = weighted_field_t(my_h[var]);
                    if (replicas < MSA_MATRIX_THREADS) {
                        if (use_tg_spins) {
                            dense_weighted_striped_step(
                                var, n, replicas, num_reads, tid, J_row, h_node, base, beta_idx, sweep,
                                row, partial, tg_spins,
#ifdef QUIP_MSA_MATRIX_I32
                                kt_last, kt, beta_fixed, cut, wide_accept
#else
                                beta
#endif
                            );
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        } else {
                            dense_weighted_striped_step(
                                var, n, replicas, num_reads, tid, J_row, h_node, base, beta_idx, sweep,
                                row, partial, my_by_replica,
#ifdef QUIP_MSA_MATRIX_I32
                                kt_last, kt, beta_fixed, cut, wide_accept
#else
                                beta
#endif
                            );
                            if ((MSA_MATRIX_THREADS / replicas) > 1) {
                                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                            } else {
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                    } else if (replicas <= MSA_MATRIX_THREADS) {
                        dense_weighted_tile_step<1>(
                            var, n, replicas, num_reads, tid, J_row, h_node, base, beta_idx, sweep,
                            row, my_by_replica,
#ifdef QUIP_MSA_MATRIX_I32
                            kt_last, kt, beta_fixed, cut, wide_accept
#else
                            beta
#endif
                        );
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    } else if (replicas <= 2 * MSA_MATRIX_THREADS) {
                        dense_weighted_tile_step<2>(
                            var, n, replicas, num_reads, tid, J_row, h_node, base, beta_idx, sweep,
                            row, my_by_replica,
#ifdef QUIP_MSA_MATRIX_I32
                            kt_last, kt, beta_fixed, cut, wide_accept
#else
                            beta
#endif
                        );
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    } else if (replicas <= 3 * MSA_MATRIX_THREADS) {
                        dense_weighted_tile_step<3>(
                            var, n, replicas, num_reads, tid, J_row, h_node, base, beta_idx, sweep,
                            row, my_by_replica,
#ifdef QUIP_MSA_MATRIX_I32
                            kt_last, kt, beta_fixed, cut, wide_accept
#else
                            beta
#endif
                        );
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    } else {
                        dense_weighted_tile_step<4>(
                            var, n, replicas, num_reads, tid, J_row, h_node, base, beta_idx, sweep,
                            row, my_by_replica,
#ifdef QUIP_MSA_MATRIX_I32
                            kt_last, kt, beta_fixed, cut, wide_accept
#else
                            beta
#endif
                        );
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
#endif
                }
            }
        }
    }

    if (!last) {
        if (use_tg_spins) {
            for (uint idx = tid_u; idx < spin_words_total; idx += uint(MSA_MATRIX_THREADS)) {
                my_by_replica[idx] = tg_spins[idx];
            }
        }
        return;
    }
    // Pack each read's bytes from `tg_spins` (when staged in threadgroup) or
    // directly from `my_by_replica`. Each thread packs only the replicas
    // `rep = tid, tid + 256, ...` it owns when `use_tg_spins` is false.
    int packed_size = (n + 7) / 8;
    device int8_t* my_samples =
        final_samples + ulong(problem_id) * ulong(num_reads) * ulong(packed_size);
    for (int r = tid; r < num_reads; r += MSA_MATRIX_THREADS) {
        device int8_t* dst = my_samples + uint(r) * uint(packed_size);
        for (int b = 0; b < packed_size; ++b) {
            uint slot = uint(b >> 2) * uint(replicas) + uint(r);
            uint word = use_tg_spins ? tg_spins[slot] : my_by_replica[slot];
            uchar byte = uchar((word >> uint((b & 3) * 8)) & 0xFFu);
            dst[b] = as_type<int8_t>(byte);
        }
    }
}
