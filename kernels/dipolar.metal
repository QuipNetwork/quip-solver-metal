// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

// Port of the CUDA kernels/dipolar.cu, line by line.
// D-static oracle search. CPU-13 ec84be8, dipolar_search.rs:804-919,
// 1032-1159, 1235-1243, 1404-1468 define the move and scoring rules.
// One threadgroup of 32 threads owns one independent replica, as one CUDA
// warp-sized block does. No inter-replica state or atomics.
//
// Metal has no fp64, so the acceptance test uses float betas and a 24-bit
// uniform where CUDA uses double and 53 bits. Scores, fields, and deltas
// stay exact 64-bit integers, and the host checks every proposal directly.

#include <metal_stdlib>
using namespace metal;

#define MAX_LINKS 24
#define MAX_VERTICES 16
#define THREADS 32

// CUDA __syncthreads orders both shared and global memory within a block.
#define SYNC() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)

static ulong next_random(thread ulong &state) {
    ulong z = (state += 0x9e3779b97f4a7c15UL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
    return z ^ (z >> 31);
}

kernel void dipolar(
    constant int &n [[buffer(0)]],
    constant int &vertices [[buffer(1)]],
    constant int &proposals [[buffer(2)]],
    constant int &max_move [[buffer(3)]],
    device const long *h [[buffer(4)]],
    device const long *matrix [[buffer(5)]],
    device const int *topology [[buffer(6)]],
    device const char *starts [[buffer(7)]],
    device const int *enabled [[buffer(8)]],
    constant ulong &seed [[buffer(9)]],
    constant float &hot [[buffer(10)]],
    constant float &cold [[buffer(11)]],
    device char *finals [[buffer(12)]],
    device long *final_scores [[buffer(13)]],
    device char *terminal [[buffer(14)]],
    device long *terminal_scores [[buffer(15)]],
    device char *raw [[buffer(16)]],
    device long *raw_scores [[buffer(17)]],
    device int *moves [[buffer(18)]],
    device int *lengths [[buffer(19)]],
    device int *accepted [[buffer(20)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_position_in_threadgroup]]) {
    const int lane = int(thread_index);
    const int replica = int(group);
    // Every lane in this threadgroup skips the same unrepairable replica.
    if (!enabled[replica]) return;
    device const int *tail = topology, *head = tail + n, *position = head + n;
    device const int *pinned = position + n, *free_vertex = pinned + n;
    threadgroup char spin[MAX_LINKS], best[MAX_LINKS];
    threadgroup long field[MAX_LINKS], parts[THREADS];
    threadgroup long score, best_score, delta;
    threadgroup int flip[MAX_LINKS], path[MAX_LINKS];
    threadgroup int path_len, accept;
    // Only lane 0 draws, so the CUDA shared generator is a lane-0 register.
    ulong rng = 0;
    if (lane < n) {
        spin[lane] = starts[replica * n + lane];
        best[lane] = spin[lane];
    }
    if (lane == 0) {
        // Same replica seed derivation as CPU-13 read_seed, different stream.
        rng = seed + (ulong(replica) + 1UL) * 0x9e3779b97f4a7c15UL;
        ulong z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
        rng = z ^ (z >> 31);
    }
    SYNC();
    long local = 0;
    if (lane < n) {
        long f = h[lane];
        local = h[lane] * spin[lane];
        for (int j = 0; j < n; ++j) {
            f += matrix[lane * n + j] * spin[j];
            if (j > lane) local += matrix[lane * n + j] * spin[lane] * spin[j];
        }
        field[lane] = f;
    }
    parts[lane] = local;
    SYNC();
    if (lane == 0) {
        score = 0;
        for (int i = 0; i < THREADS; ++i) score += parts[i];
        best_score = score;
    }
    SYNC();
    for (int t = 0; t < proposals; ++t) {
        if (lane < n) flip[lane] = 0;
        SYNC();
        if (lane == 0) {
            int seen[MAX_VERTICES];
            for (int v = 0; v < vertices; ++v) seen[v] = -1;
            int at = int(next_random(rng) % ulong(vertices));
            seen[at] = 0;
            int first_free = free_vertex[at] ? 0 : -1;
            path_len = 0;
            const int limit = max_move < n ? max_move : n;
            // CPU-13: stop at the first cycle or pair of free vertices.
            for (int step = 0; step < limit; ++step) {
                int out[4], to[4], count = 0;
                for (int e = 0; e < n; ++e) {
                    int a = spin[position[e]] == 1 ? tail[e] : head[e];
                    int b = spin[position[e]] == 1 ? head[e] : tail[e];
                    if (a == at && !pinned[e]) { out[count] = e; to[count++] = b; }
                }
                if (!count) break;
                int chosen = int(next_random(rng) % ulong(count));
                path[step] = out[chosen];
                at = to[chosen];
                int begin = -1;
                if (seen[at] >= 0) begin = seen[at];
                else {
                    seen[at] = step + 1;
                    if (free_vertex[at]) {
                        if (first_free >= 0) begin = first_free;
                        else first_free = step + 1;
                    }
                }
                if (begin >= 0) {
                    path_len = step + 1 - begin;
                    for (int i = 0; i < path_len; ++i) path[i] = path[i + begin];
                    break;
                }
            }
            for (int i = 0; i < path_len; ++i) flip[position[path[i]]] = 1;
        }
        SYNC();
        local = 0;
        if (lane < n && flip[lane]) {
            local = -2L * spin[lane] * field[lane];
            // Internal flipped pairs cancel, CPU-13:1431-1437.
            for (int j = lane + 1; j < n; ++j)
                if (flip[j]) local += 4L * matrix[lane * n + j] * spin[lane] * spin[j];
        }
        parts[lane] = local;
        SYNC();
        const int slot = replica * proposals + t;
        if (lane == 0) {
            delta = 0;
            for (int i = 0; i < THREADS; ++i) delta += parts[i];
            float beta = hot * pow(cold / hot, float(t) / float(proposals));
            // Exactly representable 24 random bits, in [0,1).
            float uniform = float(next_random(rng) >> 40) * 0x1.0p-24f;
            accept = path_len && (delta <= 0 || uniform < exp(-beta * float(delta)));
            raw_scores[slot] = score + delta;
            lengths[slot] = path_len;
            accepted[slot] = accept;
            for (int k = 0; k < MAX_LINKS; ++k) moves[slot * MAX_LINKS + k] = k < path_len ? path[k] : -1;
        }
        if (lane < n) raw[slot * n + lane] = flip[lane] ? -spin[lane] : spin[lane];
        SYNC();
        // Each lane owns a field. Read old spins before any lane flips.
        if (lane < n && accept) {
            long f = field[lane];
            for (int j = 0; j < n; ++j)
                if (flip[j]) f -= 2L * matrix[lane * n + j] * spin[j];
            field[lane] = f;
        }
        SYNC();
        if (lane < n && accept && flip[lane]) spin[lane] = -spin[lane];
        if (lane == 0 && accept) score += delta;
        SYNC();
        if (score < best_score && lane < n) best[lane] = spin[lane];
        SYNC();
        if (lane == 0 && score < best_score) best_score = score;
        SYNC();
    }
    if (lane < n) {
        finals[replica * n + lane] = best[lane];
        terminal[replica * n + lane] = spin[lane];
    }
    if (lane == 0) {
        final_scores[replica] = best_score;
        terminal_scores[replica] = score;
    }
}
