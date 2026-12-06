# Metal multi-spin coded simulated annealing (`quip-metal-msa`)

Design for porting quip-solver-cuda MR 26 (`quip-cuda-msa`, `kernels/msc.cu`)
to this crate, and a comparison of how the CUDA and Metal miners map the same
algorithms onto their hardware. The comparison drives the design choices.

Source MR: https://gitlab.com/quip.network/quip-solver-cuda/-/merge_requests/26
(branch `msa-cuda-kernel`, commit `e7fc201`). It ports `sa_msc.rs` from
quip-solver-cpu v0.3.3 (Isakov, Zintchenko, Ronnow, Troyer, *Optimised
simulated annealing for Ising spin glasses*, Comput. Phys. Commun. 192, 2015).

## What the MR adds, and what transfers

| MR change | Transfers to Metal? | Why |
|-----------|---------------------|-----|
| `kernels/msc.cu`: 64 replicas per `u64` word, integer Metropolis, bit-sliced neighbour count, colour-parallel updates in shared memory | Yes, with a different word width and threadgroup mapping | Apple GPUs cap threadgroup memory at 32 KB and have 32-bit ALUs (see below) |
| `KernelKind::Msc` on the device, `AlgoState::Msc`, `launch_msc` | Yes, as a crate-wide `Kernel` enum | The Metal crate keys width and sizing on a type tag with no device, so the kernel must be a first-class value |
| `cuda_msa_identity` with algorithm `"msa"` and an envelope of 7392 to 29568 sweeps at 128 reads | Yes, with a Metal envelope measured on Apple hardware | Throughput per threadgroup is unknown until measured |
| Stop on cancel: check `EXIT_NOW` inside the sweep loop | No | Metal cannot stop a committed command buffer. It checks cancellation before each chunk and uses a safety margin to target chunks below 400 ms. |
| Parallel host scoring (`QUIP_SCORE_THREADS`) | Already present | `harvest_batch` scores problems on a rayon pool |
| `QUIP_MSC_DIAG` compile switches | Yes, optional kernel build | metal-rs 0.33 exposes no preprocessor defines, so a diagnostic caller prepends `#define QUIP_MSA_DIAGNOSTICS` to `kernels/msa.metal`. That build renames the entry point to `msa_anneal_diag` and adds a flip counter at buffer 25 and energy parts at buffer 29. No production code compiles it |

## Architecture comparison, CUDA versus Metal

Both crates run the same three algorithms against the same protocol. They map
work onto the GPU in different ways. Each row below names a difference and the
consequence for the multi-spin port.

### Execution model

CUDA runs one persistent, self-feeding kernel per session. Each nonce (block)
owns three rotating slots in device memory. Thread 0 claims a `READY` slot with
`atomicCAS`. The block anneals the slot and publishes `COMPLETE`. Thread 0
then spins with `__nanosleep` until the next slot is `READY`. The host uploads the next model into a free
slot while the kernel runs. `EXIT_NOW` ends the kernel.

Metal has no persistent kernel. The host collects up to `stream_width` jobs
that share a topology and dispatches them as one batch. A batch is one command
buffer per chunk of the beta ladder, committed as encoded. The loop double
buffers: it forms and commits batch `k+1` while batch `k` runs, then waits and
harvests `k`.

Consequence: the Metal multi-spin kernel is a plain compute kernel with the
same buffer layout as the other two Metal kernels. The slot control plane of
`msc.cu` (`s_active_slot`, `EXIT_NOW`) has no Metal counterpart.

### Watchdog and chunking

macOS aborts a command buffer that runs longer than a few seconds and freezes
the machine while the GPU resets. Metal kernels take a
`(beta_start, beta_count)` window and persist their carry-over state in device
buffers between chunks. `chunk_plan` sizes chunks toward a 500 ms planning
ceiling from a measured update rate. The safety margin targets measured
chunks below 400 ms. A compute-only device has no graphics watchdog, so
the CUDA miner runs a whole model in one launch.

Consequence: the multi-spin kernel persists its spin words and per-thread RNG
state at the end of every chunk. A chunk names its start with three offsets:

| Offset | Meaning |
| --- | --- |
| `beta_start` | First rung of the chunk |
| `sweep_start` | First sweep inside that rung |
| `part_start` | First part inside that sweep (`MsaWindow` on dense multi-spin) |

A dispatch starts a new anneal when every offset that its kernel takes is
zero, and resumes otherwise. The sparse multi-spin entries take the rung and
sweep offsets. The dense multi-spin, dense Gibbs, dense SA, and global SA
kernels also take the part offset. A later part of rung 0 reloads the
persisted state, although its `beta_start` is 0. A slot step starts a new
anneal when its `beta_start` is 0 or when it carries the restart flag. With
the same offsets, a chunked anneal is bit-identical to an unchunked one.
`chunk_plan` needs a word-update rate for this kernel.

Admission refuses a sweep that takes longer than `ONE_PART_MAX_MS` (400 ms)
unless the kernel can split that sweep into parts. Four kernels split a
sweep. The dense multi-spin and dense Gibbs parts are color classes, and the
dense SA and global SA parts are node blocks of `ceil(nodes / parts)`.
`chunk_plan` packs consecutive parts of one sweep into each chunk up to the
500 ms budget.

A dispatch writes its output when it holds the last part of the last sweep
of the last rung, and at no other time. Dense multi-spin then writes the
packed samples and no energies, and the host scores every dense read. One
path gives the host device energies: the sparse unit multi-spin kernel on a
model with exact integer coefficients (`device_energy` in
`encode_batch_storage`). The host scores the reads of every other path.

### Problem-to-hardware mapping

| Kernel | CUDA | Metal |
|--------|------|-------|
| SA | A block per nonce with a thread per read. Unpacked state in thread-local memory, `delta_energy` in a global workspace | A threadgroup per problem with a thread per read. Bit-packed state and `delta_energy` in thread-private arrays (`thread int8_t delta_energy[4593]`) |
| Gibbs | `blocks_per_nonce = 4` blocks share one nonce. Reads are handed out through a per-nonce work queue. Unpacked state in `__shared__`, one read at a time per block | One threadgroup per sample, 256 threads split each colour's nodes. Unpacked state in `threadgroup` memory |
| Multi-spin (CUDA MR) | A block per nonce. `N * words` `u64` words in run-time sized shared memory. Thread `tid` owns word `tid & (words - 1)` of the spins it visits | A threadgroup per `(problem, word)`. `N` `uint` words in run-time sized threadgroup memory. See design below |

Consequence: the Metal chromatic Gibbs kernel already uses the mapping the
multi-spin kernel needs. The host side reuses its threadgroup budget logic:
a problem costs `words` threadgroups, so the batch shrinks as reads grow.

### Shared memory

CUDA consumer parts opt in to about 99 KB of shared memory per block.
The MR fits two `u64` words per spin (128 reads) for 4577 spins in that
budget, and raises `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` at load.

Apple GPUs allow 32 KB of threadgroup memory per threadgroup with no opt-in.
Measured on this M4 Max: `maxThreadgroupMemoryLength = 32768`. One `u64` word
per spin for Advantage2's 4577 spins is 36,616 bytes and does not fit. One
`uint` word per spin is 18,308 bytes and fits.

Consequence: 32 replicas per word, one word per threadgroup. This is the
single most important divergence from the CUDA kernel.

### Integer width

NVIDIA ALUs execute 64-bit integer ops natively. Apple GPU ALUs are 32-bit.
MSL supports `ulong`, but every 64-bit bitwise op splits into two 32-bit ops
and doubles register pressure.

Consequence: a `uint` word costs about the same ALU work per replica as a
`ulong` word would, and it halves the register footprint of the 21-input
carry-save tree. The threadgroup memory cap forces the same width.

### Energies

CUDA SA tracks the running energy on the device. CUDA Gibbs reduces it with
warp shuffles. The CUDA multi-spin kernel writes 0 and the host rescores.
Metal never computes an energy on the device (MSL has no `double`), and
scores every read with `energy_milli` on a rayon pool.

Consequence: the Metal multi-spin kernel writes no energies. `harvest_batch`
is unchanged.

### Random numbers

CUDA SA uses xorshift32 per thread. CUDA Gibbs and the multi-spin kernel use
splitmix64 seeding with xorshift64 streams. Metal SA gives each read its own
xoshiro128++ stream, seeded by splitmix64 from the key
`(base_seed << 32) | read` (`sa_read_rng`). Metal Gibbs uses xoshiro128**
seeded by splitmix32. Both persist their four state words per chunk. The SA
state buffer holds five 32-bit planes per read, 20 bytes: four state words
and the node that the current sweep leaves out.

Consequence: the Metal multi-spin kernel uses xoshiro128** per thread, four
`uint` in the layout `persistent_rng` already stores for Gibbs. The initial
words and the acceptance planes of each word update come from that stream.
The node that a sweep leaves out is a hash of the word's seed and the sweep's
position, so resume needs no extra state.

### Zero-field models

SA and the unit multi-spin kernel accept a flat move, one with `ΔE = 0`,
without a draw. On a model with no linear field, a sweep that visits the
nodes the same way every time then moves the domain walls of a chain in
step. Walls that move in step never meet. A read then keeps the energy of
its random start at any temperature (QUI-1980). On these kernels, every sweep
but the last of an anneal leaves one node out, chosen again for each sweep.
The last sweep visits every node. A model of one node leaves none out.
`quip-solver-cpu` applies the same rule.

The weighted I32 and F32 lanes of `kernels/msa.metal` (sparse CSR storage)
use a different rule. They visit every node on every sweep and accept a flat
move with probability 0.9375 from the replica's own draw (see
[Acceptance cutoffs](#acceptance-cutoffs)). The weighted dense-matrix kernel
in `kernels/msa_dense.metal` keeps the sit-out rule instead. It leaves one
node out on every sweep but the last, and it accepts a flat move without a
draw.

- `kernels/sa.metal` and `kernels/sa_dense.metal` take one sit-out draw per
  sweep from the read's xoshiro128++ stream. The acceptance draws of the
  sweep come from the same stream. The last sweep takes its sit-out draw but
  visits every node. Global SA splits a sweep into node blocks and takes the
  sit-out draw on part 0. It keeps the node in the fifth RNG plane
  (`SA_SIT_OUT_PLANE`) for the later parts.
- `kernels/msa.metal` takes it per replica word from a hash of the word's
  seed and the sweep's position within the anneal, so every thread of the
  threadgroup agrees and no RNG stream moves. A slot step carries the bounds
  and the seed of the anneal it belongs to (`SlotStep::anneal_start`,
  `anneal_end`, `seed`), so the node does not depend on how the host splits
  an anneal into steps and legs. The screen entry uses the same body.

`tests/zero_field_annealing.rs` runs a 16-spin zero-field ring and a
zero-field Max-Cut lattice through `--solve` on `quip-metal-sa` and
`quip-metal-msa`. `kernels/msa64.metal` is an experiment that no binary
loads. It does not have the rule.

### Acceptance cutoffs

The unit kernels accept a flip of cost `c = 2L - d` with probability
`exp(-2 * beta * c)`, as a run of Bernoulli successes (`metropolis_lanes`).
The first step of an odd `d` uses `q1 = exp(-2 * beta)`. The first step of an
even `d`, and every later step, uses `q2 = exp(-4 * beta)`. Each rung keeps
both probabilities as `float` values from `precise::exp`, and `bernoulli_lanes`
converts the active probability `p` to a 32-bit cutoff `floor(p * 2^32)` per
draw (`p >= 1` accepts without a draw). CUDA uses 64-bit cutoffs. A probability
below `2^-32` rounds to a cutoff of 0 and never succeeds. A `float` mantissa
carries 24 bits, adequate for a cutoff.

The wide kernels (weighted multi-spin, wide SA, and wide Gibbs) bind one
fixed table of 65,536 entries (`NEGLOG_LEN`) in 32.32 fixed point:
`-ln(u_k)` for Metropolis or `logit(u_k)` for heat-bath, at the midpoints
`u_k = (k + 0.5) / 65,536`. After the table come two `i64` values for each
rung: `beta_fixed` and `cut`. Each problem of a batch has its own ladder. A
rung adds 16 bytes to the acceptance buffer and 4 bytes to the beta
schedule. The rung count has no fixed cap. The earlier design stored a
2,048-entry threshold row for each rung and refused jobs past 8,192 rungs.

On sparse CSR storage, each weighted replica takes the hash
`h = lane_hash(base, replica)` for each spin update. The value `base` hashes the word seed together with the
rung, the sweep, and the spin. A replica's draw does not depend on the
thread layout, the color-class size, or the chunking. `de` is the flip
cost in coefficient steps.

| Cost | I32 lane, `k = h >> 16` | F32 lane, `u = ((h >> 9) + 0.5) / 2^23` |
| --- | --- | --- |
| `de < 0` | accept | accept |
| `de == 0` | accept if `k < 61,440` (`MSA_ZERO_ACCEPT`) | accept if `u < 0.9375` |
| `de > 0` | accept if `de <= cut && de * beta_fixed < table[k]` | accept if `u < exp(-beta * de)` |

In the I32 lane, `k` selects the threshold `table[k]`, which is
`-ln((k + 0.5) / 65,536)` in 32.32 fixed point. The `cut` bound keeps the
64-bit product inside the table's range. When the rung's thresholds fit in
threadgroup memory, the lane reads a per-rung copy of the same decisions.
The weighted path picks the F32 lane when twice the largest local field, in
coefficient steps, is below 2^24. Then every `float(de)` is exact
(`capacity::msa_weighted_lane`). Otherwise it picks the I32 lane.

The weighted dense-matrix kernel follows other rules. Lane 0 takes one
draw for each node from the stream of the sparse thread that owns the node,
and each lane hashes that draw with `lane_hash(draw, lane)`. A flip of cost
`de <= 0` passes without a test. A positive cost passes when
`de <= cut && de * beta_fixed < table[k]`, where `k` is the low 16 bits of
the lane's hash.

### Kernel compilation

CUDA compiles with NVRTC per architecture and caches the PTX. The compile
passes `-DQUIP_MAX_NODES` and `-DMSC_DIAG`. Metal compiles the `.metal` source at
device open with no defines.

Consequence: the node cap is a host constant checked against the
threadgroup allocation, and the kernel takes `N` at run time.

### Cancellation

CUDA peeks `EXIT_NOW` every eight rungs and leaves mid-model. Metal checks
the cancel token before committing a batch and cannot stop a committed
command buffer. The stream keeps at most two batches in flight, with one
committed chunk per batch. It checks cancellation before encoding and
committing each later chunk. A cancelled batch discards partial results
and returns each job's credit after its committed chunk finishes.

## Design

### Kernel: `kernels/msa.metal`, entry point `msa_anneal`

- **Word.** `uint`, 32 lanes. Bit `r` of `state[i]` is spin `i` of replica
  `r`, `0` meaning `+1` and `1` meaning `-1`. Same convention as the packed
  output of every other kernel.
- **Threadgroup.** One threadgroup per `(problem, word)`.
  `threadgroup_position_in_grid.x = problem * words + word`. 256 threads
  split each colour class: thread `t` updates nodes `t, t + 256, ...` of the
  class, then a `threadgroup_barrier`. Greedy colouring comes from
  `SelfFeedingTopology::colors`, the same buffers Gibbs binds at 16 to 18.
- **Threadgroup memory.** `state` is `N * 4` bytes of run-time sized memory at
  `[[threadgroup(0)]]`, set per dispatch with
  `set_threadgroup_memory_length(0, N * 4)`. The static array is the 32
  lane energy totals. Total at the cap: `6016 * 4 + 128 = 24,192 <= 32,768`.
- **Update.** For node `i` with own word `b`, neighbour words `s_j`, coupling
  sign `c_j = [J < 0]`: `l_j = c_j ^ b ^ s_j` is set on the replicas where
  bond `j` is satisfied. A field `h != 0` adds `l_h = [h < 0] ^ b`. A Harley
  and Seal carry-save tree counts the 21 inputs into six bit planes. With
  `d` the bond count including the field, a lane with `L <= d / 2` flips. A
  lane of cost `c = 2L - d > 0` flips after its own run of Bernoulli
  successes (see [Acceptance cutoffs](#acceptance-cutoffs)). `state[i] ^= mask`.
- **Bernoulli mask.** Each lane compares its own 32-bit uniform with the
  cutoff, bit by bit from the top. Each bit reads one fresh plane of the
  thread's xoshiro128** stream, and bit `r` of the plane is lane `r`'s bit.
  Where the cutoff's bit is 1, lanes with bit 0 succeed. Where that bit is 0,
  lanes with bit 1 fail. The other lanes stay open. The walk stops when no
  lane is open or no set bit of the cutoff remains.
- **Chunking.** `beta_start == 0` seeds the RNG from
  `(base_seed, threadgroup, thread)` and draws random words. Otherwise it
  reloads `persistent_state[threadgroup * N + i]` and
  `persistent_rng[(threadgroup * group_size + thread) * 4]`. Every chunk
  writes both back at the end.
- **Output.** Lane `r` of word `w` is read `w * 32 + r`, packed LSB-first
  into `final_samples[(problem * num_reads + read) * packed_size]`, spread
  over `(lane, byte)` pairs across the threadgroup. Reads at or past
  `num_reads` are skipped. No energies are written.
- **Buffer layout.** 0 to 15 as `bind_shared_args`. 16 to 18 colour blocks.
  19 `words`. 20 `num_colors`. 21 `beta_start`, 22 `beta_count`,
  23 `persistent_state` (`uint`), 24 `persistent_rng`. Slots 21 to 24 match
  Gibbs, so `bind_gibbs_chunk` is shared.

### Host

- **`Kernel` enum** (`Sa`, `Msa`, `Gibbs`) replaces `Algorithm` everywhere the
  crate selects a pipeline, a node cap, a chunk rate, or a threadgroup
  budget. `Algorithm` stays only as the re-exported protocol type. Tags become
  `KernelTag { const KERNEL: Kernel }` so `declared_stream_width` can answer
  per kernel with no device.
- **Sizing.** `words = simd_rounded_reads(num_reads) / 32`.
  `num_streams = num_problems * words` is the threadgroup count and the
  `buffer(12)` value. Samples and energies stay sized by
  `num_problems * num_reads`. Persistent: `num_streams * N * 4` bytes of
  state, `num_streams * 256 * 16` bytes of RNG.
- **Validation.** `MSA_MAX_NODES = 6016` (compile-time asserted against the
  32 KB cap) is the threadgroup limit, not a refusal. A model with more
  nodes spills its spin words past threadgroup memory. The unit kernel
  (`msa_unit_spill` past the cap) and the weighted lanes (milli and Float32)
  walk each row in chunks of 20 neighbours, up to 62 neighbours
  (`MSA_SPARSE_MAX_DEG`). Up to degree 62, a unit model stays on the
  bit-sliced kernel at any node count. Spilled and dense-row weighted models store
  `int8` couplings when every coupling fits. Dense storage takes a denser
  model. If no tier fits, the sampler returns `TooLarge`, and the
  coordinator routes the job elsewhere. On the
  threadgroup tier, `N * 4 + static <= max_threadgroup_memory_length` on
  the opened device.
- **Chunk rate.** `MSA_OCCUPANCY_CURVE` records word-updates/s at each
  occupancy. It shares interpolation with the simulated annealing kernel.
  The curve scales toward zero below its first point. It stays flat for
  occupancies greater than its last point. The 2026-09-15 measurements used
  Apple M4 Max with 40 GPU cores and `tests/fixtures/advantage2-system1.edges`.
  This fixture has 4577 nodes, 41515 edges, and eight greedy classes.
  At T=1 and 7392 sweeps,
  calibration used 1, 2, 5, 10, and 40 jobs with 128 reads.
  It also used 1 and 2 jobs with 256 reads. The curve points are
  `(0.1, 2.6e8)`, `(0.2, 5.2e8)`, `(0.4, 1.0e9)`, `(0.5, 1.2e9)`, and
  `(1.0, 1.2e9)`. Each pair gives threadgroups per core and word-updates/s.
  Safety 0.7 produced a 580 ms chunk. Safety 0.4 reached 606 ms at 16384
  sweeps. The initial factor was 0.2 to cover that sweep range.
  Three verification rounds used T=1, 128 reads, and 7392 sweeps.
  Each round covered 1, 2, 5, 10, and 40 jobs.
  The largest chunk was 261 ms in a 40-job run.
  The current 64-read envelope uses safety 0.4. The later scale study observed
  two chunks above the 400 ms target among 95 batches, with a 444 ms peak.
  No batch reached 500 ms or caused a watchdog termination. The accepted
  decision in `fjo.11` keeps this setting. See
  [the scale study](perf/2026-09-18-probe-screen-at-scale.md).
- **Threadgroup budget.** `MSA_TG_PER_CORE` is 1.0. On the same machine and
  fixture, the 2026-09-15 runs used 80 jobs, 128 reads, and 7392 sweeps.
  Rates were 13.64, 14.23, 12.16, 11.57, and 10.85 jobs/s at T=1, 2, 4, 6,
  and 8. T=1 is the smallest within 10% of the peak at T=2.
  `batch_size_for_reads(Kernel::Msa, reads)` divides the budget by `words`.
- **Identity.** `metal_msa_identity(limits, cap)`: `Backend::Metal`,
  `Algorithm::Msa`, features `streaming` and `governor`. `max_nodes` is
  `capacity::advertised_nodes` and `max_edges` is
  `capacity::advertised_couplers`. Both come from the unified memory of the
  host and the one-sweep limit, as the README section "Advertised limits"
  describes. The degree bound is `sampler::MSA_SPARSE_MAX_DEG` (62). Adapt
  envelope `4096..14336` sweeps, with `64` reads fixed at two words.
  On the same fixture and machine, the 2026-09-15 reference reached 1.02
  jobs/s at 2048 sweeps and 256 reads, using its production T=6.
  The multi-spin kernel used T=1, safety 0.2, 40 jobs, and 128 reads.
  It reached 34.75, 21.94, 12.86, and 7.27 jobs/s at 2048, 4096, 8192, and
  16384 sweeps, which set the first envelope at `4096..16384` sweeps and
  128 reads. The 2026-09-18 testnet studies (`docs/perf/`) then measured
  valid proofs per second on 60 regenerated qblocks and moved the envelope
  to 64 reads at 14336 sweeps: 1.67 times the valid proofs per second of
  the first envelope, with the chance per job flat from 14336 to 16384.
  The envelope chunks peaked at 258 ms. `MAX_SWEEPS = 16,777,216` bounds
  every accepted job. The ANE path keeps its own cap of 65,536 sweeps.
- **Binary.** `quip-metal-msa`, same CLI as `quip-metal-sa`.

### Precondition on inputs

The kernel reads `J < 0` as `-1`, `J != 0` as a bond, and `h < 0` as `-1`.
Consensus jobs carry `J` in `{-1, 1}` and `h` in `{-1, 0, 1}`, which the
protocol validates before the sampler. Other inputs still produce valid
`+-1` spins scored by `energy_milli`. They are not optimal for that graph.

### Diversity

Each of the 32 replicas of a word update draws its own acceptance. CUDA made
the same change in `faa3846e`. The first port shared one threshold `M` across
the word, and the CPU and CUDA kernels then shared one across 64. Replicas
that reached one state then made the same moves, and the reads of a job ended
in one state per word. The fixed-beta tests in `tests/msa_dense.rs` and
`tests/msa_spill.rs` check each seed against the exact Boltzmann
distribution. `AGENTS.md` makes these tests mandatory.

## Deferred at port time, built since

The first port deferred the four items below. Each one now has code on this
branch. Two of them stay behind a switch, for unrelated reasons. The
diagnostic build stays test-only because the Metal compiler API exposes no
way to set a build switch from production code. The four-colouring stays
opt-in because measurement did not support a new default.

- Lazy chunk commit for cancellation. In the production path in
  `src/streaming.rs`. Each batch commits one chunk at a time and checks
  cancellation before it encodes and commits each later chunk. The planner
  accounts for the two batches that overlap.
- Diagnostic compile switches. Prepending `#define QUIP_MSA_DIAGNOSTICS` to
  `kernels/msa.metal` renames the entry point to `msa_anneal_diag` and adds a
  flip counter at buffer 25 and energy parts at buffer 29. No production code
  compiles it.
- A `ulong` word variant with state in device memory. An isolated experiment in
  `kernels/msa64.metal` and `tests/msa64_experiment.rs`. At equal group counts
  the paired speed ratios ranged from 1.20 to 1.50, with a median of 1.44. The
  raw driver excludes the miner channel, the governor, and result scoring, so
  this is not a production speed claim. No file under `src/` refers to it.
- A Zephyr four-colouring. Opt-in behind `QUIP_METAL_MSA_FOUR_COLOR=1`
  and off by default. The September 21 production-channel study used 60
  historical blocks and three independent random draws per block in each arm.
  At 64 reads and 14,336 sweeps, four colors changed mean lowest energy by
  minus 500 milli on Metal and minus 544 milli on ANE. Their 95 percent intervals were
  [-2056, 1000] and [-2333, 1256] milli. Negative means better energy.
  Neither interval establishes a penalty or equal quality. Valid-proof rate
  ratios also include 1. Metal keeps greedy order. ANE keeps four colors.
  A failed edge check selects the greedy scheme. The
  [quality report](perf/2026-09-21-coloring-router.md) gives the rates,
  time to a valid result, and study limits.

## Neural engine execution

The ANE program uses 32, 64, 96, or 128 physical lanes. It rounds the read
count up to the next group of 32 lanes. Each fp16 surface channel needs a
64-byte stride. Results contain exactly the requested number of reads.
The generator keeps the original 128-lane random stream prefix.

The host fills the next threshold bank while the current ANE request runs.
Two banks keep this work separate. The state surfaces stay in order. Each
request waits for the prior request before it selects its input state.
Reset, read-back, and destruction also wait for pending work. The sweep order
stays the same.

The production path keeps sparse couplings and one sweep per dispatch.
The controlled comparison used 16,384 sweeps. At 64 reads, median full-run
wall time fell from 8.406 to 5.706 seconds. At 128 reads, it fell from 14.229
to 8.222 seconds. Every seeded spin array matched the serial control. The
[overlap report](perf/2026-09-21-ane-overlap.md) records the hardware checks,
timing results, and study limits.

## Read and sweep policy

Metal keeps 64 reads, a sweep range of 4096 to 14,336, one threadgroup per
core, and safety 0.4. These are the shipped settings from the September 18
studies. The planner targets 400 ms chunks. The accepted scale run reached
444 ms without watchdog termination. The target is not a strict bound.

Standalone ANE keeps its adaptive default of 128 reads and 2048 to 8192
sweeps. The new fixed-budget study compares 64 and 128 reads at 14,336 sweeps.
At 64 reads, the observed valid-proof rate rose from 0.0717 to 0.0811 per
second. The rate ratio was 1.131, with a 95 percent interval of [0.924, 1.343].
That interval holds measured times fixed. It does not establish a rate gain.

At 128 reads, 95 of 180 jobs were valid, against 70 at 64 reads. Reducing
reads worsened mean lowest energy by 4000 milli, with a 95 percent interval
of [2567, 5422]. Keep 128 reads when the chance per job matters. Use
64 reads for the measured combined workload.
This study does not retune the standalone adaptive sweep range.

## Router job-mix policy

For a finite batch of 300 Advantage2 jobs, use Metal alone. The measured
jobs had unit coefficients, 64 reads, and 14,336 sweeps. All could run on
either engine. Set these keys in the coordinator's `backend_toml`:

```toml
enable_metal = true
enable_ane = false
```

Four balanced rounds gave 4.609 valid proofs per second on Metal alone and
3.811 with both engines. The combined-to-Metal rate ratio was 0.827. Its
95 percent interval was [0.776, 0.874], with observed times held fixed.
The combined runs sent 13 of 1200 jobs to ANE. Total wall time, including
queue drain, was 118.344 seconds with both engines and 98.068 on Metal alone.
The mean change in lowest energy was 183 milli. Its 95 percent interval
was [-347, 703]. These results support Metal alone for this workload.

The engine flags still default to true. When a workload requires ANE,
keep the existing one-job ANE slot and Metal batching. The queue lets later
eligible Metal work pass jobs that must wait for ANE.
The results apply only to the measured finite workload. The
[router report](perf/2026-09-21-coloring-router.md) gives all window results.
Nonce screening remains in `fjo.10` for release 0.3.4.

## Success criteria

1. `cargo clippy --all-targets --all-features -- -D warnings` and
   `cargo fmt --check` are clean.
2. `cargo test` passes on Apple Silicon, including the new conformance,
   golden parity, chunk identity, and streaming tests.
3. `quip-metal-msa --capabilities` advertises `"algorithm":"msa"` and
   `--check` succeeds.
4. Use `tests/fixtures/advantage2-system1.edges`, with 4577 nodes, 41515
   edges, and eight greedy classes. Each read must contain only `+-1`
   spins, with energy equal to `energy_milli`.
   The multi-spin kernel at 128 reads must meet the simulated annealing
   reference rate at 2048 sweeps and 256 reads.
   Measurements on 2026-09-15 used Apple M4 Max with 40 GPU cores and 40 jobs.
   At T=1 and 16384 sweeps, multi-spin reached 7.27 jobs/s.
   The reference reached 1.02 jobs/s at its production T=6.
   With safety 0.2, three rounds at 7392 sweeps peaked at 261 ms.
   Each round covered 1, 2, 5, 10, and 40 jobs at 128 reads.
   The envelope measurements peaked at 258 ms. The README records these results.
5. The planner targets chunks below 400 ms. This is a tuning target, not a
   strict acceptance bound. The accepted 64-read scale study reached 444 ms
   without watchdog termination, as recorded in `fjo.11`.
