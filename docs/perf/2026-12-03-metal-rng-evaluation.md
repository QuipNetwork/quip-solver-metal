# Random number generator evaluation for the Metal kernels

This report records the RNG evaluation that set the draw layout of the weighted multi-spin lanes. It describes the kernels at the evaluation base. Later commits on this branch changed two rows of the inventory: the sparse unit kernel now draws per replica (`3aa2ed9`), and SA now gives each read its own xoshiro128++ stream (`2647764`). The [Metal CUDA gap report](2026-12-02-metal-cuda-gaps.md) records those changes.

Branch `exp/rng-eval` (base `8af1bcc`). Commits `b95e504` and `f60de72`, not pushed. The hardware is an Apple M4 Max (40-core GPU), macOS 26.7.1. The runs took place on 2026-12-02 and 2026-12-03. Other GPU jobs could share the Mac. `p` is a two-sided permutation test on best energy against production, not corrected for about 40 comparisons.

## 1. Random number generator inventory

A spin update is one accept decision for one spin of one read. One multi-spin word update is 32 spin updates.

| Kernel family | Generator | State per stream | Draws per spin update |
|---|---|---|---|
| SA (`sa.metal`, `sa_dense.metal`) | xorshift32 | 1 x u32 per read | 1 per uphill update, 1 per sweep for the sit-out node, 1 per node at start |
| Gibbs (`gibbs.metal`, `gibbs_dense.metal`) | xoshiro128**, seeded by splitmix32 | 4 x u32 per thread | 1 per update (the wide build skips the draw when abs(h_eff) > cut) |
| MSA unit (`msa_anneal`, unit spill, `msa_anneal_slots`, `msa_screen`, all through `flip_mask`) | xoshiro128** | 4 x u32 per thread | 1/32: one geometric threshold shared by the 32 lanes, by design. The sit-out node uses a stateless splitmix32 hash |
| MSA weighted (int, int8, and float lanes, in dense-row and spill builds) | xoshiro128** plus `lane_hash(draw, lane)`, one fmix32 | 4 x u32, and `lane_hash` has no state | 1/32 stream draw plus 1 fmix32 per uphill lane with de <= cut |
| MSA dense (`msa_matrix_anneal`) | Stream `k % V` in device memory. Lane 0 loads and stores 4 words and broadcasts, then `lane_hash` per lane | 4 x u32 per virtual thread, in device memory | As weighted, plus a 32-byte device load and store per node |
| msa64 (isolated benchmark pipeline) | xoshiro128** | 4 x u32 | 8,192-entry threshold row per rung shared by 64 lanes. Not measured |
| Cluster / Otsuka (`cluster.metal`) | Two-word xorshift (10, 13, 10), period 2^64 - 1, seeded on the host by splitmix64 | 2 x u32 | 1 per uphill or heat-bath test, 1 per bond test, 1-2 per pair choice |
| Dipolar | splitmix64 on lane 0 | 1 x u64 | Proposal draws |
| Flow loops | none | - | - |

Approximate ALU cost per 32-bit output, counted from source:

| Generator | Ops | Multiplies | Live registers |
|---|---:|---:|---:|
| xorshift32 | 6 | 0 | 1 |
| Cluster xorshift | 8 | 0 | 2 |
| xoshiro128** | ~12 | 2 | 4 |
| xoshiro128++ | ~11 | 0 | 4 |
| xorshift128+ (64-bit operations emulated) | ~20 | 0 | 4 |
| Keyed counter hash (2 x fmix32) | ~20 | 4 | 3 |
| `lane_hash` | ~9 per lane | 2 | 0, independent per lane |

## 2. What the Nvidia solver changed in 0.3.8-rc1 and why

All three steps are on the weighted (packed integer) MSA path:

1. **b22a48fa** (Nov 28): every replica shared one uniform per spin update, so on small models the reads merged onto one trajectory (K_20: 3 distinct states of 64). The fix gives each lane its own splitmix64 hash of slot, rung, sweep, spin, and lane.
2. **58350504** (Nov 28): a per-thread xorshift128+ stream replaced the hash for speed (Advantage2 I32 lane: 138 to 121 µs per sweep on an RTX A4000).
3. **619bb350** (Nov 29): xoshiro128++ replaced xorshift128+, because xorshift128+ fails PractRand after 4 MB of the kernel's draw streams (the linear low bit). Two 32-bit outputs make one 64-bit draw word (121 to 119 µs per sweep).

In 0.3.8-rc1, the unit kernel still shares one draw across replicas. The non-packed weighted path still uses the per-lane splitmix64 hash. SA uses xorshift32, and Gibbs uses xoshiro128**. Metal already has a match for b22a48fa (`lane_hash`, commit 30d243c). Metal's per-lane hash is one 32-bit fmix32, so CUDA's speed reason (64-bit multiplies) does not carry over.

## 3. Measurements

The tables number the generators from 0 to 3. Generator 0 is production. Generator 1 is xoshiro128++. Generator 2 is xorshift128+. Generator 3 is the keyed counter hash. "Stream/lane" means each lane draws from the thread's stream, as CUDA does, instead of `lane_hash`.

### Weighted t11, the main quality test

38,786 nodes, spill storage, 64 reads, 4,096 sweeps, sweeps_per_beta 1, seeds 1-10. Ground state –1,394,530.

| Generator | Lane draw | GPU ms median (min-max) | Paired Δ | Best | Median best | Gap of median best | p |
|---|---|---|---|---|---|---|---|
| xoshiro128** | lane_hash | 4300.8 (4207-4319) | - | –1,394,052 | –1,394,019 | 0.0366% | - |
| xoshiro128** | stream/lane | 5278.9 (5135-5414) | +22.7% | –1,394,082 | –1,393,981 | 0.0394% | 0.28 |
| xoshiro128++ | lane_hash | 4249.6 (4154-4366) | −1.3% (9 of 10) | –1,394,046 | –1,394,006 | 0.0376% | 0.51 |
| xoshiro128++ | stream/lane | 5168.3 (5064-5536) | +20.1% | –1,394,062 | –1,394,002 | 0.0379% | 0.82 |
| xorshift128+ | lane_hash | 4401.5 (4309-4431) | +2.3% | –1,394,070 | –1,394,011 | 0.0372% | 0.91 |
| xorshift128+ | stream/lane | 5683.1 (5535-5973) | +32.0% | –1,394,050 | –1,394,005 | 0.0376% | 0.53 |
| Counter hash | lane_hash | 4421.6 (4315-4942) | +2.8% | –1,394,052 | –1,393,976 | 0.0397% | 0.07 |
| Counter hash | stream/lane | 4872.3 (4769-4887) | +13.2% | –1,394,068 | –1,394,012 | 0.0371% | 0.81 |

Lane agreement after annealing was 0.9799-0.9801 for neighbouring lanes. Two lanes of one word gave the same range, as did lanes of different words. Every variant gave 64 distinct reads.

### Paired kernel-time change against production on other models

| Model and path | Production | ++ | xorshift128+ | Counter hash | Stream/lane | Quality |
|---|---|---|---|---|---|---|
| Advantage2 unit, 4,577 nodes, `msa_anneal`, 64 reads, 4,096 sweeps, 10 seeds | 167.6 ms | +0.1% | +0.3% | −1.2% (10 of 10) | - | p ≥ 0.30 |
| 27,545-node unit circulant, degree 20, `msa_unit_spill`, 256 reads, 2,048 sweeps, spb 32, 5 seeds | 1264.9 ms | 0.0% | 0.0% | −2.1% (5 of 5) | - | p ≥ 0.10 |
| Advantage2 weighted (J ±1..5, h −2..2), threadgroup, 4,096 sweeps, 10 seeds | 657.9 ms | −0.3% | +4.3% | 0.0% | +10.3% to +25.4% | p ≥ 0.12 |
| Dense K_512 integer weights, forced dense, 1,024 sweeps, 5 seeds | 2714 ms | −0.1% | −1.9% | −3.8% | −4.9% to −7.6% | all reach –28,971 |
| Dense K_512 unit couplings, 1,024 sweeps, 5 seeds | 1325 ms | 0.0% | −0.8% | −1.2% | −5.2% to −6.3% | all reach –8,796 |
| Gibbs, Advantage2 weighted, 4,096 sweeps, 10 seeds | 590.3 ms | +0.2% | +0.1% | +0.3% | - | p ≥ 0.08 |
| SA, Advantage2 weighted, 512 sweeps, 10 seeds | 5284 ms | +0.1% | −0.1% | +1.7% | xoshiro128** −0.8% (n.s.) | p ≥ 0.27 |

Stream/lane wins on the dense path alone, where each lane is its own SIMD thread. It removes lane 0's 32-byte device load and store and the broadcast for every node.

### Correlation at a fixed temperature

| Model | Same word | Cross word | Distinct reads |
|---|---|---|---|
| Advantage2 weighted, beta 0.3, 512 sweeps | 0.524 | 0.523 | 64 |
| K_20, beta 0.05, spb 4, 512 sweeps (CUDA's collapse test) | 0.502 | 0.500 | 64 of 64 |
| Dense K_512, beta 0.05, 256 sweeps | 0.499 | 0.48-0.51 | 64 |
| Advantage2 unit, beta 0.3 (one shared draw per word, by design) | 0.5016 | 0.4966 | 64 |

A CPU check of `lane_hash` ran over 2 million word updates. The largest correlation over all 496 lane pairs of the low 16 bits is 0.0023. That is about 3σ, as expected for the largest of 496. A 16 by 16 chi-square test with 255 degrees of freedom ran on 10 cases. The cases cover 5 lane pairs, with the low 16 bits and the top 23 bits of each. The statistics are 249.1 to 294.6. One case of 10, the top 23 bits of lanes 0 and 31 at 294.6, is past the 95% bound of 293. A 5% level puts about 0.5 of 10 cases past the bound by chance. P(both < 0.1) is 0.00985 to 0.01013 against 0.01000. The counter hash ran 3 cases with statistics of 254.2 to 275.0, all below the bound.

## 4. Recommendation per kernel family

The paired comparisons in section 3 found no quality difference between the generators in any measured family. The tests had 5 to 10 seeds per cell, so they cannot detect small differences. The cluster generator was not measured. The choice rests on throughput.

| Family | Recommendation | Expected gain | Risk |
|---|---|---|---|
| MSA weighted | Keep `lane_hash` per lane. Do not port CUDA's per-thread stream per lane. xoshiro128++ for the stream is optional | ++: −1.3% on t11, −0.3% threadgroup | The unit and resident paths share the stream function. Every seed's reads change, so read fixtures need updating |
| MSA unit and resident | Keep xoshiro128**. Leave the resident slot path unchanged | Counter hash: −1.2% to −2.1% | It would change reads for existing slot jobs |
| MSA dense | Per-lane register streams give the one clear gain. This is an owner decision | −5% to −8% | It breaks the dense/sparse bit parity that `tests/msa_dense.rs::the_dense_path_matches_the_sparse_path` tests |
| Gibbs | Keep xoshiro128** | none | - |
| SA | Keep xorshift32 for now. Move to xoshiro128** if read counts grow | −0.8% (n.s.) | All threads share one cycle of 2^32 − 1. At 64 reads x 4,096 sweeps about 17 thread pairs overlap. The change costs 16 B of state per thread |
| Cluster | Keep the generator. Not measured | - | Pinned to a host reference by parity tests |

### 4b. Draw layout for the weighted lanes

Each lane's draw is `lane_hash(base, replica)`, where `base` is a keyed hash of word seed, rung, sweep, and spin, as `sit_out_node` already hashes them. Do not port CUDA's per-thread xoshiro128++ stream. The reasons:

1. In byte mode, one thread tests 8-64 lanes, and a stream makes those draws a serial chain. Walking 32 lanes from a stream was 13-32% slower than `lane_hash`.
2. A replica's uniform does not depend on which thread computes it. The split-run identity in Task 24 holds by construction, Task 23's F32/I32 switch never changes a replica's uniform, dense/sparse parity survives, and no RNG state crosses chunk boundaries. CUDA's reads change with block size and color layout.
3. Quality matches (section 3).
4. CUDA's speed reason (splitmix64 needs 64-bit multiplies) does not apply to one 32-bit fmix32.

Use 16 bits per lane on I32 (one 32-bit hash could serve two lanes, but this is not tested) and 23 bits on F32. The flat-move test `k < 61,440` of 65,536 reuses the I32 16-bit index.

## 5. Experiment commits

- `b95e504` Select the kernel RNG at compile time for the RNG evaluation. The `QUIP_RNG_ALG` and `QUIP_RNG_LANE` defines go through `compile_with`. Variants exist in msa, msa_dense, gibbs, sa, and sa_dense. The SA RNG buffer is 20 B per thread. The harness is `tests/rng_eval.rs`.
- `f60de72` Add complete-graph models to the RNG evaluation harness.

The raw JSONL records, the lane-check output, and the run and summary scripts stayed in a local scratch folder and are not in the repository. The `exp/rng-eval` commits hold the harness.

## 6. Open decisions and limits

- Dense per-lane register streams (−5% to −8%) cost dense/sparse bit parity. The branch kept parity.
- The cluster generator was not measured. Parity tests pin it, and a measurement needs the Otsuka replay harness.
- The evaluation did not time the resident slot dispatch directly. That dispatch shares `flip_mask` with `msa_anneal`, which the evaluation timed.
- Forced dense on Advantage2 was too slow (51 s per run), so the evaluation used K_512 instead.
- msa64 and `msa_float_lane` were not run. TestU01 and PractRand are not installed.
