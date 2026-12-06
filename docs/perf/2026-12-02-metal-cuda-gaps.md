# Closing results for the Metal and Nvidia solver gaps, 2026-12-03

Metal multi-spin annealing now runs 2,000,000 sweeps at one sweep per rung.
On `spx-2026-11-20.weighted.t11`, `quip-metal-msa` reached a gap of 0.0108%
to the ground state, and `quip-metal-msa-descent` reached 0.0063%. Before
this branch, the same model refused every run past 8,192 rungs. The audit
of Metal against the CUDA solvers at `quip-solver-cuda` `02a9597` found 11
gaps. The [gap status](#gap-status)
section lists the commits that close each one.

## Setup

- The device is an Apple M4 Max with 40 GPU cores on macOS 26.7.1.
- Code: branch `fix/metal-gaps` at `64e72c3`, release build. The base is
  `5155f16` (`origin/main` at the audit).
- `weighted.t11`: 38,786 nodes, 80,731 edges, integer coefficients, proven
  ground state –1,394,530. `unit.t00`: 16,332 nodes, 11,983 edges, unit
  coefficients, proven ground state –22,175. Both models come from the
  QuantWheel spike. `qwspike run --dump-problem` converted each model into
  `--solve` JSON with 64 reads, seed 1, and one sweep per rung.
- The sample time is `timing.sample_us` from the `--solve` output.

## 2,000,000 sweeps on `weighted.t11`

Every run completed. Both binaries ran the same JSON with the same seed, so
the raw MSA best of the descent binary equals the best of `quip-metal-msa`.

| Sweeps | Rungs | `quip-metal-msa` best | Gap | Sample time | `quip-metal-msa-descent` best | Gap | Sample time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4,096 | –1,393,972 | 0.0400% | 3.9 s | –1,394,152 | 0.0271% | 3.8 s |
| 16,384 | 16,384 | –1,394,154 | 0.0270% | 13.2 s | –1,394,276 | 0.0182% | 13.2 s |
| 131,072 | 131,072 | –1,394,316 | 0.0153% | 118.7 s | –1,394,390 | 0.0100% | 125.6 s |
| 2,000,000 | 2,000,000 | –1,394,380 | 0.0108% | 1,407.5 s | –1,394,442 | 0.0063% | 1,381.8 s |

- The descent took 0.07 to 0.18 s of host time on each job. Tile recovery
  found no tiles on this model, and the loop stage did not run.
- The first 2,000,000-sweep run of `quip-metal-msa` took 1,877.6 s. A
  second run with the same JSON took 1,407.5 s and returned the same best
  energy. The descent binary ran the same kernel in 1,381.7 s. The table
  gives the second run. The cause of the slow first run is not known.
  Other GPU work on the Mac at that time is one possible cause.
- The 4,096-sweep runs include the first pipeline build of the process.
  Warm runs of the same job took 2.76 s of wall time in an earlier
  measurement on this branch.
- At 2,000,000 sweeps the `--solve` output is 2.5 GB. Each of the 64
  solutions repeats the 2,000,000-entry beta ladder that `quip-solver-core`
  reports.

The audit measured these results on `5155f16`:

| Sweeps | Sweeps per rung | Result | Best energy | Gap | Sample time |
| ---: | ---: | --- | ---: | ---: | ---: |
| 4,096 | 1 | completes | –1,393,804 | 0.052% | 2.6 s |
| 16,384 | 1 | `capacity` | none | none | none |
| 16,384 | 2 | completes | –1,394,006 | 0.038% | 10.3 s |
| 131,072 | 16 | completes | –1,394,244 | 0.021% | 81.0 s |
| 1,048,577 | 256 | `capacity` (`MAX_SWEEPS`) | none | none | none |

## Neural engine timing on `unit.t00`

| Sweeps | Flags | Engine | Best energy | Gap | Sample time |
| ---: | --- | --- | ---: | ---: | ---: |
| 4,096 | default | Metal GPU | –22,167 | 0.0361% | 0.54 s |
| 4,096 | `--no-ane` | Metal GPU | –22,167 | 0.0361% | 0.52 s |
| 16,384 | default | Metal GPU | –22,175 | 0% | 2.12 s |
| 16,384 | `--no-ane` | Metal GPU | –22,175 | 0% | 2.06 s |

The audit measured 16.1 s at 4,096 sweeps and 36.5 s at 16,384 sweeps on
the ANE. `unit.t00` has 16,332 nodes, past the 6,016-node threadgroup frame.
`1fbe0ac` routes such unit models to the Metal GPU by default, so both
settings ran on the GPU: the debug log of each run shows the Metal MSA
dispatch. The GPU path is 30 times faster at 4,096 sweeps and 17 times
faster at 16,384 sweeps. It also reached the ground state at 16,384 sweeps.

## Weighted measurements, `5155f16` against the branch

Each comparison holds the concurrency fixed. The `5155f16` harness anneals
one model with `sample_ising_tuned`, so the branch rows use
`quip-metal-bench run --nonces 1`. Each run does one warm-up and then 3
measured repeats. Every run uses seed 0 and the default tuning. Best energy is the
lowest energy of the first model. The models are:

- Weighted K20: the complete graph on 20 nodes, integer `h` in –1,000 to
  1,000 and `J` of random sign in 1 to 1,000. 64 reads, 2,000 sweeps,
  4 sweeps per rung.
- Weighted Advantage2: `tests/fixtures/advantage2-system1.edges` (4,577 nodes,
  41,515 edges) with weights from the same ranges. 64 reads, 1,024 sweeps, 1 sweep per
  rung.
- `weighted.t11`: 64 reads, 4,096 sweeps, 1 sweep per rung.

The `5155f16` harness and the branch bench ran in one session, alternating
in two rounds. Each value is the median of 6 measured repeats, 3 per round.
Every run is on Apple M4 Max with `concurrent_models` 1.

| Model | Branch pipeline | `5155f16` GPU ms | Branch GPU ms | Change | `5155f16` wall ms | Branch wall ms | Change | `5155f16` best | Branch best |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted K20 | `msa_weighted_f32` | 131.92 | 31.84 | –75.9% | 138.36 | 32.16 | –76.8% | –37,237 | –39,415 |
| Weighted Advantage2 | `msa_weighted_f32` | 125.25 | 116.18 | –7.2% | 142.84 | 124.22 | –13.0% | –8,492,665 | –8,491,311 |
| `weighted.t11` | `msa_weighted_i8_spill_f32` | 2,506.83 | 2,603.45 | +3.9% | 2,577.06 | 2,631.32 | +2.1% | –1,393,822 | –1,393,978 |

The default bench width loads 80 models on this device. The branch alone
gives these full-width figures. `5155f16` has no bench and no load path, so
these rows have no old counterpart:

| Model | `concurrent_models` | GPU ms | Wall ms | Best of model 0 |
| --- | ---: | ---: | ---: | ---: |
| Weighted K20 | 80 | 198.74 | 250.94 | –39,415 |
| Weighted Advantage2 | 80 | 1,748.22 | 1,834.27 | –8,491,311 |
| `weighted.t11` | 80 | 38,967.93 | 39,426.76 | –1,393,978 |

The full-width rows ran right after one hour of continuous GPU load. A
one-model run at that time was 16% to 21% slower than the paired runs. The
full-width rows can be slow by a similar amount. Compare them with
full-width runs taken under the same conditions.

On `weighted.t11`, the branch is slower than `5155f16`. In the paired runs
the cost is 3.9% of GPU time and 2.1% of wall time. An earlier
measurement on this branch, in separate sessions, found 8.4% of GPU time
(2,500.14 against 2,709.64 ms) and 6.0% of wall time (2,603.5 against
2,759.8 ms). Both sides of that measurement ran one model at a time, so
`concurrent_models` was 1, but the records predate that field. The best
energies at seed 0 were –1,393,822 on `5155f16` and –1,393,978 on the
branch. Two correctness fixes cause the cost.
`5155f16` gave the 32 replicas of a word one shared acceptance draw. That
made the anneal cheaper and coupled the replicas. `30d243c` gives each
replica its own draw, and `d7f7fd6` replaces the per-rung threshold rows with
the fixed acceptance table. The owner accepted this cost.

The per-commit attribution ran `weighted.t11` at 64 reads and 1,024 sweeps
on Apple M4 Max and gives the median GPU ms of 3 repeats. Each row ran one
model through `sample_ising_tuned`, so `concurrent_models` was 1. That
harness did not record the field or the best energy. The last row,
from `quip-metal-bench`, is the one row with a best energy. Read the GPU times as a
latency trend, not as a comparison of solution quality.

| Commit | Change | `concurrent_models` | GPU ms | Best energy |
| --- | --- | ---: | ---: | ---: |
| `5155f16` | base | 1 (not recorded) | 628.2 | not recorded |
| `d7f7fd6` | fixed acceptance table, fixed-point beta per rung | 1 (not recorded) | 689.9 | not recorded |
| `30d243c` | acceptance draws per lane | 1 (not recorded) | 1,089.7 | not recorded |
| `e2c3d07` | flat-move relaxation | 1 (not recorded) | 1,157.8 | not recorded |
| `81e4c47` | parallel replica updates | 1 (not recorded) | 773.7 | not recorded |
| `2e001fe` | bounds and RNG cleanup (auto I32) | 1 (not recorded) | 764.9 | not recorded |
| `a2e48d3` | auto F32 lane by flip cost | 1 (not recorded) | 676.7 | –1,393,708 |

The weighted lane rule picks F32 when twice the largest local field is below
2^24 coefficient steps. On every shape measured, F32 was at least as fast as
I32. These runs used `quip-metal-bench` on Apple M4 Max before the bench had
a load path. Each run annealed one model, so `concurrent_models` was 1 on
both lanes, but the records predate that field. The best energy is the
lowest of 3 repeats at seed 0.

| Model | Nodes | Reads | Sweeps | I32 GPU ms | I32 best | F32 GPU ms | F32 best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K20, integer to 1,000 | 20 | 64 | 2,000 | 38.1 | –39,415 | 32.0 | –39,415 |
| K20, integer to 1,000 | 20 | 1,024 | 2,000 | 37.9 | –39,415 | 32.5 | –39,415 |
| Advantage2, integer to 1,000 | 4,577 | 64 | 1,024 | 150.3 | –8,492,861 | 117.3 | –8,491,311 |
| Advantage2, integer to 1,000 | 4,577 | 256 | 1,024 | 154.1 | –8,502,735 | 117.4 | –8,501,945 |
| `weighted.t11` (spill) | 38,786 | 64 | 4,096 | 3,042.9 | –1,393,960 | 2,681.1 | –1,393,978 |
| `weighted.t11` (spill) | 38,786 | 256 | 1,024 | 763.6 | –1,393,738 | 672.8 | –1,393,708 |
| Circulant degree 20, int32 | 200,000 | 64 | 256 | 1,372.9 | –299,835,343 | 1,020.2 | –299,845,245 |
| Circulant degree 40, int32 (dense rows) | 4,096 | 64 | 1,024 | 785.4 | –9,659,829 | 707.6 | –9,647,249 |
| Circulant degree 40, int8 (dense rows) | 4,096 | 64 | 1,024 | 751.5 | –1,236,432 | 730.3 | –1,235,532 |
| Circulant degree 62, int32 (spill) | 20,000 | 64 | 1,024 | 2,144.0 | –65,270,070 | 1,901.6 | –65,210,944 |

One seed per row cannot rank the lanes on solution quality.

## Costs of the replica-independence fixes

- **Sparse unit MSA (`3aa2ed9`).** Each replica now draws its own Bernoulli
  masks. On the 4,577-node Advantage2 unit model (64 reads, 4,096 sweeps, a
  batch of 20 problems), GPU throughput was 473,893 model sweeps per second
  before and 350,952 after, a drop of 25.9%. The lease screen ran 210,433
  salts per second before and 173,230 after, a drop of 17.7%. The mean best
  energy did not get worse (–14,395,200 against –14,391,300 before).
- **Lease screen dispersion (`23126ea`).** On a zero-field four-spin ring at
  beta 0.3, 12,288 screen reads in 384 words reach the ground state with a
  share of 0.3470, against the exact Boltzmann share of 0.3451. The
  per-word dispersion is 1.083 (1.0 for independent reads). A control build
  with one shared draw per word gave a share of 0.3776 and a dispersion of
  33.427.
- **SA checkpoint (`2647764`).** Each SA read now has its own xoshiro128++
  stream. The persistent RNG buffer holds 20 bytes per padded read: four
  state words and the node that the sweep leaves out. The buffer was 8 bytes
  per read allocated and 4 bytes per read in the capacity model before.
  The capacity model now charges the allocated 20 bytes.

## High-degree sparse multi-spin chunk ceiling

The ignored hardware timing test `sampler::tests::weighted_msa_high_degree_chunks_stay_under_the_ceiling`
ran in release mode on the Apple M4 Max at `f12ad87`:

```sh
cargo test --release --lib weighted_msa_high_degree_chunks_stay_under_the_ceiling -- --ignored --nocapture
```

Each case runs a 6,016-node, degree-62 circulant graph (`MSA_MAX_NODES`, 186,496 edges)
at 128 reads, 8,192 sweeps, and seed 42. It tests both 128 and 1 sweeps per rung.
Every chunk stayed below the 400 ms ceiling. The test passed in 86.71 s.

| Batch | Sweeps per rung | Chunks | Max chunk ms | Total GPU ms |
| --- | ---: | ---: | ---: | ---: |
| `weighted x1` | 128 | 320 | 52.2 | 13,913.9 |
| `weighted x8` | 128 | 576 | 29.8 | 14,445.8 |
| `unit x1` | 128 | 64 | 85.4 | 4,028.2 |
| `unit x8` | 128 | 128 | 68.2 | 4,060.2 |
| `float x8` | 128 | 448 | 13.9 | 5,794.0 |
| `weighted x1` | 1 | 316 | 45.8 | 14,002.3 |
| `weighted x8` | 1 | 547 | 27.3 | 14,436.7 |
| `unit x1` | 1 | 47 | 118.4 | 4,054.7 |
| `unit x8` | 1 | 81 | 68.5 | 4,082.9 |
| `float x8` | 1 | 432 | 17.0 | 5,816.5 |

## Fixed-seed fingerprints, `5155f16` against the branch

The fingerprints are FNV-1a hashes over the spins and energies of each read,
on Apple M4 Max. They record regression evidence. They are not a
bit-identity rule: the resident slot path may change.

The stream fingerprints come from `sample_ising` on the 32-node mixed ring
(`tests/stream_contract.rs`). The fixture runs 8 reads for 64 sweeps with
seed 3. The unit row uses
the ring's own weights and the wide row uses a quarter of them. The resident
rows hash word 0 of the batch CSR run that the slot entry replays
(`slots::resident_parity_cases`): 32 reads, seed 42. A scratch test ran the
same code on `5155f16`, `d7f7fd6`, `30d243c`, and the branch.

| Fingerprint | Baseline | Branch | Changed by |
| --- | --- | --- | --- |
| SA unit | 12425980530880257925 | 18138086574704816891 | `2647764` (xoshiro128++ stream per read) |
| SA wide | 8418181311743094675 | 15904645880884546705 | `d7f7fd6` (fixed acceptance table), then `2647764` |
| MSA unit | 9152042185006232715 | 16515902271904283283 | `3aa2ed9` (Bernoulli draws per replica) |
| MSA wide | 17607526786873349171 | 15359705872343673799 | `d7f7fd6`, then `30d243c` (draws per lane), then `e2c3d07` (flat moves and `lane_hash`) |
| Gibbs unit | 512623548151989161 | 512623548151989161 | unchanged |
| Gibbs wide | 12052230942957033081 | 7040016920039837415 | `d7f7fd6` |
| Resident slot word 0, 2 nodes | `0x2db3e6416eec6190` | `0xcd3b269398879250` | `3aa2ed9` |
| Resident slot word 0, 6,016 nodes | `0xcb16ab4596db8b35` | `0x5b6fa648da3ba62c` | `3aa2ed9` |
| Lease screen word, 2 nodes | `0xe4e597c3f7b7b418` on `d277fa1`, the parent of `3aa2ed9` | `0x6034ecb32e5f0fa4` | `3aa2ed9` |
| Lease screen word, 6,016 nodes | `0x4614dd8c9b2d1989` on `d277fa1`, the parent of `3aa2ed9` | `0x9e2063097c5062b0` | `3aa2ed9` |

The intermediate values are SA wide 2424098260669824963 and Gibbs wide
7040016920039837415 from `d7f7fd6`, and MSA wide 5800519120233906579 at
`d7f7fd6` and 6673568924231886361 at `30d243c`. The resident slot values on
`5155f16`, `d7f7fd6`, and `30d243c` equal the values on the parent of
`3aa2ed9`, so the resident unit path kept its reads until `3aa2ed9`. The baseline
is `5155f16` on every row except the two lease screen rows. The screen test
first ran on `d277fa1`, the parent of `3aa2ed9`, and was not run on
`5155f16`.

## Gap status

| Gap | Closing commits | Result |
| --- | --- | --- |
| 1. Wide threshold table capped jobs at 8,192 rungs | `d7f7fd6` | One fixed 65,536-entry table and a `(beta_fixed, cut)` pair per rung. No rung cap |
| 2. Sweep cap of 1,048,576 | `3ac7c2b` | `MAX_SWEEPS` is 16,777,216. The ANE keeps 65,536, and a longer job runs on the GPU |
| 3. Shared acceptance draws in multi-spin annealing | `30d243c`, `e2c3d07`, `3aa2ed9`, `23126ea` | Each replica draws for itself on the weighted, dense, ANE, sparse unit, slot, and screen paths |
| 4. Unit kernel had no spill and no degree past 20 | `c0b656f` | Unit models stay on the bit-sliced kernel past 6,016 nodes and to degree 62 |
| 5. 400 ms cap on one sweep | `f3901cb`, `d8b2159`, `a94a2ea` | Dense MSA, dense Gibbs, dense SA, and global SA split a sweep into parts |
| 6. No `int8` storage on spilled or dense-row weighted MSA | `50a5370`, `7852a41`, `a2e48d3`, `949e835` | `int8` couplings where they fit, and the F32 lane on integer models |
| 7. No host descent or family binaries | `79b8e96`, `4b65c04`, `7297832`, `fd35680`, `eedb02c` | `quip-metal-msa-descent`, `quip-metal-flow-loops`, and `quip-metal-dipolar` |
| 8. ANE routing held 6,017 to 16,384-node unit models | `1fbe0ac` | Those models prefer the GPU, and `--no-ane` turns the ANE off |
| 9. Beta-range batching, stall watchdog, beta ladder | `3d11450`, `714651e`, `849248c`, `ef555f9`, `d99f96c` | One ladder per problem, batching on the resolved range, and the stall watchdog flags |
| 10. Coefficient limits, dense routing, read caps | `f65e947`, `e9d7b5c`, `a3119ff`, `008e43d` | Admission by coefficient scale, self-loops, sparse MSA to degree 62, and up to 1,024 reads |
| 11. Bench, probe, and cold pipeline builds | `c6b5a95`, `a2e48d3`, `07b3e91`, `6499a29`, `64e72c3`, `4a1aa07`, `c0c44bf`, `2042d32`, `5a0a78d`, `5ff3671`, `e6951dc` | `quip-metal-bench`, probe slowdown curves, and pipelines compiled on first use with a disk cache |

## Related reports

- [Metal RNG evaluation](2026-12-03-metal-rng-evaluation.md) sets the
  draw layout of the weighted lanes.
- [Test suite reduction](2026-12-03-tests-optimizer.md) records the
  tests-optimizer changes on this branch.
