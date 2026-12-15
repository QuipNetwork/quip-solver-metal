# quip-solver-metal

Metal Ising miners for the [quip.network](https://gitlab.com/quip.network) v0.3
mining protocol: simulated annealing (`quip-metal-sa`), multi-spin coded SA
(`quip-metal-msa`), multi-spin coded SA with host descent
(`quip-metal-msa-descent`), heat-bath Gibbs (`quip-metal-gibbs`), the Otsuka
cluster anneal (`quip-metal-otsuka`), continuous-angle Collective Switched
Motion (`quip-metal-torus`), and the family solvers `quip-metal-flow-loops` and
`quip-metal-dipolar`, shipped as separate binaries. `quip-metal-bench` times
the kernels.

**macOS arm64 only (Apple Silicon).** Metal and IOKit exist on no other
platform, so this crate does not build anywhere else and offers no stub or CPU
fallback. A non-macOS build fails while compiling the Apple-only dependencies.
Build and run on Apple Silicon.

Energies match consensus `quip_solver_core::quip_protocol::scoring::energy_milli`.
The multi-spin kernel computes each read's energy on the device in integer
milli units when every coefficient is a whole number in `i8` range, and the
host rescores 1 job in 1,000 to check it. The host scores the reads of the
other kernels, and of graphs with other coefficients.

## Binaries

| binary | algorithm |
|--------|-----------|
| `quip-metal-sa` | simulated annealing (Metropolis) |
| `quip-metal-msa` | multi-spin coded simulated annealing (32 replicas per word) |
| `quip-metal-gibbs` | heat-bath Gibbs |
| `quip-metal-otsuka` | Otsuka cluster anneal on `quip/twisted-ice-dimer` revision 1 jobs, simulated annealing on every other job |
| `quip-metal-msa-descent` | `quip-metal-msa` with the ANE off, then the `msa-nat-loop/1` host descent on each job's reads. It rejects coordinator leases |
| `quip-metal-flow-loops` | constrained loop search for adapted P and F-static revision 1 family jobs |
| `quip-metal-dipolar` | D-static string and loop search for explicit family instances |
| `quip-metal-torus` | continuous-angle Collective Switched Motion (arXiv:2605.30355) with threadgroup-memory acceleration up to 8,128 nodes |
| `quip-metal-bench` | timing tool, not a miner: `quip-metal-bench run` writes CUDA-schema bench records |

The SA, Gibbs, MSA, MSA descent, and Otsuka binaries take a stall watchdog:
`--stall-secs-per-sweep` (default 0.0004) and `--stall-floor-secs`. The floor
is `max(600 s, total sweeps × seconds per sweep)`, or the fixed floor. If no
batch completes for `max(floor, 4 × longest completion gap)`, the stream
refuses every held job as `DeviceBusy` and starts again on fresh batches.

`quip-metal-msa --no-ane` runs every job on the Metal GPU, as
`enable_ane = false` does. The SA, Gibbs, and MSA kernels admit jobs of up
to 16,777,216 sweeps (`sampler::MAX_SWEEPS`). A job past the
ANE limit of 65,536 sweeps runs on the GPU.

### Bench (`quip-metal-bench`)

`quip-metal-bench run` writes one JSONL file per `--sweeps` value, with one
record for each measured repeat. Each record has the GPU time of the load
(`launch`, from the command-buffer GPU timestamps), the host wall time
(`model_total_ns`), the best energy and read count of the first model, and
`concurrent_models`.

- By default the bench anneals one model per nonce at the device's stream
  width, the load that a miner runs. On an Apple M4 Max the MSA width is 80.
- `--nonces 1` measures the latency of one model. One model ranks kernel
  variants differently from a full device. Compare two runs at the same
  `--nonces`.
- `--kernel` selects the kernel: `sa`, `msa`, `gibbs`, or `torus`.
- `--msa-path` forces a multi-spin path: `auto`, `sparse`, `weighted-i32`,
  `weighted-f32`, `f32`, or `dense`.
- `--model FILE.qmodel` benches a real model in place of the synthetic
  circulant graph (`--nodes`, `--degree`, `--precision`).

Each
[Release](https://gitlab.com/quip.network/quip-solver-metal/-/releases)
has prebuilt `arm64` binaries. A macOS CI runner builds them best-effort
(see [`.gitlab-ci.yml`](.gitlab-ci.yml)).

### Tag a release

The default branch tests a commit, and a tag then publishes it. A tag
pipeline runs no GPU test. Its `tag-on-main` job fails the tag if the tagged
commit is not on the default branch. Tag a commit after its default-branch
pipeline passes:

```sh
git fetch origin main
git merge-base --is-ancestor <commit> origin/main  # exit 0 means the commit is on main
git tag <version> <commit>
git push origin <version>
```

GPU test jobs share one resource group, `metal-card`, so the card runs the
tests of one pipeline at a time.

## Build

```sh
cargo build --release
```

The solver contract (`quip-proto`, `quip-protocol`, `quip-solver-core`) comes
from crates.io at version 0.0.18-rc2, published from
[quip-solver-core](https://gitlab.com/quip.network/quip-solver-core). It
speaks protocol version 3. A miner refuses a coordinator that answers with
version 2, so update the coordinator before you deploy the miners.

A version 3 coordinator can send a beta range and a schedule kind. The session
takes each value from the first source that has it:

1. The job, for one model.
2. `Configure`, for the session. These defaults also apply to `ISING_GENERATE`
   salts.
3. The range that the miner derives from the coefficients of the model, and a
   geometric schedule.

A range is valid when both ends are finite and `0 < hot <= cold`. The session
rejects a job with a range or schedule that is not valid as `MALFORMED`. A
`Configure` with one ends the session with `Fatal` and exit 64.

Each job runs its own ladder. Two jobs of the SA and Gibbs binaries, or two
jobs on the MSA batch path, can share a launch when these values are equal:

- The edge list.
- The sweeps, the sweeps for each beta, and the reads.
- The coefficient path and step.

Models with different weights derive different ranges, and one launch serves
them. A job with a linear schedule and a job with a geometric schedule also
share a launch.

The miners accept `ISING_GENERATE` salt leases. The session draws each salt's
problem from the lease and runs it through the same stream as a plain job.
It sends a `Result` only for a salt whose reads meet the target. Each lease ends
with one `LeaseDone` summary and a credit refund.

The SA, Gibbs and MSA binaries declare the generic problem-family tier. Each
advertises no `solver_id` and no generated or accepted family, because these
sessions do not expand family leases. The session rejects a family lease with
`FamilyUnsupported` and runs no fallback. For an explicit job with a
`FamilyBinding`, the miner solves the plain model and the coordinator decides
acceptance.
`tests/family_compatibility.rs` checks the declaration, each kernel's limits,
and both job paths.

## Otsuka binary (`quip-metal-otsuka`)

`quip-metal-otsuka` has the `solver_id` `quip-metal-otsuka/1`. It
lists `quip/twisted-ice-dimer` revision 1 in its generated and accepted
families. The session expands family leases of that revision and checks
the `FamilyBinding` of explicit jobs.

- A checked twisted-ice-dimer job runs on the Otsuka cluster kernel
  (`kernels/cluster.metal`). Each read is one anneal, and a job has at most 256
  reads. The schedule follows the job, as in the CUDA miner: the job's
  `num_sweeps`, `sweeps_per_beta`, beta range, and beta schedule give the
  beta ladder, and each command buffer runs inside one rung at that rung's
  beta. Every sweep has 2 rounds and a single-spin sweep. The job seed seeds
  the anneal. The host scores each read on the original model.
- Each other job runs on the Metal SA engine of `quip-metal-sa`. For the
  same seed, a plain job returns the same reads on both binaries.
- The cluster kernel and Metal SA never share the GPU. Each plans its
  command buffers against the 500 ms ceiling as if it owns the GPU. A family
  job waits until every plain job ahead of it answers, and no plain job starts
  while a family job runs. With one sweep per beta, the ladder runs one
  command buffer per sweep. One family job at 256 reads and 2,048 sweeps on
  the 4,577-node Advantage2 instance took 4.05 to 4.28 s in three runs on an
  Apple M4 Max: 2,050 command buffers, about 2 ms each, of which about
  1.8 ms is GPU time (`a_production_family_job_time` in
  `tests/cluster_device.rs`).
- A family job that does not fit the cluster layout, the memory budget, or the
  single-buffer limit gets a `Capacity` reject with one refund, and the
  session goes on. The miner refuses the job before it allocates a buffer.
- When the GPU load of other processes passes the `--utilization` ceiling
  with `--yielding` on, a family job stops before its next command buffer,
  and the miner rejects it as busy. The load of the family job itself does
  not count, because the job reports its GPU time to the governor.

`tests/cluster_session.rs` checks the routing, the cancellation, the
refusals, and the job order. `tests/family_compatibility.rs` checks that
the binary passes the family gate for twisted-ice-dimer revision 1.

## Torus solver (`quip-metal-torus`)

`quip-metal-torus` runs continuous-angle Collective Switched Motion (Zick,
Shukla, Marakov, arXiv:2605.30355) on one Apple GPU. Each spin maps to an angle
in `[0, 360)` degrees. Each sweep iterates through all proper edge-color classes
in order, updating edges within each class in parallel. Every 3 sweeps, a
dual-window twist runs near a random axis. Readout picks the lowest-energy spin vector across 100 circle bisectors. Local
fields couple each angle to a per-trial moving ghost angle that steps against
the net field torque.

When one trial angle row (`4 * N` bytes) fits inside Apple Silicon threadgroup
memory (`32,512` bytes, up to 8,128 nodes), `torus_anneal_tg` keeps angles on
chip across every sweep in a command-buffer chunk. Larger models fall back to
`torus_anneal_global`. The binary advertises `backend: "metal"`,
`algorithm: "external"`, `maxDegree: 0`, and `exact-coefficients`, and honors
`--max-nodes` to lower the memory-derived node limit.

The solver ignores `beta_range`, `sweeps_per_beta`, and `schedule` because this
dynamics has no inverse temperature. Set `QUIP_TORUS_WIDTH` to a positive
integer divisible by `32` that also divides the path cap to override the
automatic threads-per-trial width. The path cap is `min(512, aligned_cap)` on
the threadgroup path or `aligned_cap` on the global path. Here `aligned_cap` is
the pipeline's `max_total_threads_per_threadgroup` rounded down to a `32`-thread
boundary. Out-of-range, non-numeric, or non-dividing values fall back to
automatic sizing.

On the threadgroup path (`n <= 8,128`), the sampler clamps the effective width
upward to `128.min(smem_cap)` and caps it at `min(512, aligned_cap)`. Valid
overrides of `32` or `64` become `128`, giving effective widths `128..=512` on
typical Apple Silicon hardware. On the global path (`n > 8,128`), valid
`QUIP_TORUS_WIDTH` values up to `aligned_cap` run unclamped, packing trials
into each threadgroup. Run
`quip-metal-bench run --kernel torus --out bench-results` to time Torus
alongside the other kernels.

## Running

**Connect to a coordinator** (production):

```sh
quip-metal-sa --quip-coordinator unix:///run/quip/coord.sock
```

**Driver / fixed-input (run in isolation).** Use the coordinator's
`drive` harness pointed at the binary — `--source random` for golden-drawn
problems, `--source list <jsonl>` for a fixed replay:

```sh
quip-coordinator drive --miner ./quip-metal-sa \
  --source random --topology-preset advantage2-system1 \
  --count 8 --num-reads 16 --num-sweeps 1030 --report out.jsonl
```

**Introspection:**

```sh
quip-metal-sa --capabilities   # capabilities JSON
quip-metal-sa --check          # probe the backend is runnable
```

## Advertised limits

Each binary derives `maxNodes` and `maxEdges` at startup from the unified
memory of the host and from the one-sweep limit of its kernels. The session
admission applies the same capacity model and the same one-sweep rule, so
`--capabilities` prints the limits that the session enforces.

- `maxEdges` is the coupler count of the largest complete model that the
  session admits.
- `maxNodes` is the largest node count that the session admits for a model
  with `maxEdges` couplers. The reference degree of that model is
  `2 * maxEdges / maxNodes`.
- Both corners hold at every read count from 32 to 256, at 64 betas, and on
  every coefficient layout that the kernel runs.
- The SA and Gibbs binaries advertise `maxDegree` 62 (`sampler::MSA_SPARSE_MAX_DEG`).
  The MSA binaries (`quip-metal-msa` and `quip-metal-msa-descent`) and
  `quip-metal-torus` advertise `maxDegree` 0 (unlimited degree).
- `quip-metal-otsuka` advertises `maxDegree` 128. Its plain jobs run on SA.
  The SA one-sweep limit refuses some models with the SA `maxEdges` and a
  mean degree between 62 and 128. For that reason, the Otsuka `maxEdges` is
  the coupler count of the largest regular degree-128 model that the session
  admits. Its `maxNodes` is the largest node count that the session admits
  for a model with that many couplers.
- `--max-nodes N` lowers `maxNodes`. A value of 0 or past the limit is a
  configuration error (exit code 64), and the binary opens nothing.

On the calibration host, an Apple M4 Max with a 40-core GPU and 128 GB of
memory, the limits are:

| Binary | `maxNodes` | `maxEdges` | Reference degree | `maxDegree` |
|---|---:|---:|---:|---:|
| `quip-metal-sa` | 41,647 | 998,991 | 48.0 | 62 |
| `quip-metal-gibbs` | 5,684,919 | 1,398,628 | 0.49 | 62 |
| `quip-metal-msa` | 11,322,463 | 11,992,753 | 2.12 | 0 |
| `quip-metal-otsuka` | 60,743 | 952,896 | 31.4 | 128 |
| `quip-metal-torus` | 24,455,283 | 1,717,983,735 | 140.5 | 0 |

For SA and Gibbs, the session admits every model inside `maxNodes`, `maxEdges`,
and `maxDegree` 62. Refusing nodes past degree 62 removes two kinds of refusal
from inside the box:

- On SA and Gibbs, a dense-matrix sweep hits the 400 ms per-chunk limit at
  1,414 nodes on SA and 1,673 nodes on Gibbs.
- The SA CSR one-sweep estimate refuses high mean degrees well below the
  dense size: it refuses 7,025 nodes at a mean degree of 284.

For MSA, sparse CSR supports arbitrary degree, and automatic routing selects
between sparse CSR and dense-matrix storage by calibrated density, memory
footprint, and the 400 ms per-chunk limit (`MSA_DENSE_MIN_NODES = 32`,
`MSA_DENSE_MAX_NODES = 46,340`). The memory model can still refuse a job at a
corner while the multi-spin slot pools hold memory. That refusal is a
non-fatal `Capacity` reject with one refund.

The complete models that set `maxEdges` on SA and Gibbs pass degree 62. On SA
and Gibbs they run through the library API (`sample_ising`), not through a
session.

Current Apple M4 Max (40-core GPU, 128 GB unified memory) capacity probe
figures for `quip-metal-msa` at 1,024 reads
(`quip-metal-msa --probe-capacity --json`, 54.98 GB usable planning memory):

| Connectivity | Binary | `int8` | `int32` | `float32` | Tier |
|---|---:|---:|---:|---:|---|
| Regular degree 20 | 4,920,704 | 4,922,529 | 4,016,280 | 4,016,320 | `spill` |
| Regular degree 60 | 4,250,806 | 4,252,384 | 2,715,073 | 2,715,102 | `spill` |
| Complete (`K_N`) | 46,340 | 36,880 | 18,487 | 18,487 | `dense` |

The SA and Gibbs advertised node limits come from the same capacity model on
this host (41,647 nodes on SA and 5,684,919 nodes on Gibbs). The large sparse
node figures extrapolate from the degree-4 points of the sweep-time tables. No
measurement exists at 5,684,919 or 11,322,463 nodes.

The sweep-time tables come from that one GPU
(`docs/perf/2026-11-metal-capacity.md`). On another chip, the limits scale
only with the GPU core count. The scaling is conservative for a GPU with
fewer cores, but not for a GPU whose cores are slower. The planner plans
each chunk against 500 ms (`TARGET_DISPATCH_MS`), and the one-sweep limit
keeps a measured chunk below 400 ms. The `TARGET_DISPATCH_MS` comment in
`src/sampler.rs` records the macOS GPU watchdog and that MLX measured watchdog
kills at about 1.2 s per operation with a display attached.

## Engine selection

All binaries accept `enable_ane` and `enable_metal` in `backend_toml`. Both default to `true`.
Only MSA can run on the ANE. See [engine selection](docs/combined-engines.md) for modes, limits, and invalid settings.

## Probe cascade (`quip-metal-msa`)

Metal MSA streams always use the resident runner. Jobs stay in GPU slots
between probe checkpoints, and kept jobs continue to the full sweep budget.
Four workers prepare jobs before admission. The sampler saves controller
state between streams for the process lifetime.

No configuration turns the cascade off. A leftover `cascade` key logs the
unknown-field warning. Jobs that are not unit models (couplings and fields
other than −1, 0, and 1) run once at full budget through the batch path after
live slots drain. The batch path runs them on the weighted MSA kernel.
Other kernels and the Apple Neural Engine use separate paths.

| key | default | purpose |
|-----|---------|---------|
| `cascade_stages` | `[32, 256]` | sweep budget of each probe anneal |
| `cascade_keep` | `2000` | probe-to-full denominator |
| `cascade_keep_min` | `1000` | floor for the probe-to-full keep |
| `cascade_keep_max` | `30000` | ceiling for the probe-to-full keep |
| `cascade_audit` | `200` | audit lane denominator |
| `cascade_yield_per_million` | none | expected nonces per million below target |
| `cascade_screen` | `true` | screen chain-gated lease salts eight models to a word |
| `cascade_prefilter` | `true` | reject chain lease salts on the frustration score (stage F) before the screen |
| `cascade_open_gates` | `false` | keep every job at every checkpoint, for gate measurement only |

These keys enter through `backend_toml`.
The target energy comes from the session target, not from a key.
See [probe cascade](docs/cascade.md) for slots, schedules, controller lifetime,
key validation, and model checks.

## Multi-spin kernel (`quip-metal-msa`)

`kernels/msa.metal` is a Metal port of the multi-spin coded simulated
annealing in `quip-solver-cuda`'s `quip-cuda-msa` and `quip-solver-cpu`'s
`quip-cpu-msa` (Isakov, Zintchenko, Rønnow, Troyer, *Optimised simulated
annealing for Ising spin glasses*, Comput. Phys. Commun. 192, 2015). 32
replicas share one 32-bit word per spin. Bit-sliced counts give the cost of
a flip in every replica. Each replica then draws its own Metropolis test.
Bit-sliced Bernoulli masks compare fresh random planes with the cutoffs
exp(-2 beta) and exp(-4 beta), one plane per cutoff bit. The kernel drives
spins one color class at a time, using the Advantage2 four-coloring by
default and falling back to the greedy coloring the Gibbs kernel uses when
the graph is not Advantage2. Set `QUIP_METAL_MSA_FOUR_COLOR` to `0`, `false`,
or `off` (case-insensitive) to force the greedy coloring. One threadgroup
anneals one 32-replica word of one problem in
threadgroup memory. A 128-read job dispatches four threadgroups per problem.

A multi-spin job on any storage tier (CSR threadgroup, CSR spill, or
dense-matrix) serves up to 1,024 reads (`sampler::MSA_JOB_MAX_READS`),
matching the 16 logical 64-lane words of the CUDA miner
(`MSA_SESSION_MAX_WORDS`). At 1,024 reads, a CSR job runs 32 threadgroups of
32-bit words per problem, and a dense-matrix job uses cooperative 256-thread
dispatch across 1 to 4 passes per problem. SA and Gibbs jobs support at most
256 reads. Jobs past their tier's read cap or memory budget receive a
`Capacity` reject with no reads. The multi-spin adapt envelope stays at 64
reads, and the advertised limits hold from 32 to 256 reads.

The CUDA kernel packs 64 replicas per `u64` in 99 KB of shared memory. Apple
GPUs cap threadgroup memory at 32 KB per threadgroup, which one 64-bit word
per spin exceeds for Advantage2's 4577 spins, so this port uses 32-bit
words. See `docs/metal-msa-design.md` for the
full comparison.

Unit models, with couplings and fields in `{-1, 0, 1}`, run on the unit MSA
kernel. It computes on-device energies, and the host rescores 1 job in 1,000
with `energy_milli` to check them. Other models whose coefficients are whole
milli values run on the weighted MSA kernel, and the host scores every read.
The weighted kernel holds coefficients in units of their greatest common
divisor and a local field of at most 268,435,000 of those units. When every
coupling fits in `int8` units, spilled and dense-row models store their
couplings as `int8`. Binary CSR models with degree up to 62 run on the fast
bit-sliced unit kernel (`msa`), and binary models with degree from 63 up to
16,777,214 run on the 25-plane `MsaUnitWide` kernel (`msa_unit_wide`), both
spilling past 6,016 nodes. Weighted integer (`Int8Scaled`, `Int32`) and
`Float32` CSR models share `WeightedLayout` with 4-entry row tiles
(`MSA_WEIGHTED_TILE = 4`) and have no CSR degree cap. Automatic routing
selects dense-matrix storage for graphs of 32 to 46,340 nodes when density
meets the calibrated full-load crossover (0.38 binary, 0.80 `Int8`/`Int8Scaled`,
0.82 `Float32`, 0.85 `Int32`), when dense storage uses fewer per-instance
bytes at density at least 0.05, or when sparse exceeds the 400 ms per-chunk
sweep limit. If dense sweep admission fails under automatic routing, MSA
retries eligible sparse tiers before refusing the model as over capacity.

On sparse CSR storage, the weighted kernel selects its acceptance arithmetic
from the largest local field. It uses float acceptance when twice the largest field, in coefficient
steps, is below 2^24, so every flip cost is exact in `float`. Otherwise it
uses integer acceptance. Each replica hashes its word seed, rung, sweep,
spin, and replica index into one 32-bit value `h` for each spin update. The
replica's draws do not depend on the thread layout. Both rules accept
a flip of negative cost.

- Float acceptance keeps the integer coefficients. It accepts a positive
  cost `de` when the 23-bit uniform from `h` is below `exp(-beta * de)`, and
  a flat move when that uniform is below 0.9375.
- Integer acceptance uses `k = h >> 16` to select the threshold `table[k]`
  from a fixed 65,536-entry `-ln(u)` table in 32.32 fixed point. It accepts
  a positive cost when `de <= cut && de * beta_fixed < table[k]`, with
  `beta_fixed` and `cut` stored for each rung. It accepts a flat move when
  `k < 61,440`. The ladder has no rung cap.

The weighted dense-matrix kernel matches sparse lane selection. It runs float
acceptance (`msa_matrix_i8_f32`, `msa_matrix_int_f32`) when twice the largest
local field fits in `float`, and integer acceptance with a per-rung `kt`
threshold table (`msa_matrix_i8`, `msa_matrix_int`) otherwise. Dense sweeps
leave one node out on every sweep except the last.

The direct Float32 path stores real coefficients and stays separate.

The 2026-09-15 runs used Apple M4 Max with 40 GPU cores and
`tests/fixtures/advantage2-system1.edges`, the Advantage2 System 1 working
graph. The fixture has 4577 nodes, 41515 edges, and eight greedy classes.
At one threadgroup per core, 40 jobs, 128 reads, and 16384 sweeps, the
multi-spin kernel reached 7.27 jobs/s. The `quip-metal-sa` reference
reached 1.02 jobs/s at 2048 sweeps and 256 reads. Those runs used
safety 0.2. The current 64-read envelope uses safety 0.4.
The multi-spin adapt envelope is 4096 to 14336 sweeps at 64
reads, set by the 2026-09-18 testnet studies in `docs/perf/`. On 60
regenerated qblocks, 64 reads at 14336 sweeps gives 1.67 times the valid
proofs per second of 128 reads at 16384 sweeps. The chance per job is flat
from 14336 to 16384 sweeps.
Three rounds at 7392 sweeps covered 1, 2, 5, 10, and 40 jobs.
Their largest `max_chunk_ms` was 261. The sweep-range runs peaked at 258 ms.
Commit `44a4126` removed `tests/msa_bench.rs`, the benchmark that made these
runs. Its module comment holds the commands to repeat each run, at
the last revision that holds the file:
[`tests/msa_bench.rs` at `802af94`](https://gitlab.com/quip.network/quip-solver-metal/-/blob/802af944573e43b1f20ada2ec454cd0f6f3bc374/tests/msa_bench.rs).
Print it with `git show 802af94:tests/msa_bench.rs`.

## Tests

```sh
cargo test -- --test-threads=1                       # the default run, as CI runs it (dev profile)
cargo test --features long-tests -- --test-threads=1 # adds the tests that take more than ten seconds
```

To run the CI deadline check, run the tests with the deadline variables:

```sh
RUSTC_BOOTSTRAP=1 \
RUST_TEST_TIME_UNIT=10000,30000 \
RUST_TEST_TIME_INTEGRATION=10000,30000 \
RUST_TEST_TIME_DOCTEST=10000,30000 \
cargo test -- --test-threads=1 -Z unstable-options --ensure-time
```

Conformance and handshake tests use the scripted driver from
`quip-solver-conformance`. They check energies against
`conformance/golden_vectors.json`. These tests need a Mac with a Metal device.
CI uses a macOS runner and fails any test that takes more than 30 seconds.
The default run skips tests that take more than ten seconds in a dev build.
Run those tests with `--features long-tests` before a release.

The hardware tests that need minutes of device time, a quiet GPU, or input
files carry a plain `#[ignore]`, and `long-tests` does not run them.

The measurement, calibration, and profiling drivers report a rate, a digest,
or a trace instead of checking a property. A plain `cargo test` does not
compile them. The `measurements` feature compiles them, and each one stays
ignored, so select it by name:

```sh
cargo test --release --features measurements --test pm1_rates -- --ignored --nocapture
```

Each driver's comment carries its command and its environment variables.
`tests/capacity_bench_grid.sh` builds `capacity_run` with the feature.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
