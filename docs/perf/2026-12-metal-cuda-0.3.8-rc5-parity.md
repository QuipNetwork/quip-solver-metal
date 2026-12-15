# Metal parity with Nvidia `v0.3.8-rc5` and qblocks archive evaluation, 2026-12-14

This branch brings `quip-solver-metal` to feature parity with `quip-solver-cuda` `v0.3.8-rc5` (`c091755`) and evaluates both `quip-metal-msa` and `quip-metal-torus` across all 35,171 regenerable qblocks in the Proton Drive archives (70,342 verified solves).

Measured outcomes on Apple M4 Max:

- **Workstream 1 (sparse multi-spin annealing, MSA).** Reverting lockstep ballot loops kept per-thread exit loops after lockstep slowed unit MSA by 2.70% (1-bit) and 6.94% (2-bit). New 25-plane binary sparse pipelines lift the binary degree cap to 16,777,214. Unified weighted and `Float32` sparse kernels deliver 1.28x to 2.08x speedups at degree 20 and 2.58x to 4.39x speedups at degree 60.
- **Workstream 2 (dense MSA and routing).** Cooperative 256-thread dense MSA scales to 1,024 reads with per-rung `kt` threshold tables, `F32` weighted lanes, and `max_chunk_us` at or below 90.0 ms (89,972 µs peak) in the dedicated `K_1000` and `K_2000` watchdog test (`dense_msa_watchdog_max_chunk_under_400ms_at_large_reads`). Because `quip-metal-bench` JSONLs record total launch time and command-buffer count rather than per-buffer maxima, the 400 ms per-buffer assertion covers the dedicated GPU watchdog tests alone. Calibrated density and footprint routing replaces the fixed degree-62 cliff (`MSA_DENSE_MIN_NODES = 32`, `MSA_DENSE_MAX_NODES = 46,340`, full-load crossovers 0.38 binary and 0.80 to 0.85 weighted) and raises the degree-60 `int8` capacity probe to 4,252,384 spill nodes. Automatic routing falls back symmetrically between sparse and dense tiers when sweep admission fails.
- **Workstream 3 (`quip-metal-torus`).** The Metal port matches Nvidia IEEE-754 arithmetic (`precise: true`) and enforces an 8,128-node threadgroup cap with `O(n + m)` space edge coloring. Admission caps single-sweep work (`MAX_SINGLE_SWEEP_WORK`) and chunks bisector scoring across command buffers. Dedicated GPU watchdog tests stay below the 400 ms macOS watchdog ceiling on Advantage2 (`long_sweep_chunks_stay_under_watchdog_ceiling`, 191.14 ms peak) and 4,577-node star graphs (133.45 ms shared, 162.27 ms global).
- **Workstream 4 (Proton Drive qblocks).** Across all 35,171 active qblocks, `quip-metal-msa` (64 reads, 4,096 sweeps) achieves 4.15x higher throughput than `quip-metal-torus` (58.47 against 14.09 qblocks/s) and wins more often on all five random ±1 splits (which share three distinct binary topology hashes: `6eae38a9`, `e66d3dfa`, `cbec1eb4`). On the `aglais-120` twisted-ice-dimer checkpoint, `quip-metal-torus` (64 reads, 2,000 sweeps) achieves a 1.80x higher winner-beat rate on `909cfee7` (9.93% against 5.51%) and cuts median gap to winner by 10,100 milli on `2d130ce6`.

## Setup and commits

### Hardware and toolchain

- **Device.** Apple M4 Max with 40 GPU cores, 128 GiB unified memory, and Metal 4 support.
- **Operating system.** macOS 26.7.1 (`25G241`).
- **Compiler.** `rustc 1.98.1 (48a229cea 2026-09-01)`, release builds (`--release`).
- **Baseline commit.** `42e2163` (`main` before this branch).
- **Nvidia reference.** `quip-solver-cuda` `v0.3.8-rc5` (`c091755`).
- **Branch.** `feat/cuda-0.3.8-rc5-parity` at `def2d3b` (20 commits ahead of `42e2163`).

### Branch commits

| Workstream | Commit | Summary |
| --- | --- | --- |
| 1.1 | `d981ddf` | Tested SIMD lockstep Bernoulli and Metropolis loops in unit MSA |
| 1.1 | `15ea232` | Reverted lockstep loops after M4 Max regression measurement |
| 1.2 | `84e654c` | Added 25-plane arbitrary-degree binary sparse MSA pipelines |
| 1.3 | `f2f2bb5` | Unified weighted and `Float32` sparse MSA kernels and lifted degree cap |
| 1.3 | `0c1fb42` | Fixed cross-word draw reuse and layout buffer capacity accounting |
| 2.1 | `512bca0` | Added cooperative 256-thread 1,024-read dense MSA, `kt` table, and `F32` lane |
| 2.1 | `2f2183e` | Tightened dense admission, RNG keying, and 1,024-read coverage |
| 2.1 | `be070b1` | Tightened 4-spin striped independence and `kt` table parity tests |
| 2.2 | `e3474c4` | Replaced degree-62 cliff with calibrated density and footprint routing |
| 2.2 | `84f643c` | Aligned weighted crossovers and probed `Int8Scaled` with dense retry and sparse batch cap |
| 2.2 | `b5b65f1` | Guarded dense retry before pair scan and fixed precision fixtures |
| 3.1 | `c36fb2a` | Added Metal torus solver kernels and `TorusSampler` |
| 3.1 | `6c4861d` | Hardened validation, admission, linear coloring, and watchdog chunking |
| 3.1 | `e44d43f` | Accounted for global trial padding and restored duplicate-edge parity |
| 3.2 | `4515e8f` | Added `quip-metal-torus` binary, CI packaging, and bench support |
| 3.2 | `8666da3` | Fixed `README` width and bench docs and added command-line and bench rejection tests |
| 3.2 | `36de0de` | Matched `QUIP_TORUS_WIDTH` docs to validation and path caps |
| 4.1 | `595e1a3` | Added resumable Proton Drive qblocks replay driver |
| 4.1 | `41b8078` | Fixed resume recovery, `aglais-120` exclusion, and config validation |
| 4.1 | `def2d3b` | Scoped output path validation to archive inputs |

### Repeatable commands

Run all benchmarks from the repository root with release binaries built via `cargo build --release --bins`. Baseline comparisons run at `42e2163` (`main`), and post-change comparisons run at `3d8cbbb` (branch head) or the listed task commits.

Synthetic `.qmodel` fixtures use the version 1 little-endian `QMDL` format (`src/model_file.rs`): 4-byte magic `"QMDL"`, `u32` version `1`, `u32` flags (`0` for sparse edge list, `1` for dense upper triangle), `u64` node count `n`, `u64` coupler count `m`, `f64` offset, `n` `f64` fields, and `m` normalized undirected edges (`u < v < n`) with `u32 u`, `u32 v`, and `f64 j` per edge (sparse) or `m` `f64` couplings (dense). Task 2.1 and Task 2.2 share the deterministic `K_256` fixture files (`"$FIXTURES/crossover/k256_${prec}.qmodel"`). Generate the fixtures under `"$FIXTURES"` before running model-based benchmarks:

- **Task 2.1 (`"$FIXTURES/crossover/k256_${prec}.qmodel"`, dense upper triangle):** shares the deterministic `K_256` fixture files generated for Task 2.2 (256 nodes, 32,640 pairs `0 <= u < v < 256`, `offset = 0.0`, seeded with `random.Random(20261214 + 256 * 17 + prec_index)`).
- **Task 2.2 (`"$FIXTURES/crossover/k${n}_${prec}.qmodel"`, dense upper triangle):** `K_16`, `K_20`, `K_32`, `K_48`, `K_64`, `K_128`, and `K_256`, `offset = 0.0`, seeded deterministically in `run_calibration.py` with Python `rng = random.Random(20261214 + n * 17 + prec_index)` where `prec_index` is `0..3` for `["binary", "int8", "int32", "float"]`, drawing `n` values of `h` first and then `n * (n - 1) // 2` values of `j`. `binary` sets `h = [0.0] * n` and alternates `j` between `+1.0` (even coupler index `k % 2 == 0`) and `-1.0` (odd index). `int8` draws `float(rng.randint(-127, 127))` for `h` and `float(rng.choice([-1, 1]) * rng.randint(1, 127))` for `j`. `int32` draws `float(rng.randint(-1000, 1000))` for `h` and `float(rng.choice([-1, 1]) * rng.randint(1, 1000))` for `j`. `float` draws `rng.gauss(0.0, 1.0)` for `h` and `rng.choice([-1.0, 1.0]) * abs(rng.gauss(0.0, 1.0))` for `j`.
- **Task 3.2 (`"$FIXTURES/torus16x16.qmodel"` and `"$FIXTURES/k80.qmodel"`):** both files set `h = 0.0` for every node and `offset = 0.0`, and they share one Python `rng = random.Random(42)` stream. The generator emits `torus16x16.qmodel` first (256 nodes on a `16 x 16` periodic 2D grid, 512 sparse edges with `flags = 0` and normalized `u < v`, in `(u, right)` then `(u, down)` order for `y = 0..15` and `x = 0..15`, drawing 512 `rng.choice([-1.0, 1.0])` values). It then continues the same `rng` stream without reseeding to emit `k80.qmodel` (80 nodes and all 3,160 dense pairs with `flags = 1` in canonical `(i, k)` order for `0 <= i < k < 80`, drawing 3,160 `rng.choice([-1.0, 1.0])` values).

```sh
OUT="bench-out"
FIXTURES="fixtures"
DST="/path/to/qblocks-archives"

# Task 1.1: unit MSA and screen throughput (run at 42e2163, d981ddf 1-bit simd_any, temporary 2-bit simd_any, and 15ea232)
./target/release/quip-metal-bench run \
  --kernel msa --nodes 4577 --degree 20 --reads 64 --sweeps 4096 \
  --sweeps-per-beta 1 --repeats 5 --warmup 1 --out "$OUT/t1.1-unit"
cargo test --release --features measurements --lib screen_bench -- --ignored --nocapture

# Task 1.3: unified weighted and Float32 sparse MSA (run at 42e2163, temporary MSA_WEIGHTED_TILE=8, and f2f2bb5/0c1fb42 MSA_WEIGHTED_TILE=4)
for prec in int8 int32 float
do
  ./target/release/quip-metal-bench run \
    --kernel msa --precision "$prec" --nodes 4577 --degree 20 --reads 64 \
    --sweeps 1024 --sweeps-per-beta 4 --repeats 5 --warmup 1 --out "$OUT/t1.3-d20-$prec"
  ./target/release/quip-metal-bench run \
    --kernel msa --precision "$prec" --nodes 5000 --degree 60 --reads 64 \
    --sweeps 1024 --sweeps-per-beta 4 --repeats 5 --warmup 1 --out "$OUT/t1.3-d60-$prec"
done

# Task 2.1: cooperative dense MSA (circulant K_256, K_1000, and true complete .qmodel)
for prec in binary int8 int32 float
do
  ./target/release/quip-metal-bench run \
    --kernel msa --msa-path dense --precision "$prec" --nodes 256 --degree 254 \
    --reads 128 --nonces 80 --sweeps 1024 --sweeps-per-beta 4 --repeats 5 --warmup 1 \
    --out "$OUT/t2.1-k256-r128-$prec"
  ./target/release/quip-metal-bench run \
    --kernel msa --msa-path dense --precision "$prec" --nodes 256 --degree 254 \
    --reads 1024 --nonces 1 --sweeps 1024 --sweeps-per-beta 4 --repeats 5 --warmup 1 \
    --out "$OUT/t2.1-k256-r1024-$prec"
  for reads in 128 1024
  do
    ./target/release/quip-metal-bench run \
      --kernel msa --msa-path dense --precision "$prec" --nodes 1000 --degree 998 \
      --reads "$reads" --nonces 1 --sweeps 1024 --sweeps-per-beta 4 --repeats 5 --warmup 1 \
      --out "$OUT/t2.1-k1000-r${reads}-$prec"
    ./target/release/quip-metal-bench run \
      --kernel msa --msa-path dense --model "$FIXTURES/crossover/k256_${prec}.qmodel" \
      --reads "$reads" --nonces 1 --sweeps 1024 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
      --out "$OUT/t2.1-complete-k256-r${reads}-$prec"
  done
done

# Task 2.2: small complete graphs (K_16..K_256), N = 4,000 sweep, N = 2,000 contrast,
# full-load regression, and capacity probe (run at 3d8cbbb vs 42e2163)
for n in 16 20 32 48 64 128 256
do
  for reads in 64 128
  do
    for prec in binary int8 int32 float
    do
      for path in sparse dense
      do
        ./target/release/quip-metal-bench run \
          --kernel msa --msa-path "$path" --model "$FIXTURES/crossover/k${n}_${prec}.qmodel" \
          --reads "$reads" --nonces 1 --sweeps 256 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
          --out "$OUT/t2.2-k${n}-r${reads}-$prec-$path"
      done
    done
  done
done

for prec in binary int8 int32 float
do
  for deg in 20 60 64 128 256 512 1024 1900 2048
  do
    if [ "$deg" -le 256 ]
    then
      sparse_sweeps=128
    elif [ "$deg" -eq 512 ]
    then
      sparse_sweeps=64
    else
      sparse_sweeps=32
    fi
    ./target/release/quip-metal-bench run \
      --kernel msa --msa-path sparse --precision "$prec" --nodes 4000 --degree "$deg" \
      --reads 128 --nonces 1 --sweeps "$sparse_sweeps" --sweeps-per-beta 4 --repeats 3 --warmup 1 \
      --out "$OUT/t2.2-n4000-d${deg}-$prec-sparse"
    ./target/release/quip-metal-bench run \
      --kernel msa --msa-path dense --precision "$prec" --nodes 4000 --degree "$deg" \
      --reads 128 --nonces 1 --sweeps 32 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
      --out "$OUT/t2.2-n4000-d${deg}-$prec-dense"
  done
done
for prec in int8 int32 float
do
  ./target/release/quip-metal-bench run \
    --kernel msa --msa-path sparse --precision "$prec" --nodes 4000 --degree 1930 \
    --reads 128 --nonces 1 --sweeps 16 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
    --out "$OUT/t2.2-n4000-d1930-$prec-sparse"
  ./target/release/quip-metal-bench run \
    --kernel msa --msa-path dense --precision "$prec" --nodes 4000 --degree 1930 \
    --reads 128 --nonces 1 --sweeps 128 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
    --out "$OUT/t2.2-n4000-d1930-$prec-dense"
done

for prec in int8 int32 float
do
  for deg in 800 1000 1200 1400
  do
    for path in sparse dense
    do
      ./target/release/quip-metal-bench run \
        --kernel msa --msa-path "$path" --precision "$prec" --nodes 2000 --degree "$deg" \
        --reads 128 --nonces 1 --sweeps 128 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
        --out "$OUT/t2.2-n2000-d${deg}-$prec-$path"
    done
  done
done

./target/release/quip-metal-bench run \
  --kernel msa --precision binary --nodes 4577 --degree 20 --reads 64 \
  --sweeps 4096 --sweeps-per-beta 1 --nonces 80 --repeats 5 --warmup 1 \
  --out "$OUT/t2.2-full-n4577-binary"
for prec in int8 int32 float
do
  ./target/release/quip-metal-bench run \
    --kernel msa --precision "$prec" --nodes 4577 --degree 20 --reads 64 \
    --sweeps 1024 --sweeps-per-beta 4 --nonces 80 --repeats 3 --warmup 1 \
    --out "$OUT/t2.2-full-n4577-$prec"
done
for prec in int8 int32
do
  ./target/release/quip-metal-bench run \
    --kernel msa --precision "$prec" --nodes 4560 --degree 18 --reads 64 \
    --sweeps 1024 --sweeps-per-beta 4 --nonces 80 --repeats 3 --warmup 1 \
    --out "$OUT/t2.2-full-n4560-$prec"
done
./target/release/quip-metal-msa --probe-capacity --json

# Task 2.2 (final fix wave): matched full-load sparse vs dense crossover check
for deg in 512 600 1024 1500 1600 1900
do
  ./target/release/quip-metal-bench run \
    --kernel msa --msa-path sparse --precision binary --nodes 4000 --degree "$deg" \
    --reads 128 --nonces 80 --sweeps 4 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
    --out "$OUT/t2.2-fl-n4000-d${deg}-binary-sparse"
done
./target/release/quip-metal-bench run \
  --kernel msa --msa-path dense --precision binary --nodes 4000 --degree 1024 \
  --reads 128 --nonces 80 --sweeps 4 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
  --out "$OUT/t2.2-fl-n4000-d1024-binary-dense-n80"
for prec in int8 int32 float
do
  for deg in 1024 1500 1900
  do
    ./target/release/quip-metal-bench run \
      --kernel msa --msa-path sparse --precision "$prec" --nodes 4000 --degree "$deg" \
      --reads 128 --nonces 80 --sweeps 4 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
      --out "$OUT/t2.2-fl-n4000-d${deg}-$prec-sparse"
  done
  ./target/release/quip-metal-bench run \
    --kernel msa --msa-path dense --precision "$prec" --nodes 4000 --degree 1024 \
    --reads 128 --nonces 8 --sweeps 4 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
    --out "$OUT/t2.2-fl-n4000-d1024-$prec-dense-n8"
  ./target/release/quip-metal-bench run \
    --kernel msa --msa-path sparse --precision "$prec" --nodes 2000 --degree 1400 \
    --reads 128 --nonces 80 --sweeps 4 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
    --out "$OUT/t2.2-fl-n2000-d1400-$prec-sparse"
  ./target/release/quip-metal-bench run \
    --kernel msa --msa-path dense --precision "$prec" --nodes 2000 --degree 1400 \
    --reads 128 --nonces 8 --sweeps 4 --sweeps-per-beta 4 --repeats 3 --warmup 1 \
    --out "$OUT/t2.2-fl-n2000-d1400-$prec-dense-n8"
done

# Task 3.2: synthetic torus benchmarks
./target/release/quip-metal-bench run \
  --kernel torus --model "$FIXTURES/torus16x16.qmodel" --reads 64 --sweeps 2000 \
  --nonces 1 --repeats 5 --warmup 1 --out "$OUT/t3.2-torus16x16"
./target/release/quip-metal-bench run \
  --kernel torus --model "$FIXTURES/k80.qmodel" --reads 64 --sweeps 2000 \
  --nonces 1 --repeats 5 --warmup 1 --out "$OUT/t3.2-k80"
./target/release/quip-metal-bench run \
  --kernel torus --nodes 4577 --degree 20 --reads 64 --sweeps 2000 \
  --nonces 1 --repeats 5 --warmup 1 --out "$OUT/t3.2-n4577-d20"

# Task 4.1 — Proton Drive qblocks full replay (MSA and Torus)
# Verify archive checksums (MANIFEST.json and SHA256SUMS) under "$DST" before running replay.
QUIP_QBLOCKS_ROOT="$DST" QUIP_QBLOCKS_OUT="$DST/results/msa-full.jsonl" \
  QUIP_QBLOCKS_SOLVERS=msa \
  cargo test --release --features measurements --test qblocks_replay \
  qblocks_database_replay -- --ignored --nocapture
QUIP_QBLOCKS_ROOT="$DST" QUIP_QBLOCKS_OUT="$DST/results/torus-eval.jsonl" \
  QUIP_QBLOCKS_SOLVERS=torus \
  cargo test --release --features measurements --test qblocks_replay \
  qblocks_database_replay -- --ignored --nocapture
QUIP_QBLOCKS_ROOT="$DST" QUIP_QBLOCKS_OUT="$DST/results/msa-aglais119-14336.jsonl" \
  QUIP_QBLOCKS_SOLVERS=msa QUIP_QBLOCKS_SPLITS=aglais-119_1015-1104_n4577_e41514 \
  QUIP_QBLOCKS_MSA_SWEEPS=14336 QUIP_QBLOCKS_SAMPLE_N=500 \
  cargo test --release --features measurements --test qblocks_replay \
  qblocks_database_replay -- --ignored --nocapture
```

## Workstream 1 — sparse multi-spin annealing

### Task 1.1 — lockstep unit kernel regression and revert

CUDA `v0.3.8-rc5` runs unit Bernoulli bit walks in warp lockstep. On Apple M4 Max, adding `simd_any(open != 0u)` to both `bernoulli_lanes` and `metropolis_lanes` in `kernels/msa.metal` (`d981ddf`, 1-bit `simd_any`) and testing a temporary 2-bit `simd_any` build variant slowed both unit MSA and `msa_screen`. Settled threads drew and discarded extra random words while sibling lanes stayed open. Commit `15ea232` reverted `d981ddf` and kept per-thread exit loops.

Unit MSA ran at 4,577 nodes, degree 20, 64 reads, 4,096 sweeps, 1 sweep per rung, 80 concurrent models, and 5 measured repeats after 1 warmup on pipeline `msa`:

| Variant | GPU ms/sweep | Delta vs baseline | GPU ms | Wall ms | Lowest energy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (kept via `15ea232`) | 0.333297 | 0.00% | 1,365.183 | 1,375.188 | –10,410 |
| 1-bit `simd_any` (`d981ddf`) | 0.342311 | +2.70% | 1,402.105 | 1,413.183 | –10,418 |
| 2-bit `simd_any` (temporary variant) | 0.356412 | +6.94% | 1,459.862 | 1,476.038 | –10,414 |

`msa_screen` ran `screen::tests::screen_bench` with 160 words for 5 seconds:

| Variant | 16-sw ms/dispatch | 16-sw wall salts/s | 16-sw GPU salts/s | 16-sw GPU delta | 128-sw ms/dispatch | 128-sw wall salts/s | 128-sw GPU salts/s | 128-sw GPU delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (kept) | 5.17 | 239,047 | 247,465 | 0.00% | 39.16 | 32,498 | 32,689 | 0.00% |
| 1-bit `simd_any` | 5.38 | 230,366 | 238,118 | –3.78% | 40.56 | 31,389 | 31,555 | –3.47% |
| 2-bit `simd_any` | 5.59 | 222,440 | 229,129 | –7.41% | 42.00 | 30,320 | 30,478 | –6.76% |

### Task 1.2 — arbitrary-degree 25-plane binary sparse kernel

Commit `84e654c` added `MsaUnitWide` and `MsaUnitWideSpill` (`QUIP_MSA_UNIT_WIDE`) in `kernels/msa.metal`, lifting the binary compressed sparse row (CSR) degree ceiling from 62 to `MSA_UNIT_MAX_DEGREE = (1 << 24) - 2` (16,777,214).

Design summary:

- Rows with degree greater than 62 call `unit_accept_wide`, using 25 bit planes and 49 `f32` cutoff probabilities in threadgroup `wide_cut` (208 bytes). Rows with degree 62 or less keep the fast Metropolis path.
- Static threadgroup space stays inside 32,768 bytes (6,016 spin words plus 128 static bytes plus 208 `wide_cut` bytes), keeping the 6,016-node threadgroup spin cap unchanged.
- Cutoff computation uses `precise::exp` and `ldexp(-4.0f * beta, int(tid))` with no `double` arithmetic and no `simd_any` lockstep.
- Tests verified exact Boltzmann distributions on `K_65` (each seed inside 6 standard deviations, pooled count inside 4 standard deviations), identical spins between `MsaUnitWide` and `MsaUnitWideSpill` at degree 70, and independent reads at degree 80. Workstream 2 benchmarked `msa_unit_wide` at degrees 64 through 1,900 on `N = 4,000`.

### Task 1.3 — unified weighted and `Float32` sparse kernels

Commits `f2f2bb5` and `0c1fb42` unified `Float32` sparse MSA onto `WeightedLayout` and keyed random draws. `WeightedLayout` moved out of 4,096-byte `set_bytes` storage into a device buffer (lifting the color-class limit, tested on `K_1050`). The changes also removed the CSR degree-62 cap for `Int8Scaled`, `Int32`, and `Float32`, and replaced 20-entry row walks with compile-time `NL`-templated 4-entry tiles (`MSA_WEIGHTED_TILE = 4`). Restricting `packed_flips` to `sum_bits < NL` prevented single-lane SWAR overhead at degree 60. Commit `0c1fb42` added nonlinear `msa_mix32` draw mixing to remove cross-word draw reuse and accounted for the layout buffer in capacity checks.

All cells ran at 64 reads, 1,024 sweeps, 4 sweeps per rung, 80 concurrent models, and 5 repeats after 1 warmup (`N = 4,577` at degree 20 and `N = 5,000` at degree 60):

| Cell | Pipeline | Baseline (ms/sweep) | Final `TILE = 4` (ms/sweep) | Speedup | Delta | `TILE = 8` (ms/sweep) | `TILE = 8` vs `TILE = 4` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `d20-int8` | `msa_weighted_i8_f32` | 0.4927 | 0.3862 | 1.28x | –21.6% | 0.4700 | +21.7% |
| `d20-int32` | `msa_weighted_f32` | 0.4962 | 0.3829 | 1.30x | –22.8% | 0.4812 | +25.7% |
| `d20-float` | `msa_float` | 0.6397 | 0.3076 | 2.08x | –51.9% | 0.3425 | +11.4% |
| `d60-int8` | `msa_weighted_i8_dense_f32` | 5.2202 | 1.1896 | 4.39x | –77.2% | 1.3300 | +11.8% |
| `d60-int32` | `msa_weighted_dense_f32` | 5.0241 | 1.1547 | 4.35x | –77.0% | 1.2677 | +9.8% |
| `d60-float` | `msa_float` | 2.6884 | 1.0417 | 2.58x | –61.3% | 1.1100 | +6.6% |

`MSA_WEIGHTED_TILE = 4` (`f2f2bb5` and `0c1fb42`) beat the temporary `MSA_WEIGHTED_TILE = 8` compile-time variant by 6.6% to 25.7% across all six cells. After `0c1fb42` added `msa_mix32` draw mixing, spot checks measured `d20-int8` at 0.3837 ms/sweep median (down from 0.3862 ms/sweep) and `d60-float` at 1.0895 ms/sweep median (up 4.59% from 1.0417 ms/sweep, with a lowest repeat of 1.0193 ms/sweep).

## Workstream 2 — dense multi-spin annealing and calibrated routing

### Task 2.1 — cooperative 256-thread dense kernel

Commits `512bca0`, `2f2183e`, and `be070b1` replaced the 32-thread dense kernel with a cooperative 256-thread kernel (`kernels/msa_dense.metal`) that scales dense MSA to 1,024 reads (32 words). Key additions:

- Two-view spin state (`persistent_state` plus transposed `by_replica` for coalesced 256-thread column loads, staged in up to 16 KB of threadgroup memory when `replicas < 256` and `by_replica` fits).
- Per-rung `kt` threshold table on `I32` dense weighted pipelines (`msa_matrix_i8` and `msa_matrix_int`), filled cooperatively by 256 threads per rung.
- `F32` weighted dense pipelines (`msa_matrix_i8_f32` and `msa_matrix_int_f32`), selected automatically to match sparse `F32` lane routing and omit `accept_rungs`.
- Keyed draws (`dense_replica_draw`) replacing `persistent_rng`.

#### Near-complete circulant `K_256` and `K_1000`

Circulant `K_256` uses degree 254 (32,512 edges) and circulant `K_1000` uses degree 998 (499,000 edges) because synthetic circulants require even degree. Forced dense runs one model per dispatch, so `nonces = 80` reports the 80-model load total while `nonces = 1` reports single-model time. Throughput `G/s` equals `nodes * reads * nonces / (gpu_s_per_sweep * 1e9)`. All rows are medians of 5 repeats at 1,024 sweeps and 4 sweeps per rung:

| Cell | Pipeline | Nodes | Reads | Nonces | GPU ms/sweep | Wall ms | G/s | Speedup vs baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-dense-k256-binary` | `msa_matrix_bits_unit` | 256 | 128 | 80 | 27.983 | 28,790.7 | 0.094 | Baseline |
| `baseline-dense-k256-int8` | `msa_matrix_i8` | 256 | 128 | 80 | 52.110 | 53,573.7 | 0.050 | Baseline |
| `baseline-dense-k256-int32` | `msa_matrix_int` | 256 | 128 | 80 | 50.392 | 51,806.7 | 0.052 | Baseline |
| `baseline-dense-k256-float` | `msa_matrix_float` | 256 | 128 | 80 | 40.861 | 41,989.5 | 0.064 | Baseline |
| `coop-dense-k256-r128-binary` | `msa_matrix_bits_unit` | 256 | 128 | 80 | 16.865 | 17,408.2 | 0.155 | 1.66x |
| `coop-dense-k256-r128-int8` | `msa_matrix_i8_f32` | 256 | 128 | 80 | 43.049 | 44,303.8 | 0.061 | 1.21x |
| `coop-dense-k256-r128-int32` | `msa_matrix_int_f32` | 256 | 128 | 80 | 44.342 | 45,612.4 | 0.059 | 1.14x |
| `coop-dense-k256-r128-float` | `msa_matrix_float` | 256 | 128 | 80 | 41.801 | 42,952.0 | 0.063 | 0.98x |
| `coop-dense-k256-r1024-binary` | `msa_matrix_bits_unit` | 256 | 1,024 | 1 | 0.435 | 498.3 | 0.603 | New |
| `coop-dense-k256-r1024-int8` | `msa_matrix_i8_f32` | 256 | 1,024 | 1 | 1.611 | 1,704.5 | 0.163 | New |
| `coop-dense-k256-r1024-int32` | `msa_matrix_int_f32` | 256 | 1,024 | 1 | 1.620 | 1,713.8 | 0.162 | New |
| `coop-dense-k256-r1024-float` | `msa_matrix_float` | 256 | 1,024 | 1 | 1.550 | 1,640.3 | 0.169 | New |
| `coop-dense-k1000-r128-binary` | `msa_matrix_bits_unit` | 1,000 | 128 | 1 | 2.022 | 2,190.4 | 0.063 | New |
| `coop-dense-k1000-r128-int8` | `msa_matrix_i8_f32` | 1,000 | 128 | 1 | 7.705 | 8,033.9 | 0.017 | New |
| `coop-dense-k1000-r128-int32` | `msa_matrix_int_f32` | 1,000 | 128 | 1 | 7.889 | 8,219.9 | 0.016 | New |
| `coop-dense-k1000-r128-float` | `msa_matrix_float` | 1,000 | 128 | 1 | 7.412 | 7,708.8 | 0.017 | New |
| `coop-dense-k1000-r1024-binary` | `msa_matrix_bits_unit` | 1,000 | 1,024 | 1 | 5.282 | 6,246.6 | 0.194 | New |
| `coop-dense-k1000-r1024-int8` | `msa_matrix_i8_f32` | 1,000 | 1,024 | 1 | 24.537 | 25,992.5 | 0.042 | New |
| `coop-dense-k1000-r1024-int32` | `msa_matrix_int_f32` | 1,000 | 1,024 | 1 | 24.150 | 25,587.1 | 0.042 | New |
| `coop-dense-k1000-r1024-float` | `msa_matrix_float` | 1,000 | 1,024 | 1 | 22.931 | 24,317.9 | 0.045 | New |

At 128 reads on `K_256`, `coop-dense-k256-r128-float` measured 41.801 ms/sweep against 40.861 ms/sweep baseline (0.98x, a 2.3% slowdown). That small delta comes from 256-thread column-striping overhead when `replicas < 256`. At 1,024 reads, single-model `Float32` reaches 0.169 G/s on circulant `K_256` and 0.045 G/s on `K_1000` (2.61x to 3.18x GPU time and 2.85x to 3.24x wall time for 8x more reads across all four precisions).

#### True complete-graph `K_256` `.qmodel`

Measured on true complete `K_256` `.qmodel` fixtures (256 nodes, 32,640 edges, 1 model, 1,024 sweeps, 4 sweeps per rung, median of 3 repeats after 1 warmup):

| Cell | Pipeline | Reads | GPU ms/sweep | Wall ms | G/s |
| --- | --- | ---: | ---: | ---: | ---: |
| `complete-k256-r128-binary` | `msa_matrix_bits_unit` | 128 | 0.238 | 251.8 | 0.137 |
| `complete-k256-r1024-binary` | `msa_matrix_bits_unit` | 1,024 | 0.508 | 571.4 | 0.516 |
| `complete-k256-r128-int8` | `msa_matrix_i8_f32` | 128 | 0.564 | 586.6 | 0.058 |
| `complete-k256-r1024-int8` | `msa_matrix_i8_f32` | 1,024 | 1.653 | 1,747.0 | 0.159 |
| `complete-k256-r128-int32` | `msa_matrix_int_f32` | 128 | 0.572 | 595.4 | 0.057 |
| `complete-k256-r1024-int32` | `msa_matrix_int_f32` | 1,024 | 1.665 | 1,761.0 | 0.157 |
| `complete-k256-r128-float` | `msa_matrix_float` | 128 | 0.549 | 569.7 | 0.060 |
| `complete-k256-r1024-float` | `msa_matrix_float` | 1,024 | 1.588 | 1,678.3 | 0.165 |

#### Watchdog chunk timings for dense kernels

Real-GPU test `dense_msa_watchdog_max_chunk_under_400ms_at_large_reads` (`tests/msa_dense.rs`) confirmed every chunk in the dedicated `K_1000` and `K_2000` watchdog test matrix stays at or below 89,972 µs (90.0 ms). Because `quip-metal-bench` JSONLs record total launch time and command-buffer count rather than per-buffer maxima, the 400 ms per-buffer assertion covers the dedicated GPU watchdog tests alone (`dense_msa_watchdog_max_chunk_under_400ms_at_large_reads` peak 89,972 µs, `long_sweep_chunks_stay_under_watchdog_ceiling` peak 191.14 ms, and the 4,577-node star watchdog test at 133.45 ms Shared and 162.27 ms Global):

| Graph | Pipeline | 320 reads max chunk | 768 reads max chunk | 1,024 reads max chunk |
| --- | --- | ---: | ---: | ---: |
| `K_1000` | `msa_matrix_i8_f32` | 67.1 ms (4 chunks) | 81.7 ms (4 chunks) | 79.0 ms (8 chunks) |
| `K_1000` | `msa_matrix_int_f32` | 77.8 ms (4 chunks) | 82.4 ms (4 chunks) | 79.1 ms (8 chunks) |
| `K_1000` | `msa_matrix_int` (`I32` lane) | 77.4 ms (4 chunks) | 86.5 ms (4 chunks) | 90.0 ms (8 chunks) |
| `K_1000` | `msa_matrix_float` | 70.6 ms (4 chunks) | 75.6 ms (4 chunks) | 74.0 ms (8 chunks) |
| `K_2000` (split sweeps) | `msa_matrix_int_f32` | Not run | Not run | 86.3 ms (4 chunks, 2 sweeps) |

### Task 2.2 — calibrated sparse-vs-dense routing

Commits `e3474c4`, `84f643c`, and `b5b65f1`, followed by the final-review fix wave, replaced the degree-62 dense cliff with calibrated density and footprint routing in `src/capacity.rs` and `src/sampler.rs`. Automatic routing falls back symmetrically in both directions when sweep-time admission fails: sparse failures retry `Storage::Dense`, and dense color-class failures retry sparse tiers (`Threadgroup` or `Spill`). Forced dense (`DenseMode::Forced`) never falls back to sparse and enforces the same `2..=46,340` node bounds in shared admission (`admits` and `lane_footprint_in`). `METAL_MSA_LIMITS.max_degree` is now `Some(0)` (unbounded).

Self-loops contribute a spin-independent constant offset (`J_ii * s_i^2 = J_ii`) to every spin configuration. `encode_batch_storage_with_beta` strips self-loops before admission and kernel upload and restores their exact offset in `energy_milli` on readout, verified under both automatic routing and `force_dense` by `msa_self_loops_preserve_exact_energy_under_auto_and_forced_dense` in `tests/msa_dense.rs`.

#### Calibrated routing constants

| Constant or function | Calibrated value | Basis |
| --- | ---: | --- |
| `MSA_DENSE_MIN_NODES` | 32 | Smallest `K_N` where dense beats sparse on all 4 precisions (1.06x to 9.61x at `K_32`) |
| `MSA_DENSE_MAX_NODES` | 46,340 | Largest `N` with `N * N <= i32::MAX` (matches CUDA `28a1ce7`) |
| `MIN_DENSE_FOOTPRINT_DENSITY` | 0.05 | Density floor before footprint comparison alone switches MSA to dense |
| `msa_dense_speed_crossover(Binary)` | 0.38 | Matched full-load (`nonces = 80`) on `N = 4,000`: 0.938x at `d = 1,500` (0.3751), 1.386x at `d = 1,600` (0.4001), log-log crossover 0.3792 |
| `msa_dense_speed_crossover(Int8 \| Int8Scaled)` | 0.80 | Matched full-load sparse still beats serialized dense by 7.07x at `N = 4,000, d = 1,900` (0.4751) and 2.85x at `N = 2,000, d = 1,400` (0.7004) |
| `msa_dense_speed_crossover(Float32)` | 0.82 | Matched full-load sparse still beats serialized dense by 8.33x at `N = 4,000, d = 1,900` and 2.90x at `N = 2,000, d = 1,400` |
| `msa_dense_speed_crossover(Int32)` | 0.85 | Matched full-load sparse still beats serialized dense by 7.31x at `N = 4,000, d = 1,900` and 2.91x at `N = 2,000, d = 1,400` |

#### Small complete graphs `K_16` to `K_256`

Values show `sparse / dense` ms/sweep and ratio (`> 1.0x` means dense is faster), at 1 model, 256 sweeps, 4 sweeps per rung, median of 3 repeats after 1 warmup:

| Graph | Reads | Binary | Int8 | Int32 | Float32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `K_16` | 64 | `0.0431 / 0.0085 = 5.09x` | `0.0144 / 0.0204 = 0.71x` | `0.0134 / 0.0191 = 0.70x` | `0.0131 / 0.0193 = 0.68x` |
| `K_16` | 128 | `0.0409 / 0.0081 = 5.04x` | `0.0137 / 0.0186 = 0.74x` | `0.0134 / 0.0184 = 0.73x` | `0.0134 / 0.0181 = 0.74x` |
| `K_20` | 64 | `0.0599 / 0.0105 = 5.71x` | `0.0199 / 0.0258 = 0.77x` | `0.0197 / 0.0250 = 0.79x` | `0.0194 / 0.0242 = 0.80x` |
| `K_20` | 128 | `0.0578 / 0.0106 = 5.45x` | `0.0209 / 0.0242 = 0.86x` | `0.0194 / 0.0231 = 0.84x` | `0.0193 / 0.0227 = 0.85x` |
| `K_32` | 64 | `0.1645 / 0.0174 = 9.45x` | `0.0464 / 0.0416 = 1.12x` | `0.0444 / 0.0408 = 1.09x` | `0.0429 / 0.0403 = 1.06x` |
| `K_32` | 128 | `0.1652 / 0.0172 = 9.61x` | `0.0460 / 0.0386 = 1.19x` | `0.0452 / 0.0383 = 1.18x` | `0.0425 / 0.0380 = 1.12x` |
| `K_48` | 64 | `0.3597 / 0.0286 = 12.57x` | `0.0976 / 0.0638 = 1.53x` | `0.0929 / 0.0615 = 1.51x` | `0.0910 / 0.0607 = 1.50x` |
| `K_48` | 128 | `0.3587 / 0.0285 = 12.58x` | `0.0971 / 0.0616 = 1.58x` | `0.0938 / 0.0594 = 1.58x` | `0.0904 / 0.0581 = 1.56x` |
| `K_64` | 64 | `0.6564 / 0.0384 = 17.07x` | `0.1696 / 0.0844 = 2.01x` | `0.1625 / 0.0832 = 1.95x` | `0.1550 / 0.0811 = 1.91x` |
| `K_64` | 128 | `0.6546 / 0.0374 = 17.51x` | `0.1699 / 0.0809 = 2.10x` | `0.1635 / 0.0799 = 2.05x` | `0.1553 / 0.0779 = 1.99x` |
| `K_128` | 64 | `2.3049 / 0.0927 = 24.88x` | `0.7214 / 0.1793 = 4.02x` | `0.7032 / 0.1781 = 3.95x` | `0.6440 / 0.1739 = 3.70x` |
| `K_128` | 128 | `2.3055 / 0.0924 = 24.95x` | `0.7290 / 0.2085 = 3.50x` | `0.7070 / 0.2073 = 3.41x` | `0.6505 / 0.1988 = 3.27x` |
| `K_256` | 64 | `8.8487 / 0.2497 = 35.43x` | `3.2412 / 0.4513 = 7.18x` | `3.1504 / 0.4716 = 6.68x` | `3.0795 / 0.4591 = 6.71x` |
| `K_256` | 128 | `8.8328 / 0.2517 = 35.09x` | `3.2405 / 0.6004 = 5.40x` | `3.1470 / 0.6179 = 5.09x` | `3.0836 / 0.5956 = 5.18x` |

#### `N = 4,000` degree sweep and `N = 2,000` L2 contrast

At `N = 4,000` (128 reads, 1 model, 4 sweeps per rung, median of 3 repeats), sweep budgets follow the saved JSONL runs: `d = 20, 60, 64, 128, 256` ran 128 sparse sweeps and 32 dense sweeps, `d = 512` ran 64 sparse sweeps and 32 dense sweeps, and `d = 1,024` and `d = 1,900` ran 32 sparse sweeps and 32 dense sweeps. At `d = 1,930`, sparse ran 16 sweeps and dense ran 128 sweeps because the 400 ms per-chunk sparse sweep estimate caps sparse sweeps at `d = 1,930` (`d = 1,940` estimates 402.065 ms, so `d = 2,048` fails sparse preflight with `ERR` while dense runs 32 sweeps):

| Degree | Density | Binary (sparse / dense) | Int8 (sparse / dense) | Int32 (sparse / dense) | Float32 (sparse / dense) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0.0050 | `0.090 / 35.243 = 0.003x` | `0.092 / 123.281 = 0.001x` | `0.091 / 127.731 = 0.001x` | `0.077 / 120.844 = 0.001x` |
| 60 | 0.0150 | `0.390 / 35.067 = 0.011x` | `0.248 / 122.436 = 0.002x` | `0.240 / 127.191 = 0.002x` | `0.204 / 121.258 = 0.002x` |
| 64 | 0.0160 | `0.510 / 35.357 = 0.014x` | `0.275 / 124.671 = 0.002x` | `0.261 / 127.655 = 0.002x` | `0.226 / 122.149 = 0.002x` |
| 128 | 0.0320 | `2.107 / 35.419 = 0.059x` | `0.797 / 124.697 = 0.006x` | `0.775 / 127.791 = 0.006x` | `0.750 / 120.434 = 0.006x` |
| 256 | 0.0640 | `5.415 / 34.829 = 0.155x` | `3.538 / 124.615 = 0.028x` | `3.392 / 127.391 = 0.027x` | `3.168 / 120.874 = 0.026x` |
| 512 | 0.1280 | `30.395 / 34.623 = 0.878x` | `10.596 / 123.891 = 0.086x` | `10.230 / 126.760 = 0.081x` | `9.888 / 120.730 = 0.082x` |
| 1,024 | 0.2561 | `130.417 / 34.668 = 3.762x` | `45.321 / 123.254 = 0.368x` | `43.805 / 127.080 = 0.345x` | `42.426 / 120.292 = 0.353x` |
| 1,900 | 0.4751 | `355.661 / 34.936 = 10.180x` | `103.453 / 123.637 = 0.837x` | `99.969 / 128.811 = 0.776x` | `96.986 / 120.668 = 0.804x` |
| 1,930 | 0.4826 | Not run | `101.039 / 116.865 = 0.865x` | `97.733 / 119.737 = 0.816x` | `95.199 / 114.165 = 0.834x` |
| 2,048 | 0.5121 | `ERR / 35.150` | `ERR / 123.812` | `ERR / 127.616` | `ERR / 120.797` |

On smaller L2-resident `N = 2,000` graphs (128 reads, 1 model, 128 sweeps, 4 sweeps per rung, median of 3 repeats), weighted crossovers fall at lower density, between 0.4002 and 0.5003, with the same precision order (`Int8 < Float32 < Int32`):

| Degree | Density | Int8 (sparse / dense) | Int32 (sparse / dense) | Float32 (sparse / dense) |
| ---: | ---: | ---: | ---: | ---: |
| 800 | 0.4002 | `30.5631 / 31.8056 = 0.961x` | `29.4690 / 32.5267 = 0.906x` | `28.6641 / 30.7870 = 0.931x` |
| 1,000 | 0.5003 | `47.3769 / 31.7403 = 1.493x` | `45.6436 / 32.3349 = 1.412x` | `44.6467 / 30.9120 = 1.444x` |
| 1,200 | 0.6003 | `45.6211 / 31.7901 = 1.435x` | `44.0823 / 32.5068 = 1.356x` | `42.8271 / 30.7783 = 1.391x` |
| 1,400 | 0.7004 | `86.0349 / 31.6348 = 2.720x` | `83.0318 / 32.2986 = 2.571x` | `80.7348 / 30.6972 = 2.630x` |

Under full 80-model load at `N = 4,000` (128 reads, forced sparse, `in_flight = 2`, `batch_cap = 10` at degrees 64 and 256, `batch_cap = 8` at degree 600), concurrent sparse execution delivered 7.41x to 13.04x higher per-model throughput than single-model runs:

| Degree | Precision | `nonces = 1` (ms/sw) | `nonces = 80` total (ms/sw) | `nonces = 80` per model (ms/sw) | Speedup vs `n = 1` | `batch_cap` / `in_flight` / launches | Pipeline |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 64 | Binary | 0.5103 | 4.013 | 0.0502 | 10.17x | `10 / 2 / 8` | `msa_unit_wide` |
| 64 | Int8 | 0.2749 | 2.866 | 0.0358 | 7.67x | `10 / 2 / 64` | `msa_weighted_i8_dense_f32` |
| 64 | Int32 | 0.2612 | 2.819 | 0.0352 | 7.41x | `10 / 2 / 64` | `msa_weighted_dense_f32` |
| 64 | Float32 | 0.2261 | 1.675 | 0.0209 | 10.79x | `10 / 2 / 64` | `msa_float` |
| 256 | Binary | 5.4146 | 33.231 | 0.4154 | 13.04x | `10 / 2 / 128` | `msa_unit_wide` |
| 256 | Int8 | 3.5379 | 27.269 | 0.3409 | 10.38x | `10 / 2 / 256` | `msa_weighted_i8_dense_f32` |
| 256 | Int32 | 3.3920 | 27.476 | 0.3435 | 9.88x | `10 / 2 / 256` | `msa_weighted_dense_f32` |
| 256 | Float32 | 3.1680 | 25.071 | 0.3134 | 10.11x | `10 / 2 / 256` | `msa_float` |
| 600 | Binary | Not run | 241.661 | 3.0208 | Not run | `8 / 2 / 160` (`s = 16`) | `msa_unit_wide` |

#### Matched full-load sparse against dense crossover

Because `one_sweep_problem_cap_with_mode` returns `None` for `Storage::Dense`, dense MSA serializes at `batch_cap = 1, in_flight = 1`, whereas sparse MSA runs concurrent batches (`batch_cap = 5..9, in_flight = 2`). Single-model (`nonces = 1`) measurements understate sparse throughput under full load. Matched measurements at 128 reads, 4 sweeps, 4 sweeps per rung, and median of 3 repeats after 1 warmup compare per-model ms/sweep (`gpu_ms / (sweeps * nonces)`). Dense weighted baselines ran at `nonces = 8` (`batch_cap = 1, in_flight = 1`), verified against `nonces = 80` on `int8` (`118.607` against `118.745` ms/sweep per model, 0.12% delta):

| Graph | Degree | Density | Precision | Sparse per model (ms/sw, `n = 80`) | Sparse `cap / inf` | Dense per model (ms/sw, `cap = 1, inf = 1`) | Ratio (`sparse / dense`) |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `N = 4,000` | 512 | 0.1280 | Binary | 2.429 | `9 / 2` | 30.733 (`n = 8`) | 0.079x |
| `N = 4,000` | 600 | 0.1500 | Binary | 3.200 | `8 / 2` | 32.501 (`n = 80` ref) | 0.098x |
| `N = 4,000` | 1,024 | 0.2561 | Binary | 17.113 | `5 / 2` | 32.501 (`n = 80`) | 0.527x |
| `N = 4,000` | 1,500 | 0.3751 | Binary | 30.496 | `5 / 2` | 32.501 (`n = 80` ref) | 0.938x |
| `N = 4,000` | 1,600 | 0.4001 | Binary | 45.059 | `5 / 2` | 32.501 (`n = 80` ref) | 1.386x |
| `N = 4,000` | 1,900 | 0.4751 | Binary | 46.913 | `5 / 2` | 33.164 (`n = 8`) | 1.415x |
| `N = 4,000` | 1,024 | 0.2561 | Int8 | 7.537 | `5 / 2` | 118.607 (`n = 8`, 118.745 at `n = 80`) | 0.064x |
| `N = 4,000` | 1,500 | 0.3751 | Int8 | 10.831 | `5 / 2` | 118.607 (`n = 8` ref) | 0.091x |
| `N = 4,000` | 1,900 | 0.4751 | Int8 | 16.776 | `5 / 2` | 118.607 (`n = 8` ref) | 0.141x |
| `N = 4,000` | 1,024 | 0.2561 | Int32 | 7.674 | `5 / 2` | 119.718 (`n = 8`) | 0.064x |
| `N = 4,000` | 1,500 | 0.3751 | Int32 | 11.774 | `5 / 2` | 119.718 (`n = 8` ref) | 0.098x |
| `N = 4,000` | 1,900 | 0.4751 | Int32 | 16.385 | `5 / 2` | 119.718 (`n = 8` ref) | 0.137x |
| `N = 4,000` | 1,024 | 0.2561 | Float32 | 7.009 | `5 / 2` | 112.814 (`n = 8`) | 0.062x |
| `N = 4,000` | 1,500 | 0.3751 | Float32 | 9.857 | `5 / 2` | 112.814 (`n = 8` ref) | 0.087x |
| `N = 4,000` | 1,900 | 0.4751 | Float32 | 13.549 | `5 / 2` | 112.814 (`n = 8` ref) | 0.120x |
| `N = 2,000` | 1,400 | 0.7004 | Int8 | 10.337 | `6 / 2` | 29.495 (`n = 8`) | 0.350x |
| `N = 2,000` | 1,400 | 0.7004 | Int32 | 10.861 | `6 / 2` | 31.652 (`n = 8`) | 0.343x |
| `N = 2,000` | 1,400 | 0.7004 | Float32 | 10.054 | `6 / 2` | 29.115 (`n = 8`) | 0.345x |

Raising `msa_dense_speed_crossover` to 0.38 for binary and 0.80 to 0.85 for weighted precision keeps `N = 4,000, d = 600` binary (10.16x faster sparse) and all sparse-admissible `N = 4,000` and `N = 2,000, d = 1,400` weighted models on concurrent sparse storage, while routing complete graphs (`density = 1.0`) and high-density binary models (`d >= 1,600`) to dense storage.

#### Capacity probe fix and full-load regression check

Commit `84f643c` updated `src/probe.rs` so the MSA `int8` probe column prices `Precision::Int8` as `Precision::Int8Scaled` while preserving the `"int8"` output label. Running `quip-metal-msa --probe-capacity --json` now reports **4,252,384** nodes on `spill` at 1,024 reads (`rung_bytes = 1,280`) for degree-60 `int8`, compared with 36,880 dense nodes before this fix.

Full-load regression checks ran at 64 reads and 80 concurrent models (`batch_cap = 20`, `in_flight = 2`) on `aglais-1` (`N = 4,577`, degree 20) and `aglais-120` (`N = 4,560`, degree 18) shapes. Repeat counts differ on one group. The three `N = 4,577` weighted cells compare 5 baseline repeats (`42e2163` and Task 1.3) against 3 updated repeats. Both `N = 4,560` cells (3 against 3) and `N = 4,577` binary (`spb = 1`, 5 against 5) use identical repeat counts:

| Case | Sweeps / `spb` | Repeats (updated vs ref) | Pipeline | Updated (ms/sw) | Reference (ms/sw) | Delta |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `N = 4,577, d = 20` binary | `4,096 / 1` | `5 vs 5` | `msa` | 0.3153 | `42e2163`: 0.3333 | –5.39% |
| `N = 4,577, d = 20` int8 | `1,024 / 4` | `3 vs 5` | `msa_weighted_i8_f32` | 0.3696 | `42e2163`: 0.4927 / Task 1.3: 0.3862 | –24.98% / –4.29% |
| `N = 4,577, d = 20` int32 | `1,024 / 4` | `3 vs 5` | `msa_weighted_f32` | 0.3809 | `42e2163`: 0.4962 / Task 1.3: 0.3829 | –23.24% / –0.52% |
| `N = 4,577, d = 20` float | `1,024 / 4` | `3 vs 5` | `msa_float` | 0.3019 | `42e2163`: 0.6397 / Task 1.3: 0.3076 | –52.81% / –1.86% |
| `N = 4,560, d = 18` int8 | `1,024 / 4` | `3 vs 3` | `msa_weighted_i8_f32` | 0.3780 | `42e2163`: 0.4403 | –14.16% |
| `N = 4,560, d = 18` int32 | `1,024 / 4` | `3 vs 3` | `msa_weighted_f32` | 0.3783 | `42e2163`: 0.4527 | –16.42% |

## Workstream 3 — Metal torus solver (`quip-metal-torus`)

### Architecture and watchdog calibration

Commits `c36fb2a` through `36de0de` ported `kernels/torus.cu` from CUDA `v0.3.8-rc5` to Metal Shading Language (`kernels/torus.metal`) and added `TorusSampler` (`src/torus.rs`). The same commits also shipped the `quip-metal-torus` binary (`src/bin/quip_metal_torus.rs`), added `--kernel torus` to `quip-metal-bench`, and wired macOS release packaging in `.gitlab-ci.yml`.

Key differences and parity invariants:

- **Threadgroup cap.** Apple Silicon limits threadgroup memory to 32,768 bytes. Reserving 256 bytes (`SMEM_STATIC_RESERVE`) leaves 32,512 bytes for runtime-sized `float` angles, capping `torus_anneal_tg` at **8,128 nodes** (against 12,288 nodes on standard CUDA GPUs and 25,344 nodes on Hopper). Graphs with more than 8,128 nodes run on `torus_anneal_global`.
- **IEEE-754 parity.** All three pipelines (`TorusAnnealTg`, `TorusAnnealGlobal`, `TorusBisectGlobal`) compile with `precise: true` (fast-math off), keeping `floor`, `torus_wrap180`, `torus_wrap360`, `torus_fsign`, and `fabs` aligned with CUDA. Shared and global storage return bit-identical spins across programmatic `force_width` values 1, 2, 4, 8, 16, 32, 96, and 256 (while `QUIP_TORUS_WIDTH` validates 32-thread multiples that divide the path cap).
- **Linear-space edge coloring.** `edge_colouring` uses degree-proportional `UsedColours` and `first_free` in `O(n + m)` space with zero heap allocations for degree-1 leaves (tested on a 50,000-node star).
- **Watchdog chunking and admission caps.** `WORK_PER_LAUNCH = 16_000_000_000` and `COLOUR_BARRIER_WORK = 384` bound per-command-buffer GPU time well below the 400 ms macOS watchdog ceiling. Admission rejects any single anneal sweep or single-trial bisector readout whose estimated work exceeds `MAX_SINGLE_SWEEP_WORK = 32_000_000_000` (`SampleError::Capacity`), and `torus_bisect_global` chunks trials with `trial_offset` so each bisector command buffer stays within `WORK_PER_LAUNCH`.

Initial 1,000-sweep Advantage2 (4,577 nodes, 41,515 edges) calibration probes (3 warmed runs each) established `WORK_PER_LAUNCH`:

| Storage | Reads | 1,000-sweep GPU ms (3 runs) | Max ms | Implied `WORK` for 200 ms |
| --- | ---: | --- | ---: | ---: |
| `Shared` | 64 | `27.43, 27.43, 27.42` | 27.43 | `2.151e10` |
| `Shared` | 256 | `96.53, 83.05, 93.54` | 96.53 | `2.445e10` |
| `Global` | 64 | `42.87, 39.39, 39.29` | 42.87 | `1.376e10` |
| `Global` | 256 | `135.19, 133.64, 131.43` | 135.19 | `1.746e10` |

With `COLOUR_BARRIER_WORK = 384` enabled (`6c4861d`), real-GPU watchdog tests measured:

| Graph | Storage | Reads | Sweeps | Chunks | Max anneal GPU ms | Bisect GPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Advantage2 (4,577 nodes, 41,515 edges, 26 colors) | `Shared` | 64 | 20,000 | 5 (`chunk = 4,458`) | 191.14 | 5.93 |
| 4,577-node star (4,576 colors) | `Shared` | 64 | 141 | 1 (`chunk = 141`) | 133.45 | 0.90 |
| 4,577-node star (4,576 colors) | `Global` | 64 | 141 | 1 (`chunk = 141`) | 162.27 | 0.89 |

### Synthetic `quip-metal-bench --kernel torus` timings

Measured at 64 reads, 2,000 sweeps, 1 model (`nonces = 1`), and 5 repeats after 1 warmup on Apple M4 Max. All three models fit in `torus_anneal_tg` (2 command buffers per repeat: 1 anneal plus 1 bisect):

| Model | Nodes | Edges | Pipeline | Median GPU ms | GPU ms/sweep | GPU range (5 repeats) | Median wall ms | Lowest energy |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `16x16 2D torus` (`.qmodel`) | 256 | 512 | `torus_anneal_tg` | 2.401 | 0.001200 | 2.155 to 4.168 ms | 2.792 | –362.0 |
| `K_80` (`.qmodel`) | 80 | 3,160 | `torus_anneal_tg` | 49.465 | 0.024733 | 49.415 to 49.496 ms | 51.074 | –496.0 |
| Advantage2 circulant (`d = 20`) | 4,577 | 45,770 | `torus_anneal_tg` | 55.860 | 0.027930 | 55.809 to 56.042 ms | 64.538 | –10,398.0 |

On `16x16 2D torus`, GPU clocks ramped from cold during the first three repeats (`4.168, 3.229, 2.401, 2.157, 2.155` ms), so the steady-state GPU time is 2.16 ms.

## Workstream 4 — full qblocks database evaluation

### Dataset inventory and provenance

Commits `595e1a3`, `41b8078`, and `def2d3b` added the resumable replay driver `tests/qblocks_replay.rs` with zero new Cargo dependencies (pure-Rust RFC 7693 BLAKE2b and SS58 decoding verified against golden vectors and all 15,180 Rust-testnet blocks). `tests/qblocks_replay.rs` does not check archive manifests at runtime, so operators must verify every staged archive against its published Secure Hash Algorithm 256 (SHA-256) manifest before replay (`qblocks-v1/MANIFEST.json` 10/10, `export/MANIFEST.json` 10/10, `qblocks-aglais-120-checkpoint-20261201/SHA256SUMS` 11/11). At runtime, `select_active_splits` counts and logs the excluded `legacy-python` block count (2,044 blocks) when skipping that split.

| Split | Archive | Active qblocks | Nodes | Edges | Instance family | Status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `rust-testnet-pre-rc4_0526-0619_n4578_e41531` | `export` | 1,112 | 4,578 | 41,531 | ChaCha8 ±1 Ising | Active |
| `rust-testnet_0623-0625_n4578_e41531` | `export` | 3,148 | 4,578 | 41,531 | ChaCha8 ±1 Ising | Active |
| `rust-testnet_0625-0907_n4577_e41515` | `export` | 10,920 | 4,577 | 41,515 | ChaCha8 ±1 Ising | Active |
| `aglais-1_0903-1014_n4577_e41514` | `qblocks-v1` | 11,192 | 4,577 | 41,514 | ChaCha8 ±1 Ising | Active |
| `aglais-119_1015-1104_n4577_e41514` | `qblocks-v1` | 5,134 | 4,577 | 41,514 | ChaCha8 ±1 Ising | Active |
| `qblocks-aglais-120-checkpoint-20261201` | `checkpoint` | 3,665 | 4,575 / 4,560 | 41,474 / 41,205 | `quip/twisted-ice-dimer@1` | Active |
| `legacy-python_0417-0521_n4578_e41531` | `qblocks-v1` | 2,044 | 4,578 | 41,531 | Legacy Python | Excluded (non-regenerable) |
| `aglais-120_1113-1114_n4575_e41474` | `qblocks-v1` | 272 | 4,575 | 41,474 | `quip/twisted-ice-dimer@1` | Superseded by Dec 1 checkpoint |
| `aglais-120_1114-1118_n4560_e41205` | `qblocks-v1` | 799 | 4,560 | 41,205 | `quip/twisted-ice-dimer@1` | Superseded by Dec 1 checkpoint |

Total active qblocks: **35,171**. Both solvers ran every active qblock (**70,342** verified solves), and every returned lowest-energy spin vector passed independent host `energy_milli` validation before recording.

Solver settings:

- **`quip-metal-msa`.** 64 reads, 4,096 sweeps, batched through `streaming::run_stream` (batch size 80, up to 20 models per dispatch, 2 in-flight overlapping command-buffer streams). Because the two streams overlap on the GPU, summed per-buffer `gpu_ms` exceeds amortized `wall_ms`.
- **`quip-metal-torus`.** 64 reads, 2,000 sweeps, run sequentially per qblock on `torus_anneal_tg`.
- **`beat_target` and `beat_winner`.** `beat_target` uses strict `<` matching `validate_proof_set`. `beat_winner` uses `<=` (`gap_to_winner_milli <= 0`). Negative `gap_to_winner_milli` means the solver beat the chain winner.

### Full 6-split evaluation (70,342 verified solves)

#### `quip-metal-msa` (64 reads, 4,096 sweeps, total wall 601.48 s in JSONL / 609.73 s test run)

| Split | `N` | Pipeline | `beat_target` | `beat_winner` | Median gap (milli) | P95 gap (milli) | Mean GPU ms | Mean wall ms | Throughput (qblocks/s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rust-testnet-pre-rc4_0526-0619` | 1,112 | `msa` | 99.82% (1,110) | 97.21% (1,081) | –38,000.0 | –4,000.0 | 24.70 | 17.10 | 58.47 |
| `rust-testnet_0623-0625` | 3,148 | `msa` | 99.97% (3,147) | 99.94% (3,146) | –100,000.0 | –54,000.0 | 24.46 | 17.08 | 58.56 |
| `rust-testnet_0625-0907` | 10,920 | `msa` | 84.07% (9,180) | 68.01% (7,427) | –8,000.0 | +22,000.0 | 22.68 | 15.83 | 63.16 |
| `aglais-1_0903-1014` | 11,192 | `msa` | 18.26% (2,044) | 13.45% (1,505) | +36,000.0 | +66,000.0 | 26.58 | 17.93 | 55.77 |
| `aglais-119_1015-1104` | 5,134 | `msa` | 0.39% (20) | 0.06% (3) | +52,000.0 | +76,000.0 | 21.26 | 15.07 | 66.34 |
| `qblocks-aglais-120-checkpoint` | 3,665 | `msa_weighted_f32` | 0.52% (19) | 0.41% (15) | +141,650.0 | +149,550.0 | 32.72 | 21.21 | 47.14 |
| **All 6 splits** | **35,171** | Mixed | **44.13% (15,520)** | **37.47% (13,177)** | **+20,000.0** | **+141,890.0** | **24.98** | **17.10** | **58.47** |

#### `quip-metal-torus` (64 reads, 2,000 sweeps, total wall 2,496.86 s in JSONL / 2,509.35 s test run)

| Split | `N` | Pipeline | `beat_target` | `beat_winner` | Median gap (milli) | P95 gap (milli) | Mean GPU ms | Mean wall ms | Throughput (qblocks/s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rust-testnet-pre-rc4_0526-0619` | 1,112 | `torus_anneal_tg` | 85.61% (952) | 64.12% (713) | –8,000.0 | +28,000.0 | 65.59 | 78.78 | 12.69 |
| `rust-testnet_0623-0625` | 3,148 | `torus_anneal_tg` | 99.56% (3,134) | 98.79% (3,110) | –66,000.0 | –18,000.0 | 62.61 | 76.64 | 13.05 |
| `rust-testnet_0625-0907` | 10,920 | `torus_anneal_tg` | 43.52% (4,752) | 24.94% (2,723) | +16,000.0 | +48,000.0 | 60.44 | 72.05 | 13.88 |
| `aglais-1_0903-1014` | 11,192 | `torus_anneal_tg` | 8.70% (974) | 5.12% (573) | +52,000.0 | +84,000.0 | 59.64 | 68.56 | 14.59 |
| `aglais-119_1015-1104` | 5,134 | `torus_anneal_tg` | 0.10% (5) | 0.02% (1) | +64,000.0 | +92,000.0 | 63.96 | 72.92 | 13.71 |
| `qblocks-aglais-120-checkpoint` | 3,665 | `torus_anneal_tg` | 0.82% (30) | 0.74% (27) | +131,600.0 | +139,150.0 | 56.40 | 65.35 | 15.30 |
| **All 6 splits** | **35,171** | `torus_anneal_tg` | **28.00% (9,847)** | **20.32% (7,147)** | **+40,000.0** | **+131,845.0** | **60.64** | **70.99** | **14.09** |

### `aglais-120` per-topology breakdown

The Dec 1 `aglais-120` checkpoint spans two `quip/twisted-ice-dimer@1` topologies: the first topology `909cfee7` (4,575 nodes, 41,474 edges, `weak_milli = 62`, 1,200 pairs) and the second topology `2d130ce6` (4,560 nodes, 41,205 edges, `weak_milli = 45`, 1,350 pairs):

| Topology | Solver | `N` | `beat_target` | `beat_winner` | Median gap (milli) | P95 gap (milli) | Mean GPU ms | Mean wall ms | Throughput (qblocks/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `909cfee7` (`n = 4,575`) | `msa` (4,096 sw) | 272 | 6.99% (19) | 5.51% (15) | +122,058.0 | +142,092.6 | 33.25 | 21.61 | 46.27 |
| `909cfee7` (`n = 4,575`) | `torus` (2,000 sw) | 272 | 11.03% (30) | 9.93% (27) | +116,276.0 | +134,049.6 | 56.68 | 65.59 | 15.25 |
| `2d130ce6` (`n = 4,560`) | `msa` (4,096 sw) | 3,393 | 0.00% (0) | 0.00% (0) | +142,070.0 | +149,728.0 | 32.67 | 21.18 | 47.21 |
| `2d130ce6` (`n = 4,560`) | `torus` (2,000 sw) | 3,393 | 0.00% (0) | 0.00% (0) | +131,970.0 | +139,210.0 | 56.38 | 65.33 | 15.31 |

### `aglais-119` 500-block hard subset at 14,336 sweeps

Running `quip-metal-msa` at 14,336 sweeps (3.5x the baseline 4,096-sweep budget) on a deterministic 500-block uniform sample across `aglais-119` (`QUIP_QBLOCKS_SAMPLE_N=500`, `qblock_id` 1 through 5,124) compares directly against the same 500 qblocks from the full 4,096-sweep MSA and 2,000-sweep Torus runs:

| Solver and budget | `N` | `beat_target` | `beat_winner` | Median gap (milli) | P95 gap (milli) | Mean GPU ms | Mean wall ms | Throughput (qblocks/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `msa` (64 reads, 4,096 sweeps) | 500 | 0.40% (2) | 0.20% (1) | +52,000.0 | +76,000.0 | 21.27 | 15.07 | 66.37 |
| `msa` (64 reads, 14,336 sweeps) | 500 | 3.00% (15) | 1.00% (5) | +30,000.0 | +50,000.0 | 79.28 | 54.45 | 18.36 |
| `torus` (64 reads, 2,000 sweeps) | 500 | 0.00% (0) | 0.00% (0) | +66,000.0 | +94,000.0 | 63.83 | 72.80 | 13.74 |

### Solver comparison takeaways

1. **Throughput advantage of `quip-metal-msa`.** Across all 35,171 qblocks, batched `quip-metal-msa` runs 4.15x faster than sequential `quip-metal-torus` (58.47 against 14.09 qblocks/s). Per-split speedups range from 3.82x to 4.84x on the five binary splits and 3.08x on weighted `aglais-120`.
2. **Solution quality on random ±1 topologies.** On all five binary splits, `quip-metal-msa` at 4,096 sweeps reaches lower median energy and higher win rates than `quip-metal-torus` at 2,000 sweeps. Winner-beat rates reach 68.01% against 24.94% on `rust-testnet_0625-0907` and 13.45% against 5.12% on `aglais-1`.
3. **Solution quality on `aglais-120` twisted-ice-dimer topologies.** `quip-metal-torus` at 2,000 sweeps beats `quip-metal-msa` at 4,096 sweeps on both `aglais-120` topologies. On `909cfee7`, Torus achieves a 1.80x higher winner-beat rate (9.93% against 5.51%, 27 against 15 wins) and a 5,782 milli smaller median gap. On `2d130ce6`, Torus cuts median gap by 10,100 milli (+131,970 against +142,070 milli) and `p95` gap by 10,518 milli.
4. **Sweep-budget scaling on `aglais-119`.** Increasing `quip-metal-msa` to 14,336 sweeps (3.5x the 4,096-sweep baseline) lowers median gap on the 500-block subset from +52,000 milli to +30,000 milli and lifts target-beat rate from 0.40% to 3.00%. At 14,336 sweeps, `quip-metal-msa` remains 1.34x faster than `quip-metal-torus` at 2,000 sweeps (18.36 against 13.74 qblocks/s).
