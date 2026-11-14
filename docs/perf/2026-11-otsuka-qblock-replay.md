# Otsuka cluster miner on the twisted-ice-dimer chain recipe

Measured 2026-11-14 on Apple M4 Max.

## Result

The Metal Otsuka miner does not reach the energy of recent winning qblocks.

- Before this change, the miner ran 256 sweeps per job and reached about –4,920k per round.
- This change raises the job to 24,576 sweeps and retunes the cluster weights and the beta range. The miner now reaches –5,040k to –5,048k per round.
- Recent winners reach –5,080k to –5,085k.

## Chain recipe

The chain runs `quip/twisted-ice-dimer` revision 1 with `weak_milli` 45 and 1,350 pairs. The params are `010100020000000c00020001000000040300020000002d0004000400000046050000`.

The topology hash is `2d130ce6df0f…`, with 4,560 nodes and 41,205 edges.

Each instance has these parts:

- 1,769 tiles at –2,000 each in their ground state
- 1,350 pairs at –1,000 each when satisfied
- 29,241 weak edges at plus or minus 45

The strong-layer floor is –4,888,000. z3 finds a state at that floor in less than 1 s.

## Changes in this branch

| Change | Before | After |
|---|---|---|
| Adapt envelope (`METAL_OTSUKA_ADAPT`) | Shared `METAL_ADAPT`, 256 sweeps | 24,576 to 32,768 sweeps, 64 reads |
| Bond weights (`OTSUKA_WEIGHTS`) | 1000 / 1000 | 250 / 250 |
| Default beta range (`OTSUKA_BETA_RANGE`) | Ising default, about 0.044 to 105 | 1 to 40 |
| Geometric schedule at one sweep per beta | One command buffer per sweep | The kernel `beta_at` curve, many sweeps per command buffer |

## Replay of winning qblocks

The replay rebuilds the instance of each of the last 12 winning qblocks from the block's nonce seed. The replay harness is `dimer1200_energy_by_sweeps` in `tests/cluster_device.rs`, with `OTSUKA_QBLOCKS` set to a replay file. All runs use 64 reads.

| Sweeps | Wall time per job | Best energy, range over blocks |
|---|---|---|
| 24,576 | 29 to 36 s (GPU shared with the live miner) | –5,043,785 to –5,055,545 |
| 65,536 | 77 to 87 s (shared) | –5,053,525 to –5,062,665 |
| 131,072 | 163 to 172 s (shared, 2 blocks) | –5,059,085 to –5,059,225 |
| 262,144 | 334 to 339 s (shared, 2 blocks) | –5,066,215 to –5,066,615 |
| Winners | not known | –5,080,475 to –5,085,465 |

Each doubling of sweeps gains about 5k.

Best states keep 3 to 12 strong defects, at 2,000 each. Their weak layer is –170k to –196k. A winner with no strong defects needs a weak layer of about –194k.

## Other methods tested

None of these methods reaches the winning energies.

| Method | Best energy on replay blocks | Time per block |
|---|---|---|
| CPU population anneal with Houdayer moves (`quip-solver-cpu`), 10 replicas, 32,768 sweeps | –5,042k to –5,066k | 230 to 370 s, 1 core |
| Parallel tempering on Metal | Worse than annealing at equal sweeps | not recorded |
| Worm anneal on the zero-defect set, from a z3 witness | –5,033k to –5,045k | 180 s, 1 core |
| Otsuka anneal, z3 core-guided repair, worm polish | –5,043k to –5,048k with zero defects | 60 to 250 s |

The zero-defect set is locally rigid. The smallest moves that keep every strong constraint satisfied flip about 120 to 140 variables. Searches that stay inside that set stop at a weak layer of –146k to –160k. The anneal reaches a better weak layer only because it passes through defects.

## Next

- Exploratory: anneal schedules that remove the remaining defects late in the run, and larger read counts.
- Exploratory: a GPU worm polish after the anneal.
