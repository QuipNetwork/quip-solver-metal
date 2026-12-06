# Solver architecture

The Metal Otsuka miner runs one long solve at a time on salts selected by its screener and queue.
A shared predictor ranks salts across optional screen stages. Local completed solves train the finish and gate fits.
Round survival and expected reward per remaining second control starts and pre-emption.

This document describes the code on `exp/loopv2`. Coordinator-driven calibration and CPU competitiveness remain future work.

## The session and the loop

The coordinator sends a topology, a live target, and leases containing salt ranges.
The miner derives each nonce and generates its instance with the family generator.
The coordinator checks returned reads and submits qualifying proofs.

```text
lease salt -> generate -> optional structural score -> optional anneal screens
           -> common probability score -> queue -> long solve
                                             ^       |
                                             | pause |
                                             +-------+
                         checkpoints -> lease report and gate decision
```

The miner reports a salt as soon as its best original-model energy beats the live target.
Checkpoint reports precede gate and pause decisions. Reports include the family energy offset.
Each lease sends at most one read set. If no salt qualifies, its best completed salt supplies the fallback result.
Other completed salts contribute counts and best energies, while active checkpoints leave unfinished salts uncounted.

A retained read set survives a pause. Queue waits recheck retained reads against target updates.
The sink accepts each salt index once, so later completion does not duplicate an early report.
The lease interface exposes only the target energy. Other proof constraints and chain acceptance remain outside this interface.

## Screen scores and costs

The default stages are:

| Stage | Work | Feature |
| --- | --- | --- |
| 0 | Structural score on the CPU | Coupling score |
| 1 | 4 reads at 64 sweeps | Median original-model energy |
| 2 | 16 reads at 1,024 sweeps | Median original-model energy |
| 3 | 16 reads at 4,096 sweeps | Median original-model energy |

Calibration measures generation and stage times on the selected host.
Each salt uses one seed per stage. Seed mixing and read counts match live screening.
The structural scorer and nonce generator keep their existing algorithms.

One Gaussian classifier uses the joint score vector, a pooled covariance, and covariance shrinkage.
A skipped stage leaves a missing feature. The predictor marginalizes that feature instead of changing the score scale.
It caches coefficients for all 16 feature masks.

The output estimates membership in the winner class under the calibration sampling prior.
Winner-versus-random samples do not identify the true prevalence of winner-grade salts.
The score does not claim an absolute probability of winning a network race.
Local finished-solve fits map this score to target success for scheduling.

The cascade selects stages on separate policy data. A stage must reduce Brier error enough to cover its measured time cost.
For each salt, the policy estimates the gain from seeing the next score in nearby probability bins.
The salt runs that stage only when the expected gain exceeds its opportunity cost.

Otherwise, the policy skips the stage or rejects the salt based on its current score.
A stage with no useful information drops out.

Final cuts use the measured screen-to-long-solve cost ratio.
A cut never selects a random tail represented by fewer than 20 policy samples.
Calibration reports joint winner retention, random retention, and Brier scores on a third data split.
That split supplies neither model coefficients nor stage choices.

## Queue, starts, and pre-emption

The queue keeps the four highest-scoring fresh candidates. It also retains paused candidates, which own work already done.
The common screen predictor orders the queue. Evicted fresh candidates keep their screen reads for lease reporting.

A candidate has a target-success estimate `p` and remaining active time `r`.
At round age `a`, its value is:

```text
value = p * S(a + r) / S(a) / r
```

`S` is the learned round survival function. Running solves use their remaining time, not their original duration.
Local finish or checkpoint residuals estimate `p` against the projected finish-time target.
With insufficient local data, the scheduler uses the screen score as a provisional estimate.

A finite Bellman calculation compares starting now with waiting for better arrivals.
It uses 32 probability bins, 96 time steps, observed candidate arrivals, and conditional round survival.
Waiting becomes less useful as the available opportunity narrows.
The code removes the fixed hold deadline and the lock at multiples of 600 seconds.
When every worker holds a queued candidate, the expected arrival rate is zero because no worker can screen a replacement.

Pre-emption requires the replacement value to exceed the running value.
A solve close to completion gains value from its small remaining cost.
The comparison uses the same reward-per-time rule as the start calculation.

## Pause state and early reports

A pause occurs at a completed command-buffer boundary, after checkpoint reporting.
The snapshot contains:

- Device spins and device RNG state.
- Population RNG, resampling state, last temperature, and best retained read.
- Schedule position, exact command windows, job parameters, and prepared-model identity.
- Crossover and resampling settings.

Resume validates the snapshot and restores that state before the next window.
Parent and accumulator arrays need no snapshot because each sweep resets them.
Pausing saves state without descent. The gate-stop path runs descent before reporting its reads. The duration estimate excludes all paused time.

## Round timing and target easing

Calibration queries the local node with read-only RPC methods.
It reads the configured target proof-block count, its storage override, and the expected block time.
Recent finalized block timestamps supply the measured block interval.
Differences between qblocks' `submitted_at` block numbers then estimate round durations.
Saved qblock JSON can supply those block numbers.

The survival model combines observed durations with an exponential prior weighted as two observations.
One block of smoothing prevents a sharp step at each observation.
The prior keeps a positive tail beyond the longest observed round.
Calibration holds out every fifth duration and reports its survival Brier score.

During mining, the first stopped unfinished lease ends the current local round epoch.
Sibling leases share that epoch and cannot count the same boundary twice.
The miner excludes its initial partial round and rounds where it reported a qualifying result.
Other observed durations update the matching statistics entry.

The current lease API merges cancellation, shutdown, deadline, and completion into one stop flag.
It provides no chain round identifier. Treating unfinished stops as round boundaries is an interface assumption.
It can misclassify shutdown or expiry, and cancellation delivery time can shift a measured boundary.

Target updates train a separate easing rate. Every fifth change measures prediction error without fitting the rate.
The forecast uses the lower quartile of positive observed rates after at least three training changes.
Until then, it uses the current target. A new round clears the last observation, while retaining learned rates.

## Gates and completed-solve fits

The four gates occur at one half, five eighths, three quarters, and seven eighths of the schedule.
Each gate fits its best energy to the same solver's final best energy.
A separate fit maps the selected screen score to final energy.
Chain winning energies are never response labels for either fit.

Each fit stores at most 128 training observations and 128 held-out observations.
The lower prediction bound includes residual error, uncertainty in the fitted line, and distance from the training mean.
Held-out mean squared prediction error can widen the residual variance.
The Student multiplier uses the smaller available degrees of freedom.

The bound follows the standard regression prediction-interval form described by [NIST](https://itl.nist.gov/div898/handbook/pmd/section5/pmd512.htm).
Each gate uses a nominal one-sided error of 0.5 percent, allocating 2 percent across four gates.
These percentages depend on the regression assumptions. They do not establish distribution-free coverage.
Fewer than six training or three held-out observations turn off stopping.
The code removes the fixed energy-spread floor.

A gate stops only when its optimistic final-energy bound remains higher than the target forecast for completion.
A gate-stopped solve contributes no label to any energy fit.
A seed-selected one-sixteenth of admitted long solves disables gates and supplies completed observations.
A separate seed hash assigns one fifth of those observations to validation.
Cancellation still stops an audit solve, and a cancelled solve supplies no final label.

## Calibration and startup proof

Run `quip-metal-otsuka --calibrate REPLAY` with exclusive use of the GPU.
The defaults screen 16,384 random salts and solve 16 ordinary salts to completion.
The command requires at least 1,024 random salts, 12 ordinary completions, and 20 winning salts.

Calibration performs these steps:

1. Read chain settings and recent round timing.
2. Score random salts and winners through every screen stage.
3. Run ungated long solves on ordinary salts and record their checkpoints, final energies, and durations.
4. Fit the joint predictor and select its cascade on separate data.
5. Check the predictor and full cascade on the final evaluation split.
6. Replay the selected cascade on ordinary scores before fitting local finish and gate predictions.
7. Prove the job shape on three held-out winning salts, with two long runs per salt.
8. Save the statistics atomically only after the checks pass.

The shape proof compares the mean gap to winning energies with pooled within-salt run-to-run standard deviation.
It rejects a shape whose mean gap exceeds that noise.
At normal startup, the device repeats the stored winner replays for the current default shape and hardware.
Long leases require a matching proof. A different job shape must pass fresh calibration.
Short explicit jobs can run without a mining calibration.

Calibration currently uses a replay file and explicit command-line flags.
`--calibrate-rpc` selects the read-only node endpoint. `--calibrate-qblocks` supplies saved qblock JSON.
The coordinator does not yet negotiate or drive calibration through the session protocol.

## Statistics and configuration

The statistics key includes family revision, parameters, topology digest, solver revision, full job shape, screen settings, and hardware identity.
Population settings, weak-coupling scale, resampling, crossover, and read overrides are part of the shape key.
Changing the shape clears its fits and proof before further mining.
Hardware identity includes the Metal device identity and capacity limits.

`QUIP_OTSUKA_STATS` selects the JSON file. Its default is `otsuka-statistics.json` beside the binary.
The value `off` disables persistence. Long leases still require calibration evidence.
The file contains the predictor, energy fits, durations, round samples, easing observations, and winner replays.
The writer replaces the file atomically after completed work and observed round ends.
Startup rejects malformed or obsolete statistics. Successful explicit calibration can replace them.

`QUIP_SCREEN` sets the three screen sweep counts or disables anneal screens with `off`.
`QUIP_SCREEN_READS` overrides stage read counts. `QUIP_PRESCREEN=off` disables the structural feature.
These settings change the statistics key and require matching calibration.

## Reference code and evidence

| Responsibility | File |
| --- | --- |
| Predictor, fits, timing distribution, easing, shape test | `src/cluster/learn.rs` |
| Queue, start threshold, pre-emption, local round epochs | `src/cluster/pick.rs` |
| Screens, lease reports, statistics, long-solve scheduling | `src/cluster/sampler.rs` |
| Anneal checkpoints and pause snapshots | `src/cluster/device.rs` |
| Replay calibration, read-only chain queries, startup proof | `src/cluster/calibrate.rs` |
| Calibration command | `src/bin/quip_metal_otsuka.rs` |

The default long shape remains 64 reads at 1,048,576 sweeps, with population steps and a geometric beta curve from 1 to 12.
Earlier measurements reported a mean gap of about 0.5k on four winning salts for this shape.
Those measurements do not test the new cascade or its current startup proof.

On 2026-11-17, ignored GPU checks verified exact final spins and RNG equality after a serialized pause and resume.
Another ignored GPU check verified checkpoint delivery before cancellation.
Read-only chain measurements returned a 600-second configured round target and 6-second recent block spacing.
The task report records test counts and measurement details.
No full production calibration or throughput comparison has yet measured this loop.

## Remaining work

**Now**

Run production calibration on recent winners and measure retained-winner rates, prediction error, gate coverage, and total mining throughput.
A whole-system throughput test must run the adaptive policy and report the rate over time, including its settling interval.
A one-gate test must place later gates beyond the job and fix the job at the first sweep count that reaches the tested gate.

**Next**

Expose round identifiers and cancellation reasons through the session API.
Measure pause and resume against concurrent solves. Test whether the regression assumptions describe held-out rare winners.

**Later, exploratory**

Add coordinator-driven calibration and solver capability negotiation.
Measure CPU long solves before claiming fair odds for CPU miners.

Study smaller family instances, target easing, and salt lifetime as separate protocol questions.
