# Test suite reduction, 2026-12-03

The root package now registers 719 tests, down from 785. A plain `cargo test` runs 691 of them and ignores 28. Before this change it ran 729 and ignored 56. Each count is the sum of the final summary of each top-level test target. Some tests start a child process that prints its own summary, and those child summaries are not in the sum. The full suite passed before and after the change. Each state ran twice: with default threads, then with one thread.

This change applies the tests-optimizer review of commit `8af1bcc`. The review rules are in the tests-optimizer skill. Since that commit, the branch added 11 tests and removed 6, so the starting count is 785, not the review's 780. The review projected 714 tests. The 719 here is that projection plus the 5 later tests.

## Counts

| Run | Registered | Passed | Ignored | Harness seconds |
|---|---:|---:|---:|---:|
| Before, default threads | 785 | 729 | 56 | 180.7 |
| Before, `--test-threads=1` | 785 | 729 | 56 | 377.2 |
| After, default threads | 719 | 691 | 28 | 182.8 |
| After, `--test-threads=1` | 719 | 691 | 28 | 378.9 |

The harness time is the sum of the `finished in` times of the top-level summaries. It leaves out compilation and process startup. Other agents used the GPU during these runs, so the times are upper bounds and do not measure a saving. The review expects no default-run saving from these merges, because most device calls still run.

The before runs used commit `b3403c8`, and the after runs used the working tree of this change. Both ran on an Apple M4 Max. The logs are in the task scratch directory, not in the repository.

## Active tests: 729 to 691

Each merge keeps every case of the tests it replaces. A table row names its kernel or input in each assertion message.

| File and tests | Change | Before → after |
|---|---|---:|
| `tests/msa_descent.rs` · `the_fixture_covers_two_nonces_of_64_reads` | Deleted. `fixture()` now checks the two nonces and 64 reads, so a truncated or empty fixture fails every golden test. | 1 → 0 |
| `src/cascade.rs` · `arm_d_constants_match_the_report`, `controller_and_ticket_are_send` | Deleted. The first repeated the `CALIBRATION` literals. Without it, no code read `cost_a_us` and `cost_b_us`, so this change removes those two fields. A compile-time assertion next to `Controller` keeps the check that both types are `Send`. | 2 → 0 |
| `src/sampler.rs` · `msa_static_threadgroup_budget_is_the_lane_totals_only` | Deleted. `src/metal_device.rs::msa_static_threadgroup_memory_is_the_lane_totals_only` checks the compiled pipelines. | 1 → 0 |
| `src/metal_device.rs` · `device_count_is_consistent` | Deleted. The `device_count` doctest makes the same two calls. | 1 → 0 |
| `tests/support/local_session.rs` · `a_failed_bind_keeps_the_other_listeners_socket` | Moved to `tests/msa_descent.rs`, its one owner. It compiled into two targets before. | 2 → 1 |
| `tests/real_models.rs` · exact energies, `f32` overflow refusal, half `f32::MAX` refusal on three kernels | One three-kernel test for each behavior. The error class and message checks stay. | 9 → 3 |
| `tests/{sa,gibbs,msa}_dense.rs` · planted ground state, first six portfolio fixtures, repeated coupler and self-loop | One suite in `tests/dense_kernels.rs` with four tests. The ground-state test keeps 12 kernel and precision cases, and the portfolio test keeps 18 kernel and fixture cases. One test covers the SA and Gibbs repeated coupler and self-loop. One covers the routing of multi-spin annealing (MSA). The shared helpers moved to `tests/support/dense.rs`. | 9 → 4 |
| `tests/conformance.rs` · six session and `--solve` tests | One session table and one `--solve` table over the three binaries. Each case keeps its own socket, and Gibbs keeps its sweep multiplier. | 6 → 2 |
| `tests/zero_field_annealing.rs` · all 19 | Ten tests. The four ring wrappers became one table of eight runs. The SA and MSA pairs of the repeat, Max-Cut, one-sweep, Float32, spill, and dense cases each became one test. | 19 → 10 |
| `src/sampler.rs` · six `unpack_spins_*` tests | One table of four rows. `unpack_spins_round_trips` stays separate. | 6 → 1 |
| `src/sampler.rs` · `{sa,gibbs,msa}_reads_follow_the_full_seed` | One test over the three kernels. | 3 → 1 |
| `src/streaming.rs` · `reads_round_up_to_a_full_simdgroup`, `src/sampler.rs` · `simd_rounded_reads_are_whole_msa_words` | One table in `src/sampler.rs`: 0, 1, 31, 32, 33, `MAX_READS`, the cap minus one, the cap, the cap plus one, and `usize::MAX`. | 2 → 1 |
| **Total** | | **38 fewer** |

The MSA ring wrapper in `tests/zero_field_annealing.rs` also checked a copy of the weighted flat-move cutoff, defined in the test file. That check could not fail on a product change, and `src/wide_reference.rs` already tests the product function at the same two hash values. The merged test drops the copy and keeps the 12-spin ferromagnetic ring run.

## Ignored tests: 56 to 28

The two `long-tests` wrappers joined their active tests. `resident_beta_range_matches_library_bits` takes 64 draws, or 512 under `long-tests`. The MSA portfolio test in `tests/real_models.rs` takes two fixtures, or three under `long-tests`. The long run now does 512 draws instead of 576, and three fixture runs instead of five.

The 26 measurement, calibration, and profiling drivers now compile under a new Cargo feature, `measurements`, and not in a plain build. Each driver keeps its `#[ignore]` and its output format. Each driver also keeps its assertions. A plain `cargo test` does not register them.

```sh
cargo test --release --features measurements --test pm1_rates -- --ignored --nocapture
```

This was the smallest change that removes the drivers from the test count. An `examples/` target or a separate binary would need public access to private items in `src/resident.rs`, `src/slots.rs`, and `src/screen.rs`. An `#[ignore]` without the feature leaves the drivers in the count. The CI clippy step runs with `--all-features`, so the drivers still compile and lint on every branch.

These commands now carry `--features measurements`: `tests/capacity_bench_grid.sh`, the module comments of the test files, the driver comments in `src/`, the README, and the commands in `docs/perf/` that run a driver on the current tree. Commands in `docs/perf/` that build an older baseline checkout keep their original form, because that checkout has no such feature.

The 26 drivers:

- `src/draw.rs`: `draw_units_speed`
- `src/frustration.rs`: `prefilter_rate`, `frustration_rate`, `frustration_sample`
- `src/resident.rs`: `preparation_cost_advantage2`, `screen_runner_rate`, `won_qblocks_replay`, `salt_preparation_profile`
- `src/screen.rs`: `screen_trace`, `screen_bench`
- `src/slots.rs`: `checkpoint_trace`, `concurrent_dispatch_overlap`, `deep_slice_bench`
- `src/sampler.rs`: `batch_sweep_probe`
- `tests/cluster_device.rs`: `a_production_family_job_time`
- `tests/pm1_rates.rs`: `pm1_rates`
- `tests/capacity_bench.rs`: `capacity_run`
- `tests/flow_loop_parity.rs`: `largest_flow_jobs_pass_times`
- `tests/lease.rs`: `lease_throughput`
- `tests/gibbs_capacity.rs`: `spill_rates`
- `tests/sa_capacity.rs`: `global_state_rates`
- `tests/gibbs_dense.rs`: `sparse_high_degree_chunk`, `sparse_rates`
- `tests/msa_dense.rs`: `dense_rates`
- `tests/sa_dense.rs`: `dense_rates`, `sparse_rates`

This change leaves the other 28 ignored tests as they were. They are release, hardware, or quiet-GPU checks with their own pass conditions, as the review lists.

## Binary paths

The conformance and lease tests now start each miner through `env!("CARGO_BIN_EXE_<name>")`. Cargo builds those binaries once per profile before any test starts. Before, `tests/conformance.rs` ran `cargo build` inside each test, and `tests/support/mod.rs::miner_binary` built the release binary but launched the binary of the test's own profile. A debug `cargo test` built release and then ran debug. No test builds a binary itself now. In a run with `--report-time`, `tests/lease.rs::a_degree_21_lease_runs` took 2.1 seconds. The review measured 18.4 seconds, of which 16.3 seconds were the release build. The CI test job still builds both profiles before `cargo test`, because the build job reads the release binaries from the test job's cache.

`tests/family_compatibility.rs` put its coordinator sockets in `/tmp`. It now takes them from `local_session::scratch_socket`, which places them under `CARGO_TARGET_TMPDIR` with a per-call name.

## Pipeline

Task 25 already pinned the `upload` and `release` images by digest and set a 15-minute default timeout that covers every tag job. This change adds no other timeout.

The review made JUnit output conditional on a reporter that keeps the timing checks and handles child processes. libtest's JUnit format writes to standard output, and the tests that run in a child process print there too, so the condition does not hold. `--ensure-time` already prints each test's time in the job log.

## The three retried attempts

The review asked for the cause of the three failed attempts in pipeline `3091278526`.

| Job | Runner | Cause |
|---|---|---|
| `18199428384` | `Mac.carback.int` | `git fetch` could not connect to gitlab.com. No test ran. |
| `18199773467` | `tesla.local` | `git fetch` could not connect to gitlab.com. No test ran. |
| `18206198883` | `Mac.carback.int` | Three library tests failed: `the_stream_cap_runs_alone_a_job_that_fails_only_beside_a_second_batch`, `the_advertised_corners_pass_the_session_admission_on_unit_coefficients`, and `the_identity_matches_the_capacity_model`. |

The job that passed ran the same commit, `5155f169`, on `tesla.local`. The three failures compare admission results with the memory of the device that runs them, so they depend on the runner and on other GPU work at the time. Task 25 added the `metal-card` resource group, which runs one test job at a time. No test is flaky under rule 3 on this evidence, because no test passed and failed on the same runner and commit.

## Tests added since the review

The tests-optimizer classifier gives each test that Tasks 14 to 27 added or extended one verdict. Every one stays.

| Test | Rule | Reason |
|---|---|---|
| `src/capacity.rs` · `a_ladder_over_the_buffer_limit_returns_buffer`, `each_problem_holds_its_own_ladder`, `weighted_lane_follows_class_size_and_reads` | 7 | Admission arithmetic at exact byte and class-size boundaries. |
| `src/metal_device.rs` · `open_compiles_only_fixed_width_pipelines`, `every_pipeline_compiles`, `a_second_open_loads_the_saved_archive` | 4 | Real Metal compilation and the on-disk pipeline archive. |
| `src/streaming.rs` · `batch_key_keeps_the_requested_num_reads`, `jobs_on_different_ladders_share_a_batch` | 7 | The batcher is a scheduler with a large input space. |
| `tests/msa_spill.rs` · `weighted_msa_updates_every_replica_byte` | 4 | Device parity across work-item layouts, windows, and spill. |
| `tests/stream_contract.rs` · `msa_serves_each_requested_read_count`, `stream_runs_each_job_on_its_own_ladder` | 6 | The read-count table and one ladder per job, through the public stream. |
| `tests/msa_dense.rs` · `dense_int_lanes_draw_independently`, `dense_unit_lanes_draw_independently`, `weighted_sparse_lanes_draw_independently`, `dense_and_sparse_unit_agree_in_distribution` | 4 | Per-seed and pooled bounds on the device, at fixed beta. |
| `tests/stream_contract.rs` · `every_read_is_valid_and_scored_exactly` with its single-job fingerprint check, `a_spill_job_and_a_unit_job_share_a_session` | 6 | Public stream behavior. |
| `tests/probe_capacity.rs` · `each_binary_prints_twelve_cells` | 6 | The command line of each binary. |
| `tests/conformance.rs` · the ladder checks inside the session table | 6 | Protocol 3 through the scripted driver. |

## Not changed

- The four rule-9 candidates stay until a mutation check exists: `src/topology.rs` `csr_shape_and_symmetry`, `coloring_is_proper`, and `empty_graph_has_no_colors`, and `tests/flow_loop_parity.rs` `metal_flow_loops_matches_host_score`.
- The review's shared host module for descent, flow loops, and dipolar is recommendation 4. That work spans repositories, and this change does not include it.

## How to measure again

```sh
cargo test -- --list
cargo test
cargo test -- --test-threads=1
```

For each top-level target, take the last `test result:` line after its `Running` or `Doc-tests` header. A test that runs in a child process prints its own summary before the parent's, so the earlier lines in a target are child summaries.
