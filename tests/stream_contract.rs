// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! The `Sampler::sample_stream` contract, checked for every kernel through the
//! public API only.
//!
//! Metal GPU tests: need a real device (Apple Silicon). Run with
//! `--test-threads=1`. Each test skips when no Metal device opens.

use quip_solver_core::quip_protocol::scoring::energy_milli;
use quip_solver_core::{
    CancelToken, IsingGraph, SampleParams, Sampler, StreamJob, StreamOutcome, StreamResult,
};
use quip_solver_metal::iokit_gov::UtilGovernor;
use quip_solver_metal::metal_device::MetalDevice;
use quip_solver_metal::sampler::sample_ising;
use quip_solver_metal::{Kernel, MetalSampler};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::error::TryRecvError;

const KERNELS: [Kernel; 3] = [Kernel::Sa, Kernel::Msa, Kernel::Gibbs];
const TIMEOUT: Duration = Duration::from_secs(120);

/// Run `f` once per kernel.
fn each_kernel(f: impl Fn(Kernel)) {
    for kernel in KERNELS {
        f(kernel);
    }
}

/// A fresh sampler on device 0, or `None` (with a note) when no device opens.
fn open(kernel: Kernel) -> Option<Arc<MetalSampler>> {
    match MetalDevice::open(0) {
        Ok(device) => {
            let gov = UtilGovernor::start(0, 100, false);
            Some(Arc::new(MetalSampler::new(device, gov, kernel)))
        }
        Err(e) => {
            #[expect(clippy::print_stderr, reason = "device tests report a sandbox skip")]
            {
                eprintln!("skipping: no Metal device ({e})");
            }
            None
        }
    }
}

/// An `n`-node ring with all-zero biases and ferromagnetic couplings.
fn ring(n: usize) -> IsingGraph {
    let edges: Vec<_> = (0..n).map(|i| (i, (i + 1) % n)).collect();
    IsingGraph::new(vec![0.0; n], vec![-1.0; edges.len()], edges)
}

fn params(num_reads: usize, num_sweeps: usize, seed: u64) -> SampleParams {
    SampleParams {
        num_reads,
        num_sweeps,
        seed,
        ..SampleParams::default()
    }
}

fn job(id: &str, graph: IsingGraph, params: SampleParams, watermark: Option<u64>) -> StreamJob {
    StreamJob {
        job_id: id.as_bytes().to_vec(),
        graph,
        params,
        watermark,
    }
}

/// Feed `jobs` to `sample_stream` on its own thread, call `after_send`, close
/// the job channel, and collect every result until the sampler closes its
/// output. Panics if the stream is still open after [`TIMEOUT`].
fn stream(
    sampler: &Arc<MetalSampler>,
    jobs: Vec<StreamJob>,
    cancel: &CancelToken,
    after_send: impl FnOnce(),
) -> Vec<StreamResult> {
    let (job_tx, job_rx) = tokio::sync::mpsc::channel(jobs.len().max(1));
    let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(jobs.len().max(1));
    let worker = {
        let sampler = Arc::clone(sampler);
        let cancel = cancel.clone();
        std::thread::spawn(move || sampler.sample_stream(job_rx, out_tx, cancel))
    };
    for j in jobs {
        job_tx
            .blocking_send(j)
            .expect("sampler dropped the job channel");
    }
    after_send();
    drop(job_tx);

    let deadline = Instant::now() + TIMEOUT;
    let mut results = Vec::new();
    loop {
        match out_rx.try_recv() {
            Ok(r) => results.push(r),
            Err(TryRecvError::Disconnected) => break,
            Err(TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "sample_stream still open after {TIMEOUT:?} with {} results",
                    results.len()
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    worker.join().expect("sample_stream panicked");
    results
}

fn id_of(r: &StreamResult) -> String {
    String::from_utf8_lossy(&r.job_id).into_owned()
}

#[test]
fn every_job_gets_one_outcome_with_its_id() {
    each_kernel(|kernel| {
        let Some(sampler) = open(kernel) else { return };
        let mut ids: Vec<String> = (0..12).map(|i| format!("job-{i}")).collect();
        let jobs = ids
            .iter()
            .zip(0u64..)
            .map(|(id, seed)| job(id, ring(16), params(8, 64, seed), None))
            .collect();
        let results = stream(&sampler, jobs, &CancelToken::default(), || {});
        let mut got: Vec<String> = results.iter().map(id_of).collect();
        got.sort();
        ids.sort();
        assert_eq!(got, ids, "{kernel:?}: one outcome per job id");
    });
}

#[test]
fn a_job_returns_exactly_its_reads_at_every_budget() {
    let Some(sampler) = open(Kernel::Msa) else {
        return;
    };
    // Stages a screen would use if a plain stream job were ever screened.
    sampler.apply_config("cascade_stages = [8, 64]");
    for (num_reads, num_sweeps) in [(1, 8), (8, 64), (64, 256)] {
        let jobs = vec![job(
            "budget",
            ring(16),
            params(num_reads, num_sweeps, 1),
            None,
        )];
        let results = stream(&sampler, jobs, &CancelToken::default(), || {});
        assert_eq!(results.len(), 1);
        match &results[0].outcome {
            StreamOutcome::Completed(Ok(reads)) => assert_eq!(
                reads.len(),
                num_reads,
                "reads at num_reads={num_reads} num_sweeps={num_sweeps}"
            ),
            StreamOutcome::Completed(Err(e)) => {
                panic!("num_reads={num_reads} num_sweeps={num_sweeps}: {e:?}")
            }
            StreamOutcome::Cancelled => {
                panic!("num_reads={num_reads} num_sweeps={num_sweeps}: cancelled")
            }
        }
    }
}

/// A 32-node ring with `h` and `J` drawn from {-1, 0, 1} by a fixed seed.
fn mixed_ring() -> IsingGraph {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = || {
        // xorshift64: deterministic, no dependency needed.
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        f64::from(u8::try_from(state % 3).expect("< 3")) - 1.0
    };
    let n = 32;
    let h = (0..n).map(|_| draw()).collect();
    let edges: Vec<_> = (0..n).map(|i| (i, (i + 1) % n)).collect();
    let j = edges.iter().map(|_| draw()).collect();
    IsingGraph::new(h, j, edges)
}

/// FNV-1a over every read's spins and energy, in order.
fn fingerprint(reads: &[quip_solver_core::SamplerResult]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |byte: u8| {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    };
    for read in reads {
        read.spins.iter().for_each(|&s| eat(s.to_le_bytes()[0]));
        read.energy_milli
            .to_le_bytes()
            .into_iter()
            .for_each(&mut eat);
    }
    hash
}

/// [`mixed_ring`] at a quarter of its weights: a wide model.
fn quarter_mixed_ring() -> IsingGraph {
    let mut graph = mixed_ring();
    graph.h.iter_mut().for_each(|h| *h *= 0.25);
    graph.j.iter_mut().for_each(|j| *j *= 0.25);
    graph
}

#[test]
fn every_read_is_valid_and_scored_exactly() {
    // A batch of one job returns the reads it returned before each problem
    // had its own ladder and seed: fingerprints of `sample_ising` on the unit
    // and the wide ring, taken before that change on `PINNED_GPU`. The MSA
    // unit value was taken again when each unit MSA replica got its own draw.
    // The MSA wide value was taken again when sparse weighted flat moves
    // accepted 61,440 of 65,536 draws and every node was visited, and again
    // when sparse weighted draws switched to nonlinear `msa_mix32` to eliminate
    // cross-word/cross-rung collisions. The SA
    // values were taken again when each SA read got its own xoshiro128++
    // stream.
    // Another GPU may round the float acceptance tests differently, so it
    // skips only this comparison.
    const PINNED_GPU: &str = "Apple M4 Max";
    let gpu = metal::Device::all()
        .first()
        .map(|device| device.name().to_owned());
    let pinned = [
        (
            Kernel::Sa,
            18_138_086_574_704_816_891_u64,
            15_904_645_880_884_546_705_u64,
        ),
        (
            Kernel::Msa,
            16_515_902_271_904_283_283,
            7_581_449_335_854_931_913,
        ),
        (
            Kernel::Gibbs,
            512_623_548_151_989_161,
            7_040_016_920_039_837_415,
        ),
    ];
    each_kernel(|kernel| {
        let Some(sampler) = open(kernel) else { return };
        let dev = MetalDevice::open(0).unwrap();
        let (_, unit, wide) = pinned.into_iter().find(|p| p.0 == kernel).unwrap();
        let direct = |graph: &IsingGraph| {
            fingerprint(&sample_ising(&dev, graph, &params(8, 64, 3), kernel).unwrap())
        };
        if gpu.as_deref() == Some(PINNED_GPU) {
            assert_eq!(
                (direct(&mixed_ring()), direct(&quarter_mixed_ring())),
                (unit, wide),
                "{kernel:?}: a single-job batch changed its reads"
            );
        } else {
            #[expect(clippy::print_stderr, reason = "the skip is reported, not silent")]
            {
                eprintln!(
                    "skipping the pinned single-job fingerprints: they were taken on \
                     {PINNED_GPU}, this device is {gpu:?}"
                );
            }
        }
        let graph = mixed_ring();
        let jobs = vec![job("scored", graph.clone(), params(8, 64, 3), None)];
        let results = stream(&sampler, jobs, &CancelToken::default(), || {});
        assert_eq!(results.len(), 1);
        let StreamOutcome::Completed(Ok(reads)) = &results[0].outcome else {
            panic!("{kernel:?}: job did not complete with reads");
        };
        assert_eq!(reads.len(), 8, "{kernel:?}");
        for read in reads {
            assert_eq!(read.spins.len(), graph.num_nodes(), "{kernel:?}");
            assert!(
                read.spins.iter().all(|&s| s == -1 || s == 1),
                "{kernel:?}: spin outside {{-1, +1}}: {:?}",
                read.spins
            );
            let host = energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
            assert_eq!(
                read.energy_milli, host,
                "{kernel:?}: energy is not the host score"
            );
        }
    });
}

#[test]
fn alternating_int8_and_wide_jobs_keep_exact_scores_and_wide_samples() {
    let Some(dev) = (MetalDevice::device_count() > 0).then(|| MetalDevice::open(0).unwrap()) else {
        return;
    };
    for kernel in [Kernel::Sa, Kernel::Gibbs] {
        let Some(sampler) = open(kernel) else { return };
        let graphs: Vec<_> = (0..8)
            .map(|i| {
                let mut graph = ring(16);
                if i % 2 == 1 {
                    graph.h[0] = 0.125;
                    graph.j[0] = -0.5;
                }
                graph
            })
            .collect();
        let jobs = graphs
            .iter()
            .enumerate()
            .map(|(i, graph)| {
                job(
                    &format!("job-{i}"),
                    graph.clone(),
                    params(8, 64, i as u64 + 17),
                    None,
                )
            })
            .collect();
        let results = stream(&sampler, jobs, &CancelToken::default(), || {});
        assert_eq!(results.len(), graphs.len(), "{kernel:?}");
        let mut seen = [false; 8];
        for result in results {
            let id = id_of(&result);
            let i: usize = id.strip_prefix("job-").unwrap().parse().unwrap();
            assert!(!seen[i], "{kernel:?}: duplicate {id}");
            seen[i] = true;
            let StreamOutcome::Completed(Ok(reads)) = result.outcome else {
                panic!("{kernel:?}: {id} did not complete with reads");
            };
            assert_eq!(reads.len(), 8, "{kernel:?}: {id}");
            for read in &reads {
                assert_eq!(
                    read.energy_milli,
                    energy_milli(&read.spins, &graphs[i].h, &graphs[i].j, &graphs[i].edges),
                    "{kernel:?}: {id}"
                );
            }
            if i % 2 == 1 {
                let direct =
                    sample_ising(&dev, &graphs[i], &params(8, 64, i as u64 + 17), kernel).unwrap();
                assert_eq!(reads, direct, "{kernel:?}: {id}");
            }
        }
        assert!(seen.into_iter().all(|present| present), "{kernel:?}");
    }
}

/// A complete model of `n` nodes on the Int32 grid: couplings and fields
/// of three milli magnitudes with alternating signs.
fn complete_int32(n: usize) -> IsingGraph {
    const COUPLINGS: [f64; 3] = [1.3, 0.127, 2.0];
    const FIELDS: [f64; 3] = [0.5, 0.0, 0.75];
    let sign = |k: usize| if k.is_multiple_of(2) { 1.0 } else { -1.0 };
    let mut edges = Vec::new();
    let mut j = Vec::new();
    for u in 0..n {
        for v in u + 1..n {
            let k = u * 13 + v * 5;
            edges.push((u, v));
            j.push(sign(k) * COUPLINGS[(k / 2) % 3]);
        }
    }
    let h = (0..n).map(|i| sign(i) * FIELDS[(i / 2) % 3]).collect();
    IsingGraph::new(h, j, edges)
}

/// Check dense Int32 models at 200 nodes, or 1,000 with `long-tests`.
/// Each streamed job must match `sample_ising` with the same seed.
/// Check every returned energy against the host score.
fn complete_model_runs_dense_in_the_stream(nodes: usize) {
    let graph = complete_int32(nodes);
    each_kernel(|kernel| {
        let Some(sampler) = open(kernel) else { return };
        let jobs = (0..2)
            .map(|i| {
                job(
                    &format!("dense-{i}"),
                    graph.clone(),
                    params(64, 64, i + 41),
                    None,
                )
            })
            .collect();
        let results = stream(&sampler, jobs, &CancelToken::default(), || {});
        assert_eq!(results.len(), 2, "{kernel:?}");
        let dev = MetalDevice::open(0).unwrap();
        for result in results {
            let id = id_of(&result);
            let seed: u64 = id.strip_prefix("dense-").unwrap().parse().unwrap();
            let reads = match result.outcome {
                StreamOutcome::Completed(Ok(reads)) => reads,
                StreamOutcome::Completed(Err(error)) => {
                    panic!("{kernel:?}: {id} failed: {error:?}")
                }
                StreamOutcome::Cancelled => panic!("{kernel:?}: {id} cancelled"),
            };
            assert_eq!(reads.len(), 64, "{kernel:?}: {id}");
            for read in &reads {
                assert_eq!(
                    read.energy_milli,
                    energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges),
                    "{kernel:?}: {id}"
                );
            }
            let direct = sample_ising(&dev, &graph, &params(64, 64, seed + 41), kernel).unwrap();
            assert_eq!(reads, direct, "{kernel:?}: {id}");
        }
    });
}

#[test]
fn a_small_complete_model_runs_dense_in_the_stream() {
    complete_model_runs_dense_in_the_stream(200);
}

#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "over 30 s in a debug build: run with --features long-tests"
)]
fn a_complete_model_runs_dense_in_the_stream() {
    complete_model_runs_dense_in_the_stream(1_000);
}

/// The exact minimum energy of `graph`, in milli, by enumeration.
fn ground_milli(graph: &IsingGraph) -> i64 {
    let n = graph.num_nodes();
    (0..1_u32 << n)
        .map(|bits| {
            let spins: Vec<i8> = (0..n)
                .map(|i| if bits >> i & 1 == 1 { -1 } else { 1 })
                .collect();
            energy_milli(&spins, &graph.h, &graph.j, &graph.edges)
        })
        .min()
        .expect("a model of at least one node")
}

/// One stream, jobs on two ladders: the odd jobs run the hot range
/// `(1e-4, 2e-4)`, the even jobs the range derived from the model. Each
/// problem of a shared dispatch runs its own ladder, so the derived jobs end
/// far colder than the hot jobs, and one dispatch holds both ladders.
/// The unit ring runs the plain kernels, the quarter ring the wide
/// Metropolis (SA, MSA) and wide heat-bath (Gibbs) kernels. The ring has 16
/// spins: SA and Gibbs route a 12-spin ring to dense-matrix storage, which
/// runs one problem per dispatch. The public multi-spin stream, which has
/// no neural engine route, repeats the quarter case on a 12-spin ring, which
/// the multi-spin kernel keeps on sparse rows: its weighted jobs take the
/// resident runner's fallback, which must put both ladders in one
/// dispatch. Both streams form their batches on the calling thread, so a
/// subscriber scoped to that thread and this test captures each `prepared
/// batch` or `prepared fallback batch` line, apart from every other test's
/// log.
#[test]
fn stream_runs_each_job_on_its_own_ladder() {
    use quip_solver_metal::streaming::{run_stream, StallPolicy};

    /// Appends to one run's own log.
    #[derive(Clone)]
    struct ScopedLog(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for ScopedLog {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    const JOBS: usize = 12;
    const SPINS: usize = 16;
    let Ok(device) = MetalDevice::open(0) else {
        return;
    };
    let quarter = |spins| {
        let mut graph = ring(spins);
        graph.j.iter_mut().for_each(|j| *j = -0.25);
        graph
    };
    // The last case runs through the public multi-spin stream.
    for (kernel, graph, public) in [
        (Kernel::Sa, ring(SPINS), false),
        (Kernel::Msa, ring(SPINS), false),
        (Kernel::Gibbs, ring(SPINS), false),
        (Kernel::Sa, quarter(SPINS), false),
        (Kernel::Msa, quarter(SPINS), false),
        (Kernel::Gibbs, quarter(SPINS), false),
        (Kernel::Msa, quarter(12), true),
    ] {
        let log = ScopedLog(Arc::default());
        let ground = ground_milli(&graph);
        let (job_tx, job_rx) = tokio::sync::mpsc::channel(JOBS);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(JOBS);
        for id in 0..JOBS {
            let mut params = params(64, 256, id as u64 + 1);
            if id % 2 == 1 {
                params.beta_range = Some((1e-4, 2e-4));
            }
            job_tx
                .try_send(job(&id.to_string(), graph.clone(), params, None))
                .unwrap();
        }
        drop(job_tx);
        let gov = UtilGovernor::start(0, 100, false);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::DEBUG)
            .with_writer({
                let log = log.clone();
                move || log.clone()
            })
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            if public {
                let device = MetalDevice::open(0).expect("device 0 opened above");
                MetalSampler::new(device, gov, kernel).sample_stream(
                    job_rx,
                    out_tx,
                    CancelToken::default(),
                );
            } else {
                run_stream(
                    &device,
                    kernel,
                    job_rx,
                    &out_tx,
                    &gov,
                    &CancelToken::default(),
                    StallPolicy::default(),
                );
            }
        });
        // Energy sum and read count: [derived range, hot range].
        let mut sum = [0_i64; 2];
        let mut count = [0_i64; 2];
        let mut outcomes = [0_usize; JOBS];
        while let Some(result) = out_rx.blocking_recv() {
            let id: usize = id_of(&result).parse().unwrap();
            outcomes[id] += 1;
            let StreamOutcome::Completed(Ok(reads)) = result.outcome else {
                panic!("{kernel:?}: job {id} did not complete");
            };
            assert_eq!(reads.len(), 64, "{kernel:?}: job {id}");
            for read in reads {
                assert_eq!(
                    read.energy_milli,
                    energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges),
                    "{kernel:?}: job {id}"
                );
                sum[id % 2] += read.energy_milli;
                count[id % 2] += 1;
            }
        }
        assert_eq!(outcomes, [1; JOBS], "{kernel:?}: one outcome per job");
        assert_eq!(count, [6 * 64, 6 * 64], "{kernel:?}: every job must report");
        let derived = sum[0] / count[0];
        let hot = sum[1] / count[1];
        assert!(
            hot - derived > -ground / 12,
            "{kernel:?}: derived-range mean {derived}, hot-range mean {hot}, ground {ground}"
        );
        let log = String::from_utf8_lossy(
            &log.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
        .into_owned();
        let dispatch = if public {
            "prepared fallback batch"
        } else {
            "prepared batch"
        };
        assert!(
            log.lines()
                .any(|line| line.contains(dispatch) && line.contains("ladders=2")),
            "{kernel:?}: no dispatch held both ladders:\n{log}"
        );
    }
}
