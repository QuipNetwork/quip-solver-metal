//! Protocol conformance: spawn SA, multi-spin SA and Gibbs miners against
//! quip-solver-conformance's scripted driver.
//!
//! Metal GPU tests: needs a real device (Apple Silicon).

use quip_solver_conformance::driver::{
    drive_miner, drive_miner_bad_configure, drive_miner_bad_welcome, DriverReport, Terminal,
    CONFIGURED_SWEEPS, GIBBS_SWEEP_MULTIPLIER,
};
use quip_solver_core::quip_proto::v1::RejectReason;
use quip_solver_metal::sampler::MSA_SPARSE_MAX_DEG;
use std::process::Command;

/// The jobs the driver expects a `Result` for, and the only ones a
/// conformant miner may answer with one. `job-seeded` carries warm-start
/// states, which this miner ignores and answers cold. The three `job-ladder`
/// jobs run on the session range, their own range, and a linear schedule.
const SOLVABLE_JOBS: [&[u8]; 8] = [
    b"job-1",
    b"job-2",
    b"job-hash",
    b"job-sparse",
    b"job-seeded",
    b"job-ladder-default",
    b"job-ladder",
    b"job-ladder-linear",
];

/// Grade one driven session against every axis of the miner protocol.
///
/// Per-axis assertions ahead of the driver's composite `is_conformant()`: a
/// bare composite failure says "not conformant" without saying which rule
/// broke. `expected_meta_sweeps` states this test's own expectation —
/// [`CONFIGURED_SWEEPS`] for SA and MSA, doubled for Gibbs — and is cross-checked
/// against the driver's derivation so a miner advertising the wrong
/// algorithm cannot make both sides agree by accident.
fn assert_conformant(
    bin: &str,
    report: &DriverReport,
    expected_meta_sweeps: u32,
    supports_leases: bool,
) {
    // Handshake: Hello -> Welcome -> Configure -> Ready (SPEC.md
    // "Handshake"). Dispatch stays blocked until `Ready`.
    assert!(report.handshake_ok, "{bin}: handshake failed");
    assert!(report.ready_received, "{bin}: no Ready after Configure");

    // Credits: the miner grants a first batch, then returns one per terminal
    // outcome. A zero grant would deadlock dispatch ("Credits").
    assert!(
        !report.job_request_credits.is_empty(),
        "{bin}: miner granted no credits"
    );
    assert!(
        report.job_request_credits.iter().all(|&c| c > 0),
        "{bin}: zero-credit JobRequest: {:?}",
        report.job_request_credits
    );

    // Results: one per solvable job (job-1, job-2, job-hash, job-sparse and
    // the ladder jobs), no unexpected ones, each carrying solutions and a SamplerMeta whose
    // reported energy survives the driver's own re-score and whose sweeps
    // echo the resolved budget ("Servicing a job").
    for id in SOLVABLE_JOBS {
        assert!(
            report.results.iter().any(|r| r.job_id == id),
            "{bin}: missing Result for {}: {:?}",
            String::from_utf8_lossy(id),
            report.result_job_ids()
        );
    }
    for r in &report.results {
        assert!(
            SOLVABLE_JOBS.iter().any(|id| r.job_id == *id),
            "{bin}: unexpected Result for {:?}",
            r.job_id
        );
        assert!(
            !r.solution_energies_milli.is_empty(),
            "{bin}: result {:?} carried no solutions",
            r.job_id
        );
        assert!(r.meta_present, "{bin}: result {:?} had no meta", r.job_id);
        assert_eq!(
            r.meta_sweeps, expected_meta_sweeps,
            "{bin}: result {:?} meta.sweeps did not echo the resolved budget",
            r.job_id
        );
    }
    assert_eq!(
        report.expected_meta_sweeps(),
        expected_meta_sweeps,
        "{bin}: the driver derives a different sweep expectation from the \
         advertised algorithm than this test states"
    );
    assert!(
        report.energies_rescore_clean(),
        "{bin}: a reported energy did not survive the driver's re-score"
    );

    // Reject reasons: each drives a different coordinator response, so the
    // reason must be right, not merely present ("Servicing a job" table).
    for (job_id, reason) in [
        (&b"job-bad-h"[..], RejectReason::Malformed),
        (&b"job-bad-j"[..], RejectReason::Malformed),
        (&b"job-gate"[..], RejectReason::UnsupportedKind),
        (&b"job-old"[..], RejectReason::Expired),
    ] {
        assert!(
            report.has_reject(job_id, reason),
            "{bin}: missing {reason:?} reject for {}: {:?}",
            String::from_utf8_lossy(job_id),
            report.rejects
        );
    }

    // Salt leases (SPEC.md "Generated jobs"). Lease-capable binaries advertise
    // ISING_GENERATE, so the driver runs its lease scenario and grades it;
    // `quip-metal-msa-descent` intentionally declines leases.
    if supports_leases {
        let lease = report
            .lease
            .as_ref()
            .unwrap_or_else(|| panic!("{bin}: the driver ran no lease scenario"));
        assert!(
            report.lease_conformant(),
            "{bin}: lease not conformant: {lease:?}"
        );
    } else {
        assert!(
            report.lease.is_none(),
            "{bin}: unexpected lease scenario on non-lease binary"
        );
    }

    // Cancel and Ping are each acknowledged with a Status ("Control-plane
    // pushes"); live cancellation is honoured (no Result/Reject for the
    // cancelled watermark); GetCapabilities answers with the same identity
    // Hello advertised.
    assert!(report.cancel_acked, "{bin}: Cancel not acked with Status");
    assert!(report.ping_acked, "{bin}: Ping not acked with Status");
    assert!(
        report.live_cancel_conformant(),
        "{bin}: live cancellation not honoured"
    );
    assert!(
        report.capabilities_conformant(),
        "{bin}: Capabilities disagrees with the Hello identity"
    );

    // Beta ladder (protocol 3): a later Configure sets the session range
    // (0.5, 4.0) and a job overrides it with (0.25, 8.0). A reversed range
    // (4.0, 0.5) and schedule kind 99 are MALFORMED, and an empty Configure
    // clears the range again without a second Ready or JobRequest.
    assert!(
        report.speaks_beta_ladder(),
        "{bin}: Hello does not advertise protocol 3"
    );
    assert!(
        report.ladder_conformant(),
        "{bin}: beta ladder not conformant: results {:?}, rejects {:?}",
        report.result_job_ids(),
        report.rejects
    );

    // Every dispatched job refunds exactly one credit, however it ends.
    assert!(
        report.credit_ledger_balanced(),
        "{bin}: credit ledger unbalanced: dispatched {}, refunded {}",
        report.jobs_dispatched,
        report.credits_refunded()
    );

    // Shutdown drains in-flight results, closes the stream cleanly with no
    // phase timing out, and exits 0 ("Exit codes").
    assert_eq!(
        report.terminal,
        Terminal::Closed,
        "{bin}: stream did not end cleanly"
    );
    assert!(
        report.timed_out_phases.is_empty(),
        "{bin}: phases timed out: {:?}",
        report.timed_out_phases
    );
    assert_eq!(report.exit_code, 0, "{bin}: clean shutdown expected");

    // The reference composite verdict. Algorithm-aware since
    // quip-solver-conformance 0.0.1-rc1, so a Gibbs miner passes it too.
    assert!(
        report.is_conformant(),
        "{bin}: not conformant per the reference verdict:\n{}",
        report.summary()
    );
}

/// The path of `bin`, which Cargo builds in the profile of this test.
fn bin_path(bin: &str) -> &'static str {
    match bin {
        "quip-metal-sa" => env!("CARGO_BIN_EXE_quip-metal-sa"),
        "quip-metal-gibbs" => env!("CARGO_BIN_EXE_quip-metal-gibbs"),
        "quip-metal-msa" => env!("CARGO_BIN_EXE_quip-metal-msa"),
        "quip-metal-msa-descent" => env!("CARGO_BIN_EXE_quip-metal-msa-descent"),
        other => panic!("no binary {other}"),
    }
}

/// `sun_path` holds 104 bytes on macOS, including the terminating NUL.
const MAX_SOCKET_PATH: usize = 103;

/// A coordinator socket under `/tmp`, unique to this process, binary and
/// script. `CARGO_TARGET_TMPDIR` sits under the build directory, which on a CI
/// runner is long enough to pass the `sun_path` limit. The name drops the
/// `quip-metal-` prefix, and a stale file from an earlier run is removed.
fn socket(bin: &str, script: &str) -> String {
    let root = std::path::Path::new("/tmp");
    let short = match bin {
        "quip-metal-msa-descent" => "msad",
        other => other.strip_prefix("quip-metal-").unwrap_or(other),
    };
    let path = root.join(format!("{short}-{script}-{}.sock", std::process::id()));
    assert!(
        path.as_os_str().len() <= MAX_SOCKET_PATH,
        "socket path too long: {}",
        path.display()
    );
    let _ = std::fs::remove_file(&path);
    format!("unix://{}", path.display())
}

/// Drive the full session script, then the two refusal scripts: a version 2
/// `Welcome` and a `Configure` with a reversed beta range each end in `Fatal`
/// and exit 64, and the bad `Configure` gets no `Ready`.
async fn assert_session_conformant(bin: &str, expected_meta_sweeps: u32, supports_leases: bool) {
    let miner = bin_path(bin);
    let report = drive_miner(miner, &socket(bin, "conf")).await;
    assert_conformant(bin, &report, expected_meta_sweeps, supports_leases);

    let report = drive_miner_bad_welcome(miner, &socket(bin, "welcome")).await;
    assert!(
        report.bad_welcome_conformant(),
        "{bin}: a version 2 Welcome must end in Fatal and exit 64:\n{}",
        report.summary()
    );
    let report = drive_miner_bad_configure(miner, &socket(bin, "configure")).await;
    assert!(
        report.bad_configure_conformant(),
        "{bin}: a reversed Configure range must end in Fatal and exit 64:\n{}",
        report.summary()
    );
}

/// Every kernel binary passes the session script. MSA always screens, but
/// `StreamResult` has no completed-sweeps field: the session builds
/// `SamplerMeta` from the requested budget even when the resident runner
/// returns probe reads, so MSA keeps the exact metadata contract. Gibbs
/// echoes the sweep budget times its multiplier.
#[tokio::test]
async fn every_kernel_passes_session_conformance() {
    for (bin, expected_meta_sweeps, supports_leases) in [
        ("quip-metal-sa", CONFIGURED_SWEEPS, true),
        (
            "quip-metal-gibbs",
            CONFIGURED_SWEEPS * GIBBS_SWEEP_MULTIPLIER,
            true,
        ),
        ("quip-metal-msa", CONFIGURED_SWEEPS, true),
        ("quip-metal-msa-descent", CONFIGURED_SWEEPS, false),
    ] {
        assert_session_conformant(bin, expected_meta_sweeps, supports_leases).await;
    }
}

#[test]
fn capabilities_and_version_and_check() {
    // Per binary: algorithm, lease support, and advertised degree limit.
    for (bin, algo, supports_leases, degree) in [
        ("quip-metal-sa", "sa", true, MSA_SPARSE_MAX_DEG),
        ("quip-metal-msa", "msa", true, 0),
        ("quip-metal-msa-descent", "msa", false, 0),
        ("quip-metal-gibbs", "gibbs", true, MSA_SPARSE_MAX_DEG),
    ] {
        let (field, resolution) = (268_435_000, 1);
        let path = bin_path(bin);

        let out = Command::new(path).arg("--capabilities").output().unwrap();
        assert!(out.status.success(), "{bin} --capabilities failed");
        let s = String::from_utf8(out.stdout).unwrap();
        assert!(s.contains("\"backend\":\"metal\""), "{bin}: {s}");
        assert!(
            s.contains(&format!("\"algorithm\":\"{algo}\"")),
            "{bin}: {s}"
        );
        assert!(s.contains("\"protocolVersion\":3"), "{bin}: {s}");
        assert_eq!(
            s.contains("\"ISING_GENERATE\""),
            supports_leases,
            "{bin}: {s}"
        );
        let caps: serde_json::Value = serde_json::from_str(&s).unwrap();
        for feature in ["linear-schedule", "exact-coefficients"] {
            assert!(
                caps["features"]
                    .as_array()
                    .is_some_and(|f| f.iter().any(|f| f == feature)),
                "{bin} lacks {feature}: {caps}"
            );
        }
        assert_eq!(caps["maxDegree"], degree, "{bin}: {caps}");
        assert_eq!(caps["maxLocalFieldMilli"], field, "{bin}: {caps}");
        assert_eq!(caps["exactResolutionMilli"], resolution, "{bin}: {caps}");

        let out = Command::new(path).arg("--version").output().unwrap();
        assert!(out.status.success());
        let version = String::from_utf8(out.stdout).unwrap();
        assert!(
            version.trim_end().ends_with("protocol 3"),
            "{bin}: --version must end with protocol 3: {version}"
        );

        // --check opens the GPU and compiles kernels; an out-of-range device
        // exits nonzero cleanly (headless open failure).
        let status = Command::new(path)
            .arg("--check")
            .arg("--device")
            .arg("0")
            .status();
        assert!(
            status.unwrap().success(),
            "{bin} --check must succeed when a GPU is present"
        );
        let bad_dev = Command::new(path)
            .arg("--check")
            .arg("--device")
            .arg("9999")
            .output()
            .unwrap();
        assert!(
            !bad_dev.status.success(),
            "{bin} --check --device 9999 must fail cleanly"
        );
    }
}

/// The core must reject an unknown `--log-level` before doing anything else.
/// In `quip-solver-core` 0.0.0 the validation moved from `logging::init`
/// (exit 64) into `CommonArgs` itself — a clap `PossibleValuesParser` — so a
/// bad level is a usage error (exit 2) and capabilities are never printed.
///
/// This crate installs a subscriber of its own, but that one does not validate
/// the level, so the check still detects a stale core: a core without the
/// value parser would print capabilities and exit 0 here.
#[test]
fn invalid_log_level_is_a_usage_error() {
    for bin in [
        "quip-metal-sa",
        "quip-metal-gibbs",
        "quip-metal-msa",
        "quip-metal-msa-descent",
    ]
    .map(bin_path)
    {
        let out = Command::new(bin)
            .arg("--capabilities")
            .arg("--log-level")
            .arg("bogus")
            .env("QUIP_SESSION_TOKEN", "tok")
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "{bin}: an unknown --log-level must be a clap usage error (got {:?}, stdout={}, stderr={})",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("bogus"),
            "{bin}: stderr must name the bad level, got {stderr}"
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).is_empty(),
            "{bin}: capabilities must not print on a bad --log-level"
        );
    }
}
