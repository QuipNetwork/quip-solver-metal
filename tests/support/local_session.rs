// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! A local coordinator session for the family-context fixtures
//! (`flow_session.rs`, `descent_session.rs`).
//!
//! The session reads its token from `QUIP_SESSION_TOKEN`. So that a test
//! neither reads nor changes a developer's token, each test that runs a
//! session runs in a child copy of its test binary whose environment holds
//! only the local test token ([`in_child`]). The socket lives under
//! `CARGO_TARGET_TMPDIR`. [`scratch_socket`] gives a path there to a driver
//! that binds its own socket. `tests/msa_descent.rs` owns the bind test.

use quip_solver_core::quip_proto::v1::{
    coord_msg, miner_msg,
    miner_service_server::{MinerService, MinerServiceServer},
    Configure, CoordMsg, Job, MinerMsg, Shutdown, Welcome,
};
use quip_solver_core::{BackendIdentity, CommonArgs, Sampler};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::wrappers::{ReceiverStream, UnixListenerStream};
use tonic::{Request, Response, Status, Streaming};

/// Marks the child test process.
const CHILD: &str = "QUIP_LOCAL_SESSION_CHILD";
/// The token of the local coordinator, which checks no credentials.
const TOKEN: &str = "local-test-token";
/// `sun_path` holds 104 bytes on macOS, including the terminating NUL.
const MAX_SOCKET_PATH: usize = 103;

/// In the child, return true: the caller runs the test body. In the parent,
/// run `test` alone in a child copy of this binary with a cleared
/// environment that holds only the local token, require it to pass, and
/// return false.
pub(super) fn in_child(test: &str) -> bool {
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env_clear()
        .env(CHILD, "1")
        .env("QUIP_SESSION_TOKEN", TOKEN)
        .status()
        .unwrap();
    assert!(
        status.success(),
        "{test} failed in its child process: {status}"
    );
    false
}

/// Sends every job after the first job request, and shuts the session down
/// once the miner has rejected all of them.
struct Coordinator(Vec<Job>);

#[tonic::async_trait]
impl MinerService for Coordinator {
    type SessionStream = ReceiverStream<Result<CoordMsg, Status>>;
    async fn session(
        &self,
        request: Request<Streaming<MinerMsg>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let (tx, rx) = mpsc::channel(16);
        let jobs = self.0.clone();
        let mut inbound = request.into_inner();
        tokio::spawn(async move {
            let send = |msg| tx.send(Ok(CoordMsg { msg: Some(msg) }));
            assert!(matches!(
                inbound.message().await.unwrap().unwrap().msg,
                Some(miner_msg::Msg::Hello(_))
            ));
            send(coord_msg::Msg::Welcome(Welcome {
                protocol_version: quip_solver_core::quip_protocol::session::PROTOCOL_VERSION,
            }))
            .await
            .unwrap();
            send(coord_msg::Msg::Configure(Configure {
                queue_depth: 2,
                idle_timeout_s: 60,
                heartbeat_s: 15,
                reconnect_window_s: 0,
                backend_toml: String::new(),
                ..Default::default()
            }))
            .await
            .unwrap();
            let mut dispatched = false;
            let mut rejects = 0;
            while let Some(frame) = inbound.message().await.unwrap() {
                match frame.msg {
                    Some(miner_msg::Msg::JobRequest(_)) if !dispatched => {
                        for job in &jobs {
                            send(coord_msg::Msg::Job(job.clone())).await.unwrap();
                        }
                        dispatched = true;
                    }
                    Some(miner_msg::Msg::Reject(_)) => {
                        rejects += 1;
                        if rejects == jobs.len() {
                            send(coord_msg::Msg::Shutdown(Shutdown { grace_ms: 1000 }))
                                .await
                                .unwrap();
                        }
                    }
                    _ => {}
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

/// Aborts the coordinator task when dropped, on every exit path.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Removes a fallback socket in the scratch root when dropped, on every exit
/// path. A socket inside the temporary directory goes with the directory.
#[derive(Debug)]
pub(super) struct RemoveOnDrop(Option<PathBuf>);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            // The socket file may already have been removed before drop.
            if let Err(error) = std::fs::remove_file(path) {
                assert!(
                    error.kind() == std::io::ErrorKind::NotFound || std::thread::panicking(),
                    "remove {}: {error}",
                    path.display()
                );
            }
        }
    }
}

/// Bind a listener at `path`. Only after the bind succeeds does the returned
/// guard own a fallback socket in `root`, so a failed bind never unlinks a
/// socket that another listener owns.
pub(super) fn bind_socket(
    root: &Path,
    path: &Path,
) -> std::io::Result<(std::os::unix::net::UnixListener, RemoveOnDrop)> {
    let listener = std::os::unix::net::UnixListener::bind(path)?;
    let guard = RemoveOnDrop((path.parent() == Some(root)).then(|| path.to_path_buf()));
    listener.set_nonblocking(true)?;
    Ok((listener, guard))
}

/// A coordinator socket address under `CARGO_TARGET_TMPDIR` for a driver
/// that binds the socket itself. The name holds `name`, the process, and a
/// call count, so concurrent tests never share a path. A stale file from an
/// earlier run is removed.
pub(super) fn scratch_socket(name: &str) -> String {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let root = Path::new(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(root).unwrap();
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let path = root.join(format!("{name}-{}-{call}.sock", std::process::id()));
    assert!(
        path.as_os_str().len() <= MAX_SOCKET_PATH,
        "socket path too long: {}",
        path.display()
    );
    if let Err(error) = std::fs::remove_file(&path) {
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::NotFound,
            "{}",
            path.display()
        );
    }
    format!("unix://{}", path.display())
}

/// A socket path under `directory`. A path past the `sun_path` limit falls
/// back to a short name hashed from the directory, in the scratch root.
fn socket_path(root: &Path, directory: &Path) -> PathBuf {
    use std::hash::{Hash, Hasher};
    let path = directory.join("session.sock");
    if path.as_os_str().len() <= MAX_SOCKET_PATH {
        return path;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    directory.hash(&mut hasher);
    let path = root.join(format!("{:016x}.sock", hasher.finish()));
    assert!(
        path.as_os_str().len() <= MAX_SOCKET_PATH,
        "{}",
        path.display()
    );
    path
}

/// Run one session of `sampler` against a local coordinator that sends
/// `jobs`, and require a clean exit. Call only inside [`in_child`].
pub(super) fn serve<S: Sampler>(
    jobs: Vec<Job>,
    identity: BackendIdentity,
    miner_id: &str,
    sampler: S,
) {
    assert!(
        std::env::var_os(CHILD).is_some(),
        "run a local session only inside in_child"
    );
    assert_eq!(std::env::var("QUIP_SESSION_TOKEN").as_deref(), Ok(TOKEN));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let root = Path::new(env!("CARGO_TARGET_TMPDIR"));
        std::fs::create_dir_all(root).unwrap();
        let directory = tempfile::tempdir_in(root).unwrap();
        let path = socket_path(root, directory.path());
        let (listener, _fallback) = bind_socket(root, &path).unwrap();
        let incoming =
            UnixListenerStream::new(tokio::net::UnixListener::from_std(listener).unwrap());
        let _server = AbortOnDrop(tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(MinerServiceServer::new(Coordinator(jobs)))
                .serve_with_incoming(incoming),
        ));
        let common = CommonArgs {
            quip_coordinator: Some(format!("unix://{}", path.display())),
            miner_id: Some(miner_id.into()),
            capabilities: false,
            solve: false,
            check: false,
            log_level: "error".into(),
            sweeps_per_beta: None,
        };
        let run = tokio::task::spawn_blocking(move || {
            quip_solver_core::run_code(identity, &common, || Ok(sampler))
        });
        let exit = tokio::time::timeout(Duration::from_secs(2), run)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(exit, quip_solver_core::ExitCode::Clean);
    });
}
