//! Startup calibration on random salts, local completions, and held-out winners.

use super::device::{ClusterDevice, ClusterParams, Watch};
use super::learn::{holdout, Predictor, RoundLengths, ScreenRow, ShapeEvidence, Statistics, GATES};
use super::sampler::{
    cluster_params, prescreen_enabled, save_calibration, screen_reads, screen_stages,
    statistics_key, OTSUKA_WEIGHTS, SCREEN_SEED_MIX,
};
use super::structure::{Structure, DEFAULT_WEIGHTS};
use super::{Model, PreparedGraph};
use crate::capacity::DeviceLimits;
use quip_solver_core::ising_generators::descriptor::{admit, params_digest, AdvertisedLimits};
use quip_solver_core::ising_generators::family::{admit_topology, generate_instance, BaseTopology};
use quip_solver_core::ising_generators::ice::TWISTED_DIMER_V1;
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::SampleParams;
use std::fmt::Write as _;
use std::io::Write as _;
use std::time::Instant;

/// One winning qblock of a replay file.
pub struct Winner {
    pub qblock: u64,
    pub energy: i64,
    pub target: i64,
    pub nonce: [u8; 32],
}

/// A replay file: the family parameters, the topology, and the winners.
pub struct Replay {
    pub params: Vec<u8>,
    pub topology: BaseTopology,
    pub winners: Vec<Winner>,
}

fn hex(h: &str) -> Option<Vec<u8>> {
    if !h.len().is_multiple_of(2) {
        return None;
    }
    (0..h.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(h.get(i..i + 2)?, 16).ok())
        .collect()
}

impl Replay {
    /// Parse a replay file: a `params <hex>` line, a `nodes` line, an
    /// `edges` line of `u,v` pairs, and one
    /// `block <id> <winning energy> <target> <nonce hex>` line per qblock.
    ///
    /// # Errors
    /// The first line that does not parse, or a topology that does not build.
    pub fn parse(text: &str) -> Result<Self, String> {
        let (mut params, mut nodes, mut edges, mut winners) = (vec![], vec![], vec![], vec![]);
        for (number, line) in text.lines().enumerate() {
            let bad = || {
                format!(
                    "replay line {}: {}",
                    number + 1,
                    line.get(..60).unwrap_or(line)
                )
            };
            let mut words = line.split_whitespace();
            match words.next() {
                Some("params") => params = words.next().and_then(hex).ok_or_else(bad)?,
                Some("nodes") => {
                    nodes = words
                        .map(|w| w.parse::<u32>().map_err(|_| bad()))
                        .collect::<Result<_, _>>()?;
                }
                Some("edges") => {
                    edges = words
                        .map(|w| {
                            let (u, v) = w.split_once(',').ok_or_else(bad)?;
                            Ok((u.parse().map_err(|_| bad())?, v.parse().map_err(|_| bad())?))
                        })
                        .collect::<Result<_, String>>()?;
                }
                Some("block") => {
                    let f: Vec<&str> = words.collect();
                    let [id, energy, target, nonce] = f.as_slice() else {
                        return Err(bad());
                    };
                    winners.push(Winner {
                        qblock: id.parse().map_err(|_| bad())?,
                        energy: energy.parse().map_err(|_| bad())?,
                        target: target.parse().map_err(|_| bad())?,
                        nonce: hex(nonce).and_then(|n| n.try_into().ok()).ok_or_else(bad)?,
                    });
                }
                _ => {}
            }
        }
        let topology = BaseTopology::new(nodes, &edges).map_err(|e| format!("topology: {e:?}"))?;
        Ok(Self {
            params,
            topology,
            winners,
        })
    }

    /// The instance of each nonce, in order.
    fn instances(&self, nonces: &[[u8; 32]]) -> Result<Vec<Instance>, String> {
        let contracts = [TWISTED_DIMER_V1];
        let admitted = admit(
            &contracts,
            TWISTED_DIMER_V1.family_id.as_bytes(),
            TWISTED_DIMER_V1.revision,
            &self.params,
            &params_digest(&self.params),
        )
        .map_err(|e| format!("family parameters: {e:?}"))?;
        let bounds = admit_topology(
            &admitted,
            &self.topology,
            self.topology.order_digest(),
            &AdvertisedLimits::default(),
        )
        .map_err(|e| format!("topology admission: {e:?}"))?;
        nonces
            .iter()
            .map(|&nonce| {
                generate_instance(&admitted, &self.topology, &bounds, nonce)
                    .map_err(|e| format!("instance: {e:?}"))
            })
            .collect()
    }
}

/// Calibration budgets. Screen scores use one seed per salt, as live mining does.
pub struct Options {
    pub randoms: usize,
    /// Ordinary salts solved to completion with every gate disabled.
    pub anneals: usize,
    /// Read-only JSON RPC endpoint.
    pub rpc: String,
    /// Optional saved qblock records, including submitted_at block numbers.
    pub qblocks: Option<String>,
}

fn random_nonce(i: u64) -> [u8; 32] {
    let mut nonce = [0_u8; 32];
    let mut x = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xca1b_0000_0000_0000;
    for chunk in nonce.chunks_mut(8) {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    nonce
}

pub(super) fn live_params() -> Result<ClusterParams, String> {
    let adapt = crate::METAL_OTSUKA_ADAPT;
    cluster_params(&SampleParams {
        num_reads: adapt.min_reads as usize,
        num_sweeps: adapt.min_sweeps as usize,
        seed: 0xca11_b8a7_e000_0000,
        ..SampleParams::default()
    })
    .map_err(str::to_owned)
}

struct Calibrator<'a> {
    device: &'a ClusterDevice,
    limits: DeviceLimits,
    deep: ClusterParams,
}

impl Calibrator<'_> {
    fn prepare(&self, instance: &Instance) -> Result<PreparedGraph, String> {
        PreparedGraph::from_lease(
            instance,
            &TWISTED_DIMER_V1,
            OTSUKA_WEIGHTS,
            &self.limits,
            self.deep.anneals,
        )
        .map_err(|e| format!("prepare: {e}"))
    }

    fn scores(&self, instance: &Instance, seed: u64) -> Result<([f64; 4], [f64; 4]), String> {
        let mut seconds = [0.0; 4];
        let mut scores = [0.0; 4];
        let started = Instant::now();
        scores[0] = Structure::of(Model {
            h_milli: instance.h(),
            edges: instance.edges(),
            j_milli: instance.j(),
        })
        .score(&DEFAULT_WEIGHTS);
        seconds[0] = started.elapsed().as_secs_f64();
        let prepared = self.prepare(instance)?;
        for (stage, screen) in screen_stages().iter().enumerate() {
            let started = Instant::now();
            let short = ClusterParams {
                sweeps: screen.sweeps,
                anneals: screen_reads(screen).min(self.deep.anneals),
                seed: seed ^ SCREEN_SEED_MIX.wrapping_mul(stage as u64 + 1),
                ..self.deep.clone()
            };
            let spins = self
                .device
                .anneal(&prepared, &short, &|| false)
                .map_err(|e| e.to_string())?;
            let mut energies = spins
                .iter()
                .map(|s| prepared.energy(s).map(|e| e + instance.offset_milli()))
                .collect::<Result<Vec<i64>, _>>()
                .map_err(|e| e.to_string())?;
            energies.sort_unstable();
            scores[stage + 1] = energies[energies.len() / 2] as f64;
            seconds[stage + 1] = started.elapsed().as_secs_f64();
        }
        Ok((scores, seconds))
    }

    fn long_anneal(
        &self,
        instance: &Instance,
        seed: u64,
    ) -> Result<([Option<i64>; 4], i64, f64), String> {
        let prepared = self.prepare(instance)?;
        let seen = std::sync::Mutex::new([None; 4]);
        let check = |index: usize, best: i64| {
            seen.lock().unwrap_or_else(|p| p.into_inner())[index] =
                Some(best + instance.offset_milli());
            false
        };
        let watch = Watch::gates(&GATES, &check);
        let params = ClusterParams {
            seed,
            ..self.deep.clone()
        };
        let started = Instant::now();
        let spins = self
            .device
            .anneal_reporting(&prepared, &params, &|| false, &|_| {}, Some(&watch))
            .map_err(|e| e.to_string())?;
        let seconds = started.elapsed().as_secs_f64();
        let best = spins
            .iter()
            .map(|s| prepared.energy(s).map(|e| e + instance.offset_milli()))
            .collect::<Result<Vec<i64>, _>>()
            .map_err(|e| e.to_string())?
            .into_iter()
            .min()
            .ok_or("no reads")?;
        Ok((
            seen.into_inner().unwrap_or_else(|p| p.into_inner()),
            best,
            seconds,
        ))
    }
}

/// Recheck the saved winning salts when the production device opens.
pub(super) fn prove_shape(
    device: &ClusterDevice,
    replay: &Replay,
) -> Result<ShapeEvidence, String> {
    let calibrator = Calibrator {
        device,
        limits: device.limits(),
        deep: live_params()?,
    };
    let mut repeats = Vec::new();
    for winner in replay.winners.iter().take(3) {
        let instances = replay.instances(&[winner.nonce])?;
        let mut runs = Vec::new();
        for repeat in 0..2 {
            let (_, best, _) =
                calibrator.long_anneal(&instances[0], 0x5a9e_0000 + winner.qblock * 2 + repeat)?;
            runs.push(best);
        }
        repeats.push((winner.energy, runs));
    }
    ShapeEvidence::from_replays(&repeats)
}

/// Calibrate and atomically save statistics only after the job shape passes.
/// Random salts are generated in small batches to bound host memory.
///
/// # Errors
/// Missing chain timing, insufficient samples, shape refusal, or device errors.
pub fn calibrate(
    device: &ClusterDevice,
    replay: &Replay,
    options: &Options,
) -> Result<String, String> {
    if options.randoms < 1024 || options.anneals < 12 || replay.winners.len() < 20 {
        return Err(
            "calibration needs at least 1024 random salts, 12 ordinary long solves, and 20 winners"
                .into(),
        );
    }
    let rounds = chain_timing(&options.rpc, options.qblocks.as_deref())?;
    // Build the shape-proof replay from winner salts held out from the
    // classifier now, so a fault in it ends the run before the long work.
    let selected: Vec<_> = replay
        .winners
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 5 == 0)
        .take(3)
        .map(|(_, w)| w)
        .collect();
    let proof_text = replay.for_winners(&selected);
    let proof_replay = Replay::parse(&proof_text)?;
    let calibrator = Calibrator {
        device,
        limits: device.limits(),
        deep: live_params()?,
    };
    let mut rows = Vec::new();
    let mut costs = [0.0; 4];
    let nonces: Vec<_> = (0..options.randoms as u64).map(random_nonce).collect();
    for (batch, nonces) in nonces.chunks(32).enumerate() {
        let started = Instant::now();
        let instances = replay.instances(nonces)?;
        let generation = started.elapsed().as_secs_f64() / instances.len() as f64;
        for (offset, instance) in instances.iter().enumerate() {
            let index = batch * 32 + offset;
            let (scores, mut seconds) = calibrator.scores(instance, index as u64)?;
            seconds[0] += generation;
            for (cost, took) in costs.iter_mut().zip(seconds) {
                *cost += took;
            }
            rows.push(ScreenRow {
                scores,
                winner: false,
                held_out: index % 5 <= 1,
                evaluation: index % 5 == 0,
            });
        }
    }
    for value in &mut costs {
        *value /= options.randoms as f64;
    }
    for (index, winner) in replay.winners.iter().enumerate() {
        let instances = replay.instances(&[winner.nonce])?;
        let (scores, _) = calibrator.scores(&instances[0], 0x7777_0000 + index as u64)?;
        rows.push(ScreenRow {
            scores,
            winner: true,
            held_out: index % 5 <= 1,
            evaluation: index % 5 == 0,
        });
    }
    let mut ordinary = Vec::new();
    for k in 0..options.anneals {
        let index = k * options.randoms / options.anneals;
        let instances = replay.instances(&[random_nonce(index as u64)])?;
        let mut seed = 0xa11e_0000 + k as u64 * 100;
        // The partition is chosen before the run and guarantees held-out long solves.
        while holdout(seed) != (k % 5 == 0) {
            seed += 1;
        }
        let (seen, best, seconds) = calibrator.long_anneal(&instances[0], seed)?;
        ordinary.push((index, seed, seen, best, seconds));
    }
    let long_seconds = ordinary.iter().map(|r| r.4).sum::<f64>() / ordinary.len() as f64;
    let predictor = Predictor::fit(&rows, costs, long_seconds)?;
    let (prior_brier, brier) = predictor
        .validation_brier()
        .ok_or("classifier not fitted")?;
    if brier >= prior_brier {
        return Err(format!(
            "screen predictor fails held-out validation: Brier {brier:.6}, prior {prior_brier:.6}"
        ));
    }
    let retention = predictor.cascade_validation(&rows, prescreen_enabled());
    let mut statistics = Statistics {
        predictor,
        rounds,
        ..Statistics::default()
    };
    for (index, seed, seen, best, seconds) in ordinary {
        let (scores, _) = statistics
            .predictor
            .selected_scores(rows[index].scores, prescreen_enabled());
        let probability = statistics.predictor.probability(scores);
        statistics.completed(probability, seen, best, seconds, seed, true);
    }
    statistics.shape = Some(prove_shape(device, &proof_replay)?);
    statistics.proof_replay = Some(proof_text);
    let key = statistics_key(
        &replay.params,
        *replay.topology.order_digest(),
        &calibrator.deep,
        device.hardware_id(),
    );
    let mut report = String::new();
    let _ = writeln!(
        report,
        "{} random salts, {} winners, one screen seed per salt",
        options.randoms,
        replay.winners.len()
    );
    let _ = writeln!(
        report,
        "{} ordinary finished solves; mean device time {:.3} s",
        options.anneals, statistics.seconds
    );
    let _ = writeln!(
        report,
        "Classifier sampling prior {:.6}; held-out Brier {:.6}, prior-only {:.6}",
        statistics.predictor.prior, brier, prior_brier
    );
    let _ = writeln!(
        report,
        "Stage seconds {costs:?}; supported random tail has at least 20 held-out observations"
    );
    let _ = writeln!(
        report,
        "Held-out joint retention: {}/{} winners, {}/{} random salts",
        retention.0, retention.1, retention.2, retention.3
    );
    for stage in 0..4 {
        let _ = writeln!(
            report,
            "Stage {stage}: useful after earlier stages {}",
            statistics.predictor.useful((1 << stage) - 1, stage)
        );
    }
    let _ = writeln!(
        report,
        "Finish fit held-out RMSE {:?}; gate RMSE {:?}",
        statistics.finish.validation_rmse(),
        statistics.gates.each_ref().map(|g| g.validation_rmse())
    );
    let _ = writeln!(
        report,
        "Chain target {:.3} s, block {:.3} s, {} training and {} held-out round lengths; survival Brier {:?}",
        statistics.rounds.target_seconds,
        statistics.rounds.block_seconds,
        statistics.rounds.samples.len(),
        statistics.rounds.validation.len(),
        statistics.rounds.validation_brier()
    );
    if let Some(proof) = &statistics.shape {
        let _ = writeln!(
            report,
            "Shape proof on {} held-out winners: mean gap {:.0}, run noise {:.0}",
            proof.salts, proof.mean_gap, proof.noise
        );
    }
    save_calibration(key, statistics)?;
    Ok(report)
}

impl Replay {
    fn for_winners(&self, winners: &[&Winner]) -> String {
        let mut text = String::from("params ");
        for byte in &self.params {
            let _ = write!(text, "{byte:02x}");
        }
        text.push_str("\nnodes");
        for node in self.topology.node_ids() {
            let _ = write!(text, " {node}");
        }
        // `edges` holds dense positions into `node_ids`; the file holds ids.
        text.push_str("\nedges");
        let ids = self.topology.node_ids();
        for &(u, v) in self.topology.edges() {
            let _ = write!(text, " {},{}", ids[u as usize], ids[v as usize]);
        }
        text.push('\n');
        for w in winners {
            let _ = write!(text, "block {} {} {} ", w.qblock, w.energy, w.target);
            for b in w.nonce {
                let _ = write!(text, "{b:02x}");
            }
            text.push('\n');
        }
        text
    }
}

/// Only these read-only methods are admitted by the calibration RPC client.
fn rpc(url: &str, method: &str, params: serde_json::Value) -> Result<serde_json::Value, String> {
    if ![
        "state_call",
        "state_getMetadata",
        "state_getStorage",
        "chain_getFinalizedHead",
        "chain_getHeader",
        "chain_getBlockHash",
    ]
    .contains(&method)
    {
        return Err("calibration RPC method is not read-only".into());
    }
    let body = serde_json::json!({"jsonrpc":"2.0", "id":1, "method":method, "params":params});
    let mut child = std::process::Command::new("curl")
        .args([
            "--silent",
            "--show-error",
            "--fail",
            "--max-time",
            "20",
            "--header",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            "--url",
            url,
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    child
        .stdin
        .take()
        .ok_or("RPC stdin unavailable")?
        .write_all(body.to_string().as_bytes())
        .map_err(|e| e.to_string())?;
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "read-only RPC failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let response: serde_json::Value =
        serde_json::from_slice(&output.stdout).map_err(|e| e.to_string())?;
    if let Some(error) = response.get("error") {
        return Err(format!("{method}: {error}"));
    }
    response
        .get("result")
        .cloned()
        .ok_or_else(|| format!("{method}: missing result"))
}

fn bytes(value: &serde_json::Value) -> Result<Vec<u8>, String> {
    value
        .as_str()
        .and_then(|s| s.strip_prefix("0x"))
        .and_then(hex)
        .ok_or_else(|| "RPC expected hex bytes".into())
}

fn compact(input: &mut &[u8]) -> Option<usize> {
    let first = *input.first()?;
    let count = match first & 3 {
        0 => 1,
        1 => 2,
        2 => 4,
        _ => return None,
    };
    let mut word = [0_u8; 4];
    word[..count].copy_from_slice(input.get(..count)?);
    *input = &input[count..];
    Some((u32::from_le_bytes(word) >> 2) as usize)
}

/// Locate a SCALE constant by its encoded name, then decode its type index and
/// value vector. Ambiguous matches and new metadata versions fail closed.
fn constant(metadata: &[u8], name: &str, width: usize) -> Result<u64, String> {
    if !metadata.starts_with(b"meta")
        || !metadata.get(4).is_some_and(|v| [14, 15, 16].contains(v))
        || name.len() >= 64
    {
        return Err("unsupported runtime metadata".into());
    }
    let mut needle = vec![(name.len() * 4) as u8];
    needle.extend_from_slice(name.as_bytes());
    let mut values = Vec::new();
    for (at, window) in metadata.windows(needle.len()).enumerate() {
        if window != needle {
            continue;
        }
        let mut rest = &metadata[at + needle.len()..];
        if compact(&mut rest).is_none() || compact(&mut rest) != Some(width) || rest.len() < width {
            continue;
        }
        let mut value = [0; 8];
        value[..width].copy_from_slice(&rest[..width]);
        values.push(u64::from_le_bytes(value));
    }
    if values.len() != 1 {
        return Err(format!(
            "runtime constant {name}: expected one unambiguous value"
        ));
    }
    Ok(values[0])
}

/// xxHash64 for the short names used by Substrate's Twox128 storage prefix.
fn short_xxhash(input: &[u8], seed: u64) -> u64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P3: u64 = 1609587929392839161;
    const P4: u64 = 9650029242287828579;
    const P5: u64 = 2870177450012600261;
    let mut hash = seed.wrapping_add(P5).wrapping_add(input.len() as u64);
    let mut input = input;
    while let Some(word) = input.get(..8) {
        let mut bytes = [0; 8];
        bytes.copy_from_slice(word);
        let k = u64::from_le_bytes(bytes)
            .wrapping_mul(P2)
            .rotate_left(31)
            .wrapping_mul(P1);
        hash = (hash ^ k).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        input = &input[8..];
    }
    if let Some(word) = input.get(..4) {
        let mut bytes = [0; 4];
        bytes.copy_from_slice(word);
        hash = (hash ^ u64::from(u32::from_le_bytes(bytes)).wrapping_mul(P1))
            .rotate_left(23)
            .wrapping_mul(P2)
            .wrapping_add(P3);
        input = &input[4..];
    }
    for &b in input {
        hash = (hash ^ u64::from(b).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(P2);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(P3);
    hash ^ (hash >> 32)
}

fn storage_key(pallet: &str, item: &str) -> String {
    let mut key = String::from("0x");
    for name in [pallet, item] {
        for seed in [0, 1] {
            for byte in short_xxhash(name.as_bytes(), seed).to_le_bytes() {
                let _ = write!(key, "{byte:02x}");
            }
        }
    }
    key
}

fn little(value: &serde_json::Value, width: usize) -> Result<u64, String> {
    let data = bytes(value)?;
    if data.len() != width || width > 8 {
        return Err("unexpected runtime value width".into());
    }
    let mut word = [0; 8];
    word[..width].copy_from_slice(&data);
    Ok(u64::from_le_bytes(word))
}

fn chain_timing(url: &str, saved: Option<&str>) -> Result<RoundLengths, String> {
    use serde_json::json;
    let head = rpc(url, "chain_getFinalizedHead", json!([]))?;
    let metadata = bytes(&rpc(url, "state_getMetadata", json!([head]))?)?;
    let block_ms = constant(&metadata, "ExpectedBlockTime", 8)?;
    let default_round = constant(&metadata, "TargetProofBlocks", 4)?;
    let setting = rpc(
        url,
        "state_getStorage",
        json!([storage_key("QuantumPow", "TargetProofBlocksOverride"), head]),
    )?;
    let blocks = if setting.is_null() {
        default_round
    } else {
        little(&setting, 4)?
    };
    let mut block_seconds = block_ms as f64 / 1000.0;
    let header = rpc(url, "chain_getHeader", json!([head]))?;
    let number = header["number"]
        .as_str()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
        .ok_or("bad chain header")?;
    if number >= 32 {
        let old = rpc(url, "chain_getBlockHash", json!([number - 32]))?;
        let now_ms = little(
            &rpc(
                url,
                "state_getStorage",
                json!([storage_key("Timestamp", "Now"), head]),
            )?,
            8,
        )?;
        let old_ms = little(
            &rpc(
                url,
                "state_getStorage",
                json!([storage_key("Timestamp", "Now"), old]),
            )?,
            8,
        )?;
        if now_ms <= old_ms {
            return Err("chain timestamps do not advance".into());
        }
        block_seconds = (now_ms - old_ms) as f64 / 32_000.0;
    }
    let mut submitted = Vec::new();
    if let Some(saved) = saved {
        let value: serde_json::Value = serde_json::from_str(saved).map_err(|e| e.to_string())?;
        for qblock in value["blocks"]
            .as_array()
            .ok_or("qblock file has no blocks array")?
        {
            submitted.push(
                qblock["submitted_at"]
                    .as_u64()
                    .ok_or("qblock has no submitted_at")?,
            );
        }
    } else {
        let latest = bytes(&rpc(
            url,
            "state_call",
            json!(["QuantumPowApi_latest_qblock_id", "0x", head]),
        )?)?;
        if latest.len() != 9 || latest[0] != 1 {
            return Err("no recent qblocks".into());
        }
        let mut word = [0; 8];
        word.copy_from_slice(&latest[1..]);
        let latest = u64::from_le_bytes(word);
        for id in latest.saturating_sub(39).max(1)..=latest {
            let mut arg = String::from("0x");
            for byte in id.to_le_bytes() {
                let _ = write!(arg, "{byte:02x}");
            }
            let record = bytes(&rpc(
                url,
                "state_call",
                json!(["QuantumPowApi_qblock_by_id", arg, head]),
            )?)?;
            if record.len() != 213 || record[0] != 1 {
                return Err("unexpected qblock runtime layout".into());
            }
            let mut word = [0; 4];
            word.copy_from_slice(&record[89..93]);
            submitted.push(u64::from(u32::from_le_bytes(word)));
        }
    }
    rounds_from_blocks(
        blocks as f64 * block_ms as f64 / 1000.0,
        block_seconds,
        &submitted,
    )
}

fn rounds_from_blocks(target: f64, block: f64, submitted: &[u64]) -> Result<RoundLengths, String> {
    let mut times = submitted.to_vec();
    times.sort_unstable();
    times.dedup();
    if times.len() < 10 {
        return Err("round timing needs at least ten distinct qblock times".into());
    }
    let mut rounds = RoundLengths::new(target, block)?;
    for pair in times.windows(2) {
        rounds.add((pair[1] - pair[0]) as f64 * block);
    }
    Ok(rounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_winner_replay_round_trips_with_sparse_node_ids() {
        let text = "params 0102\nnodes 5 9 40\nedges 5,9 9,40\nblock 7 -5088 -5087 \
                    0000000000000000000000000000000000000000000000000000000000000001\n";
        let replay = Replay::parse(text).unwrap();
        let selected: Vec<_> = replay.winners.iter().collect();
        let again = Replay::parse(&replay.for_winners(&selected)).unwrap();
        assert_eq!(again.topology.node_ids(), replay.topology.node_ids());
        assert_eq!(again.topology.edges(), replay.topology.edges());
        assert_eq!(again.winners.len(), 1);
    }

    #[test]
    fn a_replay_line_parses() {
        let text = "params 0102\nnodes 0 1\nedges 0,1\nblock 7 -5088 -5087 0000000000000000000000000000000000000000000000000000000000000001\n";
        let replay = Replay::parse(text).unwrap();
        assert_eq!(replay.winners[0].qblock, 7);
        let back = Replay::parse(&replay.for_winners(&[&replay.winners[0]])).unwrap();
        assert_eq!(back.winners[0].nonce, replay.winners[0].nonce);
        assert!(Replay::parse("block 7 x").is_err());
    }

    #[test]
    fn random_nonces_differ() {
        assert_ne!(random_nonce(0), random_nonce(1));
    }

    #[test]
    fn round_times_use_chain_settings_and_disjoint_validation() {
        let rounds =
            rounds_from_blocks(600.0, 6.0, &(0..40).map(|i| i * 80).collect::<Vec<_>>()).unwrap();
        assert_eq!(rounds.target_seconds, 600.0);
        assert_eq!(rounds.samples, vec![480.0; 32]);
        assert_eq!(rounds.validation, vec![480.0; 7]);
    }

    #[test]
    fn runtime_constants_fail_closed_on_ambiguous_metadata() {
        let mut meta = b"meta\x10".to_vec();
        let entry = b"DTargetProofBlocks8\x10d\0\0\0";
        meta.extend_from_slice(entry);
        assert_eq!(constant(&meta, "TargetProofBlocks", 4).unwrap(), 100);
        meta.extend_from_slice(entry);
        assert!(constant(&meta, "TargetProofBlocks", 4)
            .unwrap_err()
            .contains("unambiguous"));
    }

    #[test]
    fn substrate_storage_prefix_matches_timestamp() {
        assert!(storage_key("Timestamp", "Now").starts_with("0xf0c365c3cf59d671eb72da0e7a4113c4"));
        assert_eq!(short_xxhash(b"", 0), 0xef46_db37_51d8_e999);
    }

    #[test]
    #[ignore = "read-only local node timing measurement"]
    #[expect(
        clippy::print_stderr,
        reason = "ignored measurement reports its observations"
    )]
    fn local_chain_timing() {
        let rounds = chain_timing("http://127.0.0.1:9944", None).unwrap();
        assert!(rounds.target_seconds > 0.0);
        assert!(rounds.samples.len() >= 8);
        eprintln!(
            "round target {} s; block {} s; durations {:?}; held out {:?}",
            rounds.target_seconds, rounds.block_seconds, rounds.samples, rounds.validation
        );
    }
}
