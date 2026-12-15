// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Resumable Proton Drive qblocks replay driver for MSA and Torus.
//!
//! Supports both archived Proton Drive schemas:
//! 1. Standard v1 / Rust-testnet layout (`{"blocks": [...], "topologies": {...}}`),
//!    regenerated via [`quip_solver_core::quip_protocol::chacha8::draw_ising_milli`].
//! 2. `aglais-120` checkpoint layout (`qblocks.json` + `decoded-storage.json`),
//!    recomputing `nonce_seed = derive_nonce(last_proof_block_hash, blake2b_256(ss58(miner)), salt)`
//!    and regenerating `quip/twisted-ice-dimer@1` instances via
//!    [`quip_solver_core::ising_generators::family::admit_topology`] and
//!    [`quip_solver_core::ising_generators::family::generate_instance`].
//!
//! `legacy-python_*` splits are classified as [`SplitKind::ExcludedLegacy`] and
//! skipped with a warning. When an `aglais-120` checkpoint split is present,
//! the earlier `qblocks-v1/aglais-120_*` splits are classified as
//! [`SplitKind::SupersededAglais120`] and skipped so qblocks are not double-counted.
//!
//! Example smoke run (5 blocks per active split):
//!
//! ```sh
//! DST=/path/to/qblocks-eval
//! QUIP_QBLOCKS_ROOT="$DST" QUIP_QBLOCKS_OUT="$DST/smoke.jsonl" QUIP_QBLOCKS_LIMIT=5 \
//!   cargo test --release --features measurements --test qblocks_replay \
//!   qblocks_database_replay -- --ignored --nocapture
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use quip_solver_core::ising_generators::descriptor::{
    admit, params_digest, AdvertisedLimits, SizeBounds,
};
use quip_solver_core::ising_generators::family::{admit_topology, generate_instance, BaseTopology};
use quip_solver_core::ising_generators::random::derive_nonce;
use quip_solver_core::ising_generators::registry::CONTRACTS;
use quip_solver_core::quip_protocol::chacha8::draw_ising_milli;
use quip_solver_core::IsingGraph;
use serde::Deserialize;
#[cfg(feature = "measurements")]
use serde::Serialize;

#[cfg(feature = "measurements")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "measurements")]
use std::time::Instant;

#[cfg(feature = "measurements")]
use quip_solver_core::quip_protocol::scoring::energy_milli;
#[cfg(feature = "measurements")]
use quip_solver_core::{
    CancelToken, SampleParams, SamplerResult, StreamJob, StreamOutcome, StreamResult,
};
#[cfg(feature = "measurements")]
use quip_solver_metal::metal_device::MetalDevice;
#[cfg(feature = "measurements")]
use quip_solver_metal::sampler::{sample_ising_tuned, Kernel, Tuning};
#[cfg(feature = "measurements")]
use quip_solver_metal::streaming::{run_stream, GpuGovernor, StallPolicy};
#[cfg(feature = "measurements")]
use quip_solver_metal::torus::{TorusSampler, TorusStorage};

// ---------------------------------------------------------------------------
// Pure-Rust RFC 7693 BLAKE2b (256-bit and 512-bit) and SS58 AccountId32 codec
// ---------------------------------------------------------------------------

const BLAKE2B_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut m = [0u64; 16];
    for (word, chunk) in m.iter_mut().zip(block.as_chunks::<8>().0) {
        *word = u64::from_le_bytes(*chunk);
    }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..16].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if last {
        v[14] = !v[14];
    }
    for round in 0..12 {
        let s = &BLAKE2B_SIGMA[round % 10];
        blake2b_g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// Unkeyed RFC 7693 BLAKE2b producing `OUT` bytes (`1 <= OUT <= 64`).
fn blake2b_fixed<const OUT: usize>(input: &[u8]) -> [u8; OUT] {
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0000 ^ (OUT as u64);

    if input.is_empty() {
        let block = [0u8; 128];
        blake2b_compress(&mut h, &block, 0, true);
    } else {
        let mut offset = 0usize;
        while input.len() - offset > 128 {
            let mut block = [0u8; 128];
            block.copy_from_slice(&input[offset..offset + 128]);
            offset += 128;
            blake2b_compress(&mut h, &block, offset as u128, false);
        }
        let mut block = [0u8; 128];
        let rem = &input[offset..];
        block[..rem.len()].copy_from_slice(rem);
        blake2b_compress(&mut h, &block, input.len() as u128, true);
    }

    let mut digest = [0u8; 64];
    for (chunk, &word) in digest.as_chunks_mut::<8>().0.iter_mut().zip(&h) {
        *chunk = word.to_le_bytes();
    }
    let mut out = [0u8; OUT];
    out.copy_from_slice(&digest[..OUT]);
    out
}

fn blake2b_256(input: &[u8]) -> [u8; 32] {
    blake2b_fixed::<32>(input)
}

fn blake2b_512(input: &[u8]) -> [u8; 64] {
    blake2b_fixed::<64>(input)
}

const BASE58_ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

fn base58_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::<u8>::new();
    for ch in input.bytes() {
        let digit = BASE58_ALPHABET
            .iter()
            .position(|&b| b == ch)
            .ok_or_else(|| format!("invalid base58 character {:?}", char::from(ch)))?;
        let mut carry = digit;
        for byte in bytes.iter_mut().rev() {
            carry += usize::from(*byte) * 58;
            *byte = (carry & 0xff) as u8;
            carry >>= 8;
        }
        while carry > 0 {
            bytes.insert(0, (carry & 0xff) as u8);
            carry >>= 8;
        }
    }
    let leading_zeros = input.bytes().take_while(|&b| b == b'1').count();
    let mut out = Vec::with_capacity(leading_zeros + bytes.len());
    out.resize(leading_zeros, 0u8);
    out.extend_from_slice(&bytes);
    Ok(out)
}

/// Decode a Substrate SS58 AccountId32 address and verify its 2-byte BLAKE2b-512 checksum.
fn ss58_decode_account32(address: &str) -> Result<[u8; 32], String> {
    let raw = base58_decode(address)?;
    let first = *raw
        .first()
        .ok_or_else(|| format!("empty SS58 address {address:?}"))?;
    let prefix_len = match first {
        0..=63 => 1usize,
        64..=127 => 2usize,
        _ => return Err(format!("unsupported SS58 prefix byte 0x{first:02x}")),
    };
    let expected_len = prefix_len + 32 + 2;
    if raw.len() != expected_len {
        return Err(format!(
            "SS58 address {address:?} decoded to {} bytes, expected {expected_len}",
            raw.len()
        ));
    }
    let body = &raw[..prefix_len + 32];
    let checksum = &raw[prefix_len + 32..];
    let mut preimage = Vec::with_capacity(7 + body.len());
    preimage.extend_from_slice(b"SS58PRE");
    preimage.extend_from_slice(body);
    let digest = blake2b_512(&preimage);
    if digest[..2] != *checksum {
        return Err(format!("SS58 checksum mismatch for {address:?}"));
    }
    let mut account = [0u8; 32];
    account.copy_from_slice(&raw[prefix_len..prefix_len + 32]);
    Ok(account)
}

fn parse_hex_bytes(text: &str) -> Result<Vec<u8>, String> {
    let trimmed = text.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if !hex.len().is_multiple_of(2) {
        return Err(format!("odd-length hex string {text:?}"));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    for &[hi_b, lo_b] in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(hi_b)?;
        let lo = hex_nibble(lo_b)?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(byte: u8) -> Result<u8, String> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(format!("invalid hex byte 0x{byte:02x}")),
    }
}

fn parse_hex_32(text: &str) -> Result<[u8; 32], String> {
    let bytes = parse_hex_bytes(text)?;
    bytes
        .try_into()
        .map_err(|v: Vec<u8>| format!("expected 32 bytes from {text:?}, got {}", v.len()))
}

fn normalize_hash(text: &str) -> String {
    let trimmed = text.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    stripped.to_ascii_lowercase()
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    out
}

fn derive_qblock_nonce(last_proof: [u8; 32], miner_hash: [u8; 32], salt: [u8; 32]) -> [u8; 32] {
    derive_nonce(last_proof, miner_hash, salt)
}

// ---------------------------------------------------------------------------
// Archive discovery, split classification, and instance regeneration
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitKind {
    StandardV1,
    Aglais120Checkpoint,
    ExcludedLegacy,
    SupersededAglais120,
    ExcludedUnsupportedV1Aglais120,
}

#[derive(Clone, Debug)]
struct DiscoveredSplit {
    name: String,
    dir: PathBuf,
    kind: SplitKind,
}

fn collect_candidate_dirs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if depth > 4 {
        return Ok(());
    }
    let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let has_qblocks = dir.join("qblocks.json").is_file();
    let has_blocks_jsonl = dir.join("blocks.jsonl").is_file();
    if has_qblocks || has_blocks_jsonl || dir_name.starts_with("legacy-python_") {
        out.push(dir.to_path_buf());
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    entries.sort();
    for entry in entries {
        collect_candidate_dirs(&entry, depth + 1, out)?;
    }
    Ok(())
}

fn discover_splits(root: &Path) -> Result<Vec<DiscoveredSplit>, String> {
    let mut dirs = Vec::new();
    collect_candidate_dirs(root, 0, &mut dirs)?;

    let has_aglais120_checkpoint = dirs
        .iter()
        .any(|d| d.join("qblocks.json").is_file() && d.join("decoded-storage.json").is_file());

    let mut splits = Vec::with_capacity(dirs.len());
    for dir in dirs {
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("non-UTF-8 split directory {}", dir.display()))?
            .to_owned();
        let has_qblocks = dir.join("qblocks.json").is_file();
        let has_decoded = dir.join("decoded-storage.json").is_file();
        let has_blocks_jsonl = dir.join("blocks.jsonl").is_file();

        let kind = if name.starts_with("legacy-python_") || (!has_qblocks && has_blocks_jsonl) {
            SplitKind::ExcludedLegacy
        } else if has_qblocks && has_decoded {
            SplitKind::Aglais120Checkpoint
        } else if name.starts_with("aglais-120_") {
            if has_aglais120_checkpoint {
                SplitKind::SupersededAglais120
            } else {
                SplitKind::ExcludedUnsupportedV1Aglais120
            }
        } else {
            SplitKind::StandardV1
        };
        splits.push(DiscoveredSplit { name, dir, kind });
    }
    splits.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(splits)
}

#[derive(Debug)]
struct RandomTopology {
    num_nodes: usize,
    dense_edges: Vec<(usize, usize)>,
    allowed_h: Vec<i32>,
    allowed_j: Vec<i32>,
}

#[derive(Debug)]
struct FamilyTopology {
    base: BaseTopology,
    family_id: Vec<u8>,
    revision: u32,
    params: Vec<u8>,
    params_digest: [u8; 32],
    bounds: SizeBounds,
}

#[derive(Debug)]
enum LoadedTopology {
    Random(RandomTopology),
    Family(FamilyTopology),
}

#[derive(Clone, Debug)]
struct QBlockSpec {
    split: String,
    qblock_id: u64,
    topology_hash: String,
    nonce: [u8; 32],
    winning_energy_milli: i64,
    target_energy_milli: i64,
    topology: Arc<LoadedTopology>,
}

struct RegeneratedBlock {
    graph: IsingGraph,
    #[cfg_attr(
        not(feature = "measurements"),
        expect(
            dead_code,
            reason = "offset_milli is applied when scoring GPU samples in measurements mode"
        )
    )]
    offset_milli: i64,
}

impl QBlockSpec {
    fn regenerate(&self) -> Result<RegeneratedBlock, String> {
        match self.topology.as_ref() {
            LoadedTopology::Random(topo) => {
                let (h_milli, j_milli) = draw_ising_milli(
                    self.nonce,
                    topo.num_nodes,
                    topo.dense_edges.len(),
                    &topo.allowed_h,
                    &topo.allowed_j,
                )
                .map_err(|e| {
                    format!("draw_ising_milli failed for qblock {}: {e}", self.qblock_id)
                })?;
                let h: Vec<f64> = h_milli.iter().map(|&v| f64::from(v) / 1000.0).collect();
                let j: Vec<f64> = j_milli.iter().map(|&v| f64::from(v) / 1000.0).collect();
                Ok(RegeneratedBlock {
                    graph: IsingGraph::new(h, j, topo.dense_edges.clone()),
                    offset_milli: 0,
                })
            }
            LoadedTopology::Family(topo) => {
                let admitted = admit(
                    CONTRACTS,
                    &topo.family_id,
                    topo.revision,
                    &topo.params,
                    &topo.params_digest,
                )
                .map_err(|code| format!("family admit failed: {code:?}"))?;
                let instance = generate_instance(&admitted, &topo.base, &topo.bounds, self.nonce)
                    .map_err(|fault| {
                    format!(
                        "generate_instance failed for qblock {}: {fault:?}",
                        self.qblock_id
                    )
                })?;
                let edges: Vec<(usize, usize)> = instance
                    .edges()
                    .iter()
                    .map(|&(u, v)| (u as usize, v as usize))
                    .collect();
                let h: Vec<f64> = instance
                    .h()
                    .iter()
                    .map(|&v| f64::from(v) / 1000.0)
                    .collect();
                let j: Vec<f64> = instance
                    .j()
                    .iter()
                    .map(|&v| f64::from(v) / 1000.0)
                    .collect();
                Ok(RegeneratedBlock {
                    graph: IsingGraph::new(h, j, edges),
                    offset_milli: instance.offset_milli(),
                })
            }
        }
    }
}

// --- JSON deserialization types ---

#[derive(Deserialize)]
struct AllowedSetSpec {
    #[serde(alias = "Set", alias = "set")]
    set: Vec<i32>,
}

#[derive(Deserialize)]
struct V1TopologyJson {
    nodes: Vec<u32>,
    edges: Vec<[u32; 2]>,
    allowed_h_values: AllowedSetSpec,
    allowed_j_values: AllowedSetSpec,
}

#[derive(Deserialize)]
struct V1DifficultyJson {
    max_energy_milli: i64,
}

#[derive(Deserialize)]
struct V1BlockJson {
    qblock_id: u64,
    nonce_seed: String,
    fresh: Option<bool>,
    energy_milli: i64,
    difficulty: V1DifficultyJson,
    topology_hash: String,
    miner: Option<String>,
    salt: Option<String>,
    last_proof_block_hash: Option<String>,
}

#[derive(Deserialize)]
struct V1FileJson {
    blocks: Vec<V1BlockJson>,
    topologies: BTreeMap<String, V1TopologyJson>,
}

#[derive(Deserialize)]
struct CheckpointFamilyJson {
    #[serde(rename = "familyId")]
    family_id: String,
    revision: u32,
    params: String,
}

#[derive(Deserialize)]
struct CheckpointTopologyValueJson {
    nodes: Vec<u32>,
    edges: Vec<[u32; 2]>,
    family: Option<CheckpointFamilyJson>,
    #[serde(rename = "allowedHValues")]
    allowed_h_values: Option<AllowedSetSpec>,
    #[serde(rename = "allowedJValues")]
    allowed_j_values: Option<AllowedSetSpec>,
}

#[derive(Deserialize)]
struct CheckpointTopologyEntryJson {
    key: Vec<String>,
    value: CheckpointTopologyValueJson,
}

#[derive(Deserialize)]
struct DecodedStorageJson {
    #[serde(rename = "QuantumPow.registeredTopologies")]
    registered_topologies: Vec<CheckpointTopologyEntryJson>,
}

#[derive(Deserialize)]
struct CheckpointDifficultyJson {
    #[serde(rename = "maxEnergyMilli")]
    max_energy_milli: i64,
}

#[derive(Deserialize)]
struct CheckpointRecordJson {
    miner: String,
    salt: String,
    #[serde(rename = "energyMilli")]
    energy_milli: i64,
    difficulty: CheckpointDifficultyJson,
    #[serde(rename = "lastProofBlockHash")]
    last_proof_block_hash: String,
    #[serde(rename = "topologyHash")]
    topology_hash: String,
}

#[derive(Deserialize)]
struct CheckpointQBlockJson {
    qblock_id: u64,
    record: CheckpointRecordJson,
}

#[derive(Deserialize)]
struct CheckpointQBlocksFileJson {
    qblocks: Vec<CheckpointQBlockJson>,
}

#[derive(Deserialize)]
struct FixtureBlockJson {
    qblock_id: u64,
    nonce_seed: String,
    target_energy_milli: i64,
    winning_energy_milli: i64,
}

fn remap_native_edges(nodes: &[u32], edges: &[[u32; 2]]) -> Result<Vec<(usize, usize)>, String> {
    let mut id_to_dense = HashMap::with_capacity(nodes.len());
    for (dense_idx, &hw_id) in nodes.iter().enumerate() {
        if id_to_dense.insert(hw_id, dense_idx).is_some() {
            return Err(format!("duplicate hardware node id {hw_id}"));
        }
    }
    let mut dense_edges = Vec::with_capacity(edges.len());
    for &[u, v] in edges {
        let du = *id_to_dense
            .get(&u)
            .ok_or_else(|| format!("edge endpoint {u} missing from topology nodes"))?;
        let dv = *id_to_dense
            .get(&v)
            .ok_or_else(|| format!("edge endpoint {v} missing from topology nodes"))?;
        dense_edges.push((du, dv));
    }
    Ok(dense_edges)
}

fn load_v1_split(split_name: &str, qblocks_path: &Path) -> Result<Vec<QBlockSpec>, String> {
    let file =
        File::open(qblocks_path).map_err(|e| format!("open {}: {e}", qblocks_path.display()))?;
    let parsed: V1FileJson = serde_json::from_reader(BufReader::new(file))
        .map_err(|e| format!("parse {}: {e}", qblocks_path.display()))?;

    let mut topo_map: HashMap<String, Arc<LoadedTopology>> =
        HashMap::with_capacity(parsed.topologies.len());
    for (raw_hash, topo) in parsed.topologies {
        let hash = normalize_hash(&raw_hash);
        let dense_edges = remap_native_edges(&topo.nodes, &topo.edges)?;
        let loaded = LoadedTopology::Random(RandomTopology {
            num_nodes: topo.nodes.len(),
            dense_edges,
            allowed_h: topo.allowed_h_values.set,
            allowed_j: topo.allowed_j_values.set,
        });
        topo_map.insert(hash, Arc::new(loaded));
    }

    let mut blocks = Vec::with_capacity(parsed.blocks.len());
    for blk in parsed.blocks {
        let nonce = parse_hex_32(&blk.nonce_seed)?;
        let topo_hash = normalize_hash(&blk.topology_hash);
        let topology = topo_map.get(&topo_hash).cloned().ok_or_else(|| {
            format!(
                "split {split_name} qblock {} references unknown topology {topo_hash}",
                blk.qblock_id
            )
        })?;
        if let (Some(last_proof_str), Some(miner_str), Some(salt_str)) =
            (&blk.last_proof_block_hash, &blk.miner, &blk.salt)
        {
            let last_proof = parse_hex_32(last_proof_str)?;
            let account = ss58_decode_account32(miner_str)?;
            let miner_hash = blake2b_256(&account);
            let salt = parse_hex_32(salt_str)?;
            let derived = derive_qblock_nonce(last_proof, miner_hash, salt);
            if derived != nonce {
                return Err(format!(
                    "nonce_seed mismatch in split {split_name} qblock {}: derived {}, recorded {}",
                    blk.qblock_id,
                    to_hex(&derived),
                    to_hex(&nonce)
                ));
            }
        } else if blk.fresh == Some(false) {
            return Err(format!(
                "split {split_name} qblock {} has fresh=false without salt/last_proof/miner",
                blk.qblock_id
            ));
        }

        blocks.push(QBlockSpec {
            split: split_name.to_owned(),
            qblock_id: blk.qblock_id,
            topology_hash: topo_hash,
            nonce,
            winning_energy_milli: blk.energy_milli,
            target_energy_milli: blk.difficulty.max_energy_milli,
            topology,
        });
    }
    Ok(blocks)
}

#[cfg_attr(
    not(feature = "measurements"),
    expect(
        dead_code,
        reason = "checkpoint loader is invoked by qblocks_database_replay under measurements"
    )
)]
fn load_aglais120_checkpoint_split(
    split_name: &str,
    dir: &Path,
) -> Result<Vec<QBlockSpec>, String> {
    let storage_path = dir.join("decoded-storage.json");
    let storage_file =
        File::open(&storage_path).map_err(|e| format!("open {}: {e}", storage_path.display()))?;
    let storage: DecodedStorageJson = serde_json::from_reader(BufReader::new(storage_file))
        .map_err(|e| format!("parse {}: {e}", storage_path.display()))?;

    let mut topo_map: HashMap<String, Arc<LoadedTopology>> =
        HashMap::with_capacity(storage.registered_topologies.len());
    for entry in storage.registered_topologies {
        let raw_hash = entry
            .key
            .first()
            .ok_or_else(|| format!("empty topology key in {}", storage_path.display()))?;
        let hash = normalize_hash(raw_hash);
        let loaded = if let Some(fam) = entry.value.family {
            let family_id = parse_hex_bytes(&fam.family_id)?;
            let params = parse_hex_bytes(&fam.params)?;
            let pdigest = params_digest(&params);
            let native_edges: Vec<(u32, u32)> =
                entry.value.edges.iter().map(|&[u, v]| (u, v)).collect();
            let base = BaseTopology::new(entry.value.nodes, &native_edges)
                .map_err(|e| format!("BaseTopology::new failed for {hash}: {e:?}"))?;
            let admitted = admit(CONTRACTS, &family_id, fam.revision, &params, &pdigest)
                .map_err(|code| format!("family admit failed for {hash}: {code:?}"))?;
            let bounds = admit_topology(
                &admitted,
                &base,
                base.order_digest(),
                &AdvertisedLimits::default(),
            )
            .map_err(|code| format!("admit_topology failed for {hash}: {code:?}"))?;
            LoadedTopology::Family(FamilyTopology {
                base,
                family_id,
                revision: fam.revision,
                params,
                params_digest: pdigest,
                bounds,
            })
        } else {
            let dense_edges = remap_native_edges(&entry.value.nodes, &entry.value.edges)?;
            let allowed_h = entry
                .value
                .allowed_h_values
                .map_or_else(|| vec![0], |s| s.set);
            let allowed_j = entry
                .value
                .allowed_j_values
                .map_or_else(|| vec![-1000, 1000], |s| s.set);
            LoadedTopology::Random(RandomTopology {
                num_nodes: entry.value.nodes.len(),
                dense_edges,
                allowed_h,
                allowed_j,
            })
        };
        topo_map.insert(hash, Arc::new(loaded));
    }

    let qblocks_path = dir.join("qblocks.json");
    let qblocks_file =
        File::open(&qblocks_path).map_err(|e| format!("open {}: {e}", qblocks_path.display()))?;
    let parsed: CheckpointQBlocksFileJson =
        serde_json::from_reader(BufReader::new(qblocks_file))
            .map_err(|e| format!("parse {}: {e}", qblocks_path.display()))?;

    let mut blocks = Vec::with_capacity(parsed.qblocks.len());
    for entry in parsed.qblocks {
        let rec = entry.record;
        let topo_hash = normalize_hash(&rec.topology_hash);
        let topology = topo_map.get(&topo_hash).cloned().ok_or_else(|| {
            format!(
                "split {split_name} qblock {} references unknown topology {topo_hash}",
                entry.qblock_id
            )
        })?;
        let last_proof = parse_hex_32(&rec.last_proof_block_hash)?;
        let account = ss58_decode_account32(&rec.miner)?;
        let miner_hash = blake2b_256(&account);
        let salt = parse_hex_32(&rec.salt)?;
        let nonce = derive_qblock_nonce(last_proof, miner_hash, salt);

        blocks.push(QBlockSpec {
            split: split_name.to_owned(),
            qblock_id: entry.qblock_id,
            topology_hash: topo_hash,
            nonce,
            winning_energy_milli: rec.energy_milli,
            target_energy_milli: rec.difficulty.max_energy_milli,
            topology,
        });
    }
    Ok(blocks)
}

fn load_checked_in_fixture(
    qblocks_path: &Path,
    edges_path: &Path,
) -> Result<Vec<QBlockSpec>, String> {
    let edges_text = fs::read_to_string(edges_path)
        .map_err(|e| format!("read {}: {e}", edges_path.display()))?;
    let mut dense_edges = Vec::new();
    let mut max_node = 0usize;
    for line in edges_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let u: usize = parts
            .next()
            .ok_or_else(|| format!("missing u in {trimmed:?}"))?
            .parse()
            .map_err(|e| format!("bad u in {trimmed:?}: {e}"))?;
        let v: usize = parts
            .next()
            .ok_or_else(|| format!("missing v in {trimmed:?}"))?
            .parse()
            .map_err(|e| format!("bad v in {trimmed:?}: {e}"))?;
        max_node = max_node.max(u).max(v);
        dense_edges.push((u, v));
    }
    let topo = Arc::new(LoadedTopology::Random(RandomTopology {
        num_nodes: max_node + 1,
        dense_edges,
        allowed_h: vec![0],
        allowed_j: vec![-1000, 1000],
    }));

    let text = fs::read_to_string(qblocks_path)
        .map_err(|e| format!("read {}: {e}", qblocks_path.display()))?;
    let raw_blocks: Vec<FixtureBlockJson> = serde_json::from_str(&text)
        .map_err(|e| format!("parse {}: {e}", qblocks_path.display()))?;

    let mut out = Vec::with_capacity(raw_blocks.len());
    for blk in raw_blocks {
        out.push(QBlockSpec {
            split: "fixture-testnet-3191-3250".to_owned(),
            qblock_id: blk.qblock_id,
            topology_hash: "advantage2-system1".to_owned(),
            nonce: parse_hex_32(&blk.nonce_seed)?,
            winning_energy_milli: blk.winning_energy_milli,
            target_energy_milli: blk.target_energy_milli,
            topology: Arc::clone(&topo),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Deterministic subsampling and resumable JSONL output
// ---------------------------------------------------------------------------

fn select_blocks<T: Clone>(
    blocks: &[T],
    stride: Option<usize>,
    sample_n: Option<usize>,
    limit: Option<usize>,
) -> Vec<T> {
    let mut selected: Vec<T> = if let Some(step) = stride {
        let step = step.max(1);
        blocks.iter().step_by(step).cloned().collect()
    } else if let Some(count) = sample_n {
        if count == 0 || blocks.is_empty() {
            Vec::new()
        } else if count >= blocks.len() {
            blocks.to_vec()
        } else {
            let len = blocks.len();
            (0..count)
                .map(|i| blocks[(i * len) / count].clone())
                .collect()
        }
    } else {
        blocks.to_vec()
    };
    if let Some(cap) = limit {
        selected.truncate(cap);
    }
    selected
}

#[derive(Deserialize)]
struct KeyRow {
    split: String,
    solver: String,
    qblock_id: u64,
    reads: Option<usize>,
    sweeps: Option<usize>,
}

#[cfg(feature = "measurements")]
#[derive(Serialize, Deserialize, Debug)]
struct ReplayRecord {
    split: String,
    solver: String,
    storage: String,
    pipeline: String,
    qblock_id: u64,
    topology_hash: String,
    nodes: usize,
    edges: usize,
    reads: usize,
    sweeps: usize,
    best_energy_milli: i64,
    mean_energy_milli: f64,
    winning_energy_milli: i64,
    target_energy_milli: i64,
    beat_target: bool,
    beat_winner: bool,
    gap_to_winner_milli: i64,
    gpu_ms: f64,
    wall_ms: f64,
}

type CompletedKey = (String, String, u64);

fn canonicalize_or_parent(path: &Path) -> Result<PathBuf, String> {
    match fs::canonicalize(path) {
        Ok(canon) => Ok(canon),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let canon_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            match path.file_name() {
                Some(name) => Ok(canon_parent.join(name)),
                None => Ok(canon_parent),
            }
        }
        Err(err) => Err(format!("canonicalize {}: {err}", path.display())),
    }
}

const PROTECTED_ARCHIVE_FILES: &[&str] = &[
    "qblocks.json",
    "blocks.jsonl",
    "decoded-storage.json",
    "difficulty_history.jsonl",
    "MANIFEST.json",
    "SHA256SUMS",
    "meta.json",
    "checks.json",
    "raw-storage.jsonl",
    "participants.csv",
    "metadata.scale.hex",
    "README.md",
];

fn validate_output_path(out: &Path, root: &Path, splits: &[DiscoveredSplit]) -> Result<(), String> {
    let canon_out = canonicalize_or_parent(out)?;
    if let Ok(canon_root) = fs::canonicalize(root) {
        if canon_out == canon_root {
            return Err(format!(
                "QUIP_QBLOCKS_OUT ({}) matches root directory {}",
                out.display(),
                root.display()
            ));
        }
    }
    for split in splits {
        if let Ok(canon_dir) = fs::canonicalize(&split.dir) {
            if canon_out == canon_dir {
                return Err(format!(
                    "QUIP_QBLOCKS_OUT ({}) matches discovered split directory {}",
                    out.display(),
                    split.dir.display()
                ));
            }
        }
        for file_name in PROTECTED_ARCHIVE_FILES {
            let candidate = split.dir.join(file_name);
            if let Ok(canon_in) = canonicalize_or_parent(&candidate) {
                if canon_out == canon_in {
                    return Err(format!(
                        "refusing to use discovered archive input path {} as QUIP_QBLOCKS_OUT",
                        out.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Read existing JSONL output for resumability. If a crashed run left a valid
/// unterminated final record, restore its trailing newline. If a crashed run
/// left a genuinely incomplete EOF partial line (`!ends_with('\n') && err.is_eof()`),
/// warn and truncate back to the last complete valid newline.
fn load_completed_keys(
    path: &Path,
    expected_params: &HashMap<String, (usize, usize)>,
) -> Result<HashSet<CompletedKey>, String> {
    if !path.exists() {
        return Ok(HashSet::new());
    }
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut keys = HashSet::new();
    let mut line_buf = String::new();
    let mut byte_offset = 0u64;
    let mut last_valid_offset = 0u64;
    let mut line_no = 0usize;
    let mut truncated_tail = false;
    let mut needs_trailing_newline = false;

    loop {
        line_buf.clear();
        let read_bytes = reader
            .read_line(&mut line_buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if read_bytes == 0 {
            break;
        }
        line_no += 1;
        let line_start = byte_offset;
        byte_offset += read_bytes as u64;
        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            last_valid_offset = byte_offset;
            continue;
        }
        match serde_json::from_str::<KeyRow>(trimmed) {
            Ok(row) => {
                if let Some(&(exp_reads, exp_sweeps)) = expected_params.get(&row.solver) {
                    if row.reads != Some(exp_reads) || row.sweeps != Some(exp_sweeps) {
                        return Err(format!(
                            "resume file {} line {line_no} has solver={} with reads={:?}, sweeps={:?}, \
                             which conflicts with configured reads={exp_reads}, sweeps={exp_sweeps}; \
                             use a separate QUIP_QBLOCKS_OUT",
                            path.display(),
                            row.solver,
                            row.reads,
                            row.sweeps
                        ));
                    }
                }
                keys.insert((row.split, row.solver, row.qblock_id));
                last_valid_offset = byte_offset;
                if !line_buf.ends_with('\n') {
                    needs_trailing_newline = true;
                }
            }
            Err(err) => {
                // Only tolerate a genuinely incomplete EOF partial line:
                // must be the final line, lack a trailing '\n', and fail with is_eof().
                let mut probe = String::new();
                let next_bytes = reader
                    .read_line(&mut probe)
                    .map_err(|e| format!("read {}: {e}", path.display()))?;
                if next_bytes == 0 && !line_buf.ends_with('\n') && err.is_eof() {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "WARN: ignoring truncated trailing JSONL line {line_no} at byte {line_start} in {}: {err}",
                        path.display()
                    );
                    truncated_tail = true;
                    break;
                }
                return Err(format!(
                    "corrupt JSONL line {line_no} in {}: {err}",
                    path.display()
                ));
            }
        }
    }

    if truncated_tail {
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| format!("open {} for truncation: {e}", path.display()))?;
        file.set_len(last_valid_offset)
            .map_err(|e| format!("truncate {}: {e}", path.display()))?;
    } else if needs_trailing_newline {
        let mut file = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|e| format!("open {} to restore trailing newline: {e}", path.display()))?;
        file.write_all(b"\n")
            .map_err(|e| format!("write trailing newline to {}: {e}", path.display()))?;
        file.flush()
            .map_err(|e| format!("flush {}: {e}", path.display()))?;
    }

    Ok(keys)
}

#[cfg(feature = "measurements")]
fn append_records(path: &Path, records: &[ReplayRecord]) -> Result<(), String> {
    if records.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let mut buf = String::with_capacity(records.len() * 320);
    for rec in records {
        let line = serde_json::to_string(rec).map_err(|e| format!("serialize record: {e}"))?;
        buf.push_str(&line);
        buf.push('\n');
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {} for append: {e}", path.display()))?;
    file.write_all(buf.as_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    file.flush()
        .map_err(|e| format!("flush {}: {e}", path.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// GPU replay driver (`measurements` feature)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SolverKind {
    Msa,
    Torus,
}

impl SolverKind {
    #[cfg_attr(
        not(feature = "measurements"),
        expect(
            dead_code,
            reason = "as_str is invoked by the measurements replay driver"
        )
    )]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Msa => "msa",
            Self::Torus => "torus",
        }
    }

    fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "msa" => Ok(Self::Msa),
            "torus" => Ok(Self::Torus),
            other => Err(format!("unknown solver {other:?}; expected msa or torus")),
        }
    }
}

#[cfg_attr(
    not(feature = "measurements"),
    expect(
        dead_code,
        reason = "ReplayConfig fields are read by the measurements replay driver"
    )
)]
#[derive(Debug)]
struct ReplayConfig {
    root: PathBuf,
    out: PathBuf,
    solvers: Vec<SolverKind>,
    splits_filter: Option<Vec<String>>,
    limit: Option<usize>,
    stride: Option<usize>,
    sample_n: Option<usize>,
    msa_sweeps: usize,
    msa_reads: usize,
    msa_batch: usize,
    torus_sweeps: usize,
    torus_reads: usize,
}

impl ReplayConfig {
    #[cfg_attr(
        not(feature = "measurements"),
        expect(
            dead_code,
            reason = "from_env is invoked by qblocks_database_replay under measurements"
        )
    )]
    fn from_env() -> Result<Self, String> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    fn from_lookup<F>(lookup: F) -> Result<Self, String>
    where
        F: Fn(&str) -> Option<String>,
    {
        let root = lookup("QUIP_QBLOCKS_ROOT")
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| "QUIP_QBLOCKS_ROOT is required".to_owned())?;
        let out = lookup("QUIP_QBLOCKS_OUT")
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| "QUIP_QBLOCKS_OUT is required".to_owned())?;

        let solvers = match lookup("QUIP_QBLOCKS_SOLVERS") {
            Some(raw) if !raw.trim().is_empty() => raw
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(SolverKind::parse)
                .collect::<Result<Vec<_>, _>>()?,
            _ => vec![SolverKind::Msa, SolverKind::Torus],
        };
        if solvers.is_empty() {
            return Err("QUIP_QBLOCKS_SOLVERS selected no solvers".to_owned());
        }

        let splits_filter = lookup("QUIP_QBLOCKS_SPLITS")
            .filter(|s| !s.trim().is_empty())
            .map(|raw| {
                raw.split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
            });

        let parse_opt_usize = |name: &str| -> Result<Option<usize>, String> {
            match lookup(name) {
                Some(raw) if !raw.trim().is_empty() => raw
                    .trim()
                    .parse::<usize>()
                    .map(Some)
                    .map_err(|e| format!("{name}={raw:?} is not a valid usize: {e}")),
                _ => Ok(None),
            }
        };
        let parse_opt_positive_usize = |name: &str| -> Result<Option<usize>, String> {
            let val = parse_opt_usize(name)?;
            if val == Some(0) {
                return Err(format!("{name} must be >= 1"));
            }
            Ok(val)
        };
        let parse_positive_usize = |name: &str, default: usize| -> Result<usize, String> {
            Ok(parse_opt_positive_usize(name)?.unwrap_or(default))
        };

        let stride = parse_opt_positive_usize("QUIP_QBLOCKS_STRIDE")?;
        let sample_n = parse_opt_positive_usize("QUIP_QBLOCKS_SAMPLE_N")?;
        if stride.is_some() && sample_n.is_some() {
            return Err(
                "QUIP_QBLOCKS_STRIDE and QUIP_QBLOCKS_SAMPLE_N cannot be set simultaneously"
                    .to_owned(),
            );
        }

        Ok(Self {
            root,
            out,
            solvers,
            splits_filter,
            limit: parse_opt_usize("QUIP_QBLOCKS_LIMIT")?,
            stride,
            sample_n,
            msa_sweeps: parse_positive_usize("QUIP_QBLOCKS_MSA_SWEEPS", 4_096)?,
            msa_reads: parse_positive_usize("QUIP_QBLOCKS_MSA_READS", 64)?,
            msa_batch: parse_positive_usize("QUIP_QBLOCKS_MSA_BATCH", 80)?,
            torus_sweeps: parse_positive_usize("QUIP_QBLOCKS_TORUS_SWEEPS", 2_000)?,
            torus_reads: parse_positive_usize("QUIP_QBLOCKS_TORUS_READS", 64)?,
        })
    }

    #[cfg_attr(
        not(feature = "measurements"),
        expect(
            dead_code,
            reason = "expected_solver_params is invoked by qblocks_database_replay under measurements"
        )
    )]
    fn expected_solver_params(&self) -> HashMap<String, (usize, usize)> {
        let mut map = HashMap::new();
        for &solver in &self.solvers {
            match solver {
                SolverKind::Msa => {
                    map.insert("msa".to_owned(), (self.msa_reads, self.msa_sweeps));
                }
                SolverKind::Torus => {
                    map.insert("torus".to_owned(), (self.torus_reads, self.torus_sweeps));
                }
            }
        }
        map
    }
}

fn count_excluded_legacy_blocks(dir: &Path) -> Option<usize> {
    let text = fs::read_to_string(dir.join("blocks.jsonl")).ok()?;
    Some(text.lines().filter(|line| !line.trim().is_empty()).count())
}

fn select_active_splits(
    splits: Vec<DiscoveredSplit>,
    splits_filter: Option<&[String]>,
) -> Result<Vec<DiscoveredSplit>, String> {
    let mut candidate_active = Vec::new();
    for split in splits {
        match split.kind {
            SplitKind::ExcludedLegacy => {
                let count_note = match count_excluded_legacy_blocks(&split.dir) {
                    Some(n) => format!("{n} blocks excluded"),
                    None => "block count unavailable".to_string(),
                };
                let _ = writeln!(
                    io::stderr().lock(),
                    "WARN: skipping ExcludedLegacy split {} ({}, {count_note})",
                    split.name,
                    split.dir.display()
                );
            }
            SplitKind::SupersededAglais120 => {
                let _ = writeln!(
                    io::stdout().lock(),
                    "INFO: skipping superseded v1 split {} (covered by aglais-120 checkpoint)",
                    split.name
                );
            }
            SplitKind::ExcludedUnsupportedV1Aglais120 => {
                let _ = writeln!(
                    io::stderr().lock(),
                    "WARN: skipping unsupported v1 aglais-120 split {} (requires decoded-storage.json checkpoint)",
                    split.name
                );
            }
            SplitKind::StandardV1 | SplitKind::Aglais120Checkpoint => {
                candidate_active.push(split);
            }
        }
    }

    let active_splits = if let Some(allowed) = splits_filter {
        let unmatched: Vec<&str> = allowed
            .iter()
            .filter(|req| !candidate_active.iter().any(|s| s.name == **req))
            .map(String::as_str)
            .collect();
        if !unmatched.is_empty() {
            return Err(format!(
                "QUIP_QBLOCKS_SPLITS matched no active split for: {}",
                unmatched.join(", ")
            ));
        }
        candidate_active
            .into_iter()
            .filter(|s| allowed.iter().any(|req| req == &s.name))
            .collect()
    } else {
        candidate_active
    };

    if active_splits.is_empty() {
        return Err("no active splits matched".to_owned());
    }
    Ok(active_splits)
}

#[cfg(feature = "measurements")]
#[derive(Default)]
struct CountingGovernor {
    gpu_busy_us: AtomicU64,
}

#[cfg(feature = "measurements")]
impl CountingGovernor {
    fn total_gpu_us(&self) -> u64 {
        self.gpu_busy_us.load(Ordering::Relaxed)
    }
}

#[cfg(feature = "measurements")]
impl GpuGovernor for CountingGovernor {
    fn should_throttle(&self) -> bool {
        false
    }

    fn budget_scale(&self) -> f64 {
        1.0
    }

    fn record_gpu_busy_us(&self, us: u64) {
        self.gpu_busy_us.fetch_add(us, Ordering::Relaxed);
    }
}

#[cfg(feature = "measurements")]
fn seed_from_nonce(nonce: &[u8; 32]) -> u64 {
    let mut le = [0u8; 8];
    le.copy_from_slice(&nonce[..8]);
    let s = u64::from_le_bytes(le);
    if s == 0 {
        1
    } else {
        s
    }
}

#[cfg(feature = "measurements")]
#[expect(
    clippy::too_many_arguments,
    reason = "single helper builds and host-verifies every JSONL record"
)]
fn build_verified_record(
    spec: &QBlockSpec,
    regen: &RegeneratedBlock,
    solver: SolverKind,
    storage: &str,
    pipeline: &str,
    expected_reads: usize,
    sweeps: usize,
    reads: &[SamplerResult],
    gpu_ms: f64,
    wall_ms: f64,
) -> Result<ReplayRecord, String> {
    if reads.len() != expected_reads {
        return Err(format!(
            "{} {} qblock {}: expected {expected_reads} reads, got {}",
            spec.split,
            solver.as_str(),
            spec.qblock_id,
            reads.len()
        ));
    }
    let best = reads
        .iter()
        .min_by_key(|r| r.energy_milli)
        .ok_or_else(|| format!("empty read set for qblock {}", spec.qblock_id))?;
    if best.spins.len() != regen.graph.num_nodes() {
        return Err(format!(
            "{} {} qblock {}: spin length {} != graph nodes {}",
            spec.split,
            solver.as_str(),
            spec.qblock_id,
            best.spins.len(),
            regen.graph.num_nodes()
        ));
    }
    let host_energy = energy_milli(
        &best.spins,
        &regen.graph.h,
        &regen.graph.j,
        &regen.graph.edges,
    );
    if host_energy != best.energy_milli {
        return Err(format!(
            "{} {} qblock {}: energy_milli mismatch (host {host_energy} != solver {})",
            spec.split,
            solver.as_str(),
            spec.qblock_id,
            best.energy_milli
        ));
    }
    let best_energy_milli = host_energy.saturating_add(regen.offset_milli);
    let mean_energy_milli = reads
        .iter()
        .map(|r| r.energy_milli.saturating_add(regen.offset_milli) as f64)
        .sum::<f64>()
        / reads.len() as f64;
    let gap_to_winner_milli = best_energy_milli - spec.winning_energy_milli;

    Ok(ReplayRecord {
        split: spec.split.clone(),
        solver: solver.as_str().to_owned(),
        storage: storage.to_owned(),
        pipeline: pipeline.to_owned(),
        qblock_id: spec.qblock_id,
        topology_hash: spec.topology_hash.clone(),
        nodes: regen.graph.num_nodes(),
        edges: regen.graph.edges.len(),
        reads: reads.len(),
        sweeps,
        best_energy_milli,
        mean_energy_milli,
        winning_energy_milli: spec.winning_energy_milli,
        target_energy_milli: spec.target_energy_milli,
        beat_target: best_energy_milli < spec.target_energy_milli,
        beat_winner: best_energy_milli <= spec.winning_energy_milli,
        gap_to_winner_milli,
        gpu_ms,
        wall_ms,
    })
}

#[cfg(feature = "measurements")]
fn run_msa_chunk(
    device: &MetalDevice,
    chunk: &[QBlockSpec],
    config: &ReplayConfig,
    topo_meta: &mut HashMap<String, (String, String)>,
) -> Result<Vec<ReplayRecord>, String> {
    if chunk.is_empty() {
        return Ok(Vec::new());
    }
    let regens: Vec<RegeneratedBlock> = chunk
        .iter()
        .map(QBlockSpec::regenerate)
        .collect::<Result<Vec<_>, _>>()?;

    let topo_hash = &chunk[0].topology_hash;

    // Single-block fallback (QUIP_QBLOCKS_MSA_BATCH=1 or singleton tail).
    if chunk.len() == 1 {
        let spec = &chunk[0];
        let regen = &regens[0];
        let params = SampleParams {
            num_reads: config.msa_reads,
            num_sweeps: config.msa_sweeps,
            seed: seed_from_nonce(&spec.nonce),
            ..Default::default()
        };
        let wall_start = Instant::now();
        let run = sample_ising_tuned(
            device,
            &regen.graph,
            &params,
            Kernel::Msa,
            Tuning::default(),
        )
        .map_err(|e| format!("MSA sample_ising_tuned qblock {}: {e}", spec.qblock_id))?;
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = run.gpu_time_us as f64 / 1000.0;
        let storage = run.storage.name(Kernel::Msa).to_owned();
        let pipeline = run.pipeline.to_owned();
        topo_meta.insert(topo_hash.clone(), (storage.clone(), pipeline.clone()));
        return Ok(vec![build_verified_record(
            spec,
            regen,
            SolverKind::Msa,
            &storage,
            &pipeline,
            config.msa_reads,
            config.msa_sweeps,
            &run.reads,
            gpu_ms,
            wall_ms,
        )?]);
    }

    // Probe `(storage, pipeline)` once per topology with a 1-sweep dispatch so
    // all `chunk.len()` blocks share the full GPU-saturated batched `run_stream`.
    if !topo_meta.contains_key(topo_hash) {
        let probe_params = SampleParams {
            num_reads: config.msa_reads,
            num_sweeps: 1,
            seed: 1,
            ..Default::default()
        };
        let probe = sample_ising_tuned(
            device,
            &regens[0].graph,
            &probe_params,
            Kernel::Msa,
            Tuning::default(),
        )
        .map_err(|e| format!("MSA metadata probe for topology {topo_hash}: {e}"))?;
        topo_meta.insert(
            topo_hash.clone(),
            (
                probe.storage.name(Kernel::Msa).to_owned(),
                probe.pipeline.to_owned(),
            ),
        );
    }

    let (storage, pipeline) = topo_meta
        .get(topo_hash)
        .cloned()
        .ok_or_else(|| format!("missing cached MSA metadata for topology {topo_hash}"))?;

    // Batched same-topology MSA run via the production streaming engine.
    let batch_len = chunk.len();
    let (job_tx, job_rx) = tokio::sync::mpsc::channel::<StreamJob>(batch_len);
    let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<StreamResult>(batch_len);
    for (idx, (spec, regen)) in chunk.iter().zip(&regens).enumerate() {
        let params = SampleParams {
            num_reads: config.msa_reads,
            num_sweeps: config.msa_sweeps,
            seed: seed_from_nonce(&spec.nonce),
            ..Default::default()
        };
        job_tx
            .try_send(StreamJob {
                job_id: idx.to_le_bytes().to_vec(),
                graph: regen.graph.clone(),
                params,
                watermark: None,
            })
            .map_err(|e| format!("enqueue StreamJob {idx}: {e}"))?;
    }
    drop(job_tx);

    let gov = CountingGovernor::default();
    let cancel = CancelToken::default();
    let wall_start = Instant::now();
    run_stream(
        device,
        Kernel::Msa,
        job_rx,
        &out_tx,
        &gov,
        &cancel,
        StallPolicy::default(),
    );
    let batch_wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let batch_gpu_ms = gov.total_gpu_us() as f64 / 1000.0;
    drop(out_tx);

    let mut per_job: Vec<Option<Vec<SamplerResult>>> = vec![None; batch_len];
    while let Some(res) = out_rx.blocking_recv() {
        let id_bytes: [u8; std::mem::size_of::<usize>()] = res
            .job_id
            .as_slice()
            .try_into()
            .map_err(|_| format!("unexpected job_id length {}", res.job_id.len()))?;
        let idx = usize::from_le_bytes(id_bytes);
        let reads = match res.outcome {
            StreamOutcome::Completed(Ok(reads)) => reads,
            StreamOutcome::Completed(Err(err)) => {
                return Err(format!(
                    "MSA stream qblock {} failed: {err}",
                    chunk[idx].qblock_id
                ));
            }
            StreamOutcome::Cancelled => {
                return Err(format!(
                    "MSA stream qblock {} unexpectedly cancelled",
                    chunk[idx].qblock_id
                ));
            }
        };
        per_job[idx] = Some(reads);
    }

    let amortized_gpu_ms = batch_gpu_ms / batch_len as f64;
    let amortized_wall_ms = batch_wall_ms / batch_len as f64;
    let mut records = Vec::with_capacity(batch_len);
    for (idx, reads_opt) in per_job.into_iter().enumerate() {
        let reads = reads_opt.ok_or_else(|| {
            format!(
                "missing MSA stream result for qblock {}",
                chunk[idx].qblock_id
            )
        })?;
        records.push(build_verified_record(
            &chunk[idx],
            &regens[idx],
            SolverKind::Msa,
            &storage,
            &pipeline,
            config.msa_reads,
            config.msa_sweeps,
            &reads,
            amortized_gpu_ms,
            amortized_wall_ms,
        )?);
    }
    Ok(records)
}

#[cfg(feature = "measurements")]
fn run_msa_for_split(
    device: &MetalDevice,
    blocks: &[QBlockSpec],
    config: &ReplayConfig,
    completed: &mut HashSet<CompletedKey>,
) -> Result<(usize, usize), String> {
    let mut pending: Vec<QBlockSpec> = Vec::new();
    let mut skipped = 0usize;
    for blk in blocks {
        let key = (blk.split.clone(), "msa".to_owned(), blk.qblock_id);
        if completed.contains(&key) {
            skipped += 1;
        } else {
            pending.push(blk.clone());
        }
    }

    // Group pending blocks into contiguous same-topology runs, then chunk by `msa_batch`.
    let mut topo_meta: HashMap<String, (String, String)> = HashMap::new();
    let mut written = 0usize;
    let mut cursor = 0usize;
    while cursor < pending.len() {
        let topo_hash = &pending[cursor].topology_hash;
        let mut run_end = cursor + 1;
        while run_end < pending.len()
            && run_end - cursor < config.msa_batch
            && pending[run_end].topology_hash == *topo_hash
        {
            run_end += 1;
        }
        let records = run_msa_chunk(device, &pending[cursor..run_end], config, &mut topo_meta)?;
        append_records(&config.out, &records)?;
        for rec in &records {
            completed.insert((rec.split.clone(), rec.solver.clone(), rec.qblock_id));
        }
        written += records.len();
        cursor = run_end;
    }
    Ok((written, skipped))
}

#[cfg(feature = "measurements")]
fn run_torus_for_split(
    torus: &TorusSampler,
    blocks: &[QBlockSpec],
    config: &ReplayConfig,
    completed: &mut HashSet<CompletedKey>,
) -> Result<(usize, usize), String> {
    let mut written = 0usize;
    let mut skipped = 0usize;
    for spec in blocks {
        let key = (spec.split.clone(), "torus".to_owned(), spec.qblock_id);
        if completed.contains(&key) {
            skipped += 1;
            continue;
        }
        let regen = spec.regenerate()?;
        let params = SampleParams {
            num_reads: config.torus_reads,
            num_sweeps: config.torus_sweeps,
            seed: seed_from_nonce(&spec.nonce),
            ..Default::default()
        };
        let wall_start = Instant::now();
        let (reads, timings) = torus
            .sample_with_chunk_timings(&regen.graph, &params, None)
            .map_err(|e| format!("Torus sample qblock {}: {e}", spec.qblock_id))?;
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = timings.anneal_gpu_ms.iter().sum::<f64>() + timings.bisect_gpu_ms;
        let (storage, pipeline) = match torus.storage_for(regen.graph.num_nodes()) {
            TorusStorage::Shared => ("shared", "torus_anneal_tg"),
            TorusStorage::Global => ("global", "torus_anneal_global"),
        };
        let rec = build_verified_record(
            spec,
            &regen,
            SolverKind::Torus,
            storage,
            pipeline,
            config.torus_reads,
            config.torus_sweeps,
            &reads,
            gpu_ms,
            wall_ms,
        )?;
        append_records(&config.out, std::slice::from_ref(&rec))?;
        completed.insert(key);
        written += 1;
    }
    Ok((written, skipped))
}

#[cfg(feature = "measurements")]
#[test]
#[ignore = "GPU replay benchmark over staged Proton Drive qblocks; run with --features measurements -- --ignored --nocapture"]
fn qblocks_database_replay() {
    let config = ReplayConfig::from_env().expect("replay config");
    let splits = discover_splits(&config.root).expect("discover splits");
    validate_output_path(&config.out, &config.root, &splits).expect("validate output path");
    let expected_params = config.expected_solver_params();
    let mut completed =
        load_completed_keys(&config.out, &expected_params).expect("load completed keys");

    let active_splits = select_active_splits(splits, config.splits_filter.as_deref())
        .expect("select active splits");

    let msa_device = config
        .solvers
        .contains(&SolverKind::Msa)
        .then(|| MetalDevice::open(0).expect("open Metal device 0 for MSA"));
    let torus_sampler = config
        .solvers
        .contains(&SolverKind::Torus)
        .then(|| TorusSampler::open(0).expect("open TorusSampler on device 0"));

    let mut total_written = 0usize;
    let mut total_skipped = 0usize;

    for split in &active_splits {
        let all_blocks = match split.kind {
            SplitKind::StandardV1 => {
                load_v1_split(&split.name, &split.dir.join("qblocks.json")).expect("load v1 split")
            }
            SplitKind::Aglais120Checkpoint => {
                load_aglais120_checkpoint_split(&split.name, &split.dir)
                    .expect("load aglais-120 checkpoint split")
            }
            SplitKind::ExcludedLegacy
            | SplitKind::SupersededAglais120
            | SplitKind::ExcludedUnsupportedV1Aglais120 => unreachable!(),
        };
        let selected = select_blocks(&all_blocks, config.stride, config.sample_n, config.limit);
        let _ = writeln!(
            io::stdout().lock(),
            "SPLIT {}: loaded {} total, selected {} blocks",
            split.name,
            all_blocks.len(),
            selected.len()
        );

        for &solver in &config.solvers {
            let (written, skipped) = match solver {
                SolverKind::Msa => run_msa_for_split(
                    msa_device.as_ref().expect("MSA device"),
                    &selected,
                    &config,
                    &mut completed,
                )
                .expect("MSA split replay"),
                SolverKind::Torus => run_torus_for_split(
                    torus_sampler.as_ref().expect("Torus sampler"),
                    &selected,
                    &config,
                    &mut completed,
                )
                .expect("Torus split replay"),
            };
            total_written += written;
            total_skipped += skipped;
            let _ = writeln!(
                io::stdout().lock(),
                "  {} [{}]: written={written}, skipped_existing={skipped}",
                split.name,
                solver.as_str()
            );
        }
    }

    let _ = writeln!(
        io::stdout().lock(),
        "DONE: total_written={total_written}, total_skipped={total_skipped}, out={}",
        config.out.display()
    );
}

// ---------------------------------------------------------------------------
// Host unit test (runs with or without `measurements`)
// ---------------------------------------------------------------------------

#[test]
fn replay_loader_verifies_nonces_and_skips_legacy() {
    // 1. Checked-in 60-block fixture paired with advantage2-system1.edges.
    let fixture_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let fixture_blocks = load_checked_in_fixture(
        &fixture_dir.join("testnet-qblocks-3191-3250.json"),
        &fixture_dir.join("advantage2-system1.edges"),
    )
    .expect("checked-in fixture must load");
    assert_eq!(fixture_blocks.len(), 60);
    for blk in &fixture_blocks {
        let regenerated = blk.regenerate().expect("fixture block must regenerate");
        assert_eq!(regenerated.graph.num_nodes(), 4_577);
        assert_eq!(regenerated.graph.edges.len(), 41_515);
    }

    // 2. Exact aglais-120 qblock #1 golden vector (SS58 -> AccountId32 -> BLAKE2b-256 -> derive_nonce).
    let last_proof =
        parse_hex_32("0xc7145a3f75f272fd19d27cf4466567f6fd893b87098d6b604078d467590b0e54")
            .expect("last_proof hex");
    let account = ss58_decode_account32("5GhrMivCY2oJ9UzxRxSVz7VbLBrEmUGa8wJtk7fVLbgyfYc4")
        .expect("ss58 decode");
    assert_eq!(
        to_hex(&account),
        "cd45a168a6bdb7199e484d0296a803130da0911d66c2ee9effdf930caab01f86"
    );
    let miner_hash = blake2b_256(&account);
    assert_eq!(
        to_hex(&miner_hash),
        "5e90a8db91fbf98da0db2999dcacd88fc42a879be9500e5d7316f0da10e91226"
    );
    let salt = parse_hex_32("0x0100000000000000000000000000000000000000000000000000000000000000")
        .expect("salt hex");
    let nonce = derive_qblock_nonce(last_proof, miner_hash, salt);
    assert_eq!(
        to_hex(&nonce),
        "1ef31f69416f52d3c2a1f44d60f2742b16e9054bded5f8ae4735b7264a448a2f"
    );

    // 3. Second golden vector from rust-testnet_0625-0907 (qblock 3250) + v1 nonce verification.
    let rt_last_proof =
        parse_hex_32("0xdc2c4eb878fd680fb39877cc1f4681c0d6e354293a4f1728d7cefe4b13c9223a")
            .expect("rt last_proof");
    let rt_account =
        ss58_decode_account32("5FzYM8BxyDE7GwT77wj3FFaahP8N2XJw4FcAKFjZeSGCqawv").expect("rt ss58");
    let rt_salt = parse_hex_32("1742f766233ed8f9dd1be63937d743ee4ac8c42ac025b826f997999bd96ebc91")
        .expect("rt salt");
    assert_eq!(
        to_hex(&derive_qblock_nonce(
            rt_last_proof,
            blake2b_256(&rt_account),
            rt_salt
        )),
        "036a047390f54eef117064f7670dc821468ccd183e410e7b49a66e585142fa10"
    );

    // Verify load_v1_split accepts matching derived nonces and rejects mismatched ones,
    // and remaps non-contiguous hardware node IDs to dense 0..n.
    let tmp = tempfile::tempdir().expect("tempdir");
    let v1_good = tmp.path().join("v1_good.json");
    fs::write(
        &v1_good,
        r#"{
          "topologies": {
            "abcd": {
              "nodes": [10, 20, 42],
              "edges": [[10, 20], [20, 42]],
              "allowed_h_values": {"Set": [0]},
              "allowed_j_values": {"Set": [-1000, 1000]}
            }
          },
          "blocks": [{
            "qblock_id": 3250,
            "fresh": false,
            "nonce_seed": "036a047390f54eef117064f7670dc821468ccd183e410e7b49a66e585142fa10",
            "energy_milli": -2000,
            "difficulty": {"max_energy_milli": -1000},
            "topology_hash": "abcd",
            "miner": "5FzYM8BxyDE7GwT77wj3FFaahP8N2XJw4FcAKFjZeSGCqawv",
            "salt": "1742f766233ed8f9dd1be63937d743ee4ac8c42ac025b826f997999bd96ebc91",
            "last_proof_block_hash": "0xdc2c4eb878fd680fb39877cc1f4681c0d6e354293a4f1728d7cefe4b13c9223a"
          }]
        }"#,
    )
    .unwrap();
    let loaded_good = load_v1_split("synthetic", &v1_good).expect("valid v1 split");
    assert_eq!(loaded_good.len(), 1);
    assert_eq!(loaded_good[0].split, "synthetic");
    assert_eq!(loaded_good[0].topology_hash, "abcd");
    assert_eq!(loaded_good[0].winning_energy_milli, -2000);
    assert_eq!(loaded_good[0].target_energy_milli, -1000);
    let regen_good = loaded_good[0].regenerate().expect("regen remapped topo");
    assert_eq!(regen_good.graph.num_nodes(), 3);
    assert_eq!(regen_good.graph.edges.as_ref(), &[(0, 1), (1, 2)]);

    let v1_bad = tmp.path().join("v1_bad.json");
    fs::write(
        &v1_bad,
        fs::read_to_string(&v1_good).unwrap().replace(
            "036a047390f54eef117064f7670dc821468ccd183e410e7b49a66e585142fa10",
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        ),
    )
    .unwrap();
    let bad_err = load_v1_split("synthetic", &v1_bad).unwrap_err();
    assert!(
        bad_err.contains("nonce_seed mismatch"),
        "expected nonce_seed mismatch, got {bad_err}"
    );

    // 4. Split classification: legacy-python excluded, superseded aglais-120 skipped when checkpoint present.
    fs::create_dir_all(
        tmp.path()
            .join("qblocks-v1/legacy-python_0417-0521_n4578_e41531"),
    )
    .unwrap();
    fs::write(
        tmp.path()
            .join("qblocks-v1/legacy-python_0417-0521_n4578_e41531/blocks.jsonl"),
        "{}\n",
    )
    .unwrap();
    fs::create_dir_all(
        tmp.path()
            .join("qblocks-v1/aglais-120_1113-1114_n4575_e41474"),
    )
    .unwrap();
    fs::write(
        tmp.path()
            .join("qblocks-v1/aglais-120_1113-1114_n4575_e41474/qblocks.json"),
        "{}",
    )
    .unwrap();
    fs::create_dir_all(tmp.path().join("qblocks-aglais-120-checkpoint-20261201")).unwrap();
    fs::write(
        tmp.path()
            .join("qblocks-aglais-120-checkpoint-20261201/qblocks.json"),
        "{}",
    )
    .unwrap();
    fs::write(
        tmp.path()
            .join("qblocks-aglais-120-checkpoint-20261201/decoded-storage.json"),
        "{}",
    )
    .unwrap();
    let splits = discover_splits(tmp.path()).expect("discover");
    assert!(splits.iter().any(|s| {
        s.name == "legacy-python_0417-0521_n4578_e41531"
            && s.kind == SplitKind::ExcludedLegacy
            && s.dir.ends_with("legacy-python_0417-0521_n4578_e41531")
    }));
    assert!(splits.iter().any(|s| {
        s.name == "aglais-120_1113-1114_n4575_e41474" && s.kind == SplitKind::SupersededAglais120
    }));
    assert!(splits.iter().any(|s| {
        s.name == "qblocks-aglais-120-checkpoint-20261201"
            && s.kind == SplitKind::Aglais120Checkpoint
    }));

    // 5. Subsampling helpers (stride, uniform sample_n, limit).
    let nums: Vec<usize> = (0..10).collect();
    assert_eq!(select_blocks(&nums, Some(3), None, None), vec![0, 3, 6, 9]);
    assert_eq!(select_blocks(&nums, None, Some(4), None), vec![0, 2, 5, 7]);
    assert_eq!(select_blocks(&nums, None, None, Some(3)), vec![0, 1, 2]);

    // 6. Resume deduplication (including graceful truncation of a partial trailing line).
    let out_path = tmp.path().join("resume.jsonl");
    fs::write(
        &out_path,
        "{\"split\":\"s1\",\"solver\":\"msa\",\"qblock_id\":10}\n{\"split\":\"s1\",\"solver\":\"torus\",\"qblock_id\":10}\n{\"split\":\"s1\",\"solver\":\"msa\",\"qblo",
    )
    .unwrap();
    let seen = load_completed_keys(&out_path, &HashMap::new()).expect("load resume keys");
    assert_eq!(seen.len(), 2);
    assert!(seen.contains(&("s1".to_owned(), "msa".to_owned(), 10)));
    assert!(seen.contains(&("s1".to_owned(), "torus".to_owned(), 10)));
    let cleaned = fs::read_to_string(&out_path).unwrap();
    assert_eq!(cleaned.lines().count(), 2);
}

#[test]
fn resume_restores_missing_newline_on_valid_unterminated_final_record() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let out_path = tmp.path().join("unterminated.jsonl");
    let rec1 = r#"{"split":"s1","solver":"msa","qblock_id":1,"reads":64,"sweeps":4096}"#;
    fs::write(&out_path, rec1).unwrap();

    let mut expected = HashMap::new();
    expected.insert("msa".to_owned(), (64, 4096));

    // First restart: recovers rec1 AND restores trailing newline.
    let seen1 = load_completed_keys(&out_path, &expected).expect("recover unterminated record");
    assert_eq!(seen1.len(), 1);
    assert!(seen1.contains(&("s1".to_owned(), "msa".to_owned(), 1)));
    let after_recover = fs::read_to_string(&out_path).unwrap();
    assert!(
        after_recover.ends_with('\n'),
        "expected trailing newline to be restored, got {after_recover:?}"
    );

    // Append a second record (simulating subsequent batch append) and reload on second restart.
    let rec2 =
        "{\"split\":\"s1\",\"solver\":\"msa\",\"qblock_id\":2,\"reads\":64,\"sweeps\":4096}\n";
    let mut file = OpenOptions::new().append(true).open(&out_path).unwrap();
    file.write_all(rec2.as_bytes()).unwrap();
    file.flush().unwrap();

    let seen2 = load_completed_keys(&out_path, &expected).expect("reload after append");
    assert_eq!(seen2.len(), 2);
    assert!(seen2.contains(&("s1".to_owned(), "msa".to_owned(), 1)));
    assert!(seen2.contains(&("s1".to_owned(), "msa".to_owned(), 2)));
}

#[test]
fn resume_truncates_only_eof_partial_tail_and_protects_archive_inputs() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // (a) Valid unrelated JSON object without trailing newline (e.g. single-line qblocks.json)
    //     must fail cleanly and NOT be truncated.
    let unrelated_path = tmp.path().join("qblocks_like.json");
    let unrelated_contents = r#"{"blocks":[],"topologies":{}}"#;
    fs::write(&unrelated_path, unrelated_contents).unwrap();
    let err = load_completed_keys(&unrelated_path, &HashMap::new()).unwrap_err();
    assert!(
        err.contains("corrupt JSONL line 1"),
        "expected corrupt JSONL error, got {err}"
    );
    assert_eq!(
        fs::read_to_string(&unrelated_path).unwrap(),
        unrelated_contents,
        "unrelated JSON file must not be truncated"
    );

    // (b) Genuinely truncated is_eof() trailing partial line IS truncated cleanly.
    let partial_path = tmp.path().join("partial_eof.jsonl");
    let valid_line = "{\"split\":\"s1\",\"solver\":\"msa\",\"qblock_id\":10}\n";
    let partial_line = "{\"split\":\"s1\",\"solver\":\"msa\",\"qblock_id\":";
    fs::write(&partial_path, format!("{valid_line}{partial_line}")).unwrap();
    let seen = load_completed_keys(&partial_path, &HashMap::new()).expect("truncate eof partial");
    assert_eq!(seen.len(), 1);
    assert_eq!(fs::read_to_string(&partial_path).unwrap(), valid_line);

    // (c) Discovered archive input path passed as QUIP_QBLOCKS_OUT is rejected without modifying it.
    let split_dir = tmp.path().join("qblocks-v1/aglais-1_0001-0002_n10_e20");
    fs::create_dir_all(&split_dir).unwrap();
    let archive_qblocks = split_dir.join("qblocks.json");
    fs::write(&archive_qblocks, unrelated_contents).unwrap();
    let splits = discover_splits(tmp.path()).expect("discover");
    let out_err = validate_output_path(&archive_qblocks, tmp.path(), &splits).unwrap_err();
    assert!(
        out_err.contains("archive input path"),
        "expected archive input path rejection, got {out_err}"
    );
    assert_eq!(
        fs::read_to_string(&archive_qblocks).unwrap(),
        unrelated_contents
    );
}

#[test]
fn isolated_v1_aglais120_without_checkpoint_is_excluded() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp
        .path()
        .join("qblocks-v1/aglais-120_1113-1114_n4575_e41474");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("qblocks.json"), "{}").unwrap();

    let splits = discover_splits(tmp.path()).expect("discover");
    assert_eq!(splits.len(), 1);
    assert_eq!(splits[0].name, "aglais-120_1113-1114_n4575_e41474");
    assert_ne!(splits[0].kind, SplitKind::StandardV1);
    assert_eq!(splits[0].kind, SplitKind::ExcludedUnsupportedV1Aglais120);
}

#[test]
fn resume_rejects_conflicting_reads_or_sweeps_for_active_solver() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let out_path = tmp.path().join("conflict.jsonl");
    fs::write(
        &out_path,
        "{\"split\":\"s1\",\"solver\":\"msa\",\"qblock_id\":1,\"reads\":64,\"sweeps\":4096}\n\
         {\"split\":\"s1\",\"solver\":\"torus\",\"qblock_id\":1,\"reads\":64,\"sweeps\":2000}\n",
    )
    .unwrap();

    let mut expected = HashMap::new();
    expected.insert("msa".to_owned(), (64, 14_336));
    let err = load_completed_keys(&out_path, &expected).unwrap_err();
    assert!(
        err.contains("QUIP_QBLOCKS_OUT"),
        "expected error suggesting separate QUIP_QBLOCKS_OUT, got {err}"
    );

    // Inactive solver conflict does not trigger an error when only torus is active.
    let mut torus_only = HashMap::new();
    torus_only.insert("torus".to_owned(), (64, 2_000));
    let seen = load_completed_keys(&out_path, &torus_only).expect("torus matches");
    assert_eq!(seen.len(), 2);
}

#[test]
fn config_rejects_zero_counts_and_ambiguous_subsampling_or_unmatched_splits() {
    let base_map = || -> HashMap<&'static str, &'static str> {
        HashMap::from([
            ("QUIP_QBLOCKS_ROOT", "/tmp/root"),
            ("QUIP_QBLOCKS_OUT", "/tmp/out.jsonl"),
        ])
    };

    for zero_key in [
        "QUIP_QBLOCKS_MSA_READS",
        "QUIP_QBLOCKS_MSA_SWEEPS",
        "QUIP_QBLOCKS_TORUS_READS",
        "QUIP_QBLOCKS_TORUS_SWEEPS",
        "QUIP_QBLOCKS_MSA_BATCH",
        "QUIP_QBLOCKS_STRIDE",
        "QUIP_QBLOCKS_SAMPLE_N",
    ] {
        let mut map = base_map();
        map.insert(zero_key, "0");
        let err = ReplayConfig::from_lookup(|k| map.get(k).map(|v| (*v).to_owned())).unwrap_err();
        assert!(
            err.contains(zero_key) && err.contains(">= 1"),
            "expected >= 1 error for {zero_key}, got {err}"
        );
    }

    // Reject STRIDE + SAMPLE_N together.
    let mut both = base_map();
    both.insert("QUIP_QBLOCKS_STRIDE", "10");
    both.insert("QUIP_QBLOCKS_SAMPLE_N", "100");
    let err = ReplayConfig::from_lookup(|k| both.get(k).map(|v| (*v).to_owned())).unwrap_err();
    assert!(
        err.contains("QUIP_QBLOCKS_STRIDE") && err.contains("QUIP_QBLOCKS_SAMPLE_N"),
        "expected ambiguous subsampling error, got {err}"
    );

    // Reject unmatched QUIP_QBLOCKS_SPLITS entries.
    let splits = vec![DiscoveredSplit {
        name: "aglais-1_0001-0002_n10_e20".to_owned(),
        dir: PathBuf::from("/tmp/root/aglais-1_0001-0002_n10_e20"),
        kind: SplitKind::StandardV1,
    }];
    let filter = vec![
        "aglais-1_0001-0002_n10_e20".to_owned(),
        "misspelled-split".to_owned(),
    ];
    let split_err = select_active_splits(splits, Some(&filter)).unwrap_err();
    assert!(
        split_err.contains("misspelled-split"),
        "expected unmatched split name in error, got {split_err}"
    );
}

#[test]
fn validate_output_path_allows_replay_results_in_split_dir_across_restarts() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let split_dir = tmp.path().join("aglais-1_0001-0002_n10_e20");
    fs::create_dir_all(&split_dir).unwrap();
    let archive_qblocks = split_dir.join("qblocks.json");
    fs::write(&archive_qblocks, "{}").unwrap();

    let splits = discover_splits(&split_dir).expect("discover");
    assert_eq!(splits.len(), 1);

    let results_path = split_dir.join("results.jsonl");
    validate_output_path(&results_path, &split_dir, &splits)
        .expect("results.jsonl should be allowed before creation");

    fs::write(
        &results_path,
        "{\"split\":\"aglais-1_0001-0002_n10_e20\",\"solver\":\"msa\",\"qblock_id\":1}\n",
    )
    .unwrap();
    validate_output_path(&results_path, &split_dir, &splits)
        .expect("results.jsonl should still be allowed on restart");

    let qblocks_err = validate_output_path(&archive_qblocks, &split_dir, &splits).unwrap_err();
    assert!(
        qblocks_err.contains("archive input path"),
        "expected archive input path rejection, got {qblocks_err}"
    );

    let dir_err = validate_output_path(&split_dir, &split_dir, &splits).unwrap_err();
    assert!(
        dir_err.contains("directory"),
        "expected directory rejection, got {dir_err}"
    );

    let legacy_dir = tmp.path().join("legacy-python_0417-0521_n4578_e41531");
    fs::create_dir_all(&legacy_dir).unwrap();
    fs::write(legacy_dir.join("blocks.jsonl"), "{}\n\n{}\n{}\n").unwrap();
    assert_eq!(count_excluded_legacy_blocks(&legacy_dir), Some(3));
    let missing_dir = tmp.path().join("legacy-missing");
    assert_eq!(count_excluded_legacy_blocks(&missing_dir), None);
}
