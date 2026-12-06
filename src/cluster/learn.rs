//! Measurements and predictions shared by screening, scheduling, and gates.

use serde::{Deserialize, Serialize};

pub(super) const STAGES: usize = 4;
pub(super) const GATES: [f64; 4] = [0.5, 0.625, 0.75, 0.875];
pub(super) type Scores = [Option<f64>; STAGES];

/// Seeds partition observations before their outcomes are known.
pub(super) fn holdout(seed: u64) -> bool {
    mix(seed).is_multiple_of(5)
}

pub(super) fn audit(seed: u64) -> bool {
    mix(seed ^ 0x418b_a731).is_multiple_of(16)
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct StatsKey {
    pub family: String,
    pub revision: u32,
    pub params: Vec<u8>,
    pub topology: [u8; 32],
    pub solver: String,
    pub job: String,
    pub hardware: String,
}

impl StatsKey {
    pub(super) fn same_problem(&self, other: &Self) -> bool {
        self.family == other.family
            && self.revision == other.revision
            && self.params == other.params
            && self.topology == other.topology
            && self.solver == other.solver
            && self.hardware == other.hardware
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) struct Pair {
    pub x: f64,
    pub y: f64,
}

/// Separate training and validation windows. Validation outcomes never fit the line.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Regression {
    pub train: Vec<Pair>,
    pub validation: Vec<Pair>,
}

impl Regression {
    pub(super) fn add(&mut self, x: f64, y: f64, held_out: bool) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        let rows = if held_out {
            &mut self.validation
        } else {
            &mut self.train
        };
        rows.push(Pair { x, y });
        if rows.len() > 128 {
            rows.remove(0);
        }
    }

    fn moments(&self) -> Option<(f64, f64, f64, f64, f64)> {
        if self.train.len() < 3 {
            return None;
        }
        let n = self.train.len() as f64;
        let mx = self.train.iter().map(|p| p.x).sum::<f64>() / n;
        let my = self.train.iter().map(|p| p.y).sum::<f64>() / n;
        let xx = self.train.iter().map(|p| (p.x - mx).powi(2)).sum::<f64>();
        if xx <= f64::EPSILON {
            return None;
        }
        let slope = self
            .train
            .iter()
            .map(|p| (p.x - mx) * (p.y - my))
            .sum::<f64>()
            / xx;
        let mse = self
            .train
            .iter()
            .map(|p| (p.y - my - slope * (p.x - mx)).powi(2))
            .sum::<f64>()
            / (n - 2.0);
        Some((mx, my, xx, slope, mse.max(0.0)))
    }

    pub(super) fn predict(&self, x: f64) -> Option<f64> {
        let (mx, my, _, slope, _) = self.moments()?;
        Some(my + slope * (x - mx))
    }

    /// A one-sided 99.5% Student bound, widened by held-out prediction error.
    /// Four gates share a 2% nominal error budget. This is a model assumption,
    /// not a distribution-free coverage claim.
    pub(super) fn lower_bound(&self, x: f64) -> f64 {
        let Some((mx, my, xx, slope, mse)) = self.moments() else {
            return f64::NEG_INFINITY;
        };
        if self.train.len() < 6 || self.validation.len() < 3 {
            return f64::NEG_INFINITY;
        }
        let n = self.train.len() as f64;
        let validation_mse = self
            .validation
            .iter()
            .map(|p| (p.y - my - slope * (p.x - mx)).powi(2))
            .sum::<f64>()
            / self.validation.len() as f64;
        let error = mse.max(validation_mse);
        let df = (self.train.len() - 2).min(self.validation.len() - 1);
        let radius = student_995(df) * (error * (1.0 + 1.0 / n + (x - mx).powi(2) / xx)).sqrt();
        my + slope * (x - mx) - radius
    }

    /// Gaussian predictive tail with the same spread as the gate bound. A count of
    /// held-out wins gives every candidate the same floor chance while no held-out
    /// solve has reached the target, which hides better screen scores.
    pub(super) fn chance(&self, x: f64, target: f64) -> Option<f64> {
        let (mx, my, xx, slope, mse) = self.moments()?;
        if self.validation.len() < 3 {
            return None;
        }
        let n = self.train.len() as f64;
        let validation_mse = self
            .validation
            .iter()
            .map(|p| (p.y - my - slope * (p.x - mx)).powi(2))
            .sum::<f64>()
            / self.validation.len() as f64;
        let spread = (mse.max(validation_mse) * (1.0 + 1.0 / n + (x - mx).powi(2) / xx))
            .sqrt()
            .max(1.0);
        let predicted = my + slope * (x - mx);
        Some(normal_cdf((target - predicted) / spread).clamp(1e-12, 1.0 - 1e-12))
    }

    pub(super) fn validation_rmse(&self) -> Option<f64> {
        if self.validation.is_empty() {
            return None;
        }
        let mut error = 0.0;
        for p in &self.validation {
            error += (self.predict(p.x)? - p.y).powi(2);
        }
        Some((error / self.validation.len() as f64).sqrt())
    }
}

/// Upper-rounded t(0.995, df). Rounding the degrees of freedom down widens the bound.
fn student_995(df: usize) -> f64 {
    match df {
        0 | 1 => 63.657,
        2 => 9.925,
        3 => 5.841,
        4 => 4.605,
        5 => 4.033,
        6 => 3.708,
        7 => 3.500,
        8 => 3.356,
        9 => 3.250,
        10..=14 => 3.170,
        15..=19 => 2.947,
        20..=29 => 2.846,
        30..=59 => 2.750,
        _ => 2.661,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ScreenRow {
    pub scores: [f64; STAGES],
    pub winner: bool,
    pub held_out: bool,
    pub evaluation: bool,
}

/// One Gaussian discriminant with a pooled covariance. Missing stages are
/// marginalized, so every available score contributes on the same probability scale.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Predictor {
    weights: [[f64; STAGES]; 16],
    intercepts: [f64; 16],
    policy: [StagePolicy; 16],
    test_brier: [f64; 16],
    pub prior: f64,
    pub validation_count: usize,
    pub evaluation_count: usize,
    pub stage_seconds: [f64; STAGES],
    pub long_seconds: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct StagePolicy {
    loss: f64,
    cutoff: f64,
    information: [Vec<(f64, f64)>; STAGES],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StageAction {
    Skip,
    Run,
    Reject,
}

fn solve(mut a: [[f64; STAGES]; STAGES], mut b: [f64; STAGES], mask: usize) -> [f64; STAGES] {
    for i in 0..STAGES {
        if mask & (1 << i) == 0 {
            a[i] = [0.0; STAGES];
            a[i][i] = 1.0;
            b[i] = 0.0;
            for (j, row) in a.iter_mut().enumerate() {
                if j != i {
                    row[i] = 0.0;
                }
            }
        }
    }
    for i in 0..STAGES {
        let pivot = a[i][i];
        for value in &mut a[i][i..] {
            *value /= pivot;
        }
        b[i] /= pivot;
        for k in 0..STAGES {
            if k == i {
                continue;
            }
            let factor = a[k][i];
            let pivot_row = a[i];
            for (j, coefficient) in pivot_row.iter().enumerate().skip(i) {
                a[k][j] -= factor * coefficient;
            }
            b[k] -= factor * b[i];
        }
    }
    b
}

impl Predictor {
    pub(super) fn fit(
        rows: &[ScreenRow],
        seconds: [f64; STAGES],
        long_seconds: f64,
    ) -> Result<Self, String> {
        let mut counts = [0_usize; 2];
        let mut means = [[0.0; STAGES]; 2];
        for row in rows.iter().filter(|r| !r.held_out) {
            let class = usize::from(row.winner);
            counts[class] += 1;
            for (mean, score) in means[class].iter_mut().zip(row.scores) {
                *mean += score;
            }
        }
        if counts.iter().any(|&n| n < 2)
            || long_seconds <= 0.0
            || !long_seconds.is_finite()
            || seconds.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("calibration needs both classes and finite stage costs".into());
        }
        for (mean, n) in means.iter_mut().zip(counts) {
            for value in mean {
                *value /= n as f64;
            }
        }
        let mut covariance = [[0.0; STAGES]; STAGES];
        for row in rows.iter().filter(|r| !r.held_out) {
            let mean = means[usize::from(row.winner)];
            for i in 0..STAGES {
                for j in 0..STAGES {
                    covariance[i][j] += (row.scores[i] - mean[i]) * (row.scores[j] - mean[j]);
                }
            }
        }
        let mut scales = [0.0; STAGES];
        for i in 0..STAGES {
            scales[i] = (covariance[i][i] / (counts[0] + counts[1] - 2) as f64)
                .sqrt()
                .max(1e-9);
        }
        for i in 0..STAGES {
            for j in 0..STAGES {
                covariance[i][j] /= (counts[0] + counts[1] - 2) as f64 * scales[i] * scales[j];
            }
            // Shrink a nearly singular covariance rather than double-counting correlated screens.
            covariance[i][i] += 0.05;
        }
        let prior = counts[1] as f64 / (counts[0] + counts[1]) as f64;
        let mut model = Self {
            prior,
            stage_seconds: seconds,
            long_seconds,
            ..Self::default()
        };
        for mask in 0..16 {
            let delta = std::array::from_fn(|i| (means[1][i] - means[0][i]) / scales[i]);
            let weights = solve(covariance, delta, mask);
            model.intercepts[mask] = (prior / (1.0 - prior)).ln();
            for i in 0..STAGES {
                model.weights[mask][i] = weights[i] / scales[i];
                model.intercepts[mask] -=
                    0.5 * weights[i] * (means[0][i] + means[1][i]) / scales[i];
            }
        }
        let policy_rows: Vec<_> = rows
            .iter()
            .filter(|r| r.held_out && !r.evaluation)
            .collect();
        let test_rows: Vec<_> = rows.iter().filter(|r| r.evaluation).collect();
        if policy_rows.is_empty() || test_rows.is_empty() {
            return Err("calibration needs separate policy and evaluation salts".into());
        }
        model.validation_count = policy_rows.len();
        model.evaluation_count = test_rows.len();
        let predictions: Vec<[f64; 16]> = policy_rows
            .iter()
            .map(|row| std::array::from_fn(|mask| model.probability(Self::row_scores(row, mask))))
            .collect();
        for mask in 0..16 {
            model.policy[mask].loss = policy_rows
                .iter()
                .zip(&predictions)
                .map(|(r, p)| (p[mask] - f64::from(r.winner)).powi(2))
                .sum::<f64>()
                / policy_rows.len() as f64;
            model.test_brier[mask] = test_rows
                .iter()
                .map(|r| {
                    (model.probability(Self::row_scores(r, mask)) - f64::from(r.winner)).powi(2)
                })
                .sum::<f64>()
                / test_rows.len() as f64;
            let mut random: Vec<_> = policy_rows
                .iter()
                .zip(&predictions)
                .filter(|(r, _)| !r.winner)
                .map(|(_, p)| p[mask])
                .collect();
            random.sort_by(f64::total_cmp);
            let fraction = (seconds.iter().sum::<f64>() / long_seconds).clamp(0.0, 1.0);
            let tail = ((random.len() as f64 * fraction).ceil() as usize)
                .max(20)
                .min(random.len());
            model.policy[mask].cutoff = if random.len() < 20 {
                0.0
            } else {
                random[random.len() - tail]
            };
        }
        for mask in 0..16 {
            let mut order: Vec<_> = (0..policy_rows.len()).collect();
            order.sort_by(|&a, &b| predictions[a][mask].total_cmp(&predictions[b][mask]));
            for stage in 0..STAGES {
                let after = mask | (1 << stage);
                let cutoff = model.policy[after].cutoff;
                for group in order.chunks(64) {
                    let mean = group.iter().map(|&i| predictions[i][mask]).sum::<f64>()
                        / group.len() as f64;
                    let gain = group
                        .iter()
                        .map(|&i| {
                            (predictions[i][after] - cutoff).max(0.0)
                                - (predictions[i][mask] - cutoff).max(0.0)
                        })
                        .sum::<f64>()
                        / group.len() as f64;
                    model.policy[mask].information[stage].push((mean, gain));
                }
            }
        }
        Ok(model)
    }

    pub(super) fn ready(&self) -> bool {
        self.prior > 0.0 && self.prior < 1.0
    }

    pub(super) fn probability(&self, scores: Scores) -> f64 {
        if !self.ready() {
            return 0.5;
        }
        let mask = Self::mask(scores);
        let mut log_odds = self.intercepts[mask];
        for (weight, value) in self.weights[mask].iter().zip(scores) {
            if let Some(x) = value {
                log_odds += weight * x;
            }
        }
        1.0 / (1.0 + (-log_odds.clamp(-40.0, 40.0)).exp())
    }

    fn row_scores(row: &ScreenRow, mask: usize) -> Scores {
        std::array::from_fn(|i| (mask & (1 << i) != 0).then_some(row.scores[i]))
    }

    pub(super) fn mask(scores: Scores) -> usize {
        scores
            .iter()
            .enumerate()
            .fold(0, |m, (i, x)| m | (usize::from(x.is_some()) << i))
    }

    /// The threshold never selects a tail with fewer than 20 calibration salts.
    pub(super) fn cutoff(&self, mask: usize) -> f64 {
        self.policy[mask].cutoff
    }

    pub(super) fn validation_brier(&self) -> Option<(f64, f64)> {
        self.ready()
            .then_some((self.test_brier[0], self.test_brier[15]))
    }

    pub(super) fn useful(&self, mask: usize, stage: usize) -> bool {
        if !self.ready() {
            return true;
        }
        let gain = self.policy[mask].loss - self.policy[mask | (1 << stage)].loss;
        gain > self.stage_seconds[stage] * self.prior / self.long_seconds.max(1e-9)
    }

    pub(super) fn stage_action(&self, scores: Scores, stage: usize) -> StageAction {
        if !self.ready() {
            return StageAction::Run;
        }
        let mask = Self::mask(scores);
        if !self.useful(mask, stage) {
            return StageAction::Skip;
        }
        let probability = self.probability(scores);
        let points = &self.policy[mask].information[stage];
        let gain = points
            .iter()
            .min_by(|a, b| {
                (a.0 - probability)
                    .abs()
                    .total_cmp(&(b.0 - probability).abs())
            })
            .map_or(0.0, |p| p.1);
        if gain > self.stage_seconds[stage] * self.prior / self.long_seconds.max(1e-9) {
            StageAction::Run
        } else if probability >= self.cutoff(mask) {
            StageAction::Skip
        } else {
            StageAction::Reject
        }
    }

    /// Replay the live stage decisions without rerunning the measured stages.
    pub(super) fn selected_scores(&self, all: [f64; STAGES], structural: bool) -> (Scores, bool) {
        let mut scores = [None; STAGES];
        if structural && self.useful(0, 0) {
            scores[0] = Some(all[0]);
        }
        for stage in 1..STAGES {
            match self.stage_action(scores, stage) {
                StageAction::Run => scores[stage] = Some(all[stage]),
                StageAction::Skip => {}
                StageAction::Reject => return (scores, false),
            }
        }
        let kept = self.probability(scores) >= self.cutoff(Self::mask(scores));
        (scores, kept)
    }

    /// Test the entire selected cascade on salts excluded from both fitting and policy selection.
    pub(super) fn cascade_validation(
        &self,
        rows: &[ScreenRow],
        structural: bool,
    ) -> (usize, usize, usize, usize) {
        let (mut winners, mut winners_kept, mut random, mut random_kept) = (0, 0, 0, 0);
        for row in rows.iter().filter(|r| r.evaluation) {
            let (_, kept) = self.selected_scores(row.scores, structural);
            if row.winner {
                winners += 1;
                winners_kept += usize::from(kept);
            } else {
                random += 1;
                random_kept += usize::from(kept);
            }
        }
        (winners_kept, winners, random_kept, random)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct RoundLengths {
    pub target_seconds: f64,
    pub block_seconds: f64,
    pub samples: Vec<f64>,
    pub validation: Vec<f64>,
    pub observed: u64,
}

impl Default for RoundLengths {
    fn default() -> Self {
        // No clock policy is used until calibration supplies chain timing.
        Self {
            target_seconds: 0.0,
            block_seconds: 0.0,
            samples: vec![],
            validation: vec![],
            observed: 0,
        }
    }
}

impl RoundLengths {
    pub(super) fn new(target_seconds: f64, block_seconds: f64) -> Result<Self, String> {
        if !target_seconds.is_finite()
            || !block_seconds.is_finite()
            || target_seconds <= 0.0
            || block_seconds <= 0.0
        {
            return Err("chain round and block times must be positive and finite".into());
        }
        Ok(Self {
            target_seconds,
            block_seconds,
            ..Self::default()
        })
    }

    pub(super) fn add(&mut self, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        self.observed += 1;
        let rows = if self.observed.is_multiple_of(5) {
            &mut self.validation
        } else {
            &mut self.samples
        };
        rows.push(seconds);
        if rows.len() > 128 {
            rows.remove(0);
        }
    }

    pub(super) fn survival(&self, age: f64) -> f64 {
        if self.target_seconds <= 0.0 {
            return 1.0;
        }
        let age = age.max(0.0);
        // Two prior observations retain an exponential tail beyond the observed maximum.
        let mut alive = 2.0 * (-age / self.target_seconds).exp();
        for &duration in &self.samples {
            let width = self.block_seconds.max(1.0);
            alive += ((duration + width - age) / width).clamp(0.0, 1.0);
        }
        alive / (self.samples.len() as f64 + 2.0)
    }

    pub(super) fn finish_probability(&self, age: f64, remaining: f64) -> f64 {
        let now = self.survival(age);
        if now < 1e-200 {
            return (-remaining.max(0.0) / self.target_seconds.max(1.0)).exp();
        }
        (self.survival(age + remaining.max(0.0)) / now).clamp(0.0, 1.0)
    }

    /// Survival Brier score on held-out durations over a fixed chain-time grid.
    pub(super) fn validation_brier(&self) -> Option<f64> {
        if self.validation.is_empty() || self.target_seconds <= 0.0 {
            return None;
        }
        let loss: f64 = (1..=32)
            .map(|step| {
                let age = self.target_seconds * 2.0 * f64::from(step) / 32.0;
                self.validation
                    .iter()
                    .map(|&duration| (self.survival(age) - f64::from(duration > age)).powi(2))
                    .sum::<f64>()
            })
            .sum();
        Some(loss / (32 * self.validation.len()) as f64)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct TargetTrend {
    pub slopes: Vec<f64>,
    pub validation_errors: Vec<f64>,
    #[serde(skip)]
    last: Option<(f64, i64)>,
    observations: u64,
}

impl TargetTrend {
    pub(super) fn reset_round(&mut self) {
        self.last = None;
    }

    pub(super) fn observe(&mut self, age: f64, target: i64) {
        let Some((at, old)) = self.last else {
            self.last = Some((age, target));
            return;
        };
        if age < at || target < old {
            self.last = Some((age, target));
            return;
        }
        if target == old || age - at < 1.0 {
            return;
        }
        let slope = (target as f64 - old as f64) / (age - at);
        self.observations += 1;
        if self.observations.is_multiple_of(5) {
            self.validation_errors.push(slope - self.rate());
            if self.validation_errors.len() > 64 {
                self.validation_errors.remove(0);
            }
        } else {
            self.slopes.push(slope);
            if self.slopes.len() > 64 {
                self.slopes.remove(0);
            }
        }
        self.last = Some((age, target));
    }

    fn rate(&self) -> f64 {
        if self.slopes.len() < 3 {
            return 0.0;
        }
        let mut slopes = self.slopes.clone();
        slopes.sort_by(f64::total_cmp);
        // Lower quartile prevents one abrupt target change from forecasting a large ease.
        slopes[slopes.len() / 4]
    }

    pub(super) fn forecast(&self, current: i64, remaining: f64) -> f64 {
        current as f64 + self.rate() * remaining.max(0.0)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Statistics {
    pub predictor: Predictor,
    pub finish: Regression,
    pub gates: [Regression; GATES.len()],
    pub rounds: RoundLengths,
    pub easing: TargetTrend,
    pub seconds: f64,
    pub timed: u64,
    pub shape: Option<ShapeEvidence>,
    pub proof_replay: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ShapeEvidence {
    pub mean_gap: f64,
    pub noise: f64,
    pub salts: usize,
    /// Digest of the miner executable that ran the proof. A matching binary
    /// reuses the proof at startup instead of repeating the long solves.
    #[serde(default)]
    pub binary: Option<String>,
}

/// FNV-1a digest of the running executable. It identifies a build, it is not
/// a security check.
pub(super) fn binary_digest() -> Option<String> {
    let bytes = std::fs::read(std::env::current_exe().ok()?).ok()?;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    Some(format!(
        "{hash:016x}-{}",
        std::env::current_exe().ok()?.metadata().ok()?.len()
    ))
}

impl ShapeEvidence {
    pub(super) fn from_replays(repeats: &[(i64, Vec<i64>)]) -> Result<Self, String> {
        if repeats.len() < 3 || repeats.iter().any(|(_, runs)| runs.len() < 2) {
            return Err(
                "job-shape proof needs three winner salts with at least two runs each".into(),
            );
        }
        let mut gaps = 0.0;
        let mut variance = 0.0;
        let mut df = 0;
        for (winner, runs) in repeats {
            let mean = runs.iter().map(|&e| e as f64).sum::<f64>() / runs.len() as f64;
            gaps += mean - *winner as f64;
            variance += runs.iter().map(|&e| (e as f64 - mean).powi(2)).sum::<f64>();
            df += runs.len() - 1;
        }
        let proof = Self {
            mean_gap: gaps / repeats.len() as f64,
            noise: (variance / df as f64).sqrt(),
            salts: repeats.len(),
            binary: binary_digest(),
        };
        if proof.mean_gap > proof.noise {
            return Err(format!(
                "job shape refused: mean winner gap {:.0} exceeds measured run noise {:.0}",
                proof.mean_gap, proof.noise
            ));
        }
        Ok(proof)
    }
}

/// The finish fit regresses on log-odds: raw class probabilities span many
/// orders of magnitude, so one high-probability salt dominates a linear fit.
/// Standard normal CDF from the Numerical Recipes `erfc` fit, relative error below 1.2e-7.
fn normal_cdf(z: f64) -> f64 {
    let x = -z / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let poly = -x * x - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    0.5 * if x >= 0.0 { erfc } else { 2.0 - erfc }
}

fn log_odds(probability: f64) -> f64 {
    let p = probability.clamp(1e-12, 1.0 - 1e-12);
    (p / (1.0 - p)).ln()
}

impl Statistics {
    /// Only randomly selected, completed solves train energy fits. Censored
    /// runs contribute no outcome, no imputation, and no validation label.
    pub(super) fn completed(
        &mut self,
        score: f64,
        checkpoints: [Option<i64>; GATES.len()],
        best: i64,
        seconds: f64,
        seed: u64,
        selected: bool,
    ) {
        if seconds.is_finite() && seconds > 0.0 {
            self.timed += 1;
            self.seconds += (seconds - self.seconds) / self.timed.min(64) as f64;
            self.predictor.long_seconds = self.seconds;
        }
        if !selected {
            return;
        }
        let held_out = holdout(seed);
        self.finish.add(log_odds(score), best as f64, held_out);
        for (fit, at) in self.gates.iter_mut().zip(checkpoints) {
            if let Some(at) = at {
                fit.add(at as f64, best as f64, held_out);
            }
        }
    }

    /// Chance that a salt with this class probability finishes below `target`.
    pub(super) fn finish_chance(&self, probability: f64, target: f64) -> Option<f64> {
        self.finish.chance(log_odds(probability), target)
    }

    pub(super) fn hopeless(&self, gate: usize, best: i64, target: i64, remaining: f64) -> bool {
        self.gates.get(gate).is_some_and(|fit| {
            fit.lower_bound(best as f64) > self.easing.forecast(target, remaining)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regression(n: usize) -> Regression {
        let mut fit = Regression::default();
        for i in 0..n {
            fit.add(
                i as f64,
                10.0 + i as f64 + if i % 2 == 0 { 1.0 } else { -1.0 },
                false,
            );
        }
        for i in 0..6 {
            fit.add(i as f64, 10.0 + i as f64 + 1.5, true);
        }
        fit
    }

    #[test]
    fn gate_intervals_include_fit_error_and_extrapolation() {
        assert_eq!(regression(4).lower_bound(2.0), f64::NEG_INFINITY);
        let fit = regression(20);
        assert!(fit.predict(2.0).unwrap() - fit.lower_bound(2.0) > 3.0);
        assert!(
            fit.predict(100.0).unwrap() - fit.lower_bound(100.0)
                > fit.predict(10.0).unwrap() - fit.lower_bound(10.0)
        );
    }

    #[test]
    fn held_out_errors_widen_intervals_without_changing_the_fit() {
        let mut fit = regression(20);
        let before = (fit.predict(10.0), fit.lower_bound(10.0));
        fit.add(10.0, -100.0, true);
        assert_eq!(fit.predict(10.0), before.0);
        assert!(fit.lower_bound(10.0) < before.1);
    }

    #[test]
    fn shape_proof_records_the_running_binary() {
        let runs = [
            (-100, vec![-99, -101]),
            (-100, vec![-98, -100]),
            (-100, vec![-100, -102]),
        ];
        let proof = ShapeEvidence::from_replays(&runs).unwrap();
        assert!(proof.binary.is_some());
        assert_eq!(proof.binary, binary_digest());
    }

    #[test]
    fn finish_fit_tolerates_skewed_probabilities() {
        // Calibration produced class probabilities from 1e-6 to 0.2. A linear
        // fit on raw probability let the one large value set the slope.
        let mut fit = Regression::default();
        for (i, p) in [1e-6, 4e-6, 2e-5, 5e-5, 1e-4, 3e-4, 4e-4, 6e-6]
            .iter()
            .enumerate()
        {
            fit.add(log_odds(*p), -5_070_000.0 - 1_000.0 * i as f64, false);
        }
        let predicted = fit.predict(log_odds(0.2)).unwrap();
        assert!((predicted + 5_070_000.0).abs() < 50_000.0, "{predicted}");
    }

    #[test]
    fn chance_ranks_candidates_when_no_held_out_solve_reached_the_target() {
        // Live fits had four held-out solves, all above the target. A count of
        // held-out wins gave every candidate 1/6 and pre-emption never fired.
        let mut fit = Regression::default();
        for i in 0..12 {
            let x = i as f64;
            let noise = if i % 2 == 0 { 1_500.0 } else { -1_500.0 };
            fit.add(x, -5_070_000.0 - 1_000.0 * x + noise, i % 4 == 3);
        }
        let target = -5_089_000.0;
        let weak = fit.chance(2.0, target).unwrap();
        let strong = fit.chance(18.0, target).unwrap();
        assert!(
            weak < 1e-6 && strong > 0.1 && strong < 0.9,
            "{weak} {strong}"
        );
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-7);
        assert!((normal_cdf(-1.96) - 0.025).abs() < 1e-4);
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-4);
    }

    #[test]
    fn completed_audits_alone_teach_energy_fits() {
        let mut stats = Statistics::default();
        stats.completed(0.5, [Some(20); 4], 10, 2.0, 1, false);
        assert!(stats.finish.train.is_empty() && stats.finish.validation.is_empty());
        stats.completed(0.5, [Some(20); 4], 10, 2.0, 1, true);
        assert_eq!(stats.finish.train.len() + stats.finish.validation.len(), 1);
        assert_eq!(
            stats.gates[0].train.len() + stats.gates[0].validation.len(),
            1
        );
    }

    #[test]
    fn round_distribution_retains_a_tail_without_periodic_locks() {
        let mut rounds = RoundLengths::new(100.0, 1.0).unwrap();
        for duration in [80.0, 100.0, 120.0, 140.0, 180.0] {
            rounds.add(duration);
        }
        assert_eq!(rounds.samples.len(), 4);
        assert_eq!(rounds.validation, [180.0]);
        assert!((0.0..=1.0).contains(&rounds.validation_brier().unwrap()));
        assert!(rounds.finish_probability(90.0, 20.0) < 1.0);
        assert!(rounds.finish_probability(700.0, 20.0) > 0.0);
        assert!(rounds.finish_probability(90.0, 2.0) > rounds.finish_probability(90.0, 80.0));
    }

    #[test]
    fn live_target_updates_forecast_easing_and_reset_at_rounds() {
        let mut trend = TargetTrend::default();
        for i in 0..8 {
            trend.observe(i as f64 * 10.0, -1000 + i * 10);
        }
        assert_eq!(trend.forecast(-900, 30.0), -870.0);
        assert!(!trend.validation_errors.is_empty());
        trend.reset_round();
        trend.observe(0.0, -2000);
        assert_eq!(trend.forecast(-2000, 10.0), -1990.0);
    }

    #[test]
    fn a_gate_compares_with_the_target_at_completion() {
        let mut stats = Statistics::default();
        stats.gates[0] = regression(20);
        assert!(stats.hopeless(0, 10, -100, 200.0));
        for i in 0..10 {
            stats.easing.observe(i as f64 * 10.0, -100 + i * 10);
        }
        assert!(!stats.hopeless(0, 10, -100, 200.0));
    }

    #[test]
    fn a_censored_solve_cannot_update_any_fit() {
        let stats = Statistics {
            finish: regression(20),
            ..Statistics::default()
        };
        let before = serde_json::to_string(&stats).unwrap();
        // Gate decisions are predictions only. Repeated calls must not teach their predictions.
        for _ in 0..100 {
            stats.hopeless(0, 10, -100, 20.0);
        }
        assert_eq!(serde_json::to_string(&stats).unwrap(), before);
    }

    #[test]
    fn a_shape_must_match_winners_within_measured_noise() {
        assert!(ShapeEvidence::from_replays(&[])
            .unwrap_err()
            .contains("three winner salts"));
        let bad = vec![(-100, vec![-90, -88]); 3];
        assert!(ShapeEvidence::from_replays(&bad)
            .unwrap_err()
            .contains("exceeds measured run noise"));
        let good = vec![(-100, vec![-101, -99]); 3];
        assert_eq!(ShapeEvidence::from_replays(&good).unwrap().mean_gap, 0.0);
    }

    fn rows() -> Vec<ScreenRow> {
        (0..400)
            .map(|i| {
                let winner = i % 4 == 0;
                let noise = ((i * 17 % 37) as f64 - 18.0) / 10.0;
                let score = noise - if winner { 3.0 } else { 0.0 };
                ScreenRow {
                    scores: [score, score, score * 0.5, 0.0],
                    winner,
                    held_out: i % 5 == 0,
                    evaluation: i % 10 == 0,
                }
            })
            .collect()
    }

    #[test]
    fn one_predictor_uses_earlier_scores_and_validates_on_other_salts() {
        let predictor = Predictor::fit(&rows(), [0.001; 4], 100.0).unwrap();
        let (selected, _) = predictor.selected_scores([-5.0, -5.0, -2.5, 9999.0], true);
        assert_eq!(selected[3], None, "constant feature adds no information");
        let (without_structure, _) = predictor.selected_scores([-5.0; 4], false);
        assert_eq!(without_structure[0], None);
        let better = predictor.probability([Some(-4.0), None, None, None]);
        let worse = predictor.probability([Some(1.0), None, None, None]);
        assert!(better > worse);
        let (prior, fitted) = predictor.validation_brier().unwrap();
        assert!(fitted < prior);
        assert_eq!(predictor.validation_count, 40);
        assert_eq!(predictor.evaluation_count, 40);
    }

    #[test]
    fn useless_and_expensive_stages_drop_out() {
        let mut predictor = Predictor::fit(&rows(), [0.001; 4], 100.0).unwrap();
        assert!(predictor.useful(0, 0));
        assert!(!predictor.useful(1, 3));
        predictor.stage_seconds[0] = 1e6;
        assert!(!predictor.useful(0, 0));
    }

    #[test]
    fn a_candidate_can_skip_an_unhelpful_stage_without_being_rejected() {
        let predictor = Predictor::fit(&rows(), [0.001; 4], 100.0).unwrap();
        let scores = [Some(-4.0), None, None, None];
        assert_eq!(predictor.stage_action(scores, 3), StageAction::Skip);
        assert!(predictor.probability(scores) >= predictor.cutoff(Predictor::mask(scores)));
    }
}
