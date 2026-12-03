// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! Fixed-point acceptance tables and per-rung scales for the wide kernels.
//!
//! Instead of building one threshold row per beta rung, each wide kernel binds
//! one fixed 65,536-entry table in 32.32 fixed point (`-ln(u_k)` for Metropolis
//! or `logit(u_k)` for heat-bath) followed by `(beta_fixed, cut)` per rung.
//! Every acceptance decision uses integer arithmetic only, so a fixed seed
//! produces identical spins across GPUs without capping the number of rungs.

/// Bits of the per-decision random index into the table.
pub(crate) const NEGLOG_BITS: u32 = 16;

/// Entries in the fixed `-ln(u)` and `logit(u)` tables.
/// Must equal `NEGLOG_LEN` in `sa.metal`, `gibbs.metal`, and `msa.metal`.
pub(crate) const NEGLOG_LEN: usize = 1 << NEGLOG_BITS;

/// Fixed-point fraction bits of the tables and of `beta_fixed`.
pub(crate) const FIXED_SHIFT: u32 = 32;

const _: () = assert!(NEGLOG_LEN.is_power_of_two());
const _: () = assert!(crate::representation::WIDE_MAX_FIELD < i32::MAX as u32);

/// Acceptance rule encoded in a wide acceptance buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AcceptRule {
    Metropolis,
    HeatBath,
}

fn fixed_one() -> f64 {
    (1_u64 << FIXED_SHIFT) as f64
}

/// `-ln(u_k) * 2^32` for the midpoints `u_k = (k + 0.5) / NEGLOG_LEN`, descending.
pub(crate) fn neglog_table() -> Vec<i64> {
    let len = NEGLOG_LEN as f64;
    (0..NEGLOG_LEN)
        .map(|k| {
            let u = (k as f64 + 0.5) / len;
            (-u.ln() * fixed_one()).round() as i64
        })
        .collect()
}

/// `ln(u_k / (1 - u_k)) * 2^32` at the midpoints `u_k = (k + 0.5) / NEGLOG_LEN`, ascending.
pub(crate) fn logit_table() -> Vec<i64> {
    let len = NEGLOG_LEN as f64;
    (0..NEGLOG_LEN)
        .map(|k| {
            let u = (k as f64 + 0.5) / len;
            ((u / (1.0 - u)).ln() * fixed_one()).round() as i64
        })
        .collect()
}

/// Fixed acceptance table followed by two `i64` entries per rung: `(beta_fixed, cut)`.
/// A batch passes every problem's ladder in problem order, so problem `p`'s
/// rung `r` of a `rungs`-rung ladder is pair `p * rungs + r`.
///
/// `beta_fixed = round(beta / 1000 * scale * 2^32)` per kernel unit of `scale`
/// milli, clamped to `0..=i64::MAX`.
///
/// - `Metropolis`: `cut = table[0] / beta_fixed` (or `i32::MAX` at 0), clamped
///   to `i32::MAX`. Any `0 < de <= cut` guarantees `de * beta_fixed <= table[0]`,
///   well inside `i64` (Metal has no 64-bit multiply overflow trap).
/// - `HeatBath`: `cut = |logit_table()[0]| / (2 * beta_fixed)` (or `i32::MAX`
///   at 0), clamped to `i32::MAX`. Any `|f| <= cut` guarantees
///   `|2 * f * beta_fixed| <= |logit_table()[0]|`, well inside `i64`.
pub(crate) fn wide_accept_buffer(betas: &[f32], scale: i32, rule: AcceptRule) -> Vec<i64> {
    let mut out = match rule {
        AcceptRule::Metropolis => neglog_table(),
        AcceptRule::HeatBath => logit_table(),
    };
    let top = i128::from(out[0].unsigned_abs());
    out.reserve_exact(betas.len() * 2);
    for &beta in betas {
        let scaled = (f64::from(beta) / 1000.0 * f64::from(scale) * fixed_one()).round();
        let beta_fixed = if scaled <= 0.0 || scaled.is_nan() {
            0
        } else if scaled >= i64::MAX as f64 {
            i64::MAX
        } else {
            scaled as i64
        };
        let cut = if beta_fixed == 0 {
            i64::from(i32::MAX)
        } else {
            let denom = match rule {
                AcceptRule::Metropolis => i128::from(beta_fixed),
                AcceptRule::HeatBath => 2 * i128::from(beta_fixed),
            };
            i64::from(i32::try_from(top / denom).unwrap_or(i32::MAX))
        };
        out.push(beta_fixed);
        out.push(cut);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metropolis_accepts(table: &[i64], beta_fixed: i64, cut: i64, de: i32, r: usize) -> bool {
        de <= 0 || (i64::from(de) <= cut && i64::from(de) * beta_fixed < table[r])
    }

    fn heat_bath_plus(table: &[i64], beta_fixed: i64, cut: i64, f: i32, r: usize) -> bool {
        if i64::from(f) < -cut {
            true
        } else if i64::from(f) > cut {
            false
        } else {
            2 * i64::from(f) * beta_fixed < -table[r]
        }
    }

    #[test]
    fn table_is_positive_descending_and_pinned() {
        let t = neglog_table();
        assert_eq!(t.len(), NEGLOG_LEN);
        assert!(t.windows(2).all(|w| w[0] > w[1]));
        assert!(*t.last().unwrap() > 0);
        // -ln((k + 0.5) / 65536) * 2^32, rounded, pinned to CUDA accept_table.rs.
        assert_eq!(t[0], 50_609_756_021);
        assert_eq!(t[NEGLOG_LEN / 2], 2_976_978_936);
        assert_eq!(t[NEGLOG_LEN - 1], 32_768);
        let sum: i128 = t.iter().map(|&v| i128::from(v)).sum();
        assert_eq!(sum, 281_473_488_191_052);
    }

    #[test]
    fn logit_table_is_ascending_and_antisymmetric() {
        let l = logit_table();
        assert_eq!(l.len(), NEGLOG_LEN);
        assert!(l.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(l[0], -50_609_723_253);
        assert_eq!(l[NEGLOG_LEN - 1], 50_609_723_253);
        for k in 0..NEGLOG_LEN / 2 {
            assert_eq!(l[k], -l[NEGLOG_LEN - 1 - k], "index {k}");
        }
    }

    #[test]
    fn wide_rungs_cut_keeps_the_product_in_i64() {
        for scale in [1_i32, 1000] {
            for beta in [1e-6_f32, 0.01, 1.0, 37.5, 1e4, 3e9] {
                let mbuf = wide_accept_buffer(&[beta], scale, AcceptRule::Metropolis);
                assert_eq!(mbuf.len(), NEGLOG_LEN + 2);
                let (bf, cut) = (mbuf[NEGLOG_LEN], mbuf[NEGLOG_LEN + 1]);
                let top = i128::from(mbuf[0]);
                assert!(i128::from(cut) * i128::from(bf) <= top, "metro beta={beta}");
                let above = i128::from(cut) + 1;
                assert!(
                    above * i128::from(bf) > top || cut == i64::from(i32::MAX),
                    "metro beta={beta}"
                );

                let hbuf = wide_accept_buffer(&[beta], scale, AcceptRule::HeatBath);
                assert_eq!(hbuf.len(), NEGLOG_LEN + 2);
                let (bf, cut) = (hbuf[NEGLOG_LEN], hbuf[NEGLOG_LEN + 1]);
                let top = i128::from(hbuf[0].unsigned_abs());
                assert!(
                    2 * i128::from(cut) * i128::from(bf) <= top,
                    "hb beta={beta}"
                );
                let above = i128::from(cut) + 1;
                assert!(
                    2 * above * i128::from(bf) > top || cut == i64::from(i32::MAX),
                    "hb beta={beta}"
                );
            }
        }
    }

    #[test]
    fn heat_bath_at_beta_zero_is_one_half() {
        let buf = wide_accept_buffer(&[0.0], 1, AcceptRule::HeatBath);
        let (table, rungs) = buf.split_at(NEGLOG_LEN);
        let (bf, cut) = (rungs[0], rungs[1]);
        assert_eq!(bf, 0);
        let plus = (0..NEGLOG_LEN)
            .filter(|&r| heat_bath_plus(table, bf, cut, 0, r))
            .count();
        assert_eq!(plus, NEGLOG_LEN / 2);
    }

    #[test]
    fn metropolis_accepts_at_the_boltzmann_rate() {
        let buf = wide_accept_buffer(&[0.5], 1, AcceptRule::Metropolis);
        let (table, rungs) = buf.split_at(NEGLOG_LEN);
        let (bf, cut) = (rungs[0], rungs[1]);
        let accepted = (0..NEGLOG_LEN)
            .filter(|&r| metropolis_accepts(table, bf, cut, 1000, r))
            .count();
        let rate = accepted as f64 / NEGLOG_LEN as f64;
        let want = (-0.5_f64).exp();
        assert!((rate - want).abs() < 1e-4, "rate={rate} want={want}");
    }

    #[test]
    fn heat_bath_matches_the_logistic_probability() {
        let buf = wide_accept_buffer(&[0.5], 1, AcceptRule::HeatBath);
        let (table, rungs) = buf.split_at(NEGLOG_LEN);
        let (bf, cut) = (rungs[0], rungs[1]);
        let plus = (0..NEGLOG_LEN)
            .filter(|&r| heat_bath_plus(table, bf, cut, 1000, r))
            .count();
        let rate = plus as f64 / NEGLOG_LEN as f64;
        let want = 1.0 / (1.0 + 1.0_f64.exp());
        assert!((rate - want).abs() < 1e-4, "rate={rate} want={want}");
    }

    #[test]
    fn extreme_betas_saturate() {
        let betas = [0.0_f32, f32::MIN_POSITIVE, f32::MAX];
        for rule in [AcceptRule::Metropolis, AcceptRule::HeatBath] {
            for scale in [1_i32, i32::MAX] {
                let buf = wide_accept_buffer(&betas, scale, rule);
                let top = i128::from(buf[0].unsigned_abs());
                for (i, &[bf, cut]) in buf[NEGLOG_LEN..].as_chunks::<2>().0.iter().enumerate() {
                    assert!(
                        bf == 0 || bf == i64::MAX,
                        "rule={rule:?} scale={scale} idx={i} bf={bf}"
                    );
                    assert!(
                        (0..=i64::from(i32::MAX)).contains(&cut),
                        "rule={rule:?} scale={scale} idx={i} cut={cut}"
                    );
                    assert!(
                        i128::from(cut) * i128::from(bf) <= top,
                        "rule={rule:?} scale={scale} idx={i}"
                    );
                    if matches!(rule, AcceptRule::HeatBath) {
                        assert!(
                            2 * i128::from(cut) * i128::from(bf) <= top,
                            "hb rule scale={scale} idx={i}"
                        );
                    }
                }
            }
        }
    }
}
