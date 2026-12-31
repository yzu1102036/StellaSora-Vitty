//! White-box AweiFormulaPolicy (v3.2 parity) + 64-dim ValueNet v5 MLP inference +
//! Zero-leakage Online Monte Carlo Rollout Search in pure Rust.

use crate::rng::FastRng;
use crate::sim::{
    EpisodeResult, EventOptionSpec, OfferCard, RouteKind, ShopGood, SimConfig,
    SimState, CARDS_PER_ROLE, D8_ROUTE, ENHANCER_TIERS, NUM_HUD_NOTES, NUM_ROLES, TOTAL_CARDS,
};

pub const FEAT_DIM_V5: usize = 64;

/// Tunable white-box policy parameters for million-episode Rust Pareto optimization.
#[derive(Clone, Copy, Debug)]
pub struct PolicyParams {
    pub early_fish_max_floor: u8,
    pub early_fish_min_coins: i32,
    pub early_fish_max_rerolls: usize,
    pub f12_drink_res: i32,
    pub f19_drink_res_low: i32,
    pub f19_drink_res_high: i32,
    pub f19_restock_min_coins: i32,
    pub lam_f5: f64,
    pub lam_f12: f64,
    pub lam_f19: f64,
    pub w_concerto: f64,
    pub note_focus_near: f64,
    pub note_focus_far: f64,
    pub rainbow_45c_thresh: f64,
    pub allow_note15_320_min_dl: f64, // >= 99.0 disables 320c note_15
    pub late_open_lv6_16f: f64,
    pub late_open_lv6_19f: f64,
    pub expectimax_flags: u8, // bit 1=ShopVN(all), 2=RerollExp, 4=EnhExact, 8=ShopDrinksVN, 16=RerollClean, 32=F15RestockExp, 64=A2_Safe(default)
    pub shop_vn_alpha: f64,
    pub f20_rainbow_bonus: f64,
    pub f20_w_concerto: f64,
    pub f20_restock_min_coins: i32,
    pub event_rand_note_val: f64,
    pub aux_w_open: f64,
    pub aux_w_r9_bubble: f64,
    pub aux_w_nat_safe: f64,
    pub f20_flags: u8, // bit 1=smooth variance-aware Rainbow sigmoid, 2=cap tot_u + drink decay, 4=Page1 restock option value, 8=extra Rainbow weight (10.0)
}

impl Default for PolicyParams {
    fn default() -> Self {
        Self {
            early_fish_max_floor: 12,
            early_fish_min_coins: 240,
            early_fish_max_rerolls: 2,
            f12_drink_res: 1610,
            f19_drink_res_low: 1560,
            f19_drink_res_high: 1310,
            f19_restock_min_coins: 850,
            lam_f5: 0.0086,
            lam_f12: 0.0086,
            lam_f19: 0.0064,
            w_concerto: 0.65,
            note_focus_near: 1.30,
            note_focus_far: 0.75,
            rainbow_45c_thresh: 9050.0,
            allow_note15_320_min_dl: 1.8,
            late_open_lv6_16f: 1.75,
            late_open_lv6_19f: 1.75,
            expectimax_flags: 64,
            shop_vn_alpha: 0.0, // <= 0.0 uses net.alpha (1:1 parity with Python value_net.py)
            f20_rainbow_bonus: 8.0,
            f20_w_concerto: 0.65,
            f20_restock_min_coins: 180,
            event_rand_note_val: 0.085,
            aux_w_open: 3.0,
            aux_w_r9_bubble: 6.0,
            aux_w_nat_safe: 0.30,
            f20_flags: 5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ValueNetWeights {
    pub input_dim: usize,
    pub h1: usize,
    pub h2: usize,
    pub w1: Vec<f32>, // [h1 * input_dim]
    pub b1: Vec<f32>, // [h1]
    pub w2: Vec<f32>, // [h2 * h1]
    pub b2: Vec<f32>, // [h2]
    pub w3: Vec<f32>, // [3 * h2]
    pub b3: Vec<f32>, // [3]
    pub w_aux: Option<Vec<f32>>, // optional [3 * h2] multi-task aux head: [E_nat_ratio, logit_open, logit_r9000]
    pub b_aux: Option<Vec<f32>>, // optional [3]
    pub x_mean: Vec<f32>,
    pub x_std: Vec<f32>,
    pub y_mean: [f32; 3],
    pub y_std: [f32; 3],
    pub alpha: f32,
}

impl ValueNetWeights {
    #[inline]
    pub fn predict_with_aux(&self, feat: &[f32]) -> ([f32; 3], Option<[f32; 3]>) {
        let mut h1_out = [0.0f32; 256];
        let mut h2_out = [0.0f32; 128];
        let mut xn = [0.0f32; 64];
        let d = self.input_dim.min(feat.len());
        for i in 0..d {
            xn[i] = (feat[i] - self.x_mean[i]) / self.x_std[i];
        }
        for i in 0..self.h1 {
            let mut s = self.b1[i];
            let row = i * self.input_dim;
            for j in 0..d {
                s += self.w1[row + j] * xn[j];
            }
            h1_out[i] = s / (1.0 + (-s).exp());
        }
        for i in 0..self.h2 {
            let mut s = self.b2[i];
            let row = i * self.h1;
            for j in 0..self.h1 {
                s += self.w2[row + j] * h1_out[j];
            }
            h2_out[i] = s / (1.0 + (-s).exp());
        }
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let mut s = self.b3[i];
            let row = i * self.h2;
            for j in 0..self.h2 {
                s += self.w3[row + j] * h2_out[j];
            }
            let v = s * self.y_std[i] + self.y_mean[i];
            out[i] = if v.is_finite() { v } else { 0.0 };
        }
        let aux = if let (Some(wa), Some(ba)) = (self.w_aux.as_ref(), self.b_aux.as_ref()) {
            let mut a = [0.0f32; 3];
            for i in 0..3 {
                let mut s = ba[i];
                let row = i * self.h2;
                for j in 0..self.h2 {
                    s += wa[row + j] * h2_out[j];
                }
                if i == 0 {
                    a[i] = if s.is_finite() { s.clamp(0.0, 1.2) } else { 0.0 };
                } else {
                    let sig = 1.0 / (1.0 + (-s.clamp(-15.0, 15.0)).exp());
                    a[i] = if sig.is_finite() { sig } else { 0.5 };
                }
            }
            Some(a)
        } else {
            None
        };
        (out, aux)
    }

    #[inline]
    pub fn predict_one(&self, feat: &[f32]) -> [f32; 3] {
        self.predict_with_aux(feat).0
    }
}

#[derive(Clone, Copy, Debug)]
struct RoleProg {
    slot: usize,
    tau: usize,
    owned_count: usize,
    unopened_lv6: usize,
    unopened_lv1: usize,
    rem_lv6_gap: usize,
    r4_weight: u32,
}

impl RoleProg {
    #[inline]
    fn unopened_total(&self) -> usize {
        self.unopened_lv6 + self.unopened_lv1
    }
    #[inline]
    fn total_remaining_gain(&self) -> usize {
        self.rem_lv6_gap + self.unopened_lv1
    }
}

#[inline]
fn compute_roles(st: &SimState, cfg: &SimConfig) -> [RoleProg; 3] {
    let mut out = [RoleProg {
        slot: 0,
        tau: 6,
        owned_count: 0,
        unopened_lv6: 0,
        unopened_lv1: 0,
        rem_lv6_gap: 0,
        r4_weight: 400,
    }; 3];
    for r in 0..NUM_ROLES {
        let tau = if r == 0 { 6 } else { 5 };
        let base = r * CARDS_PER_ROLE;
        let mut owned = 0usize;
        let mut unop6 = 0usize;
        let mut unop1 = 0usize;
        let mut gap6 = 0usize;
        for i in base..base + CARDS_PER_ROLE {
            let lv = st.levels[i] as usize;
            let tgt = cfg.targets[i] as usize;
            if lv > 0 {
                owned += 1;
            }
            if tgt >= 6 {
                if lv == 0 {
                    unop6 += 1;
                    gap6 += 6;
                } else if lv < 6 {
                    gap6 += 6 - lv;
                }
            } else if tgt == 1 && lv == 0 {
                unop1 += 1;
            }
        }
        out[r] = RoleProg {
            slot: r,
            tau,
            owned_count: owned,
            unopened_lv6: unop6,
            unopened_lv1: unop1,
            rem_lv6_gap: gap6,
            r4_weight: SimState::r4_role_weight(r, owned),
        };
    }
    out
}

pub fn encode_state_v5(st: &SimState, cfg: &SimConfig) -> [f32; FEAT_DIM_V5] {
    let mut x = [0.0f32; FEAT_DIM_V5];
    let coins = st.coins as f32;
    x[0] = (st.floor as f32) / 20.0;
    x[1] = (st.route_idx as f32) / 46.0;
    x[2] = (st.shop_ordinal as f32) / 4.0;
    x[3] = (coins / 1200.0).min(2.5);
    x[4] = coins.max(0.0).ln_1p() / 8.5;
    x[5] = (st.special_count as f32) / 6.0;
    x[6] = (st.miracle_h as f32) / 10.0;
    x[7] = (10.0 - (st.miracle_h as f32)).max(0.0) / 10.0;
    x[8] = st.bel_p2_prob;
    x[9] = st.bel_charges_left / 5.0;
    x[10] = st.bel_coin_bonus_prob;
    x[11] = (st.restocks_left as f32) / 2.0;
    x[12] = if st.enhancer_free {
        1.0
    } else {
        (st.enhancer_paid_idx as f32) / 6.0
    };

    let roles = compute_roles(st, cfg);
    let tot_w = (roles[0].r4_weight + roles[1].r4_weight + roles[2].r4_weight).max(1) as f32;

    let mut elig_tot = 0usize;
    let mut want_tot = 0usize;
    let mut lv4_tot = 0usize;
    let mut lv5_tot = 0usize;
    let mut u_role = [0usize; 3];

    for r in 0..NUM_ROLES {
        let rp = roles[r];
        let base_c = r * CARDS_PER_ROLE;
        let mut ec = 0usize;
        let mut enc = 0usize;
        let mut lv5_r = 0usize;
        for i in base_c..base_c + CARDS_PER_ROLE {
            let lv = st.levels[i];
            let tgt = cfg.targets[i];
            if lv >= 1 && lv < 6 {
                elig_tot += 1;
                u_role[r] += 1;
                if lv < tgt {
                    want_tot += 1;
                }
                if tgt >= 6 {
                    ec += 1;
                    if lv == 4 {
                        lv4_tot += 1;
                    } else if lv == 5 {
                        lv5_tot += 1;
                        lv5_r += 1;
                    }
                } else {
                    enc += 1;
                }
            }
        }
        let n6 = cfg.role_n6[r] as usize;
        let n1 = cfg.role_n1[r] as usize;
        let b = 13 + r * 7;
        x[b] = (rp.owned_count as f32) / (rp.tau as f32);
        x[b + 1] = if rp.owned_count >= rp.tau { 1.0 } else { 0.0 };
        x[b + 2] = (rp.r4_weight as f32) / tot_w;
        x[b + 3] = if n6 > 0 {
            (rp.unopened_lv6 as f32) / (n6 as f32)
        } else {
            0.0
        };
        x[b + 4] = if n1 > 0 {
            (rp.unopened_lv1 as f32) / (n1 as f32)
        } else {
            0.0
        };
        x[b + 5] = if n6 > 0 {
            (rp.rem_lv6_gap as f32) / ((6 * n6) as f32)
        } else {
            0.0
        };
        x[b + 6] = ((ec as f32) - (enc as f32) + 0.5 * (lv5_r as f32)) / 5.0;
    }

    let eff_u = st.effective_potential_u(cfg) as f32;
    let b_score = st.build_score(cfg) as f32;
    let conc_l = st.active_concerto_levels(cfg) as f32;
    let tot_notes: f32 = st.notes.iter().map(|&n| n as f32).sum();

    let mut min_def: Option<i32> = None;
    let mut near_tiers = 0usize;
    for g in &cfg.concertos {
        let mut cur_l = 0usize;
        for tier in &g.tiers {
            if !tier.reachable {
                break;
            }
            let ok = tier
                .reqs
                .iter()
                .all(|&(nid, req)| (nid as usize) < NUM_HUD_NOTES && st.notes[nid as usize] >= req);
            if ok {
                cur_l += 1;
            } else {
                break;
            }
        }
        if cur_l < g.tiers.len() {
            let t = &g.tiers[cur_l];
            let d: i32 = t
                .reqs
                .iter()
                .map(|&(nid, req)| {
                    let cur = if (nid as usize) < NUM_HUD_NOTES {
                        st.notes[nid as usize] as i32
                    } else {
                        0
                    };
                    (req as i32 - cur).max(0)
                })
                .sum();
            if d <= 15 {
                near_tiers += 1;
            }
            min_def = Some(match min_def {
                Some(prev) => prev.min(d),
                None => d,
            });
        }
    }

    let max_reg_u = (0..3)
        .map(|i| 6 * (cfg.role_n6[i] as usize) + (cfg.role_n1[i] as usize))
        .sum::<usize>()
        .max(1);
    let init_mand = (0..3)
        .map(|i| (cfg.role_n6[i] as usize) + (cfg.role_n1[i] as usize))
        .sum::<usize>()
        .max(1);
    let tot_unop = roles[0].unopened_total() + roles[1].unopened_total() + roles[2].unopened_total();

    x[34] = (eff_u / (max_reg_u as f32)).min(1.2);
    x[35] = (tot_unop as f32) / (init_mand as f32);
    x[36] = (want_tot as f32) / (elig_tot.max(1) as f32);
    x[37] = (elig_tot as f32) / 16.0;
    x[38] = (lv4_tot as f32) / 6.0;
    x[39] = (lv5_tot as f32) / 6.0;
    x[40] = b_score / 10000.0;
    x[41] = ((b_score - 9000.0) / 1500.0).clamp(-1.0, 1.0);
    x[42] = conc_l / 18.0;
    x[43] = match min_def {
        Some(d) => (d as f32) / 30.0,
        None => tot_notes / 220.0,
    };

    let mut over_cap = false;
    let mut seal_steps_rem = 0usize;
    for r in 0..NUM_ROLES {
        let rp = roles[r];
        let n6 = cfg.role_n6[r] as usize;
        let n1 = cfg.role_n1[r] as usize;
        let tb = 44 + r * 3;
        x[tb] = (n6 as f32) / 8.0;
        x[tb + 1] = (n1 as f32) / 3.0;
        x[tb + 2] = (((rp.tau as isize) - (rp.owned_count as isize)) as f32 / (rp.tau as f32))
            .clamp(-0.5, 1.0);
        if n6 + n1 > rp.tau {
            over_cap = true;
        }
        if rp.unopened_total() == 0 && rp.owned_count < rp.tau {
            seal_steps_rem += rp.tau - rp.owned_count;
        }
    }
    x[53] = ((6 + max_reg_u) as f32) / 85.0;
    x[54] = if over_cap { 1.0 } else { 0.0 };
    x[55] = ((seal_steps_rem as f32) / 10.0).min(1.5);

    // v5 [56..63]
    for r in 0..NUM_ROLES {
        x[56 + r] = (u_role[r] as f32) / 6.0;
        x[59 + r] = if roles[r].unopened_total() > 0 {
            if u_role[r] <= 2 {
                1.0
            } else if u_role[r] == 3 {
                0.5
            } else {
                0.0
            }
        } else {
            0.0
        };
    }
    x[62] = ((cfg.distinct_concerto_note_count as f32) / 8.0).min(1.5);
    x[63] = ((near_tiers as f32) / 6.0).min(1.5);
    x
}

#[inline]
fn coin_shadow_price_p(st: &SimState, roles: &[RoleProg; 3], is_terminal: bool, p: &PolicyParams) -> f64 {
    if is_terminal {
        return 0.0;
    }
    let rem_gain = roles[0].total_remaining_gain()
        + roles[1].total_remaining_gain()
        + roles[2].total_remaining_gain();
    if rem_gain == 0 {
        return 0.0015;
    }
    let mut base = if st.floor <= 5 {
        p.lam_f5
    } else if st.floor <= 12 {
        p.lam_f12
    } else if st.floor <= 19 {
        p.lam_f19
    } else {
        0.0035
    };
    if st.coins >= 2000 {
        base *= 0.72;
    } else if st.coins >= 1300 {
        base *= 0.84;
    } else if st.coins < 320 {
        base *= 1.25;
    }
    base
}

#[inline]
#[allow(dead_code)]
fn coin_shadow_price(st: &SimState, roles: &[RoleProg; 3], is_terminal: bool) -> f64 {
    coin_shadow_price_p(st, roles, is_terminal, &PolicyParams::default())
}

#[inline]
fn projected_terminal_score(st: &SimState, cfg: &SimConfig) -> f64 {
    let cur = st.build_score(cfg) as f64;
    let (rem_notes, mut rem_pots) = if st.shop_ordinal == 0 && st.floor < 5 {
        (104.0, 1920.0)
    } else if st.floor <= 5 {
        (90.0, 1680.0)
    } else if st.floor <= 12 {
        (49.0, 930.0)
    } else if st.floor <= 19 {
        (12.0, 260.0)
    } else {
        (0.0, 0.0)
    };
    let pot_scale = ((cfg.max_native_grabs as f64) / 81.0).clamp(0.60, 1.15);
    rem_pots *= pot_scale;
    cur + rem_notes * 15.0 + rem_pots
}

#[inline]
fn estimate_role_draw_u(rp: RoleProg, miracle_h: u8, floor: u8) -> f64 {
    if rp.total_remaining_gain() == 0 {
        return 0.0;
    }
    let mut exp_u: f64 = 0.0;
    if rp.unopened_lv6 > 0 {
        let p_open = if rp.owned_count < rp.tau { 0.72 } else { 0.18 };
        let avg_lv = if miracle_h < 10 && floor <= 12 { 2.05 } else { 1.55 };
        exp_u += p_open * avg_lv;
    }
    if rp.rem_lv6_gap > rp.unopened_lv6 * 6 {
        let p_upg = if rp.owned_count >= 2 { 0.80 } else { 0.25 };
        exp_u = exp_u.max(p_upg * 1.0);
    }
    if rp.unopened_lv1 > 0 && exp_u < 0.75 {
        exp_u = exp_u.max(0.55);
    }
    exp_u.min(2.35)
}

#[inline]
fn estimate_party_draw_u(roles: &[RoleProg; 3], miracle_h: u8, floor: u8) -> f64 {
    let tw = (roles[0].r4_weight + roles[1].r4_weight + roles[2].r4_weight).max(1) as f64;
    (0..3)
        .map(|i| ((roles[i].r4_weight as f64) / tw) * estimate_role_draw_u(roles[i], miracle_h, floor))
        .sum()
}

#[inline]
fn estimate_enhancer_pull(st: &SimState, cfg: &SimConfig) -> (f64, f64) {
    let mut m = 0usize;
    let mut w2 = 0usize;
    let mut w1 = 0usize;
    for i in 0..TOTAL_CARDS {
        let lv = st.levels[i];
        let tgt = cfg.targets[i];
        if lv >= 1 && lv < 6 {
            m += 1;
            if tgt > lv {
                if tgt - lv >= 2 {
                    w2 += 1;
                } else {
                    w1 += 1;
                }
            }
        }
    }
    if m == 0 {
        return (0.0, 0.0);
    }
    let p2 = st.bel_p2_prob as f64;
    let exp_delta = 1.0 + p2;
    let prob_any = |k: usize| -> f64 {
        if k == 0 {
            return 0.0;
        }
        if m <= 3 || m - k < 3 {
            return 1.0;
        }
        let non = (m - k) as f64;
        let mf = m as f64;
        1.0 - (non * (non - 1.0) * (non - 2.0)) / (mf * (mf - 1.0) * (mf - 2.0))
    };
    let p_want = prob_any(w2 + w1);
    let p_want2 = prob_any(w2);
    let exp_u = (1.0 - p2) * p_want + p2 * (p_want2 * 2.0 + (p_want - p_want2));
    (exp_u, exp_delta * 60.0)
}

#[inline]
fn note_evaluation_p(st: &SimState, cfg: &SimConfig, note_idx: u8, count: u16, p: &PolicyParams) -> (f64, f64, u16) {
    let raw_score = (count as f64) * 15.0;
    if cfg.concertos.is_empty() || count == 0 || (note_idx as usize) >= NUM_HUD_NOTES {
        return (0.0, raw_score, 0);
    }
    let nid_u = note_idx as usize;
    let cur_nid = st.notes[nid_u];
    let mut exact_l = 0.0;
    let mut bottleneck = 0.0;
    let mut max_needed = 0u16;

    for g in &cfg.concertos {
        let mut before_l = 0usize;
        let mut after_l = 0usize;
        for tier in &g.tiers {
            if !tier.reachable {
                break;
            }
            let ok_b = tier
                .reqs
                .iter()
                .all(|&(k, r)| (k as usize) < NUM_HUD_NOTES && st.notes[k as usize] >= r);
            if ok_b {
                before_l += 1;
            } else {
                break;
            }
        }
        for tier in &g.tiers {
            if !tier.reachable {
                break;
            }
            let ok_a = tier.reqs.iter().all(|&(k, r)| {
                if (k as usize) >= NUM_HUD_NOTES {
                    return false;
                }
                let v = st.notes[k as usize] + if k == note_idx { count } else { 0 };
                v >= r
            });
            if ok_a {
                after_l += 1;
            } else {
                break;
            }
        }
        exact_l += (after_l.saturating_sub(before_l)) as f64;
        for tier in &g.tiers {
            if !tier.reachable {
                continue;
            }
            for &(k, r) in &tier.reqs {
                if k == note_idx && r > max_needed {
                    max_needed = r;
                }
            }
        }
        if after_l < g.tiers.len() {
            let tier = &g.tiers[after_l];
            if tier.reachable {
                if let Some(&(_, need)) = tier.reqs.iter().find(|&&(k, _)| k == note_idx) {
                    if cur_nid < need {
                        let useful = count.min(need - cur_nid) as f64;
                        let tot_def: u16 = tier
                            .reqs
                            .iter()
                            .map(|&(k, r)| {
                                let c = if (k as usize) < NUM_HUD_NOTES {
                                    st.notes[k as usize]
                                } else {
                                    0
                                };
                                r.saturating_sub(c)
                            })
                            .sum();
                        let w_prog = if tot_def <= 15 { p.note_focus_near } else { p.note_focus_far };
                        bottleneck += (useful / (tot_def as f64).max(10.0)) * w_prog;
                    }
                }
            }
        }
    }
    let def_cov = max_needed.saturating_sub(cur_nid).min(count);
    (exact_l + bottleneck, raw_score + exact_l * 120.0, def_cov)
}

#[inline]
#[allow(dead_code)]
fn note_evaluation(st: &SimState, cfg: &SimConfig, note_idx: u8, count: u16) -> (f64, f64, u16) {
    note_evaluation_p(st, cfg, note_idx, count, &PolicyParams::default())
}

fn score_877_block(
    st: &SimState,
    cfg: &SimConfig,
    roles: &[RoleProg; 3],
    offer: OfferCard,
) -> f64 {
    let cid = offer.card_idx as usize;
    if !offer.is_new || cfg.targets[cid] != 0 {
        return 0.0;
    }
    let role = cid / CARDS_PER_ROLE;
    let rp = roles[role];
    let steps_to_seal = rp.tau.saturating_sub(rp.owned_count);
    if rp.unopened_total() > 0 || steps_to_seal == 0 {
        return 0.0;
    }
    let tot_unop6 = roles[0].unopened_lv6 + roles[1].unopened_lv6 + roles[2].unopened_lv6;
    if st.miracle_h < 10 && offer.after_lvl >= 3 && tot_unop6 > 0 {
        return 0.0;
    }
    let other_unop: usize = roles
        .iter()
        .filter(|o| o.slot != role)
        .map(|o| o.unopened_total())
        .sum();
    let other_gap: usize = roles
        .iter()
        .filter(|o| o.slot != role)
        .map(|o| o.rem_lv6_gap)
        .sum();
    if other_unop == 0 && other_gap <= 4 {
        return 0.0;
    }
    let late = st.floor >= 12;
    let max_self_gap = if steps_to_seal == 1 {
        if late && other_unop > 0 { 6 } else { 3 }
    } else if late {
        9
    } else {
        6
    };
    if rp.rem_lv6_gap > max_self_gap {
        return 0.0;
    }
    let w_now = (roles[0].r4_weight + roles[1].r4_weight + roles[2].r4_weight).max(1) as f64;
    let w_r_next = SimState::r4_role_weight(role, rp.owned_count + 1) as f64;
    let w_needy: f64 = roles
        .iter()
        .filter(|o| o.slot != role && o.total_remaining_gain() > 0)
        .map(|o| o.r4_weight as f64)
        .sum();
    if w_needy <= 0.0 {
        return 0.0;
    }
    let p_now = w_needy / w_now;
    let p_next = w_needy / (w_now - (rp.r4_weight as f64) + w_r_next).max(1.0);
    let w_sealed = (w_now - (rp.r4_weight as f64) + (SimState::r4_role_weight(role, rp.tau) as f64)).max(1.0);
    let p_sealed = (w_needy / w_sealed).min(1.0);
    let step_shift = ((p_next - p_now).max(0.0)) + ((p_sealed - p_now).max(0.0)) / (steps_to_seal as f64);
    let rem_draws = if st.floor <= 5 {
        22.0
    } else if st.floor <= 12 {
        14.0
    } else if st.floor <= 19 {
        6.0
    } else {
        2.0
    };
    let gross = rem_draws * step_shift * 1.15;
    (gross - 0.55).max(0.0)
}

/// Choose potential pick (returns `Some(slot)` or `None` for reroll).
pub fn decide_potential_pick(
    st: &SimState,
    cfg: &SimConfig,
    offers: &[OfferCard],
    screen_rerolls: usize,
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
    rng_eps: Option<(&mut FastRng, f64)>,
) -> Option<usize> {
    if offers.is_empty() {
        return None;
    }
    if let Some((rng, eps)) = rng_eps {
        if eps > 0.0 && rng.gen_f64() < eps {
            return Some(rng.gen_range(offers.len()));
        }
    }
    let roles = compute_roles(st, cfg);
    let lam = coin_shadow_price_p(st, &roles, st.shop_ordinal == 4, p);
    let proj_score = projected_terminal_score(st, cfg);
    let rainbow_w = if proj_score < 9000.0 { 0.06 } else { 0.025 };
    let h_left = 10u8.saturating_sub(st.miracle_h);

    let mut base_evs = [0.0f64; 3];
    let mut best_idx = 0usize;
    let mut best_ev = -1e9f64;
    let mut best_du = 0.0f64;

    for (idx, &o) in offers.iter().enumerate() {
        let cid = o.card_idx as usize;
        let role = cid / CARDS_PER_ROLE;
        let rp = roles[role];
        let cur_lv = if o.is_new { 0 } else { st.levels[cid] };
        let tgt = cfg.targets[cid];
        let du = if tgt > cur_lv {
            (o.after_lvl.min(tgt) - cur_lv) as f64
        } else {
            0.0
        };
        let raw_pts = ((o.after_lvl.saturating_sub(cur_lv)) as f64) * 60.0;
        let mut bonus = 0.0;

        if tgt >= 6 && du > 0.0 {
            if cur_lv == 0 {
                let mut open_b = if st.floor < 12 {
                    0.90
                } else if st.floor < 16 {
                    1.75
                } else if st.floor < 19 {
                    p.late_open_lv6_16f
                } else {
                    p.late_open_lv6_19f
                };
                if rp.unopened_total() == 1 && rp.owned_count + 1 == rp.tau {
                    open_b += 0.35;
                }
                bonus += open_b;
            } else if o.after_lvl >= 6 {
                bonus += 0.28;
                if rp.owned_count >= rp.tau && rp.unopened_total() > 0 {
                    let base_c = role * CARDS_PER_ROLE;
                    let u_r = (base_c..base_c + CARDS_PER_ROLE)
                        .filter(|&i| st.levels[i] >= 1 && st.levels[i] < 6)
                        .count();
                    if u_r == 3 {
                        bonus += 1.65;
                    } else if u_r == 4 {
                        bonus += 0.65;
                    } else if u_r >= 1 && u_r < 3 {
                        bonus += 0.45;
                    }
                }
            } else {
                bonus += 0.08;
                if rp.unopened_total() > 0
                    && rp.owned_count + rp.unopened_total() > rp.tau
                    && rp.owned_count + 1 >= rp.tau
                {
                    let base_c = role * CARDS_PER_ROLE;
                    let u_r = (base_c..base_c + CARDS_PER_ROLE)
                        .filter(|&i| st.levels[i] >= 1 && st.levels[i] < 6)
                        .count();
                    if u_r >= 3 {
                        bonus += 0.18 * (cur_lv as f64);
                    }
                }
            }
            if role == 0 {
                bonus += 0.06;
            }
            if (cid % CARDS_PER_ROLE) < 3 {
                bonus += 0.04;
            }
        } else if tgt == 1 {
            if cur_lv == 0 && du > 0.0 {
                let tot_unop6 = roles[0].unopened_lv6 + roles[1].unopened_lv6 + roles[2].unopened_lv6;
                let burning_p3 = h_left > 0 && o.after_lvl >= 3 && tot_unop6 > 0;
                let free_slots = rp.tau.saturating_sub(rp.owned_count);
                let slot_locked = rp.unopened_total() > free_slots;
                let mut urg = if st.floor < 12 {
                    if h_left >= 3 && o.after_lvl >= 3 && rp.unopened_lv6 > 0 { -0.35 } else { -0.10 }
                } else if st.floor < 16 {
                    if slot_locked && !burning_p3 {
                        1.25
                    } else if rp.unopened_lv6 == 0 || rp.unopened_lv1 >= 2 {
                        if rp.unopened_lv1 >= 2 { 0.75 } else { 0.55 }
                    } else {
                        0.02
                    }
                } else {
                    let mut u = if st.floor < 19 { 2.20 } else { 3.80 };
                    if rp.unopened_total() == 1 && rp.owned_count + 1 == rp.tau {
                        u += 0.50;
                    }
                    u
                };
                if st.floor >= 12 && st.floor < 16 && burning_p3 {
                    urg -= 0.25;
                }
                bonus += urg;
            } else {
                bonus -= 0.35;
            }
        } else if tgt >= 2 && tgt <= 5 {
            if du > 0.0 {
                if cur_lv == 0 {
                    let free_after = rp.tau.saturating_sub(rp.owned_count + 1);
                    if rp.unopened_total() > 0 && free_after < rp.unopened_total() {
                        bonus -= 4.00;
                    } else if rp.unopened_lv6 > 0 {
                        bonus -= 1.20;
                        if h_left > 0 && o.after_lvl >= 3 {
                            bonus -= 0.85;
                        }
                    } else {
                        bonus += 0.20;
                    }
                } else {
                    bonus += 0.10;
                }
            } else {
                bonus -= 0.25;
            }
        } else {
            let bv = score_877_block(st, cfg, &roles, o);
            if bv > 0.0 {
                bonus += bv;
            } else if cur_lv >= 1 {
                bonus += if o.after_lvl >= 6 { 0.05 } else { -0.15 };
            } else {
                bonus -= 0.45;
            }
        }

        let ev = 1.35 * du + bonus + rainbow_w * (raw_pts / 60.0);
        base_evs[idx] = ev;
        if ev > best_ev {
            best_ev = ev;
            best_idx = idx;
            best_du = du;
        }
    }

    // Reroll check
    let can_reroll = st.coins >= 40;
    let mut reroll_ev_base: Option<f64> = None;
    if can_reroll {
        let exp_u = estimate_party_draw_u(&roles, st.miracle_h, st.floor);
        let rem_unop = roles[0].unopened_total() + roles[1].unopened_total() + roles[2].unopened_total();
        let open_b = if rem_unop > 0 && st.floor >= 12 {
            0.55
        } else if rem_unop > 0 {
            0.30
        } else {
            0.0
        };
        let rr_ev = 1.35 * exp_u + open_b - 40.0 * lam;
        let bo = offers[best_idx];
        let b_cur = if bo.is_new { 0 } else { st.levels[bo.card_idx as usize] };
        let b_tgt = cfg.targets[bo.card_idx as usize];
        let tot_unop6 = roles[0].unopened_lv6 + roles[1].unopened_lv6 + roles[2].unopened_lv6;
        let early_fish = st.floor <= p.early_fish_max_floor
            && screen_rerolls < p.early_fish_max_rerolls
            && st.coins >= p.early_fish_min_coins
            && tot_unop6 > 0
            && h_left > 0
            && ((b_cur == 0 && bo.after_lvl == 1 && b_tgt >= 6)
                || (b_cur >= 1 && bo.after_lvl == b_cur + 1 && bo.after_lvl <= 4 && best_du > 0.0));
        if early_fish {
            return None;
        }
        if best_du <= 0.0 && rr_ev > best_ev {
            reroll_ev_base = Some(rr_ev);
        }
    }

    // Blend with ValueNet if present
    if let Some(net) = vn {
        let alpha = net.alpha as f64;
        let base_feat = encode_state_v5(st, cfg);
        let (v_base_arr, aux_base) = net.predict_with_aux(&base_feat);
        let v_base = v_base_arr[0] as f64;
        let use_aux = aux_base.is_some()
            && (p.aux_w_open != 0.0 || p.aux_w_r9_bubble != 0.0 || p.aux_w_nat_safe != 0.0);

        let mut best_comb = -1e9f64;
        let mut chosen: Option<usize> = Some(0);
        for (idx, &o) in offers.iter().enumerate() {
            let mut st_after = st.clone();
            st_after.apply_offer_pick(o);
            let f_after = encode_state_v5(&st_after, cfg);
            let (v_a_arr, aux_a) = net.predict_with_aux(&f_after);
            let mut dv = (v_a_arr[0] as f64) - v_base;
            if use_aux {
                if let (Some(ab), Some(aa)) = (aux_base, aux_a) {
                    let d_nat = (aa[0] - ab[0]) as f64;
                    let d_open = (aa[1] - ab[1]) as f64;
                    let d_r9 = (aa[2] - ab[2]) as f64;
                    let p_r9 = ab[2] as f64;
                    dv += p.aux_w_open * d_open;
                    if p_r9 > 0.15 && p_r9 < 0.85 {
                        dv += p.aux_w_r9_bubble * d_r9;
                    } else if p_r9 >= 0.85 {
                        dv += p.aux_w_nat_safe * (d_nat * 100.0);
                    }
                }
            }
            let comb = (1.0 - alpha) * base_evs[idx] + alpha * dv;
            if comb > best_comb {
                best_comb = comb;
                chosen = Some(idx);
            }
        }
        if let Some(rr_b) = reroll_ev_base {
            let mut st_rr = st.clone();
            st_rr.coins -= 40;
            let dv_rr = if (p.expectimax_flags & (2 | 16)) != 0 {
                // Lookahead B / B2: 1-step ValueNet-Leaf Expectimax over K=12 sampled next pages
                let mut q_rng = FastRng::seed_from_u64(
                    0x517cc1b727220a95u64
                        ^ ((st.decision_steps as u64).wrapping_mul(0x9e3779b97f4a7c15))
                        ^ ((st.coins as u64) << 17)
                        ^ ((screen_rerolls as u64) << 3),
                );
                let mut sum_max = 0.0f64;
                let k_exp = 12usize;
                for _ in 0..k_exp {
                    let (p_off, n_p) = st_rr.draw_potential_page(&mut q_rng, 0, 0, None);
                    let mut best_p = v_base;
                    for j in 0..n_p {
                        let mut st_c = st_rr.clone();
                        st_c.apply_offer_pick(p_off[j]);
                        let vc = net.predict_one(&encode_state_v5(&st_c, cfg))[0] as f64;
                        if j == 0 || vc > best_p {
                            best_p = vc;
                        }
                    }
                    sum_max += best_p;
                }
                (sum_max / (k_exp as f64)) - v_base
            } else {
                let f_rr = encode_state_v5(&st_rr, cfg);
                (net.predict_one(&f_rr)[1] as f64) - v_base
            };
            let comb_rr = (1.0 - alpha) * rr_b + alpha * dv_rr;
            if comb_rr > best_comb {
                return None;
            }
        } else if (p.expectimax_flags & 2) != 0 && can_reroll && screen_rerolls < 2 && best_du < 2.0 {
            // Lookahead B rescue: also test 1-step Expectimax when best pick is weak (<2 eff gain)
            let mut st_rr = st.clone();
            st_rr.coins -= 40;
            let mut q_rng = FastRng::seed_from_u64(
                0x517cc1b727220a95u64
                    ^ ((st.decision_steps as u64).wrapping_mul(0x9e3779b97f4a7c15))
                    ^ ((st.coins as u64) << 17)
                    ^ ((screen_rerolls as u64) << 3),
            );
            let mut sum_max = 0.0f64;
            let k_exp = 12usize;
            for _ in 0..k_exp {
                let (p_off, n_p) = st_rr.draw_potential_page(&mut q_rng, 0, 0, None);
                let mut best_p = v_base;
                for j in 0..n_p {
                    let mut st_c = st_rr.clone();
                    st_c.apply_offer_pick(p_off[j]);
                    let vc = net.predict_one(&encode_state_v5(&st_c, cfg))[0] as f64;
                    if j == 0 || vc > best_p {
                        best_p = vc;
                    }
                }
                sum_max += best_p;
            }
            let dv_rr = (sum_max / (k_exp as f64)) - v_base;
            let exp_u = estimate_party_draw_u(&roles, st.miracle_h, st.floor);
            let rem_unop = roles[0].unopened_total() + roles[1].unopened_total() + roles[2].unopened_total();
            let open_b = if rem_unop > 0 && st.floor >= 12 { 0.55 } else if rem_unop > 0 { 0.30 } else { 0.0 };
            let rr_b = 1.35 * exp_u + open_b - 40.0 * lam;
            let comb_rr = (1.0 - alpha) * rr_b + alpha * dv_rr;
            if comb_rr > best_comb + 0.25 {
                return None;
            }
        }
        return chosen;
    }

    if reroll_ev_base.is_some() {
        None
    } else {
        Some(best_idx)
    }
}

/// Choose enhancer pick (0..cands.len()).
pub fn decide_enhancer_pick(
    st: &SimState,
    cfg: &SimConfig,
    cands: &[usize],
    delta: u8,
    vn: Option<&ValueNetWeights>,
) -> usize {
    let roles = compute_roles(st, cfg);
    let has_future_p2 = st.bel_charges_left > 0.15 && (st.shop_ordinal < 4 || st.coins >= 180);
    let mut base_evs = [0.0f64; 3];
    let mut best_idx = 0usize;
    let mut best_ev = -1e9f64;

    for (idx, &cid) in cands.iter().enumerate() {
        let cur = st.levels[cid];
        let after = (cur + delta).min(6);
        let tgt = cfg.targets[cid];
        let du = if tgt > cur {
            (after.min(tgt) - cur) as f64
        } else {
            0.0
        };
        let raw = ((after - cur) as f64) * 60.0;
        let mut anti = 0.0;
        if du > 0.0 && tgt >= 6 {
            let role = cid / CARDS_PER_ROLE;
            let rp = roles[role];
            let base_c = role * CARDS_PER_ROLE;
            let u_r = (base_c..base_c + CARDS_PER_ROLE)
                .filter(|&i| st.levels[i] >= 1 && st.levels[i] < 6)
                .count();
            if after >= 6 {
                anti += 0.35;
                if rp.owned_count >= rp.tau && rp.unopened_total() > 0 {
                    if u_r == 3 {
                        anti += 1.65;
                    } else if u_r == 4 {
                        anti += 0.65;
                    } else if u_r >= 1 && u_r < 3 {
                        anti += 0.45;
                    }
                }
            } else if cur == 4 && after == 5 && has_future_p2 {
                anti -= 0.45;
            }
        } else if du == 0.0 {
            anti -= if tgt == 1 { 0.80 } else { 0.25 };
        }
        let ev = 1.35 * du + anti + 0.04 * (raw / 60.0);
        base_evs[idx] = ev;
        if ev > best_ev {
            best_ev = ev;
            best_idx = idx;
        }
    }

    if let Some(net) = vn {
        let alpha = net.alpha as f64;
        let base_feat = encode_state_v5(st, cfg);
        let v_base = net.predict_one(&base_feat)[0] as f64;
        let mut best_c = -1e9f64;
        let mut chosen = 0usize;
        for (idx, &cid) in cands.iter().enumerate() {
            let mut st_a = st.clone();
            st_a.levels[cid] = (st_a.levels[cid] + delta).min(6);
            let dv = (net.predict_one(&encode_state_v5(&st_a, cfg))[0] as f64) - v_base;
            let comb = (1.0 - alpha) * base_evs[idx] + alpha * dv;
            if comb > best_c {
                best_c = comb;
                chosen = idx;
            }
        }
        return chosen;
    }
    best_idx
}

/// 20F exact 2^8 subset planner (mirrors `awei_formula._solve_20f_terminal_plan`).
fn solve_20f_plan(st: &SimState, cfg: &SimConfig, shelf: &[ShopGood; 8], p: &PolicyParams) -> (u8, usize) {
    let avail: Vec<usize> = (0..8).filter(|&i| !shelf[i].sold_out).collect();
    let n = avail.len();
    let roles = compute_roles(st, cfg);
    let ev_main = estimate_role_draw_u(roles[0], st.miracle_h, 20);
    let ev_rand = estimate_party_draw_u(&roles, st.miracle_h, 20);
    let (enh_u, enh_raw) = estimate_enhancer_pull(st, cfg);
    let base_score = st.build_score(cfg) as f64;
    let base_conc = st.active_concerto_levels(cfg);
    let rem_cap = (roles[0].rem_lv6_gap + roles[1].rem_lv6_gap + roles[2].rem_lv6_gap) as f64;

    let mut enh_costs = [0i32; 8];
    let mut enh_u_tab = [0.0f64; 8];
    let mut enh_r_tab = [0.0f64; 8];
    let mut enh_len = 1usize;
    if enh_raw > 0.0 {
        let mut free_av = st.enhancer_free;
        let mut p_idx = st.enhancer_paid_idx as usize;
        let mut cc = 0i32;
        let mut cu = 0.0f64;
        let mut cr = 0.0f64;
        let mut decay = 1.0f64;
        for _ in 0..7 {
            let sc = if free_av {
                free_av = false;
                0
            } else {
                let c = ENHANCER_TIERS[p_idx.min(6)];
                p_idx += 1;
                c
            };
            if cc + sc > st.coins {
                break;
            }
            cc += sc;
            cu = (cu + enh_u * decay).min(rem_cap);
            cr += enh_raw * decay;
            enh_costs[enh_len] = cc;
            enh_u_tab[enh_len] = cu;
            enh_r_tab[enh_len] = cr;
            enh_len += 1;
            decay *= 0.94;
        }
    }

    let mut best_mask = 0u8;
    let mut best_enh = 0usize;
    let mut best_val = -1e9f64;
    let mut best_cost = i32::MAX;

    for mask in 0..(1u32 << n) {
        let mut cost = 0i32;
        let mut du = 0.0f64;
        let mut draw_raw = 0.0f64;
        let mut note_raw = 0.0f64;
        let mut note_adds = [0u16; NUM_HUD_NOTES];
        let mut has_notes = false;
        let mut n_drinks = 0u32;
        let mut ok = true;

        for bit in 0..n {
            if (mask & (1 << bit)) == 0 {
                continue;
            }
            let g = shelf[avail[bit]];
            cost += g.price;
            if cost > st.coins {
                ok = false;
                break;
            }
            match g.kind {
                0 => {
                    let decay = if (p.f20_flags & 2) != 0 { 0.95f64.powi(n_drinks as i32) } else { 1.0 };
                    du += ev_main * decay;
                    draw_raw += if ev_main > 0.0 { 90.0 } else { 36.0 };
                    n_drinks += 1;
                }
                1 => {
                    let decay = if (p.f20_flags & 2) != 0 { 0.95f64.powi(n_drinks as i32) } else { 1.0 };
                    du += ev_rand * decay;
                    draw_raw += if ev_rand > 0.0 { 84.0 } else { 36.0 };
                    n_drinks += 1;
                }
                _ => {
                    if (g.note_idx as usize) < NUM_HUD_NOTES {
                        note_adds[g.note_idx as usize] += g.note_count;
                        has_notes = true;
                    }
                    note_raw += (g.note_count as f64) * 15.0;
                }
            }
        }
        if !ok {
            continue;
        }

        let dl = if has_notes && !cfg.concertos.is_empty() {
            let mut new_l = 0i32;
            for g in &cfg.concertos {
                for tier in &g.tiers {
                    if !tier.reachable {
                        break;
                    }
                    let pass = tier.reqs.iter().all(|&(k, r)| {
                        (k as usize) < NUM_HUD_NOTES && st.notes[k as usize] + note_adds[k as usize] >= r
                    });
                    if pass {
                        new_l += 1;
                    } else {
                        break;
                    }
                }
            }
            (new_l - base_conc).max(0) as f64
        } else {
            0.0
        };

        let rem = st.coins - cost;
        let mut e_idx = 0usize;
        for j in 0..enh_len {
            if enh_costs[j] <= rem {
                e_idx = j;
            } else {
                break;
            }
        }
        let rem_all_cap = rem_cap + (roles[0].unopened_lv1 + roles[1].unopened_lv1 + roles[2].unopened_lv1) as f64;
        let tot_u = if (p.f20_flags & 2) != 0 {
            (du + enh_u_tab[e_idx]).min(rem_all_cap)
        } else {
            du + enh_u_tab[e_idx]
        };
        let tot_raw = draw_raw + note_raw + dl * 120.0 + enh_r_tab[e_idx];
        let est_sc = base_score + tot_raw;
        let rb_w = if (p.f20_flags & 8) != 0 { 10.0 } else { p.f20_rainbow_bonus };
        let rb = if (p.f20_flags & 1) != 0 {
            // Tight variance-aware Rainbow cliff: only smooths around 8900..9080 so safe >=9100 runs never waste coins on notes
            let var_pulls = (n_drinks as f64) + 0.5 * (e_idx as f64);
            let sigma = (20.0f64).max(32.0 * var_pulls.sqrt());
            let z = ((est_sc - 9000.0) / sigma).clamp(-12.0, 12.0);
            let prob = 1.0 / (1.0 + (-z).exp());
            rb_w * prob + (est_sc - 9000.0).min(0.0) * 0.006
        } else if est_sc >= 9000.0 {
            rb_w
        } else {
            (est_sc - 9000.0) * 0.008
        };
        // Gated Page 1 restock option value: only save for Page 2 when Rainbow is already safe (>=9040) and large core gap remains
        let restock_opt = if (p.f20_flags & 4) != 0 && st.restocks_left > 0 && rem >= 260 {
            let spare = (rem - enh_costs[e_idx] - 100).max(0) as f64;
            let need_more = (rem_all_cap - tot_u).max(0.0);
            if est_sc >= 9040.0 && need_more > 1.0 {
                (spare / 100.0).min(4.0) * 0.45
            } else {
                0.0
            }
        } else {
            0.0
        };
        let val = 1.35 * tot_u + p.f20_w_concerto * dl + 0.025 * (tot_raw / 60.0) + rb + restock_opt;
        let tot_cost = cost + enh_costs[e_idx];
        if val > best_val + 1e-9 || ((val - best_val).abs() <= 1e-9 && tot_cost < best_cost) {
            best_val = val;
            best_mask = mask as u8;
            best_enh = e_idx;
            best_cost = tot_cost;
        }
    }

    // Convert avail bitmask to slot bitmask
    let mut slot_mask = 0u8;
    for bit in 0..n {
        if (best_mask & (1 << bit)) != 0 {
            slot_mask |= 1u8 << (avail[bit] as u8);
        }
    }
    (slot_mask, best_enh)
}

/// Choose shop shelf action: 0..8 = buy slot, 8 = restock, 9 = exit shelf.
pub fn decide_shop_shelf(st: &SimState, cfg: &SimConfig, shelf: &[ShopGood; 8], p: &PolicyParams) -> u8 {
    let roles = compute_roles(st, cfg);
    let rem_unop = roles[0].unopened_total() + roles[1].unopened_total() + roles[2].unopened_total();
    let rem_gap = roles[0].rem_lv6_gap + roles[1].rem_lv6_gap + roles[2].rem_lv6_gap;
    let can_restock = st.restocks_left > 0 && st.coins >= 100;

    if st.shop_ordinal == 4 {
        let (slot_mask, _enh) = solve_20f_plan(st, cfg, shelf, p);
        if slot_mask != 0 {
            // Buy drinks first, then cheapest (1:1 parity with awei_formula)
            let mut pick: Option<(u8, u8, i32)> = None;
            for i in 0..8 {
                if (slot_mask & (1u8 << i)) != 0 && !shelf[i].sold_out && st.coins >= shelf[i].price {
                    let prio = if shelf[i].kind <= 1 { 0u8 } else { 1u8 };
                    let key = (prio, shelf[i].price);
                    if pick.map_or(true, |(_, p0, pr0)| key < (p0, pr0)) {
                        pick = Some((i as u8, prio, shelf[i].price));
                    }
                }
            }
            if let Some((slot, _, _)) = pick {
                return slot;
            }
        }
        if can_restock {
            let enh_res = if rem_gap >= 3 && st.enhancer_paid_idx == 0 {
                360
            } else {
                180
            };
            if (rem_unop > 0 && st.coins >= 300)
                || ((rem_gap > 0 || st.build_score(cfg) < 9000) && st.coins >= p.f20_restock_min_coins + enh_res)
            {
                return 8;
            }
        }
        return 9;
    }

    // Mid-game shelf (F5 / F12 / F19)
    let lam = coin_shadow_price_p(st, &roles, false, p);
    let proj_score = projected_terminal_score(st, cfg);
    let ev_main = estimate_role_draw_u(roles[0], st.miracle_h, st.floor);
    let ev_rand = estimate_party_draw_u(&roles, st.miracle_h, st.floor);

    let mut best_act = 9u8;
    let mut best_ev = 0.0f64;

    for i in 0..8 {
        let g = shelf[i];
        if g.sold_out || st.coins < g.price {
            continue;
        }
        let f20_res = if st.shop_ordinal == 2 {
            p.f12_drink_res
        } else if proj_score < 9150.0 {
            p.f19_drink_res_low
        } else {
            p.f19_drink_res_high
        };
        if g.kind == 0 {
            if g.price >= 200 && (st.shop_ordinal <= 1 || st.coins - g.price < f20_res) {
                continue;
            }
            if roles[0].total_remaining_gain() == 0 {
                continue;
            }
            let open_urg = if roles[0].unopened_total() > 0 { 0.40 } else { 0.0 };
            let net = 1.35 * ev_main + open_urg + 0.04 - (g.price as f64) * lam;
            if net > 0.04 && net > best_ev {
                best_ev = net;
                best_act = i as u8;
            }
        } else if g.kind == 1 {
            if g.price >= 200 && (st.shop_ordinal <= 1 || st.coins - g.price < f20_res) {
                continue;
            }
            if rem_unop + rem_gap == 0 {
                continue;
            }
            let open_urg = if rem_unop > 0 { 0.35 } else { 0.0 };
            let net = 1.35 * ev_rand + open_urg + 0.03 - (g.price as f64) * lam;
            if net > 0.04 && net > best_ev {
                best_ev = net;
                best_act = i as u8;
            }
        } else {
            let (dl, raw, def_cov) = note_evaluation_p(st, cfg, g.note_idx, g.note_count, p);
            if g.kind == 3 && g.price >= 400 {
                continue;
            }
            if g.kind == 3 && g.price >= 320 && dl < p.allow_note15_320_min_dl {
                continue;
            }
            let cur_cnt = if (g.note_idx as usize) < NUM_HUD_NOTES {
                st.notes[g.note_idx as usize]
            } else {
                0
            };
            let rb = if g.price <= 45 && proj_score < p.rainbow_45c_thresh && st.coins >= 360 {
                (0.48 + (p.rainbow_45c_thresh - proj_score).max(0.0) / 1000.0).min(1.05)
            } else if proj_score < 9100.0 && g.discount_tier == 5 {
                0.48
            } else if proj_score < 8950.0 {
                0.26
            } else {
                0.0
            };
            let half_b = if g.price <= 45 && cur_cnt < 30 && (def_cov > 0 || proj_score < 9280.0) && st.coins >= 420 {
                0.30
            } else {
                0.0
            };
            if g.discount_tier == 10 && st.coins < 1100 && !(st.floor >= 19 && proj_score < 9020.0) && def_cov < 3 {
                continue;
            }
            let net = p.w_concerto * dl + 0.03 * (raw / 60.0) + rb + half_b - (g.price as f64) * lam;
            if net > 0.05 && net > best_ev {
                best_ev = net;
                best_act = i as u8;
            }
        }
    }

    if best_act == 9
        && can_restock
        && st.shop_ordinal == 3
        && st.restocks_left >= 2
        && st.coins >= p.f19_restock_min_coins
        && rem_unop + rem_gap > 0
    {
        return 8;
    }
    best_act
}

/// Exact O(U log U) analytical expectation of max over uniform 3-subsets (zero MC noise).
fn exact_3subset_max(vals: &mut [f64]) -> f64 {
    let u = vals.len();
    if u == 0 {
        return 0.0;
    }
    vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    if u <= 3 {
        return vals[0];
    }
    let denom = (u * (u - 1) * (u - 2)) as f64 / 6.0;
    let mut acc = 0.0f64;
    for idx in 0..(u - 2) {
        let rem = u - 1 - idx;
        let ways = (rem * (rem - 1)) as f64 / 2.0;
        acc += (ways / denom) * vals[idx];
    }
    acc
}

/// Lookahead A: Mid-game shop shelf ValueNet-Leaf Bellman blending (uses V_0 for notes, V_1/V_2 for drinks).
fn decide_shop_shelf_vn(
    st: &SimState,
    cfg: &SimConfig,
    shelf: &[ShopGood; 8],
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
) -> u8 {
    let Some(net) = vn else {
        return decide_shop_shelf(st, cfg, shelf, p);
    };
    if st.shop_ordinal >= 4 || (p.expectimax_flags & (1 | 8 | 32 | 64)) == 0 {
        return decide_shop_shelf(st, cfg, shelf, p);
    }

    let use_vn_drinks = (p.expectimax_flags & (1 | 8 | 64)) != 0;
    let protect_unop_100c = (p.expectimax_flags & 64) != 0;
    let use_vn_notes = (p.expectimax_flags & 1) != 0;
    let use_f15_restock_exp = (p.expectimax_flags & 32) != 0;

    let roles = compute_roles(st, cfg);
    let rem_unop = roles[0].unopened_total() + roles[1].unopened_total() + roles[2].unopened_total();
    let rem_gap = roles[0].rem_lv6_gap + roles[1].rem_lv6_gap + roles[2].rem_lv6_gap;
    let can_restock = st.restocks_left > 0 && st.coins >= 100;
    let lam = coin_shadow_price_p(st, &roles, false, p);
    let proj_score = projected_terminal_score(st, cfg);
    let ev_main = estimate_role_draw_u(roles[0], st.miracle_h, st.floor);
    let ev_rand = estimate_party_draw_u(&roles, st.miracle_h, st.floor);

    let v_base = net.predict_one(&encode_state_v5(st, cfg))[0] as f64;
    let a_s = if p.shop_vn_alpha > 0.0 { p.shop_vn_alpha } else { net.alpha as f64 };

    let mut best_act = 9u8;
    let mut best_ev = 0.0f64;

    for i in 0..8 {
        let g = shelf[i];
        if g.sold_out || st.coins < g.price {
            continue;
        }
        let f20_res = if st.shop_ordinal == 2 {
            p.f12_drink_res
        } else if proj_score < 9150.0 {
            p.f19_drink_res_low
        } else {
            p.f19_drink_res_high
        };
        if g.kind == 0 {
            if g.price >= 200 && (st.shop_ordinal <= 1 || st.coins - g.price < f20_res) {
                continue;
            }
            if roles[0].total_remaining_gain() == 0 {
                continue;
            }
            let open_urg = if roles[0].unopened_total() > 0 { 0.40 } else { 0.0 };
            let base_net = 1.35 * ev_main + open_urg + 0.04 - (g.price as f64) * lam;
            let comb = if use_vn_drinks && !(protect_unop_100c && roles[0].unopened_total() > 0 && g.price <= 100) {
                let mut st_a = st.clone();
                st_a.coins -= g.price;
                let dv_vn = (net.predict_one(&encode_state_v5(&st_a, cfg))[2] as f64) - v_base;
                (1.0 - a_s) * base_net + a_s * dv_vn
            } else {
                base_net
            };
            if comb > 0.04 && comb > best_ev {
                best_ev = comb;
                best_act = i as u8;
            }
        } else if g.kind == 1 {
            if g.price >= 200 && (st.shop_ordinal <= 1 || st.coins - g.price < f20_res) {
                continue;
            }
            if rem_unop + rem_gap == 0 {
                continue;
            }
            let open_urg = if rem_unop > 0 { 0.35 } else { 0.0 };
            let base_net = 1.35 * ev_rand + open_urg + 0.03 - (g.price as f64) * lam;
            let comb = if use_vn_drinks && !(protect_unop_100c && rem_unop > 0 && g.price <= 100) {
                let mut st_a = st.clone();
                st_a.coins -= g.price;
                let dv_vn = (net.predict_one(&encode_state_v5(&st_a, cfg))[1] as f64) - v_base;
                (1.0 - a_s) * base_net + a_s * dv_vn
            } else {
                base_net
            };
            if comb > 0.04 && comb > best_ev {
                best_ev = comb;
                best_act = i as u8;
            }
        } else {
            let (dl, raw, def_cov) = note_evaluation_p(st, cfg, g.note_idx, g.note_count, p);
            if g.kind == 3 && g.price >= 400 {
                continue;
            }
            if g.kind == 3 && g.price >= 320 && dl < p.allow_note15_320_min_dl {
                continue;
            }
            let cur_cnt = if (g.note_idx as usize) < NUM_HUD_NOTES {
                st.notes[g.note_idx as usize]
            } else {
                0
            };
            let rb = if g.price <= 45 && proj_score < p.rainbow_45c_thresh && st.coins >= 360 {
                (0.48 + (p.rainbow_45c_thresh - proj_score).max(0.0) / 1000.0).min(1.05)
            } else if proj_score < 9100.0 && g.discount_tier == 5 {
                0.48
            } else if proj_score < 8950.0 {
                0.26
            } else {
                0.0
            };
            let half_b = if g.price <= 45 && cur_cnt < 30 && (def_cov > 0 || proj_score < 9280.0) && st.coins >= 420 {
                0.30
            } else {
                0.0
            };
            if g.discount_tier == 10 && st.coins < 1100 && !(st.floor >= 19 && proj_score < 9020.0) && def_cov < 3 {
                continue;
            }
            let base_net = p.w_concerto * dl + 0.03 * (raw / 60.0) + rb + half_b - (g.price as f64) * lam;
            let comb = if use_vn_notes {
                let mut st_a = st.clone();
                st_a.coins -= g.price;
                if (g.note_idx as usize) < NUM_HUD_NOTES {
                    st_a.notes[g.note_idx as usize] = st_a.notes[g.note_idx as usize].saturating_add(g.note_count);
                }
                let dv_vn = (net.predict_one(&encode_state_v5(&st_a, cfg))[0] as f64) - v_base;
                (1.0 - a_s) * base_net + a_s * dv_vn
            } else {
                base_net
            };
            if comb > 0.05 && comb > best_ev {
                best_ev = comb;
                best_act = i as u8;
            }
        }
    }

    if best_act == 9
        && can_restock
        && st.shop_ordinal == 3
        && st.restocks_left >= 2
        && rem_unop + rem_gap > 0
    {
        if use_f15_restock_exp && st.coins >= 550 {
            // Lookahead D: Truncated 1-Shop ValueNet-Leaf Expectimax over K=8 replacement shelves!
            let mut q_rng = FastRng::seed_from_u64(
                0x9e3779b97f4a7c15u64 ^ ((st.coins as u64) << 11) ^ (st.decision_steps as u64),
            );
            let k_sh = 8usize;
            let mut sum_v = 0.0f64;
            for _ in 0..k_sh {
                let mut s_sim = st.clone();
                s_sim.coins -= 100;
                s_sim.restocks_left -= 1;
                let mut sh2 = s_sim.generate_shop_shelf(cfg, &mut q_rng, 3, true);
                // Greedily pick discounted drinks & notes on the replacement shelf (max 4 buys), then score leaf with V_0!
                let mut dv_drinks = 0.0f64;
                for _ in 0..4 {
                    let a2 = decide_shop_shelf(&s_sim, cfg, &sh2, p);
                    if (a2 as usize) >= 8 {
                        break;
                    }
                    let g2 = sh2[a2 as usize];
                    if g2.sold_out || s_sim.coins < g2.price {
                        break;
                    }
                    sh2[a2 as usize].sold_out = true;
                    if g2.kind == 0 || g2.kind == 1 {
                        let v_pre = net.predict_one(&encode_state_v5(&s_sim, cfg))[0] as f64;
                        s_sim.coins -= g2.price;
                        let head = if g2.kind == 0 { 2 } else { 1 };
                        let v_post = net.predict_one(&encode_state_v5(&s_sim, cfg))[head] as f64;
                        dv_drinks += v_post - v_pre;
                    } else {
                        s_sim.coins -= g2.price;
                        if (g2.note_idx as usize) < NUM_HUD_NOTES {
                            s_sim.notes[g2.note_idx as usize] = s_sim.notes[g2.note_idx as usize].saturating_add(g2.note_count);
                        }
                    }
                }
                let v_leaf = (net.predict_one(&encode_state_v5(&s_sim, cfg))[0] as f64) + dv_drinks;
                sum_v += v_leaf;
            }
            if (sum_v / (k_sh as f64)) > v_base + 0.15 {
                return 8;
            }
        } else if st.coins >= p.f19_restock_min_coins {
            return 8;
        }
    }
    best_act
}

/// Choose event option index (or `None` to close event).
pub fn decide_event_option(
    st: &SimState,
    cfg: &SimConfig,
    options: &[EventOptionSpec],
    p: &PolicyParams,
) -> Option<usize> {
    let roles = compute_roles(st, cfg);
    let lam = coin_shadow_price_p(st, &roles, false, p);
    let ev_party = estimate_party_draw_u(&roles, st.miracle_h, st.floor);
    let ev_main = estimate_role_draw_u(roles[0], st.miracle_h, st.floor);

    let mut best_idx: Option<usize> = None;
    let mut best_ev = 0.0f64;

    for (idx, opt) in options.iter().enumerate() {
        if st.coins < opt.min_coins {
            continue;
        }
        // Always take 650 gamble (option 10502) in ceiling mode
        if opt.option_id == 10502 {
            return Some(idx);
        }
        let mut ev = 0.0f64;
        for a in &opt.outcomes {
            let mut val = (a.coin_delta as f64) * lam;
            if a.random_notes > 0 {
                val += (a.random_notes as f64) * p.event_rand_note_val;
            } else if a.random_notes < 0 {
                val += (a.random_notes as f64) * (p.event_rand_note_val * 0.89);
            }
            for &(nid, cnt) in &a.specific_notes {
                if cnt > 0 {
                    let (dl, raw, _) = note_evaluation_p(st, cfg, nid, cnt as u16, p);
                    val += p.w_concerto * dl + 0.03 * (raw / 60.0);
                }
            }
            for &(_, scope) in &a.potential_draws {
                val += 1.35 * if scope == 1 { ev_main } else { ev_party };
            }
            ev += a.prob * val;
        }
        if ev > best_ev {
            best_ev = ev;
            best_idx = Some(idx);
        }
    }
    best_idx
}

/// Optional trajectory collector for ultra-fast ValueNet v6 training (zero overhead when `None`).
pub struct CollectorCtx {
    pub eps: f64,
    pub feats: Vec<[f32; FEAT_DIM_V5]>,
    pub heads: Vec<u8>,
}

impl CollectorCtx {
    pub fn new(eps: f64) -> Self {
        Self {
            eps,
            feats: Vec::with_capacity(110),
            heads: Vec::with_capacity(110),
        }
    }

    #[inline]
    pub fn push(&mut self, feat: [f32; FEAT_DIM_V5], head: u8) {
        self.feats.push(feat);
        self.heads.push(head);
    }
}

/// Run a potential draw loop inside an episode (with optional rollout search and dataset collection).
pub fn handle_potential_draw(
    st: &mut SimState,
    cfg: &SimConfig,
    rng: &mut FastRng,
    rarity: u8,
    role_scope: u8,
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
    rollout_k: usize,
    mut rec: Option<&mut CollectorCtx>,
) {
    let bound = match role_scope {
        1 => Some(0usize),
        2 => Some(if rng.gen_range(2) == 0 { 1 } else { 2 }),
        _ => None,
    };
    let mut screen_rerolls = 0usize;
    loop {
        if st.decision_steps >= 346 {
            return;
        }
        let (offers, n_off) = st.draw_potential_page(rng, rarity, role_scope, bound);
        if n_off == 0 {
            return;
        }
        let slice = &offers[..n_off];
        if let Some(ref mut c) = rec {
            let head = if st.shop_ordinal > 0 && role_scope == 1 { 2u8 } else { 1u8 };
            c.push(encode_state_v5(st, cfg), head);
        }
        let mut choice = if rollout_k > 0 && n_off >= 2 {
            rollout_search_potential(st, cfg, slice, screen_rerolls, rarity, role_scope, bound, p, vn, rollout_k, rng.next_u64())
        } else {
            decide_potential_pick(st, cfg, slice, screen_rerolls, p, vn, None)
        };
        // Epsilon-exploration for counterfactual off-policy diversity when collecting training data
        if let Some(ref c) = rec {
            if c.eps > 0.0 && n_off >= 2 && rng.gen_f64() < c.eps {
                if st.coins >= 40 && screen_rerolls < 2 && rng.gen_f64() < 0.22 {
                    choice = None;
                } else {
                    let alt = rng.gen_range(n_off);
                    choice = Some(alt);
                }
            }
        }
        st.decision_steps += 1;
        match choice {
            None if st.coins >= 40 => {
                st.coins -= 40;
                screen_rerolls += 1;
            }
            Some(slot) => {
                st.apply_offer_pick(slice[slot.min(n_off - 1)]);
                if let Some(ref mut c) = rec {
                    c.push(encode_state_v5(st, cfg), 0);
                }
                return;
            }
            _ => {
                st.apply_offer_pick(slice[0]);
                if let Some(ref mut c) = rec {
                    c.push(encode_state_v5(st, cfg), 0);
                }
                return;
            }
        }
    }
}

/// Zero-leakage Monte Carlo Rollout Search at a potential pick decision point!
/// Evaluates each candidate card (+ optional reroll) via `k` independent full rollouts to 20F.
fn rollout_search_potential(
    st: &SimState,
    cfg: &SimConfig,
    offers: &[OfferCard],
    screen_rerolls: usize,
    rarity: u8,
    role_scope: u8,
    bound: Option<usize>,
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
    k: usize,
    search_seed: u64,
) -> Option<usize> {
    let mut best_choice: Option<usize> = Some(0);
    let mut best_u = -1e9f64;

    for (idx, &o) in offers.iter().enumerate() {
        let mut tot_u = 0.0f64;
        for r in 0..k {
            // Common Random Numbers across candidate picks for huge variance reduction!
            let mut r_rng = FastRng::seed_from_u64(search_seed ^ ((r as u64).wrapping_mul(0x9e3779b97f4a7c15)));
            let mut sim_st = st.clone();
            sim_st.apply_offer_pick(o);
            let res = finish_episode_from(sim_st, cfg, &mut r_rng, p, None, 0, 0, None);
            tot_u += res.utility;
        }
        let avg_u = tot_u / (k as f64);
        if avg_u > best_u {
            best_u = avg_u;
            best_choice = Some(idx);
        }
    }

    // Also consider reroll if affordable and screen_rerolls < 2
    if st.coins >= 40 && screen_rerolls < 2 {
        let mut tot_u = 0.0f64;
        for r in 0..k {
            let mut r_rng = FastRng::seed_from_u64(search_seed ^ ((r as u64).wrapping_mul(0x9e3779b97f4a7c15)));
            let mut sim_st = st.clone();
            sim_st.coins -= 40;
            // Complete this draw with base policy, then finish episode
            let (next_off, n_next) = sim_st.draw_potential_page(&mut r_rng, rarity, role_scope, bound);
            if n_next > 0 {
                let c = decide_potential_pick(&sim_st, cfg, &next_off[..n_next], screen_rerolls + 1, p, vn, None).unwrap_or(0);
                sim_st.apply_offer_pick(next_off[c.min(n_next - 1)]);
            }
            let res = finish_episode_from(sim_st, cfg, &mut r_rng, p, None, 0, 0, None);
            tot_u += res.utility;
        }
        let avg_u = tot_u / (k as f64);
        if avg_u > best_u {
            best_choice = None;
        }
    }
    best_choice
}

fn handle_event(
    st: &mut SimState,
    cfg: &SimConfig,
    rng: &mut FastRng,
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
    rollout_k: usize,
    mut rec: Option<&mut CollectorCtx>,
) {
    if st.decision_steps >= 346 || cfg.events.is_empty() {
        return;
    }
    // Event 105 priority before F5
    let mut chosen_ev_idx: Option<usize> = None;
    if st.floor < 5 {
        if let Some(pos105) = cfg.events.iter().position(|e| e.event_id == 105) {
            if (st.seen_events_mask & (1u64 << (pos105.min(63)))) == 0 && rng.gen_f64() < 0.70 {
                chosen_ev_idx = Some(pos105);
            }
        }
    }
    if chosen_ev_idx.is_none() {
        let mut w_buf = [0u32; 64];
        let mut idx_buf = [0usize; 64];
        let mut n_av = 0usize;
        for (i, ev) in cfg.events.iter().enumerate().take(64) {
            if ev.event_id != 105 && ev.weight > 0 && (st.seen_events_mask & (1u64 << i)) == 0 {
                w_buf[n_av] = ev.weight;
                idx_buf[n_av] = i;
                n_av += 1;
            }
        }
        if n_av == 0 {
            return;
        }
        let pick = rng.choose_weighted_u32(&w_buf[..n_av]);
        chosen_ev_idx = Some(idx_buf[pick]);
    }
    let ev_idx = chosen_ev_idx.unwrap();
    if ev_idx < 64 {
        st.seen_events_mask |= 1u64 << ev_idx;
    }
    let ev = &cfg.events[ev_idx];
    if ev.options.is_empty() {
        return;
    }
    // Replicate world_model.py Event 107 / 108 sampling: 2 random specific-note options + fixed tail (10708 / 10808,10809)
    let sampled_buf: Vec<EventOptionSpec>;
    let shown_opts: &[EventOptionSpec] = if ev.event_id == 107 || ev.event_id == 108 {
        let mut var_opts: Vec<&EventOptionSpec> = Vec::new();
        let mut fixed_opts: Vec<&EventOptionSpec> = Vec::new();
        for o in &ev.options {
            if o.option_id == 10708 || o.option_id == 10808 || o.option_id == 10809 {
                fixed_opts.push(o);
            } else {
                var_opts.push(o);
            }
        }
        let mut picks: Vec<EventOptionSpec> = Vec::with_capacity(4);
        let k = 2.min(var_opts.len());
        for _ in 0..k {
            let j = rng.gen_range(var_opts.len());
            picks.push(var_opts.swap_remove(j).clone());
        }
        for fo in fixed_opts {
            picks.push(fo.clone());
        }
        sampled_buf = picks;
        &sampled_buf
    } else {
        &ev.options
    };
    let opt_pick = decide_event_option(st, cfg, shown_opts, p);
    st.decision_steps += 1;
    let Some(oi) = opt_pick else {
        return;
    };
    let opt = &shown_opts[oi];
    if opt.outcomes.is_empty() {
        return;
    }
    // Dynamic 105 pity prob (30/65/100)
    let atom = if opt.option_id == 10502 && opt.outcomes.len() >= 2 {
        let p_win = match st.event_105_pity {
            0 => 0.30,
            1 => 0.65,
            _ => 1.00,
        };
        if rng.gen_f64() < p_win {
            st.event_105_pity = 0;
            &opt.outcomes[0]
        } else {
            st.gamble_105_failed = true;
            st.event_105_pity = (st.event_105_pity + 1).min(2);
            &opt.outcomes[1]
        }
    } else {
        let probs: Vec<f64> = opt.outcomes.iter().map(|a| a.prob).collect();
        &opt.outcomes[rng.choose_weighted_f64(&probs)]
    };

    st.coins = (st.coins + atom.coin_delta).clamp(0, 6200);
    st.hp_pct = (st.hp_pct + atom.hp_delta).clamp(1, 100);
    for &(nid, cnt) in &atom.specific_notes {
        if (nid as usize) < NUM_HUD_NOTES {
            let v = (st.notes[nid as usize] as i32 + cnt).max(0) as u16;
            st.notes[nid as usize] = v;
        }
    }
    if atom.random_notes > 0 {
        st.add_notes(cfg, rng, atom.random_notes as f64);
    } else if atom.random_notes < 0 {
        for _ in 0..(-atom.random_notes) {
            let mut nz = [0usize; NUM_HUD_NOTES];
            let mut n_nz = 0usize;
            for i in 0..NUM_HUD_NOTES {
                if st.notes[i] > 0 {
                    nz[n_nz] = i;
                    n_nz += 1;
                }
            }
            if n_nz > 0 {
                let pick = nz[rng.gen_range(n_nz)];
                st.notes[pick] -= 1;
            }
        }
    }
    for &(rarity, scope) in &atom.potential_draws {
        if st.floor < 3 {
            st.npc3_event_reward = true;
        }
        handle_potential_draw(st, cfg, rng, rarity, scope, p, vn, rollout_k, rec.as_deref_mut());
    }
}

fn handle_shop(
    st: &mut SimState,
    cfg: &SimConfig,
    rng: &mut FastRng,
    shop_ordinal: u8,
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
    rollout_pot_k: usize,
    rollout_shop_k: usize,
    mut rec: Option<&mut CollectorCtx>,
) {
    st.shop_ordinal = shop_ordinal;
    st.enhancer_paid_idx = 0;
    let is_terminal = shop_ordinal == 4;
    let mut shelf = st.generate_shop_shelf(cfg, rng, shop_ordinal, false);
    let mut visited_shelf = false;

    while st.decision_steps < 346 {
        let enh_cost = if st.enhancer_free {
            0
        } else {
            ENHANCER_TIERS[(st.enhancer_paid_idx as usize).min(6)]
        };
        let mut enh_elig = [0usize; TOTAL_CARDS];
        let mut n_elig = 0usize;
        for i in 0..TOTAL_CARDS {
            if st.levels[i] >= 1 && st.levels[i] < 6 {
                enh_elig[n_elig] = i;
                n_elig += 1;
            }
        }
        let can_enh = n_elig > 0 && st.coins >= enh_cost;

        // Shop entry decision (visit shelf first, then enhance if worthwhile)
        if !visited_shelf {
            visited_shelf = true;
            st.decision_steps += 1;
            // Shelf loop
            while st.decision_steps < 346 {
                let act = if rollout_shop_k > 0 && !is_terminal {
                    rollout_search_shop_shelf(st, cfg, &shelf, p, vn, rollout_shop_k, rng.next_u64())
                } else {
                    decide_shop_shelf_vn(st, cfg, &shelf, p, vn)
                };
                st.decision_steps += 1;
                if act == 9 {
                    break;
                }
                if act == 8 && st.restocks_left > 0 && st.coins >= 100 {
                    st.coins -= 100;
                    st.restocks_left -= 1;
                    shelf = st.generate_shop_shelf(cfg, rng, shop_ordinal, true);
                    continue;
                }
                if (act as usize) < 8 {
                    let g = shelf[act as usize];
                    if g.sold_out || st.coins < g.price {
                        break;
                    }
                    st.coins -= g.price;
                    shelf[act as usize].sold_out = true;
                    match g.kind {
                        0 => handle_potential_draw(st, cfg, rng, 0, 1, p, vn, rollout_pot_k, rec.as_deref_mut()),
                        1 => handle_potential_draw(st, cfg, rng, 0, 0, p, vn, rollout_pot_k, rec.as_deref_mut()),
                        _ => {
                            if (g.note_idx as usize) < NUM_HUD_NOTES {
                                st.notes[g.note_idx as usize] =
                                    st.notes[g.note_idx as usize].saturating_add(g.note_count);
                            }
                            if let Some(ref mut c) = rec {
                                c.push(encode_state_v5(st, cfg), 0);
                            }
                        }
                    }
                } else {
                    break;
                }
            }
            continue;
        }

        // Enhancer decision (1:1 parity with awei_formula._decide_shop_entry)
        let want_enh = if can_enh {
            let (eu, er) = estimate_enhancer_pull(st, cfg);
            if is_terminal {
                eu > 0.0 || (st.build_score(cfg) < 9000 && er > 0.0)
            } else if enh_cost <= 180 {
                let roles = compute_roles(st, cfg);
                let lam = coin_shadow_price_p(st, &roles, false, p);
                let f19_ok = !(shop_ordinal == 3 && enh_cost >= 120 && st.coins - enh_cost < 260)
                    || eu >= 1.25;
                let base_net = 1.35 * eu + 0.02 * (er / 60.0) - (enh_cost as f64) * lam;
                let net = if (p.expectimax_flags & 4) != 0 {
                    if let Some(net_w) = vn {
                        // Lookahead C: Exact O(U log U) Hypergeometric 1-Step ValueNet-Leaf Expectimax!
                        let v_base = net_w.predict_one(&encode_state_v5(st, cfg))[0] as f64;
                        let mut v1_buf = [0.0f64; TOTAL_CARDS];
                        let mut v2_buf = [0.0f64; TOTAL_CARDS];
                        let p2 = st.bel_p2_prob as f64;
                        for j in 0..n_elig {
                            let cid = enh_elig[j];
                            let mut s1 = st.clone();
                            s1.coins -= enh_cost;
                            if s1.enhancer_free { s1.enhancer_free = false; } else { s1.enhancer_paid_idx = (s1.enhancer_paid_idx + 1).min(6); }
                            s1.levels[cid] = (s1.levels[cid] + 1).min(6);
                            v1_buf[j] = net_w.predict_one(&encode_state_v5(&s1, cfg))[0] as f64;

                            if p2 > 0.0 {
                                let mut s2 = st.clone();
                                s2.coins -= enh_cost;
                                if s2.enhancer_free { s2.enhancer_free = false; } else { s2.enhancer_paid_idx = (s2.enhancer_paid_idx + 1).min(6); }
                                s2.levels[cid] = (s2.levels[cid] + 2).min(6);
                                v2_buf[j] = net_w.predict_one(&encode_state_v5(&s2, cfg))[0] as f64;
                            }
                        }
                        let ev1 = exact_3subset_max(&mut v1_buf[..n_elig]);
                        let ev_all = if p2 > 0.0 {
                            let ev2 = exact_3subset_max(&mut v2_buf[..n_elig]);
                            (1.0 - p2) * ev1 + p2 * ev2
                        } else {
                            ev1
                        };
                        let dv_enh = ev_all - v_base;
                        let a_e = net_w.alpha as f64;
                        (1.0 - a_e) * base_net + a_e * dv_enh
                    } else {
                        base_net
                    }
                } else {
                    base_net
                };
                f19_ok && ((enh_cost == 0 && eu > 0.0) || net > 0.12)
            } else {
                false
            }
        } else {
            false
        };
        st.decision_steps += 1;
        if !want_enh {
            return;
        }
        st.coins -= enh_cost;
        st.enhancer_uses += 1;
        if st.enhancer_free {
            st.enhancer_free = false;
        } else {
            st.enhancer_paid_idx = (st.enhancer_paid_idx + 1).min(6);
        }
        rng.shuffle(&mut enh_elig[..n_elig]);
        let k_c = n_elig.min(3);
        let cands = &enh_elig[..k_c];
        let all_lv5 = cands.iter().all(|&c| st.levels[c] >= 5);
        let delta = st.roll_enhancer_delta(rng, all_lv5);
        let mut pick = decide_enhancer_pick(st, cfg, cands, delta, vn);
        if let Some(ref c) = rec {
            if c.eps > 0.0 && k_c >= 2 && rng.gen_f64() < c.eps {
                pick = rng.gen_range(k_c);
            }
        }
        st.decision_steps += 1;
        let cid = cands[pick.min(k_c - 1)];
        st.levels[cid] = (st.levels[cid] + delta).min(6);
        if let Some(ref mut c) = rec {
            c.push(encode_state_v5(st, cfg), 0);
        }
    }
}

/// Zero-leakage Online Monte Carlo Rollout Search on mid-game shop shelf!
/// Properly finishes the remaining current shelf + enhancer before rolling out to 20F.
fn rollout_search_shop_shelf(
    st: &SimState,
    cfg: &SimConfig,
    shelf: &[ShopGood; 8],
    p: &PolicyParams,
    _vn: Option<&ValueNetWeights>,
    k: usize,
    search_seed: u64,
) -> u8 {
    // Evaluate Exit (9) + affordable unsold goods (skip 400c note_15)
    let mut cands = [9u8; 10];
    let mut n_c = 1usize; // cands[0] = 9 (exit)
    for i in 0..8 {
        let g = shelf[i];
        if !g.sold_out && st.coins >= g.price && !(g.kind == 3 && g.price >= 400) {
            cands[n_c] = i as u8;
            n_c += 1;
        }
    }
    if st.restocks_left > 0 && st.coins >= 100 && st.shop_ordinal == 3 && st.restocks_left >= 2 {
        cands[n_c] = 8;
        n_c += 1;
    }
    if n_c <= 1 {
        return 9;
    }

    let mut best_act = 9u8;
    let mut best_u = -1e9f64;
    for ci in 0..n_c {
        let act = cands[ci];
        let mut tot_u = 0.0f64;
        for r in 0..k {
            // Common Random Numbers across candidate actions within the same rollout index r!
            let mut r_rng = FastRng::seed_from_u64(search_seed ^ ((r as u64).wrapping_mul(0x9e3779b97f4a7c15)));
            let mut sim_st = st.clone();
            let mut sim_shelf = *shelf;
            let mut continue_shelf = false;
            if act == 8 {
                sim_st.coins -= 100;
                sim_st.restocks_left -= 1;
                sim_shelf = sim_st.generate_shop_shelf(cfg, &mut r_rng, sim_st.shop_ordinal, true);
                continue_shelf = true;
            } else if act < 8 {
                let g = sim_shelf[act as usize];
                sim_st.coins -= g.price;
                sim_shelf[act as usize].sold_out = true;
                match g.kind {
                    0 => handle_potential_draw(&mut sim_st, cfg, &mut r_rng, 0, 1, p, None, 0, None),
                    1 => handle_potential_draw(&mut sim_st, cfg, &mut r_rng, 0, 0, p, None, 0, None),
                    _ => {
                        if (g.note_idx as usize) < NUM_HUD_NOTES {
                            sim_st.notes[g.note_idx as usize] =
                                sim_st.notes[g.note_idx as usize].saturating_add(g.note_count);
                        }
                    }
                }
                continue_shelf = true;
            }
            // Finish remaining items on this shelf with fast white-box
            if continue_shelf {
                for _ in 0..10 {
                    let a2 = decide_shop_shelf(&sim_st, cfg, &sim_shelf, p);
                    if a2 == 9 {
                        break;
                    }
                    if a2 == 8 && sim_st.restocks_left > 0 && sim_st.coins >= 100 {
                        sim_st.coins -= 100;
                        sim_st.restocks_left -= 1;
                        sim_shelf = sim_st.generate_shop_shelf(cfg, &mut r_rng, sim_st.shop_ordinal, true);
                    } else if (a2 as usize) < 8 && !sim_shelf[a2 as usize].sold_out && sim_st.coins >= sim_shelf[a2 as usize].price {
                        let g2 = sim_shelf[a2 as usize];
                        sim_st.coins -= g2.price;
                        sim_shelf[a2 as usize].sold_out = true;
                        match g2.kind {
                            0 => handle_potential_draw(&mut sim_st, cfg, &mut r_rng, 0, 1, p, None, 0, None),
                            1 => handle_potential_draw(&mut sim_st, cfg, &mut r_rng, 0, 0, p, None, 0, None),
                            _ => {
                                if (g2.note_idx as usize) < NUM_HUD_NOTES {
                                    sim_st.notes[g2.note_idx as usize] =
                                        sim_st.notes[g2.note_idx as usize].saturating_add(g2.note_count);
                                }
                            }
                        }
                    } else {
                        break;
                    }
                }
            }
            // Also finish current floor's enhancer pulls before leaving shop!
            for _ in 0..5 {
                let enh_cost = if sim_st.enhancer_free {
                    0
                } else {
                    ENHANCER_TIERS[(sim_st.enhancer_paid_idx as usize).min(6)]
                };
                let mut enh_elig = [0usize; TOTAL_CARDS];
                let mut n_elig = 0usize;
                for i in 0..TOTAL_CARDS {
                    if sim_st.levels[i] >= 1 && sim_st.levels[i] < 6 {
                        enh_elig[n_elig] = i;
                        n_elig += 1;
                    }
                }
                if n_elig == 0 || sim_st.coins < enh_cost || enh_cost > 180 {
                    break;
                }
                let (eu, er) = estimate_enhancer_pull(&sim_st, cfg);
                let roles = compute_roles(&sim_st, cfg);
                let lam = coin_shadow_price_p(&sim_st, &roles, false, p);
                let f19_ok = !(sim_st.shop_ordinal == 3 && enh_cost >= 120 && sim_st.coins - enh_cost < 260)
                    || eu >= 1.25;
                let net = 1.35 * eu + 0.02 * (er / 60.0) - (enh_cost as f64) * lam;
                if !(f19_ok && ((enh_cost == 0 && eu > 0.0) || net > 0.12)) {
                    break;
                }
                sim_st.coins -= enh_cost;
                if sim_st.enhancer_free {
                    sim_st.enhancer_free = false;
                } else {
                    sim_st.enhancer_paid_idx = (sim_st.enhancer_paid_idx + 1).min(6);
                }
                r_rng.shuffle(&mut enh_elig[..n_elig]);
                let k_c = n_elig.min(3);
                let all_lv5 = enh_elig[..k_c].iter().all(|&c| sim_st.levels[c] >= 5);
                let delta = sim_st.roll_enhancer_delta(&mut r_rng, all_lv5);
                let pick = decide_enhancer_pick(&sim_st, cfg, &enh_elig[..k_c], delta, None);
                let cid = enh_elig[pick.min(k_c - 1)];
                sim_st.levels[cid] = (sim_st.levels[cid] + delta).min(6);
            }

            let res = finish_episode_from(sim_st, cfg, &mut r_rng, p, None, 0, 0, None);
            tot_u += res.utility;
        }
        let avg_u = tot_u / (k as f64);
        if avg_u > best_u {
            best_u = avg_u;
            best_act = act;
        }
    }
    best_act
}

/// Finish an episode starting from `st.route_idx + 1` to the end of D8_ROUTE.
pub fn finish_episode_from(
    mut st: SimState,
    cfg: &SimConfig,
    rng: &mut FastRng,
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
    rollout_pot_k: usize,
    rollout_shop_k: usize,
    mut rec: Option<&mut CollectorCtx>,
) -> EpisodeResult {
    let start = (st.route_idx as usize).min(D8_ROUTE.len());
    for idx in start..D8_ROUTE.len() {
        if st.decision_steps >= 346 {
            break;
        }
        let (kind, floor, param) = D8_ROUTE[idx];
        st.route_idx = (idx + 1) as u8;
        st.floor = floor;
        match kind {
            RouteKind::Battle => {
                st.coins = (st.coins + param).min(6200);
                // Extra +50 coin pity
                let pb = if st.true_gc >= 5 {
                    0.0
                } else {
                    (((st.true_fc as usize) + 1) * 30).min(100) as f64 / 101.0
                };
                let hit = rng.gen_f64() < pb;
                if hit {
                    st.coins = (st.coins + 50).min(6200);
                    if st.true_gc + 1 >= 5 {
                        st.true_gc = 5;
                        st.true_fc = 0;
                    } else {
                        st.true_gc += 1;
                        st.true_fc = 0;
                    }
                } else if st.true_gc < 5 {
                    st.true_fc = (st.true_fc + 1).min(3);
                }
                if floor == 1 {
                    st.true_g1 = if hit { 1 } else { 0 };
                }
                st.bel_coin_bonus_prob = if st.true_gc >= 5 {
                    0.0
                } else {
                    (((st.true_fc as usize) + 1) * 30).min(100) as f32 / 101.0
                };

                if param == 80 {
                    st.add_notes(cfg, rng, cfg.normal_note_base);
                } else if param == 320 {
                    st.add_notes(cfg, rng, cfg.elite_note_base);
                    st.hp_pct = (st.hp_pct + 50).min(100);
                } else {
                    st.add_notes(cfg, rng, cfg.boss_note_base + if floor < 20 { 4.5 } else { 0.0 });
                    st.hp_pct = (st.hp_pct + 50).min(100);
                }
                if rng.gen_f64() < 0.18 {
                    st.add_notes(cfg, rng, 6.0);
                }
                st.k_npc = (st.k_npc + 1).min(4);
                if cfg.event_30pct_per_battle && (param == 80 || param == 320) && rng.gen_f64() < 0.30 {
                    handle_event(&mut st, cfg, rng, p, vn, rollout_pot_k, rec.as_deref_mut());
                }
            }
            RouteKind::Core => {
                st.special_count = (st.special_count + 1).min(6);
                st.team_level = (st.team_level + 1).min(20);
            }
            RouteKind::Draw => {
                st.team_level = (st.team_level + 1).min(20);
                handle_potential_draw(&mut st, cfg, rng, 0, 0, p, vn, rollout_pot_k, rec.as_deref_mut());
            }
            RouteKind::Extra => {
                if !cfg.event_30pct_per_battle {
                    let p_extra = if floor == 3 {
                        let g1_eff = if st.npc3_event_reward { 0 } else { st.true_g1 as i32 };
                        (50 - 30 * (st.f1_had_extra as i32) + 30 * g1_eff) as f64 / 101.0
                    } else {
                        ((30 * (st.k_npc as usize)).min(100) as f64) / 101.0
                    };
                    if rng.gen_f64() < p_extra {
                        st.k_npc = 0;
                        if floor == 1 {
                            st.f1_had_extra = 1;
                        }
                        handle_event(&mut st, cfg, rng, p, vn, rollout_pot_k, rec.as_deref_mut());
                    }
                    if floor == 3 {
                        st.f1_had_extra = 0;
                        st.true_g1 = 0;
                        st.npc3_event_reward = false;
                    }
                }
            }
            RouteKind::Event => {
                handle_event(&mut st, cfg, rng, p, vn, rollout_pot_k, rec.as_deref_mut());
            }
            RouteKind::Shop => {
                handle_shop(&mut st, cfg, rng, param as u8, p, vn, rollout_pot_k, rollout_shop_k, rec.as_deref_mut());
            }
        }
    }
    st.summarize(cfg)
}

pub fn run_full_episode(
    cfg: &SimConfig,
    seed: u64,
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
    rollout_pot_k: usize,
    rollout_shop_k: usize,
) -> EpisodeResult {
    let mut rng = FastRng::seed_from_u64(seed);
    let st = SimState::new(cfg, &mut rng);
    finish_episode_from(st, cfg, &mut rng, p, vn, rollout_pot_k, rollout_shop_k, None)
}

/// Run one episode and collect `(64-dim features, head_idx, terminal_utility, aux3=[nat_ratio, all_open, r9000])`.
pub fn run_collect_episode_v7(
    cfg: &SimConfig,
    seed: u64,
    eps: f64,
    p: &PolicyParams,
    vn: Option<&ValueNetWeights>,
) -> (Vec<[f32; FEAT_DIM_V5]>, Vec<u8>, f32, [f32; 3]) {
    let mut rng = FastRng::seed_from_u64(seed);
    let st = SimState::new(cfg, &mut rng);
    let mut rec = CollectorCtx::new(eps);
    let res = finish_episode_from(st, cfg, &mut rng, p, vn, 0, 0, Some(&mut rec));
    let nat_ratio = (res.native_effective_grabs as f32) / (cfg.max_native_grabs.max(1) as f32);
    let all_open = if res.all_cores_opened { 1.0f32 } else { 0.0f32 };
    let r9000 = if res.final_build_score >= 9000 { 1.0f32 } else { 0.0f32 };
    (rec.feats, rec.heads, res.utility as f32, [nat_ratio, all_open, r9000])
}
