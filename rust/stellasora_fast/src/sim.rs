//! Calibrated D8 StarTower POMDP World Simulator in zero-allocation Rust.
//!
//! 1:1 mechanical parity with `src/stellasora_vita/sim/world_model.py`:
//! - 45-step D8 route
//! - R4 role weights, binomial existing count, rarity clip, ordered-pool partial swap, P/Q/h flags
//! - E6 8-slot shop joint kernel & 4-slot discount kernel
//! - Enhancer +2 pity (30/60/90/100%, 5-charge cap) & Bayesian belief update
//! - Event pool sampling + Event 105 3-draw pity (30/65/100%)
//! - Concerto tier calculation & BuildScore formula

use crate::rng::FastRng;

pub const NUM_ROLES: usize = 3;
pub const CARDS_PER_ROLE: usize = 12; // 0..3 rare, 3..12 common
pub const TOTAL_CARDS: usize = NUM_ROLES * CARDS_PER_ROLE; // 36
pub const NUM_HUD_NOTES: usize = 9;
pub const ENHANCER_TIERS: [i32; 7] = [60, 120, 180, 260, 340, 540, 740];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteKind {
    Battle,
    Core,
    Draw,
    Extra,
    Event,
    Shop,
}

/// Exact 45-instruction D8 full-tech route (CALIBRATION.md §2).
pub const D8_ROUTE: [(RouteKind, u8, i32); 45] = [
    (RouteKind::Battle, 1, 80),
    (RouteKind::Core, 1, 0),
    (RouteKind::Extra, 1, 0),
    (RouteKind::Event, 2, 0),
    (RouteKind::Battle, 3, 80),
    (RouteKind::Draw, 3, 0),
    (RouteKind::Extra, 3, 0),
    (RouteKind::Battle, 4, 320),
    (RouteKind::Draw, 4, 0),
    (RouteKind::Shop, 5, 1),
    (RouteKind::Battle, 6, 700),
    (RouteKind::Core, 6, 0),
    (RouteKind::Draw, 6, 0),
    (RouteKind::Battle, 7, 80),
    (RouteKind::Battle, 8, 320),
    (RouteKind::Core, 8, 0),
    (RouteKind::Draw, 8, 0),
    (RouteKind::Event, 9, 0),
    (RouteKind::Battle, 10, 80),
    (RouteKind::Core, 10, 0),
    (RouteKind::Extra, 10, 0),
    (RouteKind::Battle, 11, 320),
    (RouteKind::Draw, 11, 0),
    (RouteKind::Draw, 11, 0),
    (RouteKind::Shop, 12, 2),
    (RouteKind::Battle, 13, 700),
    (RouteKind::Core, 13, 0),
    (RouteKind::Draw, 13, 0),
    (RouteKind::Battle, 14, 80),
    (RouteKind::Extra, 14, 0),
    (RouteKind::Battle, 15, 320),
    (RouteKind::Core, 15, 0),
    (RouteKind::Draw, 15, 0),
    (RouteKind::Event, 16, 0),
    (RouteKind::Battle, 17, 80),
    (RouteKind::Draw, 17, 0),
    (RouteKind::Extra, 17, 0),
    (RouteKind::Battle, 18, 320),
    (RouteKind::Draw, 18, 0),
    (RouteKind::Draw, 18, 0),
    (RouteKind::Shop, 19, 3),
    (RouteKind::Battle, 20, 700),
    (RouteKind::Draw, 20, 0),
    (RouteKind::Draw, 20, 0),
    (RouteKind::Shop, 20, 4),
];

/// One tier of a concerto goal: list of (hud_note_idx, required_count).
/// `hud_note_idx == 255` denotes an off-element note unobtainable in this tower.
#[derive(Clone, Debug)]
pub struct ConcertoTier {
    pub reqs: Vec<(u8, u16)>,
    pub reachable: bool,
}

#[derive(Clone, Debug)]
pub struct ConcertoSpec {
    pub tiers: Vec<ConcertoTier>,
}

/// Precompiled event outcome atom (mirrors `event_ir.py`).
#[derive(Clone, Debug)]
pub struct EventOutcomeAtom {
    pub prob: f64,
    pub coin_delta: i32,
    pub hp_delta: i32,
    pub random_notes: i32,
    pub specific_notes: Vec<(u8, i32)>,
    /// (rarity: 0=regular, 1=rare, 2=common; scope: 0=party, 1=main, 2=support)
    pub potential_draws: Vec<(u8, u8)>,
}

#[derive(Clone, Debug)]
pub struct EventOptionSpec {
    pub option_id: i32,
    pub min_coins: i32,
    pub outcomes: Vec<EventOutcomeAtom>,
}

#[derive(Clone, Debug)]
pub struct EventSpec {
    pub event_id: i32,
    pub weight: u32,
    pub options: Vec<EventOptionSpec>,
}

/// Immutable scenario specification shared across all Rayon worker threads.
#[derive(Clone, Debug)]
pub struct SimConfig {
    /// Target levels for all 36 cards: role * 12 + idx (0..3 rare, 3..12 common).
    pub targets: [u8; TOTAL_CARDS],
    pub role_n6: [u8; NUM_ROLES],
    pub role_n1: [u8; NUM_ROLES],
    pub max_native_grabs: u16,
    pub concertos: Vec<ConcertoSpec>,
    /// Unique HUD note indices (0..9) appearing in tier-0 of concertos.
    pub needed_note_indices: Vec<u8>,
    pub distinct_concerto_note_count: u8,
    pub events: Vec<EventSpec>,
    pub opening_coins: i32,
    pub initial_notes: usize,
    pub battle_core_note_bias: f64,
    pub normal_note_base: f64,
    pub elite_note_base: f64,
    pub boss_note_base: f64,
    pub event_30pct_per_battle: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ShopGood {
    #[allow(dead_code)]
    pub slot_index: u8,
    /// 0 = drink_main, 1 = drink_random, 2 = note_5, 3 = note_15
    pub kind: u8,
    pub price: i32,
    pub discount_tier: u8,
    pub sold_out: bool,
    pub note_idx: u8, // 0..9 or 255
    pub note_count: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct OfferCard {
    pub card_idx: u8, // 0..36
    pub is_new: bool,
    pub after_lvl: u8,
    pub pool_pos: u8, // index in unowned pool if is_new
}

/// Complete mutable episode state (stack-only, zero heap allocations, fast `Clone`).
#[derive(Clone, Debug)]
pub struct SimState {
    pub levels: [u8; TOTAL_CARDS],
    /// Unowned rare card indices per role (max 3) + length
    pub rare_pool: [[u8; 3]; NUM_ROLES],
    pub rare_len: [u8; NUM_ROLES],
    /// Unowned common card indices per role (max 9) + length
    pub common_pool: [[u8; 9]; NUM_ROLES],
    pub common_len: [u8; NUM_ROLES],
    pub notes: [u16; NUM_HUD_NOTES],
    pub coins: i32,
    pub hp_pct: i32,
    pub special_count: u8,
    pub team_level: u8,

    // Hidden RNG state
    pub true_ge: u8,
    pub true_fe: u8,
    pub true_gc: u8,
    pub true_fc: u8,
    pub true_g1: u8,
    // Public Bayesian belief approximations (fast scalar sufficient stats)
    pub bel_ge: f32,
    pub bel_fe: f32,
    pub bel_p2_prob: f32,
    pub bel_charges_left: f32,
    pub bel_coin_bonus_prob: f32,

    pub flag_p: bool,
    pub flag_q: bool,
    pub miracle_h: u8,
    pub enhancer_free: bool,
    pub enhancer_paid_idx: u8,
    pub restocks_left: u8,
    pub seen_events_mask: u64,
    pub k_npc: u8,
    pub f1_had_extra: u8,
    pub npc3_event_reward: bool,
    pub gamble_105_failed: bool,
    pub event_105_pity: u8,

    pub route_idx: u8,
    pub floor: u8,
    pub shop_ordinal: u8,
    pub decision_steps: u16,
    pub enhancer_uses: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct EpisodeResult {
    pub final_build_score: i32,
    pub native_effective_grabs: i32,
    pub total_raw_grabs: i32,
    pub all_cores_opened: bool,
    pub final_concerto_l: i32,
    pub unopened_lv6: i32,
    pub unopened_lv1: i32,
    pub final_coins: i32,
    pub utility: f64,
}

impl SimState {
    pub fn new(cfg: &SimConfig, rng: &mut FastRng) -> Self {
        let mut st = Self {
            levels: [0; TOTAL_CARDS],
            rare_pool: [[0; 3]; NUM_ROLES],
            rare_len: [3, 3, 3],
            common_pool: [[0; 9]; NUM_ROLES],
            common_len: [9, 9, 9],
            notes: [0; NUM_HUD_NOTES],
            coins: cfg.opening_coins,
            hp_pct: 100,
            special_count: 0,
            team_level: 1,
            true_ge: 0,
            true_fe: 0,
            true_gc: 0,
            true_fc: 0,
            true_g1: 0,
            bel_ge: 0.0,
            bel_fe: 0.0,
            bel_p2_prob: 0.30,
            bel_charges_left: 5.0,
            bel_coin_bonus_prob: 30.0 / 101.0,
            flag_p: false,
            flag_q: false,
            miracle_h: 0,
            enhancer_free: true,
            enhancer_paid_idx: 0,
            restocks_left: 2,
            seen_events_mask: 0,
            k_npc: 0,
            f1_had_extra: 0,
            npc3_event_reward: false,
            gamble_105_failed: false,
            event_105_pity: {
                // Stationary distribution of 3-draw 30%/65%/100% pity chain across runs:
                // pi0 = 0.5141, pi1 = 0.3599, pi2 = 0.1260 (matches sequential WorldSimulator)
                let u = rng.gen_f64();
                if u < 0.5141 { 0 } else if u < 0.8740 { 1 } else { 2 }
            },
            route_idx: 0,
            floor: 1,
            shop_ordinal: 0,
            decision_steps: 0,
            enhancer_uses: 0,
        };

        for r in 0..NUM_ROLES {
            let base = (r * CARDS_PER_ROLE) as u8;
            st.rare_pool[r] = [base, base + 1, base + 2];
            rng.shuffle(&mut st.rare_pool[r]);
            for j in 0..9 {
                st.common_pool[r][j] = base + 3 + (j as u8);
            }
            rng.shuffle(&mut st.common_pool[r]);
        }

        // Initial notes
        for _ in 0..cfg.initial_notes {
            let nid = if !cfg.needed_note_indices.is_empty() && rng.gen_f64() < cfg.battle_core_note_bias {
                cfg.needed_note_indices[rng.gen_range(cfg.needed_note_indices.len())] as usize
            } else {
                rng.gen_range(NUM_HUD_NOTES)
            };
            st.notes[nid] = st.notes[nid].saturating_add(1);
        }
        st
    }

    #[inline]
    pub fn role_owned_count(&self, role: usize) -> usize {
        let base = role * CARDS_PER_ROLE;
        let mut c = 0usize;
        for i in base..base + CARDS_PER_ROLE {
            if self.levels[i] > 0 {
                c += 1;
            }
        }
        c
    }

    #[inline]
    pub fn r4_role_weight(role: usize, owned_count: usize) -> u32 {
        let tau = if role == 0 { 6usize } else { 5usize };
        let mult = if role == 0 { 4u32 } else { 3u32 };
        let d_r = tau.saturating_sub(owned_count).min(4) as i32;
        let w_r = (30 * d_r - 10).clamp(1, 100) as u32;
        mult * w_r
    }

    #[inline]
    pub fn active_concerto_levels(&self, cfg: &SimConfig) -> i32 {
        let mut tot = 0i32;
        for g in &cfg.concertos {
            let mut cur = 0i32;
            for tier in &g.tiers {
                if !tier.reachable {
                    break;
                }
                let ok = tier
                    .reqs
                    .iter()
                    .all(|&(nid, req)| (nid as usize) < NUM_HUD_NOTES && self.notes[nid as usize] >= req);
                if ok {
                    cur += 1;
                } else {
                    break;
                }
            }
            tot += cur;
        }
        tot
    }

    #[inline]
    pub fn build_score(&self, cfg: &SimConfig) -> i32 {
        let reg_lvs: i32 = self.levels.iter().map(|&l| l as i32).sum();
        let tot_notes: i32 = self.notes.iter().map(|&n| n as i32).sum();
        let conc_l = self.active_concerto_levels(cfg);
        (self.special_count as i32) * 180 + reg_lvs * 60 + tot_notes * 15 + conc_l * 120
    }

    #[inline]
    pub fn effective_potential_u(&self, cfg: &SimConfig) -> i32 {
        let mut u = 0i32;
        for i in 0..TOTAL_CARDS {
            let lv = self.levels[i];
            let tgt = cfg.targets[i];
            if lv > 0 && tgt > 0 {
                u += lv.min(tgt) as i32;
            }
        }
        u
    }

    pub fn summarize(&self, cfg: &SimConfig) -> EpisodeResult {
        let final_build_score = self.build_score(cfg);
        let eff_u = self.effective_potential_u(cfg);
        let native_effective_grabs = (self.special_count as i32) + eff_u;
        let total_raw_grabs: i32 = (self.special_count as i32)
            + self.levels.iter().map(|&l| l as i32).sum::<i32>();
        let final_concerto_l = self.active_concerto_levels(cfg);

        let mut unop6 = 0i32;
        let mut unop1 = 0i32;
        for i in 0..TOTAL_CARDS {
            if self.levels[i] == 0 {
                if cfg.targets[i] >= 6 {
                    unop6 += 1;
                } else if cfg.targets[i] == 1 {
                    unop1 += 1;
                }
            }
        }
        let all_cores_opened = unop6 == 0 && unop1 == 0 && self.special_count >= 6;

        // Exact v5 universal_terminal_utility
        let max_nat = (cfg.max_native_grabs as f64).max(1.0);
        let nat_ratio = (native_effective_grabs as f64) / max_nat;
        let u_grab = (nat_ratio - 0.72) * 95.0;
        let u_open = if all_cores_opened {
            9.5
        } else {
            -3.5 * (unop6 as f64) - 2.2 * (unop1 as f64)
        };
        let u_rainbow = if final_build_score >= 9000 {
            4.5 + (((final_build_score - 9000) as f64) / 2000.0).min(1.5)
        } else {
            (((final_build_score - 9000) as f64) / 320.0).max(-6.5)
        };
        let u_conc = 0.25 * (final_concerto_l as f64);
        let mut u_grad = 0.0;
        if final_build_score >= 9000 && all_cores_opened {
            if native_effective_grabs >= (cfg.max_native_grabs as i32) - 3 {
                u_grad += 4.5;
            }
            if native_effective_grabs >= (cfg.max_native_grabs as i32) - 1 {
                u_grad += 4.0;
            }
        }
        let utility = u_grab + u_open + u_rainbow + u_conc + u_grad;

        EpisodeResult {
            final_build_score,
            native_effective_grabs,
            total_raw_grabs,
            all_cores_opened,
            final_concerto_l,
            unopened_lv6: unop6,
            unopened_lv1: unop1,
            final_coins: self.coins,
            utility,
        }
    }

    pub fn add_notes(&mut self, cfg: &SimConfig, rng: &mut FastRng, count_float: f64) {
        let base = count_float.floor() as usize;
        let extra = if rng.gen_f64() < (count_float - (base as f64)) {
            1
        } else {
            0
        };
        let total = base + extra;
        for _ in 0..total {
            let nid = if !cfg.needed_note_indices.is_empty() && rng.gen_f64() < cfg.battle_core_note_bias {
                cfg.needed_note_indices[rng.gen_range(cfg.needed_note_indices.len())] as usize
            } else {
                rng.gen_range(NUM_HUD_NOTES)
            };
            self.notes[nid] = self.notes[nid].saturating_add(1);
        }
    }

    pub fn select_role(&self, rng: &mut FastRng, role_scope: u8) -> usize {
        if role_scope == 1 {
            return 0; // main
        }
        if role_scope == 2 {
            return if rng.gen_range(2) == 0 { 1 } else { 2 }; // support
        }
        let weights = [
            Self::r4_role_weight(0, self.role_owned_count(0)),
            Self::r4_role_weight(1, self.role_owned_count(1)),
            Self::r4_role_weight(2, self.role_owned_count(2)),
        ];
        rng.choose_weighted_u32(&weights)
    }

    /// Exact CALIBRATION §4 3-card potential draw (returns count <= 3 and offers array).
    pub fn draw_potential_page(
        &mut self,
        rng: &mut FastRng,
        rarity: u8,     // 0=regular, 1=rare, 2=common
        role_scope: u8, // 0=party, 1=main, 2=support
        bound_role: Option<usize>,
    ) -> ([OfferCard; 3], usize) {
        let role = bound_role.unwrap_or_else(|| self.select_role(rng, role_scope));
        let tau = if role == 0 { 6usize } else { 5usize };
        let c = self.role_owned_count(role);

        let base = role * CARDS_PER_ROLE;
        let mut owned_r = [0u8; 3];
        let mut owned_r_len = 0usize;
        let mut owned_c = [0u8; 9];
        let mut owned_c_len = 0usize;
        for i in 0..3 {
            let cid = base + i;
            let lv = self.levels[cid];
            if lv >= 1 && lv < 6 {
                owned_r[owned_r_len] = cid as u8;
                owned_r_len += 1;
            }
        }
        for i in 3..12 {
            let cid = base + i;
            let lv = self.levels[cid];
            if lv >= 1 && lv < 6 {
                owned_c[owned_c_len] = cid as u8;
                owned_c_len += 1;
            }
        }
        let u = owned_r_len + owned_c_len;

        let q = if c <= 1 {
            0.0
        } else if c <= 3 {
            0.51
        } else if c < tau {
            0.75
        } else {
            1.0
        };
        let j_val = rng.binomial(3, q);
        let mut o_cnt = j_val.min(u);
        let mut n_cnt = 3 - o_cnt;

        let avail_r = self.rare_len[role] as usize;
        let avail_c = self.common_len[role] as usize;
        if n_cnt > avail_r + avail_c {
            n_cnt = avail_r + avail_c;
            o_cnt = (3 - n_cnt).min(u);
        }

        let p_r = match rarity {
            1 => 1.0,
            2 => 0.0,
            _ => 0.2,
        };

        // Existing cards
        let b_o = rng.binomial(o_cnt, p_r);
        let r_o = o_cnt.min(owned_r_len).min(o_cnt.saturating_sub(owned_c_len).max(b_o));
        let c_o = o_cnt - r_o;
        rng.shuffle(&mut owned_r[..owned_r_len]);
        rng.shuffle(&mut owned_c[..owned_c_len]);

        // New cards with ordered-pool partial swap (CALIBRATION §4.5)
        let b_n = rng.binomial(n_cnt, p_r);
        let r_n = n_cnt.min(avail_r).min(n_cnt.saturating_sub(avail_c).max(b_n));
        let c_n = n_cnt - r_n;

        if r_n > 0 && r_n < avail_r {
            for idx in 0..r_n {
                let v = rng.gen_inclusive(idx, avail_r - 1);
                self.rare_pool[role].swap(idx, v);
            }
        }
        if c_n > 0 && c_n < avail_c {
            for idx in 0..c_n {
                let v = rng.gen_inclusive(idx, avail_c - 1);
                self.common_pool[role].swap(idx, v);
            }
        }

        let mut offers = [OfferCard {
            card_idx: 0,
            is_new: false,
            after_lvl: 0,
            pool_pos: 0,
        }; 3];
        let mut out_len = 0usize;

        // Assign display levels for new cards: rare first, then common
        let mut assign_new = |st: &mut Self, rng: &mut FastRng, cid: u8, pos: usize| {
            let lvl = if !st.flag_p && rng.gen_f64() < 0.49 {
                st.flag_p = true;
                1u8
            } else if st.miracle_h >= 10 {
                st.flag_p = false;
                st.flag_q = false;
                2u8
            } else if st.flag_q {
                st.flag_p = false;
                st.flag_q = false;
                3u8
            } else {
                let l = if rng.gen_f64() < (1.0 / 3.0) { 2u8 } else { 3u8 };
                st.flag_p = false;
                st.flag_q = l == 2;
                l
            };
            offers[out_len] = OfferCard {
                card_idx: cid,
                is_new: true,
                after_lvl: lvl,
                pool_pos: pos as u8,
            };
            out_len += 1;
        };

        for idx in 0..r_n {
            let cid = self.rare_pool[role][idx];
            assign_new(self, rng, cid, idx);
        }
        for idx in 0..c_n {
            let cid = self.common_pool[role][idx];
            assign_new(self, rng, cid, idx);
        }
        for idx in 0..r_o {
            let cid = owned_r[idx];
            offers[out_len] = OfferCard {
                card_idx: cid,
                is_new: false,
                after_lvl: (self.levels[cid as usize] + 1).min(6),
                pool_pos: 255,
            };
            out_len += 1;
        }
        for idx in 0..c_o {
            let cid = owned_c[idx];
            offers[out_len] = OfferCard {
                card_idx: cid,
                is_new: false,
                after_lvl: (self.levels[cid as usize] + 1).min(6),
                pool_pos: 255,
            };
            out_len += 1;
        }

        (offers, out_len)
    }

    #[inline]
    pub fn apply_offer_pick(&mut self, offer: OfferCard) {
        let cid = offer.card_idx as usize;
        if offer.is_new {
            let role = cid / CARDS_PER_ROLE;
            let is_rare = (cid % CARDS_PER_ROLE) < 3;
            let pos = offer.pool_pos as usize;
            if is_rare {
                let last = (self.rare_len[role] as usize).saturating_sub(1);
                self.rare_pool[role][pos] = self.rare_pool[role][last];
                self.rare_len[role] = last as u8;
            } else {
                let last = (self.common_len[role] as usize).saturating_sub(1);
                self.common_pool[role][pos] = self.common_pool[role][last];
                self.common_len[role] = last as u8;
            }
            self.levels[cid] = offer.after_lvl;
            if offer.after_lvl >= 3 {
                self.miracle_h = (self.miracle_h + 1).min(10);
                if self.miracle_h >= 10 {
                    self.flag_q = false;
                }
            }
        } else {
            self.levels[cid] = offer.after_lvl;
        }
    }

    /// Exact CALIBRATION §7 8-slot shop shelf generator.
    pub fn generate_shop_shelf(
        &self,
        cfg: &SimConfig,
        rng: &mut FastRng,
        shop_ordinal: u8,
        is_restock: bool,
    ) -> [ShopGood; 8] {
        let b = if shop_ordinal == 1 { 1usize } else { 0usize };
        let mut tens = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        rng.shuffle(&mut tens);
        let y_val = if tens[0] < 6 { 1usize } else { 0usize };
        let b_pack = if tens[1] < 8 { 1usize } else { 0usize };
        let x_val = rng.binomial(4, 0.65 - 0.05 * (y_val as f64)).min(2);
        let g_drinks = 2 - b + x_val;
        let m_drinks = b + y_val;
        let small_packs = 6usize.saturating_sub(x_val + y_val + b_pack);

        let pick_note = |rng: &mut FastRng| -> u8 {
            if !cfg.needed_note_indices.is_empty() && rng.gen_f64() < 0.72 {
                cfg.needed_note_indices[rng.gen_range(cfg.needed_note_indices.len())]
            } else {
                rng.gen_range(NUM_HUD_NOTES) as u8
            }
        };

        let mut raw = [(0u8, 0i32, 255u8, 0u16); 8];
        let mut n = 0usize;
        for _ in 0..m_drinks {
            if n < 8 {
                raw[n] = (0, 200, 255, 0);
                n += 1;
            }
        }
        for _ in 0..g_drinks {
            if n < 8 {
                raw[n] = (1, 200, 255, 0);
                n += 1;
            }
        }
        if b_pack > 0 && n < 8 {
            raw[n] = (3, 400, pick_note(rng), 15);
            n += 1;
        }
        for _ in 0..small_packs {
            if n < 8 {
                raw[n] = (2, 90, pick_note(rng), 5);
                n += 1;
            }
        }
        while n < 8 {
            raw[n] = (2, 90, pick_note(rng), 5);
            n += 1;
        }
        rng.shuffle(&mut raw);

        // 4/8 discount slots; D in {0,1,2} are 50% off
        let p_d = if !is_restock && (shop_ordinal == 2 || shop_ordinal == 3) {
            0.75
        } else {
            0.70
        };
        let d_50 = rng.binomial(3, p_d).min(2);
        let mut slots = [0usize, 1, 2, 3, 4, 5, 6, 7];
        rng.shuffle(&mut slots);
        let mut tiers = [10u8; 8];
        for i in 0..d_50 {
            tiers[slots[i]] = 5;
        }
        for i in d_50..4 {
            tiers[slots[i]] = 8;
        }

        let mut goods = [ShopGood {
            slot_index: 0,
            kind: 2,
            price: 90,
            discount_tier: 10,
            sold_out: false,
            note_idx: 0,
            note_count: 5,
        }; 8];
        for idx in 0..8 {
            let (kind, base_p, nidx, ncnt) = raw[idx];
            let tier = tiers[idx];
            let price = match tier {
                5 => base_p / 2,
                8 => ((base_p as f64) * 0.8).round() as i32,
                _ => base_p,
            };
            goods[idx] = ShopGood {
                slot_index: idx as u8,
                kind,
                price,
                discount_tier: tier,
                sold_out: false,
                note_idx: nidx,
                note_count: ncnt,
            };
        }
        goods
    }

    /// Roll enhancer +2 pity and update scalar belief approximation.
    #[inline]
    pub fn roll_enhancer_delta(&mut self, rng: &mut FastRng, all_lv5: bool) -> u8 {
        let p2 = if self.true_ge >= 5 {
            0.0
        } else {
            (((self.true_fe as usize) + 1) * 3).min(10) as f64 / 10.0
        };
        let delta = if rng.gen_f64() < p2 {
            if self.true_ge + 1 >= 5 {
                self.true_ge = 5;
                self.true_fe = 0;
            } else {
                self.true_ge += 1;
                self.true_fe = 0;
            }
            2u8
        } else {
            if self.true_ge >= 5 {
                self.true_fe = 0;
            } else {
                self.true_fe = (self.true_fe + 1).min(3);
            }
            1u8
        };

        // Update public belief
        if !all_lv5 {
            if delta == 2 {
                self.bel_ge = (self.bel_ge + 1.0).min(5.0);
                self.bel_fe = 0.0;
            } else {
                self.bel_fe = (self.bel_fe + 1.0).min(3.0);
            }
        } else {
            let p_obs = self.bel_p2_prob;
            self.bel_ge = (self.bel_ge + p_obs).min(5.0);
            self.bel_fe = (1.0 - p_obs) * (self.bel_fe + 1.0).min(3.0);
        }
        self.bel_charges_left = (5.0 - self.bel_ge).max(0.0);
        self.bel_p2_prob = if self.bel_ge >= 4.99 {
            0.0
        } else {
            (((self.bel_fe + 1.0) * 3.0).min(10.0)) / 10.0
        };
        delta
    }
}
