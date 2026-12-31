"""Phase B Flagship: POMDP Afterstate Value Network Policy (NumPy fast inference + Awei prior).

Uses ONLY public ``CanonicalRunState`` features (including exact ``EnhanceBelief`` and
``CoinBelief`` posterior summaries, per-role R4 weights, unopened Lv.6/Lv.1 counts,
enhancer pool composition, and concerto note deficits — zero hidden RNG truth).

Weights are trained on RTX 3060 (PyTorch CUDA) via ``stellasora_vita.sim.train_valuenet``
and exported to ``data/models/awei_valuenet_v1.npz`` for sub-0.1ms pure-NumPy inference
in both offline CRN benchmarks and live MaaFw v6 runs.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionScoreBreakdown,
    ActionType,
    CanonicalRunState,
    DecisionContext,
    DecisionKind,
    DomainAction,
    EarlyExitConfig,
    ObjectiveConfig,
    Observed,
    PolicyDecision,
    PotentialCardView,
    ShopGoodView,
)
from stellasora_vita.policy.awei_formula import AweiFormulaPolicy, compute_role_progress

FEATURE_DIM: int = 44
FEATURE_DIM_V4: int = 56
FEATURE_DIM_V5: int = 64


def default_valuenet_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "models" / "awei_valuenet_v1.npz"


def encode_public_state_v4(state: CanonicalRunState) -> np.ndarray:
    """Encode public ``CanonicalRunState`` into a 56-dim scale-invariant universal float32 vector.

    Eliminates all Wind-specific normalization constants (e.g. /5.0, /24.0, /75.0) by using
    target-relative ratios in [0, 1] plus 12 explicit team-topology & sealing-pressure features
    (indices 44..55) for zero-shot multi-team generalization.
    """
    x = np.zeros(FEATURE_DIM_V4, dtype=np.float32)
    coins = float(state.coins.value_or(400))
    floor = float(state.floor)
    h_val = float(state.miracle_h.value_or(0))
    e_p2 = float(state.enhance_belief.expected_plus2_prob())
    e_chg = float(state.enhance_belief.expected_charges_left())
    c_bon = float(state.coin_belief.expected_bonus_prob())
    restocks = float(state.shop_restocks_left.value_or(0))

    # Global progress & beliefs [0..12]
    x[0] = floor / 20.0
    x[1] = float(state.route_node) / 46.0
    x[2] = float(state.shop_ordinal) / 4.0
    x[3] = min(2.5, coins / 1200.0)
    x[4] = np.log1p(max(0.0, coins)) / 8.5
    x[5] = float(state.special_count) / 6.0
    x[6] = h_val / 10.0
    x[7] = max(0.0, 10.0 - h_val) / 10.0
    x[8] = e_p2
    x[9] = e_chg / 5.0
    x[10] = c_bon
    x[11] = restocks / 2.0
    x[12] = 1.0 if state.enhancer_free_available else (float(state.enhancer_paid_index) / 6.0)

    # Per-role R4 & scale-invariant completion ratios [13..33] (3 roles x 7 = 21)
    roles = compute_role_progress(state)
    targets = state.role_preset_targets
    w_sum = float(max(1, sum(r.r4_weight for r in roles)))
    init_n6: list[int] = []
    init_n1: list[int] = []
    for idx, rp in enumerate(roles):
        n6_i, n1_i = targets[idx] if idx < len(targets) else (4, 0)
        init_n6.append(int(n6_i))
        init_n1.append(int(n1_i))
        base = 13 + idx * 7
        cards_r = [
            c for c in state.potentials.values()
            if (not c.is_special) and c.role_slot == rp.role_slot and c.current_level >= 1
        ]
        elig_core = sum(1 for c in cards_r if c.target_level >= 6 and c.current_level < 6)
        elig_noncore = sum(1 for c in cards_r if c.target_level < 6 and c.current_level < 6)
        lv5_core = sum(1 for c in cards_r if c.target_level >= 6 and c.current_level == 5)

        x[base + 0] = float(rp.owned_count) / float(rp.tau)
        x[base + 1] = 1.0 if rp.owned_count >= rp.tau else 0.0
        x[base + 2] = float(rp.r4_weight) / w_sum
        x[base + 3] = float(rp.unopened_lv6) / float(max(1, n6_i)) if n6_i > 0 else 0.0
        x[base + 4] = float(rp.unopened_lv1) / float(max(1, n1_i)) if n1_i > 0 else 0.0
        x[base + 5] = float(rp.rem_lv6_gap) / float(max(1, 6 * n6_i)) if n6_i > 0 else 0.0
        x[base + 6] = float(elig_core - elig_noncore + 0.5 * lv5_core) / 5.0

    # Aggregate enhancer pool & scale-invariant score / concerto features [34..43]
    all_reg = [c for c in state.potentials.values() if not c.is_special and c.current_level >= 1]
    enh_elig_total = sum(1 for c in all_reg if c.current_level < 6)
    enh_want_total = sum(1 for c in all_reg if c.current_level < c.target_level)
    lv4_cores = sum(1 for c in all_reg if c.target_level >= 6 and c.current_level == 4)
    lv5_cores = sum(1 for c in all_reg if c.target_level >= 6 and c.current_level == 5)

    eff_u = float(state.effective_potential_u())
    b_score = float(state.build_score())
    conc_l = float(state.active_concerto_levels())
    tot_notes = float(sum(obs.value_or(0) for obs in state.notes.values()))

    base_notes = {nid: obs.value_or(0) for nid, obs in state.notes.items()}
    next_deficits: list[int] = []
    for g in state.concerto_goals:
        cur_l = GameCatalog.recompute_concerto_level(g, base_notes)
        if cur_l < len(g.thresholds_by_level):
            req = g.thresholds_by_level[cur_l]
            d = sum(max(0, r - base_notes.get(nid, 0)) for nid, r in req.items())
            next_deficits.append(d)

    max_reg_u = max(1, sum(6 * init_n6[i] + init_n1[i] for i in range(3)))
    init_mand_cnt = max(1, sum(init_n6[i] + init_n1[i] for i in range(3)))

    x[34] = min(1.2, eff_u / float(max_reg_u))
    x[35] = float(sum(r.unopened_total for r in roles)) / float(init_mand_cnt)
    x[36] = float(enh_want_total) / float(max(1, enh_elig_total))
    x[37] = float(enh_elig_total) / 16.0
    x[38] = float(lv4_cores) / 6.0
    x[39] = float(lv5_cores) / 6.0
    x[40] = b_score / 10000.0
    x[41] = max(-1.0, min(1.0, (b_score - 9000.0) / 1500.0))
    x[42] = conc_l / 18.0
    x[43] = (min(next_deficits) / 30.0) if next_deficits else (tot_notes / 220.0)

    # Explicit team-topology & sealing-pressure features [44..55]
    over_cap = False
    seal_steps_rem = 0
    for idx, rp in enumerate(roles):
        tb = 44 + idx * 3
        x[tb + 0] = float(init_n6[idx]) / 8.0
        x[tb + 1] = float(init_n1[idx]) / 3.0
        x[tb + 2] = max(-0.5, min(1.0, float(rp.tau - rp.owned_count) / float(rp.tau)))
        if (init_n6[idx] + init_n1[idx]) > rp.tau:
            over_cap = True
        if rp.unopened_total == 0 and rp.owned_count < rp.tau:
            seal_steps_rem += rp.tau - rp.owned_count

    x[53] = float(6 + max_reg_u) / 85.0
    x[54] = 1.0 if over_cap else 0.0
    x[55] = min(1.5, float(seal_steps_rem) / 10.0)
    return x


def encode_public_state_v5(state: CanonicalRunState) -> np.ndarray:
    """Encode public ``CanonicalRunState`` into a 64-dim v5-universal float32 vector.

    Extends v4 (56-dim) with 8 R4-topology & dispersed-concerto features [56..63]:
      [56..58]: per-role unmaxed held card count u_r / 6.0 (1 <= lv < 6)
      [59..61]: per-role 3-slot padding unlock state when unopened mandatory cards remain:
                1.0 if u_r <= 2 (unlocked), 0.5 if u_r == 3 (1 Lv.6 finish away), else 0.0
      [62]:     distinct concerto note diversity / 8.0 (3-note focused vs 6-note dispersed load)
      [63]:     near-threshold concerto tiers (tot_def <= 15) / 6.0
    """
    x4 = encode_public_state_v4(state)
    x = np.zeros(FEATURE_DIM_V5, dtype=np.float32)
    x[:FEATURE_DIM_V4] = x4

    roles = compute_role_progress(state)
    all_reg = [c for c in state.potentials.values() if not c.is_special]
    for idx, rp in enumerate(roles):
        u_r = sum(1 for c in all_reg if c.role_slot == idx and 1 <= c.current_level < 6)
        x[56 + idx] = float(u_r) / 6.0
        if rp.unopened_total > 0:
            x[59 + idx] = 1.0 if u_r <= 2 else (0.5 if u_r == 3 else 0.0)
        else:
            x[59 + idx] = 0.0

    base_notes = {nid: obs.value_or(0) for nid, obs in state.notes.items()}
    distinct_nids: set[int] = set()
    near_tiers = 0
    for g in state.concerto_goals:
        for req in g.thresholds_by_level:
            distinct_nids.update(req.keys())
        cur_l = GameCatalog.recompute_concerto_level(g, base_notes)
        if cur_l < len(g.thresholds_by_level):
            req = g.thresholds_by_level[cur_l]
            d = sum(max(0, r - base_notes.get(nid, 0)) for nid, r in req.items())
            if d <= 15:
                near_tiers += 1
    x[62] = min(1.5, float(len(distinct_nids)) / 8.0)
    x[63] = min(1.5, float(near_tiers) / 6.0)
    return x


def encode_public_state_for_dim(state: CanonicalRunState, dim: int) -> np.ndarray:
    """Dispatch between 64-dim v5, 56-dim v4-universal, and legacy 44-dim v3 feature encoders."""
    if dim == FEATURE_DIM_V5:
        return encode_public_state_v5(state)
    if dim == FEATURE_DIM_V4:
        return encode_public_state_v4(state)
    if dim == FEATURE_DIM:
        return encode_public_state(state)
    raise ValueError(f"Unsupported ValueNet input_dim={dim}; expected {FEATURE_DIM}, {FEATURE_DIM_V4}, or {FEATURE_DIM_V5}")


def encode_public_state(state: CanonicalRunState) -> np.ndarray:
    """Encode public ``CanonicalRunState`` into a 44-dim float32 feature vector (zero hidden state)."""
    x = np.zeros(FEATURE_DIM, dtype=np.float32)
    coins = float(state.coins.value_or(400))
    floor = float(state.floor)
    h_val = float(state.miracle_h.value_or(0))
    e_p2 = float(state.enhance_belief.expected_plus2_prob())
    e_chg = float(state.enhance_belief.expected_charges_left())
    c_bon = float(state.coin_belief.expected_bonus_prob())
    restocks = float(state.shop_restocks_left.value_or(0))

    # Global progress & beliefs [0..12]
    x[0] = floor / 20.0
    x[1] = float(state.route_node) / 46.0
    x[2] = float(state.shop_ordinal) / 4.0
    x[3] = min(2.5, coins / 1200.0)
    x[4] = np.log1p(max(0.0, coins)) / 8.5
    x[5] = float(state.special_count) / 6.0
    x[6] = h_val / 10.0
    x[7] = max(0.0, 10.0 - h_val) / 10.0
    x[8] = e_p2
    x[9] = e_chg / 5.0
    x[10] = c_bon
    x[11] = restocks / 2.0
    x[12] = 1.0 if state.enhancer_free_available else (float(state.enhancer_paid_index) / 6.0)

    # Per-role R4 & target completion features [13..33] (3 roles x 7 features = 21)
    roles = compute_role_progress(state)
    w_sum = float(max(1, sum(r.r4_weight for r in roles)))
    for idx, rp in enumerate(roles):
        base = 13 + idx * 7
        cards_r = [
            c for c in state.potentials.values()
            if (not c.is_special) and c.role_slot == rp.role_slot and c.current_level >= 1
        ]
        elig_core = sum(1 for c in cards_r if c.target_level >= 6 and c.current_level < 6)
        elig_noncore = sum(1 for c in cards_r if c.target_level < 6 and c.current_level < 6)
        lv5_core = sum(1 for c in cards_r if c.target_level >= 6 and c.current_level == 5)

        x[base + 0] = float(rp.owned_count) / float(rp.tau)
        x[base + 1] = 1.0 if rp.owned_count >= rp.tau else 0.0
        x[base + 2] = float(rp.r4_weight) / w_sum
        x[base + 3] = float(rp.unopened_lv6) / 5.0
        x[base + 4] = float(rp.unopened_lv1) / 2.0
        x[base + 5] = float(rp.rem_lv6_gap) / 24.0
        x[base + 6] = float(elig_core - elig_noncore + 0.5 * lv5_core) / 5.0

    # Aggregate enhancer pool & build score / concerto features [34..43]
    all_reg = [c for c in state.potentials.values() if not c.is_special and c.current_level >= 1]
    enh_elig_total = sum(1 for c in all_reg if c.current_level < 6)
    enh_want_total = sum(1 for c in all_reg if c.current_level < c.target_level)
    lv4_cores = sum(1 for c in all_reg if c.target_level >= 6 and c.current_level == 4)
    lv5_cores = sum(1 for c in all_reg if c.target_level >= 6 and c.current_level == 5)

    eff_u = float(state.effective_potential_u())
    b_score = float(state.build_score())
    conc_l = float(state.active_concerto_levels())
    tot_notes = float(sum(obs.value_or(0) for obs in state.notes.values()))

    # Minimum deficit to next concerto tier across 6 concertos
    base_notes = {nid: obs.value_or(0) for nid, obs in state.notes.items()}
    next_deficits: list[int] = []
    for g in state.concerto_goals:
        cur_l = GameCatalog.recompute_concerto_level(g, base_notes)
        if cur_l < len(g.thresholds_by_level):
            req = g.thresholds_by_level[cur_l]
            d = sum(max(0, r - base_notes.get(nid, 0)) for nid, r in req.items())
            next_deficits.append(d)

    x[34] = eff_u / 75.0
    x[35] = float(sum(r.unopened_total for r in roles)) / 15.0
    x[36] = float(enh_want_total) / float(max(1, enh_elig_total))
    x[37] = float(enh_elig_total) / 16.0
    x[38] = float(lv4_cores) / 6.0
    x[39] = float(lv5_cores) / 6.0
    x[40] = b_score / 10000.0
    x[41] = max(-1.0, min(1.0, (b_score - 9000.0) / 1500.0))
    x[42] = conc_l / 18.0
    x[43] = (min(next_deficits) / 30.0) if next_deficits else (tot_notes / 220.0)
    return x


def simulate_pick_afterstate(state: CanonicalRunState, card: PotentialCardView) -> CanonicalRunState:
    """Deterministic post-decision afterstate after picking ``card`` on POTENTIAL_PICK or ENHANCER_PICK."""
    new_pots = dict(state.potentials)
    key = card.raw_name or f"slot_{card.role_slot}_{card.slot_index}"
    updated = replace(card, current_level=card.after_level)
    new_pots[key] = updated
    new_special = state.special_count + (1 if (card.is_special and card.current_level == 0) else 0)
    h_now = state.miracle_h.value_or(0)
    if (not card.is_special) and card.current_level == 0 and card.after_level >= 3:
        h_now = min(10, h_now + 1)
    return replace(
        state,
        potentials=new_pots,
        special_count=min(6, new_special),
        miracle_h=Observed.carried(h_now),
    )


def simulate_note_buy_afterstate(state: CanonicalRunState, good: ShopGoodView) -> CanonicalRunState:
    """Deterministic post-decision afterstate after buying a note pack ``good``."""
    coins_after = max(0, state.coins.value_or(0) - good.price)
    new_notes = dict(state.notes)
    if good.note_id is not None:
        cur = new_notes.get(good.note_id).value_or(0) if good.note_id in new_notes else 0
        new_notes[good.note_id] = Observed.read(cur + good.note_count)
    raw_map = {nid: obs.value_or(0) for nid, obs in new_notes.items()}
    new_goals = tuple(
        replace(g, current_level=GameCatalog.recompute_concerto_level(g, raw_map))
        for g in state.concerto_goals
    )
    return replace(
        state,
        coins=Observed.read(coins_after),
        notes=new_notes,
        concerto_goals=new_goals,
    )


class NumpyValueMLP:
    """3-layer SiLU MLP with 2 heads: [V_afterstate(s), V_predraw_party(s), V_predraw_main(s)]."""

    def __init__(self, weights_path: Path | str | None = None) -> None:
        path = Path(weights_path) if weights_path is not None else default_valuenet_path()
        with np.load(path) as data:
            self.w1 = data["w1"].astype(np.float32)
            self.b1 = data["b1"].astype(np.float32)
            self.w2 = data["w2"].astype(np.float32)
            self.b2 = data["b2"].astype(np.float32)
            self.w3 = data["w3"].astype(np.float32)
            self.b3 = data["b3"].astype(np.float32)
            self.x_mean = data["x_mean"].astype(np.float32)
            self.x_std = np.maximum(data["x_std"].astype(np.float32), 1e-5)
            self.y_mean = data["y_mean"].astype(np.float32)
            self.y_std = data["y_std"].astype(np.float32)
            self.w_aux = data["w_aux"].astype(np.float32) if "w_aux" in data else None
            self.b_aux = data["b_aux"].astype(np.float32) if "b_aux" in data else None
            self.best_alpha = float(data["best_alpha"].reshape(-1)[0]) if "best_alpha" in data else 0.45
        self.input_dim = int(self.w1.shape[1])

    @property
    def has_aux(self) -> bool:
        return self.w_aux is not None and self.b_aux is not None

    @staticmethod
    def _silu(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -20.0, 20.0)
        return z / (1.0 + np.exp(-z_clip))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0)))

    def predict_batch_with_aux(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Predict ([N, 3] main values, optional [N, 3] aux=[E_nat_ratio, P_all_open, P_r9000])."""
        xn = (x_batch - self.x_mean) / self.x_std
        h1 = self._silu(xn @ self.w1.T + self.b1)
        h2 = self._silu(h1 @ self.w2.T + self.b2)
        out = (h2 @ self.w3.T + self.b3) * self.y_std + self.y_mean
        if self.w_aux is not None and self.b_aux is not None:
            raw_a = h2 @ self.w_aux.T + self.b_aux
            if not np.all(np.isfinite(raw_a)):
                return out, None
            aux = np.empty_like(raw_a)
            aux[:, 0] = np.clip(raw_a[:, 0], 0.0, 1.2)
            aux[:, 1] = self._sigmoid(raw_a[:, 1])
            aux[:, 2] = self._sigmoid(raw_a[:, 2])
            return out, aux
        return out, None

    def predict_batch(self, x_batch: np.ndarray) -> np.ndarray:
        """Predict [N, 3] values: (V_state, V_predraw_party, V_predraw_main)."""
        return self.predict_batch_with_aux(x_batch)[0]

    def predict_one(self, state: CanonicalRunState) -> tuple[float, float, float]:
        feat = encode_public_state_for_dim(state, self.input_dim)[None, :]
        out = self.predict_batch(feat)[0]
        return float(out[0]), float(out[1]), float(out[2])


class ValueNetPolicy:
    """POMDP Afterstate Value Network Policy combining RTX 3060 learned V_theta(s') with Awei rules."""

    def __init__(
        self,
        weights_path: Path | str | None = None,
        *,
        blend_alpha: float | None = None,
        enable_877_block: bool = True,
        god_roll_abort: bool = False,
        early_exit: EarlyExitConfig | None = None,
        objective: ObjectiveConfig | None = None,
        policy_id: str | None = None,
    ) -> None:
        self.base = AweiFormulaPolicy(
            enable_877_block=enable_877_block,
            god_roll_abort=god_roll_abort,
            early_exit=early_exit,
            objective=objective,
        )
        self.net = NumpyValueMLP(weights_path)
        self.blend_alpha = float(self.net.best_alpha if blend_alpha is None else blend_alpha)
        self.policy_id = policy_id or (
            "valuenet_awei_abort" if self.base.early_exit.enabled else "valuenet_awei_v1"
        )

    def decide(self, ctx: DecisionContext) -> PolicyDecision:
        base_dec = self.base.decide(ctx)
        if base_dec.chosen.type == ActionType.GIVE_UP_RUN or ctx.kind == DecisionKind.SETTLEMENT:
            return PolicyDecision(base_dec.chosen, base_dec.ranked, self.policy_id)

        if ctx.kind in (DecisionKind.POTENTIAL_PICK, DecisionKind.ENHANCER_PICK):
            return self._decide_card_with_valuenet(ctx, base_dec)
        # v6.0 (A2_Safe): mid-game shop drinks use 1-step ValueNet-Leaf Bellman (V_1/V_2 - V_0),
        # protecting 100c 5-off drinks when cores are unopened and keeping note packs on v4.0 Pareto rules.
        if ctx.kind == DecisionKind.SHOP_SHELF and not ctx.is_terminal_shop:
            return self._decide_shelf_with_valuenet(ctx, base_dec)
        return PolicyDecision(base_dec.chosen, base_dec.ranked, self.policy_id)

    def _decide_card_with_valuenet(
        self,
        ctx: DecisionContext,
        base_dec: PolicyDecision,
    ) -> PolicyDecision:
        cards: tuple[PotentialCardView, ...] = ctx.menu
        if not cards or any(c.is_special for c in cards):
            return PolicyDecision(base_dec.chosen, base_dec.ranked, self.policy_id)

        st = ctx.state
        base_feat = encode_public_state_for_dim(st, self.net.input_dim)[None, :]
        base_pred, base_aux = self.net.predict_batch_with_aux(base_feat)
        v_base_state = float(base_pred[0, 0])

        # Batch-evaluate all deterministic card afterstates + optional reroll state in 1 matrix multiply!
        after_states = [simulate_pick_afterstate(st, c) for c in cards]
        has_reroll = (
            ctx.kind == DecisionKind.POTENTIAL_PICK
            and DomainAction(ActionType.REROLL_POTENTIAL) in ctx.legal_actions
            and st.coins.value_or(0) >= ctx.reroll_cost
        )
        if has_reroll:
            rr_state = replace(st, coins=Observed.read(st.coins.value_or(0) - ctx.reroll_cost))
            after_states.append(rr_state)

        feats = np.stack([encode_public_state_for_dim(s, self.net.input_dim) for s in after_states], axis=0)
        preds, aux_preds = self.net.predict_batch_with_aux(feats)

        # v8.0 Multi-Task Auxiliary Dynamic Conditioning (96k-ep Rust CRN verified: +84 Score / +8.3% R9000 on unseen holdouts):
        # Always reward AllOpen delta; in Rainbow bubble (0.15 < P_r9 < 0.85) protect Rainbow; when safe (>=0.85) push Native% graduation.
        use_aux = (base_aux is not None) and (aux_preds is not None) and (ctx.kind == DecisionKind.POTENTIAL_PICK)
        if use_aux:
            nat0 = float(base_aux[0, 0])
            open0 = float(base_aux[0, 1])
            r90 = float(base_aux[0, 2])
        else:
            nat0 = open0 = r90 = 0.0

        base_by_action = {b.action: b for b in base_dec.ranked}
        alpha = self.blend_alpha
        rescored: list[ActionScoreBreakdown] = []

        for idx, c in enumerate(cards):
            act = DomainAction(
                ActionType.PICK_POTENTIAL if ctx.kind == DecisionKind.POTENTIAL_PICK else ActionType.PICK_ENHANCE,
                c.slot_index,
            )
            b_item = base_by_action.get(act)
            b_ev = b_item.total_ev if b_item is not None else float(c.effective_gain)
            dv_net = float(preds[idx, 0]) - v_base_state
            if use_aux and aux_preds is not None:
                d_nat = float(aux_preds[idx, 0]) - nat0
                d_open = float(aux_preds[idx, 1]) - open0
                d_r9 = float(aux_preds[idx, 2]) - r90
                dv_aux = 3.0 * d_open
                if 0.15 < r90 < 0.85:
                    dv_aux += 6.0 * d_r9
                elif r90 >= 0.85:
                    dv_aux += 0.30 * (d_nat * 100.0)
                dv_net += dv_aux
            comb_ev = (1.0 - alpha) * b_ev + alpha * dv_net
            rescored.append(
                ActionScoreBreakdown(
                    action=act,
                    total_ev=comb_ev,
                    delta_effective_u=float(c.effective_gain),
                    delta_build_score=float(max(0, c.after_level - c.current_level) * 60),
                    future_ev=dv_net,
                    reason=f"{b_item.reason if b_item else c.raw_name} | ΔV_net={dv_net:+.2f}",
                )
            )

        if has_reroll:
            rr_act = DomainAction(ActionType.REROLL_POTENTIAL)
            # Predraw head [1] predicts expected post-draw value from rr_state!
            dv_rr = float(preds[-1, 1]) - v_base_state
            b_rr = base_by_action.get(rr_act)
            if b_rr is not None:
                comb_rr = (1.0 - alpha) * b_rr.total_ev + alpha * dv_rr
                rescored.append(
                    ActionScoreBreakdown(
                        action=rr_act,
                        total_ev=comb_rr,
                        future_ev=dv_rr,
                        coin_delta=-ctx.reroll_cost,
                        reason=f"{b_rr.reason} | ΔV_net={dv_rr:+.2f}",
                    )
                )
            elif max(float(c.effective_gain) for c in cards) <= 0.0 and dv_rr > max(x.future_ev for x in rescored) + 0.15:
                # ValueNet rescue reroll when screen has 0 direct gain and ValueNet sees higher predraw value
                comb_rr = alpha * dv_rr
                rescored.append(
                    ActionScoreBreakdown(
                        action=rr_act,
                        total_ev=comb_rr,
                        future_ev=dv_rr,
                        coin_delta=-ctx.reroll_cost,
                        reason=f"ValueNet识别刷新正收益 | ΔV_net={dv_rr:+.2f}",
                    )
                )

        rescored.sort(key=lambda x: x.total_ev, reverse=True)
        # Preserve v1.2-early-reroll rule on 1-10F when coins>=240 & unopened Lv.6 & best pick is 0->1 or +1 upgrade (to <=4)
        if (
            rescored
            and rescored[0].action.type == ActionType.PICK_POTENTIAL
            and DomainAction(ActionType.REROLL_POTENTIAL) in ctx.legal_actions
            and st.floor <= 12
            and ctx.reroll_count < 2
            and st.coins.value_or(0) >= 240
            and st.miracle_h.value_or(0) < 10
        ):
            from stellasora_vita.policy.awei_formula import compute_role_progress

            if sum(r.unopened_lv6 for r in compute_role_progress(st)) > 0:
                c0 = cards[rescored[0].action.slot_index or 0]
                span0 = c0.after_level - c0.current_level
                if (
                    (c0.current_level == 0 and c0.after_level == 1 and c0.target_level >= 6)
                    or (c0.current_level >= 1 and span0 == 1 and c0.after_level <= 4 and c0.effective_gain > 0)
                ):
                    rr_act = DomainAction(ActionType.REROLL_POTENTIAL)
                    return PolicyDecision(
                        chosen=rr_act,
                        ranked=(ActionScoreBreakdown(rr_act, rescored[0].total_ev + 0.35, coin_delta=-ctx.reroll_cost, reason="v1.2前期40币追0->2/0->3核"), *rescored),
                        policy_id=self.policy_id,
                    )
        return PolicyDecision(chosen=rescored[0].action, ranked=tuple(rescored), policy_id=self.policy_id)

    def _decide_shelf_with_valuenet(
        self,
        ctx: DecisionContext,
        base_dec: PolicyDecision,
    ) -> PolicyDecision:
        goods: tuple[ShopGoodView, ...] = ctx.menu
        st = ctx.state
        coins = st.coins.value_or(0)
        v_now, _, _ = self.net.predict_one(st)
        is_universal = self.net.input_dim in (FEATURE_DIM_V4, FEATURE_DIM_V5)
        alpha = self.blend_alpha if is_universal else self.blend_alpha * 0.65
        roles = compute_role_progress(st) if is_universal else None
        rem_unop = sum(r.unopened_total for r in roles) if roles is not None else 0
        rem_lv6_gap = sum(r.rem_lv6_gap for r in roles) if roles is not None else 0
        by_slot = {g.slot_index: g for g in goods}

        rescored: list[ActionScoreBreakdown] = []
        for b_item in base_dec.ranked:
            act = b_item.action
            if act.type == ActionType.BUY_GOOD and act.slot_index is not None and act.slot_index in by_slot:
                g = by_slot[act.slot_index]
                if is_universal:
                    # A2_Safe (1:1 parity with live ceiling_core & Rust flags=64):
                    # Leave note packs pure white-box; protect <=100c drinks when cores remain unopened.
                    if g.kind == "drink_main":
                        if roles is not None and roles[0].unopened_total > 0 and g.price <= 100:
                            rescored.append(b_item)
                            continue
                        s_after = replace(st, coins=Observed.read(max(0, coins - g.price)))
                        _, _, v_main = self.net.predict_one(s_after)
                        dv = v_main - v_now
                    elif g.kind == "drink_random":
                        if rem_unop > 0 and g.price <= 100:
                            rescored.append(b_item)
                            continue
                        s_after = replace(st, coins=Observed.read(max(0, coins - g.price)))
                        _, v_party, _ = self.net.predict_one(s_after)
                        dv = v_party - v_now
                    else:
                        rescored.append(b_item)
                        continue
                    comb = (1.0 - alpha) * b_item.total_ev + alpha * dv
                    if comb > 0.04:
                        rescored.append(
                            ActionScoreBreakdown(
                                action=act,
                                total_ev=comb,
                                delta_effective_u=b_item.delta_effective_u,
                                delta_concerto_l=b_item.delta_concerto_l,
                                delta_build_score=b_item.delta_build_score,
                                future_ev=dv,
                                coin_delta=b_item.coin_delta,
                                reason=f"{b_item.reason} | ΔV_net={dv:+.2f}",
                            )
                        )
                    continue

                if g.kind == "drink_main":
                    s_after = replace(st, coins=Observed.read(max(0, coins - g.price)))
                    _, _, v_main = self.net.predict_one(s_after)
                    dv = v_main - v_now
                elif g.kind == "drink_random":
                    s_after = replace(st, coins=Observed.read(max(0, coins - g.price)))
                    _, v_party, _ = self.net.predict_one(s_after)
                    dv = v_party - v_now
                else:
                    s_after = simulate_note_buy_afterstate(st, g)
                    v_after, _, _ = self.net.predict_one(s_after)
                    dv = v_after - v_now
                comb = (1.0 - alpha) * b_item.total_ev + alpha * dv
                rescored.append(
                    ActionScoreBreakdown(
                        action=act,
                        total_ev=comb,
                        delta_effective_u=b_item.delta_effective_u,
                        delta_concerto_l=b_item.delta_concerto_l,
                        delta_build_score=b_item.delta_build_score,
                        future_ev=dv,
                        coin_delta=b_item.coin_delta,
                        reason=f"{b_item.reason} | ΔV_net={dv:+.2f}",
                    )
                )
            else:
                rescored.append(b_item)

        # Cold-audit P1 fix (1:1 parity with Rust decide_shop_shelf_vn):
        # If ValueNet filtered out all shelf drinks on 15F and no BUY_GOOD remains, re-evaluate 15F 850c restock!
        if (
            is_universal
            and not any(b.action.type in (ActionType.BUY_GOOD, ActionType.RESTOCK_SHOP) for b in rescored)
            and DomainAction(ActionType.RESTOCK_SHOP) in ctx.legal_actions
            and st.shop_ordinal == 3
            and st.shop_restocks_left.value_or(0) >= 2
            and coins >= 850
            and (rem_unop + rem_lv6_gap) > 0
        ):
            rescored.append(
                ActionScoreBreakdown(
                    action=DomainAction(ActionType.RESTOCK_SHOP),
                    total_ev=0.50,
                    coin_delta=-ctx.restock_cost,
                    reason=f"15F余币充裕({coins}>=850)且ValueNet跳过当前特饮，执行第1次刷新(留1次给20F)",
                )
            )

        rescored.sort(key=lambda x: x.total_ev, reverse=True)
        return PolicyDecision(chosen=rescored[0].action, ranked=tuple(rescored), policy_id=self.policy_id)
